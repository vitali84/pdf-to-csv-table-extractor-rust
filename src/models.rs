//! Core data types, configuration structs, and serialization models for table extraction.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::error::{PdfToCsvError, Result};
use crate::exporter::{
    CsvExportOptions, ExportResultReport, ResultExportOptions, compute_result_quality,
    export_result, export_result_zip, render_group_csv_text, round_to_4, write_group_csv,
};

/// Supported CSV field delimiters.
pub const VALID_CSV_DELIMITERS: &[char] = &[',', ';', '\t', '|'];

macro_rules! impl_enum_display {
    ($ty:ty { $($variant:ident => $label:literal),+ $(,)? }) => {
        impl $ty {
            /// Return the canonical lowercase identifier for this variant.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }
        }

        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }
    };
}

/// How PDF pages are ingested by the loader.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdfMode {
    #[default]
    Render,
    Embedded,
}

impl_enum_display!(PdfMode {
    Render => "render",
    Embedded => "embedded",
});

/// Origin of a single [`PageImage`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageSourceMode {
    #[default]
    Render,
    Embedded,
    Image,
}

impl_enum_display!(PageSourceMode {
    Render => "render",
    Embedded => "embedded",
    Image => "image",
});

/// Strategy for extracting text from PDF pages.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextSourceMode {
    #[default]
    Auto,
    Ocr,
    Native,
}

impl_enum_display!(TextSourceMode {
    Auto => "auto",
    Ocr => "ocr",
    Native => "native",
});

/// Cross-page table merging policy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeMode {
    #[default]
    Schema,
    None,
    All,
}

impl_enum_display!(MergeMode {
    Schema => "schema",
    None => "none",
    All => "all",
});

/// Preferred execution device for ONNX inference.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceMode {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Rocm,
    CoreMl,
    DirectMl,
}

impl_enum_display!(DeviceMode {
    Auto => "auto",
    Cpu => "cpu",
    Cuda => "cuda",
    Rocm => "rocm",
    CoreMl => "coreml",
    DirectMl => "directml",
});

/// Inferred semantic type for a table column.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnType {
    Empty,
    Numeric,
    Currency,
    Date,
    #[default]
    Text,
    Mixed,
}

impl_enum_display!(ColumnType {
    Empty => "empty",
    Numeric => "numeric",
    Currency => "currency",
    Date => "date",
    Text => "text",
    Mixed => "mixed",
});

/// Reason a raw table was attached to a [`TableGroup`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchReason {
    #[default]
    Initial,
    HeaderMatch,
    Continuation,
    ForcedAll,
}

impl_enum_display!(MatchReason {
    Initial => "initial",
    HeaderMatch => "header_match",
    Continuation => "continuation",
    ForcedAll => "forced_all",
});

/// Spreadsheet formula-injection neutralization mode (CWE-1236).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormulaGuardMode {
    #[default]
    None,
    NonNumeric,
    Strict,
}

impl_enum_display!(FormulaGuardMode {
    None => "none",
    NonNumeric => "non_numeric",
    Strict => "strict",
});

/// Number formatting normalization applied on CSV export.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NumberFormatMode {
    #[default]
    None,
    European,
}

impl_enum_display!(NumberFormatMode {
    None => "none",
    European => "european",
});

/// Image encoding used when saving debug overlay pages.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugImageFormat {
    #[default]
    Png,
    Jpeg,
}

impl_enum_display!(DebugImageFormat {
    Png => "png",
    Jpeg => "jpeg",
});

/// When to run the neural document layout detector.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayoutMode {
    #[default]
    Auto,
    Always,
}

impl_enum_display!(LayoutMode {
    Auto => "auto",
    Always => "always",
});

/// Single text token from OCR or native PDF text extraction with pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrToken {
    pub text: String,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
}

const fn default_confidence() -> f32 {
    1.0
}

impl OcrToken {
    /// Construct a token with confidence `1.0`.
    pub fn new(text: impl Into<String>, x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self {
            text: text.into(),
            x1,
            y1,
            x2,
            y2,
            confidence: 1.0,
        }
    }

    /// Horizontal center in pixels.
    pub fn cx(&self) -> f32 {
        0.5 * (self.x1 + self.x2)
    }

    /// Vertical center in pixels.
    pub fn cy(&self) -> f32 {
        0.5 * (self.y1 + self.y2)
    }

    /// Token box width in pixels, clamped to at least `1.0`.
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(1.0)
    }

    /// Token box height in pixels, clamped to at least `1.0`.
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(1.0)
    }
}

/// Normalized bounding box in `[0.0, 1.0]` coordinates relative to page dimensions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BoundingBox {
    pub const fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self { x1, y1, x2, y2 }
    }

    /// Normalized width in `[0.0, 1.0]`.
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    /// Normalized height in `[0.0, 1.0]`.
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    /// Normalized area in `[0.0, 1.0]`.
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    /// Convert normalized coordinates back to integer pixel bounds `(x1, y1, x2, y2)`.
    pub fn to_pixels(&self, image_width: u32, image_height: u32) -> (u32, u32, u32, u32) {
        let clamp_px = |norm: f32, dim: u32| -> u32 {
            let scaled = (norm * dim as f32).round();
            if !scaled.is_finite() || scaled <= 0.0 {
                0
            } else if scaled >= dim as f32 {
                dim
            } else {
                scaled as u32
            }
        };
        (
            clamp_px(self.x1, image_width),
            clamp_px(self.y1, image_height),
            clamp_px(self.x2, image_width),
            clamp_px(self.y2, image_height),
        )
    }

    /// Construct a normalized bounding box from pixel coordinates, clamping to `[0.0, 1.0]`.
    pub fn from_pixels(
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        image_width: u32,
        image_height: u32,
    ) -> Self {
        let w = image_width.max(1) as f32;
        let h = image_height.max(1) as f32;
        let clamp_unit = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        Self {
            x1: clamp_unit(x1 / w),
            y1: clamp_unit(y1 / h),
            x2: clamp_unit(x2 / w),
            y2: clamp_unit(y2 / h),
        }
    }

    /// Return a JSON dictionary with coordinates rounded to 4 decimal places.
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "x1": round_to_4(f64::from(self.x1)),
            "y1": round_to_4(f64::from(self.y1)),
            "x2": round_to_4(f64::from(self.x2)),
            "y2": round_to_4(f64::from(self.y2)),
        })
    }
}

/// Callback used by the loader to upgrade a fast-path grayscale render to full-DPI RGB on demand.
pub type FullRgbLoader = Arc<dyn Fn() -> Result<RgbImage> + Send + Sync>;

/// Single raster image extracted or rendered from a PDF page or image input.
#[derive(Clone, Default)]
pub struct PageImage {
    pub page_number: usize,
    pub image_index: usize,
    pub image: RgbImage,
    pub width: u32,
    pub height: u32,
    pub source_mode: PageSourceMode,
    pub skew_angle: f32,
    pub rotation_angle: i32,
    pub native_tokens: Option<Vec<OcrToken>>,
    pub has_native_text: bool,
    pub has_raster_scan: bool,
    pub gray: Option<GrayImage>,
    pub render_dpi: Option<u32>,
    pub ensure_full_rgb: Option<FullRgbLoader>,
}

impl PageImage {
    /// Construct a [`PageImage`] from an RGB raster, inferring `width` and `height`.
    pub fn new(
        page_number: usize,
        image_index: usize,
        image: RgbImage,
        source_mode: PageSourceMode,
    ) -> Self {
        let width = image.width();
        let height = image.height();
        Self {
            page_number,
            image_index,
            image,
            width,
            height,
            source_mode,
            ..Default::default()
        }
    }
}

impl fmt::Debug for PageImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageImage")
            .field("page_number", &self.page_number)
            .field("image_index", &self.image_index)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("source_mode", &self.source_mode)
            .field("skew_angle", &self.skew_angle)
            .field("rotation_angle", &self.rotation_angle)
            .field("native_tokens", &self.native_tokens.as_ref().map(Vec::len))
            .field("has_native_text", &self.has_native_text)
            .field("has_raster_scan", &self.has_raster_scan)
            .field("gray", &self.gray.as_ref().map(GrayImage::dimensions))
            .field("render_dpi", &self.render_dpi)
            .field(
                "ensure_full_rgb",
                &self.ensure_full_rgb.as_ref().map(|_| "<loader>"),
            )
            .finish()
    }
}

/// Raw table extracted from one page image before cross-page grouping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedTable {
    pub page_number: usize,
    pub table_index_on_page: usize,
    pub rows: Vec<Vec<String>>,
    pub bbox: Option<BoundingBox>,
    pub cell_bboxes: Option<Vec<Vec<Option<BoundingBox>>>>,
    pub column_x_spans: Option<Vec<(f32, f32)>>,
    pub horizontal_merges: Option<Vec<(usize, usize, usize)>>,
    pub backend: String,
    pub confidence: Option<f32>,
    pub cell_confidences: Option<Vec<Vec<Option<f32>>>>,
    pub title: Option<String>,
    pub image_index: usize,
    pub detected_grid_rows: Option<usize>,
    pub detected_grid_cells: Option<usize>,
    pub ocr_populated_cells: Option<usize>,
    pub dropped_empty_rows: usize,
}

impl Default for ExtractedTable {
    fn default() -> Self {
        Self {
            page_number: 1,
            table_index_on_page: 1,
            rows: Vec::new(),
            bbox: None,
            cell_bboxes: None,
            column_x_spans: None,
            horizontal_merges: None,
            backend: "opencv".to_owned(),
            confidence: None,
            cell_confidences: None,
            title: None,
            image_index: 0,
            detected_grid_rows: None,
            detected_grid_cells: None,
            ocr_populated_cells: None,
            dropped_empty_rows: 0,
        }
    }
}

impl ExtractedTable {
    /// Create a table with default optional metadata and `"opencv"` backend.
    pub fn new(page_number: usize, table_index_on_page: usize, rows: Vec<Vec<String>>) -> Self {
        Self {
            page_number,
            table_index_on_page,
            rows,
            ..Default::default()
        }
    }

    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    pub fn num_columns(&self) -> usize {
        self.rows.iter().map(Vec::len).max().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        !self
            .rows
            .iter()
            .flat_map(|row| row.iter())
            .any(|cell| !cell.trim().is_empty())
    }
}

/// Detected schema signature of a logical table.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableSchema {
    pub has_header: bool,
    pub headers: Vec<String>,
    pub normalized_headers: Vec<String>,
    pub num_columns: usize,
    pub column_types: Vec<ColumnType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column_x_spans: Option<Vec<(f32, f32)>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

impl TableSchema {
    /// Return a JSON dictionary matching the manifest schema representation.
    pub fn to_dict(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert("has_header".into(), serde_json::json!(self.has_header));
        map.insert("headers".into(), serde_json::json!(self.headers));
        map.insert(
            "normalized_headers".into(),
            serde_json::json!(self.normalized_headers),
        );
        map.insert("num_columns".into(), serde_json::json!(self.num_columns));
        map.insert("column_types".into(), serde_json::json!(self.column_types));
        if let Some(title) = &self.title {
            map.insert("title".into(), serde_json::json!(title));
        }
        if let Some(spans) = &self.column_x_spans {
            let rounded: Vec<[f64; 2]> = spans
                .iter()
                .map(|&(a, b)| [round_to_4(f64::from(a)), round_to_4(f64::from(b))])
                .collect();
            map.insert("column_x_spans".into(), serde_json::json!(rounded));
        }
        serde_json::Value::Object(map)
    }
}

/// Provenance record linking a logical group back to a detected page table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableSourceRef {
    pub page_number: usize,
    pub image_index: usize,
    pub table_index_on_page: usize,
    pub bbox: Option<BoundingBox>,
    pub row_count: usize,
    pub header_deduplicated: bool,
    pub matched_as: MatchReason,
}

impl TableSourceRef {
    /// Return a JSON dictionary representing this provenance reference.
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "page_number": self.page_number,
            "image_index": self.image_index,
            "table_index_on_page": self.table_index_on_page,
            "bbox": self.bbox.as_ref().map(BoundingBox::to_dict),
            "row_count": self.row_count,
            "header_deduplicated": self.header_deduplicated,
            "matched_as": self.matched_as,
        })
    }
}

impl Default for TableSourceRef {
    fn default() -> Self {
        Self {
            page_number: 1,
            image_index: 0,
            table_index_on_page: 1,
            bbox: None,
            row_count: 0,
            header_deduplicated: false,
            matched_as: MatchReason::Initial,
        }
    }
}

/// Build unique, non-empty column names suitable for record keys.
pub fn unique_column_names(headers: &[String], num_columns: usize) -> Vec<String> {
    let raw: Vec<String> = (0..num_columns)
        .map(|i| match headers.get(i).map(|s| s.trim()) {
            Some(s) if !s.is_empty() => s.to_owned(),
            _ => format!("col_{}", i + 1),
        })
        .collect();

    let mut used = HashSet::with_capacity(num_columns);
    let mut unique = Vec::with_capacity(num_columns);
    for name in raw {
        if used.insert(name.clone()) {
            unique.push(name);
            continue;
        }
        let mut suffix = 2usize;
        loop {
            let candidate = format!("{name}_{suffix}");
            if used.insert(candidate.clone()) {
                unique.push(candidate);
                break;
            }
            suffix += 1;
        }
    }
    unique
}

fn escape_markdown_cell(val: &str) -> String {
    val.replace('|', "\\|")
        .replace("\r\n", " ")
        .replace(['\r', '\n'], " ")
}

/// Logical table formed by merging one or more schema-compatible extracted tables.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableGroup {
    pub group_id: usize,
    pub slug: String,
    pub schema: TableSchema,
    pub rows: Vec<Vec<String>>,
    pub sources: Vec<TableSourceRef>,
    pub cell_confidences: Option<Vec<Vec<Option<f32>>>>,
}

impl TableGroup {
    /// Construct an empty [`TableGroup`] with the given ID, slug, and schema.
    pub fn new(group_id: usize, slug: impl Into<String>, schema: TableSchema) -> Self {
        Self {
            group_id,
            slug: slug.into(),
            schema,
            rows: Vec::new(),
            sources: Vec::new(),
            cell_confidences: None,
        }
    }

    pub fn headers(&self) -> &[String] {
        &self.schema.headers
    }

    /// Unique non-empty column names safe for JSON objects and column maps.
    pub fn column_names(&self) -> Vec<String> {
        unique_column_names(&self.schema.headers, self.schema.num_columns)
    }

    pub fn title(&self) -> Option<&str> {
        self.schema.title.as_deref()
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Sorted, deduplicated 1-based page numbers contributing to this group.
    pub fn page_numbers(&self) -> Vec<usize> {
        self.sources
            .iter()
            .map(|src| src.page_number)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// All rows ready for CSV serialization, including the header row when present.
    pub fn csv_rows(&self) -> Vec<Vec<String>> {
        if self.schema.has_header {
            let mut out = Vec::with_capacity(self.rows.len() + 1);
            out.push(self.schema.headers.clone());
            out.extend(self.rows.iter().cloned());
            out
        } else {
            self.rows.clone()
        }
    }

    /// Return rows as a 2D vector, optionally including the header row.
    pub fn to_rows(&self, include_header: bool) -> Vec<Vec<String>> {
        if include_header {
            self.csv_rows()
        } else {
            self.rows.clone()
        }
    }

    /// Return rows as `{column_name: value}` maps.
    pub fn to_records(&self) -> Vec<BTreeMap<String, String>> {
        let cols = self.column_names();
        self.rows
            .iter()
            .map(|row| {
                cols.iter()
                    .enumerate()
                    .map(|(idx, col)| (col.clone(), row.get(idx).cloned().unwrap_or_default()))
                    .collect()
            })
            .collect()
    }

    /// Return a column-oriented `{column_name: [values...]}` map.
    pub fn to_columns(&self) -> BTreeMap<String, Vec<String>> {
        let cols = self.column_names();
        let mut data: BTreeMap<String, Vec<String>> = cols
            .iter()
            .map(|col| (col.clone(), Vec::with_capacity(self.rows.len())))
            .collect();
        for row in &self.rows {
            for (idx, col) in cols.iter().enumerate() {
                if let Some(bucket) = data.get_mut(col) {
                    bucket.push(row.get(idx).cloned().unwrap_or_default());
                }
            }
        }
        data
    }

    /// Serialize records as a UTF-8 JSON array of objects.
    pub fn to_json(&self, pretty: bool) -> Result<String> {
        let records = self.to_records();
        if pretty {
            serde_json::to_string_pretty(&records)
        } else {
            serde_json::to_string(&records)
        }
        .map_err(|err| PdfToCsvError::Runtime(err.to_string()))
    }

    /// Serialize this logical table group to an in-memory RFC 4180 CSV string.
    pub fn to_csv_string(&self, options: &CsvExportOptions) -> Result<String> {
        render_group_csv_text(self, options)
    }

    /// Write this logical table group to a CSV file atomically.
    pub fn to_csv(&self, path: impl AsRef<Path>, options: &CsvExportOptions) -> Result<PathBuf> {
        write_group_csv(self, path.as_ref(), options)
    }

    /// Return a JSON dictionary summary for manifests and [`ExtractionResult::to_dict`].
    pub fn to_dict(&self, csv_filename: Option<&str>) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        map.insert("group_id".into(), serde_json::json!(self.group_id));
        map.insert("slug".into(), serde_json::json!(self.slug));
        map.insert("schema".into(), self.schema.to_dict());
        map.insert("data_row_count".into(), serde_json::json!(self.rows.len()));
        map.insert(
            "total_csv_rows".into(),
            serde_json::json!(self.rows.len() + usize::from(self.schema.has_header)),
        );
        map.insert("pages".into(), serde_json::json!(self.page_numbers()));
        let sources: Vec<serde_json::Value> =
            self.sources.iter().map(TableSourceRef::to_dict).collect();
        map.insert("sources".into(), serde_json::Value::Array(sources));

        if let Some(conf_grid) = &self.cell_confidences {
            let flat_confs: Vec<f64> = conf_grid
                .iter()
                .flat_map(|row| row.iter().flatten())
                .map(|&v| f64::from(v))
                .collect();
            if !flat_confs.is_empty() {
                let mean = flat_confs.iter().sum::<f64>() / flat_confs.len() as f64;
                let low = flat_confs.iter().filter(|&&c| c < 0.75).count();
                map.insert(
                    "mean_ocr_confidence".into(),
                    serde_json::json!(round_to_4(mean)),
                );
                map.insert("low_confidence_cells".into(), serde_json::json!(low));
            }
        }
        if let Some(filename) = csv_filename {
            map.insert("csv_file".into(), serde_json::json!(filename));
        }
        serde_json::Value::Object(map)
    }

    /// Render this table as a GitHub-Flavored Markdown table string.
    ///
    /// When `schema.headers` is empty (for example on headerless tables with `num_columns > 0`),
    /// falls back to [`TableGroup::column_names`] (`col_1`, `col_2`, ...).
    pub fn to_markdown(&self) -> String {
        let cols: Cow<'_, [String]> = if !self.schema.headers.is_empty() {
            Cow::Borrowed(&self.schema.headers)
        } else {
            let synthesized = self.column_names();
            if synthesized.is_empty() {
                return String::new();
            }
            Cow::Owned(synthesized)
        };
        let mut lines = Vec::with_capacity(self.rows.len() + 4);
        if let Some(title) = &self.schema.title {
            lines.push(format!("### {title}"));
            lines.push(String::new());
        }
        let escaped_headers: Vec<String> = cols.iter().map(|c| escape_markdown_cell(c)).collect();
        lines.push(format!("| {} |", escaped_headers.join(" | ")));
        let seps = vec!["---"; cols.len()];
        lines.push(format!("| {} |", seps.join(" | ")));

        for row in &self.rows {
            let cells: Vec<String> = (0..cols.len())
                .map(|idx| escape_markdown_cell(row.get(idx).map(String::as_str).unwrap_or("")))
                .collect();
            lines.push(format!("| {} |", cells.join(" | ")));
        }
        lines.join("\n")
    }
}

/// Configuration options controlling the PDF-to-CSV extraction pipeline.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtractionConfig {
    pub backend: String,
    pub pdf_mode: PdfMode,
    pub fallback_render: bool,
    pub text_source: TextSourceMode,
    pub dpi: u32,
    pub pages: Option<String>,
    // Omit password if serialized so secrets do not leak into JSON dumps.
    #[serde(skip_serializing)]
    pub password: Option<String>,
    pub auto_rotate: bool,
    pub deskew: bool,
    pub denoise: bool,
    pub borderless_tables: bool,
    pub implicit_rows: bool,
    pub min_confidence: u32,
    pub ocr_lang: String,
    pub ocr_lang_hint: Option<String>,
    pub lang_dir: Option<PathBuf>,
    pub merge: MergeMode,
    pub deduplicate_headers: bool,
    pub header_similarity: f32,
    pub min_column_similarity: f32,
    pub continuation_x_iou: f32,
    pub device: DeviceMode,
    pub gpu_id: u32,
    pub strict_device: bool,
    pub workers: usize,
    pub utf8_bom: bool,
    pub formula_guard: FormulaGuardMode,
    pub csv_delimiter: char,
    pub normalize_numbers: NumberFormatMode,
    pub strict_verification: bool,
    pub max_pages: Option<usize>,
    pub max_page_pixels: Option<u64>,
    pub max_total_pixels: Option<u64>,
    pub max_image_dimension: Option<u32>,
    pub debug_dir: Option<PathBuf>,
    pub max_debug_pages: Option<usize>,
    pub debug_image_format: DebugImageFormat,
    pub debug_max_width: Option<u32>,
    pub layout: LayoutMode,
    pub layout_score_threshold: f32,
    pub layout_model_path: Option<PathBuf>,
    pub ori_model_path: Option<PathBuf>,
}

impl Default for ExtractionConfig {
    fn default() -> Self {
        Self {
            backend: "opencv".to_owned(),
            pdf_mode: PdfMode::Render,
            fallback_render: true,
            text_source: TextSourceMode::Auto,
            dpi: 250,
            pages: None,
            password: None,
            auto_rotate: true,
            deskew: true,
            denoise: false,
            borderless_tables: true,
            implicit_rows: true,
            min_confidence: 40,
            ocr_lang: "en".to_owned(),
            ocr_lang_hint: None,
            lang_dir: None,
            merge: MergeMode::Schema,
            deduplicate_headers: true,
            header_similarity: 0.85,
            min_column_similarity: 0.65,
            continuation_x_iou: 0.65,
            device: DeviceMode::Auto,
            gpu_id: 0,
            strict_device: false,
            workers: 0,
            utf8_bom: false,
            formula_guard: FormulaGuardMode::None,
            csv_delimiter: ',',
            normalize_numbers: NumberFormatMode::None,
            strict_verification: false,
            max_pages: None,
            max_page_pixels: Some(85_000_000),
            max_total_pixels: None,
            max_image_dimension: Some(3200),
            debug_dir: None,
            max_debug_pages: None,
            debug_image_format: DebugImageFormat::Png,
            debug_max_width: None,
            layout: LayoutMode::Auto,
            layout_score_threshold: 0.45,
            layout_model_path: None,
            ori_model_path: None,
        }
    }
}

impl fmt::Debug for ExtractionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_pw = self.password.as_ref().map(|_| "[REDACTED]");
        f.debug_struct("ExtractionConfig")
            .field("backend", &self.backend)
            .field("pdf_mode", &self.pdf_mode)
            .field("fallback_render", &self.fallback_render)
            .field("text_source", &self.text_source)
            .field("dpi", &self.dpi)
            .field("pages", &self.pages)
            .field("password", &redacted_pw)
            .field("auto_rotate", &self.auto_rotate)
            .field("deskew", &self.deskew)
            .field("denoise", &self.denoise)
            .field("borderless_tables", &self.borderless_tables)
            .field("implicit_rows", &self.implicit_rows)
            .field("min_confidence", &self.min_confidence)
            .field("ocr_lang", &self.ocr_lang)
            .field("ocr_lang_hint", &self.ocr_lang_hint)
            .field("lang_dir", &self.lang_dir)
            .field("merge", &self.merge)
            .field("deduplicate_headers", &self.deduplicate_headers)
            .field("header_similarity", &self.header_similarity)
            .field("min_column_similarity", &self.min_column_similarity)
            .field("continuation_x_iou", &self.continuation_x_iou)
            .field("device", &self.device)
            .field("gpu_id", &self.gpu_id)
            .field("strict_device", &self.strict_device)
            .field("workers", &self.workers)
            .field("utf8_bom", &self.utf8_bom)
            .field("formula_guard", &self.formula_guard)
            .field("csv_delimiter", &self.csv_delimiter)
            .field("normalize_numbers", &self.normalize_numbers)
            .field("strict_verification", &self.strict_verification)
            .field("max_pages", &self.max_pages)
            .field("max_page_pixels", &self.max_page_pixels)
            .field("max_total_pixels", &self.max_total_pixels)
            .field("max_image_dimension", &self.max_image_dimension)
            .field("debug_dir", &self.debug_dir)
            .field("max_debug_pages", &self.max_debug_pages)
            .field("debug_image_format", &self.debug_image_format)
            .field("debug_max_width", &self.debug_max_width)
            .field("layout", &self.layout)
            .field("layout_score_threshold", &self.layout_score_threshold)
            .field("layout_model_path", &self.layout_model_path)
            .field("ori_model_path", &self.ori_model_path)
            .finish()
    }
}

fn validate_f32_range(value: f32, min: f32, max: f32, name: &str) -> Result<()> {
    if !value.is_finite() || !(min..=max).contains(&value) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "{name} must be a finite number between {min} and {max}, got {value}"
        )));
    }
    Ok(())
}

fn validate_opt_min<T: PartialOrd + fmt::Display>(
    value: Option<T>,
    min: T,
    name: &str,
) -> Result<()> {
    if let Some(v) = value
        && v < min
    {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "{name} must be >= {min} when set, got {v}"
        )));
    }
    Ok(())
}

impl ExtractionConfig {
    /// Validate numeric bounds, thresholds, and delimiter settings.
    pub fn validate(&self) -> Result<()> {
        if !(72..=600).contains(&self.dpi) {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "dpi must be between 72 and 600, got {}",
                self.dpi
            )));
        }
        if self.min_confidence > 100 {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "min_confidence must be between 0 and 100, got {}",
                self.min_confidence
            )));
        }
        validate_f32_range(self.header_similarity, 0.0, 1.0, "header_similarity")?;
        validate_f32_range(
            self.min_column_similarity,
            0.0,
            1.0,
            "min_column_similarity",
        )?;
        validate_f32_range(self.continuation_x_iou, 0.0, 1.0, "continuation_x_iou")?;
        if self.workers > 64 {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "workers must be between 0 and 64 (0 = auto), got {}",
                self.workers
            )));
        }
        validate_opt_min(self.max_pages, 1, "max_pages")?;
        validate_opt_min(self.max_page_pixels, 1, "max_page_pixels")?;
        validate_opt_min(self.max_total_pixels, 1, "max_total_pixels")?;
        if !VALID_CSV_DELIMITERS.contains(&self.csv_delimiter) {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "unsupported csv_delimiter: {:?}; expected one of {:?}",
                self.csv_delimiter, VALID_CSV_DELIMITERS
            )));
        }
        validate_opt_min(self.max_image_dimension, 256, "max_image_dimension")?;
        validate_opt_min(self.max_debug_pages, 1, "max_debug_pages")?;
        validate_opt_min(self.debug_max_width, 1, "debug_max_width")?;
        validate_f32_range(
            self.layout_score_threshold,
            0.1,
            0.95,
            "layout_score_threshold",
        )?;
        Ok(())
    }
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Complete extraction result returned by the pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExtractionResult {
    pub source_pdf: PathBuf,
    pub backend: String,
    pub resolved_device: DeviceMode,
    pub execution_provider: String,
    pub total_pages: usize,
    pub processed_pages: Vec<usize>,
    pub raw_tables: Vec<ExtractedTable>,
    pub groups: Vec<TableGroup>,
    pub warnings: Vec<String>,
    pub debug_images: Vec<PathBuf>,
    pub default_utf8_bom: bool,
    pub default_formula_guard: FormulaGuardMode,
    pub default_csv_delimiter: char,
    pub default_normalize_numbers: NumberFormatMode,
    pub native_text_pages: usize,
    pub ocr_pages: usize,
    pub layout_pages: usize,
    pub ocr_invoked_pages: usize,
    pub ocr_token_count: usize,
    pub zero_table_fallback_pages: usize,
    pub borderless_prose_rejected: usize,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layout_label_counts: BTreeMap<String, usize>,
    pub detected_ocr_lang: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub ocr_lang_uncertain: bool,
    pub rotated_pages: BTreeMap<usize, i32>,
}

impl Default for ExtractionResult {
    fn default() -> Self {
        Self {
            source_pdf: PathBuf::new(),
            backend: "opencv".to_owned(),
            resolved_device: DeviceMode::Cpu,
            execution_provider: "CPUExecutionProvider".to_owned(),
            total_pages: 0,
            processed_pages: Vec::new(),
            raw_tables: Vec::new(),
            groups: Vec::new(),
            warnings: Vec::new(),
            debug_images: Vec::new(),
            default_utf8_bom: false,
            default_formula_guard: FormulaGuardMode::None,
            default_csv_delimiter: ',',
            default_normalize_numbers: NumberFormatMode::None,
            native_text_pages: 0,
            ocr_pages: 0,
            layout_pages: 0,
            ocr_invoked_pages: 0,
            ocr_token_count: 0,
            zero_table_fallback_pages: 0,
            borderless_prose_rejected: 0,
            layout_label_counts: BTreeMap::new(),
            detected_ocr_lang: None,
            ocr_lang_uncertain: false,
            rotated_pages: BTreeMap::new(),
        }
    }
}

impl ExtractionResult {
    /// Path label for the processed input.
    pub fn source(&self) -> &Path {
        &self.source_pdf
    }

    pub fn tables(&self) -> &[TableGroup] {
        &self.groups
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, TableGroup> {
        self.groups.iter()
    }

    pub fn group_by_slug(&self, slug: &str) -> Option<&TableGroup> {
        self.groups.iter().find(|group| group.slug == slug)
    }

    /// Return `{table_slug: records}` for every logical table group.
    pub fn to_records(&self) -> BTreeMap<String, Vec<BTreeMap<String, String>>> {
        self.groups
            .iter()
            .map(|group| (group.slug.clone(), group.to_records()))
            .collect()
    }

    /// Build [`ResultExportOptions`] pre-populated with this result's pipeline defaults.
    pub fn default_export_options(&self) -> ResultExportOptions {
        ResultExportOptions {
            utf8_bom: self.default_utf8_bom,
            formula_guard: self.default_formula_guard,
            delimiter: self.default_csv_delimiter,
            normalize_numbers: self.default_normalize_numbers,
            include_manifest: true,
            stem_override: None,
        }
    }

    /// Return a complete JSON dictionary representation including metadata, quality, and table records.
    pub fn to_dict(&self) -> serde_json::Value {
        let (quality, reconciliation) = compute_result_quality(self);
        let tables: Vec<serde_json::Value> = self
            .groups
            .iter()
            .map(|group| {
                let mut entry = group.to_dict(None);
                if let Some(obj) = entry.as_object_mut() {
                    obj.insert("records".into(), serde_json::json!(group.to_records()));
                }
                entry
            })
            .collect();

        let mut map = serde_json::Map::new();
        map.insert(
            "source_pdf".into(),
            serde_json::json!(self.source_pdf.to_string_lossy()),
        );
        map.insert("backend".into(), serde_json::json!(self.backend));
        map.insert(
            "resolved_device".into(),
            serde_json::json!(self.resolved_device),
        );
        map.insert(
            "execution_provider".into(),
            serde_json::json!(self.execution_provider),
        );
        map.insert("total_pages".into(), serde_json::json!(self.total_pages));
        map.insert(
            "processed_pages".into(),
            serde_json::json!(self.processed_pages),
        );
        map.insert(
            "native_text_pages".into(),
            serde_json::json!(self.native_text_pages),
        );
        map.insert("ocr_pages".into(), serde_json::json!(self.ocr_pages));
        map.insert("layout_pages".into(), serde_json::json!(self.layout_pages));
        map.insert(
            "ocr_invoked_pages".into(),
            serde_json::json!(self.ocr_invoked_pages),
        );
        map.insert(
            "ocr_token_count".into(),
            serde_json::json!(self.ocr_token_count),
        );
        map.insert(
            "zero_table_fallback_pages".into(),
            serde_json::json!(self.zero_table_fallback_pages),
        );
        map.insert(
            "borderless_prose_rejected".into(),
            serde_json::json!(self.borderless_prose_rejected),
        );
        map.insert("warnings".into(), serde_json::json!(self.warnings));
        map.insert("reconciliation".into(), serde_json::json!(reconciliation));
        map.insert("quality".into(), serde_json::json!(quality));
        map.insert("tables".into(), serde_json::Value::Array(tables));
        if !self.layout_label_counts.is_empty() {
            map.insert(
                "layout_label_counts".into(),
                serde_json::json!(self.layout_label_counts),
            );
        }
        if let Some(lang) = &self.detected_ocr_lang {
            map.insert("detected_ocr_lang".into(), serde_json::json!(lang));
        }
        if self.ocr_lang_uncertain {
            map.insert("ocr_lang_uncertain".into(), serde_json::json!(true));
        }
        if !self.rotated_pages.is_empty() {
            map.insert(
                "rotated_pages".into(),
                serde_json::json!(self.rotated_pages),
            );
        }
        serde_json::Value::Object(map)
    }

    /// Serialize the complete extraction result (metadata + records) as JSON.
    pub fn to_json(&self, pretty: bool) -> Result<String> {
        let dict = self.to_dict();
        if pretty {
            serde_json::to_string_pretty(&dict)
        } else {
            serde_json::to_string(&dict)
        }
        .map_err(|err| PdfToCsvError::Runtime(err.to_string()))
    }

    /// Export all grouped tables to CSV files (and optional manifest.json).
    pub fn export_csvs(
        &self,
        output_dir: impl AsRef<Path>,
        options: Option<&ResultExportOptions>,
    ) -> Result<ExportResultReport> {
        let defaults = self.default_export_options();
        let opts = options.unwrap_or(&defaults);
        export_result(self, output_dir.as_ref(), opts)
    }

    /// Bundle all exported CSVs (and optional manifest.json) into a ZIP archive.
    pub fn export_zip(
        &self,
        zip_path: impl AsRef<Path>,
        options: Option<&ResultExportOptions>,
    ) -> Result<PathBuf> {
        let defaults = self.default_export_options();
        let opts = options.unwrap_or(&defaults);
        export_result_zip(self, zip_path.as_ref(), opts)
    }

    /// Render all extracted tables as Markdown sections.
    pub fn to_markdown(&self) -> String {
        self.groups
            .iter()
            .map(|group| {
                let pages = group
                    .page_numbers()
                    .into_iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "## {} (pages {})\n\n{}",
                    group.slug,
                    pages,
                    group.to_markdown()
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

impl<'a> IntoIterator for &'a ExtractionResult {
    type Item = &'a TableGroup;
    type IntoIter = std::slice::Iter<'a, TableGroup>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Atomically write `data` to `path` via a sibling temporary file, fsync, and rename.
///
/// Refuses to write through an existing symlink at `path`.
pub fn write_bytes_atomic(path: &Path, data: &[u8]) -> Result<PathBuf> {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(PdfToCsvError::Security(format!(
            "Refusing to write to symlink path: {}",
            path.display()
        )));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(data)?;
    tmp.as_file().sync_all()?;
    crate::download::persist_file_with_retry(tmp, path)?;
    Ok(path.to_path_buf())
}
