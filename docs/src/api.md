# Rust library API

Full type and function signatures live on [docs.rs/pdf-to-csv-table-extractor](https://docs.rs/pdf-to-csv-table-extractor).

## Quick start

```rust
use pdf_table_extractor::{
    DeviceMode, ExtractionConfig, FormulaGuardMode, InputSource, LayoutMode, NumberFormatMode,
    TextSourceMode, extract_tables,
};

fn main() -> pdf_table_extractor::Result<()> {
    let config = ExtractionConfig {
        text_source: TextSourceMode::Auto,
        layout: LayoutMode::Auto,
        device: DeviceMode::Auto,
        ocr_lang: "auto".to_owned(),
        csv_delimiter: ',',
        normalize_numbers: NumberFormatMode::None,
        formula_guard: FormulaGuardMode::NonNumeric,
        ..ExtractionConfig::default()
    };

    let result = extract_tables(InputSource::Path("report.pdf".into()), &config)?;
    println!(
        "groups={} native={}p ocr={}p layout={}p",
        result.groups.len(),
        result.native_text_pages,
        result.ocr_pages,
        result.layout_pages,
    );

    for group in &result.groups {
        let _records = group.to_records();   // Vec<BTreeMap<String, String>>
        let _columns = group.to_columns();   // BTreeMap<String, Vec<String>>
        let _markdown = group.to_markdown(); // GFM table
        let _json = group.to_json(true)?;
    }

    // `None` inherits delimiter, number format, UTF-8 BOM, and formula_guard from `config`.
    result.export_csvs("output", None)?;
    Ok(())
}
```

## Input sources

`extract_tables` accepts three `InputSource` variants:

- `InputSource::Path(PathBuf)` — a PDF file, raster image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`), or image directory.
- `InputSource::Paths(Vec<PathBuf>)` — an ordered list of image files treated as pages of one document.
- `InputSource::Bytes(&[u8])` — in-memory PDF or raster image bytes for HTTP services and object-storage pipelines.

## Progress callbacks and cancellation

Use `extract_tables_with_progress` or `extract_tables_with_cancel` for long jobs:

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use pdf_table_extractor::{ExtractionConfig, InputSource, extract_tables_with_cancel};

fn run_with_cancel(path: &str, cancelled: Arc<AtomicBool>) -> pdf_table_extractor::Result<()> {
    let config = ExtractionConfig::default();
    let check = move || cancelled.load(Ordering::Relaxed);
    let result = extract_tables_with_cancel(
        InputSource::Path(path.into()),
        &config,
        |done, total, label| eprintln!("[{done}/{total}] {label}"),
        Some(&check),
    )?;
    println!("Extracted {} logical table(s)", result.groups.len());
    Ok(())
}
```

When the cancel closure returns `true`, extraction stops mid-page and returns `Err(PdfToCsvError::Cancelled)`.

## Exporting CSVs, ZIPs, and records

- `result.export_csvs(dir, None)` writes one RFC 4180 CSV per logical `TableGroup` plus `<stem>_manifest.json`.
- `result.export_zip(zip_path, None)` writes a `.zip` bundle atomically.
- `export_result_zip_bytes(&result, &opts)` returns an in-memory `Vec<u8>` ZIP archive without touching disk.
- `group.to_csv_string(&csv_opts)`, `group.to_markdown()`, `group.to_records()`, and `group.to_json(true)` serialize individual table groups directly.
- Zero-PII telemetry fields on `ExtractionResult` and `ExtractionManifest` expose `ocr_invoked_pages`, `ocr_token_count`, `zero_table_fallback_pages`, `borderless_prose_rejected`, and `layout_label_counts` without logging document contents.

## Runtime, layout, and language APIs

- Hardware and runtime: `probe_hardware`, `resolve_accelerator`, `install_runtimes`, `get_runtime_status`, `init_ort_once`.
- Layout ONNX models: `install_layout_models`, `get_layout_status`, `remove_layout_models`.
- Language packs: `list_languages`, `install_language`, `add_custom_language`, `install_language_pack_from_path`, `remove_language`.
