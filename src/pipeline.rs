//! Streaming parallel PDF and image table extraction orchestrator.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use image::{GrayImage, RgbImage};

use crate::cv_ops::{
    KernelShape, ResizeFilter, adaptive_threshold_gaussian_inv, adaptive_threshold_mean_inv,
    connected_components_with_stats, dilate, morph_open, resize_gray, rgb_to_gray,
    rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180,
};
use crate::cv_tables::{
    BorderedScratch, DetectedGrid, MapTableOptions, build_roi_scoped_table_grid_with_options,
    detect_bordered_tables_with_scratch, detect_borderless_tables, filter_bordered_grids_by_layout,
    has_suspicious_digital_bordered_grid, is_valid_roi_bordered_grid, join_cell_tokens,
    map_tokens_to_table_with_diagnostics, map_tokens_to_table_with_options,
};
use crate::debug_viz::write_debug_overlay_page;
use crate::error::{CancelCheck, PdfToCsvError, Result, check_cancelled};
use crate::exporter::safe_export_stem;
use crate::hardware::{CPU_EP, ResolvedAccelerator, detect_available_cpus, resolve_accelerator};
use crate::languages::{
    ResolvedOcrLanguage, is_auto_language, is_rtl_language_in_dir,
    list_installed_auto_probe_candidates_partitioned, resolve_ocr_language_by_name,
};
use crate::layout_onnx::{
    LayoutRegion, ORI_CONFIDENCE_THRESHOLD, OrientationPrediction, PageLayoutResult,
    get_shared_layout_detector_for_workers, get_shared_orientation_classifier_for_workers,
};
use crate::models::{
    DebugImageFormat, DeviceMode, ExtractedTable, ExtractionConfig, ExtractionResult, LayoutMode,
    MergeMode, OcrToken, PageImage, PageSourceMode, PdfMode, TableGroup, TextSourceMode,
};
use crate::ocr::{
    AutoLangOptions, AutoLangState, ORIENT_180_MIN_MARGIN, ORIENT_180_MIN_SCORE,
    ORIENT_CORE_SHORTCIRCUIT_CHARS, ORIENT_CORE_SHORTCIRCUIT_CONF, ORIENT_CORE_SHORTCIRCUIT_MARGIN,
    ORIENT_HIGH_CONF_SHORTCIRCUIT, ORIENT_SIDEWAYS_MIN_SCORE, ORIENT_SKIP_EXTRA_CONF,
    ORIENT_SKIP_EXTRA_MARGIN, OcrDetQuad, OcrEngineOptions, OcrRecLine, Orientation180Probe,
    RapidOcrEngine, evaluate_candidate_native_lines, get_shared_ocr_engine_with_options,
    is_core_probe_script, is_uk_be_ocr_context, prioritize_probe_script,
    recognize_crops_rec_only_offline_with_cancel, weighted_rec_score,
};
use crate::pdf_loader::{InputSource, gray_to_rgb_image, open_input_pages_for_pipeline};
use crate::preprocess::{
    clean_cell_text, deskew_image, normalize_ocr_homoglyphs_with_options, preprocess_page,
};
use crate::schema::{IncrementalTableGrouper, group_tables, strip_title_banner_rows};

const MAX_AUTO_CPU_WORKERS: usize = 4;
const DEFAULT_MAX_SIDE_LEN: u32 = 2560;
const MAX_HIGH_DPI_SIDE_LEN: u32 = 4096;
const TABLE_ROI_CROP_AREA_RATIO: f64 = 0.65;
const TABLE_ROI_PAD_PX: u32 = 12;
const TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE: u32 = 736;
const ADAPTIVE_DET_MIN_GLYPH_PX: f64 = 19.0;
const ADAPTIVE_DET_TARGET_GLYPH_PX: f64 = 15.0;
const ADAPTIVE_DET_COMPACT_TARGET_GLYPH_PX: f64 = 18.0;
const ADAPTIVE_DET_MIN_LONG_SIDE: u32 = 1152;
const ADAPTIVE_DET_MIN_SHORT_SIDE: u32 = 736;
const ADAPTIVE_DET_CPU_MIN_SHORT_SIDE: u32 = 512;
const ADAPTIVE_DET_MIN_SCALE_DELTA: f64 = 0.88;
const DENSE_RELAX_MIN_GLYPH_PX: f64 = 20.0;
const DENSE_RELAX_MIN_MED_ROW_H: f64 = 30.0;
const ADAPTIVE_DET_BUCKETS: [u32; 3] = [1280, 1600, 1920];
const BLANK_PAGE_MIN_PIXEL: u8 = 170;
const BLANK_PAGE_MAX_STD: f64 = 8.0;
const BLANK_PAGE_MAX_GLYPH_COMPONENTS: usize = 5;

const ORIENT_MAX_CROPS: usize = 12;
const ORIENT_ASPECT_RATIO: f32 = 1.35;
const ORI_ROTATE_HIGH_CONF_THRESHOLD: f32 = 0.85;

const LAYOUT_ROI_MIN_PAD_PX: u32 = 12;
const LAYOUT_ROI_PAD_RATIO: f64 = 0.015;
const LAYOUT_GRID_MATCH_COVERAGE: f64 = 0.50;
const LAYOUT_MIN_NATIVE_ROI_TOKENS: usize = 4;
const MAX_PICTURE_PAGE_AREA_RATIO: f64 = 0.85;

const CAPTION_MIN_SCORE: f32 = 0.50;
const CAPTION_MIN_X_OVERLAP: f64 = 0.40;
const CAPTION_MIN_GAP_PX: f64 = 45.0;
const CAPTION_GAP_HEIGHT_RATIO: f64 = 0.045;

// Calibrated over 96 clean OCR tables (min fill 86.5%, max empty rows 0):
// flags OCR dropout with zero false positives on clean documents.
const MIN_BORDERED_OCR_FILL_RATIO: f64 = 0.65;

type BBox4 = (f32, f32, f32, f32);
type RoiRect = (u32, u32, u32, u32);
type OrientedBox = (f32, f32, RoiRect);
type GlyphSegments = (InkMask, Vec<(usize, usize)>, usize);

/// Run full document -> preprocessing -> pure-Rust CV/Layout/RapidOCR -> schema grouping extraction.
///
/// Accepts PDF paths, raw PDF/image bytes, single image files, image directories, or image lists
/// via [`InputSource`].
pub fn extract_tables<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
) -> Result<ExtractionResult> {
    extract_tables_with_progress(source, config, |_, _, _| {})
}

/// Extract tables from a single PDF, image, or directory path using [`extract_tables`].
pub fn extract_pdf_tables(
    path: impl AsRef<Path>,
    config: &ExtractionConfig,
) -> Result<ExtractionResult> {
    extract_tables(InputSource::Path(path.as_ref().to_path_buf()), config)
}

/// Variant of [`extract_tables`] invoking `on_progress(completed, total, label)` per page/image.
pub fn extract_tables_with_progress<'a, F>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    on_progress: F,
) -> Result<ExtractionResult>
where
    F: FnMut(usize, usize, &str) + Send,
{
    extract_tables_with_progress_and_stem(source, config, None, on_progress)
}

/// Variant of [`extract_tables`] accepting a mid-page cooperative `cancel_check` hook.
pub fn extract_tables_with_cancel<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    cancel_check: CancelCheck<'_>,
) -> Result<ExtractionResult> {
    extract_tables_with_options(source, config, None, |_, _, _| {}, Some(cancel_check))
}

/// Variant of [`extract_tables_with_progress`] allowing callers to override the filename stem
/// used when writing `--debug-dir` overlay images.
pub fn extract_tables_with_progress_and_stem<'a, F>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    debug_stem_override: Option<&str>,
    on_progress: F,
) -> Result<ExtractionResult>
where
    F: FnMut(usize, usize, &str) + Send,
{
    extract_tables_with_options(source, config, debug_stem_override, on_progress, None)
}

/// Full-featured variant of [`extract_tables`] supporting custom debug stem, progress callbacks,
/// and cooperative mid-page `cancel_check` hooks.
pub fn extract_tables_with_options<'a, F>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    debug_stem_override: Option<&str>,
    mut on_progress: F,
    cancel_check: Option<CancelCheck<'_>>,
) -> Result<ExtractionResult>
where
    F: FnMut(usize, usize, &str) + Send,
{
    validate_pipeline_config(config)?;
    check_cancelled(cancel_check)?;

    let pre_resolved_acc =
        if config.strict_device && !matches!(config.device, DeviceMode::Cpu | DeviceMode::Auto) {
            Some(resolve_accelerator(
                config.device,
                config.gpu_id,
                config.strict_device,
                config.lang_dir.as_deref(),
            )?)
        } else {
            None
        };

    let keep_debug_images = config.debug_dir.is_some();
    if let Some(ref debug_dir) = config.debug_dir {
        std::fs::create_dir_all(debug_dir)?;
    }

    // 200-DPI grayscale fast path skips full RGB decode unless layout/OCR upgrades on demand.
    let use_digital_fast_path = config.text_source != TextSourceMode::Ocr
        && config.debug_dir.is_none()
        && config.dpi == 250
        && !config.denoise;

    let mut opened = open_input_pages_for_pipeline(
        source,
        config,
        use_digital_fast_path,
        use_digital_fast_path,
    )?;
    let total_pages = opened.total_pages();
    let selected_count = opened.selected_count();
    let total_steps = selected_count.max(1);
    let source_path = opened.source_path().to_path_buf();
    let debug_stem = safe_export_stem(debug_stem_override, &source_path);

    let ocr_candidate_count = match config.text_source {
        TextSourceMode::Native => 0,
        TextSourceMode::Ocr => selected_count,
        TextSourceMode::Auto => opened.estimated_ocr_pages(),
    };

    // Pure-digital inputs with `device=auto` and default layout never initialize ONNX Runtime
    // unless a page later escalates into visual layout or OCR.
    let defer_ort_probe = config.device == DeviceMode::Auto
        && !config.strict_device
        && ocr_candidate_count == 0
        && config.layout != LayoutMode::Always
        && config.text_source != TextSourceMode::Ocr;

    let mut warnings = Vec::new();
    let (accelerator, effective_workers) = if defer_ort_probe {
        let cpu_placeholder = ResolvedAccelerator {
            requested: DeviceMode::Auto,
            resolved_device: DeviceMode::Cpu,
            gpu_id: config.gpu_id,
            onnx_providers: vec![CPU_EP.to_owned()],
            onnx_primary_provider: CPU_EP.to_owned(),
            warnings: Vec::new(),
        };
        let eff = resolve_effective_workers(
            config,
            &cpu_placeholder,
            selected_count,
            ocr_candidate_count,
        );
        (PipelineAccelerator::deferred(config), eff)
    } else {
        let acc = match pre_resolved_acc {
            Some(ready) => ready,
            None => resolve_accelerator(
                config.device,
                config.gpu_id,
                config.strict_device,
                config.lang_dir.as_deref(),
            )?,
        };
        warnings.extend(acc.warnings.iter().cloned());
        let eff = resolve_effective_workers(config, &acc, selected_count, ocr_candidate_count);
        (PipelineAccelerator::from_ready(acc), eff)
    };

    let auto_lang_requested = is_auto_language(&config.ocr_lang);
    let auto_state = auto_lang_requested.then(|| Arc::new(AutoLangState::new()));
    let initial_resolved_lang = if ocr_candidate_count > 0 {
        let resolved =
            resolve_ocr_language_by_name(Some(&config.ocr_lang), config.lang_dir.as_deref())?;
        warnings.extend(resolved.warnings.iter().cloned());
        Some(resolved)
    } else {
        None
    };

    let default_is_rtl = initial_resolved_lang.as_ref().is_some_and(|r| r.rtl)
        || (!auto_lang_requested
            && is_rtl_language_in_dir(&config.ocr_lang, config.lang_dir.as_deref()));

    let ctx = PipelineContext {
        config,
        accelerator: &accelerator,
        max_side_len: compute_max_side_len(config.dpi),
        effective_workers,
        initial_resolved_lang,
        default_is_rtl,
        auto_state: auto_state.clone(),
        min_conf: (config.min_confidence.min(100) as f32) / 100.0,
        cancel_check,
    };

    let mut acc = ResultAccumulator::new(config, keep_debug_images, debug_stem);
    let mut seq_cursor = 0usize;

    // When `ocr_lang = "auto"` and OCR pages are expected, resolve and lock the document
    // script sequentially first so parallel workers never duplicate script-detection probes.
    let mut seq_scratch = BorderedScratch::default();
    let mut input_exhausted = false;
    if effective_workers > 1
        && let Some(ref auto) = ctx.auto_state
        && ocr_candidate_count > 0
    {
        while !auto.is_locked() {
            ctx.check_cancelled()?;
            let Some(next_res) = opened.next() else {
                input_exhausted = true;
                break;
            };
            let page = next_res?;
            let seq = seq_cursor;
            seq_cursor += 1;
            let keep_dbg = want_debug_for_seq(config, seq);
            let label = format!("Page {} (image {})", page.page_number, page.image_index + 1);
            let outcome = process_page(page, &ctx, keep_dbg, &mut seq_scratch)?;
            on_progress(seq + 1, total_steps.max(seq + 1), &label);
            acc.record_ordered(outcome)?;
        }
    }

    if !input_exhausted {
        if effective_workers <= 1 {
            for page_res in opened.by_ref() {
                ctx.check_cancelled()?;
                let page = page_res?;
                let seq = seq_cursor;
                seq_cursor += 1;
                let keep_dbg = want_debug_for_seq(config, seq);
                let label = format!("Page {} (image {})", page.page_number, page.image_index + 1);
                let outcome = process_page(page, &ctx, keep_dbg, &mut seq_scratch)?;
                on_progress(seq + 1, total_steps.max(seq + 1), &label);
                acc.record_ordered(outcome)?;
            }
        } else {
            run_bounded_parallel_window(
                &mut opened,
                &ctx,
                effective_workers,
                seq_cursor,
                total_steps,
                &mut on_progress,
                &mut acc,
                Some(seq_scratch),
            )?;
        }
    }

    warnings.extend(opened.take_warnings());

    if ctx.initial_resolved_lang.is_none() && !acc.ocr_page_set.is_empty() {
        let fallback_lang =
            resolve_ocr_language_by_name(Some(&config.ocr_lang), config.lang_dir.as_deref())?;
        warnings.extend(fallback_lang.warnings);
    }

    let detected_ocr_lang = if let Some(ref auto) = ctx.auto_state
        && acc.ocr_tables_count > 0
    {
        Some(auto.detected_code().unwrap_or_else(|| "en".to_owned()))
    } else {
        None
    };
    let ocr_lang_uncertain = ctx.auto_state.as_ref().is_some_and(|a| a.is_uncertain());

    let (groups, debug_images) = acc.finalize_groups_and_debug(config)?;

    for (&page_num, &deg) in &acc.rotated_pages {
        warnings.push(format!("Page {page_num}: auto-rotated {deg}°"));
    }

    let mut quality_failures = collect_quality_warnings(&acc.raw_tables, &groups, &mut warnings);
    let processed_pages: Vec<usize> = acc.processed_pages.into_iter().collect();

    let strict_err = if config.strict_verification {
        if groups.is_empty() {
            let msg = "No tables extracted from document.".to_owned();
            warnings.push(msg.clone());
            quality_failures.push(msg);
        }
        (!quality_failures.is_empty()).then(|| quality_failures.join("; "))
    } else {
        None
    };

    let (resolved_device, execution_provider) = accelerator.resolved_summary(&mut warnings);
    let result = ExtractionResult {
        source_pdf: source_path,
        backend: "opencv".to_owned(),
        resolved_device,
        execution_provider,
        total_pages,
        processed_pages,
        raw_tables: acc.raw_tables,
        groups,
        warnings,
        debug_images,
        default_utf8_bom: config.utf8_bom,
        default_formula_guard: config.formula_guard,
        default_csv_delimiter: config.csv_delimiter,
        default_normalize_numbers: config.normalize_numbers,
        native_text_pages: acc
            .native_text_page_set
            .difference(&acc.ocr_page_set)
            .count(),
        ocr_pages: acc.ocr_page_set.len(),
        layout_pages: acc.layout_page_set.len(),
        ocr_invoked_pages: acc.ocr_invoked_page_set.len(),
        ocr_token_count: acc.ocr_token_count,
        zero_table_fallback_pages: acc.zero_table_fallback_pages,
        borderless_prose_rejected: acc.borderless_prose_rejected,
        layout_label_counts: acc.layout_label_counts,
        detected_ocr_lang,
        ocr_lang_uncertain,
        rotated_pages: acc.rotated_pages,
    };

    if let Some(summary) = strict_err {
        return Err(PdfToCsvError::verification(
            format!("Strict verification failed: {summary}"),
            result,
            quality_failures,
        ));
    }

    Ok(result)
}

fn validate_pipeline_config(config: &ExtractionConfig) -> Result<()> {
    config.validate()?;
    if !config.backend.trim().eq_ignore_ascii_case("opencv") {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Unsupported backend {:?}; expected \"opencv\".",
            config.backend
        )));
    }
    Ok(())
}

/// Resolve bounded worker concurrency for CPU (`<= 4` auto) vs GPU (`1`).
pub(crate) fn resolve_effective_workers(
    config: &ExtractionConfig,
    accelerator: &ResolvedAccelerator,
    selected_count: usize,
    ocr_candidate_count: usize,
) -> usize {
    if config.workers == 1 || (selected_count <= 1 && config.pdf_mode != PdfMode::Embedded) {
        return 1;
    }
    if accelerator.use_gpu()
        && (ocr_candidate_count > 0
            || config.text_source != TextSourceMode::Native
            || config.layout == LayoutMode::Always
            || config.borderless_tables)
    {
        return 1;
    }
    if config.workers > 1 {
        return if config.pdf_mode == PdfMode::Embedded {
            config.workers
        } else {
            config.workers.min(selected_count.max(1))
        };
    }
    let auto_cap = detect_available_cpus().clamp(1, MAX_AUTO_CPU_WORKERS);
    if config.pdf_mode == PdfMode::Embedded {
        auto_cap
    } else {
        auto_cap.min(selected_count.max(1))
    }
}

fn want_debug_for_seq(config: &ExtractionConfig, seq_idx: usize) -> bool {
    config.debug_dir.is_some() && config.max_debug_pages.is_none_or(|cap| seq_idx < cap)
}

struct PipelineAccelerator<'a> {
    config: Option<&'a ExtractionConfig>,
    eager: Option<ResolvedAccelerator>,
    lazy: OnceLock<std::result::Result<ResolvedAccelerator, String>>,
}

impl<'a> PipelineAccelerator<'a> {
    fn from_ready(acc: ResolvedAccelerator) -> Self {
        Self {
            config: None,
            eager: Some(acc),
            lazy: OnceLock::new(),
        }
    }

    fn deferred(config: &'a ExtractionConfig) -> Self {
        Self {
            config: Some(config),
            eager: None,
            lazy: OnceLock::new(),
        }
    }

    fn resolve(&self) -> Result<&ResolvedAccelerator> {
        if let Some(ref acc) = self.eager {
            return Ok(acc);
        }
        let cfg = self
            .config
            .expect("deferred PipelineAccelerator always holds ExtractionConfig");
        let res = self.lazy.get_or_init(|| {
            resolve_accelerator(
                cfg.device,
                cfg.gpu_id,
                cfg.strict_device,
                cfg.lang_dir.as_deref(),
            )
            .map_err(|err| err.to_string())
        });
        match res {
            Ok(acc) => Ok(acc),
            Err(msg) => Err(PdfToCsvError::Runtime(msg.clone())),
        }
    }

    fn resolved_summary(self, warnings: &mut Vec<String>) -> (DeviceMode, String) {
        if let Some(acc) = self.eager {
            return (acc.resolved_device, acc.onnx_primary_provider);
        }
        if let Some(Ok(acc)) = self.lazy.into_inner() {
            warnings.extend(acc.warnings);
            return (acc.resolved_device, acc.onnx_primary_provider);
        }
        (DeviceMode::Cpu, CPU_EP.to_owned())
    }
}

struct PipelineContext<'a> {
    config: &'a ExtractionConfig,
    accelerator: &'a PipelineAccelerator<'a>,
    max_side_len: u32,
    effective_workers: usize,
    initial_resolved_lang: Option<ResolvedOcrLanguage>,
    default_is_rtl: bool,
    auto_state: Option<Arc<AutoLangState>>,
    min_conf: f32,
    cancel_check: Option<CancelCheck<'a>>,
}

impl<'a> PipelineContext<'a> {
    #[inline]
    fn check_cancelled(&self) -> Result<()> {
        check_cancelled(self.cancel_check)
    }

    fn with_auto_state(&self, auto_state: Option<Arc<AutoLangState>>) -> PipelineContext<'a> {
        PipelineContext {
            config: self.config,
            accelerator: self.accelerator,
            max_side_len: self.max_side_len,
            effective_workers: self.effective_workers,
            initial_resolved_lang: self.initial_resolved_lang.clone(),
            default_is_rtl: self.default_is_rtl,
            auto_state,
            min_conf: self.min_conf,
            cancel_check: self.cancel_check,
        }
    }
    fn resolve_effective_lang(&self) -> Result<ResolvedOcrLanguage> {
        if let Some(ref auto) = self.auto_state
            && auto.is_locked()
            && let Some(resolved) = auto.resolved_language()
        {
            return Ok(resolved);
        }
        if let Some(ref init) = self.initial_resolved_lang {
            return Ok(init.clone());
        }
        resolve_ocr_language_by_name(Some(&self.config.ocr_lang), self.config.lang_dir.as_deref())
    }

    fn resolve_rtl(&self) -> bool {
        if let Some(ref auto) = self.auto_state
            && let Some(resolved) = auto.resolved_language()
        {
            return resolved.rtl;
        }
        if let Some(ref init) = self.initial_resolved_lang {
            return init.rtl;
        }
        self.default_is_rtl
    }

    fn get_det_engine(&self, lang: &ResolvedOcrLanguage) -> Result<Arc<RapidOcrEngine>> {
        let acc = self.accelerator.resolve()?;
        let opts = OcrEngineOptions {
            strict_device: self.config.strict_device,
            workers: Some(self.effective_workers),
            intra_threads: None,
            use_cls: false,
            cls_model_path: None,
            max_side_len: self.max_side_len,
            min_confidence: 0.0,
            offline: None,
        };
        get_shared_ocr_engine_with_options(lang, acc, &opts)
    }

    fn auto_lang_options(&self, native_text_hint: String) -> AutoLangOptions {
        AutoLangOptions {
            lang_dir: self.config.lang_dir.clone(),
            hint: self.config.ocr_lang_hint.clone(),
            native_text_hint: (!native_text_hint.trim().is_empty()).then_some(native_text_hint),
            min_confidence: 0.0,
            workers: Some(self.effective_workers),
            strict_device: self.config.strict_device,
            use_cls: false,
            max_side_len: self.max_side_len,
            offline: None,
            split_wh_ratio: true,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct PageDiagnostics {
    layout_labels: BTreeMap<String, usize>,
    ocr_invoked: bool,
    ocr_token_count: usize,
    ocr_horiz_token_count: usize,
    ocr_vert_token_count: usize,
    zero_table_fallback: bool,
    borderless_prose_rejected: usize,
}

impl PageDiagnostics {
    fn record_layout_labels(&mut self, layout_res: &PageLayoutResult) {
        self.layout_labels.clear();
        for reg in &layout_res.regions {
            *self.layout_labels.entry(reg.label.clone()).or_insert(0) += 1;
        }
    }

    fn record_ocr_token_orientations(&mut self, tokens: &[OcrToken]) {
        for tok in tokens {
            let trimmed = tok.text.trim();
            if trimmed.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
                continue;
            }
            let w = tok.width();
            let h = tok.height();
            if !w.is_finite() || !h.is_finite() || w <= 6.0 || h <= 6.0 {
                continue;
            }
            if h >= 1.35 * w {
                self.ocr_vert_token_count += 1;
            } else if w >= 1.15 * h {
                self.ocr_horiz_token_count += 1;
            }
        }
    }

    fn ocr_tokens_predominantly_vertical(&self) -> bool {
        self.ocr_vert_token_count >= 4
            && self.ocr_vert_token_count >= 2 * self.ocr_horiz_token_count + 2
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[derive(Debug)]
struct PageOutcome {
    page_number: usize,
    image_index: usize,
    tables: Vec<ExtractedTable>,
    used_native: bool,
    layout_used: bool,
    rotated_angle: Option<i32>,
    debug_image: Option<RgbImage>,
    diagnostics: PageDiagnostics,
}

struct ResultAccumulator {
    debug_dir: Option<PathBuf>,
    max_debug_pages: Option<usize>,
    debug_image_format: DebugImageFormat,
    debug_max_width: Option<u32>,
    debug_stem: String,
    stream_grouper: Option<IncrementalTableGrouper>,
    deferred_debug_pages: Vec<(usize, usize, RgbImage, Vec<ExtractedTable>)>,
    debug_images: Vec<PathBuf>,
    processed_pages: BTreeSet<usize>,
    raw_tables: Vec<ExtractedTable>,
    rotated_pages: BTreeMap<usize, i32>,
    native_text_page_set: BTreeSet<usize>,
    ocr_page_set: BTreeSet<usize>,
    ocr_tables_count: usize,
    layout_page_set: BTreeSet<usize>,
    ocr_invoked_page_set: BTreeSet<usize>,
    ocr_token_count: usize,
    zero_table_fallback_pages: usize,
    borderless_prose_rejected: usize,
    layout_label_counts: BTreeMap<String, usize>,
}

impl ResultAccumulator {
    fn new(config: &ExtractionConfig, keep_debug_images: bool, debug_stem: String) -> Self {
        let use_stream_grouper = config.merge != MergeMode::All;
        Self {
            debug_dir: keep_debug_images
                .then(|| config.debug_dir.clone())
                .flatten(),
            max_debug_pages: config.max_debug_pages,
            debug_image_format: config.debug_image_format,
            debug_max_width: config.debug_max_width,
            debug_stem,
            stream_grouper: use_stream_grouper.then(|| IncrementalTableGrouper::new(config)),
            deferred_debug_pages: Vec::new(),
            debug_images: Vec::new(),
            processed_pages: BTreeSet::new(),
            raw_tables: Vec::new(),
            rotated_pages: BTreeMap::new(),
            native_text_page_set: BTreeSet::new(),
            ocr_page_set: BTreeSet::new(),
            ocr_tables_count: 0,
            layout_page_set: BTreeSet::new(),
            ocr_invoked_page_set: BTreeSet::new(),
            ocr_token_count: 0,
            zero_table_fallback_pages: 0,
            borderless_prose_rejected: 0,
            layout_label_counts: BTreeMap::new(),
        }
    }

    fn want_more_debug(&self) -> bool {
        let Some(_) = self.debug_dir else {
            return false;
        };
        let emitted = self.debug_images.len() + self.deferred_debug_pages.len();
        self.max_debug_pages.is_none_or(|cap| emitted < cap)
    }

    fn record_ordered(&mut self, mut outcome: PageOutcome) -> Result<()> {
        self.processed_pages.insert(outcome.page_number);
        if outcome.used_native {
            self.native_text_page_set.insert(outcome.page_number);
        } else {
            self.ocr_page_set.insert(outcome.page_number);
            self.ocr_tables_count += outcome.tables.len();
        }
        if outcome.layout_used {
            self.layout_page_set.insert(outcome.page_number);
        }
        if outcome.diagnostics.ocr_invoked {
            self.ocr_invoked_page_set.insert(outcome.page_number);
        }
        self.ocr_token_count += outcome.diagnostics.ocr_token_count;
        self.zero_table_fallback_pages += usize::from(outcome.diagnostics.zero_table_fallback);
        self.borderless_prose_rejected += outcome.diagnostics.borderless_prose_rejected;
        for (lbl, cnt) in outcome.diagnostics.layout_labels {
            *self.layout_label_counts.entry(lbl).or_insert(0) += cnt;
        }
        if let Some(deg) = outcome.rotated_angle
            && matches!(deg, 90 | 180 | 270)
        {
            self.rotated_pages.insert(outcome.page_number, deg);
        }

        sort_page_tables_for_grouping(&mut outcome.tables);
        for (idx, tbl) in outcome.tables.iter_mut().enumerate() {
            tbl.page_number = outcome.page_number;
            tbl.image_index = outcome.image_index;
            tbl.table_index_on_page = idx + 1;
        }
        for tbl in &outcome.tables {
            self.raw_tables.push(tbl.clone());
        }

        let can_debug = self.want_more_debug();
        if let Some(ref mut grouper) = self.stream_grouper {
            for tbl in &outcome.tables {
                grouper.add_table(tbl);
            }
            if can_debug
                && let Some(ref dbg_dir) = self.debug_dir
                && let Some(ref dbg_img) = outcome.debug_image
            {
                let out_path = write_debug_overlay_page(
                    dbg_img,
                    outcome.page_number,
                    outcome.image_index,
                    &outcome.tables,
                    grouper.groups(),
                    dbg_dir,
                    &self.debug_stem,
                    self.debug_image_format,
                    self.debug_max_width,
                )?;
                self.debug_images.push(out_path);
            }
        } else if self.want_more_debug()
            && let Some(dbg_img) = outcome.debug_image.take()
        {
            self.deferred_debug_pages.push((
                outcome.page_number,
                outcome.image_index,
                dbg_img,
                outcome.tables,
            ));
        }

        Ok(())
    }

    fn finalize_groups_and_debug(
        &mut self,
        config: &ExtractionConfig,
    ) -> Result<(Vec<TableGroup>, Vec<PathBuf>)> {
        if let Some(grouper) = self.stream_grouper.take() {
            return Ok((
                grouper.into_parts().0,
                std::mem::take(&mut self.debug_images),
            ));
        }
        let (groups, _) = group_tables(&self.raw_tables, config);
        if let Some(ref dbg_dir) = self.debug_dir {
            for (page_number, image_index, img, tables) in
                std::mem::take(&mut self.deferred_debug_pages)
            {
                let out_path = write_debug_overlay_page(
                    &img,
                    page_number,
                    image_index,
                    &tables,
                    &groups,
                    dbg_dir,
                    &self.debug_stem,
                    self.debug_image_format,
                    self.debug_max_width,
                )?;
                self.debug_images.push(out_path);
            }
        }
        Ok((groups, std::mem::take(&mut self.debug_images)))
    }
}

fn sort_page_tables_for_grouping(tables: &mut [ExtractedTable]) {
    if tables.len() <= 1 {
        return;
    }
    tables.sort_by(|a, b| {
        let ya = a.bbox.map_or(a.table_index_on_page as f32, |bb| bb.y1);
        let yb = b.bbox.map_or(b.table_index_on_page as f32, |bb| bb.y1);
        ya.total_cmp(&yb)
            .then_with(|| a.table_index_on_page.cmp(&b.table_index_on_page))
    });
}

struct WorkerCompletionGuard {
    tx: Option<mpsc::Sender<(usize, Result<PageOutcome>)>>,
    seq: usize,
}

impl WorkerCompletionGuard {
    fn new(tx: mpsc::Sender<(usize, Result<PageOutcome>)>, seq: usize) -> Self {
        Self { tx: Some(tx), seq }
    }

    fn finish(mut self, out: Result<PageOutcome>) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send((self.seq, out));
        }
    }
}

impl Drop for WorkerCompletionGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send((
                self.seq,
                Err(PdfToCsvError::Runtime(format!(
                    "Worker task panicked while processing page index {}.",
                    self.seq
                ))),
            ));
        }
    }
}

struct BorderedScratchGuard<'a> {
    pool: &'a Mutex<Vec<BorderedScratch>>,
    scratch: Option<BorderedScratch>,
}

impl<'a> BorderedScratchGuard<'a> {
    fn acquire(pool: &'a Mutex<Vec<BorderedScratch>>) -> Self {
        let scratch = pool
            .lock()
            .ok()
            .and_then(|mut guard| guard.pop())
            .unwrap_or_default();
        Self {
            pool,
            scratch: Some(scratch),
        }
    }

    fn as_mut(&mut self) -> &mut BorderedScratch {
        self.scratch.as_mut().expect("scratch present until drop")
    }
}

impl Drop for BorderedScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.scratch.take()
            && let Ok(mut guard) = self.pool.lock()
        {
            guard.push(scratch);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bounded_parallel_window<I, F>(
    opened: &mut I,
    ctx: &PipelineContext<'_>,
    effective_workers: usize,
    start_seq: usize,
    total_steps: usize,
    on_progress: &mut F,
    acc: &mut ResultAccumulator,
    initial_scratch: Option<BorderedScratch>,
) -> Result<()>
where
    I: Iterator<Item = Result<PageImage>>,
    F: FnMut(usize, usize, &str),
{
    let scratch_pool = Mutex::new({
        let mut init = Vec::with_capacity(effective_workers);
        if let Some(s) = initial_scratch {
            init.push(s);
        }
        init
    });
    run_bounded_parallel_window_with(
        opened,
        ctx,
        effective_workers,
        start_seq,
        total_steps,
        on_progress,
        acc,
        |page, ctx, keep_dbg| {
            let mut guard = BorderedScratchGuard::acquire(&scratch_pool);
            process_page(page, ctx, keep_dbg, guard.as_mut())
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_bounded_parallel_window_with<I, F, W>(
    opened: &mut I,
    ctx: &PipelineContext<'_>,
    effective_workers: usize,
    start_seq: usize,
    total_steps: usize,
    on_progress: &mut F,
    acc: &mut ResultAccumulator,
    worker_fn: W,
) -> Result<()>
where
    I: Iterator<Item = Result<PageImage>>,
    F: FnMut(usize, usize, &str),
    W: Fn(PageImage, &PipelineContext<'_>, bool) -> Result<PageOutcome> + Sync,
{
    let (tx, rx) = mpsc::channel::<(usize, Result<PageOutcome>)>();
    let mut next_submit = start_seq;
    let mut next_drain = start_seq;
    let mut completed = start_seq;
    let mut in_flight = 0usize;
    let mut exhausted = false;
    let mut first_err: Option<PdfToCsvError> = None;
    let mut reorder_buf: BTreeMap<usize, PageOutcome> = BTreeMap::new();
    let worker_ref = &worker_fn;

    rayon::in_place_scope(|scope| {
        loop {
            // Keep at most `effective_workers` pages in flight so memory stays bounded.
            while in_flight < effective_workers && !exhausted && first_err.is_none() {
                if let Err(err) = ctx.check_cancelled() {
                    first_err = Some(err);
                    break;
                }
                match opened.next() {
                    None => exhausted = true,
                    Some(Err(err)) => first_err = Some(err),
                    Some(Ok(page)) => {
                        let seq = next_submit;
                        next_submit += 1;
                        let keep_dbg = want_debug_for_seq(ctx.config, seq);
                        let guard = WorkerCompletionGuard::new(tx.clone(), seq);
                        in_flight += 1;
                        scope.spawn(move |_| {
                            let out = worker_ref(page, ctx, keep_dbg);
                            guard.finish(out);
                        });
                    }
                }
            }

            if in_flight == 0 {
                break;
            }

            let Ok((seq, out_res)) = rx.recv() else {
                break;
            };
            in_flight -= 1;

            match out_res {
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Ok(outcome) => {
                    if first_err.is_none() {
                        completed += 1;
                        let label = format!(
                            "Page {} (image {})",
                            outcome.page_number,
                            outcome.image_index + 1
                        );
                        on_progress(completed, total_steps.max(completed), &label);
                        reorder_buf.insert(seq, outcome);
                    }
                }
            }

            if first_err.is_none() {
                while let Some(ready) = reorder_buf.remove(&next_drain) {
                    if let Err(err) = acc.record_ordered(ready) {
                        first_err = Some(err);
                        break;
                    }
                    next_drain += 1;
                }
            }
        }
    });

    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(())
}

fn collect_quality_warnings(
    raw_tables: &[ExtractedTable],
    groups: &[TableGroup],
    warnings: &mut Vec<String>,
) -> Vec<String> {
    let mut quality_failures = Vec::new();
    for tbl in raw_tables {
        let (Some(det_cells), Some(pop_cells), Some(det_rows)) = (
            tbl.detected_grid_cells,
            tbl.ocr_populated_cells,
            tbl.detected_grid_rows,
        ) else {
            continue;
        };
        if det_cells < 6 {
            continue;
        }
        let fill_ratio = pop_cells as f64 / det_cells as f64;
        if tbl.dropped_empty_rows >= 1 {
            let msg = format!(
                "Page {} table {}: {} of {} detected grid row(s) returned empty OCR text and were omitted (OCR filled {}/{} cells, {:.0}%).",
                tbl.page_number,
                tbl.table_index_on_page,
                tbl.dropped_empty_rows,
                det_rows,
                pop_cells,
                det_cells,
                fill_ratio * 100.0
            );
            warnings.push(msg.clone());
            quality_failures.push(msg);
        } else if fill_ratio < MIN_BORDERED_OCR_FILL_RATIO {
            let msg = format!(
                "Page {} table {}: OCR filled only {}/{} detected grid cells ({:.0}%); verify scan contrast or missing entries.",
                tbl.page_number,
                tbl.table_index_on_page,
                pop_cells,
                det_cells,
                fill_ratio * 100.0
            );
            warnings.push(msg.clone());
            quality_failures.push(msg);
        }
    }

    for group in groups {
        let Some(ref conf_grid) = group.cell_confidences else {
            continue;
        };
        let total_cells = group.rows.len() * group.schema.num_columns;
        let populated = group
            .rows
            .iter()
            .flat_map(|row| row.iter())
            .filter(|cell| !cell.trim().is_empty())
            .count();
        let confs: Vec<f64> = conf_grid
            .iter()
            .flat_map(|row| row.iter().flatten())
            .map(|&v| f64::from(v))
            .collect();
        if confs.len() >= 4 {
            let mean_conf = confs.iter().sum::<f64>() / confs.len() as f64;
            let low_70 = confs.iter().filter(|&&c| c < 0.70).count();
            let low_75 = confs.iter().filter(|&&c| c < 0.75).count();
            if mean_conf < 0.75 || (low_70 >= 2 && (low_70 as f64 / confs.len() as f64) >= 0.15) {
                let msg = format!(
                    "Table '{}' has {} low-confidence OCR cell(s) (mean confidence {:.0}%); review low-confidence cells.",
                    group.slug,
                    low_75,
                    mean_conf * 100.0
                );
                warnings.push(msg.clone());
                quality_failures.push(msg);
            }
        }
        if total_cells >= 8 && (populated as f64 / total_cells as f64) < 0.45 {
            let msg = format!(
                "Table '{}' is sparsely populated ({}/{} cells); verify scan contrast or try adjusting DPI / borderless settings.",
                group.slug, populated, total_cells
            );
            warnings.push(msg.clone());
            quality_failures.push(msg);
        }
    }

    quality_failures
}

// ============================================================================
// Per-page orchestration (Categories 1/2 Digital, 3 Hybrid, 4 Scanned/Image)
// ============================================================================

trait PageFlowOps {
    fn predict_orientation(
        &self,
        rgb: &RgbImage,
        ctx: &PipelineContext<'_>,
    ) -> Result<OrientationPrediction>;

    fn detect_layout(&self, rgb: &RgbImage, ctx: &PipelineContext<'_>) -> Result<PageLayoutResult>;

    #[allow(clippy::too_many_arguments)]
    fn dispatch_selective_ocr(
        &self,
        work_page: &PageImage,
        ctx: &PipelineContext<'_>,
        grids: &[DetectedGrid],
        detect_borderless: bool,
        crop_box: Option<RoiRect>,
        orientation_probe: Option<&mut Option<i32>>,
        cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    ) -> Result<Vec<OcrToken>> {
        RealLayoutOcrOps.dispatch_selective_ocr(
            work_page,
            ctx,
            grids,
            detect_borderless,
            crop_box,
            orientation_probe,
            cached_upgrade,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_regions(
        &self,
        work_page: &PageImage,
        work_gray: &GrayImage,
        ctx: &PipelineContext<'_>,
        layout_res: &PageLayoutResult,
        bordered_grids: &[DetectedGrid],
        use_native_layer: bool,
        allow_ocr: bool,
        orientation_probe: Option<&mut Option<i32>>,
        diag: &mut PageDiagnostics,
        scratch: &mut BorderedScratch,
    ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)>;
}

struct PageFlowOcrAdapter<'a, O: PageFlowOps + ?Sized>(&'a O);

impl<O: PageFlowOps + ?Sized> LayoutOcrOps for PageFlowOcrAdapter<'_, O> {
    fn dispatch_selective_ocr(
        &self,
        work_page: &PageImage,
        ctx: &PipelineContext<'_>,
        grids: &[DetectedGrid],
        detect_borderless: bool,
        crop_box: Option<RoiRect>,
        orientation_probe: Option<&mut Option<i32>>,
        cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    ) -> Result<Vec<OcrToken>> {
        self.0.dispatch_selective_ocr(
            work_page,
            ctx,
            grids,
            detect_borderless,
            crop_box,
            orientation_probe,
            cached_upgrade,
        )
    }
}

struct RealPageFlowOps;

impl PageFlowOps for RealPageFlowOps {
    fn predict_orientation(
        &self,
        rgb: &RgbImage,
        ctx: &PipelineContext<'_>,
    ) -> Result<OrientationPrediction> {
        let ori_clf = get_shared_orientation_classifier_for_workers(
            ctx.config.lang_dir.as_deref(),
            ctx.config.ori_model_path.as_deref(),
            Some(ctx.effective_workers),
            None,
        )?;
        ori_clf.predict(rgb)
    }

    fn detect_layout(&self, rgb: &RgbImage, ctx: &PipelineContext<'_>) -> Result<PageLayoutResult> {
        let detector = get_shared_layout_detector_for_workers(
            ctx.accelerator.resolve()?,
            ctx.config.strict_device,
            ctx.config.lang_dir.as_deref(),
            ctx.config.layout_model_path.as_deref(),
            Some(ctx.effective_workers),
            None,
        )?;
        detector.detect(rgb, ctx.config.layout_score_threshold)
    }

    fn extract_regions(
        &self,
        work_page: &PageImage,
        work_gray: &GrayImage,
        ctx: &PipelineContext<'_>,
        layout_res: &PageLayoutResult,
        bordered_grids: &[DetectedGrid],
        use_native_layer: bool,
        allow_ocr: bool,
        orientation_probe: Option<&mut Option<i32>>,
        diag: &mut PageDiagnostics,
        scratch: &mut BorderedScratch,
    ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
        extract_layout_regions_and_grids_with_ops(
            work_page,
            work_gray,
            ctx,
            layout_res,
            bordered_grids,
            use_native_layer,
            allow_ocr,
            orientation_probe,
            diag,
            scratch,
            &RealLayoutOcrOps,
        )
    }
}

fn process_page(
    page: PageImage,
    ctx: &PipelineContext<'_>,
    keep_debug: bool,
    scratch: &mut BorderedScratch,
) -> Result<PageOutcome> {
    process_page_with_ops(page, ctx, keep_debug, scratch, &RealPageFlowOps)
}

fn process_page_with_ops<O: PageFlowOps>(
    page: PageImage,
    ctx: &PipelineContext<'_>,
    keep_debug: bool,
    scratch: &mut BorderedScratch,
    ops: &O,
) -> Result<PageOutcome> {
    ctx.check_cancelled()?;
    let page_number = page.page_number;
    let image_index = page.image_index;
    let config = ctx.config;

    let allow_ocr = config.text_source != TextSourceMode::Native;
    let mut use_native_layer = config.text_source != TextSourceMode::Ocr
        && page.has_native_text
        && page.native_tokens.as_ref().is_some_and(|t| !t.is_empty());

    if !allow_ocr && !use_native_layer {
        let mut kept_page = page;
        if !is_blank_page_gray(get_page_gray(&kept_page).as_ref()) {
            kept_page = preprocess_page(kept_page, config);
        }
        if keep_debug {
            ensure_page_rgb_from_gray(&mut kept_page);
        }
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: Vec::new(),
            used_native: true,
            layout_used: false,
            rotated_angle: None,
            debug_image: keep_debug.then_some(kept_page.image),
            diagnostics: PageDiagnostics::default(),
        });
    }

    // Categories 1 & 2: Pure-digital native PDF page.
    if use_native_layer && page.source_mode == PageSourceMode::Render && !page.has_raster_scan {
        let mut work_page = preprocess_page(page, config);
        let mut diag = PageDiagnostics::default();
        let tables;
        let used_native;
        let layout_used;

        let (bordered_grids, need_layout) = {
            let work_gray = get_page_gray(&work_page);
            let grids = detect_bordered_tables_with_scratch(work_gray.as_ref(), 1, 2, scratch);
            let native_tokens = work_page.native_tokens.as_deref().unwrap_or(&[]);
            let run_layout = should_run_digital_layout(
                &work_page,
                config,
                &grids,
                native_tokens,
                work_gray.as_ref(),
            );
            (grids, run_layout)
        };

        if !need_layout {
            let native_tokens = work_page.native_tokens.as_deref().unwrap_or(&[]);
            layout_used = false;
            used_native = true;
            if bordered_grids.is_empty() {
                tables = Vec::new();
            } else {
                let mut sorted_grids = bordered_grids;
                sorted_grids.sort_by_key(|g| (g.y1, g.x1));
                let rtl = ctx.resolve_rtl();
                let mut fast = Vec::new();
                for grid in &sorted_grids {
                    let opts = MapTableOptions {
                        table_idx: fast.len() + 1,
                        backend_name: "opencv",
                        min_confidence: ctx.min_conf,
                        implicit_rows: config.implicit_rows,
                        rtl,
                        track_cell_confidences: false,
                        filter_borderless_prose: true,
                    };
                    if let Some(tbl) =
                        map_tokens_to_table_with_options(native_tokens, grid, &work_page, &opts)
                    {
                        fast.push(tbl);
                    }
                }
                tables = fast;
            }
        } else {
            ensure_page_rgb_from_gray(&mut work_page);
            ctx.check_cancelled()?;
            let layout_res = ops.detect_layout(&work_page.image, ctx)?;
            diag.record_layout_labels(&layout_res);
            layout_used = true;
            let work_gray = get_page_gray(&work_page);
            let (extracted, any_ocr_ran, _) = ops.extract_regions(
                &work_page,
                work_gray.as_ref(),
                ctx,
                &layout_res,
                &bordered_grids,
                true,
                allow_ocr,
                None,
                &mut diag,
                scratch,
            )?;
            tables = extracted;
            used_native = !allow_ocr || !any_ocr_ran;
        }

        if keep_debug {
            ensure_page_rgb_from_gray(&mut work_page);
        }
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables,
            used_native,
            layout_used,
            rotated_angle: None,
            debug_image: keep_debug.then_some(work_page.image),
            diagnostics: diag,
        });
    }

    // Category 3: Hybrid native text + raster scan.
    if use_native_layer {
        let mut work_page = preprocess_page(page, config);
        if !work_page.has_native_text || work_page.native_tokens.as_ref().is_none_or(Vec::is_empty)
        {
            if !allow_ocr {
                if keep_debug {
                    ensure_page_rgb_from_gray(&mut work_page);
                }
                let rotated_angle = matches!(work_page.rotation_angle, 90 | 180 | 270)
                    .then_some(work_page.rotation_angle);
                return Ok(PageOutcome {
                    page_number,
                    image_index,
                    tables: Vec::new(),
                    used_native: true,
                    layout_used: false,
                    rotated_angle,
                    debug_image: keep_debug.then_some(work_page.image),
                    diagnostics: PageDiagnostics::default(),
                });
            }
            return extract_scanned_with_layout_with_ops(
                work_page, ctx, allow_ocr, true, keep_debug, scratch, ops,
            );
        }

        let mut diag = PageDiagnostics::default();
        ensure_page_rgb_from_gray(&mut work_page);
        ctx.check_cancelled()?;
        let mut layout_res = ops.detect_layout(&work_page.image, ctx)?;
        diag.record_layout_labels(&layout_res);
        let layout_used = true;
        let mut bordered_grids =
            detect_bordered_tables_with_scratch(get_page_gray(&work_page).as_ref(), 1, 2, scratch);

        let has_native_populated_table = {
            let native_tokens = work_page.native_tokens.as_deref().unwrap_or(&[]);
            let effective_pics =
                filter_effective_pictures(&layout_res.pictures, work_page.width, work_page.height);
            let table_boxes = regions_to_boxes(&layout_res.tables);
            let pic_boxes = regions_to_boxes(&effective_pics);
            let vetoed =
                filter_bordered_grids_by_layout(bordered_grids.clone(), &table_boxes, &pic_boxes);
            let roi_pad = (LAYOUT_ROI_MIN_PAD_PX as f64).max(
                (LAYOUT_ROI_PAD_RATIO * f64::from(work_page.width.min(work_page.height))).round(),
            ) as u32;
            let mut has_native_roi = false;
            for reg in &layout_res.tables {
                let Some((rx1, ry1, rx2, ry2)) =
                    build_padded_roi_rect(reg, roi_pad, work_page.width, work_page.height)
                else {
                    continue;
                };
                let roi_native: Vec<&OcrToken> = native_tokens
                    .iter()
                    .filter(|t| {
                        t.cx() >= rx1 as f32
                            && t.cx() <= rx2 as f32
                            && t.cy() >= ry1 as f32
                            && t.cy() <= ry2 as f32
                    })
                    .collect();
                let roi_reg_box = (rx1 as f32, ry1 as f32, rx2 as f32, ry2 as f32);
                let roi_grids: Vec<&DetectedGrid> = vetoed
                    .iter()
                    .filter(|g| grid_box_coverage(g, roi_reg_box) >= LAYOUT_GRID_MATCH_COVERAGE)
                    .collect();
                if roi_has_native_population(&roi_native, &roi_grids) {
                    has_native_roi = true;
                    break;
                }
            }
            let has_native_grid = vetoed
                .iter()
                .any(|g| count_populated_grid_cells(g, native_tokens) >= 2);
            has_native_roi || has_native_grid
        };

        let mut ori_confident = true;
        let mut ori_needs_verify = false;
        let mut rotated_initially = false;
        let mut orig_hybrid: Option<(
            PageImage,
            PageLayoutResult,
            Vec<DetectedGrid>,
            bool,
            PageDiagnostics,
        )> = None;
        if !has_native_populated_table
            && config.auto_rotate
            && work_page.rotation_angle == 0
            && allow_ocr
        {
            ctx.check_cancelled()?;
            let pred = ops.predict_orientation(&work_page.image, ctx)?;
            if pred.confidence >= ORI_CONFIDENCE_THRESHOLD {
                if pred.angle_deg != 0 && matches!(pred.rotate_cw_to_upright, 90 | 180 | 270) {
                    orig_hybrid = Some((
                        work_page.clone(),
                        layout_res.clone(),
                        bordered_grids.clone(),
                        use_native_layer,
                        diag.clone(),
                    ));
                    work_page =
                        rotate_and_deskew_page(work_page, pred.rotate_cw_to_upright, config)?;
                    rotated_initially = true;
                    if pred.confidence < ORI_ROTATE_HIGH_CONF_THRESHOLD {
                        ori_needs_verify = true;
                    }
                    ctx.check_cancelled()?;
                    diag.reset();
                    layout_res = ops.detect_layout(&work_page.image, ctx)?;
                    diag.record_layout_labels(&layout_res);
                    bordered_grids = detect_bordered_tables_with_scratch(
                        get_page_gray(&work_page).as_ref(),
                        1,
                        2,
                        scratch,
                    );
                    use_native_layer = false;
                }
            } else {
                ori_confident = false;
            }
        }

        let vetoed_for_fallback = {
            let effective_pics =
                filter_effective_pictures(&layout_res.pictures, work_page.width, work_page.height);
            filter_bordered_grids_by_layout(
                bordered_grids.clone(),
                &regions_to_boxes(&layout_res.tables),
                &regions_to_boxes(&effective_pics),
            )
        };
        let native_len = work_page.native_tokens.as_ref().map_or(0, Vec::len);
        if !ori_confident
            && config.auto_rotate
            && work_page.rotation_angle == 0
            && allow_ocr
            && layout_res.tables.is_empty()
            && vetoed_for_fallback.is_empty()
            && native_len < 12
        {
            return run_ocr_orientation_fallback_with_ops(
                work_page,
                ctx,
                &layout_res,
                &bordered_grids,
                layout_used,
                keep_debug,
                diag,
                scratch,
                ops,
            );
        }

        let orig_input = orig_hybrid.take().map(
            |(orig_page, orig_layout, orig_grids, orig_use_native, _orig_pre_diag)| {
                OrigFallbackInput {
                    page_raw: orig_page,
                    preprocess: false,
                    gray: None,
                    layout: Some(orig_layout),
                    grids: Some(orig_grids),
                    use_native: orig_use_native,
                    allow_zero_table_fallback: !has_native_populated_table,
                }
            },
        );
        let work_gray = get_page_gray(&work_page).into_owned();
        return extract_oriented_layout_and_fallback_with_ops(
            work_page,
            work_gray,
            ctx,
            layout_res,
            bordered_grids,
            use_native_layer,
            allow_ocr,
            ori_confident,
            ori_needs_verify,
            rotated_initially,
            !has_native_populated_table,
            layout_used,
            keep_debug,
            diag,
            orig_input,
            scratch,
            ops,
        );
    }

    // Category 4: Scanned PDF / Image / Forced OCR.
    extract_scanned_with_layout_with_ops(page, ctx, allow_ocr, false, keep_debug, scratch, ops)
}

struct OrigFallbackInput {
    page_raw: PageImage,
    preprocess: bool,
    gray: Option<GrayImage>,
    layout: Option<PageLayoutResult>,
    grids: Option<Vec<DetectedGrid>>,
    use_native: bool,
    allow_zero_table_fallback: bool,
}

#[allow(clippy::too_many_arguments)]
fn extract_oriented_layout_and_fallback_with_ops<O: PageFlowOps>(
    work_page: PageImage,
    work_gray: GrayImage,
    ctx: &PipelineContext<'_>,
    layout_res: PageLayoutResult,
    bordered_grids: Vec<DetectedGrid>,
    use_native_layer: bool,
    allow_ocr: bool,
    ori_confident: bool,
    ori_needs_verify: bool,
    rotated_initially: bool,
    allow_zero_table_fallback: bool,
    layout_used: bool,
    keep_debug: bool,
    mut diag: PageDiagnostics,
    orig: Option<OrigFallbackInput>,
    scratch: &mut BorderedScratch,
    ops: &O,
) -> Result<PageOutcome> {
    let page_number = work_page.page_number;
    let image_index = work_page.image_index;
    let config = ctx.config;

    let mut probe_rot = if config.auto_rotate
        && ((!ori_confident && work_page.rotation_angle == 0) || ori_needs_verify)
    {
        Some(None)
    } else {
        None
    };
    let rot_auto = if rotated_initially {
        AutoLangState::clone_tentative(ctx.auto_state.as_ref())
    } else {
        ctx.auto_state.clone()
    };
    let mut tentative_auto = rot_auto.clone();
    let rot_ctx = ctx.with_auto_state(rot_auto);
    let (mut extracted, mut any_ocr_ran, detected_rot) = ops.extract_regions(
        &work_page,
        &work_gray,
        &rot_ctx,
        &layout_res,
        &bordered_grids,
        use_native_layer,
        allow_ocr,
        probe_rot.as_mut(),
        &mut diag,
        scratch,
    )?;

    let mut probe_ran_fallback = false;
    let mut probe_fallback_override: Option<(Option<i32>, Option<RgbImage>)> = None;
    if let Some(rot_cw) = detected_rot {
        let probe_can_fallback =
            rotated_initially && (work_page.rotation_angle + rot_cw).rem_euclid(360) != 0;
        let probe_auto = if probe_can_fallback {
            AutoLangState::clone_tentative(ctx.auto_state.as_ref())
        } else {
            ctx.auto_state.clone()
        };
        let probe_ctx = ctx.with_auto_state(probe_auto.clone());
        let probe_outcome = finish_after_probe_rotation_with_ops(
            work_page.clone(),
            rot_cw,
            &probe_ctx,
            allow_ocr,
            keep_debug,
            scratch,
            ops,
        )?;
        if !probe_outcome.tables.is_empty() || !probe_can_fallback {
            AutoLangState::commit_tentative(ctx.auto_state.as_ref(), probe_auto.as_ref());
            return Ok(probe_outcome);
        }
        probe_ran_fallback = true;
        tentative_auto = probe_auto;
        extracted.clear();
        any_ocr_ran = true;
        diag = probe_outcome.diagnostics;
        probe_fallback_override = Some((probe_outcome.rotated_angle, probe_outcome.debug_image));
    }

    let sideways_misoriented = rotated_initially
        && orig.is_some()
        && matches!(work_page.rotation_angle, 90 | 270)
        && diag.ocr_tokens_predominantly_vertical();

    if !extracted.is_empty() && !sideways_misoriented {
        AutoLangState::commit_tentative(ctx.auto_state.as_ref(), tentative_auto.as_ref());
        let used_native = !allow_ocr || (use_native_layer && !any_ocr_ran);
        let (rotated_angle, debug_image) = probe_fallback_override.unwrap_or_else(|| {
            (
                matches!(work_page.rotation_angle, 90 | 180 | 270)
                    .then_some(work_page.rotation_angle),
                keep_debug.then_some(work_page.image),
            )
        });
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: extracted,
            used_native,
            layout_used,
            rotated_angle,
            debug_image,
            diagnostics: diag,
        });
    }

    // If `doc_ori` rotated the page and layout/extraction yielded 0 tables — or a 90°/270°
    // turn produced predominantly vertical OCR tokens — verify the original upright 0° page
    // first before committing the sideways result.
    if rotated_initially
        && (extracted.is_empty() || sideways_misoriented)
        && let Some(orig_in) = orig
    {
        ctx.check_cancelled()?;
        let mut rot_diag_snapshot = diag.clone();
        diag.reset();
        let orig_auto = AutoLangState::clone_tentative(ctx.auto_state.as_ref());
        let orig_ctx = ctx.with_auto_state(orig_auto.clone());

        let orig_page = if orig_in.preprocess {
            preprocess_page(orig_in.page_raw, config)
        } else {
            orig_in.page_raw
        };
        let eff_orig_gray = orig_in
            .gray
            .unwrap_or_else(|| get_page_gray(&orig_page).into_owned());
        let mut eff_orig_layout = orig_in.layout;
        let orig_is_blank = is_blank_page_gray(&eff_orig_gray);
        let mut orig_ocr = false;
        if eff_orig_layout.is_some() || !orig_is_blank {
            let layout_ref = match eff_orig_layout {
                Some(ref layout) => {
                    diag.record_layout_labels(layout);
                    layout
                }
                None => {
                    ctx.check_cancelled()?;
                    let detected = ops.detect_layout(&orig_page.image, &orig_ctx)?;
                    diag.record_layout_labels(&detected);
                    eff_orig_layout.insert(detected)
                }
            };
            let eff_orig_grids = orig_in.grids.unwrap_or_else(|| {
                detect_bordered_tables_with_scratch(&eff_orig_gray, 1, 2, scratch)
            });
            let (orig_extracted, orig_any_ocr, _) = ops.extract_regions(
                &orig_page,
                &eff_orig_gray,
                &orig_ctx,
                layout_ref,
                &eff_orig_grids,
                orig_in.use_native,
                allow_ocr,
                None,
                &mut diag,
                scratch,
            )?;
            orig_ocr = orig_any_ocr;
            if !orig_extracted.is_empty() && !diag.ocr_tokens_predominantly_vertical() {
                AutoLangState::commit_tentative(ctx.auto_state.as_ref(), orig_auto.as_ref());
                let used_native = !allow_ocr || (orig_in.use_native && !orig_ocr);
                return Ok(PageOutcome {
                    page_number,
                    image_index,
                    tables: orig_extracted,
                    used_native,
                    layout_used,
                    rotated_angle: None,
                    debug_image: keep_debug.then_some(orig_page.image),
                    diagnostics: diag,
                });
            }
        }

        let mut orig_diag_snapshot = diag.clone();
        let mut deferred_sideways_fallback: Option<Vec<ExtractedTable>> = None;
        if !probe_ran_fallback
            && !sideways_misoriented
            && extracted.is_empty()
            && allow_zero_table_fallback
            && allow_ocr
            && config.borderless_tables
            && layout_res.tables.is_empty()
        {
            diag = rot_diag_snapshot.clone();
            let rot_fb_ctx = ctx.with_auto_state(tentative_auto.clone());
            let rot_fallback = extract_zero_table_borderless_fallback_with_ops(
                &work_page,
                &work_gray,
                &rot_fb_ctx,
                &layout_res,
                &mut diag,
                &PageFlowOcrAdapter(ops),
            )?;
            let fb_sideways = matches!(work_page.rotation_angle, 90 | 270)
                && diag.ocr_tokens_predominantly_vertical();
            if !rot_fallback.is_empty() && !fb_sideways {
                AutoLangState::commit_tentative(ctx.auto_state.as_ref(), tentative_auto.as_ref());
                let rotated_angle = matches!(work_page.rotation_angle, 90 | 180 | 270)
                    .then_some(work_page.rotation_angle);
                return Ok(PageOutcome {
                    page_number,
                    image_index,
                    tables: rot_fallback,
                    used_native: false,
                    layout_used,
                    rotated_angle,
                    debug_image: keep_debug.then_some(work_page.image),
                    diagnostics: diag,
                });
            }
            if !rot_fallback.is_empty() {
                deferred_sideways_fallback = Some(rot_fallback);
            }
            rot_diag_snapshot = diag.clone();
        }

        if let Some(ref orig_layout) = eff_orig_layout
            && !orig_is_blank
            && orig_in.allow_zero_table_fallback
            && allow_ocr
            && config.borderless_tables
            && orig_layout.tables.is_empty()
        {
            diag = orig_diag_snapshot.clone();
            let orig_fallback = extract_zero_table_borderless_fallback_with_ops(
                &orig_page,
                &eff_orig_gray,
                &orig_ctx,
                orig_layout,
                &mut diag,
                &PageFlowOcrAdapter(ops),
            )?;
            orig_diag_snapshot = diag.clone();
            orig_ocr |= orig_diag_snapshot.ocr_invoked;
            if !orig_fallback.is_empty() && !diag.ocr_tokens_predominantly_vertical() {
                AutoLangState::commit_tentative(ctx.auto_state.as_ref(), orig_auto.as_ref());
                return Ok(PageOutcome {
                    page_number,
                    image_index,
                    tables: orig_fallback,
                    used_native: false,
                    layout_used,
                    rotated_angle: None,
                    debug_image: keep_debug.then_some(orig_page.image),
                    diagnostics: diag,
                });
            }
        }

        if let Some(fb_tables) = deferred_sideways_fallback {
            extracted = fb_tables;
            any_ocr_ran = true;
        }

        let rot_is_sideways_vertical = matches!(work_page.rotation_angle, 90 | 270)
            && rot_diag_snapshot.ocr_tokens_predominantly_vertical();
        if !extracted.is_empty() || (!orig_ocr && !rot_is_sideways_vertical) {
            diag = rot_diag_snapshot;
            AutoLangState::commit_tentative(ctx.auto_state.as_ref(), tentative_auto.as_ref());
            let used_native = !allow_ocr || (use_native_layer && !any_ocr_ran && !diag.ocr_invoked);
            let (rotated_angle, debug_image) = probe_fallback_override.unwrap_or_else(|| {
                (
                    matches!(work_page.rotation_angle, 90 | 180 | 270)
                        .then_some(work_page.rotation_angle),
                    keep_debug.then_some(work_page.image),
                )
            });
            return Ok(PageOutcome {
                page_number,
                image_index,
                tables: extracted,
                used_native,
                layout_used,
                rotated_angle,
                debug_image,
                diagnostics: diag,
            });
        }

        AutoLangState::commit_tentative(ctx.auto_state.as_ref(), orig_auto.as_ref());
        diag = orig_diag_snapshot;
        let used_native = !allow_ocr || (orig_in.use_native && !orig_ocr);
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: extracted,
            used_native,
            layout_used,
            rotated_angle: None,
            debug_image: keep_debug.then_some(orig_page.image),
            diagnostics: diag,
        });
    }

    if allow_zero_table_fallback
        && allow_ocr
        && config.borderless_tables
        && layout_res.tables.is_empty()
    {
        let fb_ctx = ctx.with_auto_state(tentative_auto.clone());
        let fallback_extracted = extract_zero_table_borderless_fallback_with_ops(
            &work_page,
            &work_gray,
            &fb_ctx,
            &layout_res,
            &mut diag,
            &PageFlowOcrAdapter(ops),
        )?;
        if !fallback_extracted.is_empty() {
            AutoLangState::commit_tentative(ctx.auto_state.as_ref(), tentative_auto.as_ref());
            let rotated_angle = matches!(work_page.rotation_angle, 90 | 180 | 270)
                .then_some(work_page.rotation_angle);
            return Ok(PageOutcome {
                page_number,
                image_index,
                tables: fallback_extracted,
                used_native: false,
                layout_used,
                rotated_angle,
                debug_image: keep_debug.then_some(work_page.image),
                diagnostics: diag,
            });
        }
        any_ocr_ran |= diag.ocr_invoked;
    }

    let used_native = !allow_ocr || (use_native_layer && !any_ocr_ran);
    let rotated_angle =
        matches!(work_page.rotation_angle, 90 | 180 | 270).then_some(work_page.rotation_angle);
    Ok(PageOutcome {
        page_number,
        image_index,
        tables: extracted,
        used_native,
        layout_used,
        rotated_angle,
        debug_image: keep_debug.then_some(work_page.image),
        diagnostics: diag,
    })
}

fn extract_scanned_with_layout_with_ops<O: PageFlowOps>(
    page: PageImage,
    ctx: &PipelineContext<'_>,
    allow_ocr: bool,
    already_preprocessed: bool,
    keep_debug: bool,
    scratch: &mut BorderedScratch,
    ops: &O,
) -> Result<PageOutcome> {
    ctx.check_cancelled()?;
    let page_number = page.page_number;
    let image_index = page.image_index;
    let config = ctx.config;
    let mut work_page = page;
    let mut diag = PageDiagnostics::default();

    if !already_preprocessed && is_blank_page_gray(get_page_gray(&work_page).as_ref()) {
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: Vec::new(),
            used_native: !allow_ocr,
            layout_used: false,
            rotated_angle: None,
            debug_image: keep_debug.then_some(work_page.image),
            diagnostics: diag,
        });
    }

    if !allow_ocr {
        if !already_preprocessed {
            work_page = preprocess_page(work_page, config);
        }
        let rotated_angle =
            matches!(work_page.rotation_angle, 90 | 180 | 270).then_some(work_page.rotation_angle);
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: Vec::new(),
            used_native: true,
            layout_used: false,
            rotated_angle,
            debug_image: keep_debug.then_some(work_page.image),
            diagnostics: diag,
        });
    }

    let mut ori_confident = true;
    let mut rotated_initially = false;
    let mut ori_needs_verify = false;
    let mut orig_page_raw: Option<PageImage> = None;
    if config.auto_rotate && work_page.rotation_angle == 0 {
        ctx.check_cancelled()?;
        let pred = ops.predict_orientation(&work_page.image, ctx)?;
        if pred.confidence >= ORI_CONFIDENCE_THRESHOLD {
            if pred.angle_deg != 0 && matches!(pred.rotate_cw_to_upright, 90 | 180 | 270) {
                orig_page_raw = Some(work_page.clone());
                work_page = rotate_page_image(work_page, pred.rotate_cw_to_upright)?;
                rotated_initially = true;
                if pred.confidence < ORI_ROTATE_HIGH_CONF_THRESHOLD {
                    ori_needs_verify = true;
                }
            }
        } else {
            ori_confident = false;
        }
    }

    if !already_preprocessed {
        work_page = preprocess_page(work_page, config);
    } else if rotated_initially && config.deskew {
        work_page = deskew_only_page(work_page);
    }

    let work_gray = get_page_gray(&work_page).into_owned();
    if is_blank_page_gray(&work_gray) {
        let rotated_angle =
            matches!(work_page.rotation_angle, 90 | 180 | 270).then_some(work_page.rotation_angle);
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: Vec::new(),
            used_native: false,
            layout_used: false,
            rotated_angle,
            debug_image: keep_debug.then_some(work_page.image),
            diagnostics: diag,
        });
    }

    ctx.check_cancelled()?;
    let layout_res = ops.detect_layout(&work_page.image, ctx)?;
    diag.record_layout_labels(&layout_res);
    let bordered_grids = detect_bordered_tables_with_scratch(&work_gray, 1, 2, scratch);
    let effective_pics =
        filter_effective_pictures(&layout_res.pictures, work_page.width, work_page.height);
    let has_promoted_rois = config.borderless_tables
        && !find_promoted_borderless_rois(&work_gray, &layout_res, &effective_pics).is_empty();

    if layout_res.tables.is_empty()
        && !has_promoted_rois
        && !ori_confident
        && config.auto_rotate
        && allow_ocr
        && work_page.rotation_angle == 0
    {
        return run_ocr_orientation_fallback_with_ops(
            work_page,
            ctx,
            &layout_res,
            &bordered_grids,
            true,
            keep_debug,
            diag,
            scratch,
            ops,
        );
    }

    let orig_input = orig_page_raw.take().map(|page_raw| OrigFallbackInput {
        page_raw,
        preprocess: !already_preprocessed,
        gray: None,
        layout: None,
        grids: None,
        use_native: false,
        allow_zero_table_fallback: true,
    });
    extract_oriented_layout_and_fallback_with_ops(
        work_page,
        work_gray,
        ctx,
        layout_res,
        bordered_grids,
        false,
        allow_ocr,
        ori_confident,
        ori_needs_verify,
        rotated_initially,
        true,
        true,
        keep_debug,
        diag,
        orig_input,
        scratch,
        ops,
    )
}

fn finish_after_probe_rotation_with_ops<O: PageFlowOps>(
    work_page: PageImage,
    rot_cw: i32,
    ctx: &PipelineContext<'_>,
    allow_ocr: bool,
    keep_debug: bool,
    scratch: &mut BorderedScratch,
    ops: &O,
) -> Result<PageOutcome> {
    ctx.check_cancelled()?;
    let config = ctx.config;
    let mut diag = PageDiagnostics::default();
    let rot_page = rotate_and_deskew_page(work_page, rot_cw, config)?;
    let rot_gray = get_page_gray(&rot_page).into_owned();
    ctx.check_cancelled()?;
    let rot_layout = ops.detect_layout(&rot_page.image, ctx)?;
    diag.record_layout_labels(&rot_layout);
    let rot_grids = detect_bordered_tables_with_scratch(&rot_gray, 1, 2, scratch);
    let (mut extracted, _, _) = ops.extract_regions(
        &rot_page,
        &rot_gray,
        ctx,
        &rot_layout,
        &rot_grids,
        false,
        allow_ocr,
        None,
        &mut diag,
        scratch,
    )?;
    if extracted.is_empty() && allow_ocr && config.borderless_tables && rot_layout.tables.is_empty()
    {
        extracted = extract_zero_table_borderless_fallback_with_ops(
            &rot_page,
            &rot_gray,
            ctx,
            &rot_layout,
            &mut diag,
            &PageFlowOcrAdapter(ops),
        )?;
    }
    let rotated_angle =
        matches!(rot_page.rotation_angle, 90 | 180 | 270).then_some(rot_page.rotation_angle);
    Ok(PageOutcome {
        page_number: rot_page.page_number,
        image_index: rot_page.image_index,
        tables: extracted,
        used_native: !allow_ocr,
        layout_used: true,
        rotated_angle,
        debug_image: keep_debug.then_some(rot_page.image),
        diagnostics: diag,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_ocr_orientation_fallback_with_ops<O: PageFlowOps>(
    work_page: PageImage,
    ctx: &PipelineContext<'_>,
    layout_res: &PageLayoutResult,
    bordered_grids: &[DetectedGrid],
    layout_used: bool,
    keep_debug: bool,
    mut diag: PageDiagnostics,
    scratch: &mut BorderedScratch,
    ops: &O,
) -> Result<PageOutcome> {
    ctx.check_cancelled()?;
    let page_number = work_page.page_number;
    let image_index = work_page.image_index;
    let config = ctx.config;
    if bordered_grids.is_empty() && !config.borderless_tables {
        return Ok(PageOutcome {
            page_number,
            image_index,
            tables: Vec::new(),
            used_native: false,
            layout_used,
            rotated_angle: matches!(work_page.rotation_angle, 90 | 180 | 270)
                .then_some(work_page.rotation_angle),
            debug_image: keep_debug.then_some(work_page.image),
            diagnostics: diag,
        });
    }

    let ocr_input_page = if work_page.has_native_text || work_page.native_tokens.is_some() {
        let mut p = work_page.clone();
        p.has_native_text = false;
        p.native_tokens = None;
        p
    } else {
        work_page.clone()
    };

    let mut probe_rot: Option<i32> = None;
    let mut cached_upgrade: Option<(PageImage, f32, f32, f32, f32)> = None;
    let tokens = invoke_selective_ocr_with_ops(
        &ocr_input_page,
        ctx,
        bordered_grids,
        config.borderless_tables,
        None,
        Some(&mut probe_rot),
        &mut cached_upgrade,
        &mut diag,
        &PageFlowOcrAdapter(ops),
    )?;
    if let Some(rot_cw) = probe_rot
        && matches!(rot_cw, 90 | 180 | 270)
    {
        return finish_after_probe_rotation_with_ops(
            work_page, rot_cw, ctx, true, keep_debug, scratch, ops,
        );
    }

    let mut fallback_tables = Vec::new();
    if !tokens.is_empty() {
        let effective_pics =
            filter_effective_pictures(&layout_res.pictures, work_page.width, work_page.height);
        let table_boxes = regions_to_boxes(&layout_res.tables);
        let pic_boxes = regions_to_boxes(&effective_pics);
        let mut safe_grids: Vec<DetectedGrid> =
            filter_bordered_grids_by_layout(bordered_grids.to_vec(), &table_boxes, &pic_boxes)
                .into_iter()
                .filter(|g| g.num_rows() >= 2)
                .collect();
        if config.borderless_tables {
            let exclude = grids_to_boxes(&safe_grids);
            let bl = detect_borderless_tables(&tokens, work_page.width, work_page.height, &exclude);
            if !bl.is_empty() {
                safe_grids.extend(filter_bordered_grids_by_layout(
                    bl,
                    &table_boxes,
                    &pic_boxes,
                ));
            }
        }
        if !safe_grids.is_empty() {
            safe_grids.sort_by_key(|g| (g.y1, g.x1));
            let rtl = ctx.resolve_rtl();
            for grid in &safe_grids {
                let opts = MapTableOptions {
                    table_idx: fallback_tables.len() + 1,
                    backend_name: "opencv",
                    min_confidence: ctx.min_conf,
                    implicit_rows: config.implicit_rows,
                    rtl,
                    track_cell_confidences: true,
                    filter_borderless_prose: true,
                };
                if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                    &tokens,
                    grid,
                    &work_page,
                    &opts,
                    Some(&mut diag.borderless_prose_rejected),
                ) {
                    fallback_tables.push(tbl);
                }
            }
        }
    }

    if fallback_tables.is_empty() && config.borderless_tables && layout_res.tables.is_empty() {
        let work_gray = get_page_gray(&work_page);
        let zero_tables = extract_zero_table_borderless_fallback_with_ops(
            &work_page,
            work_gray.as_ref(),
            ctx,
            layout_res,
            &mut diag,
            &PageFlowOcrAdapter(ops),
        )?;
        if !zero_tables.is_empty() {
            return Ok(PageOutcome {
                page_number,
                image_index,
                tables: zero_tables,
                used_native: false,
                layout_used,
                rotated_angle: matches!(work_page.rotation_angle, 90 | 180 | 270)
                    .then_some(work_page.rotation_angle),
                debug_image: keep_debug.then_some(work_page.image),
                diagnostics: diag,
            });
        }
    }

    Ok(PageOutcome {
        page_number,
        image_index,
        tables: fallback_tables,
        used_native: false,
        layout_used,
        rotated_angle: matches!(work_page.rotation_angle, 90 | 180 | 270)
            .then_some(work_page.rotation_angle),
        debug_image: keep_debug.then_some(work_page.image),
        diagnostics: diag,
    })
}

fn should_run_digital_layout(
    page: &PageImage,
    config: &ExtractionConfig,
    bordered_grids: &[DetectedGrid],
    native_tokens: &[OcrToken],
    gray: &GrayImage,
) -> bool {
    if config.layout == LayoutMode::Always {
        return true;
    }
    if !bordered_grids.is_empty() {
        if has_suspicious_digital_bordered_grid(
            bordered_grids,
            native_tokens,
            page.width,
            page.height,
        ) {
            return true;
        }
        if !config.borderless_tables {
            return false;
        }
        let exclude = grids_to_boxes(bordered_grids);
        return !detect_borderless_tables(native_tokens, page.width, page.height, &exclude)
            .is_empty();
    }
    if !config.borderless_tables {
        return false;
    }
    if native_tokens.len() >= 6 {
        return true;
    }
    if config.text_source == TextSourceMode::Native {
        return false;
    }
    has_unexplained_roi_ink(gray, 0, 0, page.width, page.height, native_tokens, 3)
}

trait LayoutOcrOps {
    #[allow(clippy::too_many_arguments)]
    fn dispatch_selective_ocr(
        &self,
        work_page: &PageImage,
        ctx: &PipelineContext<'_>,
        grids: &[DetectedGrid],
        detect_borderless: bool,
        crop_box: Option<RoiRect>,
        orientation_probe: Option<&mut Option<i32>>,
        cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    ) -> Result<Vec<OcrToken>>;
}

struct RealLayoutOcrOps;

impl LayoutOcrOps for RealLayoutOcrOps {
    fn dispatch_selective_ocr(
        &self,
        work_page: &PageImage,
        ctx: &PipelineContext<'_>,
        grids: &[DetectedGrid],
        detect_borderless: bool,
        crop_box: Option<RoiRect>,
        orientation_probe: Option<&mut Option<i32>>,
        cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    ) -> Result<Vec<OcrToken>> {
        let lang_cfg = ctx.resolve_effective_lang()?;
        dispatch_selective_ocr_with_cache(
            work_page,
            ctx,
            &lang_cfg,
            grids,
            detect_borderless,
            crop_box,
            orientation_probe,
            cached_upgrade,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_selective_ocr_with_ops<O: LayoutOcrOps>(
    work_page: &PageImage,
    ctx: &PipelineContext<'_>,
    grids: &[DetectedGrid],
    detect_borderless: bool,
    crop_box: Option<RoiRect>,
    orientation_probe: Option<&mut Option<i32>>,
    cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    diag: &mut PageDiagnostics,
    ops: &O,
) -> Result<Vec<OcrToken>> {
    diag.ocr_invoked = true;
    let tokens = ops.dispatch_selective_ocr(
        work_page,
        ctx,
        grids,
        detect_borderless,
        crop_box,
        orientation_probe,
        cached_upgrade,
    )?;
    diag.ocr_token_count += tokens.len();
    diag.record_ocr_token_orientations(&tokens);
    Ok(tokens)
}

#[allow(clippy::too_many_arguments)]
fn run_roi_selective_ocr_with_ops<O: LayoutOcrOps>(
    work_page: &PageImage,
    ctx: &PipelineContext<'_>,
    matched_grids: &[DetectedGrid],
    roi_rect: RoiRect,
    orientation_probe: Option<&mut Option<i32>>,
    cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
    diag: &mut PageDiagnostics,
    ops: &O,
) -> Result<(Vec<OcrToken>, Option<i32>)> {
    ctx.check_cancelled()?;
    let (rx1, ry1, rx2, ry2) = roi_rect;
    let (page_w, page_h) = (work_page.width, work_page.height);
    let synthetic_storage;
    let (ocr_grids, ocr_crop_box): (&[DetectedGrid], RoiRect) = if !matched_grids.is_empty() {
        let mut bx1 = rx1;
        let mut by1 = ry1;
        let mut bx2 = rx2;
        let mut by2 = ry2;
        for g in matched_grids {
            bx1 = bx1.min(g.x1.saturating_sub(TABLE_ROI_PAD_PX));
            by1 = by1.min(g.y1.saturating_sub(TABLE_ROI_PAD_PX));
            bx2 = bx2.max(g.x2.saturating_add(TABLE_ROI_PAD_PX).min(page_w));
            by2 = by2.max(g.y2.saturating_add(TABLE_ROI_PAD_PX).min(page_h));
        }
        (matched_grids, (bx1, by1, bx2, by2))
    } else {
        synthetic_storage = [DetectedGrid {
            x1: rx1,
            y1: ry1,
            x2: rx2,
            y2: ry2,
            row_bounds: vec![ry1, ry2],
            col_bounds: vec![rx1, rx2],
            has_borders: false,
            cell_merges: Vec::new(),
        }];
        (&synthetic_storage[..], (rx1, ry1, rx2, ry2))
    };

    let mut probe_opt = orientation_probe;
    let tokens = invoke_selective_ocr_with_ops(
        work_page,
        ctx,
        ocr_grids,
        false,
        Some(ocr_crop_box),
        probe_opt.as_deref_mut(),
        cached_upgrade,
        diag,
        ops,
    )?;
    let rot_cw = probe_opt
        .as_deref()
        .and_then(|slot| *slot)
        .filter(|&rot| matches!(rot, 90 | 180 | 270));
    Ok((tokens, rot_cw))
}

#[allow(clippy::too_many_arguments)]
fn extract_roi_tables_into(
    tokens: &[OcrToken],
    matched_grids: &[DetectedGrid],
    roi_rect: RoiRect,
    is_promoted: bool,
    used_native: bool,
    work_page: &PageImage,
    work_gray: &GrayImage,
    ctx: &PipelineContext<'_>,
    vetoed_safe_grids: &[DetectedGrid],
    consumed_grid_indices: &mut HashSet<usize>,
    extracted: &mut Vec<ExtractedTable>,
    diag: &mut PageDiagnostics,
) -> (usize, Vec<DetectedGrid>) {
    if tokens.is_empty() {
        return (0, matched_grids.to_vec());
    }
    let config = ctx.config;
    let (page_w, page_h) = (work_page.width, work_page.height);
    let mut added = 0usize;
    let mut failed_bordered = Vec::new();

    if !matched_grids.is_empty() {
        let mut sorted: Vec<&DetectedGrid> = matched_grids.iter().collect();
        sorted.sort_by_key(|g| (g.y1, g.x1));
        for grid in sorted {
            let opts = MapTableOptions {
                table_idx: extracted.len() + 1,
                backend_name: "opencv",
                min_confidence: ctx.min_conf,
                implicit_rows: config.implicit_rows,
                rtl: ctx.resolve_rtl(),
                track_cell_confidences: !used_native,
                filter_borderless_prose: true,
            };
            if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                tokens,
                grid,
                work_page,
                &opts,
                Some(&mut diag.borderless_prose_rejected),
            ) {
                extracted.push(tbl);
                added += 1;
                mark_overlapping_grids_consumed(grid, vetoed_safe_grids, consumed_grid_indices);
            } else {
                failed_bordered.push(grid.clone());
            }
        }
    } else if config.borderless_tables {
        let bl_grids = if is_promoted {
            detect_borderless_tables(tokens, page_w, page_h, &[])
        } else {
            build_roi_scoped_table_grid_with_options(work_gray, roi_rect, tokens, used_native)
                .into_iter()
                .collect()
        };
        for bl_grid in &bl_grids {
            let opts = MapTableOptions {
                table_idx: extracted.len() + 1,
                backend_name: "opencv",
                min_confidence: ctx.min_conf,
                implicit_rows: config.implicit_rows,
                rtl: ctx.resolve_rtl(),
                track_cell_confidences: !used_native,
                filter_borderless_prose: is_promoted,
            };
            if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                tokens,
                bl_grid,
                work_page,
                &opts,
                Some(&mut diag.borderless_prose_rejected),
            ) {
                extracted.push(tbl);
                added += 1;
                mark_overlapping_grids_consumed(bl_grid, vetoed_safe_grids, consumed_grid_indices);
            }
        }
    }
    (added, failed_bordered)
}

#[allow(clippy::too_many_arguments)]
fn extract_layout_regions_and_grids_with_ops<O: LayoutOcrOps>(
    work_page: &PageImage,
    work_gray: &GrayImage,
    ctx: &PipelineContext<'_>,
    layout_res: &PageLayoutResult,
    bordered_grids: &[DetectedGrid],
    use_native_layer: bool,
    allow_ocr: bool,
    mut orientation_probe: Option<&mut Option<i32>>,
    diag: &mut PageDiagnostics,
    scratch: &mut BorderedScratch,
    ocr_ops: &O,
) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
    let config = ctx.config;
    let (page_w, page_h) = (work_page.width, work_page.height);
    let native_tokens: &[OcrToken] = if use_native_layer {
        work_page.native_tokens.as_deref().unwrap_or(&[])
    } else {
        &[]
    };
    let pad = (LAYOUT_ROI_MIN_PAD_PX as f64)
        .max((LAYOUT_ROI_PAD_RATIO * f64::from(page_w.min(page_h))).round()) as u32;

    let effective_pics = filter_effective_pictures(&layout_res.pictures, page_w, page_h);
    let table_boxes = regions_to_boxes(&layout_res.tables);
    let pic_boxes = regions_to_boxes(&effective_pics);
    let vetoed_safe_grids =
        filter_bordered_grids_by_layout(bordered_grids.to_vec(), &table_boxes, &pic_boxes);

    let mut consumed_grid_indices: HashSet<usize> = HashSet::new();
    let mut extracted: Vec<ExtractedTable> = Vec::new();
    let mut any_ocr_ran = false;
    let mut cached_upgrade: Option<(PageImage, f32, f32, f32, f32)> = None;

    let mut roi_candidates: Vec<(LayoutRegion, bool)> = layout_res
        .tables
        .iter()
        .cloned()
        .map(|r| (r, false))
        .collect();
    if config.borderless_tables {
        for promo in find_promoted_borderless_rois(work_gray, layout_res, &effective_pics) {
            roi_candidates.push((promo, true));
        }
    }
    roi_candidates.sort_by(|a, b| {
        a.0.y1
            .total_cmp(&b.0.y1)
            .then_with(|| a.0.x1.total_cmp(&b.0.x1))
    });

    let mut pending_bordered_grids: Vec<DetectedGrid> = Vec::new();
    let mut seen_bordered_keys: HashSet<RoiRect> = HashSet::new();

    for (table_reg, is_promoted_text) in roi_candidates {
        ctx.check_cancelled()?;
        let Some((rx1, ry1, rx2, ry2)) = build_padded_roi_rect(&table_reg, pad, page_w, page_h)
        else {
            continue;
        };
        let roi_box = (rx1 as f32, ry1 as f32, rx2 as f32, ry2 as f32);
        let roi_rect = (rx1, ry1, rx2, ry2);

        let mut matched_bordered: Vec<DetectedGrid> = Vec::new();
        for (g_idx, grid) in vetoed_safe_grids.iter().enumerate() {
            if consumed_grid_indices.contains(&g_idx) {
                continue;
            }
            if grid_box_coverage(grid, roi_box) >= LAYOUT_GRID_MATCH_COVERAGE
                && is_valid_roi_bordered_grid(grid, roi_rect)
            {
                consumed_grid_indices.insert(g_idx);
                matched_bordered.push(grid.clone());
            }
        }

        if matched_bordered.is_empty() && !is_promoted_text {
            let roi_gray =
                image::imageops::crop_imm(work_gray, rx1, ry1, rx2 - rx1, ry2 - ry1).to_image();
            let local_raw = detect_bordered_tables_with_scratch(&roi_gray, 1, 2, scratch);
            if !local_raw.is_empty() {
                let local_offset: Vec<DetectedGrid> = local_raw
                    .into_iter()
                    .map(|g| offset_detected_grid(g, rx1, ry1))
                    .collect();
                let local_filtered =
                    filter_bordered_grids_by_layout(local_offset, &table_boxes, &pic_boxes);
                matched_bordered = local_filtered
                    .into_iter()
                    .filter(|lg| is_valid_roi_bordered_grid(lg, roi_rect))
                    .collect();
            }
        }

        if matched_bordered.is_empty() && !config.borderless_tables {
            continue;
        }

        let roi_native_tokens: Vec<OcrToken> = native_tokens
            .iter()
            .filter(|t| {
                t.cx() >= rx1 as f32
                    && t.cx() <= rx2 as f32
                    && t.cy() >= ry1 as f32
                    && t.cy() <= ry2 as f32
            })
            .cloned()
            .collect();
        let roi_native_refs: Vec<&OcrToken> = roi_native_tokens.iter().collect();
        let matched_refs: Vec<&DetectedGrid> = matched_bordered.iter().collect();
        let native_populates_roi =
            use_native_layer && roi_has_native_population(&roi_native_refs, &matched_refs);

        let roi_tokens: Vec<OcrToken>;
        let roi_used_native: bool;
        if native_populates_roi || (!allow_ocr && !roi_native_tokens.is_empty()) {
            roi_tokens = roi_native_tokens;
            roi_used_native = true;
        } else if !allow_ocr {
            continue;
        } else if !matched_bordered.is_empty() {
            matched_bordered.sort_by_key(|g| (g.y1, g.x1));
            for grid in &matched_bordered {
                let key = (grid.x1, grid.y1, grid.x2, grid.y2);
                if seen_bordered_keys.insert(key) {
                    pending_bordered_grids.push(grid.clone());
                }
                mark_overlapping_grids_consumed(
                    grid,
                    &vetoed_safe_grids,
                    &mut consumed_grid_indices,
                );
            }
            continue;
        } else {
            let (tokens, rot_cw) = run_roi_selective_ocr_with_ops(
                work_page,
                ctx,
                &matched_bordered,
                roi_rect,
                orientation_probe.as_deref_mut(),
                &mut cached_upgrade,
                diag,
                ocr_ops,
            )?;
            any_ocr_ran = true;
            roi_tokens = tokens;
            roi_used_native = false;
            if let Some(rot) = rot_cw {
                return Ok((Vec::new(), true, Some(rot)));
            }
        }

        let (added_tables, mut failed_bordered) = extract_roi_tables_into(
            &roi_tokens,
            &matched_bordered,
            roi_rect,
            is_promoted_text,
            roi_used_native,
            work_page,
            work_gray,
            ctx,
            &vetoed_safe_grids,
            &mut consumed_grid_indices,
            &mut extracted,
            diag,
        );

        // If an egret-medium Table ROI had partial/malformed native text that failed native
        // extraction, fall back to selective OCR strictly on the failed grid(s) / ROI.
        if roi_used_native && allow_ocr && !is_promoted_text {
            if !failed_bordered.is_empty() {
                failed_bordered.sort_by_key(|g| (g.y1, g.x1));
                for grid in &failed_bordered {
                    let key = (grid.x1, grid.y1, grid.x2, grid.y2);
                    if seen_bordered_keys.insert(key) {
                        pending_bordered_grids.push(grid.clone());
                    }
                    mark_overlapping_grids_consumed(
                        grid,
                        &vetoed_safe_grids,
                        &mut consumed_grid_indices,
                    );
                }
            } else if matched_bordered.is_empty() && added_tables == 0 {
                let med_native_h = if roi_tokens.is_empty() {
                    0.0
                } else {
                    let heights: Vec<f64> =
                        roi_tokens.iter().map(|t| f64::from(t.height())).collect();
                    median_f64_slice(&heights)
                };
                let raw_roi_h = f64::from(table_reg.y2 - table_reg.y1).max(0.0);
                if raw_roi_h >= (1.9 * med_native_h).max(24.0)
                    && has_unexplained_roi_ink(work_gray, rx1, ry1, rx2, ry2, &roi_tokens, 3)
                {
                    let (fallback_tokens, rot_cw) = run_roi_selective_ocr_with_ops(
                        work_page,
                        ctx,
                        &[],
                        roi_rect,
                        orientation_probe.as_deref_mut(),
                        &mut cached_upgrade,
                        diag,
                        ocr_ops,
                    )?;
                    any_ocr_ran = true;
                    if let Some(rot) = rot_cw {
                        return Ok((Vec::new(), true, Some(rot)));
                    }
                    let _ = extract_roi_tables_into(
                        &fallback_tokens,
                        &[],
                        roi_rect,
                        is_promoted_text,
                        false,
                        work_page,
                        work_gray,
                        ctx,
                        &vetoed_safe_grids,
                        &mut consumed_grid_indices,
                        &mut extracted,
                        diag,
                    );
                }
            }
        }
    }

    // Asymmetric safety net: extract valid non-picture bordered grids missed by layout.
    for (g_idx, grid) in vetoed_safe_grids.iter().enumerate() {
        if consumed_grid_indices.contains(&g_idx) || grid.num_rows() < 2 {
            continue;
        }
        let grid_has_native =
            use_native_layer && count_populated_grid_cells(grid, native_tokens) >= 2;
        if grid_has_native || (!allow_ocr && !native_tokens.is_empty()) {
            if !native_tokens.is_empty() {
                let opts = MapTableOptions {
                    table_idx: extracted.len() + 1,
                    backend_name: "opencv",
                    min_confidence: ctx.min_conf,
                    implicit_rows: config.implicit_rows,
                    rtl: ctx.resolve_rtl(),
                    track_cell_confidences: false,
                    filter_borderless_prose: true,
                };
                if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                    native_tokens,
                    grid,
                    work_page,
                    &opts,
                    Some(&mut diag.borderless_prose_rejected),
                ) {
                    extracted.push(tbl);
                }
            }
        } else if allow_ocr {
            let key = (grid.x1, grid.y1, grid.x2, grid.y2);
            if seen_bordered_keys.insert(key) {
                pending_bordered_grids.push(grid.clone());
            }
        }
    }

    // Batched selective OCR pass for all unpopulated bordered grids on the page.
    if !pending_bordered_grids.is_empty() {
        ctx.check_cancelled()?;
        let batched_tokens = invoke_selective_ocr_with_ops(
            work_page,
            ctx,
            &pending_bordered_grids,
            false,
            None,
            orientation_probe.as_deref_mut(),
            &mut cached_upgrade,
            diag,
            ocr_ops,
        )?;
        any_ocr_ran = true;
        if let Some(Some(rot_cw)) = orientation_probe.as_deref()
            && matches!(*rot_cw, 90 | 180 | 270)
        {
            return Ok((Vec::new(), true, Some(*rot_cw)));
        }
        if !batched_tokens.is_empty() {
            pending_bordered_grids.sort_by_key(|g| (g.y1, g.x1));
            let rtl_after_ocr = ctx.resolve_rtl();
            for grid in &pending_bordered_grids {
                let opts = MapTableOptions {
                    table_idx: extracted.len() + 1,
                    backend_name: "opencv",
                    min_confidence: ctx.min_conf,
                    implicit_rows: config.implicit_rows,
                    rtl: rtl_after_ocr,
                    track_cell_confidences: true,
                    filter_borderless_prose: true,
                };
                if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                    &batched_tokens,
                    grid,
                    work_page,
                    &opts,
                    Some(&mut diag.borderless_prose_rejected),
                ) {
                    extracted.push(tbl);
                }
            }
        }
    }

    if !extracted.is_empty() {
        extracted.sort_by(|a, b| {
            let (ya, xa) = a
                .bbox
                .map_or((a.table_index_on_page as f32, 0.0), |bb| (bb.y1, bb.x1));
            let (yb, xb) = b
                .bbox
                .map_or((b.table_index_on_page as f32, 0.0), |bb| (bb.y1, bb.x1));
            ya.total_cmp(&yb).then_with(|| xa.total_cmp(&xb))
        });
        for (idx, tbl) in extracted.iter_mut().enumerate() {
            tbl.table_index_on_page = idx + 1;
        }
        if use_native_layer && !native_tokens.is_empty() && !layout_res.captions.is_empty() {
            attach_external_captions(
                &mut extracted,
                &layout_res.captions,
                native_tokens,
                page_w,
                page_h,
                ctx.resolve_rtl(),
            );
        }
    }

    Ok((extracted, any_ocr_ran, None))
}

/// Guarded fallback when primary layout + bordered detection yield 0 tables on a scan/image.
///
/// Recovers 2-column receipts/invoices, mobile app lists (`document_index` / stacked cards),
/// horizontally split `text` columns, and shadowed desk photos while keeping high-confidence
/// charts, flowcharts, and 2-column wrapped prose at 0 tables.
fn extract_zero_table_borderless_fallback_with_ops<O: LayoutOcrOps>(
    work_page: &PageImage,
    work_gray: &GrayImage,
    ctx: &PipelineContext<'_>,
    layout_res: &PageLayoutResult,
    diag: &mut PageDiagnostics,
    ocr_ops: &O,
) -> Result<Vec<ExtractedTable>> {
    let config = ctx.config;
    if !config.borderless_tables || !layout_res.tables.is_empty() {
        return Ok(Vec::new());
    }

    let (page_w, page_h) = (work_page.width, work_page.height);
    let page_area = (f64::from(page_w) * f64::from(page_h)).max(1.0);
    let effective_pics = filter_effective_pictures(&layout_res.pictures, page_w, page_h);
    let has_large_chart_picture = effective_pics.iter().any(|p| {
        let area = f64::from((p.x2 - p.x1).max(0.0)) * f64::from((p.y2 - p.y1).max(0.0));
        p.score >= 0.65 && area >= 0.12 * page_area
    });
    let has_doc_chart_context = has_large_chart_picture
        && layout_res
            .regions
            .iter()
            .any(|r| r.label == "caption" || r.label == "section_header");
    let allow_pic_overlap = !has_doc_chart_context;

    let mut fallback_rois =
        find_zero_table_fallback_rois(work_gray, layout_res, &effective_pics, allow_pic_overlap);

    // Unified layout-blind fallbacks (identical flow for scanned PDFs and standalone images):
    // 1. Catch-all full-frame `picture`-only photo (handheld desk photo or Scan-to-PDF).
    // 2. Sparse-layout missed-body scan (<8% non-picture coverage, <=8 non-picture boxes,
    //    0 large pictures, 0 tall prose blocks — e.g., aged invoices where only header/footer
    //    were tagged).
    // 3. Moderate-confidence `picture` or full-page CC-validated borderless table fallback.
    if fallback_rois.is_empty() && !has_doc_chart_context {
        let has_high_chart_pic = effective_pics.iter().any(|p| p.score >= 0.78);
        let non_pic_regions: Vec<&LayoutRegion> = layout_res
            .regions
            .iter()
            .filter(|r| r.label != "picture")
            .collect();
        let full_reg = LayoutRegion {
            label: "image".to_owned(),
            score: 1.0,
            x1: 0.0,
            y1: 0.0,
            x2: page_w as f32,
            y2: page_h as f32,
        };
        if !has_high_chart_pic {
            let has_full_frame_photo_picture =
                !layout_res.pictures.is_empty() && effective_pics.is_empty();
            let has_non_picture_region = !non_pic_regions.is_empty();
            let tall_text_count = non_pic_regions
                .iter()
                .filter(|r| r.label == "text" && f64::from(r.y2 - r.y1) >= 0.08 * f64::from(page_h))
                .count();
            let non_pic_coverage: f64 = non_pic_regions
                .iter()
                .map(|r| f64::from((r.x2 - r.x1).max(0.0)) * f64::from((r.y2 - r.y1).max(0.0)))
                .sum::<f64>()
                / page_area;
            let max_pic_area_ratio = effective_pics
                .iter()
                .map(|p| {
                    (f64::from((p.x2 - p.x1).max(0.0)) * f64::from((p.y2 - p.y1).max(0.0)))
                        / page_area
                })
                .fold(0.0_f64, f64::max);
            let is_sparse_missed_body = !layout_res.regions.is_empty()
                && max_pic_area_ratio < 0.08
                && tall_text_count == 0
                && non_pic_coverage < 0.08
                && non_pic_regions.len() <= 8
                && has_substantial_unlabeled_ink(work_gray, &layout_res.regions, 0.50, 0.08);

            if (has_full_frame_photo_picture && !has_non_picture_region) || is_sparse_missed_body {
                fallback_rois.push(full_reg);
            } else {
                let mut pics_by_score: Vec<&LayoutRegion> = effective_pics.iter().collect();
                pics_by_score.sort_by(|a, b| b.score.total_cmp(&a.score));
                for pic in pics_by_score {
                    let pic_area = f64::from((pic.x2 - pic.x1).max(0.0))
                        * f64::from((pic.y2 - pic.y1).max(0.0));
                    if pic_area >= 0.15 * page_area
                        && region_has_borderless_table_layout(work_gray, pic, 2, true)
                    {
                        fallback_rois.push(pic.clone());
                        break;
                    }
                }
                if fallback_rois.is_empty()
                    && region_has_borderless_table_layout(work_gray, &full_reg, 2, true)
                {
                    fallback_rois.push(full_reg);
                }
            }
        } else if non_pic_regions.is_empty() {
            // Standalone image/page whose ONLY layout detection is `picture` (e.g. a small
            // cropped table screenshot with zero surrounding document text/captions/headers):
            // allow CC-validated borderless table recovery while tagging the ROI as `"image"`
            // so downstream extraction requires strict `detect_borderless_tables` (never the
            // looser `build_roi_scoped_table_grid`, guarding against cropped flowchart FPs).
            let mut pics_by_score: Vec<&LayoutRegion> = effective_pics.iter().collect();
            pics_by_score.sort_by(|a, b| b.score.total_cmp(&a.score));
            for pic in pics_by_score {
                let pic_area =
                    f64::from((pic.x2 - pic.x1).max(0.0)) * f64::from((pic.y2 - pic.y1).max(0.0));
                if pic_area >= 0.15 * page_area
                    && region_has_borderless_table_layout(work_gray, pic, 2, true)
                {
                    fallback_rois.push(LayoutRegion {
                        label: "image".to_owned(),
                        score: pic.score,
                        x1: pic.x1,
                        y1: pic.y1,
                        x2: pic.x2,
                        y2: pic.y2,
                    });
                    break;
                }
            }
            if fallback_rois.is_empty()
                && region_has_borderless_table_layout(work_gray, &full_reg, 2, true)
            {
                fallback_rois.push(full_reg);
            }
        }
    }

    if fallback_rois.is_empty() {
        return Ok(Vec::new());
    }

    diag.zero_table_fallback = true;
    let pad = (LAYOUT_ROI_MIN_PAD_PX as f64)
        .max((LAYOUT_ROI_PAD_RATIO * f64::from(page_w.min(page_h))).round()) as u32;
    let mut cached_upgrade: Option<(PageImage, f32, f32, f32, f32)> = None;
    let mut extracted: Vec<ExtractedTable> = Vec::new();

    for reg in &fallback_rois {
        ctx.check_cancelled()?;
        let Some(roi_rect) = build_padded_roi_rect(reg, pad, page_w, page_h) else {
            continue;
        };
        let (rx1, ry1, rx2, ry2) = roi_rect;
        let roi_grid = DetectedGrid {
            x1: rx1,
            y1: ry1,
            x2: rx2,
            y2: ry2,
            row_bounds: vec![ry1, ry2],
            col_bounds: vec![rx1, rx2],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        let roi_tokens = invoke_selective_ocr_with_ops(
            work_page,
            ctx,
            std::slice::from_ref(&roi_grid),
            false,
            Some(roi_rect),
            None,
            &mut cached_upgrade,
            diag,
            ocr_ops,
        )?;
        if roi_tokens.len() < 4 {
            continue;
        }
        let mut bl_grids = detect_borderless_tables(&roi_tokens, page_w, page_h, &[]);
        if bl_grids.is_empty()
            && reg.label != "image"
            && reg.label != "code"
            && let Some(scoped) =
                build_roi_scoped_table_grid_with_options(work_gray, roi_rect, &roi_tokens, false)
            && scoped.num_rows() >= 3
            && scoped.num_cols() >= 2
        {
            bl_grids.push(scoped);
        }
        let cur_rtl = ctx.resolve_rtl();
        for bl_grid in &bl_grids {
            let opts = MapTableOptions {
                table_idx: extracted.len() + 1,
                backend_name: "opencv",
                min_confidence: ctx.min_conf,
                implicit_rows: config.implicit_rows,
                rtl: cur_rtl,
                track_cell_confidences: true,
                filter_borderless_prose: true,
            };
            if let Some(tbl) = map_tokens_to_table_with_diagnostics(
                &roi_tokens,
                bl_grid,
                work_page,
                &opts,
                Some(&mut diag.borderless_prose_rejected),
            ) {
                extracted.push(tbl);
            }
        }
    }

    if !extracted.is_empty() {
        extracted.sort_by(|a, b| {
            let (ya, xa) = a
                .bbox
                .map_or((a.table_index_on_page as f32, 0.0), |bb| (bb.y1, bb.x1));
            let (yb, xb) = b
                .bbox
                .map_or((b.table_index_on_page as f32, 0.0), |bb| (bb.y1, bb.x1));
            ya.total_cmp(&yb).then_with(|| xa.total_cmp(&xb))
        });
        for (idx, tbl) in extracted.iter_mut().enumerate() {
            tbl.table_index_on_page = idx + 1;
        }
    }
    Ok(extracted)
}

// ============================================================================
// Selective OCR + Adaptive Det Scaling + Orientation Fallbacks
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn dispatch_selective_ocr_with_cache(
    page: &PageImage,
    ctx: &PipelineContext<'_>,
    lang_cfg: &ResolvedOcrLanguage,
    target_grids: &[DetectedGrid],
    detect_borderless: bool,
    crop_box: Option<RoiRect>,
    orientation_probe: Option<&mut Option<i32>>,
    cache: &mut Option<(PageImage, f32, f32, f32, f32)>,
) -> Result<Vec<OcrToken>> {
    let (ocr_page, sx, sy, inv_sx, inv_sy) = prepare_ocr_page(page, cache)?;
    let (scaled_grids_owned, ocr_crop_box): (Vec<DetectedGrid>, Option<RoiRect>) =
        if (sx - 1.0).abs() > f32::EPSILON || (sy - 1.0).abs() > f32::EPSILON {
            let rw = ocr_page.width;
            let rh = ocr_page.height;
            let sgrids = target_grids
                .iter()
                .map(|g| scale_detected_grid(g, sx, sy, rw, rh))
                .collect();
            let scrop_full = crop_box.map(|(x1, y1, x2, y2)| {
                (
                    ((x1 as f32 * sx).round().max(0.0) as u32).min(rw),
                    ((y1 as f32 * sy).round().max(0.0) as u32).min(rh),
                    ((x2 as f32 * sx).round().max(0.0) as u32).min(rw),
                    ((y2 as f32 * sy).round().max(0.0) as u32).min(rh),
                )
            });
            (sgrids, scrop_full)
        } else {
            (target_grids.to_vec(), crop_box)
        };

    let mut tokens = run_selective_page_ocr(
        &ocr_page,
        ctx,
        lang_cfg,
        &scaled_grids_owned,
        detect_borderless,
        ocr_crop_box,
        orientation_probe,
    )?;

    if (inv_sx - 1.0).abs() > f32::EPSILON || (inv_sy - 1.0).abs() > f32::EPSILON {
        for tok in &mut tokens {
            tok.x1 *= inv_sx;
            tok.y1 *= inv_sy;
            tok.x2 *= inv_sx;
            tok.y2 *= inv_sy;
        }
    }
    Ok(tokens)
}

#[allow(clippy::too_many_arguments)]
fn run_selective_page_ocr(
    page: &PageImage,
    ctx: &PipelineContext<'_>,
    lang_cfg: &ResolvedOcrLanguage,
    bordered_grids: &[DetectedGrid],
    detect_borderless: bool,
    crop_box: Option<RoiRect>,
    mut orientation_probe: Option<&mut Option<i32>>,
) -> Result<Vec<OcrToken>> {
    let mut x_off = 0.0_f32;
    let mut y_off = 0.0_f32;
    let cropped_owned: RgbImage;
    let work_rgb: &RgbImage = if let Some((cx1, cy1, cx2, cy2)) = crop_box {
        let x1 = cx1.min(page.width);
        let y1 = cy1.min(page.height);
        let x2 = cx2.min(page.width);
        let y2 = cy2.min(page.height);
        if x2 <= x1 || y2 <= y1 {
            return Ok(Vec::new());
        }
        x_off = x1 as f32;
        y_off = y1 as f32;
        cropped_owned = image::imageops::crop_imm(&page.image, x1, y1, x2 - x1, y2 - y1).to_image();
        &cropped_owned
    } else {
        &page.image
    };
    let (work_w, work_h) = work_rgb.dimensions();
    if work_w == 0 || work_h == 0 {
        return Ok(Vec::new());
    }

    let mut lazy_gray: Option<GrayImage> = if crop_box.is_none() {
        page.gray
            .as_ref()
            .filter(|g| g.dimensions() == (work_w, work_h))
            .cloned()
    } else {
        None
    };

    if bordered_grids.is_empty()
        && crop_box.is_none()
        && is_blank_page_gray(lazy_gray.get_or_insert_with(|| rgb_to_gray(work_rgb)))
    {
        return Ok(Vec::new());
    }

    let base_engine = ctx.get_det_engine(lang_cfg)?;
    let is_cpu = !ctx.accelerator.resolve()?.use_gpu();
    let max_side_len = ctx.max_side_len;

    let mut target_grids: Vec<DetectedGrid> = bordered_grids.to_vec();
    let mut kept_pairs: Vec<(OcrDetQuad, OcrToken)> = Vec::new();
    let mut all_det_quads: Vec<OcrDetQuad> = Vec::new();
    let mut used_table_roi_det = false;

    if crop_box.is_none() && !bordered_grids.is_empty() {
        let mut roi_specs: Vec<(usize, &DetectedGrid, u32, u32, u32, u32)> = Vec::new();
        let mut total_roi_area = 0u64;
        for (g_idx, g) in bordered_grids.iter().enumerate() {
            let rx1 = g.x1.saturating_sub(TABLE_ROI_PAD_PX);
            let ry1 = g.y1.saturating_sub(TABLE_ROI_PAD_PX);
            let rx2 = (g.x2 + TABLE_ROI_PAD_PX).min(work_w);
            let ry2 = (g.y2 + TABLE_ROI_PAD_PX).min(work_h);
            if rx2 > rx1 && ry2 > ry1 {
                total_roi_area += u64::from(rx2 - rx1) * u64::from(ry2 - ry1);
                roi_specs.push((g_idx, g, rx1, ry1, rx2, ry2));
            }
        }
        let page_area = u64::from(work_w) * u64::from(work_h).max(1);
        let roi_ratio = total_roi_area as f64 / page_area as f64;
        if !roi_specs.is_empty() && roi_ratio < TABLE_ROI_CROP_AREA_RATIO {
            let gray_ref = lazy_gray.get_or_insert_with(|| rgb_to_gray(work_rgb));
            let allow_roi_det =
                !detect_borderless || !outside_has_borderless_candidate(gray_ref, bordered_grids);
            if allow_roi_det {
                used_table_roi_det = true;
                let dedup_adjacent = roi_specs.len() > 1;
                for &(g_idx, g, rx1, ry1, rx2, ry2) in &roi_specs {
                    ctx.check_cancelled()?;
                    let roi_rgb =
                        image::imageops::crop_imm(work_rgb, rx1, ry1, rx2 - rx1, ry2 - ry1)
                            .to_image();
                    let (roi_w, roi_h) = roi_rgb.dimensions();
                    let mut roi_target_size = None;
                    if roi_w.min(roi_h) >= TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE
                        && roi_w.max(roi_h) > ADAPTIVE_DET_MIN_LONG_SIDE
                    {
                        let single_slice = std::slice::from_ref(g);
                        let roi_dense = is_dense_bordered_grid(single_slice);
                        let roi_compact = is_compact_bordered_grid(single_slice);
                        let roi_med_rh = min_grid_median_row_height(single_slice);
                        let roi_gray =
                            image::imageops::crop_imm(gray_ref, rx1, ry1, rx2 - rx1, ry2 - ry1)
                                .to_image();
                        let roi_gh = measure_roi_glyph_height(&roi_gray, 15).unwrap_or(16.0);
                        let relax_dense = roi_gh >= DENSE_RELAX_MIN_GLYPH_PX
                            && roi_med_rh >= DENSE_RELAX_MIN_MED_ROW_H;
                        let eff_dense = if roi_dense && relax_dense {
                            false
                        } else {
                            roi_dense
                        };
                        let roi_scale = pick_adaptive_det_scale(
                            roi_w,
                            roi_h,
                            max_side_len,
                            roi_gh,
                            eff_dense,
                            roi_compact,
                            !is_cpu,
                            if is_cpu {
                                ADAPTIVE_DET_CPU_MIN_SHORT_SIDE
                            } else {
                                ADAPTIVE_DET_MIN_SHORT_SIDE
                            },
                        );
                        if roi_scale < 1.0 {
                            roi_target_size = Some((
                                ((f64::from(roi_w) * roi_scale).round() as u32).max(32),
                                ((f64::from(roi_h) * roi_scale).round() as u32).max(32),
                            ));
                        }
                    }

                    let raw_roi_quads = base_engine.detect_with_options(
                        &roi_rgb,
                        roi_target_size,
                        true,
                        Some(max_side_len),
                    )?;
                    for quad in raw_roi_quads {
                        let shifted = shift_and_clamp_quad(
                            &quad,
                            rx1 as f32,
                            ry1 as f32,
                            work_w as f32,
                            work_h as f32,
                        );
                        let Some(tok) = valid_quad_to_geom_token(&shifted, x_off, y_off) else {
                            continue;
                        };
                        let owned = if dedup_adjacent {
                            is_closest_matching_grid(&tok, g_idx, bordered_grids, 6.0)
                        } else {
                            token_inside_grid(&tok, g, 6.0)
                        };
                        if owned {
                            kept_pairs.push((shifted, tok));
                        }
                        if orientation_probe.is_some() {
                            all_det_quads.push(shifted);
                        }
                    }
                }

                if let Some(probe_slot) = orientation_probe.as_deref_mut()
                    && !all_det_quads.is_empty()
                    && let Some(rot_cw) =
                        detect_sideways_rotation(&all_det_quads, work_rgb, ctx, lang_cfg)?
                {
                    *probe_slot = Some(rot_cw);
                    return Ok(Vec::new());
                }
            }
        }
    }

    if !used_table_roi_det {
        let is_dense = is_dense_bordered_grid(bordered_grids);
        let is_compact = is_compact_bordered_grid(bordered_grids);
        let min_med_rh = min_grid_median_row_height(bordered_grids);
        let min_short_for_scale = if is_cpu {
            ADAPTIVE_DET_CPU_MIN_SHORT_SIDE
        } else {
            ADAPTIVE_DET_MIN_SHORT_SIDE
        };
        let can_try_scale = work_w.max(work_h) > ADAPTIVE_DET_MIN_LONG_SIDE
            && work_w.min(work_h) > min_short_for_scale
            && !(crop_box.is_some() && work_w.min(work_h) < TABLE_ROI_MIN_SHORT_SIDE_TO_SCALE);

        let mut det_scale = 1.0_f64;
        if can_try_scale && (!is_dense || min_med_rh >= DENSE_RELAX_MIN_MED_ROW_H) {
            let gray_ref = lazy_gray.get_or_insert_with(|| rgb_to_gray(work_rgb));
            let glyph_grids: &[DetectedGrid] = if crop_box.is_some() {
                &[]
            } else {
                bordered_grids
            };
            let glyph_h = estimate_glyph_height_px(
                gray_ref,
                glyph_grids,
                detect_borderless && crop_box.is_none(),
            );
            let relax_dense =
                glyph_h >= DENSE_RELAX_MIN_GLYPH_PX && min_med_rh >= DENSE_RELAX_MIN_MED_ROW_H;
            let eff_dense = if is_dense && relax_dense {
                false
            } else {
                is_dense
            };
            det_scale = pick_adaptive_det_scale(
                work_w,
                work_h,
                max_side_len,
                glyph_h,
                eff_dense,
                is_compact,
                !is_cpu,
                min_short_for_scale,
            );
        }

        let target_size = (det_scale < 1.0).then(|| {
            (
                ((f64::from(work_w) * det_scale).round() as u32).max(32),
                ((f64::from(work_h) * det_scale).round() as u32).max(32),
            )
        });
        ctx.check_cancelled()?;
        let bypass_min_upscale = crop_box.is_some() || (is_cpu && det_scale < 1.0);
        let raw_quads = base_engine.detect_with_options(
            work_rgb,
            target_size,
            bypass_min_upscale,
            Some(max_side_len),
        )?;
        if raw_quads.is_empty() {
            return Ok(Vec::new());
        }

        let mut work_quads = Vec::with_capacity(raw_quads.len());
        let mut geom_tokens = Vec::with_capacity(raw_quads.len());
        for quad in raw_quads {
            let clamped = shift_and_clamp_quad(&quad, 0.0, 0.0, work_w as f32, work_h as f32);
            if let Some(tok) = valid_quad_to_geom_token(&clamped, x_off, y_off) {
                work_quads.push(clamped);
                geom_tokens.push(tok);
            }
        }

        if let Some(probe_slot) = orientation_probe.as_deref_mut()
            && !work_quads.is_empty()
        {
            all_det_quads = work_quads.clone();
            if let Some(rot_cw) = detect_sideways_rotation(&all_det_quads, work_rgb, ctx, lang_cfg)?
            {
                *probe_slot = Some(rot_cw);
                return Ok(Vec::new());
            }
        }

        if detect_borderless && crop_box.is_none() {
            let exclude = grids_to_boxes(bordered_grids);
            target_grids.extend(detect_borderless_tables(
                &geom_tokens,
                page.width,
                page.height,
                &exclude,
            ));
        }
        if !target_grids.is_empty() {
            kept_pairs = work_quads
                .into_iter()
                .zip(geom_tokens)
                .filter(|(_, tok)| target_grids.iter().any(|g| token_inside_grid(tok, g, 6.0)))
                .collect();
        }
    }

    if kept_pairs.is_empty() {
        if let Some(probe_slot) = orientation_probe.as_deref_mut()
            && !all_det_quads.is_empty()
        {
            let is_locked = ctx.auto_state.as_ref().is_some_and(|a| a.is_locked());
            let active_lang = ctx
                .auto_state
                .as_ref()
                .filter(|_| is_locked)
                .and_then(|a| a.resolved_language())
                .unwrap_or_else(|| lang_cfg.clone());
            let fallback_lang = if is_locked { &active_lang } else { lang_cfg };
            if let Some(rot_cw) = detect_180_rotation(
                &all_det_quads,
                work_rgb,
                ctx,
                &active_lang,
                ctx.auto_state.as_deref(),
                fallback_lang,
                ctx.auto_state.as_deref(),
                !is_locked,
                !is_locked,
                true,
            )? {
                *probe_slot = Some(rot_cw);
            }
        }
        return Ok(Vec::new());
    }

    let kept_quads: Vec<OcrDetQuad> = kept_pairs.iter().map(|(q, _)| *q).collect();
    let (_valid_quads, crops) = base_engine.crop_text_regions(work_rgb, &kept_quads);
    if crops.is_empty() || _valid_quads.len() != kept_quads.len() {
        // Fallback mapping if any degenerate quad got dropped by crop_text_regions:
        // build filtered kept_tokens preserving alignment with `_valid_quads`.
        let valid_boxes: Vec<(f32, f32, f32, f32)> =
            _valid_quads.iter().map(OcrDetQuad::bounding_box).collect();
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let mut aligned_tokens = Vec::with_capacity(valid_boxes.len());
        let mut search_from = 0usize;
        for vb in &valid_boxes {
            if let Some(pos) = kept_pairs[search_from..]
                .iter()
                .position(|(q, _)| q.bounding_box() == *vb)
            {
                aligned_tokens.push(kept_pairs[search_from + pos].1.clone());
                search_from += pos + 1;
            }
        }
        if aligned_tokens.len() == crops.len() {
            kept_pairs = _valid_quads.into_iter().zip(aligned_tokens).collect();
        }
    }

    let mut rec_lines: Option<Vec<OcrRecLine>> = None;
    let mut run_with_lang: Option<ResolvedOcrLanguage> = None;
    let mut checked_180_in_lock = false;

    if let Some(ref auto) = ctx.auto_state
        && !auto.is_locked()
    {
        let collect_native_hint = || {
            page.native_tokens
                .as_deref()
                .unwrap_or(&[])
                .iter()
                .map(|t| t.text.as_str())
                .filter(|t| !t.trim().is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        };
        let collect_header_indices = || -> Vec<usize> {
            kept_pairs
                .iter()
                .enumerate()
                .filter_map(|(idx, (_, tok))| {
                    target_grids
                        .iter()
                        .any(|g| {
                            tok.cx() >= (g.x1 as f32) - 6.0
                                && tok.cx() <= (g.x2 as f32) + 6.0
                                && !g.row_bounds.is_empty()
                                && tok.cy() >= (g.row_bounds[0] as f32) - 6.0
                                && tok.cy() <= (g.row_bounds[g.num_rows().min(2)] as f32) + 6.0
                        })
                        .then_some(idx)
                })
                .collect()
        };

        if orientation_probe.is_some() {
            let _probe_guard = auto.lock_probe();
            auto.sync_from_parent_if_locked();
            if !auto.is_locked() {
                let header_indices = collect_header_indices();
                let auto_opts = ctx.auto_lang_options(collect_native_hint());
                let probe_state = AutoLangState::new_with_probe_state(
                    auto.failed_probe_pages(),
                    auto.is_uncertain(),
                    auto.probe_hint_script(),
                );
                let mut raw_h_180: Vec<RgbImage> = Vec::new();
                let mut crops_180: Vec<RgbImage> = Vec::new();
                if !all_det_quads.is_empty() {
                    let (horiz_boxes_180, _) = partition_box_orientations(&all_det_quads);
                    if horiz_boxes_180.len() >= 3 {
                        raw_h_180 = crop_axis_boxes(work_rgb, &horiz_boxes_180, ORIENT_MAX_CROPS);
                        if !raw_h_180.is_empty() {
                            crops_180 = raw_h_180.iter().map(rotate_rgb_180).collect();
                        }
                    }
                }
                let mut rot_180: Option<i32> = None;
                let mut already_checked_180 = false;
                let orient_180 = (!crops_180.is_empty()).then(|| Orientation180Probe {
                    raw_h_crops: &raw_h_180,
                    crops_180: &crops_180,
                    rotate_cw: &mut rot_180,
                    checked_180: &mut already_checked_180,
                });
                let (_code, lines) = probe_state.resolve_crops_with_orientation_cancel(
                    &crops,
                    &header_indices,
                    ctx.accelerator.resolve()?,
                    &auto_opts,
                    orient_180,
                    ctx.cancel_check,
                )?;
                if let Some(hint) = probe_state.probe_hint_script() {
                    auto.record_probe_hint_script(Some(&hint));
                }
                if let Some(rot_cw) = rot_180
                    && matches!(rot_cw, 90 | 180 | 270)
                {
                    if let Some(probe_slot) = orientation_probe.as_deref_mut() {
                        *probe_slot = Some(rot_cw);
                    }
                    return Ok(Vec::new());
                }
                checked_180_in_lock = true;
                if let Some(probe_slot) = orientation_probe.as_deref_mut()
                    && !already_checked_180
                    && !all_det_quads.is_empty()
                {
                    let s0_lock = weighted_rec_score(&lines, Some(crops.len()));
                    let non_empty_lock = lines.iter().filter(|l| !l.text.trim().is_empty()).count();
                    if (s0_lock < ORIENT_HIGH_CONF_SHORTCIRCUIT || non_empty_lock < 3)
                        && let Some(rot_cw) = detect_180_rotation(
                            &all_det_quads,
                            work_rgb,
                            ctx,
                            probe_state.resolved_language().as_ref().unwrap_or(lang_cfg),
                            Some(&probe_state),
                            lang_cfg,
                            Some(auto.as_ref()),
                            false,
                            true,
                            false,
                        )?
                    {
                        *probe_slot = Some(rot_cw);
                        return Ok(Vec::new());
                    }
                }
                auto.commit_from_probe(&probe_state);
                rec_lines = Some(lines);
            } else {
                run_with_lang = Some(auto.resolved_language().unwrap_or_else(|| lang_cfg.clone()));
            }
        } else {
            // `resolve_crops_with_cancel` acquires `auto.probe_mutex` internally; do not lock twice.
            let header_indices = collect_header_indices();
            let auto_opts = ctx.auto_lang_options(collect_native_hint());
            let (_code, lines) = auto.resolve_crops_with_cancel(
                &crops,
                &header_indices,
                ctx.accelerator.resolve()?,
                &auto_opts,
                ctx.cancel_check,
            )?;
            rec_lines = Some(lines);
        }
    } else {
        run_with_lang = Some(
            ctx.auto_state
                .as_ref()
                .filter(|a| a.is_locked())
                .and_then(|a| a.resolved_language())
                .unwrap_or_else(|| lang_cfg.clone()),
        );
    }

    let final_lines = match rec_lines {
        Some(lines) => lines,
        None => {
            let target_lang = run_with_lang.as_ref().unwrap_or(lang_cfg);
            let eng = ctx.get_det_engine(target_lang)?;
            eng.recognize_crops_with_cancel(&crops, true, ctx.cancel_check)?
        }
    };

    if let Some(probe_slot) = orientation_probe
        && !all_det_quads.is_empty()
        && !checked_180_in_lock
    {
        let s0 = weighted_rec_score(&final_lines, Some(crops.len()));
        let non_empty = final_lines
            .iter()
            .filter(|l| !l.text.trim().is_empty())
            .count();
        if s0 < ORIENT_HIGH_CONF_SHORTCIRCUIT || non_empty < 3 {
            let is_locked = ctx.auto_state.as_ref().is_some_and(|a| a.is_locked());
            let active_lang = ctx
                .auto_state
                .as_ref()
                .filter(|_| is_locked)
                .and_then(|a| a.resolved_language())
                .unwrap_or_else(|| lang_cfg.clone());
            let fallback_lang = if is_locked { &active_lang } else { lang_cfg };
            let fallback_auto = if is_locked {
                ctx.auto_state.as_deref()
            } else {
                None
            };
            if let Some(rot_cw) = detect_180_rotation(
                &all_det_quads,
                work_rgb,
                ctx,
                &active_lang,
                ctx.auto_state.as_deref(),
                fallback_lang,
                fallback_auto,
                false,
                !is_locked,
                false,
            )? {
                *probe_slot = Some(rot_cw);
                return Ok(Vec::new());
            }
        }
    }

    let (active_resolved, auto_detected_code) = match ctx.auto_state.as_ref() {
        Some(auto) => (auto.resolved_language(), auto.detected_code()),
        None => (None, None),
    };
    let include_uk_be_i = is_uk_be_ocr_context(
        &ctx.config.ocr_lang,
        ctx.config.ocr_lang_hint.as_deref(),
        active_resolved.as_ref().or(Some(lang_cfg)),
        auto_detected_code.as_deref(),
    );

    let mut tokens = Vec::with_capacity(final_lines.len().min(kept_pairs.len()));
    for (line, (_, geom_tok)) in final_lines.into_iter().zip(kept_pairs) {
        if !line.confidence.is_finite() || line.confidence < ctx.min_conf {
            continue;
        }
        let cleaned =
            normalize_ocr_homoglyphs_with_options(&clean_cell_text(&line.text), include_uk_be_i);
        if cleaned.is_empty() {
            continue;
        }
        tokens.push(OcrToken {
            text: cleaned,
            x1: geom_tok.x1,
            y1: geom_tok.y1,
            x2: geom_tok.x2,
            y2: geom_tok.y2,
            confidence: line.confidence,
        });
    }

    let reuse_gray = if crop_box.is_none() {
        lazy_gray.as_ref()
    } else {
        None
    };
    Ok(repair_ocr_currency_tokens(tokens, &page.image, reuse_gray))
}

fn score_orientation_crops(
    crops: &[RgbImage],
    ctx: &PipelineContext<'_>,
    base_lang: &ResolvedOcrLanguage,
    auto_state: Option<&AutoLangState>,
    allow_auto_probe: bool,
) -> Result<f32> {
    let rec_opts = OcrEngineOptions {
        strict_device: ctx.config.strict_device,
        workers: Some(ctx.effective_workers),
        intra_threads: None,
        use_cls: false,
        cls_model_path: None,
        max_side_len: ctx.max_side_len,
        min_confidence: 0.0,
        offline: Some(true),
    };
    score_orientation_crops_with_hooks(
        crops,
        ctx,
        base_lang,
        auto_state,
        allow_auto_probe,
        || {
            list_installed_auto_probe_candidates_partitioned(
                ctx.config.lang_dir.as_deref(),
                ctx.config.ocr_lang_hint.as_deref(),
            )
        },
        |lang_cfg, batch, cancel_check| {
            recognize_crops_rec_only_offline_with_cancel(
                lang_cfg,
                ctx.accelerator.resolve()?,
                &rec_opts,
                batch,
                cancel_check,
            )
        },
    )
}

fn probe_orientation_candidate_lines<R>(
    cand_code: &str,
    crops: &[RgbImage],
    ctx: &PipelineContext<'_>,
    recognize: &mut R,
) -> Result<(f32, usize)>
where
    R: FnMut(&ResolvedOcrLanguage, &[RgbImage], Option<CancelCheck<'_>>) -> Result<Vec<OcrRecLine>>,
{
    if crops.is_empty() {
        return Ok((0.0, 0));
    }
    let Ok(cand_cfg) =
        resolve_ocr_language_by_name(Some(cand_code), ctx.config.lang_dir.as_deref())
    else {
        return Ok((0.0, 0));
    };
    let tripped = std::sync::atomic::AtomicBool::new(false);
    let trip_cb = ctx.cancel_check.map(|cb| {
        let tripped_ref = &tripped;
        move || -> Result<()> {
            let res = cb();
            if res.is_err() {
                tripped_ref.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            res
        }
    });
    let cand_lines = match recognize(
        &cand_cfg,
        crops,
        trip_cb.as_ref().map(|f| f as CancelCheck<'_>),
    ) {
        Ok(lines) => lines,
        Err(err)
            if tripped.load(std::sync::atomic::Ordering::Relaxed)
                || matches!(err, PdfToCsvError::Cancelled(_)) =>
        {
            return Err(err);
        }
        Err(_) => return Ok((0.0, 0)),
    };
    let Some((_med_conf, native_chars, _indices)) =
        evaluate_candidate_native_lines(&cand_lines, cand_code, crops.len())
    else {
        return Ok((0.0, 0));
    };
    Ok((
        weighted_rec_score(&cand_lines, Some(crops.len())),
        native_chars,
    ))
}

fn score_orientation_crops_with_hooks<L, R>(
    crops: &[RgbImage],
    ctx: &PipelineContext<'_>,
    base_lang: &ResolvedOcrLanguage,
    auto_state: Option<&AutoLangState>,
    allow_auto_probe: bool,
    list_candidates: L,
    mut recognize: R,
) -> Result<f32>
where
    L: FnOnce() -> (Vec<String>, Vec<String>),
    R: FnMut(&ResolvedOcrLanguage, &[RgbImage], Option<CancelCheck<'_>>) -> Result<Vec<OcrRecLine>>,
{
    if crops.is_empty() {
        return Ok(0.0);
    }
    ctx.check_cancelled()?;
    let lines = recognize(base_lang, crops, ctx.cancel_check)?;
    let base_score = weighted_rec_score(&lines, Some(crops.len()));
    let mut best_score = base_score;
    let mut best_code: Option<String> = None;

    if best_score < ORIENT_HIGH_CONF_SHORTCIRCUIT
        && allow_auto_probe
        && is_auto_language(&ctx.config.ocr_lang)
        && auto_state.is_none_or(|a| !a.is_locked())
    {
        let (mut core_cands, mut extra_cands) = list_candidates();
        let hint_script = auto_state.and_then(AutoLangState::probe_hint_script);
        prioritize_probe_script(&mut core_cands, &mut extra_cands, hint_script.as_deref());
        let mut short_circuited = false;

        let mut try_cand = |cand_code: &str,
                            best_score: &mut f32,
                            best_code: &mut Option<String>|
         -> Result<bool> {
            ctx.check_cancelled()?;
            let is_core_script = is_core_probe_script(cand_code);
            let (cand_weighted, script_chars) =
                probe_orientation_candidate_lines(cand_code, crops, ctx, &mut recognize)?;
            if cand_weighted > *best_score {
                *best_score = cand_weighted;
                *best_code = Some(cand_code.to_owned());
            }
            if *best_score >= 0.90 {
                return Ok(true);
            }
            Ok(is_core_script
                && cand_weighted >= ORIENT_CORE_SHORTCIRCUIT_CONF
                && script_chars >= ORIENT_CORE_SHORTCIRCUIT_CHARS
                && (cand_weighted - base_score) >= ORIENT_CORE_SHORTCIRCUIT_MARGIN)
        };

        for cand_code in &core_cands {
            if try_cand(cand_code, &mut best_score, &mut best_code)? {
                short_circuited = true;
                break;
            }
        }

        let core_clear = best_code.as_deref().is_some_and(is_core_probe_script)
            && best_score >= ORIENT_SKIP_EXTRA_CONF
            && (best_score - base_score) >= ORIENT_SKIP_EXTRA_MARGIN;
        if !short_circuited && !core_clear {
            for cand_code in &extra_cands {
                if try_cand(cand_code, &mut best_score, &mut best_code)? {
                    break;
                }
            }
        }

        if let Some(ref code) = best_code
            && best_score >= ORIENT_SIDEWAYS_MIN_SCORE
            && let Some(auto) = auto_state
        {
            auto.record_probe_hint_script(Some(code));
        }
    }
    Ok(best_score)
}

#[allow(clippy::too_many_arguments)]
fn score_orientation_pair(
    crops_a: &[RgbImage],
    crops_b: &[RgbImage],
    ctx: &PipelineContext<'_>,
    base_lang: &ResolvedOcrLanguage,
    auto_state: Option<&AutoLangState>,
    allow_auto_probe: bool,
    shortcircuit_a_only: bool,
) -> Result<(f32, f32)> {
    let rec_opts = OcrEngineOptions {
        strict_device: ctx.config.strict_device,
        workers: Some(ctx.effective_workers),
        intra_threads: None,
        use_cls: false,
        cls_model_path: None,
        max_side_len: ctx.max_side_len,
        min_confidence: 0.0,
        offline: Some(true),
    };
    score_orientation_pair_with_hooks(
        crops_a,
        crops_b,
        ctx,
        base_lang,
        auto_state,
        allow_auto_probe,
        shortcircuit_a_only,
        || {
            list_installed_auto_probe_candidates_partitioned(
                ctx.config.lang_dir.as_deref(),
                ctx.config.ocr_lang_hint.as_deref(),
            )
        },
        |lang_cfg, batch, cancel_check| {
            recognize_crops_rec_only_offline_with_cancel(
                lang_cfg,
                ctx.accelerator.resolve()?,
                &rec_opts,
                batch,
                cancel_check,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn score_orientation_pair_with_hooks<L, R>(
    crops_a: &[RgbImage],
    crops_b: &[RgbImage],
    ctx: &PipelineContext<'_>,
    base_lang: &ResolvedOcrLanguage,
    auto_state: Option<&AutoLangState>,
    allow_auto_probe: bool,
    shortcircuit_a_only: bool,
    list_candidates: L,
    mut recognize: R,
) -> Result<(f32, f32)>
where
    L: FnOnce() -> (Vec<String>, Vec<String>),
    R: FnMut(&ResolvedOcrLanguage, &[RgbImage], Option<CancelCheck<'_>>) -> Result<Vec<OcrRecLine>>,
{
    if crops_a.is_empty() && crops_b.is_empty() {
        return Ok((0.0, 0.0));
    }
    ctx.check_cancelled()?;
    let mut best_a = if crops_a.is_empty() {
        0.0
    } else {
        let lines_a = recognize(base_lang, crops_a, ctx.cancel_check)?;
        weighted_rec_score(&lines_a, Some(crops_a.len()))
    };
    if shortcircuit_a_only && best_a >= ORIENT_HIGH_CONF_SHORTCIRCUIT {
        return Ok((best_a, 0.0));
    }
    ctx.check_cancelled()?;
    let mut best_b = if crops_b.is_empty() {
        0.0
    } else {
        let lines_b = recognize(base_lang, crops_b, ctx.cancel_check)?;
        weighted_rec_score(&lines_b, Some(crops_b.len()))
    };
    if best_a.max(best_b) >= ORIENT_HIGH_CONF_SHORTCIRCUIT {
        return Ok((best_a, best_b));
    }

    if allow_auto_probe
        && is_auto_language(&ctx.config.ocr_lang)
        && auto_state.is_none_or(|a| !a.is_locked())
    {
        let (mut core_cands, mut extra_cands) = list_candidates();
        let hint_script = auto_state.and_then(AutoLangState::probe_hint_script);
        prioritize_probe_script(&mut core_cands, &mut extra_cands, hint_script.as_deref());
        struct PairScoreState {
            best_a: f32,
            best_b: f32,
            best_code_a: Option<String>,
            best_code_b: Option<String>,
        }
        let mut pair_state = PairScoreState {
            best_a,
            best_b,
            best_code_a: None,
            best_code_b: None,
        };
        let mut short_circuited = false;

        let mut try_pair_cand = |cand_code: &str, st: &mut PairScoreState| -> Result<bool> {
            ctx.check_cancelled()?;
            let is_core_script = is_core_probe_script(cand_code);
            let (wa, chars_a) = if crops_a.is_empty() {
                (0.0, 0)
            } else {
                probe_orientation_candidate_lines(cand_code, crops_a, ctx, &mut recognize)?
            };
            if wa > st.best_a {
                st.best_a = wa;
                st.best_code_a = Some(cand_code.to_owned());
            }
            ctx.check_cancelled()?;
            let (wb, chars_b) = if crops_b.is_empty() {
                (0.0, 0)
            } else {
                probe_orientation_candidate_lines(cand_code, crops_b, ctx, &mut recognize)?
            };
            if wb > st.best_b {
                st.best_b = wb;
                st.best_code_b = Some(cand_code.to_owned());
            }
            if st.best_a.max(st.best_b) >= 0.90 && (st.best_a - st.best_b).abs() >= 0.10 {
                return Ok(true);
            }
            let (win_w, win_chars) = if wa >= wb {
                (wa, chars_a)
            } else {
                (wb, chars_b)
            };
            Ok(is_core_script
                && win_w >= ORIENT_CORE_SHORTCIRCUIT_CONF
                && win_chars >= ORIENT_CORE_SHORTCIRCUIT_CHARS
                && (st.best_a - st.best_b).abs() >= ORIENT_CORE_SHORTCIRCUIT_MARGIN
                && win_w >= st.best_a.max(st.best_b) - 1e-6)
        };

        for cand_code in &core_cands {
            if try_pair_cand(cand_code, &mut pair_state)? {
                short_circuited = true;
                break;
            }
        }

        let pair_winner_code = if pair_state.best_a >= pair_state.best_b {
            pair_state.best_code_a.as_deref()
        } else {
            pair_state.best_code_b.as_deref()
        };
        let core_clear = pair_winner_code.is_some_and(is_core_probe_script)
            && pair_state.best_a.max(pair_state.best_b) >= ORIENT_SKIP_EXTRA_CONF
            && (pair_state.best_a - pair_state.best_b).abs() >= ORIENT_SKIP_EXTRA_MARGIN;
        if !short_circuited && !core_clear {
            for cand_code in &extra_cands {
                if try_pair_cand(cand_code, &mut pair_state)? {
                    break;
                }
            }
        }

        best_a = pair_state.best_a;
        best_b = pair_state.best_b;
        let winner_code = if best_a >= best_b {
            pair_state.best_code_a.as_deref()
        } else {
            pair_state.best_code_b.as_deref()
        };
        if let Some(code) = winner_code
            && best_a.max(best_b) >= ORIENT_SIDEWAYS_MIN_SCORE
            && let Some(auto) = auto_state
        {
            auto.record_probe_hint_script(Some(code));
        }
    }

    Ok((best_a, best_b))
}

fn detect_sideways_rotation(
    quads: &[OcrDetQuad],
    work_rgb: &RgbImage,
    ctx: &PipelineContext<'_>,
    lang_cfg: &ResolvedOcrLanguage,
) -> Result<Option<i32>> {
    let (horiz, vert) = partition_box_orientations(quads);
    if vert.len() < 3 || (vert.len() as f32) <= (horiz.len() as f32) * 1.5 {
        return Ok(None);
    }
    let raw_v = crop_axis_boxes(work_rgb, &vert, ORIENT_MAX_CROPS);
    if raw_v.is_empty() {
        return Ok(None);
    }
    let crops_90: Vec<RgbImage> = raw_v.iter().map(rotate_rgb_90_cw).collect();
    let crops_270: Vec<RgbImage> = raw_v.iter().map(rotate_rgb_90_ccw).collect();

    let is_locked = ctx.auto_state.as_ref().is_some_and(|a| a.is_locked());
    let base_lang = ctx
        .auto_state
        .as_ref()
        .filter(|_| is_locked)
        .and_then(|a| a.resolved_language())
        .unwrap_or_else(|| lang_cfg.clone());

    let (s90, s270) = score_orientation_pair(
        &crops_90,
        &crops_270,
        ctx,
        &base_lang,
        ctx.auto_state.as_deref(),
        !is_locked,
        false,
    )?;
    if s90.max(s270) < ORIENT_SIDEWAYS_MIN_SCORE {
        return Ok(None);
    }
    Ok(Some(if s90 >= s270 { 90 } else { 270 }))
}

#[allow(clippy::too_many_arguments)]
fn detect_180_rotation(
    quads: &[OcrDetQuad],
    work_rgb: &RgbImage,
    ctx: &PipelineContext<'_>,
    upright_lang: &ResolvedOcrLanguage,
    upright_auto_state: Option<&AutoLangState>,
    fallback_lang: &ResolvedOcrLanguage,
    fallback_auto_state: Option<&AutoLangState>,
    allow_auto_probe_upright: bool,
    allow_auto_probe_180: bool,
    shortcircuit_on_upright: bool,
) -> Result<Option<i32>> {
    let (horiz, _) = partition_box_orientations(quads);
    if horiz.len() < 3 {
        return Ok(None);
    }
    let raw_h = crop_axis_boxes(work_rgb, &horiz, ORIENT_MAX_CROPS);
    if raw_h.is_empty() {
        return Ok(None);
    }
    let crops_180: Vec<RgbImage> = raw_h.iter().map(rotate_rgb_180).collect();
    let (sa, sb) =
        if allow_auto_probe_upright && allow_auto_probe_180 && upright_lang == fallback_lang {
            score_orientation_pair(
                &raw_h,
                &crops_180,
                ctx,
                fallback_lang,
                fallback_auto_state.or(upright_auto_state),
                true,
                shortcircuit_on_upright,
            )?
        } else {
            let sa = score_orientation_crops(
                &raw_h,
                ctx,
                upright_lang,
                upright_auto_state,
                allow_auto_probe_upright,
            )?;
            if shortcircuit_on_upright && sa >= ORIENT_HIGH_CONF_SHORTCIRCUIT {
                return Ok(None);
            }
            let sb = score_orientation_crops(
                &crops_180,
                ctx,
                fallback_lang,
                fallback_auto_state,
                allow_auto_probe_180,
            )?;
            (sa, sb)
        };
    if sb >= ORIENT_180_MIN_SCORE && sb > sa + ORIENT_180_MIN_MARGIN {
        return Ok(Some(180));
    }
    Ok(None)
}

fn partition_box_orientations(quads: &[OcrDetQuad]) -> (Vec<OrientedBox>, Vec<OrientedBox>) {
    let mut horiz = Vec::new();
    let mut vert = Vec::new();
    for q in quads {
        let (x1, y1, x2, y2) = q.bounding_box();
        let bw = x2 - x1;
        let bh = y2 - y1;
        if bw <= 6.0 || bh <= 6.0 {
            continue;
        }
        let rect = (
            x1.floor().max(0.0) as u32,
            y1.floor().max(0.0) as u32,
            x2.ceil().max(0.0) as u32,
            y2.ceil().max(0.0) as u32,
        );
        let area = bw * bh;
        if bw > bh * ORIENT_ASPECT_RATIO {
            horiz.push((area, bw / bh, rect));
        } else if bh > bw * ORIENT_ASPECT_RATIO {
            vert.push((area, bh / bw, rect));
        }
    }
    (horiz, vert)
}

fn crop_axis_boxes(rgb: &RgbImage, items: &[OrientedBox], max_crops: usize) -> Vec<RgbImage> {
    if items.is_empty() {
        return Vec::new();
    }
    let (w, h) = rgb.dimensions();
    let mut ordered = items.to_vec();
    ordered.sort_by(|a, b| (b.1 * b.0.sqrt()).total_cmp(&(a.1 * a.0.sqrt())));

    let mut crops = Vec::with_capacity(max_crops.min(ordered.len()));
    for (_, _, (rx1, ry1, rx2, ry2)) in ordered {
        let x1 = rx1.min(w);
        let y1 = ry1.min(h);
        let x2 = rx2.min(w);
        let y2 = ry2.min(h);
        if x2.saturating_sub(x1) < 6 || y2.saturating_sub(y1) < 6 {
            continue;
        }
        crops.push(image::imageops::crop_imm(rgb, x1, y1, x2 - x1, y2 - y1).to_image());
        if crops.len() >= max_crops {
            break;
        }
    }
    crops
}

// ============================================================================
// Page Image Scaling / Rotation / Deskew / Fast-Path Helpers
// ============================================================================

fn ensure_page_rgb_from_gray(page: &mut PageImage) {
    if (page.image.width() == 0 || page.image.height() == 0)
        && let Some(ref gray) = page.gray
    {
        page.image = gray_to_rgb_image(gray);
    }
}

fn get_page_gray(page: &PageImage) -> Cow<'_, GrayImage> {
    if let Some(ref gray) = page.gray
        && gray.dimensions() == (page.width, page.height)
    {
        return Cow::Borrowed(gray);
    }
    Cow::Owned(rgb_to_gray(&page.image))
}

fn rotate_page_image(page: PageImage, angle_cw: i32) -> Result<PageImage> {
    if !matches!(angle_cw, 90 | 180 | 270) {
        return Ok(page);
    }
    let (base_img, render_dpi) = if let Some(ref ensure_rgb) = page.ensure_full_rgb {
        (ensure_rgb()?, None)
    } else {
        (page.image, page.render_dpi)
    };
    let rotated_img = match angle_cw {
        90 => rotate_rgb_90_cw(&base_img),
        180 => rotate_rgb_180(&base_img),
        _ => rotate_rgb_90_ccw(&base_img),
    };
    let (width, height) = rotated_img.dimensions();
    Ok(PageImage {
        page_number: page.page_number,
        image_index: page.image_index,
        image: rotated_img,
        width,
        height,
        source_mode: page.source_mode,
        skew_angle: page.skew_angle,
        rotation_angle: (page.rotation_angle + angle_cw) % 360,
        native_tokens: None,
        has_native_text: false,
        has_raster_scan: page.has_raster_scan,
        gray: None,
        render_dpi,
        ensure_full_rgb: None,
    })
}

fn deskew_only_page(page: PageImage) -> PageImage {
    let (deskewed_img, post_skew) = deskew_image(&page.image, 15.0);
    if post_skew == 0.0 {
        return page;
    }
    let (width, height) = deskewed_img.dimensions();
    PageImage {
        page_number: page.page_number,
        image_index: page.image_index,
        image: deskewed_img,
        width,
        height,
        source_mode: page.source_mode,
        skew_angle: post_skew,
        rotation_angle: page.rotation_angle,
        native_tokens: None,
        has_native_text: false,
        has_raster_scan: page.has_raster_scan,
        gray: None,
        render_dpi: page.render_dpi,
        ensure_full_rgb: None,
    }
}

fn rotate_and_deskew_page(
    page: PageImage,
    angle_cw: i32,
    config: &ExtractionConfig,
) -> Result<PageImage> {
    let mut rotated = rotate_page_image(page, angle_cw)?;
    if config.deskew {
        rotated = deskew_only_page(rotated);
    }
    Ok(rotated)
}

fn prepare_ocr_page(
    page: &PageImage,
    cache: &mut Option<(PageImage, f32, f32, f32, f32)>,
) -> Result<(PageImage, f32, f32, f32, f32)> {
    if let Some(cached) = cache {
        return Ok(cached.clone());
    }
    let mut ocr_page = page.clone();
    let mut sx = 1.0_f32;
    let mut sy = 1.0_f32;
    let mut inv_sx = 1.0_f32;
    let mut inv_sy = 1.0_f32;

    if let Some(ref ensure_rgb) = page.ensure_full_rgb {
        let full_rgb = ensure_rgb()?;
        let (rw, rh) = full_rgb.dimensions();
        if rw > 0
            && rh > 0
            && page.width > 0
            && page.height > 0
            && (rw != page.width || rh != page.height)
        {
            sx = rw as f32 / page.width as f32;
            sy = rh as f32 / page.height as f32;
            inv_sx = page.width as f32 / rw as f32;
            inv_sy = page.height as f32 / rh as f32;
            let scaled_tokens = page.native_tokens.as_ref().map(|toks| {
                toks.iter()
                    .map(|t| OcrToken {
                        text: t.text.clone(),
                        x1: t.x1 * sx,
                        y1: t.y1 * sy,
                        x2: t.x2 * sx,
                        y2: t.y2 * sy,
                        confidence: t.confidence,
                    })
                    .collect()
            });
            ocr_page = PageImage {
                page_number: page.page_number,
                image_index: page.image_index,
                image: full_rgb,
                width: rw,
                height: rh,
                source_mode: page.source_mode,
                skew_angle: page.skew_angle,
                rotation_angle: page.rotation_angle,
                native_tokens: scaled_tokens,
                has_native_text: page.has_native_text,
                has_raster_scan: page.has_raster_scan,
                gray: None,
                render_dpi: None,
                ensure_full_rgb: None,
            };
        } else {
            ocr_page.image = full_rgb;
            ocr_page.gray = None;
            ocr_page.ensure_full_rgb = None;
        }
    } else {
        ensure_page_rgb_from_gray(&mut ocr_page);
    }

    let res = (ocr_page, sx, sy, inv_sx, inv_sy);
    *cache = Some(res.clone());
    Ok(res)
}

fn scale_detected_grid(
    grid: &DetectedGrid,
    sx: f32,
    sy: f32,
    max_w: u32,
    max_h: u32,
) -> DetectedGrid {
    let scale_x = |x: u32| ((x as f32 * sx).round().max(0.0) as u32).min(max_w);
    let scale_y = |y: u32| ((y as f32 * sy).round().max(0.0) as u32).min(max_h);
    DetectedGrid {
        x1: scale_x(grid.x1),
        y1: scale_y(grid.y1),
        x2: scale_x(grid.x2),
        y2: scale_y(grid.y2),
        row_bounds: grid.row_bounds.iter().map(|&y| scale_y(y)).collect(),
        col_bounds: grid.col_bounds.iter().map(|&x| scale_x(x)).collect(),
        has_borders: grid.has_borders,
        cell_merges: grid.cell_merges.clone(),
    }
}

fn offset_detected_grid(grid: DetectedGrid, dx: u32, dy: u32) -> DetectedGrid {
    DetectedGrid {
        x1: grid.x1 + dx,
        y1: grid.y1 + dy,
        x2: grid.x2 + dx,
        y2: grid.y2 + dy,
        row_bounds: grid.row_bounds.into_iter().map(|y| y + dy).collect(),
        col_bounds: grid.col_bounds.into_iter().map(|x| x + dx).collect(),
        has_borders: grid.has_borders,
        cell_merges: grid.cell_merges,
    }
}

fn shift_and_clamp_quad(quad: &OcrDetQuad, dx: f32, dy: f32, max_w: f32, max_h: f32) -> OcrDetQuad {
    let mut pts = quad.points;
    for p in &mut pts {
        p.0 = (p.0 + dx).clamp(0.0, max_w);
        p.1 = (p.1 + dy).clamp(0.0, max_h);
    }
    OcrDetQuad {
        points: pts,
        score: quad.score,
    }
}

fn valid_quad_to_geom_token(quad: &OcrDetQuad, x_off: f32, y_off: f32) -> Option<OcrToken> {
    let (bx1, by1, bx2, by2) = quad.bounding_box();
    if (bx2 - bx1) < 2.0 || (by2 - by1) < 2.0 {
        return None;
    }
    let pts = quad.points;
    let dist = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1);
    let edge_w = dist(pts[0], pts[1]).max(dist(pts[2], pts[3]));
    let edge_h = dist(pts[0], pts[3]).max(dist(pts[1], pts[2]));
    if edge_w < 2.0 || edge_h < 2.0 {
        return None;
    }
    Some(OcrToken::new(
        "x",
        bx1 + x_off,
        by1 + y_off,
        bx2 + x_off,
        by2 + y_off,
    ))
}

// ============================================================================
// Geometry, Adaptive Det Sizing, Blank-Page & Promoted Borderless Helpers
// ============================================================================

fn compute_max_side_len(dpi: u32) -> u32 {
    if dpi <= 250 {
        DEFAULT_MAX_SIDE_LEN
    } else {
        ((f64::from(dpi) * 11.5).round() as u32).clamp(DEFAULT_MAX_SIDE_LEN, MAX_HIGH_DPI_SIDE_LEN)
    }
}

fn regions_to_boxes(regions: &[LayoutRegion]) -> Vec<BBox4> {
    regions.iter().map(|r| (r.x1, r.y1, r.x2, r.y2)).collect()
}

fn grids_to_boxes(grids: &[DetectedGrid]) -> Vec<BBox4> {
    grids
        .iter()
        .map(|g| (g.x1 as f32, g.y1 as f32, g.x2 as f32, g.y2 as f32))
        .collect()
}

fn filter_effective_pictures(
    pictures: &[LayoutRegion],
    page_w: u32,
    page_h: u32,
) -> Vec<LayoutRegion> {
    let page_area = f64::from(page_w.max(1)) * f64::from(page_h.max(1));
    pictures
        .iter()
        .filter(|pic| {
            let area =
                f64::from((pic.x2 - pic.x1).max(0.0)) * f64::from((pic.y2 - pic.y1).max(0.0));
            (area / page_area) < MAX_PICTURE_PAGE_AREA_RATIO
        })
        .cloned()
        .collect()
}

fn region_overlap_ratio(a: &LayoutRegion, b: &LayoutRegion) -> f64 {
    let iw = f64::from((a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0));
    let ih = f64::from((a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0));
    if iw <= 0.0 || ih <= 0.0 {
        return 0.0;
    }
    let area_a = (f64::from(a.x2 - a.x1) * f64::from(a.y2 - a.y1)).max(1.0);
    let area_b = (f64::from(b.x2 - b.x1) * f64::from(b.y2 - b.y1)).max(1.0);
    (iw * ih) / area_a.min(area_b)
}

fn grid_box_coverage(grid: &DetectedGrid, region: BBox4) -> f64 {
    let gw = f64::from(grid.x2.saturating_sub(grid.x1));
    let gh = f64::from(grid.y2.saturating_sub(grid.y1));
    let grid_area = gw * gh;
    if grid_area <= 0.0 {
        return 0.0;
    }
    let ix1 = f64::from(grid.x1).max(f64::from(region.0));
    let iy1 = f64::from(grid.y1).max(f64::from(region.1));
    let ix2 = f64::from(grid.x2).min(f64::from(region.2));
    let iy2 = f64::from(grid.y2).min(f64::from(region.3));
    ((ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0)) / grid_area
}

fn build_padded_roi_rect(
    reg: &LayoutRegion,
    pad: u32,
    page_w: u32,
    page_h: u32,
) -> Option<RoiRect> {
    let rx1 = (reg.x1.floor().max(0.0) as u32).saturating_sub(pad);
    let ry1 = (reg.y1.floor().max(0.0) as u32).saturating_sub(pad);
    let rx2 = (reg.x2.ceil().max(0.0) as u32)
        .saturating_add(pad)
        .min(page_w);
    let ry2 = (reg.y2.ceil().max(0.0) as u32)
        .saturating_add(pad)
        .min(page_h);
    (rx2 > rx1 && ry2 > ry1).then_some((rx1, ry1, rx2, ry2))
}

fn token_inside_grid(tok: &OcrToken, grid: &DetectedGrid, margin: f32) -> bool {
    let cx = tok.cx();
    let cy = tok.cy();
    cx >= (grid.x1 as f32 - margin)
        && cx <= (grid.x2 as f32 + margin)
        && cy >= (grid.y1 as f32 - margin)
        && cy <= (grid.y2 as f32 + margin)
}

fn point_to_grid_dist_sq(cx: f32, cy: f32, grid: &DetectedGrid) -> f32 {
    let dx = if cx < grid.x1 as f32 {
        grid.x1 as f32 - cx
    } else if cx > grid.x2 as f32 {
        cx - grid.x2 as f32
    } else {
        0.0
    };
    let dy = if cy < grid.y1 as f32 {
        grid.y1 as f32 - cy
    } else if cy > grid.y2 as f32 {
        cy - grid.y2 as f32
    } else {
        0.0
    };
    dx * dx + dy * dy
}

fn is_closest_matching_grid(
    tok: &OcrToken,
    grid_idx: usize,
    grids: &[DetectedGrid],
    margin: f32,
) -> bool {
    let target = &grids[grid_idx];
    if !token_inside_grid(tok, target, margin) {
        return false;
    }
    if grids.len() <= 1 {
        return true;
    }
    let (cx, cy) = (tok.cx(), tok.cy());
    let mut best_idx = grid_idx;
    let mut best_dist = point_to_grid_dist_sq(cx, cy, target);
    for (other_idx, other) in grids.iter().enumerate() {
        if other_idx == grid_idx || !token_inside_grid(tok, other, margin) {
            continue;
        }
        let dist = point_to_grid_dist_sq(cx, cy, other);
        if dist < best_dist || (dist == best_dist && other_idx < best_idx) {
            best_dist = dist;
            best_idx = other_idx;
        }
    }
    best_idx == grid_idx
}

fn count_populated_grid_cells(grid: &DetectedGrid, tokens: &[OcrToken]) -> usize {
    const MARGIN: f32 = 6.0;
    let mut populated: HashSet<(usize, usize)> = HashSet::new();
    let n_rows = grid.num_rows();
    let n_cols = grid.num_cols();

    for tok in tokens {
        let (cx, cy) = (tok.cx(), tok.cy());
        if !token_inside_grid(tok, grid, MARGIN) {
            continue;
        }
        let r_idx = (0..n_rows).find(|&r| {
            cy >= (grid.row_bounds[r] as f32 - MARGIN)
                && cy <= (grid.row_bounds[r + 1] as f32 + MARGIN)
        });
        let c_idx = (0..n_cols).find(|&c| {
            cx >= (grid.col_bounds[c] as f32 - MARGIN)
                && cx <= (grid.col_bounds[c + 1] as f32 + MARGIN)
        });
        if let (Some(r), Some(c)) = (r_idx, c_idx) {
            populated.insert((r, c));
        }
    }
    populated.len()
}

fn count_populated_grid_cells_refs(grid: &DetectedGrid, tokens: &[&OcrToken]) -> usize {
    const MARGIN: f32 = 6.0;
    let mut populated: HashSet<(usize, usize)> = HashSet::new();
    let n_rows = grid.num_rows();
    let n_cols = grid.num_cols();

    for &tok in tokens {
        let (cx, cy) = (tok.cx(), tok.cy());
        if !token_inside_grid(tok, grid, MARGIN) {
            continue;
        }
        let r_idx = (0..n_rows).find(|&r| {
            cy >= (grid.row_bounds[r] as f32 - MARGIN)
                && cy <= (grid.row_bounds[r + 1] as f32 + MARGIN)
        });
        let c_idx = (0..n_cols).find(|&c| {
            cx >= (grid.col_bounds[c] as f32 - MARGIN)
                && cx <= (grid.col_bounds[c + 1] as f32 + MARGIN)
        });
        if let (Some(r), Some(c)) = (r_idx, c_idx) {
            populated.insert((r, c));
        }
    }
    populated.len()
}

fn roi_has_native_population(
    roi_native_tokens: &[&OcrToken],
    matched_grids: &[&DetectedGrid],
) -> bool {
    if !matched_grids.is_empty() {
        return roi_native_tokens.len() >= 2
            && matched_grids
                .iter()
                .all(|g| count_populated_grid_cells_refs(g, roi_native_tokens) >= 2);
    }
    roi_native_tokens.len() >= LAYOUT_MIN_NATIVE_ROI_TOKENS
}

fn mark_overlapping_grids_consumed(
    extracted_grid: &DetectedGrid,
    vetoed_safe_grids: &[DetectedGrid],
    consumed: &mut HashSet<usize>,
) {
    let ext_box = (
        extracted_grid.x1 as f32,
        extracted_grid.y1 as f32,
        extracted_grid.x2 as f32,
        extracted_grid.y2 as f32,
    );
    for (g_idx, safe_grid) in vetoed_safe_grids.iter().enumerate() {
        if consumed.contains(&g_idx) {
            continue;
        }
        let safe_reg = LayoutRegion {
            label: "grid".to_owned(),
            score: 1.0,
            x1: safe_grid.x1 as f32,
            y1: safe_grid.y1 as f32,
            x2: safe_grid.x2 as f32,
            y2: safe_grid.y2 as f32,
        };
        let ext_reg = LayoutRegion {
            label: "ext".to_owned(),
            score: 1.0,
            x1: ext_box.0,
            y1: ext_box.1,
            x2: ext_box.2,
            y2: ext_box.3,
        };
        if region_overlap_ratio(&safe_reg, &ext_reg) >= LAYOUT_GRID_MATCH_COVERAGE {
            consumed.insert(g_idx);
        }
    }
}

fn median_f64_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len().is_multiple_of(2) {
        0.5 * (s[mid - 1] + s[mid])
    } else {
        s[mid]
    }
}

fn is_dense_bordered_grid(grids: &[DetectedGrid]) -> bool {
    for g in grids {
        let min_cw = (0..g.num_cols())
            .map(|c| g.col_bounds[c + 1].saturating_sub(g.col_bounds[c]))
            .min()
            .unwrap_or(999);
        let row_heights: Vec<f64> = (0..g.num_rows())
            .map(|r| f64::from(g.row_bounds[r + 1].saturating_sub(g.row_bounds[r])))
            .collect();
        let med_rh = if row_heights.is_empty() {
            999.0
        } else {
            median_f64_slice(&row_heights)
        };
        if g.num_cols() >= 10 || min_cw < 110 || med_rh < 26.0 {
            return true;
        }
    }
    false
}

fn is_compact_bordered_grid(grids: &[DetectedGrid]) -> bool {
    for g in grids {
        let row_heights: Vec<f64> = (0..g.num_rows())
            .map(|r| f64::from(g.row_bounds[r + 1].saturating_sub(g.row_bounds[r])))
            .collect();
        let med_rh = if row_heights.is_empty() {
            999.0
        } else {
            median_f64_slice(&row_heights)
        };
        if g.num_rows() >= 20 || med_rh < 36.0 {
            return true;
        }
    }
    false
}

fn min_grid_median_row_height(grids: &[DetectedGrid]) -> f64 {
    grids
        .iter()
        .filter(|g| g.num_rows() > 0)
        .map(|g| {
            let rhs: Vec<f64> = (0..g.num_rows())
                .map(|r| f64::from(g.row_bounds[r + 1].saturating_sub(g.row_bounds[r])))
                .collect();
            median_f64_slice(&rhs)
        })
        .fold(999.0_f64, f64::min)
}

fn subtract_mask(dst: &mut GrayImage, mask: &GrayImage) {
    for (d, &m) in dst.as_mut().iter_mut().zip(mask.as_raw().iter()) {
        *d = d.saturating_sub(m);
    }
}

fn measure_roi_glyph_stats(roi: &GrayImage, min_components: usize) -> (Option<f64>, usize) {
    if roi.width() == 0 || roi.height() == 0 {
        return (None, 0);
    }
    let mut bw = adaptive_threshold_mean_inv(roi, 25, 12);
    let h_mask = morph_open(&bw, 45, 1, KernelShape::Rect);
    let v_mask = morph_open(&bw, 1, 45, KernelShape::Rect);
    subtract_mask(&mut bw, &h_mask);
    subtract_mask(&mut bw, &v_mask);

    let (_, stats) = connected_components_with_stats(&bw);
    let mut glyph_hs: Vec<u32> = Vec::new();
    for st in stats {
        if (6..=65).contains(&st.height) && (2..=80).contains(&st.width) && st.area >= 10 {
            glyph_hs.push(st.height);
        }
    }
    let count = glyph_hs.len();
    if count < min_components {
        return (None, count);
    }
    glyph_hs.sort_unstable();
    let idx = (((count - 1) as f64) * 0.70).round() as usize;
    (Some(f64::from(glyph_hs[idx])), count)
}

fn measure_roi_glyph_height(roi: &GrayImage, min_components: usize) -> Option<f64> {
    measure_roi_glyph_stats(roi, min_components).0
}

fn is_blank_page_gray(gray: &GrayImage) -> bool {
    let raw = gray.as_raw();
    if raw.is_empty() {
        return true;
    }
    let mut min_px = u8::MAX;
    let mut sum = 0u64;
    let mut sum_sq = 0u64;
    for &b in raw {
        if b < min_px {
            min_px = b;
        }
        let v = u64::from(b);
        sum += v;
        sum_sq += v * v;
    }
    if min_px <= BLANK_PAGE_MIN_PIXEL {
        return false;
    }
    let n = raw.len() as f64;
    let mean = sum as f64 / n;
    let var = (sum_sq as f64 / n - mean * mean).max(0.0);
    if var.sqrt() >= BLANK_PAGE_MAX_STD {
        return false;
    }
    let (_, glyph_like) = measure_roi_glyph_stats(gray, BLANK_PAGE_MAX_GLYPH_COMPONENTS);
    glyph_like < BLANK_PAGE_MAX_GLYPH_COMPONENTS
}

fn gray_median_clamped_bg(raw: &[u8]) -> u8 {
    if raw.is_empty() {
        return 255;
    }
    let mut hist = [0usize; 256];
    for &px in raw {
        hist[usize::from(px)] += 1;
    }
    let n = raw.len();
    let mid_hi = n / 2;
    let mid_lo = if n % 2 == 1 { mid_hi } else { mid_hi - 1 };
    let mut acc = 0usize;
    let mut v_lo = 0u16;
    let mut v_hi = 0u16;
    let mut found_lo = false;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !found_lo && acc > mid_lo {
            v_lo = val as u16;
            found_lo = true;
        }
        if acc > mid_hi {
            v_hi = val as u16;
            break;
        }
    }
    let med = f64::from(v_lo + v_hi) * 0.5;
    med.clamp(200.0, 255.0) as u8
}

/// Return `true` if `gray[ry1..ry2, rx1..rx2]` still contains non-blank ink outside `tokens`.
fn has_unexplained_roi_ink(
    gray: &GrayImage,
    rx1: u32,
    ry1: u32,
    rx2: u32,
    ry2: u32,
    tokens: &[OcrToken],
    pad: i32,
) -> bool {
    let (w, h) = gray.dimensions();
    let x1 = rx1.min(w);
    let y1 = ry1.min(h);
    let x2 = rx2.clamp(x1, w);
    let y2 = ry2.clamp(y1, h);
    if x2 <= x1 || y2 <= y1 {
        return false;
    }
    let rw = x2 - x1;
    let rh = y2 - y1;
    let mut masked = image::imageops::crop_imm(gray, x1, y1, rw, rh).to_image();
    if tokens.is_empty() {
        return !is_blank_page_gray(&masked);
    }
    let bg_val = gray_median_clamped_bg(masked.as_raw());
    let x1_i = i64::from(x1);
    let y1_i = i64::from(y1);
    let rw_i = i64::from(rw);
    let rh_i = i64::from(rh);
    let pad_i = i64::from(pad);
    let raw = masked.as_mut();
    let stride = rw as usize;
    for tok in tokens {
        if !tok.x1.is_finite() || !tok.y1.is_finite() || !tok.x2.is_finite() || !tok.y2.is_finite()
        {
            continue;
        }
        let tx1 = (f64::from(tok.x1).floor() as i64 - x1_i - pad_i).clamp(0, rw_i) as usize;
        let ty1 = (f64::from(tok.y1).floor() as i64 - y1_i - pad_i).clamp(0, rh_i) as usize;
        let tx2 = (f64::from(tok.x2).ceil() as i64 - x1_i + pad_i).clamp(tx1 as i64, rw_i) as usize;
        let ty2 = (f64::from(tok.y2).ceil() as i64 - y1_i + pad_i).clamp(ty1 as i64, rh_i) as usize;
        if tx2 > tx1 && ty2 > ty1 {
            for row in ty1..ty2 {
                let off = row * stride;
                raw[off + tx1..off + tx2].fill(bg_val);
            }
        }
    }
    if masked.as_raw().iter().copied().min().unwrap_or(255) <= BLANK_PAGE_MIN_PIXEL {
        return true;
    }
    let (_, glyph_like) = measure_roi_glyph_stats(&masked, BLANK_PAGE_MAX_GLYPH_COMPONENTS);
    glyph_like >= BLANK_PAGE_MAX_GLYPH_COMPONENTS
}

fn estimate_glyph_height_px(
    gray: &GrayImage,
    grids: &[DetectedGrid],
    include_outside: bool,
) -> f64 {
    let (w, h) = gray.dimensions();
    if !grids.is_empty() {
        let mut samples = Vec::new();
        for g in grids {
            let gx1 = g.x1.min(w);
            let gy1 = g.y1.min(h);
            let gx2 = g.x2.min(w).max(gx1);
            let gy2 = g.y2.min(h).max(gy1);
            if gx2 > gx1 && gy2 > gy1 {
                let crop =
                    image::imageops::crop_imm(gray, gx1, gy1, gx2 - gx1, gy2 - gy1).to_image();
                if let Some(est) = measure_roi_glyph_height(&crop, 15) {
                    samples.push(est);
                }
            }
        }
        if include_outside {
            let mut masked = gray.clone();
            for g in grids {
                let gx1 = g.x1.min(w);
                let gy1 = g.y1.min(h);
                let gx2 = g.x2.min(w).max(gx1);
                let gy2 = g.y2.min(h).max(gy1);
                for y in gy1..gy2 {
                    let row_start = (y * w + gx1) as usize;
                    let row_end = (y * w + gx2) as usize;
                    masked.as_mut()[row_start..row_end].fill(255);
                }
            }
            if let Some(outside_est) = measure_roi_glyph_height(&masked, 25) {
                samples.push(outside_est);
            }
        }
        return samples.into_iter().reduce(f64::min).unwrap_or(16.0);
    }
    measure_roi_glyph_height(gray, 15).unwrap_or(16.0)
}

#[allow(clippy::too_many_arguments)]
fn pick_adaptive_det_scale(
    work_w: u32,
    work_h: u32,
    max_side_len: u32,
    glyph_h: f64,
    is_dense_grid: bool,
    is_compact_grid: bool,
    quantize_buckets: bool,
    min_short_side: u32,
) -> f64 {
    let long_side = work_w.max(work_h);
    let short_side = work_w.min(work_h);
    if long_side <= ADAPTIVE_DET_MIN_LONG_SIDE || short_side <= min_short_side {
        return 1.0;
    }
    let target_glyph_px = if is_compact_grid {
        ADAPTIVE_DET_COMPACT_TARGET_GLYPH_PX
    } else {
        ADAPTIVE_DET_TARGET_GLYPH_PX
    };
    let min_glyph_px = ADAPTIVE_DET_MIN_GLYPH_PX.max(target_glyph_px + 2.0);
    if is_dense_grid || glyph_h < min_glyph_px {
        return 1.0;
    }

    let effective_max = max_side_len.min(long_side);
    let glyph_scale = target_glyph_px / glyph_h;
    let raw_side = ((f64::from(long_side) * glyph_scale / 32.0).round() as u32) * 32;
    let min_long_for_short =
        (((f64::from(min_short_side) * f64::from(long_side) / f64::from(short_side)) / 32.0).ceil()
            as u32)
            * 32;
    let min_needed = raw_side
        .max(ADAPTIVE_DET_MIN_LONG_SIDE)
        .max(min_long_for_short);
    let target_long = if quantize_buckets {
        ADAPTIVE_DET_BUCKETS
            .iter()
            .copied()
            .find(|&b| b >= min_needed)
            .unwrap_or(effective_max)
    } else {
        min_needed.min(effective_max)
    };
    if target_long >= effective_max {
        return 1.0;
    }
    let scale = f64::from(target_long) / f64::from(long_side);
    if scale >= ADAPTIVE_DET_MIN_SCALE_DELTA {
        1.0
    } else {
        scale
    }
}

fn outside_has_borderless_candidate(gray: &GrayImage, grids: &[DetectedGrid]) -> bool {
    let (w, h) = gray.dimensions();
    if h < 64 || w < 64 {
        return true;
    }
    let (sw, sh) = ((w / 2).max(32), (h / 2).max(32));
    let mut small = resize_gray(gray, sw, sh, ResizeFilter::Area);
    let pad = TABLE_ROI_PAD_PX;
    for g in grids {
        let gx1 = g.x1.saturating_sub(pad) / 2;
        let gy1 = g.y1.saturating_sub(pad) / 2;
        let gx2 = (g.x2 + pad + 1).div_ceil(2).min(sw);
        let gy2 = (g.y2 + pad + 1).div_ceil(2).min(sh);
        for y in gy1..gy2 {
            let start = (y * sw + gx1) as usize;
            let end = (y * sw + gx2) as usize;
            small.as_mut()[start..end].fill(255);
        }
    }

    let mut bw = adaptive_threshold_mean_inv(&small, 15, 10);
    let h_mask = morph_open(&bw, 25, 1, KernelShape::Rect);
    let v_mask = morph_open(&bw, 1, 25, KernelShape::Rect);
    subtract_mask(&mut bw, &h_mask);
    subtract_mask(&mut bw, &v_mask);

    let dil_w = ((f64::from(sw) * 0.025).round() as u32).max(9);
    let dilated = dilate(&bw, dil_w, 3, KernelShape::Rect);
    let (_, stats) = connected_components_with_stats(&dilated);

    let min_cw = (dil_w / 2).max(6);
    let mut boxes: Vec<(u32, u32, u32, u32)> = stats
        .into_iter()
        .filter(|st| (5..=80).contains(&st.height) && st.width >= min_cw && st.area >= 30)
        .map(|st| (st.top, st.top + st.height, st.left, st.left + st.width))
        .collect();
    if boxes.len() < 6 {
        return false;
    }
    boxes.sort_by_key(|a| a.0 + a.1);

    let lines = cluster_y_lines_raw(&boxes);
    let multi_col_lines = lines.iter().filter(|ln| ln.len() >= 2).count();
    multi_col_lines >= 3
}

fn cluster_y_lines_raw(boxes: &[(u32, u32, u32, u32)]) -> Vec<Vec<(u32, u32, u32, u32)>> {
    let mut lines: Vec<Vec<(u32, u32, u32, u32)>> = Vec::new();
    for &bx in boxes {
        let cy = 0.5 * f64::from(bx.0 + bx.1);
        let ch = f64::from(bx.1 - bx.0);
        let mut placed = false;
        for ln in &mut lines {
            let lcy = ln
                .iter()
                .map(|it| 0.5 * f64::from(it.0 + it.1))
                .sum::<f64>()
                / (ln.len() as f64);
            let lh = ln.iter().map(|it| f64::from(it.1 - it.0)).sum::<f64>() / (ln.len() as f64);
            if (cy - lcy).abs() <= (0.7 * ch.max(lh)).max(6.0) {
                ln.push(bx);
                placed = true;
                break;
            }
        }
        if !placed {
            lines.push(vec![bx]);
        }
    }
    lines
}

fn region_has_borderless_table_layout(
    gray: &GrayImage,
    region: &LayoutRegion,
    min_cols: usize,
    require_compact_col: bool,
) -> bool {
    let (w, h) = gray.dimensions();
    let rx1 = (region.x1.max(0.0) as u32).min(w);
    let ry1 = (region.y1.max(0.0) as u32).min(h);
    let rx2 = (region.x2.max(0.0) as u32).min(w);
    let ry2 = (region.y2.max(0.0) as u32).min(h);
    let roi_w = rx2.saturating_sub(rx1);
    let roi_h = ry2.saturating_sub(ry1);
    if roi_w < 200 || roi_h < 60 {
        return false;
    }

    let roi = image::imageops::crop_imm(gray, rx1, ry1, roi_w, roi_h).to_image();
    let mut bw = adaptive_threshold_mean_inv(&roi, 15, 10);
    let h_mask = morph_open(&bw, 45, 1, KernelShape::Rect);
    let v_mask = morph_open(&bw, 1, 45, KernelShape::Rect);
    subtract_mask(&mut bw, &h_mask);
    subtract_mask(&mut bw, &v_mask);

    let dil_base = if min_cols <= 2 { w.min(roi_w) } else { w };
    let dil_ratio = if min_cols <= 2 { 0.022 } else { 0.025 };
    let min_dil: u32 = if min_cols <= 2 { 10 } else { 12 };
    let dil_w = ((f64::from(dil_base) * dil_ratio).round() as u32).max(min_dil);
    let dilated = dilate(&bw, dil_w, 3, KernelShape::Rect);
    let (_, stats) = connected_components_with_stats(&dilated);
    let min_cw = (dil_w / 2).max(10);
    let mut boxes: Vec<(u32, u32, u32, u32)> = stats
        .into_iter()
        .filter(|st| (8..=80).contains(&st.height) && st.width >= min_cw && st.area >= 40)
        .map(|st| (st.top, st.top + st.height, st.left, st.left + st.width))
        .collect();
    if boxes.len() < 3 * min_cols {
        return false;
    }
    boxes.sort_by_key(|a| a.0 + a.1);

    let lines = cluster_y_lines_raw(&boxes);
    let mut multi_lines: Vec<Vec<(u32, u32, u32, u32)>> = lines
        .into_iter()
        .filter(|ln| ln.len() >= min_cols)
        .collect();
    if multi_lines.len() < 3 {
        return false;
    }
    for ln in &mut multi_lines {
        ln.sort_by_key(|b| b.2);
    }

    let mut all_segs: Vec<(u32, u32, usize)> = Vec::new();
    for (row_idx, ln) in multi_lines.iter().enumerate() {
        for &bx in ln {
            all_segs.push((bx.2, bx.3, row_idx));
        }
    }
    all_segs.sort_by_key(|&(x1, x2, _)| (x1, x2));
    let gap_pad = ((f64::from(roi_w) * 0.005).round() as u32).max(6);

    struct Band {
        x1: u32,
        x2: u32,
        segs: Vec<(u32, u32, usize)>,
    }
    let mut bands: Vec<Band> = Vec::new();
    for (sx1, sx2, row_idx) in all_segs {
        if let Some(last) = bands.last_mut()
            && sx1 <= last.x2 + gap_pad
        {
            last.x2 = last.x2.max(sx2);
            last.segs.push((sx1, sx2, row_idx));
        } else {
            bands.push(Band {
                x1: sx1,
                x2: sx2,
                segs: vec![(sx1, sx2, row_idx)],
            });
        }
    }
    if bands.len() < min_cols {
        return false;
    }

    let align_tol = (0.02 * f64::from(roi_w)).max(18.0);
    let max_band_frac = if min_cols <= 2 { 0.68 } else { 0.45 };
    let mut aligned_bands: Vec<(usize, f64, f64)> = Vec::new();
    let mut unaligned_bands: Vec<(usize, f64, f64, Vec<usize>)> = Vec::new();
    let mut row_band_hits: HashMap<usize, HashSet<usize>> = HashMap::new();

    for (band_idx, band) in bands.into_iter().enumerate() {
        if f64::from(band.x2 - band.x1) > max_band_frac * f64::from(roi_w) {
            continue;
        }
        let mut by_row: HashMap<usize, (u32, u32)> = HashMap::new();
        for (sx1, sx2, r_idx) in band.segs {
            by_row
                .entry(r_idx)
                .and_modify(|span| {
                    span.0 = span.0.min(sx1);
                    span.1 = span.1.max(sx2);
                })
                .or_insert((sx1, sx2));
        }
        if by_row.len() < 3 {
            continue;
        }
        let mut min_x1 = u32::MAX;
        let mut max_x1 = 0u32;
        let mut min_x2 = u32::MAX;
        let mut max_x2 = 0u32;
        let mut min_cx = f64::INFINITY;
        let mut max_cx = f64::NEG_INFINITY;
        for &(a, b) in by_row.values() {
            min_x1 = min_x1.min(a);
            max_x1 = max_x1.max(a);
            min_x2 = min_x2.min(b);
            max_x2 = max_x2.max(b);
            let cx = 0.5 * f64::from(a + b);
            min_cx = min_cx.min(cx);
            max_cx = max_cx.max(cx);
        }
        let spread = f64::from(max_x1 - min_x1)
            .min(f64::from(max_x2 - min_x2))
            .min(max_cx - min_cx);
        if spread > align_tol {
            if min_cols <= 2 {
                unaligned_bands.push((
                    band_idx,
                    f64::from(band.x1),
                    f64::from(band.x2),
                    by_row.into_keys().collect(),
                ));
            }
            continue;
        }
        aligned_bands.push((band_idx, f64::from(band.x1), f64::from(band.x2)));
        for r_idx in by_row.into_keys() {
            row_band_hits.entry(r_idx).or_default().insert(band_idx);
        }
    }

    // In 2-column forms/invoices, a left label/description column often carries indented or
    // hanging-indent lines (`spread > align_tol`) opposite a tightly aligned compact value/summary
    // column across a wide vertical gutter. Accept that anchored pair when >= 3 rows span both.
    if min_cols <= 2 && aligned_bands.len() == 1 && !unaligned_bands.is_empty() {
        let (a_idx, ax1, ax2) = aligned_bands[0];
        let mut best_partner: Option<(usize, f64, f64, Vec<usize>)> = None;
        for (u_idx, ux1, ux2, u_rows) in unaligned_bands {
            let content_span = (ax2.max(ux2) - ax1.min(ux1)).max(1.0);
            let aligned_frac = (ax2 - ax1) / content_span;
            let gutter = if ux2 <= ax1 {
                ax1 - ux2
            } else if ax2 <= ux1 {
                ux1 - ax2
            } else {
                0.0
            };
            let min_wide_gutter = (0.08 * content_span).max(32.0);
            if aligned_frac > 0.30 || gutter < min_wide_gutter {
                continue;
            }
            let shared_rows = u_rows
                .iter()
                .filter(|r_idx| {
                    row_band_hits
                        .get(r_idx)
                        .is_some_and(|hits| hits.contains(&a_idx))
                })
                .count();
            if shared_rows >= 3 {
                best_partner = Some((u_idx, ux1, ux2, u_rows));
                break;
            }
        }
        if let Some((u_idx, ux1, ux2, u_rows)) = best_partner {
            aligned_bands.push((u_idx, ux1, ux2));
            for r_idx in u_rows {
                row_band_hits.entry(r_idx).or_default().insert(u_idx);
            }
        }
    }

    if aligned_bands.len() < min_cols {
        return false;
    }
    if row_band_hits
        .values()
        .filter(|s| s.len() >= min_cols)
        .count()
        < 3
    {
        return false;
    }

    if min_cols <= 2 && require_compact_col {
        aligned_bands.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Normalize column widths against ink content span (margin-invariant so wide page/desk
        // margins cannot make twin 45%/45% prose columns appear falsely compact).
        let content_span = (aligned_bands.last().expect("aligned_bands non-empty").2
            - aligned_bands[0].1)
            .max(1.0);
        let min_band_frac = aligned_bands
            .iter()
            .map(|&(_, bx1, bx2)| (bx2 - bx1) / content_span)
            .fold(f64::INFINITY, f64::min);
        // Reject twin wide prose columns; require at least one compact value/numeric/code column
        // (<= 30% of content span) and a clear column gutter.
        if min_band_frac > 0.30 {
            return false;
        }
        let min_gutter = (0.03 * content_span).max(16.0);
        if !aligned_bands
            .windows(2)
            .any(|pair| (pair[1].1 - pair[0].2) >= min_gutter)
        {
            return false;
        }
    }

    true
}

fn region_has_3col_borderless_layout(gray: &GrayImage, region: &LayoutRegion) -> bool {
    region_has_borderless_table_layout(gray, region, 3, false)
}

fn find_promoted_borderless_rois(
    gray: &GrayImage,
    layout_res: &PageLayoutResult,
    effective_pictures: &[LayoutRegion],
) -> Vec<LayoutRegion> {
    let high_pics: Vec<&LayoutRegion> = effective_pictures
        .iter()
        .filter(|p| p.score >= 0.55)
        .collect();
    let mut promoted = Vec::new();
    for reg in &layout_res.regions {
        if reg.label != "text" && reg.label != "list_item" {
            continue;
        }
        if layout_res
            .tables
            .iter()
            .any(|t| region_overlap_ratio(reg, t) >= 0.25)
        {
            continue;
        }
        if high_pics
            .iter()
            .any(|&p| region_overlap_ratio(reg, p) >= 0.25)
        {
            continue;
        }
        if region_has_3col_borderless_layout(gray, reg) {
            promoted.push(reg.clone());
        }
    }
    promoted
}

fn is_structured_fallback_label(label: &str) -> bool {
    matches!(
        label,
        "document_index" | "form" | "key_value_region" | "code"
    )
}

/// Return `true` when most foreground ink on `gray` lies outside every detected layout box.
///
/// Distinguishes genuine layout-blind pages (e.g. aged/yellowed scans where the detector only
/// tagged header/footer and missed the table body) from short memos with mostly blank whitespace.
fn has_substantial_unlabeled_ink(
    gray: &GrayImage,
    regions: &[LayoutRegion],
    min_unlabeled_fraction: f64,
    min_active_row_fraction: f64,
) -> bool {
    let (w, h) = gray.dimensions();
    if h < 40 || w < 40 {
        return false;
    }
    let wu = w as usize;
    let hu = h as usize;

    let mut bin_inv = adaptive_threshold_gaussian_inv(gray, 25, 18);
    let mx = ((0.03 * f64::from(w)) as usize).max(1).min(wu);
    let my = ((0.03 * f64::from(h)) as usize).max(1).min(hu);
    let raw = bin_inv.as_mut();

    // Zero the 4 outer border strips in-place.
    raw[..my * wu].fill(0);
    raw[(hu - my) * wu..].fill(0);
    for y in my..(hu - my) {
        let row = &mut raw[y * wu..(y + 1) * wu];
        row[..mx].fill(0);
        row[wu - mx..].fill(0);
    }

    let total_ink = raw.iter().filter(|&&v| v != 0).count();
    let min_total = 400usize.max((0.001 * f64::from(h) * f64::from(w)) as usize);
    if total_ink < min_total {
        return false;
    }

    let pad = 12i64;
    let wi = wu as i64;
    let hi = hu as i64;
    for reg in regions {
        let x1 = (reg.x1 as i64).saturating_sub(pad).clamp(0, wi) as usize;
        let y1 = (reg.y1 as i64).saturating_sub(pad).clamp(0, hi) as usize;
        let x2 = (reg.x2 as i64).saturating_add(pad).clamp(x1 as i64, wi) as usize;
        let y2 = (reg.y2 as i64).saturating_add(pad).clamp(y1 as i64, hi) as usize;
        if x2 > x1 && y2 > y1 {
            for y in y1..y2 {
                let off = y * wu;
                raw[off + x1..off + x2].fill(0);
            }
        }
    }

    let min_row_px = 10usize.max((0.015 * f64::from(w)) as usize);
    let mut unlabeled_ink = 0usize;
    let mut active_rows = 0usize;
    for row in raw.chunks_exact(wu) {
        let cnt = row.iter().filter(|&&v| v != 0).count();
        unlabeled_ink += cnt;
        if cnt >= min_row_px {
            active_rows += 1;
        }
    }
    if (unlabeled_ink as f64 / total_ink as f64) < min_unlabeled_fraction {
        return false;
    }
    (active_rows as f64 / f64::from(h)) >= min_active_row_fraction
}

/// Find 2+ column borderless candidate ROIs when primary layout found 0 `table` regions.
fn find_zero_table_fallback_rois(
    gray: &GrayImage,
    layout_res: &PageLayoutResult,
    effective_pictures: &[LayoutRegion],
    allow_picture_overlap: bool,
) -> Vec<LayoutRegion> {
    let (w, h) = gray.dimensions();
    let page_area = (f64::from(w) * f64::from(h)).max(1.0);
    let pic_thresh = if allow_picture_overlap { 0.78 } else { 0.55 };
    let high_pics: Vec<&LayoutRegion> = effective_pictures
        .iter()
        .filter(|p| p.score >= pic_thresh)
        .collect();
    let tall_text_count = layout_res
        .regions
        .iter()
        .filter(|r| r.label == "text" && f64::from(r.y2 - r.y1) >= 0.08 * f64::from(h))
        .count();

    let overlaps_any = |cand: &LayoutRegion, others: &[LayoutRegion], thresh: f64| -> bool {
        others
            .iter()
            .any(|other| region_overlap_ratio(cand, other) >= thresh)
    };
    let overlaps_any_ref = |cand: &LayoutRegion, others: &[&LayoutRegion], thresh: f64| -> bool {
        others
            .iter()
            .any(|other| region_overlap_ratio(cand, other) >= thresh)
    };

    let mut promoted: Vec<LayoutRegion> = Vec::new();
    let mut text_candidates: Vec<&LayoutRegion> = Vec::new();

    // Pass 1: single structured or compact-2-col text/list regions.
    for reg in &layout_res.regions {
        let is_structured = is_structured_fallback_label(&reg.label);
        let is_text_or_list = reg.label == "text" || reg.label == "list_item";
        if !is_structured && !is_text_or_list {
            continue;
        }
        if overlaps_any(reg, &layout_res.tables, 0.25) || overlaps_any_ref(reg, &high_pics, 0.25) {
            continue;
        }
        if is_text_or_list {
            text_candidates.push(reg);
        }
        let require_compact = !is_structured;
        let reg_area =
            f64::from((reg.x2 - reg.x1).max(0.0)) * f64::from((reg.y2 - reg.y1).max(0.0));
        // Monospaced thermal receipts are frequently labeled `code` by layout models and can have
        // faint ink that breaks adaptive-threshold CCs; promote large `code` blocks on zero-prose
        // pages directly so DBNet+Rec + borderless gutter validation decides cleanly.
        let is_large_receipt_code =
            reg.label == "code" && tall_text_count == 0 && reg_area >= 0.15 * page_area;
        if (is_large_receipt_code
            || region_has_borderless_table_layout(gray, reg, 2, require_compact))
            && !overlaps_any(reg, &promoted, 0.50)
        {
            promoted.push(reg.clone());
        }
    }

    // Pass 2: horizontally paired text/list boxes (layout split left & right columns).
    let mut unclaimed: Vec<&LayoutRegion> = text_candidates
        .iter()
        .copied()
        .filter(|r| !overlaps_any(r, &promoted, 0.35))
        .collect();
    if unclaimed.len() >= 2 {
        unclaimed.sort_by(|a, b| a.x1.total_cmp(&b.x1).then_with(|| a.y1.total_cmp(&b.y1)));
        let min_pair_gap = (0.015 * f64::from(w)).max(12.0);
        let mut used_pair_idx: HashSet<usize> = HashSet::new();
        for (i, left) in unclaimed.iter().enumerate() {
            if used_pair_idx.contains(&i) {
                continue;
            }
            let lh = f64::from(left.y2 - left.y1).max(1.0);
            for (j, right) in unclaimed.iter().enumerate().skip(i + 1) {
                if used_pair_idx.contains(&j) {
                    continue;
                }
                if f64::from(right.x1 - left.x2) < min_pair_gap {
                    continue;
                }
                let rh = f64::from(right.y2 - right.y1).max(1.0);
                let v_overlap = f64::from((left.y2.min(right.y2) - left.y1.max(right.y1)).max(0.0));
                if v_overlap < 0.50 * lh.min(rh) {
                    continue;
                }
                let union_reg = LayoutRegion {
                    label: "text".to_owned(),
                    score: left.score.min(right.score),
                    x1: left.x1.min(right.x1),
                    y1: left.y1.min(right.y1),
                    x2: left.x2.max(right.x2),
                    y2: left.y2.max(right.y2),
                };
                if overlaps_any_ref(&union_reg, &high_pics, 0.35)
                    || overlaps_any(&union_reg, &promoted, 0.50)
                {
                    continue;
                }
                if region_has_borderless_table_layout(gray, &union_reg, 2, true) {
                    promoted.push(union_reg);
                    used_pair_idx.insert(i);
                    used_pair_idx.insert(j);
                    break;
                }
            }
        }
    }

    // Pass 3: vertically stacked short row/card text boxes.
    // Run tight row spacing first (isolates receipt/invoice item rows from header lines above a
    // blank gap), then wide card spacing on remaining boxes (mobile app expense cards).
    let mut row_like: Vec<&LayoutRegion> = text_candidates
        .iter()
        .copied()
        .filter(|r| {
            !overlaps_any(r, &promoted, 0.35)
                && f64::from(r.y2 - r.y1) <= 0.12 * f64::from(h)
                && f64::from(r.x2 - r.x1) >= 0.25 * f64::from(w)
        })
        .collect();
    if row_like.len() >= 3 {
        row_like.sort_by(|a, b| a.y1.total_cmp(&b.y1).then_with(|| a.x1.total_cmp(&b.x1)));
        let bhs: Vec<f64> = row_like
            .iter()
            .map(|r| f64::from(r.y2 - r.y1).max(1.0))
            .collect();
        let med_bh = median_f64_slice(&bhs);
        let tight_v_gap = (1.0 * med_bh).max(0.03 * f64::from(h));
        let wide_v_gap = 140.0_f64.max(4.0 * med_bh).max(0.08 * f64::from(h));

        let promote_row_stacks =
            |boxes: &[&LayoutRegion], v_gap_limit: f64, promoted: &mut Vec<LayoutRegion>| {
                let mut stacks: Vec<Vec<&LayoutRegion>> = Vec::new();
                for &bx in boxes {
                    let bw = f64::from(bx.x2 - bx.x1).max(1.0);
                    let mut placed = false;
                    for stack in &mut stacks {
                        let prev = *stack.last().expect("stack non-empty");
                        let pw = f64::from(prev.x2 - prev.x1).max(1.0);
                        let h_ov = f64::from((prev.x2.min(bx.x2) - prev.x1.max(bx.x1)).max(0.0));
                        let v_gap = f64::from(bx.y1 - prev.y2);
                        if h_ov >= 0.50 * pw.min(bw)
                            && v_gap >= -0.5 * med_bh
                            && v_gap <= v_gap_limit
                        {
                            stack.push(bx);
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        stacks.push(vec![bx]);
                    }
                }
                for stack in stacks {
                    if stack.len() < 3 {
                        continue;
                    }
                    let mean_score = (stack.iter().map(|r| f64::from(r.score)).sum::<f64>()
                        / stack.len() as f64) as f32;
                    let stack_reg = LayoutRegion {
                        label: "text".to_owned(),
                        score: mean_score,
                        x1: stack.iter().map(|r| r.x1).fold(f32::INFINITY, f32::min),
                        y1: stack.iter().map(|r| r.y1).fold(f32::INFINITY, f32::min),
                        x2: stack.iter().map(|r| r.x2).fold(f32::NEG_INFINITY, f32::max),
                        y2: stack.iter().map(|r| r.y2).fold(f32::NEG_INFINITY, f32::max),
                    };
                    if overlaps_any_ref(&stack_reg, &high_pics, 0.35)
                        || overlaps_any(&stack_reg, promoted, 0.50)
                    {
                        continue;
                    }
                    if region_has_borderless_table_layout(gray, &stack_reg, 2, true) {
                        promoted.push(stack_reg);
                    }
                }
            };

        promote_row_stacks(&row_like, tight_v_gap, &mut promoted);
        let remaining_rows: Vec<&LayoutRegion> = row_like
            .iter()
            .copied()
            .filter(|r| !overlaps_any(r, &promoted, 0.35))
            .collect();
        if remaining_rows.len() >= 3 && wide_v_gap > tight_v_gap {
            promote_row_stacks(&remaining_rows, wide_v_gap, &mut promoted);
        }
    }

    promoted.sort_by(|a, b| a.y1.total_cmp(&b.y1).then_with(|| a.x1.total_cmp(&b.x1)));
    promoted
}

// ============================================================================
// External Caption Linking
// ============================================================================

fn starts_with_caption_prefix(text: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "table", "tab", "exhibit", "schedule", "appendix", "chart", "figure", "fig",
    ];
    let lower = text.trim_start().to_ascii_lowercase();
    for p in PREFIXES {
        if let Some(rest) = lower.strip_prefix(p)
            && (((*p == "tab" || *p == "fig") && rest.starts_with('.'))
                || rest.is_empty()
                || !rest.chars().next().is_some_and(char::is_alphanumeric))
        {
            return true;
        }
    }
    false
}

fn looks_like_prose_sentence(text: &str) -> bool {
    let stripped = text.trim();
    stripped.split_whitespace().count() >= 6
        && stripped.ends_with(['.', '!', '?'])
        && !starts_with_caption_prefix(stripped)
}

fn extract_caption_text(
    cap: &LayoutRegion,
    native_tokens: &[OcrToken],
    rtl: bool,
) -> Option<String> {
    let cap_toks: Vec<&OcrToken> = native_tokens
        .iter()
        .filter(|tok| {
            tok.cx() >= cap.x1 - 4.0
                && tok.cx() <= cap.x2 + 4.0
                && tok.cy() >= cap.y1 - 4.0
                && tok.cy() <= cap.y2 + 4.0
                && !tok.text.trim().is_empty()
        })
        .collect();
    if cap_toks.is_empty() {
        return None;
    }
    let cap_text = join_cell_tokens(&cap_toks, rtl);
    if cap_text.is_empty() || looks_like_prose_sentence(&cap_text) {
        return None;
    }
    Some(cap_text)
}

fn attach_external_captions(
    tables: &mut [ExtractedTable],
    captions: &[LayoutRegion],
    native_tokens: &[OcrToken],
    page_w: u32,
    page_h: u32,
    rtl: bool,
) {
    if tables.is_empty() || captions.is_empty() || native_tokens.is_empty() {
        return;
    }
    let eligible_caps: Vec<&LayoutRegion> = captions
        .iter()
        .filter(|c| c.score >= CAPTION_MIN_SCORE)
        .collect();
    if eligible_caps.is_empty() {
        return;
    }
    let max_vgap = CAPTION_MIN_GAP_PX.max(CAPTION_GAP_HEIGHT_RATIO * f64::from(page_h));

    #[derive(Clone)]
    struct CapCand {
        dist: f64,
        score: f32,
        cap_idx: usize,
    }

    let mut candidates_per_table: Vec<(usize, Vec<CapCand>, Vec<CapCand>)> = Vec::new();
    for (t_idx, tbl) in tables.iter().enumerate() {
        if tbl.title.is_some() {
            continue;
        }
        let Some(bbox) = tbl.bbox else {
            continue;
        };
        if strip_title_banner_rows(
            &tbl.rows,
            tbl.horizontal_merges.as_deref().unwrap_or(&[]),
            None,
        )
        .2
        .is_some()
        {
            continue;
        }

        let (tx1, ty1, tx2, ty2) = bbox.to_pixels(page_w, page_h);
        let tbl_w = f64::from(tx2.saturating_sub(tx1)).max(1.0);
        let mut above = Vec::new();
        let mut below = Vec::new();

        for (cap_idx, cap) in eligible_caps.iter().enumerate() {
            let x_inter = (f64::from(tx2).min(f64::from(cap.x2))
                - f64::from(tx1).max(f64::from(cap.x1)))
            .max(0.0);
            let cap_w = f64::from(cap.x2 - cap.x1).max(1.0);
            if (x_inter / cap_w.min(tbl_w)) < CAPTION_MIN_X_OVERLAP {
                continue;
            }
            let gap_above = f64::from(ty1) - f64::from(cap.y2);
            if cap.y1 < ty1 as f32 && (-12.0..=max_vgap).contains(&gap_above) {
                above.push(CapCand {
                    dist: gap_above.max(0.0),
                    score: cap.score,
                    cap_idx,
                });
            } else {
                let gap_below = f64::from(cap.y1) - f64::from(ty2);
                if cap.y2 > ty2 as f32 && (-12.0..=max_vgap).contains(&gap_below) {
                    below.push(CapCand {
                        dist: gap_below.max(0.0),
                        score: cap.score,
                        cap_idx,
                    });
                }
            }
        }
        let cmp_cand = |a: &CapCand, b: &CapCand| {
            a.dist
                .total_cmp(&b.dist)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.cap_idx.cmp(&b.cap_idx))
        };
        above.sort_by(cmp_cand);
        below.sort_by(cmp_cand);
        if !above.is_empty() || !below.is_empty() {
            candidates_per_table.push((t_idx, above, below));
        }
    }

    let mut used_captions: HashSet<usize> = HashSet::new();
    let mut try_attach = |tbl: &mut ExtractedTable, cands: &[CapCand]| {
        for cand in cands {
            if used_captions.contains(&cand.cap_idx) {
                continue;
            }
            if let Some(txt) = extract_caption_text(eligible_caps[cand.cap_idx], native_tokens, rtl)
            {
                tbl.title = Some(txt);
                used_captions.insert(cand.cap_idx);
                return;
            }
        }
    };

    for (t_idx, above, _) in &candidates_per_table {
        try_attach(&mut tables[*t_idx], above);
    }
    for (t_idx, _, below) in &candidates_per_table {
        if tables[*t_idx].title.is_none() {
            try_attach(&mut tables[*t_idx], below);
        }
    }
}

// ============================================================================
// Pixel-Verified Currency Symbol Repair (`₩`, `₪`, `₽`, `₹`)
// ============================================================================

fn parse_curr_lookalike_prefix(text: &str) -> Option<(&str, char, &str)> {
    let mut it = text.char_indices().peekable();
    let mut lead_end = 0usize;
    if let Some(&(idx, ch)) = it.peek()
        && matches!(ch, '+' | '-')
    {
        lead_end = idx + ch.len_utf8();
        it.next();
    }
    if let Some(&(idx, ch)) = it.peek()
        && ch == ' '
    {
        lead_end = idx + 1;
        it.next();
    }

    let &(_, sym) = it.peek()?;
    if !matches!(sym, 'W' | 'N' | '则' | '天' | 'P' | 'Р') {
        return None;
    }
    it.next();
    let rest_start = it.peek().map_or(text.len(), |&(i, _)| i);
    let rest = &text[rest_start..];

    let mut r_chars = rest.chars().peekable();
    if r_chars.peek() == Some(&' ') {
        r_chars.next();
    }
    if !r_chars.next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut saw_trailing_sign = false;
    for ch in r_chars {
        if saw_trailing_sign {
            return None;
        }
        if matches!(ch, '+' | '-') {
            saw_trailing_sign = true;
        } else if !(ch.is_ascii_digit() || matches!(ch, '.' | ',' | ' ' | '\'')) {
            return None;
        }
    }
    Some((&text[..lead_end], sym, rest))
}

fn parse_curr_lookalike_suffix(text: &str) -> Option<(&str, char)> {
    let last_ch = text.chars().next_back()?;
    if !matches!(last_ch, 'P' | 'Р' | 'W' | 'N' | '则') {
        return None;
    }
    let body = &text[..text.len() - last_ch.len_utf8()];
    let mut core = body;
    if let Some(stripped) = core.strip_suffix(' ') {
        core = stripped;
    }
    let mut it = core.chars().peekable();
    if it.peek().is_some_and(|&c| matches!(c, '+' | '-')) {
        it.next();
    }
    if it.peek() == Some(&' ') {
        it.next();
    }
    if !it.next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut prev_space = false;
    for ch in it {
        if ch == ' ' {
            if prev_space {
                return None;
            }
            prev_space = true;
        } else if ch.is_ascii_digit() || matches!(ch, '.' | ',' | '\'') {
            prev_space = false;
        } else {
            return None;
        }
    }
    if prev_space {
        return None;
    }
    Some((body, last_ch))
}

fn parse_curr_dropped_num(text: &str) -> Option<(&str, &str)> {
    if text.chars().count() < 5 {
        return None;
    }
    let sign_len = text
        .chars()
        .next()
        .filter(|&c| matches!(c, '+' | '-'))
        .map_or(0, char::len_utf8);
    let num = &text[sign_len..];
    let mut chars = num.chars();
    if !chars.next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    let mut saw_sep = false;
    let mut saw_trailing_sign = false;
    for ch in chars {
        if saw_trailing_sign {
            return None;
        }
        if matches!(ch, '+' | '-') {
            saw_trailing_sign = true;
        } else if matches!(ch, '.' | ',') {
            saw_sep = true;
        } else if !(ch.is_ascii_digit() || matches!(ch, ' ' | '\'')) {
            return None;
        }
    }
    if !saw_sep {
        return None;
    }
    Some((&text[..sign_len], num))
}

fn u8_percentile(slice: &[u8], pct: usize) -> u8 {
    let mut hist = [0u32; 256];
    for &b in slice {
        hist[usize::from(b)] += 1;
    }
    let target = (slice.len().saturating_sub(1) * pct) / 100;
    let mut cum = 0usize;
    for (val, &cnt) in hist.iter().enumerate() {
        cum += cnt as usize;
        if cum > target {
            return val as u8;
        }
    }
    255
}

struct InkMask {
    w: usize,
    h: usize,
    data: Vec<bool>,
}

impl InkMask {
    #[inline]
    fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.w + x]
    }
}

fn extract_glyph_segments(
    gray: &GrayImage,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
) -> Option<GlyphSegments> {
    let (img_w, img_h) = (gray.width() as i32, gray.height() as i32);
    let cx1 = x1.max(0);
    let cy1 = y1.max(0);
    let cx2 = x2.min(img_w);
    let cy2 = y2.min(img_h);
    if cx2 - cx1 < 8 || cy2 - cy1 < 8 {
        return None;
    }
    let cw = (cx2 - cx1) as usize;
    let ch = (cy2 - cy1) as usize;
    let raw = gray.as_raw();
    let gw = gray.width() as usize;

    let mut crop_vals = Vec::with_capacity(cw * ch);
    for y in cy1..cy2 {
        let row = &raw[(y as usize) * gw..];
        crop_vals.extend_from_slice(&row[cx1 as usize..cx2 as usize]);
    }
    let lo = u16::from(u8_percentile(&crop_vals, 5));
    let hi = u16::from(u8_percentile(&crop_vals, 95));
    if hi.saturating_sub(lo) < 25 {
        return None;
    }
    let thr = ((lo + hi) / 2) as u8;
    let mut ink: Vec<bool> = crop_vals.into_iter().map(|v| v < thr).collect();

    // Strip horizontal/vertical table borders touching the outer 4 px edges.
    for r_idx in (0..ch.min(4)).chain(ch.saturating_sub(4)..ch) {
        let row_start = r_idx * cw;
        let ones = ink[row_start..row_start + cw]
            .iter()
            .filter(|&&b| b)
            .count();
        if (ones as f64 / cw as f64) >= 0.70 {
            ink[row_start..row_start + cw].fill(false);
        }
    }
    for c_idx in (0..cw.min(4)).chain(cw.saturating_sub(4)..cw) {
        let ones = (0..ch).filter(|&r| ink[r * cw + c_idx]).count();
        if (ones as f64 / ch as f64) >= 0.80 {
            for r in 0..ch {
                ink[r * cw + c_idx] = false;
            }
        }
    }

    let mut first_y = None;
    let mut last_y = 0usize;
    for r in 0..ch {
        if ink[r * cw..(r + 1) * cw].iter().any(|&b| b) {
            if first_y.is_none() {
                first_y = Some(r);
            }
            last_y = r;
        }
    }
    let fy = first_y?;
    let ink_h = last_y - fy + 1;

    let mut col_sum = vec![0usize; cw];
    for r in 0..ch {
        for c in 0..cw {
            if ink[r * cw + c] {
                col_sum[c] += 1;
            }
        }
    }

    let mut segs = Vec::new();
    let mut in_seg = false;
    let mut seg_start = 0usize;
    let mut seg_area = 0usize;
    for (idx, &cs) in col_sum.iter().enumerate() {
        if cs > 0 {
            if !in_seg {
                seg_start = idx;
                seg_area = cs;
                in_seg = true;
            } else {
                seg_area += cs;
            }
        } else if in_seg {
            if seg_area >= 4 {
                segs.push((seg_start, idx));
            }
            in_seg = false;
            seg_area = 0;
        }
    }
    if in_seg && seg_area >= 4 {
        segs.push((seg_start, cw));
    }

    Some((
        InkMask {
            w: cw,
            h: ch,
            data: ink,
        },
        segs,
        ink_h,
    ))
}

fn crop_glyph_segment(mask: &InkMask, seg: (usize, usize)) -> Option<InkMask> {
    let (sx1, sx2) = seg;
    let mut min_y = usize::MAX;
    let mut max_y = 0usize;
    let mut min_x = usize::MAX;
    let mut max_x = 0usize;
    for y in 0..mask.h {
        for x in sx1..sx2 {
            if mask.get(x, y) {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
        }
    }
    if min_y == usize::MAX {
        return None;
    }
    let nw = max_x - min_x + 1;
    let nh = max_y - min_y + 1;
    let mut data = Vec::with_capacity(nw * nh);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            data.push(mask.get(x, y));
        }
    }
    Some(InkMask { w: nw, h: nh, data })
}

fn max_true_run_row(mask: &InkMask, y: usize) -> usize {
    let mut best = 0usize;
    let mut cur = 0usize;
    for x in 0..mask.w {
        if mask.get(x, y) {
            cur += 1;
            best = best.max(cur);
        } else {
            cur = 0;
        }
    }
    best
}

fn region_mean(mask: &InkMask, y0: usize, y1: usize, x0: usize, x1: usize) -> f64 {
    if y1 <= y0 || x1 <= x0 {
        return 0.0;
    }
    let mut ones = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            if mask.get(x, y) {
                ones += 1;
            }
        }
    }
    ones as f64 / ((y1 - y0) * (x1 - x0)) as f64
}

fn region_any_col_mean(mask: &InkMask, y0: usize, y1: usize, x0: usize, x1: usize) -> f64 {
    if y1 <= y0 || x1 <= x0 {
        return 0.0;
    }
    let hits = (x0..x1)
        .filter(|&x| (y0..y1).any(|y| mask.get(x, y)))
        .count();
    hits as f64 / (x1 - x0) as f64
}

fn is_won_glyph(mask: &InkMask) -> bool {
    let (h, w) = (mask.h, mask.w);
    if h < 10 || w < 10 {
        return false;
    }
    let my0 = (h * 34) / 100;
    let my1 = (h * 72) / 100;
    if my1 <= my0 {
        return false;
    }
    let mid_run = (my0..my1)
        .map(|y| max_true_run_row(mask, y))
        .max()
        .unwrap_or(0) as f64
        / w as f64;
    let top_fill = region_mean(mask, 0, ((h * 18) / 100).max(1), 0, w);
    let bot_fill = region_mean(mask, (h * 82) / 100, h, 0, w);
    mid_run >= 0.72 && top_fill < 0.75 && bot_fill < 0.75
}

fn is_ruble_glyph(mask: &InkMask) -> bool {
    let (h, w) = (mask.h, mask.w);
    if h < 10 || w < 8 {
        return false;
    }
    let ly0 = (h * 10) / 100;
    let ly1 = (h * 90) / 100;
    let lx1 = ((w * 60) / 100).max(2).min(w);
    let mut best_col = 0usize;
    let mut best_mean = -1.0_f64;
    for x in 0..lx1 {
        let m = region_mean(mask, ly0, ly1, x, x + 1);
        if m > best_mean {
            best_mean = m;
            best_col = x;
        }
    }
    if best_col < 1 {
        return false;
    }
    let left_mid = region_mean(mask, (h * 44) / 100, (h * 84) / 100, 0, best_col);
    let left_top = region_mean(mask, 0, ((h * 25) / 100).max(1), 0, best_col);
    let mid_bar_r = region_any_col_mean(
        mask,
        (h * 60) / 100,
        (h * 85) / 100,
        (w * 40) / 100,
        (w * 82) / 100,
    );
    left_mid >= 0.20 && left_mid > left_top + 0.15 && mid_bar_r >= 0.45
}

fn is_shekel_glyph(mask: &InkMask) -> bool {
    let (h, w) = (mask.h, mask.w);
    if h < 10 || w < 10 {
        return false;
    }
    let top_l = region_any_col_mean(
        mask,
        0,
        ((h * 24) / 100).max(1),
        (w * 15) / 100,
        (w * 62) / 100,
    );
    let bot_r = region_any_col_mean(mask, (h * 76) / 100, h, (w * 38) / 100, (w * 85) / 100);
    let my0 = (h * 35) / 100;
    let my1 = (h * 65) / 100;
    let mid_run = if my1 > my0 {
        (my0..my1)
            .map(|y| max_true_run_row(mask, y))
            .max()
            .unwrap_or(0) as f64
            / w as f64
    } else {
        1.0
    };
    let cm_y0 = (h * 28) / 100;
    let cm_y1 = (h * 72) / 100;
    let col_mid: Vec<f64> = (0..w)
        .map(|x| region_mean(mask, cm_y0, cm_y1, x, x + 1))
        .collect();
    let has_left = col_mid[..((w * 25) / 100).max(1).min(w)]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        >= 0.65;
    let has_right = col_mid[(w * 75) / 100..]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        >= 0.65;
    let cx0 = (w * 36) / 100;
    let cx1 = (w * 64) / 100;
    let has_center_stem =
        cx1 > cx0 && col_mid[cx0..cx1].iter().copied().fold(0.0_f64, f64::max) >= 0.50;
    let gap_x0 = (w * 20) / 100;
    let gap_x1 = (w * 80) / 100;
    let has_center_gap = gap_x1 > gap_x0
        && col_mid[gap_x0..gap_x1]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            <= 0.25;
    let left_low = (0..((w * 24) / 100).max(2).min(w))
        .map(|x| region_mean(mask, (h * 55) / 100, (h * 92) / 100, x, x + 1))
        .fold(0.0_f64, f64::max)
        >= 0.65;
    let right_high = (((w * 76) / 100)..w)
        .map(|x| region_mean(mask, (h * 8) / 100, (h * 45) / 100, x, x + 1))
        .fold(0.0_f64, f64::max)
        >= 0.65;

    top_l >= 0.80
        && bot_r >= 0.80
        && mid_run < 0.55
        && has_left
        && has_right
        && has_center_stem
        && has_center_gap
        && left_low
        && right_high
}

fn is_rupee_glyph(mask: &InkMask) -> bool {
    let (h, w) = (mask.h, mask.w);
    if h < 10 || w < 8 || (w as f64 / h as f64) < 0.45 {
        return false;
    }
    let y1_end = ((h * 20) / 100).max(2).min(h);
    let y2_end = ((h * 50) / 100).min(h);
    let run1 = (0..y1_end)
        .map(|y| max_true_run_row(mask, y))
        .max()
        .unwrap_or(0) as f64
        / w as f64;
    let run2 = if y2_end > y1_end {
        (y1_end..y2_end)
            .map(|y| max_true_run_row(mask, y))
            .max()
            .unwrap_or(0) as f64
            / w as f64
    } else {
        0.0
    };
    let bot_y0 = (h * 65) / 100;
    let bot_left = region_mean(mask, bot_y0, h, 0, ((w * 22) / 100).max(1).min(w));
    let bot_right = region_mean(mask, bot_y0, h, (w * 45) / 100, w);
    let mid_right_void = region_mean(mask, (h * 50) / 100, (h * 78) / 100, (w * 74) / 100, w);
    run1 >= 0.78
        && run2 >= 0.72
        && bot_left < 0.25
        && bot_right > bot_left.max(0.14)
        && mid_right_void < 0.20
}

fn resolve_gray_ref<'a>(
    gray: Option<&'a GrayImage>,
    owned: &'a mut Option<GrayImage>,
    page_rgb: &RgbImage,
) -> &'a GrayImage {
    if let Some(g) = gray {
        return g;
    }
    owned.get_or_insert_with(|| rgb_to_gray(page_rgb))
}

fn repair_ocr_currency_tokens(
    tokens: Vec<OcrToken>,
    page_rgb: &RgbImage,
    gray: Option<&GrayImage>,
) -> Vec<OcrToken> {
    if tokens.is_empty() {
        return tokens;
    }
    let mut owned_gray: Option<GrayImage> = None;

    tokens
        .into_iter()
        .map(|mut tok| {
            if tok.text.chars().count() > 64 {
                return tok;
            }
            let mut new_text: Option<String> = None;

            if let Some((lead, sym, rest)) = parse_curr_lookalike_prefix(&tok.text) {
                let g = resolve_gray_ref(gray, &mut owned_gray, page_rgb);
                if let Some((ink, segs, _)) = extract_glyph_segments(
                    g,
                    tok.x1 as i32,
                    tok.y1 as i32,
                    tok.x2 as i32,
                    tok.y2 as i32,
                ) {
                    let seg_idx = usize::from(matches!(lead.trim(), "+" | "-"));
                    if let Some(&seg) = segs.get(seg_idx)
                        && let Some(gm) = crop_glyph_segment(&ink, seg)
                    {
                        new_text = match sym {
                            'W' if is_won_glyph(&gm) => Some(format!("{lead}₩{rest}")),
                            'N' | '则' if is_shekel_glyph(&gm) => Some(format!("{lead}₪{rest}")),
                            '天' if is_rupee_glyph(&gm) => Some(format!("{lead}₹{rest}")),
                            'P' | 'Р' if is_ruble_glyph(&gm) => Some(format!("{lead}₽{rest}")),
                            _ => None,
                        };
                    }
                }
            }

            if new_text.is_none()
                && let Some((body, sym)) = parse_curr_lookalike_suffix(&tok.text)
            {
                let g = resolve_gray_ref(gray, &mut owned_gray, page_rgb);
                if let Some((ink, segs, _)) = extract_glyph_segments(
                    g,
                    tok.x1 as i32,
                    tok.y1 as i32,
                    tok.x2 as i32,
                    tok.y2 as i32,
                ) && let Some(&seg) = segs.last()
                    && let Some(gm) = crop_glyph_segment(&ink, seg)
                {
                    new_text = match sym {
                        'P' | 'Р' if is_ruble_glyph(&gm) => Some(format!("{body}₽")),
                        'W' if is_won_glyph(&gm) => Some(format!("{body}₩")),
                        'N' | '则' if is_shekel_glyph(&gm) => Some(format!("{body}₪")),
                        _ => None,
                    };
                }
            }

            if new_text.is_none()
                && let Some((sign, num)) = parse_curr_dropped_num(&tok.text)
            {
                let non_space = tok.text.chars().filter(|&c| c != ' ').count();
                let g = resolve_gray_ref(gray, &mut owned_gray, page_rgb);
                if let Some((ink, segs, ink_h)) = extract_glyph_segments(
                    g,
                    tok.x1 as i32,
                    tok.y1 as i32,
                    tok.x2 as i32,
                    tok.y2 as i32,
                ) && segs.len() == non_space + 1
                    && ink_h >= 12
                {
                    let min_glyph_h = ((ink_h as f64 * 0.55) as usize).max(10);
                    let lead_idx = usize::from(!sign.is_empty());
                    if let Some(&seg) = segs.get(lead_idx)
                        && let Some(gm_lead) = crop_glyph_segment(&ink, seg)
                        && gm_lead.h >= min_glyph_h
                        && is_rupee_glyph(&gm_lead)
                    {
                        new_text = Some(format!("{sign}₹{num}"));
                    }
                }
            }

            if let Some(repaired) = new_text {
                tok.text = repaired;
            }
            tok
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::CPU_EP;
    use crate::models::DeviceMode;

    #[test]
    fn worker_resolution_caps_cpu_and_pins_gpu_to_one() {
        let cpu_acc = ResolvedAccelerator {
            requested: DeviceMode::Cpu,
            resolved_device: DeviceMode::Cpu,
            gpu_id: 0,
            onnx_providers: vec![CPU_EP.to_owned()],
            onnx_primary_provider: CPU_EP.to_owned(),
            warnings: Vec::new(),
        };
        let gpu_acc = ResolvedAccelerator {
            requested: DeviceMode::Cuda,
            resolved_device: DeviceMode::Cuda,
            gpu_id: 0,
            onnx_providers: vec!["CUDAExecutionProvider".to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: "CUDAExecutionProvider".to_owned(),
            warnings: Vec::new(),
        };
        let cfg = ExtractionConfig::default();

        assert_eq!(resolve_effective_workers(&cfg, &cpu_acc, 1, 0), 1);
        assert!(resolve_effective_workers(&cfg, &cpu_acc, 16, 0) <= MAX_AUTO_CPU_WORKERS);
        assert_eq!(resolve_effective_workers(&cfg, &gpu_acc, 16, 4), 1);
        let explicit_gpu = ExtractionConfig {
            workers: 4,
            ..Default::default()
        };
        assert_eq!(resolve_effective_workers(&explicit_gpu, &gpu_acc, 16, 4), 1);

        // GPU allows parallel CPU workers for pure-native digital fast-path (no ONNX),
        // but pins back to 1 whenever layout/borderless ONNX execution could occur.
        let gpu_native_fast = ExtractionConfig {
            workers: 4,
            text_source: TextSourceMode::Native,
            borderless_tables: false,
            layout: LayoutMode::Auto,
            ..Default::default()
        };
        assert_eq!(
            resolve_effective_workers(&gpu_native_fast, &gpu_acc, 16, 0),
            4
        );
        let gpu_native_fast_auto = ExtractionConfig {
            workers: 0,
            ..gpu_native_fast.clone()
        };
        assert_eq!(
            resolve_effective_workers(&gpu_native_fast_auto, &gpu_acc, 16, 0),
            detect_available_cpus().clamp(1, MAX_AUTO_CPU_WORKERS)
        );
        let gpu_native_borderless = ExtractionConfig {
            borderless_tables: true,
            ..gpu_native_fast.clone()
        };
        assert_eq!(
            resolve_effective_workers(&gpu_native_borderless, &gpu_acc, 16, 0),
            1
        );
        let gpu_native_layout_always = ExtractionConfig {
            layout: LayoutMode::Always,
            ..gpu_native_fast
        };
        assert_eq!(
            resolve_effective_workers(&gpu_native_layout_always, &gpu_acc, 16, 0),
            1
        );
    }

    #[test]
    fn currency_lookalike_parsers_match_only_valid_forms() {
        assert_eq!(
            parse_curr_lookalike_prefix("-W 25,000"),
            Some(("-", 'W', " 25,000"))
        );
        assert_eq!(
            parse_curr_lookalike_prefix("N1,200.50-"),
            Some(("", 'N', "1,200.50-"))
        );
        assert_eq!(parse_curr_lookalike_prefix("World"), None);
        assert_eq!(
            parse_curr_lookalike_suffix("-45 000,50 P"),
            Some(("-45 000,50 ", 'P'))
        );
        assert_eq!(parse_curr_lookalike_suffix("1234  P"), None);
        assert_eq!(
            parse_curr_dropped_num("-1,23,456.78"),
            Some(("-", "1,23,456.78"))
        );
        assert_eq!(parse_curr_dropped_num("12345"), None);
    }

    #[test]
    fn blank_page_detector_handles_empty_and_faint_pages() {
        let white = GrayImage::from_pixel(200, 200, image::Luma([255]));
        assert!(is_blank_page_gray(&white));

        let mut with_text = GrayImage::from_pixel(200, 200, image::Luma([255]));
        for y in 40..50 {
            for x in 40..60 {
                with_text.put_pixel(x, y, image::Luma([30]));
            }
        }
        assert!(!is_blank_page_gray(&with_text));
    }

    #[test]
    fn rotate_and_deskew_page_propagates_loader_errors() {
        let mut page = PageImage {
            page_number: 3,
            width: 32,
            height: 32,
            image: RgbImage::from_pixel(32, 32, image::Rgb([255, 255, 255])),
            ..Default::default()
        };
        page.ensure_full_rgb = Some(Arc::new(|| {
            Err(PdfToCsvError::Runtime("injected pdfium failure".to_owned()))
        }));
        let err = rotate_and_deskew_page(page, 90, &ExtractionConfig::default())
            .expect_err("loader failure during rotation must propagate");
        assert!(
            err.to_string().contains("injected pdfium failure"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn bounded_parallel_window_unblocks_and_propagates_worker_panic() {
        let cpu_acc = ResolvedAccelerator {
            requested: DeviceMode::Cpu,
            resolved_device: DeviceMode::Cpu,
            gpu_id: 0,
            onnx_providers: vec![CPU_EP.to_owned()],
            onnx_primary_provider: CPU_EP.to_owned(),
            warnings: Vec::new(),
        };
        let cfg = ExtractionConfig::default();

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let acc_wrap = PipelineAccelerator::from_ready(cpu_acc);
            let ctx = PipelineContext {
                config: &cfg,
                accelerator: &acc_wrap,
                max_side_len: DEFAULT_MAX_SIDE_LEN,
                effective_workers: 2,
                initial_resolved_lang: None,
                default_is_rtl: false,
                auto_state: None,
                min_conf: 0.0,
                cancel_check: None,
            };
            let pages: Vec<Result<PageImage>> = (1..=4)
                .map(|p| {
                    Ok(PageImage {
                        page_number: p,
                        ..Default::default()
                    })
                })
                .collect();
            let mut opened = pages.into_iter();
            let mut acc = ResultAccumulator::new(&cfg, false, "panic_test".to_owned());
            let mut on_progress = |_: usize, _: usize, _: &str| {};
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_bounded_parallel_window_with(
                    &mut opened,
                    &ctx,
                    2,
                    0,
                    4,
                    &mut on_progress,
                    &mut acc,
                    |page, _, _| {
                        if page.page_number == 2 {
                            panic!("injected worker panic");
                        }
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        Ok(PageOutcome {
                            page_number: page.page_number,
                            image_index: page.image_index,
                            tables: Vec::new(),
                            used_native: true,
                            layout_used: false,
                            rotated_angle: None,
                            debug_image: None,
                            diagnostics: PageDiagnostics::default(),
                        })
                    },
                )
            }));
            let _ = done_tx.send(res.is_err());
        });

        let panicked = done_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("coordinator deadlocked instead of exiting on worker panic");
        assert!(panicked, "worker panic must propagate out of rayon scope");
    }

    #[test]
    fn record_ordered_sorts_page_tables_before_assigning_table_index_on_page() {
        let cfg = ExtractionConfig::default();
        let mut acc = ResultAccumulator::new(&cfg, false, "sort_idx".to_owned());

        let mut bottom = ExtractedTable::new(1, 99, vec![vec!["B".into()]]);
        bottom.bbox = Some(crate::models::BoundingBox::new(0.1, 0.6, 0.9, 0.9));
        let mut top = ExtractedTable::new(1, 99, vec![vec!["T".into()]]);
        top.bbox = Some(crate::models::BoundingBox::new(0.1, 0.1, 0.9, 0.3));

        acc.record_ordered(PageOutcome {
            page_number: 2,
            image_index: 0,
            tables: vec![bottom, top],
            used_native: true,
            layout_used: false,
            rotated_angle: None,
            debug_image: None,
            diagnostics: PageDiagnostics::default(),
        })
        .unwrap();

        assert_eq!(acc.raw_tables.len(), 2);
        assert_eq!(acc.raw_tables[0].rows[0][0], "T");
        assert_eq!(acc.raw_tables[0].table_index_on_page, 1);
        assert_eq!(acc.raw_tables[1].rows[0][0], "B");
        assert_eq!(acc.raw_tables[1].table_index_on_page, 2);
    }

    #[test]
    fn native_mode_skips_layout_when_deskew_strips_hybrid_native_tokens() {
        // Draw tilted lines (>= 3 long lines at ~5 deg) so `preprocess_page` triggers deskew
        // and strips `native_tokens`. With TextSourceMode::Native, process_page must return
        // early without initializing ONNX layout or OCR.
        let mut img = RgbImage::from_pixel(400, 400, image::Rgb([255, 255, 255]));
        for row_y in [80i32, 160, 240, 320] {
            for x in 30i32..370 {
                let y = row_y + ((x - 30) * 9) / 100;
                for dy in 0..3 {
                    let py = y + dy;
                    if (0..400).contains(&py) {
                        img.put_pixel(x as u32, py as u32, image::Rgb([15, 15, 15]));
                    }
                }
            }
        }
        let mut page = PageImage::new(1, 0, img, PageSourceMode::Render);
        page.has_native_text = true;
        page.has_raster_scan = true;
        page.native_tokens = Some(vec![OcrToken::new("Header", 40.0, 70.0, 120.0, 95.0)]);

        let empty_lang_dir = tempfile::tempdir().unwrap();
        let cfg = ExtractionConfig {
            text_source: TextSourceMode::Native,
            deskew: true,
            lang_dir: Some(empty_lang_dir.path().to_path_buf()),
            ..Default::default()
        };
        let cpu_acc = ResolvedAccelerator {
            requested: DeviceMode::Cpu,
            resolved_device: DeviceMode::Cpu,
            gpu_id: 0,
            onnx_providers: vec![CPU_EP.to_owned()],
            onnx_primary_provider: CPU_EP.to_owned(),
            warnings: Vec::new(),
        };
        let acc_wrap = PipelineAccelerator::from_ready(cpu_acc);
        let ctx = PipelineContext {
            config: &cfg,
            accelerator: &acc_wrap,
            max_side_len: DEFAULT_MAX_SIDE_LEN,
            effective_workers: 1,
            initial_resolved_lang: None,
            default_is_rtl: false,
            auto_state: None,
            min_conf: 0.0,
            cancel_check: None,
        };
        let mut scratch = BorderedScratch::default();
        let out = process_page(page, &ctx, false, &mut scratch).unwrap();
        assert!(!out.layout_used);
        assert!(out.used_native);
        assert!(out.tables.is_empty());
    }

    fn make_non_blank_rgb(w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
        for y in (100..320.min(h)).step_by(4) {
            for x in (80..520.min(w)).step_by(4) {
                img.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        img
    }

    fn make_cpu_ctx<'a>(
        cfg: &'a ExtractionConfig,
        acc_wrap: &'a PipelineAccelerator<'a>,
        auto_state: Option<Arc<AutoLangState>>,
        cancel_check: Option<CancelCheck<'a>>,
    ) -> PipelineContext<'a> {
        PipelineContext {
            config: cfg,
            accelerator: acc_wrap,
            max_side_len: DEFAULT_MAX_SIDE_LEN,
            effective_workers: 1,
            initial_resolved_lang: None,
            default_is_rtl: false,
            auto_state,
            min_conf: 0.0,
            cancel_check,
        }
    }

    fn cpu_acc_wrap<'a>() -> PipelineAccelerator<'a> {
        PipelineAccelerator::from_ready(ResolvedAccelerator {
            requested: DeviceMode::Cpu,
            resolved_device: DeviceMode::Cpu,
            gpu_id: 0,
            onnx_providers: vec![CPU_EP.to_owned()],
            onnx_primary_provider: CPU_EP.to_owned(),
            warnings: Vec::new(),
        })
    }

    #[test]
    fn doc_ori_misrotation_zero_tables_falls_back_to_zero_deg_category4_and_category3() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MisrotOps {
            ori_pred: OrientationPrediction,
            detect_sizes: Mutex<Vec<(u32, u32)>>,
            en_cfg: ResolvedOcrLanguage,
            ar_cfg: ResolvedOcrLanguage,
            category3_native_recovery: bool,
        }

        impl PageFlowOps for MisrotOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(self.ori_pred)
            }

            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let dims = rgb.dimensions();
                self.detect_sizes.lock().unwrap().push(dims);
                let reg = LayoutRegion {
                    label: "table".to_owned(),
                    score: 0.93,
                    x1: 60.0,
                    y1: 80.0,
                    x2: (dims.0 as f32) - 60.0,
                    y2: 340.0,
                };
                if dims == (600, 800) {
                    Ok(PageLayoutResult {
                        regions: vec![reg.clone()],
                        tables: vec![reg],
                        pictures: Vec::new(),
                        captions: Vec::new(),
                    })
                } else {
                    Ok(PageLayoutResult::default())
                }
            }

            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                let auto = ctx.auto_state.as_ref().expect("auto_state must be present");
                if work_page.rotation_angle != 0 {
                    // Simulate discarded sideways OCR tainting and locking its tentative state.
                    auto.set_test_state(
                        Some(self.en_cfg.clone()),
                        Some("en".to_owned()),
                        true,
                        true,
                        3,
                    );
                    return Ok((Vec::new(), true, None));
                }
                // 0° recovery pass must see a completely untainted AutoLangState!
                assert!(!auto.is_locked());
                assert!(!auto.is_uncertain());
                assert_eq!(auto.failed_probe_pages(), 0);
                auto.set_test_state(
                    Some(self.ar_cfg.clone()),
                    Some("ar".to_owned()),
                    true,
                    false,
                    0,
                );
                let tbl = ExtractedTable::new(
                    work_page.page_number,
                    1,
                    vec![
                        vec!["Item".into(), "Total".into()],
                        vec!["Widget".into(), "42.00".into()],
                    ],
                );
                Ok((vec![tbl], !self.category3_native_recovery, None))
            }
        }

        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();
        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();

        // 1. Category 4 (scanned): doc_ori rotates 270° (800x600) -> 0 tables -> 0° (600x800) recovers.
        let auto_cat4 = Arc::new(AutoLangState::new());
        let ctx_cat4 = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_cat4)), None);
        let ops_cat4 = MisrotOps {
            ori_pred: OrientationPrediction {
                angle_deg: 90,
                rotate_cw_to_upright: 270,
                confidence: 0.92,
            },
            detect_sizes: Mutex::new(Vec::new()),
            en_cfg: en_cfg.clone(),
            ar_cfg: ar_cfg.clone(),
            category3_native_recovery: false,
        };
        let scan_page = PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image);
        let mut scratch = BorderedScratch::default();
        let out_cat4 =
            process_page_with_ops(scan_page, &ctx_cat4, true, &mut scratch, &ops_cat4).unwrap();
        assert_eq!(out_cat4.tables.len(), 1);
        assert_eq!(out_cat4.rotated_angle, None);
        assert_eq!(
            out_cat4.debug_image.as_ref().map(RgbImage::dimensions),
            Some((600, 800))
        );
        assert_eq!(
            *ops_cat4.detect_sizes.lock().unwrap(),
            vec![(800, 600), (600, 800)]
        );
        assert_eq!(auto_cat4.detected_code().as_deref(), Some("ar"));
        assert!(!auto_cat4.is_uncertain());

        // 2. Category 3 (hybrid): initial 0° layout reused on fallback (only 2 detect calls, not 3!).
        let auto_cat3 = Arc::new(AutoLangState::new());
        let ctx_cat3 = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_cat3)), None);
        let ops_cat3 = MisrotOps {
            ori_pred: OrientationPrediction {
                angle_deg: 90,
                rotate_cw_to_upright: 270,
                confidence: 0.92,
            },
            detect_sizes: Mutex::new(Vec::new()),
            en_cfg,
            ar_cfg,
            category3_native_recovery: false,
        };
        let mut hybrid_page =
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Render);
        hybrid_page.has_native_text = true;
        hybrid_page.has_raster_scan = true;
        // Single stamp token outside the table ROI so `has_native_populated_table == false`.
        hybrid_page.native_tokens = Some(vec![OcrToken::new("STAMP", 10.0, 10.0, 50.0, 30.0)]);
        let out_cat3 =
            process_page_with_ops(hybrid_page, &ctx_cat3, true, &mut scratch, &ops_cat3).unwrap();
        assert_eq!(out_cat3.tables.len(), 1);
        assert_eq!(out_cat3.rotated_angle, None);
        assert!(!out_cat3.used_native);
        assert_eq!(
            out_cat3.debug_image.as_ref().map(RgbImage::dimensions),
            Some((600, 800))
        );
        // Initial 0° detect + rotated 270° detect; 0° fallback REUSED initial layout!
        assert_eq!(
            *ops_cat3.detect_sizes.lock().unwrap(),
            vec![(600, 800), (800, 600)]
        );
        assert_eq!(auto_cat3.detected_code().as_deref(), Some("ar"));
        assert!(!auto_cat3.is_uncertain());

        // 3. Normal rotated scan finding tables skips 0° fallback (1 detect call) and keeps angle.
        let detect_cnt = AtomicUsize::new(0);
        struct NormalRotOps<'a> {
            detect_cnt: &'a AtomicUsize,
            en_cfg: ResolvedOcrLanguage,
        }
        impl PageFlowOps for NormalRotOps<'_> {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 90,
                    rotate_cw_to_upright: 270,
                    confidence: 0.95,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                self.detect_cnt.fetch_add(1, Ordering::SeqCst);
                Ok(PageLayoutResult::default())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                assert_eq!(work_page.rotation_angle, 270);
                ctx.auto_state.as_ref().unwrap().set_test_state(
                    Some(self.en_cfg.clone()),
                    Some("en".to_owned()),
                    true,
                    false,
                    0,
                );
                let tbl = ExtractedTable::new(1, 1, vec![vec!["A".into()], vec!["1".into()]]);
                Ok((vec![tbl], true, None))
            }
        }
        let auto_ok = Arc::new(AutoLangState::new());
        let ctx_ok = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_ok)), None);
        let ops_ok = NormalRotOps {
            detect_cnt: &detect_cnt,
            en_cfg: resolve_ocr_language_by_name(Some("en"), None).unwrap(),
        };
        let out_ok = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_ok,
            false,
            &mut scratch,
            &ops_ok,
        )
        .unwrap();
        assert_eq!(detect_cnt.load(Ordering::SeqCst), 1);
        assert_eq!(out_ok.rotated_angle, Some(270));
        assert_eq!(out_ok.tables.len(), 1);
        assert!(auto_ok.is_locked());
        assert_eq!(auto_ok.detected_code().as_deref(), Some("en"));
    }

    #[test]
    fn post_probe_non_zero_empty_fallthrough_isolates_auto_lang_state_before_zero_deg_fallback() {
        struct PostProbeOps {
            en_cfg: ResolvedOcrLanguage,
            ar_cfg: ResolvedOcrLanguage,
        }
        impl PageFlowOps for PostProbeOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                // Moderate confidence (0.76 < 0.85) -> keeps orientation_probe active!
                Ok(OrientationPrediction {
                    angle_deg: 90,
                    rotate_cw_to_upright: 270,
                    confidence: 0.76,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let reg = LayoutRegion {
                    label: "table".to_owned(),
                    score: 0.9,
                    x1: 50.0,
                    y1: 60.0,
                    x2: (rgb.width() as f32) - 50.0,
                    y2: 340.0,
                };
                Ok(PageLayoutResult {
                    regions: vec![reg.clone()],
                    tables: vec![reg],
                    pictures: Vec::new(),
                    captions: Vec::new(),
                })
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                let auto = ctx.auto_state.as_ref().unwrap();
                if work_page.rotation_angle == 270 {
                    assert!(
                        orientation_probe.is_some(),
                        "moderate-conf doc_ori must keep probe active"
                    );
                    // Probe flips 180° -> lands on 90° (non-0°).
                    return Ok((Vec::new(), true, Some(180)));
                }
                if work_page.rotation_angle == 90 {
                    // Discarded 90° probe pass taints its isolated AutoLangState and yields 0 tables.
                    auto.set_test_state(
                        Some(self.en_cfg.clone()),
                        Some("en".to_owned()),
                        true,
                        true,
                        3,
                    );
                    return Ok((Vec::new(), true, None));
                }
                // 0° fallback pass must receive a completely untainted AutoLangState!
                assert_eq!(work_page.rotation_angle, 0);
                assert!(!auto.is_locked());
                assert!(!auto.is_uncertain());
                assert_eq!(auto.failed_probe_pages(), 0);
                auto.set_test_state(
                    Some(self.ar_cfg.clone()),
                    Some("ar".to_owned()),
                    true,
                    false,
                    0,
                );
                let tbl = ExtractedTable::new(
                    1,
                    1,
                    vec![
                        vec!["المنتج".into(), "السعر".into()],
                        vec!["حاسوب".into(), "1200".into()],
                    ],
                );
                Ok((vec![tbl], true, None))
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let auto = Arc::new(AutoLangState::new());
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto)), None);
        let ops = PostProbeOps {
            en_cfg: resolve_ocr_language_by_name(Some("en"), None).unwrap(),
            ar_cfg: resolve_ocr_language_by_name(Some("ar"), None).unwrap(),
        };
        let mut scratch = BorderedScratch::default();
        let out = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            true,
            &mut scratch,
            &ops,
        )
        .unwrap();
        assert_eq!(out.tables.len(), 1);
        assert_eq!(out.rotated_angle, None);
        assert_eq!(auto.detected_code().as_deref(), Some("ar"));
        assert!(auto.is_locked());
        assert!(!auto.is_uncertain());
    }

    #[test]
    fn doc_ori_zero_tables_both_orientations_commits_tentative_auto_only_when_zero_deg_skipped_ocr()
    {
        struct BothEmptyOps {
            en_cfg: ResolvedOcrLanguage,
            orig_runs_ocr: bool,
        }
        impl PageFlowOps for BothEmptyOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 90,
                    rotate_cw_to_upright: 270,
                    confidence: 0.92,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                Ok(PageLayoutResult::default())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                let auto = ctx.auto_state.as_ref().unwrap();
                if work_page.rotation_angle != 0 {
                    auto.set_test_state(
                        Some(self.en_cfg.clone()),
                        Some("en".to_owned()),
                        false,
                        true,
                        1,
                    );
                    return Ok((Vec::new(), true, None));
                }
                Ok((Vec::new(), self.orig_runs_ocr, None))
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let mut scratch = BorderedScratch::default();

        // Case A: 0° ran NO OCR -> commits tentative sideways state.
        let auto_no_ocr = Arc::new(AutoLangState::new());
        let ctx_a = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_no_ocr)), None);
        let ops_a = BothEmptyOps {
            en_cfg: en_cfg.clone(),
            orig_runs_ocr: false,
        };
        let out_a = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_a,
            false,
            &mut scratch,
            &ops_a,
        )
        .unwrap();
        assert!(out_a.tables.is_empty());
        assert!(auto_no_ocr.is_uncertain());
        assert_eq!(auto_no_ocr.failed_probe_pages(), 1);

        // Case B: 0° DID run OCR -> preserves 0° state instead of committing discarded sideways taint.
        let auto_ran_ocr = Arc::new(AutoLangState::new());
        let ctx_b = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_ran_ocr)), None);
        let ops_b = BothEmptyOps {
            en_cfg,
            orig_runs_ocr: true,
        };
        let out_b = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_b,
            false,
            &mut scratch,
            &ops_b,
        )
        .unwrap();
        assert!(out_b.tables.is_empty());
        assert!(!auto_ran_ocr.is_uncertain());
        assert_eq!(auto_ran_ocr.failed_probe_pages(), 0);
    }

    #[test]
    fn cancel_check_aborts_before_layout_and_stops_parallel_window_submission() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let detect_calls = AtomicUsize::new(0);
        struct CountingOps<'a> {
            detect_calls: &'a AtomicUsize,
        }
        impl PageFlowOps for CountingOps<'_> {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 0,
                    rotate_cw_to_upright: 0,
                    confidence: 0.99,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                self.detect_calls.fetch_add(1, Ordering::SeqCst);
                Ok(PageLayoutResult::default())
            }
            fn extract_regions(
                &self,
                _work_page: &PageImage,
                _work_gray: &GrayImage,
                _ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                Ok((Vec::new(), false, None))
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        // Cancel fires on the 3rd check (right before `detect_layout`, after `process_page` entry
        // + `extract_scanned` entry + `predict_orientation` check -> wait: let's abort before layout!).
        let checks = AtomicUsize::new(0);
        let cancel_before_layout = || -> Result<()> {
            if checks.fetch_add(1, Ordering::SeqCst) >= 3 {
                return Err(PdfToCsvError::cancelled("aborted before layout"));
            }
            Ok(())
        };
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, Some(&cancel_before_layout));
        let ops = CountingOps {
            detect_calls: &detect_calls,
        };
        let mut scratch = BorderedScratch::default();
        let err = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &ops,
        )
        .expect_err("cancel_check must abort before detect_layout");
        assert!(matches!(err, PdfToCsvError::Cancelled(_)));
        assert_eq!(detect_calls.load(Ordering::SeqCst), 0);

        // Parallel window cancellation stops submitting new pages immediately.
        let submitted = AtomicUsize::new(0);
        let win_checks = AtomicUsize::new(0);
        let cancel_window = || -> Result<()> {
            if win_checks.fetch_add(1, Ordering::SeqCst) >= 1 {
                return Err(PdfToCsvError::cancelled("window cancelled"));
            }
            Ok(())
        };
        let ctx_win = make_cpu_ctx(&cfg, &acc_wrap, None, Some(&cancel_window));
        let pages: Vec<Result<PageImage>> = (1..=6)
            .map(|p| {
                Ok(PageImage {
                    page_number: p,
                    ..Default::default()
                })
            })
            .collect();
        let mut opened = pages.into_iter();
        let mut acc = ResultAccumulator::new(&cfg, false, "cancel_win".to_owned());
        let mut on_progress = |_: usize, _: usize, _: &str| {};
        let win_err = run_bounded_parallel_window_with(
            &mut opened,
            &ctx_win,
            2,
            0,
            6,
            &mut on_progress,
            &mut acc,
            |page, _, _| {
                submitted.fetch_add(1, Ordering::SeqCst);
                Ok(PageOutcome {
                    page_number: page.page_number,
                    image_index: page.image_index,
                    tables: Vec::new(),
                    used_native: true,
                    layout_used: false,
                    rotated_angle: None,
                    debug_image: None,
                    diagnostics: PageDiagnostics::default(),
                })
            },
        )
        .expect_err("parallel window must propagate Cancelled");
        assert!(matches!(win_err, PdfToCsvError::Cancelled(_)));
        assert!(submitted.load(Ordering::SeqCst) <= 2);
    }

    #[test]
    fn moderate_conf_doc_ori_rotation_keeps_orientation_probe_and_undoes_wrong_180_flip() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ProbeSpyOps {
            ori_pred: OrientationPrediction,
            seen_probe_enabled: Mutex<Vec<bool>>,
            call_idx: AtomicUsize,
            return_table: bool,
        }
        impl PageFlowOps for ProbeSpyOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(self.ori_pred)
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                Ok(PageLayoutResult::default())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                _ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                self.seen_probe_enabled
                    .lock()
                    .unwrap()
                    .push(orientation_probe.is_some());
                let idx = self.call_idx.fetch_add(1, Ordering::SeqCst);
                if self.return_table {
                    let tbl = ExtractedTable {
                        page_number: 1,
                        table_index_on_page: 1,
                        rows: vec![
                            vec!["A".to_owned(), "B".to_owned()],
                            vec!["1".to_owned(), "2".to_owned()],
                        ],
                        bbox: None,
                        backend: "opencv".to_owned(),
                        ..Default::default()
                    };
                    return Ok((vec![tbl], true, None));
                }
                if idx == 0 {
                    assert_eq!(work_page.rotation_angle, 180);
                    return Ok((Vec::new(), true, Some(180)));
                }
                assert_eq!(work_page.rotation_angle, 0);
                Ok((Vec::new(), true, None))
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
        let mut scratch = BorderedScratch::default();

        // 1. Moderate-confidence (0.76) doc_ori 180° flip keeps orientation_probe active;
        //    probe flips another 180° -> net 0°, rotated_angle must be None (no "0°" warning)!
        let mod_ops = ProbeSpyOps {
            ori_pred: OrientationPrediction {
                angle_deg: 180,
                rotate_cw_to_upright: 180,
                confidence: 0.76,
            },
            seen_probe_enabled: Mutex::new(Vec::new()),
            call_idx: AtomicUsize::new(0),
            return_table: false,
        };
        let out_mod = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &mod_ops,
        )
        .unwrap();
        assert_eq!(
            *mod_ops.seen_probe_enabled.lock().unwrap(),
            vec![true, false]
        );
        assert_eq!(out_mod.rotated_angle, None);

        // 2. High-confidence (0.92 >= 0.85) doc_ori 90° CW skips orientation_probe (zero overhead).
        let hi_ops = ProbeSpyOps {
            ori_pred: OrientationPrediction {
                angle_deg: 90,
                rotate_cw_to_upright: 270,
                confidence: 0.92,
            },
            seen_probe_enabled: Mutex::new(Vec::new()),
            call_idx: AtomicUsize::new(0),
            return_table: true,
        };
        let out_hi = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &hi_ops,
        )
        .unwrap();
        assert_eq!(*hi_ops.seen_probe_enabled.lock().unwrap(), vec![false]);
        assert_eq!(out_hi.rotated_angle, Some(270));

        // 3. High-confidence (0.94) mistaken 90°/270° doc_ori turn whose OCR tokens come out
        //    predominantly vertical must roll back to upright 0° (rotated_angle == None)
        //    without enabling expensive orientation_probe.
        struct SidewaysRollbackOps {
            seen_angles: Mutex<Vec<i32>>,
            seen_probe_enabled: Mutex<Vec<bool>>,
        }
        impl PageFlowOps for SidewaysRollbackOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 270,
                    rotate_cw_to_upright: 90,
                    confidence: 0.94,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                Ok(PageLayoutResult::default())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                _ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                self.seen_angles
                    .lock()
                    .unwrap()
                    .push(work_page.rotation_angle);
                self.seen_probe_enabled
                    .lock()
                    .unwrap()
                    .push(orientation_probe.is_some());
                diag.ocr_invoked = true;
                if work_page.rotation_angle == 90 {
                    let vtoks: Vec<OcrToken> = (0..5)
                        .map(|i| {
                            let x = 40.0 + i as f32 * 40.0;
                            OcrToken::new("McDonald's", x, 40.0, x + 20.0, 220.0)
                        })
                        .collect();
                    diag.record_ocr_token_orientations(&vtoks);
                    let bad = ExtractedTable::new(
                        1,
                        1,
                        vec![vec!["sideways".to_owned(), "noise".to_owned()]],
                    );
                    Ok((vec![bad], true, None))
                } else {
                    let htoks: Vec<OcrToken> = (0..5)
                        .map(|i| {
                            let y = 40.0 + i as f32 * 40.0;
                            OcrToken::new("McDonald's", 40.0, y, 220.0, y + 20.0)
                        })
                        .collect();
                    diag.record_ocr_token_orientations(&htoks);
                    let good =
                        ExtractedTable::new(1, 1, vec![vec!["QTY".to_owned(), "ITEM".to_owned()]]);
                    Ok((vec![good], true, None))
                }
            }
        }
        let sw_ops = SidewaysRollbackOps {
            seen_angles: Mutex::new(Vec::new()),
            seen_probe_enabled: Mutex::new(Vec::new()),
        };
        let out_sw = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &sw_ops,
        )
        .unwrap();
        assert_eq!(*sw_ops.seen_angles.lock().unwrap(), vec![90, 0]);
        assert_eq!(
            *sw_ops.seen_probe_enabled.lock().unwrap(),
            vec![false, false]
        );
        assert_eq!(out_sw.rotated_angle, None);
        assert_eq!(out_sw.tables.len(), 1);
        assert_eq!(out_sw.tables[0].rows[0], vec!["QTY", "ITEM"]);
    }

    #[test]
    fn sideways_orientation_diagnostics_fb_rollback_backup_and_auto_lang_isolation() {
        // 1. Token orientation accounting ignores NaN/Inf, tiny (<=6px), and 1-char punctuation,
        //    and does NOT flag a valid rotated matrix table with vertical headers + short horizontal cells.
        let mut diag = PageDiagnostics::default();
        diag.record_ocr_token_orientations(&[
            OcrToken::new("|", 10.0, 10.0, 22.0, 120.0),
            OcrToken::new("AB", 10.0, 10.0, 15.0, 80.0), // w=5 <= 6 ignored
            OcrToken::new("CD", f32::NAN, 10.0, 40.0, 120.0),
            OcrToken::new("EF", 10.0, 10.0, 30.0, f32::INFINITY),
        ]);
        assert_eq!(diag.ocr_vert_token_count, 0);
        assert_eq!(diag.ocr_horiz_token_count, 0);
        assert!(!diag.ocr_tokens_predominantly_vertical());

        // Valid matrix table: 6 rotated vertical column headers + 4 short horizontal cells ("Q1", "10").
        let mut matrix_diag = PageDiagnostics::default();
        for i in 0..6 {
            let x = 20.0 + i as f32 * 30.0;
            matrix_diag.record_ocr_token_orientations(&[OcrToken::new(
                "Header",
                x,
                10.0,
                x + 18.0,
                100.0,
            )]);
        }
        for i in 0..4 {
            let y = 120.0 + i as f32 * 25.0;
            matrix_diag.record_ocr_token_orientations(&[OcrToken::new(
                "Q1",
                20.0,
                y,
                44.0,
                y + 18.0, // w=24 >= 1.15 * 18 = 20.7
            )]);
        }
        assert_eq!(matrix_diag.ocr_vert_token_count, 6);
        assert_eq!(matrix_diag.ocr_horiz_token_count, 4);
        assert!(!matrix_diag.ocr_tokens_predominantly_vertical());

        let en_cfg = crate::languages::resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ru_cfg = crate::languages::resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let mut scratch = BorderedScratch::default();

        // 2. Zero-table borderless fallback sideways rollback (`fb_sideways`):
        //    90° fallback produces vertical tokens + pollutes tentative_auto -> rolls back to 0°
        //    fallback which extracts clean horizontal table and commits orig_auto ("en").
        struct FbSidewaysOps {
            en_cfg: crate::languages::ResolvedOcrLanguage,
            ru_cfg: crate::languages::ResolvedOcrLanguage,
            orig_extracts_table: bool,
            orig_runs_ocr: bool,
            extract_returns_backup: bool,
        }
        impl PageFlowOps for FbSidewaysOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 270,
                    rotate_cw_to_upright: 90,
                    confidence: 0.95,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                if !self.orig_runs_ocr && rgb.width() < rgb.height() {
                    // Upright 0° looks like a prose page (tall text block) -> skips fallback OCR.
                    return Ok(PageLayoutResult {
                        regions: vec![LayoutRegion {
                            label: "text".to_owned(),
                            score: 0.95,
                            x1: 20.0,
                            y1: 20.0,
                            x2: (rgb.width() - 20) as f32,
                            y2: (rgb.height() - 20) as f32,
                        }],
                        ..Default::default()
                    });
                }
                // Full-frame picture triggers layout-blind zero-table borderless fallback.
                Ok(PageLayoutResult {
                    pictures: vec![LayoutRegion {
                        label: "picture".to_owned(),
                        score: 0.92,
                        x1: 0.0,
                        y1: 0.0,
                        x2: rgb.width() as f32,
                        y2: rgb.height() as f32,
                    }],
                    ..Default::default()
                })
            }
            fn dispatch_selective_ocr(
                &self,
                work_page: &PageImage,
                ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                let auto = ctx.auto_state.as_ref().unwrap();
                if work_page.rotation_angle == 90 {
                    auto.set_test_state(
                        Some(self.ru_cfg.clone()),
                        Some("ru".to_owned()),
                        true,
                        true,
                        2,
                    );
                    Ok((0..6)
                        .map(|i| {
                            let x = 40.0 + i as f32 * 50.0;
                            OcrToken::new("Vertical", x, 40.0, x + 20.0, 200.0)
                        })
                        .collect())
                } else {
                    auto.set_test_state(
                        Some(self.en_cfg.clone()),
                        Some("en".to_owned()),
                        true,
                        false,
                        0,
                    );
                    if !self.orig_extracts_table {
                        return Ok(Vec::new());
                    }
                    Ok(vec![
                        OcrToken::new("Item", 60.0, 80.0, 180.0, 110.0),
                        OcrToken::new("Price", 380.0, 80.0, 500.0, 110.0),
                        OcrToken::new("Burger", 60.0, 140.0, 200.0, 170.0),
                        OcrToken::new("12.50", 380.0, 140.0, 500.0, 170.0),
                        OcrToken::new("Fries", 60.0, 200.0, 180.0, 230.0),
                        OcrToken::new("4.50", 380.0, 200.0, 500.0, 230.0),
                        OcrToken::new("Drink", 60.0, 260.0, 180.0, 290.0),
                        OcrToken::new("3.00", 380.0, 260.0, 500.0, 290.0),
                    ])
                }
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                if self.extract_returns_backup && work_page.rotation_angle == 90 {
                    let auto = ctx.auto_state.as_ref().unwrap();
                    auto.set_test_state(
                        Some(self.ru_cfg.clone()),
                        Some("ru".to_owned()),
                        true,
                        false,
                        0,
                    );
                    diag.ocr_invoked = true;
                    diag.record_ocr_token_orientations(
                        &(0..5)
                            .map(|i| {
                                let x = 40.0 + i as f32 * 40.0;
                                OcrToken::new("Backup", x, 40.0, x + 20.0, 180.0)
                            })
                            .collect::<Vec<_>>(),
                    );
                    let tbl =
                        ExtractedTable::new(1, 1, vec![vec!["ColA".to_owned(), "ColB".to_owned()]]);
                    return Ok((vec![tbl], true, None));
                }
                Ok((Vec::new(), false, None))
            }
        }

        // Case 2a: fb_sideways rolls back to 0° fallback and commits orig_auto ("en", !uncertain).
        let auto_fb = Arc::new(AutoLangState::new());
        let ctx_fb = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_fb)), None);
        let out_fb = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_fb,
            false,
            &mut scratch,
            &FbSidewaysOps {
                en_cfg: en_cfg.clone(),
                ru_cfg: ru_cfg.clone(),
                orig_extracts_table: true,
                orig_runs_ocr: true,
                extract_returns_backup: false,
            },
        )
        .unwrap();
        assert_eq!(out_fb.rotated_angle, None);
        assert_eq!(out_fb.tables.len(), 1);
        assert_eq!(auto_fb.detected_code().as_deref(), Some("en"));
        assert!(!auto_fb.is_uncertain());

        // Case 2b: Zero-table sideways 90° with vertical tokens while upright 0° cleanly skips OCR
        //          must discard sideways tentative_auto and return rotated_angle == None.
        let auto_zero = Arc::new(AutoLangState::new());
        let ctx_zero = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_zero)), None);
        let out_zero = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_zero,
            false,
            &mut scratch,
            &FbSidewaysOps {
                en_cfg: en_cfg.clone(),
                ru_cfg: ru_cfg.clone(),
                orig_extracts_table: false,
                orig_runs_ocr: false,
                extract_returns_backup: false,
            },
        )
        .unwrap();
        assert_eq!(out_zero.rotated_angle, None);
        assert!(out_zero.tables.is_empty());
        assert!(!auto_zero.is_locked());
        assert_eq!(auto_zero.detected_code(), None);
        assert!(!auto_zero.is_uncertain());

        // Case 2c: If sideways 90° extracted a table and upright 0° finds 0 tables, keep rotated backup.
        let auto_bak = Arc::new(AutoLangState::new());
        let ctx_bak = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_bak)), None);
        let out_bak = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx_bak,
            false,
            &mut scratch,
            &FbSidewaysOps {
                en_cfg,
                ru_cfg,
                orig_extracts_table: false,
                orig_runs_ocr: true,
                extract_returns_backup: true,
            },
        )
        .unwrap();
        assert_eq!(out_bak.rotated_angle, Some(90));
        assert_eq!(out_bak.tables.len(), 1);
        assert_eq!(out_bak.tables[0].rows[0], vec!["ColA", "ColB"]);
    }

    #[test]
    fn auto_detect_recovers_arabic_from_moderate_conf_wrong_180_doc_ori_flip() {
        let lang_dir = crate::languages::get_languages_dir(None);
        let rapid = lang_dir.join("rapidocr");
        let layout = lang_dir.join("layout");
        let ar_pdf = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("scanned_languages")
            .join("scan_ar.pdf");
        let ar_installed = crate::languages::list_languages(None)
            .into_iter()
            .any(|s| s.code == "ar" && s.installed);
        if !ar_pdf.is_file()
            || !ar_installed
            || !rapid.join("PP-OCRv6_det_small.onnx").is_file()
            || !rapid.join("PP-OCRv6_rec_small.onnx").is_file()
            || !layout.join("docling_layout_egret_medium.onnx").is_file()
        {
            return;
        }

        // Wrapper around RealPageFlowOps that ONLY simulates a moderate-conf wrong 180° doc_ori prediction.
        struct Wrong180OriRealOps;
        impl PageFlowOps for Wrong180OriRealOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 180,
                    rotate_cw_to_upright: 180,
                    confidence: 0.76,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                RealPageFlowOps.detect_layout(rgb, ctx)
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                layout_res: &PageLayoutResult,
                bordered_grids: &[DetectedGrid],
                use_native_layer: bool,
                allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                RealPageFlowOps.extract_regions(
                    work_page,
                    work_gray,
                    ctx,
                    layout_res,
                    bordered_grids,
                    use_native_layer,
                    allow_ocr,
                    orientation_probe,
                    diag,
                    scratch,
                )
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            workers: 1,
            ..Default::default()
        };
        let page = crate::pdf_loader::open_input_pages(InputSource::Path(ar_pdf), &cfg)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let acc_wrap = cpu_acc_wrap();
        let auto_state = Arc::new(AutoLangState::new());
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_state)), None);
        let mut scratch = BorderedScratch::default();

        let out = process_page_with_ops(page, &ctx, false, &mut scratch, &Wrong180OriRealOps)
            .expect("wrong-180 Arabic recovery");
        assert_eq!(out.rotated_angle, None);
        assert_eq!(auto_state.detected_code().as_deref(), Some("ar"));
        assert!(!auto_state.is_uncertain());
        assert_eq!(out.tables.len(), 1);
        let manifest_raw = std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/scanned_languages/manifest.json"),
        )
        .unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&manifest_raw).unwrap();
        let ar_entry = manifest["languages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["code"].as_str() == Some("ar"))
            .unwrap();
        // Manifest stores RTL rows in logical order; extracted table columns are visual L-to-R.
        let expected_rows: Vec<Vec<String>> = ar_entry["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .rev()
                    .map(|c| c.as_str().unwrap().to_owned())
                    .collect()
            })
            .collect();
        assert_eq!(out.tables[0].rows, expected_rows);
    }

    #[test]
    fn score_orientation_crops_obeys_cancel_check_inside_candidate_loop() {
        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let crops = vec![
            RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])),
            RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])),
        ];

        let probed: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let cancel_after_first_cand = || -> Result<()> {
            if !probed.lock().unwrap().is_empty() {
                return Err(PdfToCsvError::cancelled("ori candidate loop cancel"));
            }
            Ok(())
        };
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, Some(&cancel_after_first_cand));

        let err = score_orientation_crops_with_hooks(
            &crops,
            &ctx,
            &en_cfg,
            None,
            true,
            || {
                (
                    vec!["ar".to_owned(), "cyrillic".to_owned(), "he".to_owned()],
                    vec![],
                )
            },
            |lang_cfg, batch, _cancel| {
                if lang_cfg.lang_rec == "EN" {
                    return Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.2,
                        };
                        batch.len()
                    ]);
                }
                probed.lock().unwrap().push(lang_cfg.lang_rec.clone());
                Ok(vec![
                    OcrRecLine {
                        text: String::new(),
                        confidence: 0.2,
                    };
                    batch.len()
                ])
            },
        )
        .expect_err("score_orientation_crops must abort inside candidate loop");
        assert!(matches!(err, PdfToCsvError::Cancelled(ref m) if m == "ori candidate loop cancel"));
        assert_eq!(*probed.lock().unwrap(), vec!["ARABIC".to_owned()]);

        // Non-Cancelled error returned from CancelCheck inside candidate recognition must propagate, not be swallowed.
        let saw_cand = std::sync::atomic::AtomicBool::new(false);
        let runtime_abort = || -> Result<()> {
            if saw_cand.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(PdfToCsvError::Runtime("custom timeout".to_owned()));
            }
            Ok(())
        };
        let ctx_rt = make_cpu_ctx(&cfg, &acc_wrap, None, Some(&runtime_abort));
        let err_rt = score_orientation_crops_with_hooks(
            &crops,
            &ctx_rt,
            &en_cfg,
            None,
            true,
            || (vec!["ar".to_owned()], vec![]),
            |lang_cfg, batch, cancel| {
                if lang_cfg.lang_rec == "EN" {
                    return Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.2,
                        };
                        batch.len()
                    ]);
                }
                saw_cand.store(true, std::sync::atomic::Ordering::SeqCst);
                if let Some(cb) = cancel {
                    cb()?;
                }
                Ok(vec![
                    OcrRecLine {
                        text: String::new(),
                        confidence: 0.2,
                    };
                    batch.len()
                ])
            },
        )
        .expect_err("non-Cancelled CancelCheck error inside candidate rec must propagate");
        assert!(matches!(err_rt, PdfToCsvError::Runtime(ref m) if m == "custom timeout"));
    }

    #[test]
    fn v1_1_6_per_roi_native_to_ocr_fallback_sparse_digital_guardrails_multi_grid_and_rtl() {
        use image::Luma;

        struct StubLayoutOcr<F> {
            handler: F,
        }
        impl<F> LayoutOcrOps for StubLayoutOcr<F>
        where
            F: Fn(&[DetectedGrid], Option<RoiRect>, &PipelineContext<'_>) -> Result<Vec<OcrToken>>,
        {
            fn dispatch_selective_ocr(
                &self,
                _work_page: &PageImage,
                ctx: &PipelineContext<'_>,
                grids: &[DetectedGrid],
                _detect_borderless: bool,
                crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                (self.handler)(grids, crop_box, ctx)
            }
        }

        let fill_rect = |img: &mut GrayImage, x1: u32, y1: u32, x2: u32, y2: u32, val: u8| {
            for y in y1..y2.min(img.height()) {
                for x in x1..x2.min(img.width()) {
                    img.put_pixel(x, y, Luma([val]));
                }
            }
        };
        let tok_conf = |text: &str, x1: f32, y1: f32, x2: f32, y2: f32, confidence: f32| OcrToken {
            text: text.to_owned(),
            x1,
            y1,
            x2,
            y2,
            confidence,
        };
        let make_page = |gray: GrayImage, native_tokens: Vec<OcrToken>| PageImage {
            page_number: 1,
            image_index: 0,
            width: gray.width(),
            height: gray.height(),
            image: gray_to_rgb_image(&gray),
            gray: Some(gray),
            source_mode: PageSourceMode::Render,
            native_tokens: Some(native_tokens),
            has_native_text: true,
            has_raster_scan: false,
            rotation_angle: 0,
            skew_angle: 0.0,
            render_dpi: Some(250),
            ensure_full_rgb: None,
        };

        let acc_wrap = cpu_acc_wrap();
        let mut scratch = BorderedScratch::default();

        // 1. Partial native header inside egret Table ROI + vector-outlined body -> auto falls back
        //    to ROI OCR, native skips OCR, and full clean native stays zero-OCR.
        let mut partial_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        fill_rect(&mut partial_gray, 100, 140, 700, 350, 20);
        let partial_native = vec![
            OcrToken::new("Company", 100.0, 40.0, 210.0, 65.0),
            OcrToken::new("Invoice", 230.0, 40.0, 320.0, 65.0),
            OcrToken::new("Date", 100.0, 140.0, 175.0, 165.0),
            OcrToken::new("Item", 280.0, 140.0, 355.0, 165.0),
            OcrToken::new("Qty", 470.0, 140.0, 530.0, 165.0),
            OcrToken::new("Total", 620.0, 140.0, 700.0, 165.0),
        ];
        let partial_page = make_page(partial_gray.clone(), partial_native.clone());
        let tbl_reg = LayoutRegion {
            label: "table".to_owned(),
            score: 0.94,
            x1: 80.0,
            y1: 120.0,
            x2: 740.0,
            y2: 420.0,
        };
        let layout_single = PageLayoutResult {
            regions: vec![tbl_reg.clone()],
            tables: vec![tbl_reg.clone()],
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let fallback_rows_tokens = || {
            vec![
                tok_conf("Date", 100.0, 140.0, 175.0, 165.0, 0.99),
                tok_conf("Item", 280.0, 140.0, 355.0, 165.0, 0.99),
                tok_conf("Qty", 470.0, 140.0, 530.0, 165.0, 0.99),
                tok_conf("Total", 620.0, 140.0, 700.0, 165.0, 0.99),
                tok_conf("2026-12-25", 100.0, 210.0, 220.0, 235.0, 0.99),
                tok_conf("Widget", 280.0, 210.0, 370.0, 235.0, 0.99),
                tok_conf("2", 470.0, 210.0, 505.0, 235.0, 0.99),
                tok_conf("19,50", 620.0, 210.0, 695.0, 235.0, 0.99),
                tok_conf("2026-12-26", 100.0, 280.0, 220.0, 305.0, 0.99),
                tok_conf("Gadget", 280.0, 280.0, 375.0, 305.0, 0.99),
                tok_conf("5", 470.0, 280.0, 505.0, 305.0, 0.99),
                tok_conf("42,00", 620.0, 280.0, 695.0, 305.0, 0.99),
            ]
        };

        let ocr_crops: Mutex<Vec<Option<RoiRect>>> = Mutex::new(Vec::new());
        let stub = StubLayoutOcr {
            handler: |_grids: &[DetectedGrid],
                      crop: Option<RoiRect>,
                      _ctx: &PipelineContext<'_>| {
                ocr_crops.lock().unwrap().push(crop);
                Ok(fallback_rows_tokens())
            },
        };
        let cfg_auto = ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            workers: 1,
            ..Default::default()
        };
        let ctx_auto = make_cpu_ctx(&cfg_auto, &acc_wrap, None, None);
        let (tbls_auto, any_ocr, _) = extract_layout_regions_and_grids_with_ops(
            &partial_page,
            &partial_gray,
            &ctx_auto,
            &layout_single,
            &[],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub,
        )
        .unwrap();
        assert!(any_ocr);
        assert_eq!(ocr_crops.lock().unwrap().len(), 1);
        assert!(ocr_crops.lock().unwrap()[0].is_some());
        assert_eq!(tbls_auto.len(), 1);
        assert_eq!(
            tbls_auto[0].rows,
            vec![
                vec!["Date", "Item", "Qty", "Total"],
                vec!["2026-12-25", "Widget", "2", "19,50"],
                vec!["2026-12-26", "Gadget", "5", "42,00"],
            ]
        );

        // text_source="native": allow_ocr = false -> 0 OCR calls and 0 tables.
        ocr_crops.lock().unwrap().clear();
        let (tbls_nat, any_ocr_nat, _) = extract_layout_regions_and_grids_with_ops(
            &partial_page,
            &partial_gray,
            &ctx_auto,
            &layout_single,
            &[],
            true,
            false,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub,
        )
        .unwrap();
        assert!(!any_ocr_nat);
        assert!(ocr_crops.lock().unwrap().is_empty());
        assert!(tbls_nat.is_empty());

        // Full native table extracts cleanly with 0 OCR calls.
        let mut full_native = partial_native;
        full_native.extend([
            OcrToken::new("2026-12-25", 100.0, 210.0, 220.0, 235.0),
            OcrToken::new("Widget", 280.0, 210.0, 370.0, 235.0),
            OcrToken::new("2", 470.0, 210.0, 505.0, 235.0),
            OcrToken::new("19,50", 620.0, 210.0, 695.0, 235.0),
        ]);
        let full_page = make_page(partial_gray.clone(), full_native);
        let (tbls_clean, any_ocr_clean, _) = extract_layout_regions_and_grids_with_ops(
            &full_page,
            &partial_gray,
            &ctx_auto,
            &layout_single,
            &[],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub,
        )
        .unwrap();
        assert!(!any_ocr_clean);
        assert!(ocr_crops.lock().unwrap().is_empty());
        assert_eq!(tbls_clean.len(), 1);
        assert_eq!(
            tbls_clean[0].rows,
            vec![
                vec!["Date", "Item", "Qty", "Total"],
                vec!["2026-12-25", "Widget", "2", "19,50"],
            ]
        );

        // 2. Sparse <6 native tokens: runs digital layout when unexplained ink exists under Auto,
        //    skips under Native, and skips on blank "Page 1" separator pages with no extra ink.
        let sparse_toks = vec![
            OcrToken::new("Page", 620.0, 930.0, 675.0, 952.0),
            OcrToken::new("1", 685.0, 930.0, 705.0, 952.0),
        ];
        let mut sparse_ink_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        fill_rect(&mut sparse_ink_gray, 100, 160, 680, 340, 20);
        let sparse_page = make_page(sparse_ink_gray.clone(), sparse_toks.clone());
        assert!(should_run_digital_layout(
            &sparse_page,
            &cfg_auto,
            &[],
            &sparse_toks,
            &sparse_ink_gray,
        ));
        let cfg_native = ExtractionConfig {
            text_source: TextSourceMode::Native,
            ..cfg_auto.clone()
        };
        assert!(!should_run_digital_layout(
            &sparse_page,
            &cfg_native,
            &[],
            &sparse_toks,
            &sparse_ink_gray,
        ));
        let mut sep_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        fill_rect(&mut sep_gray, 620, 930, 675, 952, 20);
        fill_rect(&mut sep_gray, 685, 930, 705, 952, 20);
        let sep_page = make_page(sep_gray.clone(), sparse_toks.clone());
        assert!(!should_run_digital_layout(
            &sep_page,
            &cfg_auto,
            &[],
            &sparse_toks,
            &sep_gray,
        ));

        // 3. Pure-native 1-line banner & pale-gray callout with no unexplained ink -> 0 OCR calls.
        let mut callout_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        fill_rect(&mut callout_gray, 90, 220, 420, 340, 235);
        let callout_toks = vec![
            OcrToken::new("Quarterly", 100.0, 106.0, 200.0, 128.0),
            OcrToken::new("Financial", 210.0, 106.0, 300.0, 128.0),
            OcrToken::new("Summary", 310.0, 106.0, 400.0, 128.0),
            OcrToken::new("Report", 410.0, 106.0, 480.0, 128.0),
            OcrToken::new("Note:", 105.0, 235.0, 160.0, 257.0),
            OcrToken::new("All", 170.0, 235.0, 200.0, 257.0),
            OcrToken::new("amounts", 210.0, 235.0, 290.0, 257.0),
            OcrToken::new("are", 105.0, 275.0, 140.0, 297.0),
            OcrToken::new("audited", 150.0, 275.0, 225.0, 297.0),
            OcrToken::new("annually.", 235.0, 275.0, 325.0, 297.0),
        ];
        for tok in &callout_toks {
            fill_rect(
                &mut callout_gray,
                tok.x1 as u32,
                tok.y1 as u32,
                tok.x2 as u32,
                tok.y2 as u32,
                20,
            );
        }
        let banner_reg = LayoutRegion {
            label: "table".to_owned(),
            score: 0.72,
            x1: 90.0,
            y1: 100.0,
            x2: 700.0,
            y2: 134.0,
        };
        let callout_reg = LayoutRegion {
            label: "table".to_owned(),
            score: 0.68,
            x1: 90.0,
            y1: 220.0,
            x2: 420.0,
            y2: 340.0,
        };
        let callout_layout = PageLayoutResult {
            regions: vec![banner_reg.clone(), callout_reg.clone()],
            tables: vec![banner_reg, callout_reg],
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let callout_page = make_page(callout_gray.clone(), callout_toks);
        let (callout_tbls, callout_ocr, _) = extract_layout_regions_and_grids_with_ops(
            &callout_page,
            &callout_gray,
            &ctx_auto,
            &callout_layout,
            &[],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub,
        )
        .unwrap();
        assert!(!callout_ocr);
        assert!(ocr_crops.lock().unwrap().is_empty());
        assert!(callout_tbls.is_empty());

        // 4. Multi-grid bordered ROI: G1 extracts natively, G2 fails natively (merged header span
        //    leaves 1 populated cell) -> ONLY G2 dispatched via pending_bordered_grids.
        let g1 = DetectedGrid {
            x1: 80,
            y1: 120,
            x2: 370,
            y2: 320,
            row_bounds: vec![120, 220, 320],
            col_bounds: vec![80, 225, 370],
            has_borders: true,
            cell_merges: Vec::new(),
        };
        let g2 = DetectedGrid {
            x1: 410,
            y1: 120,
            x2: 700,
            y2: 320,
            row_bounds: vec![120, 220, 320],
            col_bounds: vec![410, 555, 700],
            has_borders: true,
            cell_merges: vec![(0, 0, 2)],
        };
        let roi_both = LayoutRegion {
            label: "table".to_owned(),
            score: 0.95,
            x1: 70.0,
            y1: 110.0,
            x2: 710.0,
            y2: 330.0,
        };
        let layout_both = PageLayoutResult {
            regions: vec![roi_both.clone()],
            tables: vec![roi_both],
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let multi_native = vec![
            OcrToken::new("Key", 110.0, 155.0, 170.0, 180.0),
            OcrToken::new("Val", 250.0, 155.0, 310.0, 180.0),
            OcrToken::new("X", 110.0, 255.0, 140.0, 280.0),
            OcrToken::new("10", 250.0, 255.0, 290.0, 280.0),
            OcrToken::new("Banner", 440.0, 155.0, 530.0, 180.0),
            OcrToken::new("Title", 590.0, 155.0, 660.0, 180.0),
        ];
        let white_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        let multi_page = make_page(white_gray.clone(), multi_native);
        let dispatched: Mutex<Vec<Vec<DetectedGrid>>> = Mutex::new(Vec::new());
        let stub_multi = StubLayoutOcr {
            handler: |grids: &[DetectedGrid],
                      _crop: Option<RoiRect>,
                      _ctx: &PipelineContext<'_>| {
                dispatched.lock().unwrap().push(grids.to_vec());
                Ok(vec![
                    tok_conf("Summary", 440.0, 155.0, 540.0, 180.0, 0.98),
                    tok_conf("A", 440.0, 255.0, 480.0, 280.0, 0.98),
                    tok_conf("42", 590.0, 255.0, 640.0, 280.0, 0.98),
                ])
            },
        };
        let (multi_tbls, multi_ocr, _) = extract_layout_regions_and_grids_with_ops(
            &multi_page,
            &white_gray,
            &ctx_auto,
            &layout_both,
            &[g1, g2.clone()],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub_multi,
        )
        .unwrap();
        assert!(multi_ocr);
        assert_eq!(dispatched.lock().unwrap().len(), 1);
        assert_eq!(dispatched.lock().unwrap()[0], vec![g2]);
        assert_eq!(multi_tbls.len(), 2);
        assert_eq!(
            multi_tbls[0].rows,
            vec![vec!["Key", "Val"], vec!["X", "10"]]
        );
        assert_eq!(
            multi_tbls[1].rows,
            vec![vec!["Summary", ""], vec!["A", "42"]]
        );

        // 5. Dynamic RTL resolution: AutoLangState locks to Hebrew during ROI OCR fallback ->
        //    both fallback table cells AND attached native external caption use RTL ordering.
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        let auto_state = Arc::new(AutoLangState::new());
        let cfg_rtl = ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            ..Default::default()
        };
        let ctx_rtl = make_cpu_ctx(&cfg_rtl, &acc_wrap, Some(Arc::clone(&auto_state)), None);
        let rtl_tbl_reg = LayoutRegion {
            label: "table".to_owned(),
            score: 0.94,
            x1: 80.0,
            y1: 150.0,
            x2: 740.0,
            y2: 420.0,
        };
        let rtl_cap_reg = LayoutRegion {
            label: "caption".to_owned(),
            score: 0.91,
            x1: 200.0,
            y1: 95.0,
            x2: 620.0,
            y2: 138.0,
        };
        let rtl_layout = PageLayoutResult {
            regions: vec![rtl_cap_reg.clone(), rtl_tbl_reg.clone()],
            tables: vec![rtl_tbl_reg],
            pictures: Vec::new(),
            captions: vec![rtl_cap_reg],
        };
        let mut rtl_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        fill_rect(&mut rtl_gray, 120, 175, 660, 320, 20);
        let rtl_native = vec![
            OcrToken::new("טבלה", 480.0, 105.0, 560.0, 130.0),
            OcrToken::new("1", 440.0, 105.0, 465.0, 130.0),
            OcrToken::new("א", 140.0, 175.0, 165.0, 200.0),
            OcrToken::new("ב", 260.0, 175.0, 285.0, 200.0),
            OcrToken::new("ג", 400.0, 175.0, 425.0, 200.0),
            OcrToken::new("ד", 540.0, 175.0, 565.0, 200.0),
        ];
        let rtl_page = make_page(rtl_gray.clone(), rtl_native);
        let stub_rtl = StubLayoutOcr {
            handler: |_grids: &[DetectedGrid],
                      _crop: Option<RoiRect>,
                      ctx: &PipelineContext<'_>| {
                if let Some(st) = ctx.auto_state.as_ref() {
                    st.set_test_state(Some(he_cfg.clone()), Some("he".to_owned()), true, false, 0);
                }
                Ok(vec![
                    tok_conf("שם", 600.0, 175.0, 650.0, 200.0, 0.98),
                    tok_conf("מלא", 520.0, 175.0, 585.0, 200.0, 0.98),
                    tok_conf("סכום", 140.0, 175.0, 220.0, 200.0, 0.98),
                    tok_conf("פריט", 560.0, 255.0, 640.0, 280.0, 0.98),
                    tok_conf("100", 140.0, 255.0, 210.0, 280.0, 0.98),
                ])
            },
        };
        let (rtl_tbls, rtl_ocr, _) = extract_layout_regions_and_grids_with_ops(
            &rtl_page,
            &rtl_gray,
            &ctx_rtl,
            &rtl_layout,
            &[],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub_rtl,
        )
        .unwrap();
        assert!(rtl_ocr);
        assert_eq!(rtl_tbls.len(), 1);
        assert_eq!(
            rtl_tbls[0].rows,
            vec![vec!["סכום", "שם מלא"], vec!["100", "פריט"]]
        );
        assert_eq!(rtl_tbls[0].title.as_deref(), Some("טבלה 1"));

        // 6. Promoted text ROI (`is_promoted_text = true`) yielding 0 native tables must NOT
        //    trigger ROI OCR fallback even when dark ink exists inside the region.
        let mut promo_gray = GrayImage::from_pixel(800, 1000, Luma([255]));
        for row_y in [140u32, 195, 250, 305] {
            fill_rect(&mut promo_gray, 100, row_y, 200, row_y + 20, 20);
            fill_rect(&mut promo_gray, 310, row_y, 430, row_y + 20, 20);
            fill_rect(&mut promo_gray, 540, row_y, 680, row_y + 20, 20);
        }
        let promo_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.90,
            x1: 80.0,
            y1: 120.0,
            x2: 740.0,
            y2: 380.0,
        };
        let promo_layout = PageLayoutResult {
            regions: vec![promo_reg.clone()],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        assert_eq!(
            find_promoted_borderless_rois(&promo_gray, &promo_layout, &[]).len(),
            1,
            "3-column text region must be promoted to test the is_promoted_text guardrail"
        );
        let promo_native = vec![
            OcrToken::new("Intro", 100.0, 40.0, 180.0, 65.0),
            OcrToken::new("Note", 200.0, 40.0, 270.0, 65.0),
            OcrToken::new("One", 100.0, 140.0, 160.0, 165.0),
            OcrToken::new("Two", 260.0, 140.0, 320.0, 165.0),
            OcrToken::new("Three", 420.0, 140.0, 490.0, 165.0),
            OcrToken::new("Four", 580.0, 140.0, 640.0, 165.0),
        ];
        let promo_page = make_page(promo_gray.clone(), promo_native);
        ocr_crops.lock().unwrap().clear();
        let (promo_tbls, promo_ocr, _) = extract_layout_regions_and_grids_with_ops(
            &promo_page,
            &promo_gray,
            &ctx_auto,
            &promo_layout,
            &[],
            true,
            true,
            None,
            &mut PageDiagnostics::default(),
            &mut scratch,
            &stub,
        )
        .unwrap();
        assert!(!promo_ocr);
        assert!(ocr_crops.lock().unwrap().is_empty());
        assert!(promo_tbls.is_empty());
    }

    fn draw_stroke_row(gray: &mut GrayImage, y: u32, h: u32, x_start: u32, x_end: u32) {
        let mut gx = x_start;
        while gx < x_end {
            for py in y..(y + h).min(gray.height()) {
                for px in gx..(gx + 6).min(x_end).min(gray.width()) {
                    gray.put_pixel(px, py, image::Luma([30]));
                }
            }
            gx += 12;
        }
    }

    #[test]
    fn promoted_borderless_rois_supports_document_index_2col_and_paired_text() {
        // 1. Clean 2-col document_index (label + right-aligned price) -> promoted.
        let mut gray_idx = GrayImage::from_pixel(900, 600, image::Luma([255]));
        for r in 0..5u32 {
            let y = 80 + r * 80;
            draw_stroke_row(&mut gray_idx, y, 20, 70, 290);
            draw_stroke_row(&mut gray_idx, y, 20, 680, 785);
        }
        let doc_idx_reg = LayoutRegion {
            label: "document_index".to_owned(),
            score: 0.56,
            x1: 40.0,
            y1: 50.0,
            x2: 840.0,
            y2: 520.0,
        };
        let lr_idx = PageLayoutResult {
            regions: vec![doc_idx_reg],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let promoted_idx = find_zero_table_fallback_rois(&gray_idx, &lr_idx, &[], false);
        assert_eq!(promoted_idx.len(), 1);

        // 2. Compact 2-col invoice inside a single text region -> promoted.
        let text_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.80,
            x1: 40.0,
            y1: 50.0,
            x2: 840.0,
            y2: 520.0,
        };
        let lr_txt = PageLayoutResult {
            regions: vec![text_reg],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let promoted_txt = find_zero_table_fallback_rois(&gray_idx, &lr_txt, &[], false);
        assert_eq!(promoted_txt.len(), 1);

        // 3. Horizontally paired left/right text regions (split 2-col table) -> union ROI promoted.
        let left_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.58,
            x1: 50.0,
            y1: 60.0,
            x2: 340.0,
            y2: 500.0,
        };
        let right_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.52,
            x1: 640.0,
            y1: 60.0,
            x2: 820.0,
            y2: 500.0,
        };
        let lr_pair = PageLayoutResult {
            regions: vec![left_reg, right_reg],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let promoted_pair = find_zero_table_fallback_rois(&gray_idx, &lr_pair, &[], false);
        assert_eq!(promoted_pair.len(), 1);
        assert!(promoted_pair[0].x1 <= 50.0 && promoted_pair[0].x2 >= 820.0);

        // 4. Wide 2-col prose (two ~45% width columns with dense wrapped text) -> NOT promoted.
        let mut gray_prose = GrayImage::from_pixel(900, 600, image::Luma([255]));
        for r in 0..8u32 {
            let y = 60 + r * 50;
            draw_stroke_row(&mut gray_prose, y, 18, 40, 415);
            draw_stroke_row(&mut gray_prose, y, 18, 465, 845);
        }
        let prose_left = LayoutRegion {
            label: "text".to_owned(),
            score: 0.95,
            x1: 35.0,
            y1: 50.0,
            x2: 420.0,
            y2: 500.0,
        };
        let prose_right = LayoutRegion {
            label: "text".to_owned(),
            score: 0.95,
            x1: 460.0,
            y1: 50.0,
            x2: 850.0,
            y2: 500.0,
        };
        let lr_prose = PageLayoutResult {
            regions: vec![prose_left, prose_right],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        assert!(find_zero_table_fallback_rois(&gray_prose, &lr_prose, &[], false).is_empty());
    }

    #[test]
    fn zero_table_fallback_promotes_tight_row_stack_and_large_code_roi() {
        // 1. Two wide header lines (y=200..285) separated by a 60px blank gap from 4 tight item
        //    rows (y=345..520, v_gap=10px) with compact right-aligned prices -> tight stack promoted.
        let mut gray_receipt = GrayImage::from_pixel(1000, 900, image::Luma([255]));
        for y in [205u32, 250] {
            draw_stroke_row(&mut gray_receipt, y, 20, 120, 460);
            draw_stroke_row(&mut gray_receipt, y, 20, 520, 880);
        }
        for y in [350u32, 395, 440, 485] {
            draw_stroke_row(&mut gray_receipt, y, 20, 130, 440);
            draw_stroke_row(&mut gray_receipt, y, 20, 770, 860);
        }
        let regions = vec![
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.65,
                x1: 110.0,
                y1: 200.0,
                x2: 890.0,
                y2: 235.0,
            },
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.65,
                x1: 110.0,
                y1: 245.0,
                x2: 890.0,
                y2: 280.0,
            },
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.72,
                x1: 120.0,
                y1: 345.0,
                x2: 880.0,
                y2: 380.0,
            },
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.74,
                x1: 120.0,
                y1: 390.0,
                x2: 880.0,
                y2: 425.0,
            },
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.76,
                x1: 120.0,
                y1: 435.0,
                x2: 880.0,
                y2: 470.0,
            },
            LayoutRegion {
                label: "text".to_owned(),
                score: 0.78,
                x1: 120.0,
                y1: 480.0,
                x2: 880.0,
                y2: 515.0,
            },
        ];
        let promoted = find_zero_table_fallback_rois(
            &gray_receipt,
            &PageLayoutResult {
                regions,
                tables: Vec::new(),
                pictures: Vec::new(),
                captions: Vec::new(),
            },
            &[],
            false,
        );
        assert_eq!(promoted.len(), 1);
        assert!(promoted[0].y1 >= 340.0);
        assert!(promoted[0].y2 <= 525.0);

        // 2. Large monospaced 'code' region on a zero-prose page -> promoted even when faint.
        let gray_faint = GrayImage::from_pixel(800, 1000, image::Luma([255]));
        let code_reg = LayoutRegion {
            label: "code".to_owned(),
            score: 0.65,
            x1: 60.0,
            y1: 100.0,
            x2: 740.0,
            y2: 900.0,
        };
        let hdr_reg = LayoutRegion {
            label: "section_header".to_owned(),
            score: 0.55,
            x1: 260.0,
            y1: 95.0,
            x2: 500.0,
            y2: 140.0,
        };
        let promoted_code = find_zero_table_fallback_rois(
            &gray_faint,
            &PageLayoutResult {
                regions: vec![code_reg, hdr_reg],
                tables: Vec::new(),
                pictures: Vec::new(),
                captions: Vec::new(),
            },
            &[],
            false,
        );
        assert_eq!(promoted_code.len(), 1);
        assert_eq!(promoted_code[0].label, "code");
    }

    #[test]
    fn sparse_layout_body_fallback_recovers_scanned_pdf_and_blocks_charts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct MockFlowOps<'a> {
            layout: PageLayoutResult,
            ocr_calls: &'a AtomicUsize,
            tokens: Vec<OcrToken>,
        }
        impl PageFlowOps for MockFlowOps<'_> {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 0,
                    rotate_cw_to_upright: 0,
                    confidence: 0.99,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                Ok(self.layout.clone())
            }
            fn dispatch_selective_ocr(
                &self,
                _work_page: &PageImage,
                _ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                self.ocr_calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.tokens.clone())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                layout_res: &PageLayoutResult,
                bordered_grids: &[DetectedGrid],
                use_native_layer: bool,
                allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                extract_layout_regions_and_grids_with_ops(
                    work_page,
                    work_gray,
                    ctx,
                    layout_res,
                    bordered_grids,
                    use_native_layer,
                    allow_ocr,
                    orientation_probe,
                    diag,
                    scratch,
                    &PageFlowOcrAdapter(self),
                )
            }
        }

        let draw_ink_rgb = |w: u32, h: u32, rects: &[(u32, u32, u32, u32)]| -> RgbImage {
            let mut img = RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
            for &(x1, y1, x2, y2) in rects {
                let mut y = y1;
                while y + 14 <= y2 {
                    let mut x = x1;
                    while x + 8 <= x2 {
                        for py in y..(y + 12).min(h) {
                            for px in x..(x + 5).min(w) {
                                img.put_pixel(px, py, image::Rgb([20, 20, 20]));
                            }
                        }
                        x += 12;
                    }
                    y += 20;
                }
            }
            img
        };

        let hdr_reg = LayoutRegion {
            label: "section_header".to_owned(),
            score: 0.60,
            x1: 60.0,
            y1: 40.0,
            x2: 320.0,
            y2: 85.0,
        };
        let ftr_reg = LayoutRegion {
            label: "page_footer".to_owned(),
            score: 0.70,
            x1: 300.0,
            y1: 940.0,
            x2: 520.0,
            y2: 970.0,
        };
        let sparse_layout = PageLayoutResult {
            regions: vec![hdr_reg.clone(), ftr_reg],
            tables: Vec::new(),
            pictures: Vec::new(),
            captions: Vec::new(),
        };
        let sample_tokens = vec![
            OcrToken::new("Item", 80.0, 260.0, 180.0, 288.0),
            OcrToken::new("Price", 580.0, 260.0, 690.0, 288.0),
            OcrToken::new("Velour", 80.0, 320.0, 200.0, 348.0),
            OcrToken::new("164.50", 580.0, 320.0, 695.0, 348.0),
            OcrToken::new("Seide", 80.0, 380.0, 190.0, 408.0),
            OcrToken::new("291.60", 580.0, 380.0, 695.0, 408.0),
        ];

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: false,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
        let mut scratch = BorderedScratch::default();

        // Case A: Scanned PDF page with substantial unlabeled body ink -> fallback runs OCR.
        let ocr_calls = AtomicUsize::new(0);
        let scan_img = draw_ink_rgb(800, 1000, &[(80, 260, 700, 420)]);
        let scan_page = PageImage::new(1, 0, scan_img.clone(), PageSourceMode::Render);
        let ops_sparse = MockFlowOps {
            layout: sparse_layout.clone(),
            ocr_calls: &ocr_calls,
            tokens: sample_tokens.clone(),
        };
        let out_scan =
            process_page_with_ops(scan_page, &ctx, false, &mut scratch, &ops_sparse).unwrap();
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 1);
        assert!(out_scan.diagnostics.ocr_invoked);
        assert!(out_scan.diagnostics.zero_table_fallback);
        assert_eq!(out_scan.tables.len(), 1);
        assert_eq!(
            out_scan.tables[0].rows,
            vec![
                vec!["Item", "Price"],
                vec!["Velour", "164.50"],
                vec!["Seide", "291.60"],
            ]
        );

        // Guardrail B: short memo with ink only inside header/footer boxes -> 0 OCR calls.
        ocr_calls.store(0, Ordering::SeqCst);
        let memo_img = draw_ink_rgb(800, 1000, &[(65, 45, 315, 80), (305, 945, 515, 965)]);
        let memo_page = PageImage::new(1, 0, memo_img, PageSourceMode::Render);
        let out_memo =
            process_page_with_ops(memo_page, &ctx, false, &mut scratch, &ops_sparse).unwrap();
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 0);
        assert!(!out_memo.diagnostics.ocr_invoked);
        assert!(out_memo.tables.is_empty());

        // Guardrail C: confirmed chart page (large picture score >= 0.65 + section_header) -> 0 OCR calls.
        ocr_calls.store(0, Ordering::SeqCst);
        let chart_pic = LayoutRegion {
            label: "picture".to_owned(),
            score: 0.85,
            x1: 100.0,
            y1: 200.0,
            x2: 700.0,
            y2: 650.0,
        };
        let ops_chart = MockFlowOps {
            layout: PageLayoutResult {
                regions: vec![hdr_reg, chart_pic.clone()],
                tables: Vec::new(),
                pictures: vec![chart_pic],
                captions: Vec::new(),
            },
            ocr_calls: &ocr_calls,
            tokens: sample_tokens,
        };
        let chart_page = PageImage::new(1, 0, scan_img, PageSourceMode::Render);
        let out_chart =
            process_page_with_ops(chart_page, &ctx, false, &mut scratch, &ops_chart).unwrap();
        assert_eq!(ocr_calls.load(Ordering::SeqCst), 0);
        assert!(!out_chart.diagnostics.ocr_invoked);
        assert!(out_chart.tables.is_empty());
    }

    #[test]
    fn compact_col_check_is_margin_invariant_and_probe_rotation_runs_zero_table_fallback() {
        // 1. Twin equal 45%/45% prose columns centered inside wide desk margins (25% each side)
        //    must still be rejected by require_compact_col=true.
        let mut gray_wide_margin_prose = GrayImage::from_pixel(1200, 600, image::Luma([255]));
        for r in 0..6u32 {
            let y = 80 + r * 65;
            draw_stroke_row(&mut gray_wide_margin_prose, y, 18, 300, 560);
            draw_stroke_row(&mut gray_wide_margin_prose, y, 18, 640, 900);
        }
        let full_page_reg = LayoutRegion {
            label: "image".to_owned(),
            score: 1.0,
            x1: 0.0,
            y1: 0.0,
            x2: 1200.0,
            y2: 600.0,
        };
        assert!(!region_has_borderless_table_layout(
            &gray_wide_margin_prose,
            &full_page_reg,
            2,
            true
        ));

        // 1b. Hanging-indent left label column (spread > align_tol) paired with a razor-sharp
        //     compact right summary column across a wide gutter -> accepted; wide right column -> rejected.
        let mut gray_indented_form = GrayImage::from_pixel(1080, 300, image::Luma([255]));
        draw_stroke_row(&mut gray_indented_form, 40, 16, 207, 347);
        draw_stroke_row(&mut gray_indented_form, 40, 16, 642, 728);
        draw_stroke_row(&mut gray_indented_form, 80, 16, 140, 471);
        draw_stroke_row(&mut gray_indented_form, 80, 16, 642, 795);
        draw_stroke_row(&mut gray_indented_form, 120, 16, 252, 505);
        draw_stroke_row(&mut gray_indented_form, 120, 16, 643, 752);
        let indented_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.77,
            x1: 140.0,
            y1: 30.0,
            x2: 795.0,
            y2: 160.0,
        };
        assert!(region_has_borderless_table_layout(
            &gray_indented_form,
            &indented_reg,
            2,
            true
        ));

        let mut gray_indented_wide_prose = GrayImage::from_pixel(1080, 300, image::Luma([255]));
        draw_stroke_row(&mut gray_indented_wide_prose, 40, 16, 190, 420);
        draw_stroke_row(&mut gray_indented_wide_prose, 40, 16, 540, 860);
        draw_stroke_row(&mut gray_indented_wide_prose, 80, 16, 140, 440);
        draw_stroke_row(&mut gray_indented_wide_prose, 80, 16, 540, 870);
        draw_stroke_row(&mut gray_indented_wide_prose, 120, 16, 230, 450);
        draw_stroke_row(&mut gray_indented_wide_prose, 120, 16, 540, 865);
        let wide_indented_reg = LayoutRegion {
            label: "text".to_owned(),
            score: 0.77,
            x1: 130.0,
            y1: 30.0,
            x2: 880.0,
            y2: 160.0,
        };
        assert!(!region_has_borderless_table_layout(
            &gray_indented_wide_prose,
            &wide_indented_reg,
            2,
            true
        ));

        // 2. Low-confidence doc_ori -> OCR orientation probe rotates 90° CW -> upright layout tags
        //    receipt as `code` (0 `table` regions) -> zero-table fallback extracts the table
        //    and resets discarded sideways diagnostics cleanly.
        struct RotateAwareOps;
        impl PageFlowOps for RotateAwareOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 0,
                    rotate_cw_to_upright: 0,
                    confidence: 0.42,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let (w, h) = rgb.dimensions();
                if w > h {
                    let hdr = LayoutRegion {
                        label: "section_header".to_owned(),
                        score: 0.55,
                        x1: 50.0,
                        y1: 50.0,
                        x2: 260.0,
                        y2: 95.0,
                    };
                    return Ok(PageLayoutResult {
                        regions: vec![hdr],
                        tables: Vec::new(),
                        pictures: Vec::new(),
                        captions: Vec::new(),
                    });
                }
                let code = LayoutRegion {
                    label: "code".to_owned(),
                    score: 0.68,
                    x1: 60.0,
                    y1: 100.0,
                    x2: 740.0,
                    y2: 880.0,
                };
                Ok(PageLayoutResult {
                    regions: vec![code],
                    tables: Vec::new(),
                    pictures: Vec::new(),
                    captions: Vec::new(),
                })
            }
            fn dispatch_selective_ocr(
                &self,
                work_page: &PageImage,
                _ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                if let Some(slot) = orientation_probe
                    && work_page.width > work_page.height
                {
                    *slot = Some(90);
                    return Ok(vec![OcrToken::new("sideways", 100.0, 100.0, 200.0, 140.0)]);
                }
                Ok(vec![
                    OcrToken::new("Item", 90.0, 180.0, 190.0, 210.0),
                    OcrToken::new("Price", 560.0, 180.0, 680.0, 210.0),
                    OcrToken::new("Coffee", 90.0, 240.0, 220.0, 270.0),
                    OcrToken::new("4.50", 575.0, 240.0, 680.0, 270.0),
                    OcrToken::new("Tea", 90.0, 300.0, 180.0, 330.0),
                    OcrToken::new("3.00", 575.0, 300.0, 680.0, 330.0),
                ])
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                layout_res: &PageLayoutResult,
                bordered_grids: &[DetectedGrid],
                use_native_layer: bool,
                allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                extract_layout_regions_and_grids_with_ops(
                    work_page,
                    work_gray,
                    ctx,
                    layout_res,
                    bordered_grids,
                    use_native_layer,
                    allow_ocr,
                    orientation_probe,
                    diag,
                    scratch,
                    &PageFlowOcrAdapter(self),
                )
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
        let mut scratch = BorderedScratch::default();
        let sideways_page =
            PageImage::new(1, 0, make_non_blank_rgb(1000, 800), PageSourceMode::Image);
        let out = process_page_with_ops(sideways_page, &ctx, false, &mut scratch, &RotateAwareOps)
            .unwrap();
        assert_eq!(out.tables.len(), 1);
        assert_eq!(
            out.tables[0].rows,
            vec![
                vec!["Item", "Price"],
                vec!["Coffee", "4.50"],
                vec!["Tea", "3.00"],
            ]
        );
        assert_eq!(
            out.diagnostics.layout_labels,
            BTreeMap::from([("code".to_owned(), 1usize)])
        );
        assert_eq!(out.diagnostics.ocr_token_count, 6);
        assert!(out.diagnostics.zero_table_fallback);
        assert_eq!(out.rotated_angle, Some(90));
    }

    #[test]
    fn streaming_multiworker_diagnostics_aggregation_matches_single_worker() {
        struct CodeReceiptOps;
        impl PageFlowOps for CodeReceiptOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 0,
                    rotate_cw_to_upright: 0,
                    confidence: 0.99,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let code_reg = LayoutRegion {
                    label: "code".to_owned(),
                    score: 0.66,
                    x1: 60.0,
                    y1: 100.0,
                    x2: 740.0,
                    y2: 880.0,
                };
                Ok(PageLayoutResult {
                    regions: vec![code_reg],
                    tables: Vec::new(),
                    pictures: Vec::new(),
                    captions: Vec::new(),
                })
            }
            fn dispatch_selective_ocr(
                &self,
                work_page: &PageImage,
                _ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                if work_page.page_number == 3 {
                    // 2-column wrapped prose paragraphs (no numbers/currency) -> rejected as prose!
                    let prose_rows = [
                        (
                            "the quarterly newsletter highlights",
                            "several ongoing initiatives across",
                        ),
                        (
                            "regional operations and explains",
                            "how community teams coordinate",
                        ),
                        (
                            "their weekly planning sessions",
                            "while sharing practical lessons",
                        ),
                        (
                            "from recent field deployments",
                            "across multiple partner sites",
                        ),
                        (
                            "and reviewing feedback collected",
                            "during seasonal listening tours",
                        ),
                    ];
                    let mut toks = Vec::with_capacity(prose_rows.len() * 2);
                    for (idx, (left_col, right_col)) in prose_rows.into_iter().enumerate() {
                        let y0 = 180.0 + (idx as f32) * 45.0;
                        toks.push(OcrToken::new(left_col, 80.0, y0, 360.0, y0 + 26.0));
                        toks.push(OcrToken::new(right_col, 430.0, y0, 710.0, y0 + 26.0));
                    }
                    return Ok(toks);
                }
                Ok(vec![
                    OcrToken::new("Item", 90.0, 180.0, 190.0, 210.0),
                    OcrToken::new("Price", 560.0, 180.0, 680.0, 210.0),
                    OcrToken::new("Milk", 90.0, 240.0, 200.0, 270.0),
                    OcrToken::new("2.49", 575.0, 240.0, 680.0, 270.0),
                    OcrToken::new("Bread", 90.0, 300.0, 210.0, 330.0),
                    OcrToken::new("3.20", 575.0, 300.0, 680.0, 330.0),
                ])
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                layout_res: &PageLayoutResult,
                bordered_grids: &[DetectedGrid],
                use_native_layer: bool,
                allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                extract_layout_regions_and_grids_with_ops(
                    work_page,
                    work_gray,
                    ctx,
                    layout_res,
                    bordered_grids,
                    use_native_layer,
                    allow_ocr,
                    orientation_probe,
                    diag,
                    scratch,
                    &PageFlowOcrAdapter(self),
                )
            }
        }

        let img = make_non_blank_rgb(800, 1000);
        let run_workers = |workers: usize| {
            let cfg = ExtractionConfig {
                device: DeviceMode::Cpu,
                layout: LayoutMode::Auto,
                borderless_tables: true,
                auto_rotate: false,
                deskew: false,
                workers,
                ..Default::default()
            };
            let acc_wrap = cpu_acc_wrap();
            let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
            let pages: Vec<Result<PageImage>> = vec![
                Ok(PageImage::new(1, 0, img.clone(), PageSourceMode::Render)),
                Ok(PageImage::new(2, 0, img.clone(), PageSourceMode::Render)),
                Ok(PageImage::new(3, 0, img.clone(), PageSourceMode::Render)),
            ];
            let mut opened = pages.into_iter();
            let mut acc = ResultAccumulator::new(&cfg, false, format!("w{workers}_diag"));
            let mut on_progress = |_: usize, _: usize, _: &str| {};
            if workers == 1 {
                for page in opened {
                    let page = page.unwrap();
                    let mut scratch = BorderedScratch::default();
                    let out =
                        process_page_with_ops(page, &ctx, false, &mut scratch, &CodeReceiptOps)
                            .unwrap();
                    acc.record_ordered(out).unwrap();
                }
            } else {
                run_bounded_parallel_window_with(
                    &mut opened,
                    &ctx,
                    workers,
                    0,
                    3,
                    &mut on_progress,
                    &mut acc,
                    |page, ctx, keep_dbg| {
                        let mut scratch = BorderedScratch::default();
                        process_page_with_ops(page, ctx, keep_dbg, &mut scratch, &CodeReceiptOps)
                    },
                )
                .unwrap();
            }
            let layout_pages = acc.layout_page_set.len();
            let ocr_invoked_pages = acc.ocr_invoked_page_set.len();
            let ocr_token_count = acc.ocr_token_count;
            let zero_table_fallback_pages = acc.zero_table_fallback_pages;
            let borderless_prose_rejected = acc.borderless_prose_rejected;
            let layout_label_counts = acc.layout_label_counts.clone();
            let (groups, _) = acc.finalize_groups_and_debug(&cfg).unwrap();
            let rows: Vec<Vec<Vec<String>>> = groups.iter().map(|g| g.csv_rows()).collect();
            (
                layout_pages,
                ocr_invoked_pages,
                ocr_token_count,
                zero_table_fallback_pages,
                borderless_prose_rejected,
                layout_label_counts,
                rows,
            )
        };

        let r1 = run_workers(1);
        let r2 = run_workers(2);
        assert_eq!(r1.0, 3);
        assert_eq!(r1.1, 3);
        assert_eq!(r1.2, 22);
        assert_eq!(r1.3, 3);
        assert_eq!(r1.4, 1);
        assert_eq!(r1.5, BTreeMap::from([("code".to_owned(), 3usize)]));
        assert_eq!(r1.6.len(), 1);
        assert_eq!(r2, r1);
    }

    #[test]
    fn sole_picture_cropped_table_screenshot_recovers_table_and_blocks_doc_charts_and_flowcharts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Render a realistic 690x150 cropped 4x4 borderless table screenshot with clear CC bands.
        let (w, h) = (690u32, 150u32);
        let mut screenshot_img = RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
        for ry in [14u32, 46, 78, 110] {
            for (cx1, cx2) in [(18u32, 220u32), (285, 360), (425, 500), (565, 650)] {
                let mut gx = cx1;
                while gx < cx2 {
                    for y in ry..(ry + 16).min(h) {
                        for x in gx..(gx + 5).min(cx2) {
                            screenshot_img.put_pixel(x, y, image::Rgb([25, 25, 25]));
                        }
                    }
                    gx += 10;
                }
            }
        }
        let sole_pic = LayoutRegion {
            label: "picture".to_owned(),
            score: 0.90,
            x1: 20.0,
            y1: 12.0,
            x2: 668.0,
            y2: 138.0,
        };
        let table_tokens = vec![
            OcrToken::new("Показатель", 20.0, 14.0, 210.0, 32.0),
            OcrToken::new("2024", 288.0, 14.0, 355.0, 32.0),
            OcrToken::new("2025", 428.0, 14.0, 495.0, 32.0),
            OcrToken::new("Изм.", 568.0, 14.0, 640.0, 32.0),
            OcrToken::new("Выручка", 20.0, 46.0, 175.0, 64.0),
            OcrToken::new("1240", 288.0, 46.0, 355.0, 64.0),
            OcrToken::new("1580", 428.0, 46.0, 495.0, 64.0),
            OcrToken::new("+27%", 568.0, 46.0, 645.0, 64.0),
            OcrToken::new("Прибыль", 20.0, 78.0, 180.0, 96.0),
            OcrToken::new("310", 288.0, 78.0, 345.0, 96.0),
            OcrToken::new("420", 428.0, 78.0, 485.0, 96.0),
            OcrToken::new("+35%", 568.0, 78.0, 645.0, 96.0),
            OcrToken::new("Чистая", 20.0, 110.0, 165.0, 128.0),
            OcrToken::new("215", 288.0, 110.0, 345.0, 128.0),
            OcrToken::new("298", 428.0, 110.0, 485.0, 128.0),
            OcrToken::new("+39%", 568.0, 110.0, 645.0, 128.0),
        ];

        struct SolePicOps {
            layout: PageLayoutResult,
            tokens: Vec<OcrToken>,
            ocr_calls: AtomicUsize,
        }
        impl PageFlowOps for SolePicOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 0,
                    rotate_cw_to_upright: 0,
                    confidence: 0.99,
                })
            }
            fn detect_layout(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                Ok(self.layout.clone())
            }
            fn dispatch_selective_ocr(
                &self,
                _work_page: &PageImage,
                _ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                self.ocr_calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.tokens.clone())
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                layout_res: &PageLayoutResult,
                bordered_grids: &[DetectedGrid],
                use_native_layer: bool,
                allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                diag: &mut PageDiagnostics,
                scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                extract_layout_regions_and_grids_with_ops(
                    work_page,
                    work_gray,
                    ctx,
                    layout_res,
                    bordered_grids,
                    use_native_layer,
                    allow_ocr,
                    orientation_probe,
                    diag,
                    scratch,
                    &PageFlowOcrAdapter(self),
                )
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: false,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);

        // 1. Sole `picture` (0 non-picture regions) recovers the 4x4 Russian table!
        let ops1 = SolePicOps {
            layout: PageLayoutResult {
                regions: vec![sole_pic.clone()],
                tables: Vec::new(),
                pictures: vec![sole_pic.clone()],
                captions: Vec::new(),
            },
            tokens: table_tokens.clone(),
            ocr_calls: AtomicUsize::new(0),
        };
        let mut scratch = BorderedScratch::default();
        let out1 = process_page_with_ops(
            PageImage::new(1, 0, screenshot_img.clone(), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &ops1,
        )
        .unwrap();
        assert_eq!(ops1.ocr_calls.load(Ordering::SeqCst), 1);
        assert!(out1.diagnostics.ocr_invoked);
        assert!(out1.diagnostics.zero_table_fallback);
        assert_eq!(out1.tables.len(), 1);
        assert_eq!(
            out1.tables[0].rows,
            vec![
                vec!["Показатель", "2024", "2025", "Изм."],
                vec!["Выручка", "1240", "1580", "+27%"],
                vec!["Прибыль", "310", "420", "+35%"],
                vec!["Чистая", "215", "298", "+39%"],
            ]
        );

        // 2. Guardrail A: same `picture` + ANY non-picture region -> 0 OCR calls, 0 tables.
        let doc_txt = LayoutRegion {
            label: "text".to_owned(),
            score: 0.85,
            x1: 20.0,
            y1: 2.0,
            x2: 220.0,
            y2: 12.0,
        };
        let ops2 = SolePicOps {
            layout: PageLayoutResult {
                regions: vec![sole_pic.clone(), doc_txt],
                tables: Vec::new(),
                pictures: vec![sole_pic.clone()],
                captions: Vec::new(),
            },
            tokens: table_tokens,
            ocr_calls: AtomicUsize::new(0),
        };
        let out2 = process_page_with_ops(
            PageImage::new(1, 0, screenshot_img.clone(), PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &ops2,
        )
        .unwrap();
        assert_eq!(ops2.ocr_calls.load(Ordering::SeqCst), 0);
        assert!(out2.tables.is_empty());

        // 3. Guardrail B: sole `picture` with scattered flowchart tokens -> 0 tables!
        let flowchart_tokens = vec![
            OcrToken::new("Start Pipeline", 20.0, 14.0, 180.0, 32.0),
            OcrToken::new("Validate Input Schema", 220.0, 44.0, 460.0, 62.0),
            OcrToken::new("Branch A", 30.0, 76.0, 150.0, 94.0),
            OcrToken::new("Branch B", 510.0, 76.0, 650.0, 94.0),
            OcrToken::new("Merge Outputs & Notify", 210.0, 112.0, 470.0, 130.0),
        ];
        let ops3 = SolePicOps {
            layout: PageLayoutResult {
                regions: vec![sole_pic.clone()],
                tables: Vec::new(),
                pictures: vec![sole_pic],
                captions: Vec::new(),
            },
            tokens: flowchart_tokens,
            ocr_calls: AtomicUsize::new(0),
        };
        let out3 = process_page_with_ops(
            PageImage::new(1, 0, screenshot_img, PageSourceMode::Image),
            &ctx,
            false,
            &mut scratch,
            &ops3,
        )
        .unwrap();
        assert!(out3.tables.is_empty());
    }

    #[test]
    fn probe_can_fallback_zero_tables_does_not_rerun_superseded_orientation_fallback() {
        use std::sync::Mutex;

        struct ProbeZeroFallbackOps {
            ocr_angles: Mutex<Vec<i32>>,
        }
        impl PageFlowOps for ProbeZeroFallbackOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                // Moderate-confidence 90° initial rotation -> triggers `ori_needs_verify`.
                Ok(OrientationPrediction {
                    angle_deg: 270,
                    confidence: 0.72,
                    rotate_cw_to_upright: 90,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let (w, h) = rgb.dimensions();
                // Large `code` box triggers zero-table fallback on every orientation where it runs.
                Ok(PageLayoutResult {
                    regions: vec![LayoutRegion {
                        label: "code".to_owned(),
                        score: 0.85,
                        x1: 40.0,
                        y1: 40.0,
                        x2: (w - 40) as f32,
                        y2: (h - 40) as f32,
                    }],
                    tables: Vec::new(),
                    pictures: Vec::new(),
                    captions: Vec::new(),
                })
            }
            fn dispatch_selective_ocr(
                &self,
                work_page: &PageImage,
                _ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                self.ocr_angles
                    .lock()
                    .unwrap()
                    .push(work_page.rotation_angle);
                // Return 3 tokens (< 4 threshold) so zero-table fallback returns 0 tables cleanly.
                Ok(vec![
                    OcrToken::new("A", 100.0, 100.0, 140.0, 120.0),
                    OcrToken::new("B", 200.0, 100.0, 240.0, 120.0),
                    OcrToken::new("C", 300.0, 100.0, 340.0, 120.0),
                ])
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                _ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                // On the initial 90° pass, orientation probe suggests +90° (total 180°, so `probe_can_fallback == true`).
                if work_page.rotation_angle == 90 && orientation_probe.is_some() {
                    return Ok((Vec::new(), true, Some(90)));
                }
                Ok((Vec::new(), false, None))
            }
        }

        let ops = ProbeZeroFallbackOps {
            ocr_angles: Mutex::new(Vec::new()),
        };
        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
        let mut scratch = BorderedScratch::default();
        let out = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx,
            true,
            &mut scratch,
            &ops,
        )
        .unwrap();

        assert!(out.tables.is_empty());
        // Zero-table fallback must run once on 180° (inside `finish_after_probe_rotation`)
        // and once on 0° (`orig_page`), NEVER again on the superseded 90° `work_page`!
        assert_eq!(*ops.ocr_angles.lock().unwrap(), vec![180, 0]);
        // `orig_fallback` ran OCR on 0°, so final diagnostics + angle + debug image stay on 0°.
        assert_eq!(out.rotated_angle, None);
        assert_eq!(out.diagnostics.ocr_token_count, 3);
        assert!(out.diagnostics.zero_table_fallback);
        assert_eq!(
            out.diagnostics.layout_labels,
            BTreeMap::from([("code".to_owned(), 1usize)])
        );
    }

    #[test]
    fn score_orientation_pair_interleaved_shortcircuit_and_opposite_orient_guard() {
        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let crops_a = vec![
            RgbImage::from_pixel(120, 32, image::Rgb([10, 10, 10])),
            RgbImage::from_pixel(120, 32, image::Rgb([10, 10, 10])),
        ];
        let crops_b = vec![
            RgbImage::from_pixel(120, 32, image::Rgb([20, 20, 20])),
            RgbImage::from_pixel(120, 32, image::Rgb([20, 20, 20])),
        ];
        let is_b = |batch: &[RgbImage]| batch.first().is_some_and(|c| c.get_pixel(0, 0)[0] == 20);

        // (a) ["ar", "cyrillic"] stops after ["ARABIC", "ARABIC"] when `ar` scores 0.94 on crops_b
        //     and records probe_hint_script == Some("ar") WITHOUT locking AutoLangState.
        let auto_a = Arc::new(AutoLangState::new());
        let ctx_a = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_a)), None);
        let probed_a: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let (sa, sb) = score_orientation_pair_with_hooks(
            &crops_a,
            &crops_b,
            &ctx_a,
            &en_cfg,
            Some(&auto_a),
            true,
            false,
            || (vec!["ar".to_owned(), "cyrillic".to_owned()], vec![]),
            |lang_cfg, batch, _| {
                if lang_cfg.lang_rec == "EN" {
                    return Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.20,
                        };
                        batch.len()
                    ]);
                }
                probed_a.lock().unwrap().push(lang_cfg.lang_rec.clone());
                if lang_cfg.lang_rec == "ARABIC" && is_b(batch) {
                    return Ok(vec![
                        OcrRecLine {
                            text: "الإجمالي الكمية".to_owned(),
                            confidence: 0.94,
                        };
                        batch.len()
                    ]);
                }
                Ok(vec![
                    OcrRecLine {
                        text: "?".to_owned(),
                        confidence: 0.22,
                    };
                    batch.len()
                ])
            },
        )
        .unwrap();
        assert!(sb >= 0.93 && sb > sa + 0.50);
        assert_eq!(
            *probed_a.lock().unwrap(),
            vec!["ARABIC".to_owned(), "ARABIC".to_owned()]
        );
        assert_eq!(auto_a.probe_hint_script().as_deref(), Some("ar"));
        assert!(!auto_a.is_locked());

        // (b) Opposite-orientation guard: v6 (0.78, 0.20) + cyrillic (0.50, 0.80) has
        //     |0.78 - 0.80| = 0.02 < 0.18 -> MUST NOT prematurely short-circuit -> continues to
        //     `ar` (0.20, 0.97) -> returns (0.78, 0.97) and probe_hint_script == Some("ar").
        let auto_b = Arc::new(AutoLangState::new());
        let ctx_b = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&auto_b)), None);
        let probed_b: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let (sa2, sb2) = score_orientation_pair_with_hooks(
            &crops_a,
            &crops_b,
            &ctx_b,
            &en_cfg,
            Some(&auto_b),
            true,
            false,
            || (vec!["cyrillic".to_owned(), "ar".to_owned()], vec![]),
            |lang_cfg, batch, _| {
                if lang_cfg.lang_rec == "EN" {
                    let conf = if is_b(batch) { 0.20 } else { 0.78 };
                    return Ok(vec![
                        OcrRecLine {
                            text: "Revenue".to_owned(),
                            confidence: conf,
                        };
                        batch.len()
                    ]);
                }
                probed_b.lock().unwrap().push(lang_cfg.lang_rec.clone());
                if lang_cfg.lang_rec == "CYRILLIC" {
                    let conf = if is_b(batch) { 0.80 } else { 0.50 };
                    return Ok(vec![
                        OcrRecLine {
                            text: "Наименование Сумма".to_owned(),
                            confidence: conf,
                        };
                        batch.len()
                    ]);
                }
                if lang_cfg.lang_rec == "ARABIC" {
                    let conf = if is_b(batch) { 0.97 } else { 0.20 };
                    return Ok(vec![
                        OcrRecLine {
                            text: "الإجمالي الكمية".to_owned(),
                            confidence: conf,
                        };
                        batch.len()
                    ]);
                }
                Ok(vec![
                    OcrRecLine {
                        text: String::new(),
                        confidence: 0.0,
                    };
                    batch.len()
                ])
            },
        )
        .unwrap();
        assert!((sa2 - 0.78).abs() < 1e-3, "expected sa2=0.78, got {sa2}");
        assert!((sb2 - 0.97).abs() < 1e-3, "expected sb2=0.97, got {sb2}");
        assert_eq!(
            *probed_b.lock().unwrap(),
            vec![
                "CYRILLIC".to_owned(),
                "CYRILLIC".to_owned(),
                "ARABIC".to_owned(),
                "ARABIC".to_owned(),
            ]
        );
        assert_eq!(auto_b.probe_hint_script().as_deref(), Some("ar"));
        assert!(!auto_b.is_locked());
    }

    #[test]
    fn orig_page_verification_clones_auto_state_and_cannot_poison_rot_fallback() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();

        struct OrigVerifyOps {
            en_cfg: ResolvedOcrLanguage,
            he_cfg: ResolvedOcrLanguage,
            orig_wins: bool,
        }
        impl PageFlowOps for OrigVerifyOps {
            fn predict_orientation(
                &self,
                _rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<OrientationPrediction> {
                Ok(OrientationPrediction {
                    angle_deg: 90,
                    rotate_cw_to_upright: 270,
                    confidence: 0.92,
                })
            }
            fn detect_layout(
                &self,
                rgb: &RgbImage,
                _ctx: &PipelineContext<'_>,
            ) -> Result<PageLayoutResult> {
                let (w, h) = rgb.dimensions();
                // Large `code` box triggers zero-table fallback on whichever orientation reaches it.
                Ok(PageLayoutResult {
                    regions: vec![LayoutRegion {
                        label: "code".to_owned(),
                        score: 0.75,
                        x1: 40.0,
                        y1: 40.0,
                        x2: (w - 40) as f32,
                        y2: (h - 40) as f32,
                    }],
                    tables: Vec::new(),
                    pictures: Vec::new(),
                    captions: Vec::new(),
                })
            }
            fn dispatch_selective_ocr(
                &self,
                work_page: &PageImage,
                ctx: &PipelineContext<'_>,
                _grids: &[DetectedGrid],
                _detect_borderless: bool,
                _crop_box: Option<RoiRect>,
                _orientation_probe: Option<&mut Option<i32>>,
                _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
            ) -> Result<Vec<OcrToken>> {
                // rot_fallback runs on rotated 270° page -> must see clean unlocked auto state!
                assert_eq!(work_page.rotation_angle, 270);
                let auto = ctx.auto_state.as_ref().unwrap();
                assert!(!auto.is_locked());
                assert!(!auto.is_uncertain());
                auto.set_test_state(
                    Some(self.he_cfg.clone()),
                    Some("he".to_owned()),
                    true,
                    false,
                    0,
                );
                Ok(vec![
                    OcrToken::new("Item", 90.0, 140.0, 190.0, 170.0),
                    OcrToken::new("Price", 560.0, 140.0, 680.0, 170.0),
                    OcrToken::new("Coffee", 90.0, 200.0, 220.0, 230.0),
                    OcrToken::new("4.50", 575.0, 200.0, 680.0, 230.0),
                    OcrToken::new("Tea", 90.0, 260.0, 180.0, 290.0),
                    OcrToken::new("3.00", 575.0, 260.0, 680.0, 290.0),
                ])
            }
            fn extract_regions(
                &self,
                work_page: &PageImage,
                _work_gray: &GrayImage,
                ctx: &PipelineContext<'_>,
                _layout_res: &PageLayoutResult,
                _bordered_grids: &[DetectedGrid],
                _use_native_layer: bool,
                _allow_ocr: bool,
                _orientation_probe: Option<&mut Option<i32>>,
                _diag: &mut PageDiagnostics,
                _scratch: &mut BorderedScratch,
            ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                let auto = ctx.auto_state.as_ref().unwrap();
                if work_page.rotation_angle == 0 {
                    if self.orig_wins {
                        auto.set_test_state(
                            Some(self.en_cfg.clone()),
                            Some("en".to_owned()),
                            true,
                            false,
                            0,
                        );
                        let tbl = ExtractedTable::new(
                            1,
                            1,
                            vec![vec!["K".into(), "V".into()], vec!["a".into(), "1".into()]],
                        );
                        return Ok((vec![tbl], true, None));
                    }
                    // Mis-oriented 0° pass locks its cloned auto to "en" (uncertain=true) and returns [].
                    auto.set_test_state(
                        Some(self.en_cfg.clone()),
                        Some("en".to_owned()),
                        true,
                        true,
                        3,
                    );
                    return Ok((Vec::new(), true, None));
                }
                Ok((Vec::new(), false, None))
            }
        }

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let mut scratch = BorderedScratch::default();

        // Case 1: 0° verification returns [] while poisoning its clone -> 270° rot_fallback sees
        //         clean unlocked auto, locks "he" (!uncertain), and commits "he" to shared_auto.
        let shared_auto1 = Arc::new(AutoLangState::new());
        let ctx1 = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&shared_auto1)), None);
        let ops1 = OrigVerifyOps {
            en_cfg: en_cfg.clone(),
            he_cfg: he_cfg.clone(),
            orig_wins: false,
        };
        let out1 = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx1,
            false,
            &mut scratch,
            &ops1,
        )
        .unwrap();
        assert_eq!(out1.tables.len(), 1);
        assert_eq!(out1.rotated_angle, Some(270));
        assert!(shared_auto1.is_locked());
        assert_eq!(shared_auto1.detected_code().as_deref(), Some("he"));
        assert!(!shared_auto1.is_uncertain());

        // Case 2: Mirror check when 0° wins -> commits orig_auto ("en", !uncertain) to shared_auto.
        let shared_auto2 = Arc::new(AutoLangState::new());
        let ctx2 = make_cpu_ctx(&cfg, &acc_wrap, Some(Arc::clone(&shared_auto2)), None);
        let ops2 = OrigVerifyOps {
            en_cfg,
            he_cfg,
            orig_wins: true,
        };
        let out2 = process_page_with_ops(
            PageImage::new(1, 0, make_non_blank_rgb(600, 800), PageSourceMode::Image),
            &ctx2,
            false,
            &mut scratch,
            &ops2,
        )
        .unwrap();
        assert_eq!(out2.tables.len(), 1);
        assert_eq!(out2.rotated_angle, None);
        assert!(shared_auto2.is_locked());
        assert_eq!(shared_auto2.detected_code().as_deref(), Some("en"));
        assert!(!shared_auto2.is_uncertain());
    }

    #[test]
    fn category3_hybrid_zero_table_fallback_diagnostics_reset_and_upright_fallback() {
        let receipt_tokens = || {
            vec![
                OcrToken::new("Item", 90.0, 140.0, 190.0, 170.0),
                OcrToken::new("Price", 560.0, 140.0, 680.0, 170.0),
                OcrToken::new("Coffee", 90.0, 200.0, 220.0, 230.0),
                OcrToken::new("$4.50", 575.0, 200.0, 680.0, 230.0),
                OcrToken::new("Muffin", 90.0, 260.0, 220.0, 290.0),
                OcrToken::new("$3.25", 575.0, 260.0, 680.0, 290.0),
                OcrToken::new("Total", 90.0, 320.0, 200.0, 350.0),
                OcrToken::new("$7.75", 575.0, 320.0, 680.0, 350.0),
            ]
        };

        let make_hybrid_bates_page = || {
            let mut p = PageImage::new(1, 0, make_non_blank_rgb(800, 1000), PageSourceMode::Render);
            p.has_native_text = true;
            p.has_raster_scan = true;
            p.native_tokens = Some(vec![OcrToken::new("BATES-001", 620.0, 940.0, 770.0, 970.0)]);
            p
        };

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            layout: LayoutMode::Auto,
            borderless_tables: true,
            auto_rotate: true,
            deskew: false,
            workers: 1,
            ..Default::default()
        };
        let acc_wrap = cpu_acc_wrap();
        let ctx = make_cpu_ctx(&cfg, &acc_wrap, None, None);
        let mut scratch = BorderedScratch::default();

        // (a) Category 3 Bates-stamped receipt runs zero-table fallback (used_native==false, zero_table_fallback==true).
        {
            struct BatesReceiptOps {
                tokens: Vec<OcrToken>,
            }
            impl PageFlowOps for BatesReceiptOps {
                fn predict_orientation(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<OrientationPrediction> {
                    Ok(OrientationPrediction {
                        angle_deg: 0,
                        rotate_cw_to_upright: 0,
                        confidence: 0.96,
                    })
                }
                fn detect_layout(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<PageLayoutResult> {
                    Ok(PageLayoutResult {
                        regions: vec![LayoutRegion {
                            label: "code".to_owned(),
                            score: 0.72,
                            x1: 50.0,
                            y1: 100.0,
                            x2: 750.0,
                            y2: 880.0,
                        }],
                        tables: Vec::new(),
                        pictures: Vec::new(),
                        captions: Vec::new(),
                    })
                }
                fn dispatch_selective_ocr(
                    &self,
                    _work_page: &PageImage,
                    _ctx: &PipelineContext<'_>,
                    _grids: &[DetectedGrid],
                    _detect_borderless: bool,
                    _crop_box: Option<RoiRect>,
                    _orientation_probe: Option<&mut Option<i32>>,
                    _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
                ) -> Result<Vec<OcrToken>> {
                    Ok(self.tokens.clone())
                }
                fn extract_regions(
                    &self,
                    work_page: &PageImage,
                    work_gray: &GrayImage,
                    ctx: &PipelineContext<'_>,
                    layout_res: &PageLayoutResult,
                    bordered_grids: &[DetectedGrid],
                    use_native_layer: bool,
                    allow_ocr: bool,
                    orientation_probe: Option<&mut Option<i32>>,
                    diag: &mut PageDiagnostics,
                    scratch: &mut BorderedScratch,
                ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                    extract_layout_regions_and_grids_with_ops(
                        work_page,
                        work_gray,
                        ctx,
                        layout_res,
                        bordered_grids,
                        use_native_layer,
                        allow_ocr,
                        orientation_probe,
                        diag,
                        scratch,
                        &PageFlowOcrAdapter(self),
                    )
                }
            }
            let out_a = process_page_with_ops(
                make_hybrid_bates_page(),
                &ctx,
                false,
                &mut scratch,
                &BatesReceiptOps {
                    tokens: receipt_tokens(),
                },
            )
            .unwrap();
            assert!(!out_a.used_native);
            assert!(out_a.diagnostics.zero_table_fallback);
            assert_eq!(out_a.tables.len(), 1);
            assert_eq!(out_a.tables[0].rows.len(), 4);
        }

        // (b) Category 3 misrotated where 0° fallback recovers native table resets diagnostics
        //     (rotated_angle==None, used_native==true, ocr_invoked==false, ocr_token_count==0,
        //     layout_labels=={"text": 1}).
        {
            struct Cat3NativeResetOps;
            impl PageFlowOps for Cat3NativeResetOps {
                fn predict_orientation(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<OrientationPrediction> {
                    Ok(OrientationPrediction {
                        angle_deg: 90,
                        rotate_cw_to_upright: 270,
                        confidence: 0.92,
                    })
                }
                fn detect_layout(
                    &self,
                    rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<PageLayoutResult> {
                    let lbl = if rgb.dimensions() == (800, 1000) {
                        "text"
                    } else {
                        "section_header"
                    };
                    Ok(PageLayoutResult {
                        regions: vec![LayoutRegion {
                            label: lbl.to_owned(),
                            score: 0.88,
                            x1: 50.0,
                            y1: 50.0,
                            x2: 500.0,
                            y2: 200.0,
                        }],
                        tables: Vec::new(),
                        pictures: Vec::new(),
                        captions: Vec::new(),
                    })
                }
                fn extract_regions(
                    &self,
                    work_page: &PageImage,
                    _work_gray: &GrayImage,
                    _ctx: &PipelineContext<'_>,
                    _layout_res: &PageLayoutResult,
                    _bordered_grids: &[DetectedGrid],
                    _use_native_layer: bool,
                    _allow_ocr: bool,
                    _orientation_probe: Option<&mut Option<i32>>,
                    diag: &mut PageDiagnostics,
                    _scratch: &mut BorderedScratch,
                ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                    if work_page.rotation_angle != 0 {
                        // Discarded rotated pass ran OCR and emitted tokens.
                        diag.ocr_invoked = true;
                        diag.ocr_token_count = 15;
                        return Ok((Vec::new(), true, None));
                    }
                    // 0° recovery extracts natively without OCR.
                    let tbl = ExtractedTable::new(
                        1,
                        1,
                        vec![vec!["K".into(), "V".into()], vec!["a".into(), "1".into()]],
                    );
                    Ok((vec![tbl], false, None))
                }
            }
            let out_b = process_page_with_ops(
                make_hybrid_bates_page(),
                &ctx,
                false,
                &mut scratch,
                &Cat3NativeResetOps,
            )
            .unwrap();
            assert_eq!(out_b.rotated_angle, None);
            assert!(out_b.used_native);
            assert!(!out_b.diagnostics.ocr_invoked);
            assert_eq!(out_b.diagnostics.ocr_token_count, 0);
            assert_eq!(
                out_b.diagnostics.layout_labels,
                BTreeMap::from([("text".to_owned(), 1usize)])
            );
        }

        // (c) Category 3 misrotated where 0° OCR finds 0 tables clears stale rotated_angle == None.
        {
            struct Cat3ZeroBothOps;
            impl PageFlowOps for Cat3ZeroBothOps {
                fn predict_orientation(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<OrientationPrediction> {
                    Ok(OrientationPrediction {
                        angle_deg: 90,
                        rotate_cw_to_upright: 270,
                        confidence: 0.92,
                    })
                }
                fn detect_layout(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<PageLayoutResult> {
                    Ok(PageLayoutResult::default())
                }
                fn extract_regions(
                    &self,
                    _work_page: &PageImage,
                    _work_gray: &GrayImage,
                    _ctx: &PipelineContext<'_>,
                    _layout_res: &PageLayoutResult,
                    _bordered_grids: &[DetectedGrid],
                    _use_native_layer: bool,
                    _allow_ocr: bool,
                    _orientation_probe: Option<&mut Option<i32>>,
                    diag: &mut PageDiagnostics,
                    _scratch: &mut BorderedScratch,
                ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                    diag.ocr_invoked = true;
                    Ok((Vec::new(), true, None))
                }
            }
            let out_c = process_page_with_ops(
                make_hybrid_bates_page(),
                &ctx,
                false,
                &mut scratch,
                &Cat3ZeroBothOps,
            )
            .unwrap();
            assert!(out_c.tables.is_empty());
            assert_eq!(out_c.rotated_angle, None);
            assert!(out_c.diagnostics.ocr_invoked);
        }

        // (d) run_ocr_orientation_fallback_with_ops upright (doc_ori < 0.70, rot_cw == None)
        //     invokes zero-table fallback and recovers a 4-row 2-col receipt!
        {
            struct UprightFallbackOps {
                tokens: Vec<OcrToken>,
            }
            impl PageFlowOps for UprightFallbackOps {
                fn predict_orientation(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<OrientationPrediction> {
                    Ok(OrientationPrediction {
                        angle_deg: 0,
                        rotate_cw_to_upright: 0,
                        confidence: 0.41,
                    })
                }
                fn detect_layout(
                    &self,
                    _rgb: &RgbImage,
                    _ctx: &PipelineContext<'_>,
                ) -> Result<PageLayoutResult> {
                    Ok(PageLayoutResult {
                        regions: vec![LayoutRegion {
                            label: "code".to_owned(),
                            score: 0.70,
                            x1: 50.0,
                            y1: 100.0,
                            x2: 750.0,
                            y2: 880.0,
                        }],
                        tables: Vec::new(),
                        pictures: Vec::new(),
                        captions: Vec::new(),
                    })
                }
                fn dispatch_selective_ocr(
                    &self,
                    _work_page: &PageImage,
                    _ctx: &PipelineContext<'_>,
                    _grids: &[DetectedGrid],
                    _detect_borderless: bool,
                    crop_box: Option<RoiRect>,
                    _orientation_probe: Option<&mut Option<i32>>,
                    _cached_upgrade: &mut Option<(PageImage, f32, f32, f32, f32)>,
                ) -> Result<Vec<OcrToken>> {
                    // Full-page orientation probe (`crop_box == None`) finds 3 single-column
                    // non-tabular lines (rot_cw == None, 0 full-page tables); zero-table fallback
                    // then crops the `code` ROI (`crop_box.is_some()`) and recovers the receipt!
                    if crop_box.is_none() {
                        return Ok(vec![
                            OcrToken::new("STORE RECEIPT", 60.0, 40.0, 320.0, 70.0),
                            OcrToken::new("MAIN STREET", 60.0, 120.0, 320.0, 150.0),
                            OcrToken::new("THANK YOU", 60.0, 200.0, 320.0, 230.0),
                        ]);
                    }
                    Ok(self.tokens.clone())
                }
                fn extract_regions(
                    &self,
                    _work_page: &PageImage,
                    _work_gray: &GrayImage,
                    _ctx: &PipelineContext<'_>,
                    _layout_res: &PageLayoutResult,
                    _bordered_grids: &[DetectedGrid],
                    _use_native_layer: bool,
                    _allow_ocr: bool,
                    _orientation_probe: Option<&mut Option<i32>>,
                    _diag: &mut PageDiagnostics,
                    _scratch: &mut BorderedScratch,
                ) -> Result<(Vec<ExtractedTable>, bool, Option<i32>)> {
                    Ok((Vec::new(), false, None))
                }
            }
            let out_d = process_page_with_ops(
                PageImage::new(1, 0, make_non_blank_rgb(800, 1000), PageSourceMode::Image),
                &ctx,
                false,
                &mut scratch,
                &UprightFallbackOps {
                    tokens: receipt_tokens(),
                },
            )
            .unwrap();
            assert_eq!(out_d.rotated_angle, None);
            assert!(out_d.diagnostics.zero_table_fallback);
            assert_eq!(out_d.tables.len(), 1);
            assert_eq!(
                out_d.tables[0].rows,
                vec![
                    vec!["Item", "Price"],
                    vec!["Coffee", "$4.50"],
                    vec!["Muffin", "$3.25"],
                    vec!["Total", "$7.75"],
                ]
            );
        }
    }

    #[test]
    fn result_accumulator_multi_strip_unique_page_counts() {
        let cfg = ExtractionConfig::default();
        let mut acc = ResultAccumulator::new(&cfg, false, "multi_strip".to_owned());

        // 2 logical pages x 5 strips each; strip 0 of page 2 used native while strips 1..4 used OCR.
        for page_number in 1..=2usize {
            for image_index in 0..5usize {
                let used_native = page_number == 2 && image_index == 0;
                let tbl = ExtractedTable::new(
                    page_number,
                    1,
                    vec![
                        vec!["ColA".into(), "ColB".into()],
                        vec![format!("p{page_number}_s{image_index}"), "1".into()],
                    ],
                );
                acc.record_ordered(PageOutcome {
                    page_number,
                    image_index,
                    tables: vec![tbl],
                    used_native,
                    layout_used: true,
                    rotated_angle: None,
                    debug_image: None,
                    diagnostics: PageDiagnostics {
                        layout_labels: BTreeMap::from([("table".to_owned(), 1)]),
                        ocr_invoked: !used_native,
                        ocr_token_count: if used_native { 0 } else { 4 },
                        ..Default::default()
                    },
                })
                .unwrap();
            }
        }

        let native_only = acc
            .native_text_page_set
            .difference(&acc.ocr_page_set)
            .count();
        assert_eq!(acc.ocr_page_set.len(), 2);
        assert_eq!(native_only, 0);
        assert_eq!(acc.layout_page_set.len(), 2);
        assert_eq!(acc.ocr_invoked_page_set.len(), 2);
        assert_eq!(acc.raw_tables.len(), 10);
        let order: Vec<(usize, usize)> = acc
            .raw_tables
            .iter()
            .map(|t| (t.page_number, t.image_index))
            .collect();
        let expected: Vec<(usize, usize)> =
            (1..=2).flat_map(|p| (0..5).map(move |s| (p, s))).collect();
        assert_eq!(order, expected);
    }

    #[test]
    fn standalone_verification_gates_boundaries() {
        let mk_group = |slug: &str,
                        rows: Vec<Vec<String>>,
                        cell_confidences: Option<Vec<Vec<Option<f32>>>>|
         -> TableGroup {
            let num_cols = rows.first().map_or(0, Vec::len);
            let schema = crate::models::TableSchema {
                has_header: false,
                headers: (0..num_cols).map(|i| format!("c{i}")).collect(),
                normalized_headers: (0..num_cols).map(|i| format!("c{i}")).collect(),
                num_columns: num_cols,
                column_types: vec![crate::models::ColumnType::Text; num_cols],
                column_x_spans: None,
                title: None,
            };
            TableGroup {
                group_id: 1,
                slug: slug.to_owned(),
                schema,
                rows,
                sources: Vec::new(),
                cell_confidences,
            }
        };

        // 1. Mean confidence < 0.75 (4 cells @ 0.72) -> triggers low-confidence failure.
        {
            let g = mk_group(
                "low_mean",
                vec![vec!["a".into(), "b".into()], vec!["c".into(), "d".into()]],
                Some(vec![
                    vec![Some(0.72), Some(0.72)],
                    vec![Some(0.72), Some(0.72)],
                ]),
            );
            let mut warnings = Vec::new();
            let fails = collect_quality_warnings(&[], &[g], &mut warnings);
            assert_eq!(fails.len(), 1);
            assert!(fails[0].contains("low-confidence OCR cell"));
            assert_eq!(warnings, fails);
        }

        // 2. Tail gate: >= 15% of cells < 0.70 with low_70 >= 2 (2/10 = 20%, mean = 0.89 >= 0.75) -> triggers!
        {
            let rows = vec![vec!["x".into(), "y".into()]; 5];
            let mut confs = vec![vec![Some(0.95), Some(0.95)]; 5];
            confs[0][0] = Some(0.65);
            confs[1][0] = Some(0.65);
            let g = mk_group("tail_gate", rows, Some(confs));
            let mut warnings = Vec::new();
            let fails = collect_quality_warnings(&[], &[g], &mut warnings);
            assert_eq!(fails.len(), 1);
            assert!(fails[0].contains("low-confidence OCR cell"));
        }

        // 3. Sparse gate: 3/12 populated (25% < 45%, total_cells >= 8) with high conf -> triggers sparse failure.
        {
            let rows = vec![
                vec!["a".into(), "".into(), "".into()],
                vec!["b".into(), "".into(), "".into()],
                vec!["c".into(), "".into(), "".into()],
                vec!["".into(), "".into(), "".into()],
            ];
            let confs = vec![
                vec![Some(0.95), None, None],
                vec![Some(0.95), None, None],
                vec![Some(0.95), None, None],
                vec![None, None, None],
            ];
            let g = mk_group("sparse_tbl", rows, Some(confs));
            let mut warnings = Vec::new();
            let fails = collect_quality_warnings(&[], &[g], &mut warnings);
            assert_eq!(fails.len(), 1);
            assert!(fails[0].contains("sparsely populated (3/12 cells)"));
        }

        // 4. Boundary passes: confs.len() == 3 (< 4), total_cells == 6 (< 8), cell_confidences == None,
        //    and 4/8 == 50% (>= 45%) @ 0.80 -> ZERO failures.
        {
            let g_small_confs = mk_group(
                "small_confs",
                vec![vec!["a".into(), "b".into()], vec!["c".into(), "".into()]],
                Some(vec![vec![Some(0.40), Some(0.40)], vec![Some(0.40), None]]),
            );
            let g_small_total = mk_group(
                "small_total",
                vec![
                    vec!["a".into(), "".into()],
                    vec!["".into(), "".into()],
                    vec!["".into(), "".into()],
                ],
                Some(vec![
                    vec![Some(0.95), None],
                    vec![None, None],
                    vec![None, None],
                ]),
            );
            let g_native = mk_group(
                "native_sparse",
                vec![
                    vec!["a".into(), "".into()],
                    vec!["".into(), "".into()],
                    vec!["".into(), "".into()],
                    vec!["".into(), "".into()],
                ],
                None,
            );
            let g_half_ok = mk_group(
                "half_ok",
                vec![
                    vec!["a".into(), "b".into()],
                    vec!["c".into(), "d".into()],
                    vec!["".into(), "".into()],
                    vec!["".into(), "".into()],
                ],
                Some(vec![
                    vec![Some(0.80), Some(0.80)],
                    vec![Some(0.80), Some(0.80)],
                    vec![None, None],
                    vec![None, None],
                ]),
            );
            let mut warnings = Vec::new();
            let fails = collect_quality_warnings(
                &[],
                &[g_small_confs, g_small_total, g_native, g_half_ok],
                &mut warnings,
            );
            assert!(fails.is_empty(), "expected 0 failures, got {fails:?}");
            assert!(warnings.is_empty());
        }
    }
}
