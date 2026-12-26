//! Standalone Rust library (`pdf_table_extractor`) for local PDF and raster-image table extraction
//! into schema-matched CSVs.
//!
//! Published on crates.io as `pdf-to-csv-table-extractor` alongside the `pdf2csv-tables` CLI, this
//! crate compiles to a single native binary with constant-RAM page streaming and extracts tables
//! from digital PDFs, scanned PDFs, and raster images into CSV files, ZIP archives, Markdown, JSON,
//! and structured records — without Python, PyTorch, Java, Ghostscript, Poppler, Tesseract, or C++
//! OpenCV.
//!
//! Full CLI, Docker, and GPU guides live at the
//! [documentation site](https://vitali84.github.io/pdf-to-csv-table-extractor-rust/). For Python
//! workflows (`pandas` / `polars` DataFrames), see the sibling Python package on
//! [GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor) and
//! [PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/). A web frontend runs at
//! [tablecsv.com](https://tablecsv.com).
//!
//! # Quick Start
//!
//! ```no_run
//! use pdf_table_extractor::{
//!     DeviceMode, ExtractionConfig, FormulaGuardMode, InputSource, LayoutMode,
//!     NumberFormatMode, TextSourceMode, extract_tables,
//! };
//!
//! fn main() -> pdf_table_extractor::Result<()> {
//!     let config = ExtractionConfig {
//!         text_source: TextSourceMode::Auto,
//!         layout: LayoutMode::Auto,
//!         device: DeviceMode::Auto,
//!         ocr_lang: "auto".to_owned(),
//!         csv_delimiter: ',',
//!         normalize_numbers: NumberFormatMode::None,
//!         formula_guard: FormulaGuardMode::NonNumeric,
//!         ..ExtractionConfig::default()
//!     };
//!
//!     let result = extract_tables(InputSource::Path("report.pdf".into()), &config)?;
//!     for group in &result.groups {
//!         let _records = group.to_records();
//!         let _markdown = group.to_markdown();
//!     }
//!     // Passing `None` inherits CSV delimiter, number formatting, UTF-8 BOM, and
//!     // CWE-1236 `formula_guard` directly from `ExtractionConfig`.
//!     result.export_csvs("output", None)?;
//!     Ok(())
//! }
//! ```
//!
//! # Cargo Features
//!
//! - `cuda`, `migraphx`, `rocm` *(enabled by default)*: Dynamic ONNX Runtime GPU execution
//!   provider bindings for NVIDIA CUDA and AMD ROCm/MIGraphX.
//! - `coreml`, `directml` *(opt-in)*: Dynamic ONNX Runtime GPU execution provider bindings for
//!   Apple CoreML and Windows DirectML.
//! - Disable default features (`--no-default-features`) for a CPU-only build.
//!
//! # Caching and Offline Mode
//!
//! Native shared libraries (`libpdfium` and `libonnxruntime`), ONNX layout/orientation models, and
//! RapidOCR language packs download on demand over HTTPS with SHA-256 verification into
//! `<data_dir>/pdf-to-csv-table-extractor-rust/languages` (overridable via `PDF2CSV_LANG_DIR`). Set `PDF2CSV_OFFLINE=1`
//! to forbid network access at runtime.

pub mod cv_ops;
pub mod cv_tables;
pub mod debug_viz;
pub mod download;
pub mod error;
pub mod exporter;
pub mod hardware;
pub mod languages;
pub mod layout_onnx;
pub mod models;
pub mod ocr;
mod ort_session;
pub mod pdf_loader;
pub mod pipeline;
pub mod preprocess;
pub mod runtime;
pub mod schema;

pub use cv_tables::{
    DetectedGrid, MapTableOptions, build_roi_scoped_table_grid,
    build_roi_scoped_table_grid_with_options, compute_column_x_spans, detect_bordered_tables,
    detect_borderless_tables, filter_bordered_grids_by_layout, find_consensus_column_bands,
    has_suspicious_digital_bordered_grid, is_valid_roi_bordered_grid, map_tokens_to_table,
    map_tokens_to_table_with_diagnostics, map_tokens_to_table_with_options,
};
pub use debug_viz::{render_debug_overlay, render_debug_overlay_with_groups, save_debug_overlays};

pub use download::{download_verified_https_file, is_offline_mode, sha256_file};
pub use error::{CancelCheck, PdfToCsvError, Result};
pub use exporter::{
    CsvExportOptions, ExportResultReport, ExtractionManifest, QualitySummary,
    ReconciliationSummary, ResultExportOptions, build_manifest, compute_result_quality,
    export_result, export_result_zip, export_result_zip_bytes, normalize_european_number,
    render_group_csv_text, safe_export_stem, sanitize_csv_cell, write_group_csv,
};
pub use hardware::{
    COREML_EP, CPU_EP, CUDA_EP, DIRECTML_EP, HardwareReport, MIGRAPHX_EP, ROCM_EP,
    ResolvedAccelerator, compute_ort_intra_threads, detect_available_cpus, gpu_install_hints,
    probe_hardware, resolve_accelerator, resolve_accelerator_with_offline,
    resolve_accelerator_with_report,
};
pub use languages::{
    CustomLanguageOptions, LanguagePack, LanguageRegistry, LanguageSource, LanguageSpec,
    LanguageStatus, MAX_PACK_ZIP_FILES, MAX_PACK_ZIP_UNCOMPRESSED_BYTES, PinnedModelFile,
    RapidOcrRoute, RecPadMode, ResolvedOcrLanguage, add_custom_language,
    add_custom_language_with_options, canonical_detected_lang_code,
    canonical_detected_lang_code_with_hint, count_script_chars, count_script_chars_for,
    detect_non_v6_script_from_text, ensure_external_builtin_model, get_language_registry,
    get_languages_dir, install_language, install_language_pack_from_path,
    install_language_with_offline, is_auto_language, is_rtl_language,
    list_installed_auto_probe_candidates, list_languages, parse_language_spec, register_language,
    remove_language, resolve_ocr_language, resolve_ocr_language_by_name, unregister_language,
};
pub use layout_onnx::{
    DEFAULT_LAYOUT_BASE_URL, LAYOUT_LABELS, LayoutDetector, LayoutModelKey, LayoutModelSpec,
    LayoutModelStatus, LayoutRegion, LayoutVariant, ORI_CONFIDENCE_THRESHOLD,
    OrientationClassifier, OrientationPrediction, PageLayoutResult, clear_shared_layout_cache,
    ensure_layout_model, ensure_layout_model_with_offline, get_layout_dir, get_layout_status,
    get_shared_layout_detector, get_shared_layout_detector_for_workers,
    get_shared_layout_detector_with_strict, get_shared_orientation_classifier,
    get_shared_orientation_classifier_for_workers, install_layout_models,
    install_layout_models_with_offline, layout_model_spec, layout_model_url,
    layout_model_url_with_base, nms_same_class, postprocess_layout_outputs,
    postprocess_orientation_probs, preprocess_layout_rgb, preprocess_orientation_rgb,
    remove_layout_models, resolve_layout_model_key,
};
pub use models::{
    BoundingBox, ColumnType, DebugImageFormat, DeviceMode, ExtractedTable, ExtractionConfig,
    ExtractionResult, FormulaGuardMode, FullRgbLoader, LayoutMode, MatchReason, MergeMode,
    NumberFormatMode, OcrToken, PageImage, PageSourceMode, PdfMode, TableGroup, TableSchema,
    TableSourceRef, TextSourceMode, VALID_CSV_DELIMITERS, unique_column_names, write_bytes_atomic,
};
pub use ocr::{
    AutoLangOptions, AutoLangState, ClsConfig, ClsPrediction, DetConfig, LimitType, OcrDetQuad,
    OcrEngineOptions, OcrRecLine, RapidOcrEngine, ScoreMode, TextDetector, TextLineClassifier,
    TextRecognizer, assemble_ocr_tokens, clear_shared_ocr_cache, ctc_greedy_decode,
    ensure_det_model_with_offline, ensure_rec_model_with_offline, get_shared_ocr_engine,
    get_shared_ocr_engine_for_workers, get_shared_ocr_engine_with_options, is_uk_be_lang_spec,
    is_uk_be_ocr_context, reorder_rtl_visual_to_logical,
};
pub use pdf_loader::{
    InputSource, OpenedInputPages, PdfPreflightInfo, PdfiumGuard, SUPPORTED_IMAGE_EXTENSIONS,
    bind_pdfium, extract_native_pdf_tokens, inspect_pdf_preflight, is_image_file,
    is_pdf_page_pure_digital, list_images_in_dir, load_input_pages, open_input_pages,
    parse_page_ranges,
};
pub use pipeline::{
    extract_pdf_tables, extract_tables, extract_tables_with_cancel, extract_tables_with_options,
    extract_tables_with_progress, extract_tables_with_progress_and_stem,
};
pub use preprocess::{
    clean_cell_text, clean_cell_text_with_options, denoise_image, deskew_image,
    estimate_skew_angle, normalize_ocr_homoglyphs, normalize_ocr_homoglyphs_with_options,
    preprocess_page,
};
pub use runtime::{
    OrtRuntimeVariant, RuntimeKind, RuntimeStatus, active_ort_dylib_path, ensure_ort_library,
    ensure_pdfium_library, get_runtime_dir, get_runtime_status, init_ort_once, install_runtimes,
    remove_runtimes, resolve_languages_dir,
};
pub use schema::{
    CellConfidenceGrid, ColumnXSpan, HeaderAssessment, HorizontalMerge, IncrementalTableGrouper,
    NormalizedTableGrid, StrippedBannerResult, TableGroupMap, TableKey, classify_cell,
    column_x_iou, detect_header, flatten_stacked_headers, group_tables, headers_match,
    infer_column_types, make_table_slug, normalize_header_text, normalize_table_grid,
    relative_column_x_iou, score_header, strip_title_banner_rows,
};
