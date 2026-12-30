use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use comfy_table::{Cell, CellAlignment, Color, Table, presets::UTF8_FULL_CONDENSED};
use indicatif::{ProgressBar, ProgressStyle};
use pdf_table_extractor::download::is_offline_mode;
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::exporter::{ResultExportOptions, append_stem_suffix, safe_export_stem};
use pdf_table_extractor::extract_tables_with_progress_and_stem;
use pdf_table_extractor::hardware::{
    CPU_EP, CUDA_EP, MIGRAPHX_EP, ROCM_EP, gpu_install_hints, probe_hardware,
    resolve_accelerator_with_report,
};
use pdf_table_extractor::languages::{
    CustomLanguageOptions, LanguageSource, RecPadMode, add_custom_language_with_options,
    get_languages_dir, install_language, list_languages, remove_language_with_warnings,
};
use pdf_table_extractor::layout_onnx::{
    LayoutModelStatus, LayoutVariant, get_layout_dir, get_layout_status, install_layout_models,
    remove_layout_models, resolve_layout_model_key,
};
use pdf_table_extractor::models::{
    DebugImageFormat, DeviceMode, ExtractionConfig, FormulaGuardMode, LayoutMode, MergeMode,
    NumberFormatMode, PdfMode, TextSourceMode, VALID_CSV_DELIMITERS,
};
use pdf_table_extractor::pdf_loader::{InputSource, is_image_file};
use pdf_table_extractor::runtime::{
    OrtRuntimeVariant, RuntimeKind, RuntimeStatus, get_runtime_dir, get_runtime_status,
    install_runtimes, remove_runtimes,
};

const EXIT_SUCCESS: u8 = 0;
const EXIT_RUNTIME_ERROR: u8 = 1;
const EXIT_USAGE_ERROR: u8 = 2;
const EXIT_VERIFICATION_ERROR: u8 = 3;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPdfMode {
    Render,
    Embedded,
}

impl From<CliPdfMode> for PdfMode {
    fn from(value: CliPdfMode) -> Self {
        match value {
            CliPdfMode::Render => Self::Render,
            CliPdfMode::Embedded => Self::Embedded,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTextSource {
    Auto,
    Ocr,
    Native,
}

impl From<CliTextSource> for TextSourceMode {
    fn from(value: CliTextSource) -> Self {
        match value {
            CliTextSource::Auto => Self::Auto,
            CliTextSource::Ocr => Self::Ocr,
            CliTextSource::Native => Self::Native,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLayoutMode {
    Auto,
    Always,
}

impl From<CliLayoutMode> for LayoutMode {
    fn from(value: CliLayoutMode) -> Self {
        match value {
            CliLayoutMode::Auto => Self::Auto,
            CliLayoutMode::Always => Self::Always,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMergeMode {
    Schema,
    None,
    All,
}

impl From<CliMergeMode> for MergeMode {
    fn from(value: CliMergeMode) -> Self {
        match value {
            CliMergeMode::Schema => Self::Schema,
            CliMergeMode::None => Self::None,
            CliMergeMode::All => Self::All,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDeviceMode {
    Auto,
    Cpu,
    Cuda,
    Rocm,
    Coreml,
    Directml,
}

impl From<CliDeviceMode> for DeviceMode {
    fn from(value: CliDeviceMode) -> Self {
        match value {
            CliDeviceMode::Auto => Self::Auto,
            CliDeviceMode::Cpu => Self::Cpu,
            CliDeviceMode::Cuda => Self::Cuda,
            CliDeviceMode::Rocm => Self::Rocm,
            CliDeviceMode::Coreml => Self::CoreMl,
            CliDeviceMode::Directml => Self::DirectMl,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliNumberFormat {
    None,
    European,
}

impl From<CliNumberFormat> for NumberFormatMode {
    fn from(value: CliNumberFormat) -> Self {
        match value {
            CliNumberFormat::None => Self::None,
            CliNumberFormat::European => Self::European,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliFormulaGuard {
    None,
    #[value(name = "non_numeric", alias = "non-numeric")]
    NonNumeric,
    Strict,
}

impl From<CliFormulaGuard> for FormulaGuardMode {
    fn from(value: CliFormulaGuard) -> Self {
        match value {
            CliFormulaGuard::None => Self::None,
            CliFormulaGuard::NonNumeric => Self::NonNumeric,
            CliFormulaGuard::Strict => Self::Strict,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDebugFormat {
    Png,
    #[value(alias = "jpg")]
    Jpeg,
}

impl From<CliDebugFormat> for DebugImageFormat {
    fn from(value: CliDebugFormat) -> Self {
        match value {
            CliDebugFormat::Png => Self::Png,
            CliDebugFormat::Jpeg => Self::Jpeg,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRuntimeVariant {
    Cpu,
    Cuda,
    #[value(alias = "rocm")]
    Migraphx,
}

impl From<CliRuntimeVariant> for OrtRuntimeVariant {
    fn from(value: CliRuntimeVariant) -> Self {
        match value {
            CliRuntimeVariant::Cpu => Self::Cpu,
            CliRuntimeVariant::Cuda => Self::Cuda,
            CliRuntimeVariant::Migraphx => Self::Migraphx,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLayoutVariant {
    Auto,
    Cpu,
    Gpu,
    All,
}

impl From<CliLayoutVariant> for LayoutVariant {
    fn from(value: CliLayoutVariant) -> Self {
        match value {
            CliLayoutVariant::Auto => Self::Auto,
            CliLayoutVariant::Cpu => Self::Cpu,
            CliLayoutVariant::Gpu => Self::Gpu,
            CliLayoutVariant::All => Self::All,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliRecPadMode {
    Zero,
    White,
}

impl From<CliRecPadMode> for RecPadMode {
    fn from(value: CliRecPadMode) -> Self {
        match value {
            CliRecPadMode::Zero => Self::Zero,
            CliRecPadMode::White => Self::White,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "pdf2csv-tables",
    version,
    about = "Extract tables from PDFs or images into schema-matched CSV files.",
    arg_required_else_help = true
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Extract tables from PDFs, images, or folders of images into schema-matched CSVs.
    Extract(ExtractArgs),
    /// Inspect hardware capabilities, cached runtimes, layout models, and OCR language packs.
    Doctor(DoctorArgs),
    /// Inspect, install, or remove auto-cached native PDFium and ONNX Runtime shared libraries.
    Runtime(RuntimeArgs),
    /// Inspect, install, or remove visual layout and orientation ONNX models.
    Layout(LayoutArgs),
    /// List, install, add custom ONNX packs, or remove RapidOCR languages.
    Languages(LanguagesArgs),
}

#[derive(Args, Debug)]
struct ExtractArgs {
    /// One or more PDF files, image files (.png/.jpg/.tif/...), or folders of images.
    #[arg(required = true, value_name = "INPUT")]
    inputs: Vec<PathBuf>,

    /// Directory to write CSV files and manifest.
    #[arg(
        short = 'o',
        long = "output",
        alias = "output-dir",
        default_value = "output"
    )]
    output_dir: PathBuf,

    /// For PDFs: 'render' (default) or 'embedded'.
    #[arg(long, value_enum, default_value_t = CliPdfMode::Render)]
    pdf_mode: CliPdfMode,

    /// Fall back to page rendering if --pdf-mode=embedded finds no raster scan (default).
    #[arg(long, overrides_with = "no_fallback_render")]
    fallback_render: bool,

    /// Disable page-rendering fallback when --pdf-mode=embedded finds no raster scan.
    #[arg(long = "no-fallback-render", overrides_with = "fallback_render")]
    no_fallback_render: bool,

    /// Text extraction strategy: 'auto', 'ocr', or 'native'.
    #[arg(long, value_enum, default_value_t = CliTextSource::Auto)]
    text_source: CliTextSource,

    /// Visual page-element layout & orientation detection mode ('auto' or 'always').
    #[arg(long, env = "PDF2CSV_LAYOUT", value_enum, default_value_t = CliLayoutMode::Auto)]
    layout: CliLayoutMode,

    /// Parallel CPU page workers for multi-page documents (0 = auto, 1 = sequential).
    #[arg(
        long,
        short = 'j',
        env = "PDF2CSV_WORKERS",
        default_value_t = 0,
        value_parser = clap::value_parser!(u16).range(0..=64)
    )]
    workers: u16,

    /// Rendering resolution when --pdf-mode=render (72-600).
    #[arg(long, default_value_t = 250, value_parser = clap::value_parser!(u32).range(72..=600))]
    dpi: u32,

    /// 1-indexed page/image ranges, e.g. '1-3,5,8-10'.
    #[arg(long)]
    pages: Option<String>,

    /// Treat multiple image file arguments as separate documents instead of pages of one document.
    #[arg(long)]
    separate_images: bool,

    /// Table grouping strategy: 'schema' (default), 'none', or 'all'.
    #[arg(long, short = 'm', value_enum, default_value_t = CliMergeMode::Schema)]
    merge: CliMergeMode,

    /// Remove repeated header rows when merging multi-page tables (default).
    #[arg(long, overrides_with = "keep_repeated_headers")]
    deduplicate_headers: bool,

    /// Keep repeated header rows when merging multi-page tables.
    #[arg(long = "keep-repeated-headers", overrides_with = "deduplicate_headers")]
    keep_repeated_headers: bool,

    /// Minimum mean fuzzy similarity (0.0-1.0) to merge tables by header names.
    #[arg(long, default_value_t = 0.85)]
    header_similarity: f32,

    /// Hardware accelerator: 'auto', 'cpu', 'cuda', 'rocm', 'coreml', or 'directml'.
    #[arg(long, short = 'd', value_enum, default_value_t = CliDeviceMode::Auto)]
    device: CliDeviceMode,

    /// GPU device index when using CUDA, ROCm, or DirectML.
    #[arg(long, default_value_t = 0)]
    gpu_id: u32,

    /// Fail instead of falling back to CPU if the requested GPU is unavailable.
    #[arg(long)]
    strict_device: bool,

    /// Enable borderless whitespace-aligned table detection (default).
    #[arg(long, overrides_with = "no_borderless")]
    borderless: bool,

    /// Disable borderless whitespace-aligned table detection (extract bordered grids only).
    #[arg(long = "no-borderless", overrides_with = "borderless")]
    no_borderless: bool,

    /// Split tall unruled data bands inside bordered tables into individual rows (default).
    #[arg(long, overrides_with = "no_implicit_rows")]
    implicit_rows: bool,

    /// Disable splitting tall unruled bands inside bordered tables into implicit rows.
    #[arg(long = "no-implicit-rows", overrides_with = "implicit_rows")]
    no_implicit_rows: bool,

    /// Minimum OCR token confidence percentage (0-100, default 40).
    #[arg(long, default_value_t = 40, value_parser = clap::value_parser!(u32).range(0..=100))]
    min_confidence: u32,

    /// Automatically detect and correct 90/180/270-degree rotated scans before OCR (default).
    #[arg(long, overrides_with = "no_auto_rotate")]
    auto_rotate: bool,

    /// Disable automatic 90/180/270-degree orientation detection and rotation.
    #[arg(long = "no-auto-rotate", overrides_with = "auto_rotate")]
    no_auto_rotate: bool,

    /// Automatically straighten slightly tilted scans before extraction (default).
    #[arg(long, overrides_with = "no_deskew")]
    deskew: bool,

    /// Disable automatic small-angle deskewing before extraction.
    #[arg(long = "no-deskew", overrides_with = "deskew")]
    no_deskew: bool,

    /// Apply mild edge-preserving denoising.
    #[arg(long, overrides_with = "no_denoise")]
    denoise: bool,

    /// Disable edge-preserving denoising (default).
    #[arg(long = "no-denoise", overrides_with = "denoise")]
    no_denoise: bool,

    /// Maximum number of pages/images to process per input document.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    max_pages: Option<u64>,

    /// Downscale oversized raw raster images to this longest-side pixel cap (default 3200; 0 disables).
    #[arg(long, default_value_t = 3200)]
    max_image_dim: u32,

    /// OCR language code ('auto', 'en', 'de', 'ru', 'ja', 'ar', 'he', ...).
    #[arg(long, short = 'l', env = "PDF2CSV_LANG", default_value = "en")]
    lang: String,

    /// Optional language hint used to disambiguate scripts when --lang auto is set.
    #[arg(long)]
    lang_hint: Option<String>,

    /// Directory containing user-installed language packs, layout models, and runtimes.
    #[arg(long, env = "PDF2CSV_LANG_DIR", value_name = "LANG_DIR")]
    lang_dir: Option<String>,

    /// Password for encrypted PDFs.
    #[arg(long, conflicts_with = "password_file")]
    password: Option<String>,

    /// Path to a UTF-8 file containing the PDF password (trailing newline trimmed).
    #[arg(long, conflicts_with = "password")]
    password_file: Option<PathBuf>,

    /// Save headless annotated overlays showing detected tables and groups.
    #[arg(long)]
    debug_dir: Option<PathBuf>,

    /// Debug overlay image encoding ('png' or 'jpeg').
    #[arg(long, value_enum, default_value_t = CliDebugFormat::Png)]
    debug_format: CliDebugFormat,

    /// Optional maximum pixel width for saved debug overlay images.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    debug_max_width: Option<u32>,

    /// Maximum number of debug overlay pages written per document.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    max_debug_pages: Option<u64>,

    /// Also write a ZIP archive per input containing CSVs and manifest.
    #[arg(long = "zip")]
    zip_bundle: bool,

    /// Include UTF-8 BOM in CSV files for Excel compatibility.
    #[arg(long)]
    utf8_bom: bool,

    /// CSV field delimiter: ',', ';', 'tab' ('\t'), or '|'.
    #[arg(long, default_value = ",")]
    delimiter: String,

    /// Optional numeric formatting: 'none' (default) or 'european'.
    #[arg(long, value_enum, default_value_t = CliNumberFormat::None)]
    normalize_numbers: CliNumberFormat,

    /// Spreadsheet formula injection protection (CWE-1236): 'none', 'non_numeric', or 'strict'.
    #[arg(long = "sanitize-formulas", value_enum, default_value_t = CliFormulaGuard::None)]
    formula_guard: CliFormulaGuard,

    /// Write `<stem>_manifest.json` alongside CSVs (default).
    #[arg(long, overrides_with = "no_manifest")]
    manifest: bool,

    /// Skip writing `<stem>_manifest.json` alongside exported CSV files.
    #[arg(long = "no-manifest", overrides_with = "manifest")]
    no_manifest: bool,

    /// Fail with exit code 3 if OCR quality or geometry verification gates fire.
    #[arg(long)]
    strict: bool,

    /// Suppress progress bar and summary output on stdout.
    #[arg(long, short = 'q')]
    quiet: bool,

    /// Print extraction summary and records as JSON on stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct DoctorArgs {
    /// Directory containing cached language packs, layout models, and native runtimes.
    #[arg(long, env = "PDF2CSV_LANG_DIR", value_name = "LANG_DIR")]
    lang_dir: Option<String>,

    /// Emit diagnostic report as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct RuntimeArgs {
    /// Directory containing cached language packs, layout models, and native runtimes.
    #[arg(long)]
    lang_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<RuntimeCommand>,
}

#[derive(Subcommand, Debug)]
enum RuntimeCommand {
    /// Show cache, size, SHA-256 verification, and env-override status for PDFium and ORT.
    Status {
        #[arg(long)]
        lang_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Download and SHA-256 verify PDFium and ONNX Runtime shared libraries.
    Install {
        #[arg(long, value_enum, default_value_t = CliRuntimeVariant::Cpu)]
        variant: CliRuntimeVariant,
        #[arg(long)]
        lang_dir: Option<PathBuf>,
    },
    /// Remove cached PDFium and ONNX Runtime shared libraries.
    Remove {
        #[arg(long)]
        lang_dir: Option<PathBuf>,
    },
}

#[derive(Args, Debug)]
struct LayoutArgs {
    /// Directory containing cached language packs, layout models, and native runtimes.
    #[arg(long)]
    lang_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<LayoutCommand>,
}

#[derive(Subcommand, Debug)]
enum LayoutCommand {
    /// Show cache, size, path, and SHA-256 verification status for layout ONNX models.
    Status {
        #[arg(long)]
        lang_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Download and SHA-256 verify base visual layout & orientation ONNX models.
    Install {
        #[arg(long, value_enum, default_value_t = CliLayoutVariant::Auto)]
        variant: CliLayoutVariant,
        /// Re-download and re-verify cached layout ONNX models.
        #[arg(long)]
        force: bool,
        #[arg(long)]
        lang_dir: Option<PathBuf>,
    },
    /// Remove cached visual layout & orientation ONNX models.
    Remove {
        #[arg(long)]
        lang_dir: Option<PathBuf>,
    },
}

#[derive(Args, Debug)]
struct LanguagesArgs {
    /// Directory containing user-installed language packs and downloaded models.
    #[arg(long)]
    lang_dir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<LanguagesCommand>,
}

#[derive(Subcommand, Debug)]
enum LanguagesCommand {
    /// List all built-in and user-installed RapidOCR language packs.
    List {
        #[arg(long)]
        lang_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Download RapidOCR language models for offline use, or install a local pack dir/.zip.
    Install {
        /// Language code(s) to download (e.g. 'de', 'ru', 'ja') or path to a local pack dir/.zip.
        #[arg(required = true)]
        targets: Vec<String>,
        #[arg(long)]
        lang_dir: Option<PathBuf>,
        /// Skip downloading the shared PP-OCRv6 text detection model.
        #[arg(long)]
        no_base_models: bool,
    },
    /// Install a custom RapidOCR language pack (ONNX recognition model + optional dict).
    Add(LanguagesAddArgs),
    /// Remove an installed custom language pack or cached RapidOCR model.
    Remove {
        code: String,
        #[arg(long)]
        lang_dir: Option<PathBuf>,
    },
}

#[derive(Args, Debug)]
struct LanguagesAddArgs {
    /// Language code to register (e.g. 'hy', 'my_font', 'custom').
    code: String,
    /// Path to a custom RapidOCR/PaddleOCR ONNX recognition model.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Optional path to character dictionary (.txt).
    #[arg(long = "dict", alias = "keys")]
    keys: Option<PathBuf>,
    /// Optional path to a custom ONNX detection model.
    #[arg(long)]
    det_model: Option<PathBuf>,
    /// Human-readable language name.
    #[arg(long)]
    name: Option<String>,
    /// Comma-separated aliases (e.g. 'hye,armenian').
    #[arg(long, default_value = "")]
    aliases: String,
    /// Built-in RapidOCR LangRec name (e.g. 'LATIN').
    #[arg(long)]
    rapidocr_lang: Option<String>,
    /// Recognition line padding mode ('zero' or 'white').
    #[arg(long, value_enum, default_value_t = CliRecPadMode::Zero)]
    rec_pad_mode: CliRecPadMode,
    /// Mark language script as right-to-left.
    #[arg(long)]
    rtl: bool,
    /// Short description.
    #[arg(long)]
    description: Option<String>,
    /// Destination directory for installed language packs.
    #[arg(long)]
    lang_dir: Option<PathBuf>,
}

enum CliJobSource {
    Single(PathBuf),
    Multi(Vec<PathBuf>),
}

struct CliJob {
    label: String,
    source: CliJobSource,
}

/// Entry point returning the process [`ExitCode`] (`0`, `1`, `2`, or `3`).
pub fn run() -> ExitCode {
    let cli = Cli::parse();
    let code = match cli.command {
        Commands::Extract(args) => run_extract(args),
        Commands::Doctor(args) => run_doctor(args),
        Commands::Runtime(args) => run_runtime(args),
        Commands::Layout(args) => run_layout(args),
        Commands::Languages(args) => run_languages(args),
    };
    ExitCode::from(code)
}

fn clean_opt_path(path: Option<PathBuf>) -> Option<PathBuf> {
    path.filter(|p| !p.to_string_lossy().trim().is_empty())
}

fn clean_opt_lang_dir(raw: Option<String>) -> Option<PathBuf> {
    raw.filter(|s| !s.trim().is_empty()).map(PathBuf::from)
}

fn resolve_subcmd_lang_dir(
    sub_dir: Option<PathBuf>,
    parent_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    clean_opt_path(sub_dir)
        .or_else(|| clean_opt_path(parent_dir))
        .or_else(|| {
            ["PDF2CSV_LANG_DIR", "DOCRECAST_LANG_DIR"]
                .into_iter()
                .find_map(|var| {
                    std::env::var(var)
                        .ok()
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .map(PathBuf::from)
                })
        })
}

fn parse_cli_delimiter(raw: &str) -> Result<char, String> {
    let resolved = match raw {
        "," => Some(','),
        ";" => Some(';'),
        "\t" | "\\t" => Some('\t'),
        "|" => Some('|'),
        other => match other.trim().to_ascii_lowercase().as_str() {
            "comma" => Some(','),
            "semicolon" => Some(';'),
            "tab" | "\\t" => Some('\t'),
            "pipe" => Some('|'),
            _ => None,
        },
    };
    match resolved {
        Some(ch) if VALID_CSV_DELIMITERS.contains(&ch) => Ok(ch),
        _ => Err(format!(
            "Invalid --delimiter value {raw:?}. Expected one of: ',', ';', 'tab' ('\\t'), '|'."
        )),
    }
}

fn path_looks_like_pdf_cli(path: &Path) -> bool {
    if let Ok(mut file) = File::open(path) {
        let mut head = [0u8; 1024];
        if let Ok(n) = file.read(&mut head) {
            let slice = &head[..n];
            let trimmed = slice
                .iter()
                .position(|&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
                .map_or(&[][..], |idx| &slice[idx..]);
            if trimmed.starts_with(b"%PDF-") {
                return true;
            }
            let looks_img = slice.starts_with(b"\x89PNG\r\n\x1a\n")
                || slice.starts_with(b"\xff\xd8\xff")
                || slice.starts_with(b"BM")
                || slice.starts_with(b"II*\x00")
                || slice.starts_with(b"MM\x00*")
                || slice.starts_with(b"II+\x00")
                || slice.starts_with(b"MM\x00+")
                || (slice.len() >= 12 && &slice[..4] == b"RIFF" && &slice[8..12] == b"WEBP");
            if looks_img {
                return false;
            }
            if slice.windows(5).any(|w| w == b"%PDF-") {
                return true;
            }
        }
    }
    if is_image_file(path) {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
}

fn group_cli_inputs(inputs: Vec<PathBuf>, separate_images: bool) -> Vec<CliJob> {
    let mut jobs = Vec::new();
    let mut image_batch: Vec<PathBuf> = Vec::new();

    let flush_images = |batch: &mut Vec<PathBuf>, out: &mut Vec<CliJob>| {
        if batch.is_empty() {
            return;
        }
        if batch.len() == 1 {
            let p = batch.remove(0);
            let label = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "image".to_owned());
            out.push(CliJob {
                label,
                source: CliJobSource::Single(p),
            });
        } else {
            let first_stem = batch[0]
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "images".to_owned());
            let label = format!("{first_stem} (+{} images)", batch.len() - 1);
            let moved = std::mem::take(batch);
            out.push(CliJob {
                label,
                source: CliJobSource::Multi(moved),
            });
        }
    };

    for path in inputs {
        if path.is_dir() {
            flush_images(&mut image_batch, &mut jobs);
            let dir_name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .or_else(|| {
                    path.canonicalize()
                        .ok()
                        .and_then(|c| c.file_name().map(|n| n.to_string_lossy().into_owned()))
                })
                .unwrap_or_else(|| "output".to_owned());
            jobs.push(CliJob {
                label: format!("{dir_name}/"),
                source: CliJobSource::Single(path),
            });
        } else if path_looks_like_pdf_cli(&path) || separate_images {
            flush_images(&mut image_batch, &mut jobs);
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string_lossy().into_owned());
            jobs.push(CliJob {
                label: name,
                source: CliJobSource::Single(path),
            });
        } else {
            image_batch.push(path);
        }
    }

    flush_images(&mut image_batch, &mut jobs);
    jobs
}

fn job_base_stem(source: &CliJobSource) -> String {
    match source {
        CliJobSource::Single(p) => {
            if p.is_dir() {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .or_else(|| {
                        p.canonicalize()
                            .ok()
                            .and_then(|c| c.file_name().map(|n| n.to_string_lossy().into_owned()))
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "output".to_owned())
            } else {
                p.file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "output".to_owned())
            }
        }
        CliJobSource::Multi(paths) => paths
            .first()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "output".to_owned()),
    }
}

fn styled_table(headers: &[&str]) -> Table {
    let mut table = Table::new();
    table.load_style(UTF8_FULL_CONDENSED);
    if !headers.is_empty() {
        table.set_header(headers.iter().copied());
    }
    table
}

fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", (bytes as f64) / 1_000_000.0)
}

fn read_password_from_args(args: &ExtractArgs) -> Result<Option<String>, String> {
    if let Some(ref pw) = args.password {
        return Ok(Some(pw.clone()));
    }
    if let Some(ref pw_path) = args.password_file {
        let raw = fs::read_to_string(pw_path)
            .map_err(|err| format!("Failed to read password file {}: {err}", pw_path.display()))?;
        return Ok(Some(raw.trim_end_matches(&['\r', '\n'][..]).to_owned()));
    }
    Ok(None)
}

fn run_extract(args: ExtractArgs) -> u8 {
    let delimiter = match parse_cli_delimiter(&args.delimiter) {
        Ok(ch) => ch,
        Err(msg) => {
            eprintln!("Error: {msg}");
            return EXIT_USAGE_ERROR;
        }
    };

    let max_image_dimension = if args.max_image_dim == 0 {
        None
    } else if args.max_image_dim < 256 {
        eprintln!(
            "Error: Invalid --max-image-dim value {}. Must be 0 (disabled) or >= 256.",
            args.max_image_dim
        );
        return EXIT_USAGE_ERROR;
    } else {
        Some(args.max_image_dim)
    };

    if !args.header_similarity.is_finite() || !(0.0..=1.0).contains(&args.header_similarity) {
        eprintln!(
            "Error: Invalid --header-similarity value {}. Expected 0.0..=1.0.",
            args.header_similarity
        );
        return EXIT_USAGE_ERROR;
    }

    let password = match read_password_from_args(&args) {
        Ok(pw) => pw,
        Err(msg) => {
            eprintln!("Error: {msg}");
            return EXIT_RUNTIME_ERROR;
        }
    };

    let fallback_render = !args.no_fallback_render;
    let deduplicate_headers = !args.keep_repeated_headers;
    let borderless_tables = !args.no_borderless;
    let implicit_rows = !args.no_implicit_rows;
    let auto_rotate = !args.no_auto_rotate;
    let deskew = !args.no_deskew;
    let denoise = args.denoise;
    let write_manifest = !args.no_manifest;
    let utf8_bom = args.utf8_bom;
    let formula_guard: FormulaGuardMode = args.formula_guard.into();
    let normalize_numbers: NumberFormatMode = args.normalize_numbers.into();

    let jobs = group_cli_inputs(args.inputs, args.separate_images);
    let mut used_stems: HashSet<String> = HashSet::new();
    let mut json_jobs: Vec<serde_json::Value> = Vec::new();
    let show_human = !args.quiet && !args.json;
    let show_progress = show_human && std::io::stderr().is_terminal();

    for job in jobs {
        let base_stem = safe_export_stem(Some(&job_base_stem(&job.source)), Path::new("tables"));
        let mut export_stem = base_stem.clone();
        let mut suffix = 2usize;
        while used_stems.contains(&export_stem.to_lowercase()) {
            export_stem = append_stem_suffix(&base_stem, suffix);
            suffix += 1;
        }
        used_stems.insert(export_stem.to_lowercase());

        let cfg = ExtractionConfig {
            backend: "opencv".to_owned(),
            pdf_mode: args.pdf_mode.into(),
            fallback_render,
            text_source: args.text_source.into(),
            layout: args.layout.into(),
            dpi: args.dpi,
            pages: args.pages.clone(),
            password: password.clone(),
            auto_rotate,
            deskew,
            denoise,
            borderless_tables,
            implicit_rows,
            min_confidence: args.min_confidence,
            ocr_lang: args.lang.clone(),
            ocr_lang_hint: args.lang_hint.clone(),
            lang_dir: clean_opt_lang_dir(args.lang_dir.clone()),
            merge: args.merge.into(),
            deduplicate_headers,
            header_similarity: args.header_similarity,
            device: args.device.into(),
            gpu_id: args.gpu_id,
            strict_device: args.strict_device,
            workers: usize::from(args.workers),
            utf8_bom,
            formula_guard,
            csv_delimiter: delimiter,
            normalize_numbers,
            strict_verification: args.strict,
            max_pages: args.max_pages.map(|n| n as usize),
            max_image_dimension,
            debug_dir: args.debug_dir.clone(),
            max_debug_pages: args.max_debug_pages.map(|n| n as usize),
            debug_image_format: args.debug_format.into(),
            debug_max_width: args.debug_max_width,
            ..ExtractionConfig::default()
        };

        let pb = if show_progress {
            let bar = ProgressBar::new(1);
            let style = ProgressStyle::with_template(
                "{spinner:.blue} {msg} [{bar:28.cyan/blue}] {pos}/{len} ({elapsed})",
            )
            .unwrap_or_else(|_| ProgressStyle::default_bar());
            bar.set_style(style);
            bar.set_message(format!("Processing {}", job.label));
            Some(bar)
        } else {
            None
        };

        let input_src = match &job.source {
            CliJobSource::Single(p) => InputSource::Path(p.clone()),
            CliJobSource::Multi(list) => InputSource::Paths(list.clone()),
        };

        let job_label = job.label.clone();
        let pb_ref = pb.as_ref();
        let result = match extract_tables_with_progress_and_stem(
            input_src,
            &cfg,
            Some(&export_stem),
            |cur, tot, label| {
                if let Some(bar) = pb_ref {
                    bar.set_length(tot.max(1) as u64);
                    bar.set_position(cur.min(tot) as u64);
                    bar.set_message(format!("{job_label}: {label}"));
                }
            },
        ) {
            Ok(res) => {
                if let Some(bar) = pb_ref {
                    bar.finish_and_clear();
                }
                res
            }
            Err(PdfToCsvError::Verification { message, .. }) => {
                if let Some(bar) = pb_ref {
                    bar.finish_and_clear();
                }
                eprintln!("Verification failed for {job_label}: {message}");
                return EXIT_VERIFICATION_ERROR;
            }
            Err(err) => {
                if let Some(bar) = pb_ref {
                    bar.finish_and_clear();
                }
                eprintln!("Error processing {job_label}: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        };

        let export_opts = ResultExportOptions {
            utf8_bom,
            formula_guard,
            delimiter,
            normalize_numbers,
            include_manifest: write_manifest,
            stem_override: Some(export_stem.clone()),
        };

        let report = match result.export_csvs(&args.output_dir, Some(&export_opts)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("Error exporting {job_label}: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        };

        let zip_path = if args.zip_bundle {
            let zpath = args.output_dir.join(format!("{export_stem}_tables.zip"));
            if let Err(err) = result.export_zip(&zpath, Some(&export_opts)) {
                eprintln!("Error exporting ZIP for {job_label}: {err}");
                return EXIT_RUNTIME_ERROR;
            }
            if show_human {
                println!("ZIP bundle: {}", zpath.display());
            }
            Some(zpath)
        } else {
            None
        };

        if args.json {
            json_jobs.push(serde_json::json!({
                "input": job_label,
                "output_dir": report.output_dir,
                "csv_files": report.csv_files,
                "manifest_path": report.manifest_path,
                "zip_path": zip_path,
                "result": result.to_dict(),
            }));
            continue;
        }

        if show_human {
            for warning in &result.warnings {
                println!("Warning: {warning}");
            }

            let lang_tag = result
                .detected_ocr_lang
                .as_deref()
                .map(|l| format!(" | lang={l}"))
                .unwrap_or_default();
            let badge = format!(
                "[{} | {} | {}{lang_tag}]",
                result.backend, result.resolved_device, result.execution_provider
            );
            println!(
                "{job_label} — {} logical table(s) from {} raw detection(s) {badge}",
                result.groups.len(),
                result.raw_tables.len()
            );

            if result.groups.is_empty() {
                println!("No tables detected in {job_label}.");
            } else {
                let mut tbl =
                    styled_table(&["Group", "CSV File", "Columns / Schema", "Rows", "Pages"]);
                for (group, csv_path) in result.groups.iter().zip(report.csv_files.iter()) {
                    let cols_desc = if group.schema.has_header {
                        group.schema.headers.join(", ")
                    } else {
                        format!("({} headerless cols)", group.schema.num_columns)
                    };
                    let pages_str = group
                        .page_numbers()
                        .into_iter()
                        .map(|p| p.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    tbl.add_row(vec![
                        Cell::new(format!("G{}", group.group_id)).fg(Color::Cyan),
                        Cell::new(csv_path.display().to_string()).fg(Color::Green),
                        Cell::new(cols_desc),
                        Cell::new(group.rows.len().to_string()).set_alignment(CellAlignment::Right),
                        Cell::new(pages_str).set_alignment(CellAlignment::Right),
                    ]);
                }
                println!("{tbl}");
            }

            if let Some(ref manifest_path) = report.manifest_path {
                println!("Manifest: {}", manifest_path.display());
            }
            if !result.debug_images.is_empty()
                && let Some(ref dbg_dir) = args.debug_dir
            {
                println!(
                    "Debug overlays ({}): {}",
                    result.debug_images.len(),
                    dbg_dir.display()
                );
            }
        }
    }

    if args.json {
        match serde_json::to_string_pretty(&serde_json::json!({ "jobs": json_jobs })) {
            Ok(text) => println!("{text}"),
            Err(err) => {
                eprintln!("Error serializing JSON output: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        }
    }

    EXIT_SUCCESS
}

fn runtime_status_json(statuses: &[RuntimeStatus]) -> Vec<serde_json::Value> {
    statuses
        .iter()
        .map(|st| {
            serde_json::json!({
                "kind": st.kind.as_str(),
                "path": st.path,
                "installed": st.installed,
                "size_bytes": st.size_bytes,
                "sha256_ok": st.sha256_ok,
                "override_active": st.override_active,
            })
        })
        .collect()
}

fn build_runtime_table(statuses: &[RuntimeStatus]) -> Table {
    let mut tbl = styled_table(&["Runtime", "Status", "SHA-256", "Path"]);
    for st in statuses {
        let size_suffix = st
            .size_bytes
            .map(|b| format!(" ({})", format_mb(b)))
            .unwrap_or_default();
        let status_cell = if st.override_active {
            if st.installed {
                Cell::new(format!("override{size_suffix}")).fg(Color::Cyan)
            } else {
                Cell::new("override missing").fg(Color::Red)
            }
        } else if st.installed {
            Cell::new(format!("installed{size_suffix}")).fg(Color::Green)
        } else {
            Cell::new("on-demand").fg(Color::DarkGrey)
        };
        let sha_cell = if st.override_active {
            Cell::new("override").fg(Color::DarkGrey)
        } else {
            match st.sha256_ok {
                Some(true) => Cell::new("ok").fg(Color::Green),
                Some(false) => Cell::new("mismatch").fg(Color::Red),
                None => Cell::new("-").fg(Color::DarkGrey),
            }
        };
        let label = match st.kind {
            RuntimeKind::Pdfium => "pdfium",
            RuntimeKind::OnnxRuntime => "onnxruntime",
        };
        tbl.add_row(vec![
            Cell::new(label).fg(Color::Cyan),
            status_cell,
            sha_cell,
            Cell::new(st.path.display().to_string()),
        ]);
    }
    tbl
}

fn build_layout_table(statuses: &[LayoutModelStatus], active_provider: Option<&str>) -> Table {
    let mut headers = vec!["Model", "Filename", "Status", "SHA-256"];
    if active_provider.is_some() {
        headers.push("ONNX Provider");
    }
    headers.push("Path");

    let mut tbl = styled_table(&headers);
    for st in statuses {
        let display_name = match st.key.as_str() {
            "ori" => "doc_ori (ori)",
            "layout" => "egret_medium [CPU INT8] (layout)",
            "layout_fp32" => "egret_medium [GPU FP32] (layout_fp32)",
            other => other,
        };
        let size_suffix = st
            .size_bytes
            .map(|b| format!(" ({})", format_mb(b)))
            .unwrap_or_default();
        let status_cell = if st.override_active {
            if st.installed {
                Cell::new(format!("override{size_suffix}")).fg(Color::Cyan)
            } else {
                Cell::new("override missing").fg(Color::Red)
            }
        } else if st.installed {
            Cell::new(format!("installed{size_suffix}")).fg(Color::Green)
        } else {
            Cell::new("on-demand").fg(Color::DarkGrey)
        };
        let sha_cell = if st.override_active {
            Cell::new("override").fg(Color::DarkGrey)
        } else {
            match st.sha256_ok {
                Some(true) => Cell::new("ok").fg(Color::Green),
                Some(false) => Cell::new("mismatch").fg(Color::Red),
                None => Cell::new("-").fg(Color::DarkGrey),
            }
        };

        let mut row = vec![
            Cell::new(display_name).fg(Color::Cyan),
            Cell::new(&st.filename),
            status_cell,
            sha_cell,
        ];
        if let Some(active) = active_provider {
            let provider = if st.key == "ori" {
                CPU_EP
            } else if st.key == "layout_fp32" {
                if active != CPU_EP {
                    active
                } else {
                    "GPU EP (CUDA/ROCm/CoreML/DirectML)"
                }
            } else {
                CPU_EP
            };
            row.push(Cell::new(provider));
        }
        row.push(Cell::new(st.path.display().to_string()));
        tbl.add_row(row);
    }
    tbl
}

fn run_doctor(args: DoctorArgs) -> u8 {
    let clean_lang_dir = clean_opt_lang_dir(args.lang_dir);
    let lang_dir = clean_lang_dir.as_deref();
    let hw = probe_hardware(lang_dir);
    let acc = match resolve_accelerator_with_report(DeviceMode::Auto, 0, false, &hw) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Error probing accelerator: {err}");
            return EXIT_RUNTIME_ERROR;
        }
    };
    let runtime_statuses = get_runtime_status(lang_dir);
    let layout_statuses = get_layout_status(lang_dir);
    let lang_statuses = list_languages(lang_dir);
    let installed_langs: Vec<String> = lang_statuses
        .iter()
        .filter(|s| s.installed)
        .map(|s| s.code.clone())
        .collect();
    let installed_layout = layout_statuses.iter().filter(|s| s.installed).count();
    let installed_rt = runtime_statuses.iter().filter(|s| s.installed).count();

    if args.json {
        let payload = serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "offline_mode": is_offline_mode(),
            "languages_dir": get_languages_dir(lang_dir),
            "runtime_dir": get_runtime_dir(lang_dir),
            "layout_dir": get_layout_dir(lang_dir),
            "hardware": {
                "platform": hw.platform,
                "os": hw.os,
                "arch": hw.arch,
                "available_cpus": hw.available_cpus,
                "compiled_ep_features": hw.compiled_ep_features,
                "onnxruntime_installed": hw.onnxruntime_installed,
                "onnxruntime_version": hw.onnxruntime_version,
                "onnxruntime_providers": hw.onnxruntime_providers,
                "gpu_vendor": hw.gpu_vendor,
                "gpu_names": hw.gpu_names,
                "cuda_available": hw.cuda_available,
                "rocm_available": hw.rocm_available,
                "recommended_device": hw.recommended_device.as_str(),
                "resolved_layout_model": resolve_layout_model_key(Some(&acc)).as_str(),
                "layout_primary_provider": acc.onnx_primary_provider,
            },
            "runtimes": runtime_status_json(&runtime_statuses),
            "layout_models": layout_statuses,
            "installed_languages": installed_langs,
            "total_languages": lang_statuses.len(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(text) => {
                println!("{text}");
                return EXIT_SUCCESS;
            }
            Err(err) => {
                eprintln!("Error serializing JSON output: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        }
    }

    println!("Environment & Accelerator Diagnostics");
    let mut info = styled_table(&["Item", "Status"]);
    info.add_row(vec!["Package Version", env!("CARGO_PKG_VERSION")]);
    info.add_row(vec!["Platform", &hw.platform]);
    info.add_row(vec!["Available CPUs", &hw.available_cpus.to_string()]);
    info.add_row(vec![
        "Compiled EP Features",
        &if hw.compiled_ep_features.is_empty() {
            "none".to_owned()
        } else {
            hw.compiled_ep_features.join(", ")
        },
    ]);
    info.add_row(vec!["Recommended --device", hw.recommended_device.as_str()]);
    info.add_row(vec!["Detected GPU Vendor", &hw.gpu_vendor]);
    let gpu_summary = if !hw.gpu_names.is_empty() {
        hw.gpu_names.join(", ")
    } else if hw.onnxruntime_providers.iter().any(|p| p == CUDA_EP) {
        "NVIDIA CUDA detected via ONNX Runtime".to_owned()
    } else if hw
        .onnxruntime_providers
        .iter()
        .any(|p| p == MIGRAPHX_EP || p == ROCM_EP)
    {
        "AMD ROCm detected via ONNX Runtime".to_owned()
    } else {
        "None detected".to_owned()
    };
    info.add_row(vec!["Detected GPUs", &gpu_summary]);
    let ort_summary = if hw.onnxruntime_installed {
        format!(
            "{} — providers: {}",
            hw.onnxruntime_version.as_deref().unwrap_or("loaded"),
            hw.onnxruntime_providers.join(", ")
        )
    } else {
        "Not installed (auto-downloads on first use or via `pdf2csv-tables runtime install`)"
            .to_owned()
    };
    info.add_row(vec!["ONNX Runtime", &ort_summary]);
    info.add_row(vec!["OCR Engine", "pure-Rust CV + rapidocr (built-in)"]);
    info.add_row(vec![
        "Offline Mode (PDF2CSV_OFFLINE)",
        if is_offline_mode() {
            "enabled"
        } else {
            "disabled"
        },
    ]);
    info.add_row(vec![
        "Languages Directory",
        &format!(
            "{} ({}/{} pack(s) cached/installed)",
            get_languages_dir(lang_dir).display(),
            installed_langs.len(),
            lang_statuses.len()
        ),
    ]);
    info.add_row(vec![
        "Runtime Directory",
        &format!(
            "{} ({}/{} library(s) cached)",
            get_runtime_dir(lang_dir).display(),
            installed_rt,
            runtime_statuses.len()
        ),
    ]);
    info.add_row(vec![
        "Layout Directory",
        &format!(
            "{} ({}/{} model(s) cached/installed)",
            get_layout_dir(lang_dir).display(),
            installed_layout,
            layout_statuses.len()
        ),
    ]);
    let active_layout_key = resolve_layout_model_key(Some(&acc));
    info.add_row(vec![
        "Layout ONNX Provider",
        &format!(
            "layout={} ({}), ori={CPU_EP}",
            acc.onnx_primary_provider, active_layout_key
        ),
    ]);
    println!("{info}\n");

    println!("Runtime Binaries");
    println!("{}\n", build_runtime_table(&runtime_statuses));

    println!("Layout Models");
    println!(
        "{}\n",
        build_layout_table(&layout_statuses, Some(&acc.onnx_primary_provider))
    );

    if installed_langs.is_empty() {
        println!("Installed OCR Languages: none cached (built-in packs download on demand)");
    } else {
        println!(
            "Installed OCR Languages ({}): {}",
            installed_langs.len(),
            installed_langs.join(", ")
        );
    }

    if acc.resolved_device == DeviceMode::Cpu {
        let hints = gpu_install_hints();
        println!("\nGPU Acceleration Hints:");
        println!("{}\n\n{}", hints["cuda"], hints["rocm"]);
    }

    EXIT_SUCCESS
}

fn render_runtime_status(lang_dir: Option<&Path>, json: bool) -> u8 {
    let statuses = get_runtime_status(lang_dir);
    if json {
        match serde_json::to_string_pretty(&serde_json::json!({
            "runtime_dir": get_runtime_dir(lang_dir),
            "runtimes": runtime_status_json(&statuses),
        })) {
            Ok(text) => {
                println!("{text}");
                return EXIT_SUCCESS;
            }
            Err(err) => {
                eprintln!("Error serializing JSON output: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        }
    }
    println!("Native Runtimes (PDFium & ONNX Runtime)");
    println!("{}", build_runtime_table(&statuses));
    println!("Runtime directory: {}", get_runtime_dir(lang_dir).display());
    println!(
        "Manage runtimes: `pdf2csv-tables runtime status`, `pdf2csv-tables runtime install [--variant cpu|cuda|migraphx]`, `pdf2csv-tables runtime remove`."
    );
    EXIT_SUCCESS
}

fn run_runtime(args: RuntimeArgs) -> u8 {
    let parent_dir = args.lang_dir;
    match args.command {
        None => render_runtime_status(resolve_subcmd_lang_dir(None, parent_dir).as_deref(), false),
        Some(RuntimeCommand::Status { lang_dir, json }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            render_runtime_status(eff.as_deref(), json)
        }
        Some(RuntimeCommand::Install { variant, lang_dir }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            let ort_variant: OrtRuntimeVariant = variant.into();
            match install_runtimes(eff.as_deref(), ort_variant) {
                Ok(paths) => {
                    println!(
                        "Installed {} runtime library(s) -> {}",
                        paths.len(),
                        get_runtime_dir(eff.as_deref()).display()
                    );
                    for p in paths {
                        println!("  - {}", p.display());
                    }
                    EXIT_SUCCESS
                }
                Err(err) => {
                    eprintln!("Failed to install runtimes ({ort_variant}): {err}");
                    EXIT_RUNTIME_ERROR
                }
            }
        }
        Some(RuntimeCommand::Remove { lang_dir }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            let dir = get_runtime_dir(eff.as_deref());
            match remove_runtimes(eff.as_deref()) {
                Ok(removed) if removed.is_empty() => {
                    println!("No cached runtime binaries found in {}.", dir.display());
                    EXIT_SUCCESS
                }
                Ok(removed) => {
                    println!(
                        "Removed {} cached runtime file(s) from {}.",
                        removed.len(),
                        dir.display()
                    );
                    EXIT_SUCCESS
                }
                Err(err) => {
                    eprintln!("Failed to remove runtime binaries: {err}");
                    EXIT_RUNTIME_ERROR
                }
            }
        }
    }
}

fn render_layout_status(lang_dir: Option<&Path>, json: bool) -> u8 {
    let statuses = get_layout_status(lang_dir);
    if json {
        match serde_json::to_string_pretty(&serde_json::json!({
            "layout_dir": get_layout_dir(lang_dir),
            "models": statuses,
        })) {
            Ok(text) => {
                println!("{text}");
                return EXIT_SUCCESS;
            }
            Err(err) => {
                eprintln!("Error serializing JSON output: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        }
    }
    println!("Visual Layout & Orientation ONNX Models (--layout / PDF2CSV_LAYOUT)");
    println!("{}", build_layout_table(&statuses, None));
    println!(
        "Layout model directory (PDF2CSV_LANG_DIR): {}",
        get_layout_dir(lang_dir).display()
    );
    println!(
        "Manage layout models: `pdf2csv-tables layout status`, `pdf2csv-tables layout install`, `pdf2csv-tables layout remove`."
    );
    EXIT_SUCCESS
}

fn run_layout(args: LayoutArgs) -> u8 {
    let parent_dir = args.lang_dir;
    match args.command {
        None => render_layout_status(resolve_subcmd_lang_dir(None, parent_dir).as_deref(), false),
        Some(LayoutCommand::Status { lang_dir, json }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            render_layout_status(eff.as_deref(), json)
        }
        Some(LayoutCommand::Install {
            variant,
            force,
            lang_dir,
        }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            let dest_dir = get_layout_dir(eff.as_deref());
            match install_layout_models(eff.as_deref(), force, variant.into()) {
                Ok(paths) => {
                    println!(
                        "Installed {} layout model(s) -> {}",
                        paths.len(),
                        dest_dir.display()
                    );
                    for p in paths {
                        println!("  - {}", p.display());
                    }
                    EXIT_SUCCESS
                }
                Err(err) => {
                    eprintln!("Failed to install layout models: {err}");
                    EXIT_RUNTIME_ERROR
                }
            }
        }
        Some(LayoutCommand::Remove { lang_dir }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            let dest_dir = get_layout_dir(eff.as_deref());
            match remove_layout_models(eff.as_deref()) {
                Ok(true) => {
                    println!("Removed cached layout models from {}.", dest_dir.display());
                    EXIT_SUCCESS
                }
                Ok(false) => {
                    println!("No cached layout models found in {}.", dest_dir.display());
                    EXIT_SUCCESS
                }
                Err(err) => {
                    eprintln!("Failed to remove layout models: {err}");
                    EXIT_RUNTIME_ERROR
                }
            }
        }
    }
}

fn source_label(src: LanguageSource) -> &'static str {
    match src {
        LanguageSource::Builtin => "builtin",
        LanguageSource::Installed => "installed",
        LanguageSource::Registered => "registered",
    }
}

fn render_languages_list(lang_dir: Option<&Path>, json: bool) -> u8 {
    let statuses = list_languages(lang_dir);
    if json {
        let items: Vec<serde_json::Value> = statuses
            .iter()
            .map(|st| {
                serde_json::json!({
                    "code": st.code,
                    "name": st.name,
                    "source": source_label(st.source),
                    "aliases": st.aliases,
                    "rapidocr_target": st.rapidocr_target,
                    "installed": st.installed,
                    "model_file": st.model_file,
                    "size_bytes": st.size_bytes,
                    "rtl": st.rtl,
                    "description": st.description,
                })
            })
            .collect();
        match serde_json::to_string_pretty(&serde_json::json!({
            "languages_dir": get_languages_dir(lang_dir),
            "languages": items,
        })) {
            Ok(text) => {
                println!("{text}");
                return EXIT_SUCCESS;
            }
            Err(err) => {
                eprintln!("Error serializing JSON output: {err}");
                return EXIT_RUNTIME_ERROR;
            }
        }
    }

    println!("RapidOCR Language Packs (--lang / PDF2CSV_LANG)");
    let mut tbl = styled_table(&["Code", "Name", "Source", "RapidOCR Model", "Status"]);
    for st in &statuses {
        let alias_suffix = if st.aliases.is_empty() {
            String::new()
        } else {
            let preview: Vec<&str> = st.aliases.iter().take(3).map(String::as_str).collect();
            format!(" ({})", preview.join(", "))
        };
        let size_suffix = if st.size_bytes > 0 {
            format!(" ({})", format_mb(st.size_bytes))
        } else {
            String::new()
        };
        let status_cell = if st.installed {
            Cell::new(format!("installed{size_suffix}")).fg(Color::Green)
        } else {
            Cell::new("on-demand").fg(Color::DarkGrey)
        };
        tbl.add_row(vec![
            Cell::new(&st.code).fg(Color::Cyan),
            Cell::new(format!("{}{alias_suffix}", st.name)),
            Cell::new(source_label(st.source)).fg(Color::DarkGrey),
            Cell::new(&st.rapidocr_target).fg(Color::Green),
            status_cell,
        ]);
    }
    println!("{tbl}");
    println!(
        "Language pack directory (PDF2CSV_LANG_DIR): {}",
        get_languages_dir(lang_dir).display()
    );
    println!(
        "Manage languages: `pdf2csv-tables languages install <lang|pack.zip>`, `languages add <code> --model <rec.onnx> [--dict <keys.txt>]`, `languages remove <code>`."
    );
    EXIT_SUCCESS
}

fn run_languages(args: LanguagesArgs) -> u8 {
    let parent_dir = args.lang_dir;
    match args.command {
        None => render_languages_list(resolve_subcmd_lang_dir(None, parent_dir).as_deref(), false),
        Some(LanguagesCommand::List { lang_dir, json }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            render_languages_list(eff.as_deref(), json)
        }
        Some(LanguagesCommand::Install {
            targets,
            lang_dir,
            no_base_models,
        }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            let dest_dir = get_languages_dir(eff.as_deref());
            let include_base = !no_base_models;
            for target in &targets {
                match install_language(target, eff.as_deref(), include_base) {
                    Ok(paths) => {
                        println!(
                            "Installed {target:?} ({} item(s)) -> {}",
                            paths.len(),
                            dest_dir.display()
                        );
                    }
                    Err(err) => {
                        eprintln!("Failed to install language {target:?}: {err}");
                        return EXIT_RUNTIME_ERROR;
                    }
                }
            }
            EXIT_SUCCESS
        }
        Some(LanguagesCommand::Add(add_args)) => {
            let eff = resolve_subcmd_lang_dir(add_args.lang_dir, parent_dir);
            let aliases_owned: Vec<String> = add_args
                .aliases
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            let alias_refs: Vec<&str> = aliases_owned.iter().map(String::as_str).collect();
            let opts = CustomLanguageOptions {
                name: add_args.name.as_deref(),
                aliases: &alias_refs,
                model_path: add_args.model.as_deref(),
                keys_path: add_args.keys.as_deref(),
                det_model_path: add_args.det_model.as_deref(),
                rapidocr_lang: add_args.rapidocr_lang.as_deref(),
                rec_pad_mode: add_args.rec_pad_mode.into(),
                rtl: add_args.rtl,
                description: add_args.description.as_deref(),
                lang_dir: eff.as_deref(),
                ..Default::default()
            };
            match add_custom_language_with_options(&add_args.code, opts) {
                Ok(pack) => {
                    let loc = pack
                        .pack_dir
                        .as_deref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    println!("Added language pack {:?} -> {loc}", pack.code);
                    EXIT_SUCCESS
                }
                Err(err) => {
                    eprintln!("Failed to add language {:?}: {err}", add_args.code);
                    EXIT_RUNTIME_ERROR
                }
            }
        }
        Some(LanguagesCommand::Remove { code, lang_dir }) => {
            let eff = resolve_subcmd_lang_dir(lang_dir, parent_dir);
            match remove_language_with_warnings(&code, eff.as_deref()) {
                Ok((true, warnings)) => {
                    for w in warnings {
                        println!("Warning: {w}");
                    }
                    println!("Removed language {code:?}.");
                    EXIT_SUCCESS
                }
                Ok((false, _)) => {
                    eprintln!("No installed pack or cached model found for {code:?}.");
                    EXIT_RUNTIME_ERROR
                }
                Err(err) => {
                    eprintln!("Failed to remove language {code:?}: {err}");
                    EXIT_RUNTIME_ERROR
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delimiter_aliases_parse_and_reject_invalid() {
        assert_eq!(parse_cli_delimiter(","), Ok(','));
        assert_eq!(parse_cli_delimiter("comma"), Ok(','));
        assert_eq!(parse_cli_delimiter(";"), Ok(';'));
        assert_eq!(parse_cli_delimiter("semicolon"), Ok(';'));
        assert_eq!(parse_cli_delimiter("tab"), Ok('\t'));
        assert_eq!(parse_cli_delimiter("\\t"), Ok('\t'));
        assert_eq!(parse_cli_delimiter("\t"), Ok('\t'));
        assert_eq!(parse_cli_delimiter("|"), Ok('|'));
        assert_eq!(parse_cli_delimiter("pipe"), Ok('|'));
        assert!(parse_cli_delimiter("colon").is_err());
    }

    #[test]
    fn boolean_flag_override_pairs_respect_last_flag_and_defaults() {
        let def = Cli::try_parse_from(["pdf2csv-tables", "extract", "a.pdf"]).unwrap();
        let Commands::Extract(e0) = def.command else {
            panic!("expected extract");
        };
        assert!(!e0.no_fallback_render);
        assert!(!e0.keep_repeated_headers);
        assert!(!e0.no_borderless);
        assert!(!e0.no_implicit_rows);
        assert!(!e0.no_auto_rotate);
        assert!(!e0.no_deskew);
        assert!(!e0.denoise);
        assert!(!e0.no_manifest);

        let flip = Cli::try_parse_from([
            "pdf2csv-tables",
            "extract",
            "a.pdf",
            "--no-borderless",
            "--borderless",
            "--denoise",
            "--no-denoise",
            "--keep-repeated-headers",
            "--deduplicate-headers",
        ])
        .unwrap();
        let Commands::Extract(e1) = flip.command else {
            panic!("expected extract");
        };
        assert!(!e1.no_borderless);
        assert!(!e1.denoise);
        assert!(!e1.keep_repeated_headers);
    }

    #[test]
    fn input_grouping_merges_adjacent_images_and_splits_dirs_and_pdfs() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("scans_v1.2");
        fs::create_dir_all(&dir).unwrap();
        let pdf = tmp.path().join("a.pdf");
        fs::write(&pdf, b"%PDF-1.4\n%%EOF\n").unwrap();
        let i1 = tmp.path().join("p1.png");
        let i2 = tmp.path().join("p2.png");
        fs::write(&i1, b"png1").unwrap();
        fs::write(&i2, b"png2").unwrap();

        let grouped = group_cli_inputs(
            vec![i1.clone(), i2.clone(), pdf.clone(), dir.clone()],
            false,
        );
        assert_eq!(grouped.len(), 3);
        assert_eq!(grouped[0].label, "p1 (+1 images)");
        assert_eq!(grouped[1].label, "a.pdf");
        assert_eq!(grouped[2].label, "scans_v1.2/");
        assert_eq!(job_base_stem(&grouped[2].source), "scans_v1.2");

        let separated = group_cli_inputs(vec![i1, i2], true);
        assert_eq!(separated.len(), 2);
    }
}
