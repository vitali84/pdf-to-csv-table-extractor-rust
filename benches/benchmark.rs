//! Reproducible standalone Rust benchmark suite for `pdf-to-csv-table-extractor`.
//!
//! Measures:
//!   1. Warm steady-state end-to-end extraction across all sample PDFs (digital & scanned).
//!   2. Multi-worker scaling (`workers = 1, 2, 4, auto`) on the 16-page `warn_report.pdf`.
//!   3. DPI vs. speed and row-count tradeoff (`150 / 200 / 250` DPI).
//!   4. Cold-start (uncached ONNX/layout sessions) vs. warm steady-state latency.
//!
//! Usage:
//!     cargo bench --bench benchmark -- --text-source auto
//!     cargo bench --bench benchmark -- --text-source ocr --workers 0 --json benchmarks/results.json
//!     cargo bench --bench benchmark -- --text-source auto --markdown

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use comfy_table::{Cell, CellAlignment, Table, presets::UTF8_FULL_CONDENSED};
use pdf_table_extractor::{
    DeviceMode, ExtractionConfig, InputSource, LayoutMode, PdfMode, TextSourceMode,
    clear_shared_layout_cache, clear_shared_ocr_cache, detect_available_cpus, extract_tables,
    resolve_accelerator, write_bytes_atomic,
};
use serde::Serialize;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BenchDevice {
    Auto,
    Cpu,
    Cuda,
    Rocm,
    Coreml,
    Directml,
}

impl From<BenchDevice> for DeviceMode {
    fn from(value: BenchDevice) -> Self {
        match value {
            BenchDevice::Auto => Self::Auto,
            BenchDevice::Cpu => Self::Cpu,
            BenchDevice::Cuda => Self::Cuda,
            BenchDevice::Rocm => Self::Rocm,
            BenchDevice::Coreml => Self::CoreMl,
            BenchDevice::Directml => Self::DirectMl,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BenchTextSource {
    Auto,
    Ocr,
    Native,
}

impl From<BenchTextSource> for TextSourceMode {
    fn from(value: BenchTextSource) -> Self {
        match value {
            BenchTextSource::Auto => Self::Auto,
            BenchTextSource::Ocr => Self::Ocr,
            BenchTextSource::Native => Self::Native,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BenchLayout {
    Auto,
    Always,
}

impl From<BenchLayout> for LayoutMode {
    fn from(value: BenchLayout) -> Self {
        match value {
            BenchLayout::Auto => Self::Auto,
            BenchLayout::Always => Self::Always,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "benchmark",
    about = "Reproducible Rust performance benchmark for pdf-to-csv-table-extractor."
)]
struct BenchArgs {
    /// Directory containing the sample PDFs (defaults to `<repo>/samples` or `./samples`).
    #[arg(long)]
    samples_dir: Option<PathBuf>,

    /// Accelerator device selection.
    #[arg(long, value_enum, default_value_t = BenchDevice::Auto)]
    device: BenchDevice,

    /// GPU device ordinal for CUDA, ROCm/MIGraphX, or DirectML.
    #[arg(long, default_value_t = 0)]
    gpu_id: u32,

    /// Fail instead of falling back to CPU when the requested GPU device is unavailable.
    #[arg(long)]
    strict_device: bool,

    /// Text extraction mode to benchmark.
    #[arg(long, value_enum, default_value_t = BenchTextSource::Auto)]
    text_source: BenchTextSource,

    /// Visual layout gating mode to benchmark.
    #[arg(long, value_enum, default_value_t = BenchLayout::Auto)]
    layout: BenchLayout,

    /// Worker count (`0` = auto, `1` = sequential, max `64`).
    #[arg(short = 'j', long, default_value_t = 0)]
    workers: usize,

    /// Timed iterations per sample after warm-up (median is reported).
    #[arg(long, default_value_t = 3)]
    iterations: usize,

    /// Optional override for the model/runtime cache directory.
    #[arg(long)]
    lang_dir: Option<PathBuf>,

    /// Write full structured JSON benchmark report to this path.
    #[arg(long)]
    json: Option<PathBuf>,

    /// Also print GitHub-Flavored Markdown tables.
    #[arg(long)]
    markdown: bool,

    /// Skip the multi-worker scaling section.
    #[arg(long)]
    skip_scaling: bool,

    /// Skip the DPI tradeoff section.
    #[arg(long)]
    skip_dpi: bool,

    /// Skip the cold-start vs. warm latency section.
    #[arg(long)]
    skip_cold_warm: bool,

    /// Suppress stderr progress lines while running.
    #[arg(short = 'q', long)]
    quiet: bool,

    /// Absorbs Cargo's implicit `--bench` argument when invoked via `cargo bench`.
    #[arg(long, hide = true)]
    bench: bool,
}

#[derive(Debug, Clone, Serialize)]
struct EnvironmentInfo {
    crate_name: String,
    crate_version: String,
    os: String,
    arch: String,
    cpu_model: String,
    available_cpus: usize,
    resolved_device: String,
    execution_provider: String,
    text_source: String,
    layout_mode: String,
    workers: usize,
    iterations: usize,
}

#[derive(Debug, Clone, Serialize)]
struct SampleBenchRow {
    sample: String,
    description: String,
    pages: usize,
    tables: usize,
    rows: usize,
    cells: usize,
    native_pages: usize,
    ocr_pages: usize,
    layout_pages: usize,
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    pages_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ScalingBenchRow {
    workers_label: String,
    workers: usize,
    pages: usize,
    tables: usize,
    rows: usize,
    median_ms: f64,
    pages_per_sec: f64,
    speedup_vs_1: f64,
}

#[derive(Debug, Clone, Serialize)]
struct DpiBenchRow {
    dpi: u32,
    pages: usize,
    tables: usize,
    rows: usize,
    median_ms: f64,
    pages_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct ColdWarmBenchRow {
    sample: String,
    phase: String,
    elapsed_ms: f64,
    tables: usize,
    rows: usize,
}

#[derive(Debug, Clone, Serialize)]
struct BenchmarkReport {
    environment: EnvironmentInfo,
    samples: Vec<SampleBenchRow>,
    worker_scaling: Vec<ScalingBenchRow>,
    dpi_tradeoff: Vec<DpiBenchRow>,
    cold_vs_warm: Vec<ColdWarmBenchRow>,
}

struct SampleCase<'a> {
    filename: &'a str,
    description: &'a str,
    pdf_mode: PdfMode,
    deskew: bool,
    borderless_tables: bool,
}

fn detect_cpu_model() -> String {
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            let trimmed = line.trim();
            if trimmed
                .get(..10)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("model name"))
                && let Some((_, val)) = trimmed.split_once(':')
            {
                let name = val.trim();
                if !name.is_empty() {
                    return name.to_owned();
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        && out.status.success()
    {
        let name = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !name.is_empty() {
            return name;
        }
    }
    format!("{} ({})", std::env::consts::ARCH, std::env::consts::OS)
}

fn resolve_samples_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        return dir.is_dir().then(|| dir.to_path_buf());
    }
    let manifest_samples = Path::new(env!("CARGO_MANIFEST_DIR")).join("samples");
    if manifest_samples.is_dir() {
        return Some(manifest_samples);
    }
    let cwd_samples = PathBuf::from("samples");
    if cwd_samples.is_dir() {
        return Some(cwd_samples);
    }
    None
}

fn round_decimals(value: f64, decimals: u32) -> f64 {
    let scale = 10_f64.powi(decimals as i32);
    (value * scale).round() / scale
}

fn median_ms(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn format_duration(ms: f64) -> String {
    if ms >= 1000.0 {
        format!("{:.2} s", ms / 1000.0)
    } else {
        format!("{ms:.1} ms")
    }
}

fn right_cell(text: impl Into<String>) -> Cell {
    Cell::new(text.into()).set_alignment(CellAlignment::Right)
}

fn base_config(args: &BenchArgs, resolved_device: DeviceMode) -> ExtractionConfig {
    ExtractionConfig {
        device: resolved_device,
        gpu_id: args.gpu_id,
        strict_device: args.strict_device,
        text_source: args.text_source.into(),
        layout: args.layout.into(),
        workers: args.workers,
        lang_dir: args.lang_dir.clone(),
        ..ExtractionConfig::default()
    }
}

fn run_sample_suite(
    samples_dir: &Path,
    args: &BenchArgs,
    resolved_device: DeviceMode,
) -> Result<Vec<SampleBenchRow>, String> {
    let cases = [
        SampleCase {
            filename: "multiple_tables.pdf",
            description: "2 tables + prose",
            pdf_mode: PdfMode::Render,
            deskew: true,
            borderless_tables: true,
        },
        SampleCase {
            filename: "foo.pdf",
            description: "prose + 7-col table",
            pdf_mode: PdfMode::Render,
            deskew: true,
            borderless_tables: true,
        },
        SampleCase {
            filename: "twotables_1.pdf",
            description: "2 complex tables",
            pdf_mode: PdfMode::Render,
            deskew: true,
            borderless_tables: true,
        },
        SampleCase {
            filename: "background_checks.pdf",
            description: "dense 56x25 grid",
            pdf_mode: PdfMode::Render,
            deskew: true,
            borderless_tables: false,
        },
        SampleCase {
            filename: "warn_report.pdf",
            description: "16-page merged table",
            pdf_mode: PdfMode::Render,
            deskew: true,
            borderless_tables: false,
        },
        SampleCase {
            filename: "foo_scanned.pdf",
            description: "tilted JPEG scan",
            pdf_mode: PdfMode::Embedded,
            deskew: true,
            borderless_tables: true,
        },
    ];

    let mut rows = Vec::new();
    for case in &cases {
        let path = samples_dir.join(case.filename);
        if !path.is_file() {
            continue;
        }
        let mut cfg = base_config(args, resolved_device);
        cfg.pdf_mode = case.pdf_mode;
        cfg.deskew = case.deskew;
        cfg.borderless_tables = case.borderless_tables;

        if !args.quiet {
            eprintln!(
                "[bench] sample {} ({} warm-up + {} timed)...",
                case.filename, 1, args.iterations
            );
        }

        // Warm-up pass so ONNX/PDFium caches are hot before steady-state timing.
        let warmup = extract_tables(InputSource::Path(path.clone()), &cfg)
            .map_err(|err| format!("{} warm-up failed: {err}", case.filename))?;

        let mut timings_ms = Vec::with_capacity(args.iterations);
        let mut last = warmup;
        for _ in 0..args.iterations {
            let t0 = Instant::now();
            last = extract_tables(InputSource::Path(path.clone()), &cfg)
                .map_err(|err| format!("{} timed run failed: {err}", case.filename))?;
            timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let med = median_ms(&timings_ms);
        let min = timings_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let max = timings_ms.iter().copied().fold(0.0_f64, f64::max);
        let pages = last.processed_pages.len().max(1);
        let total_rows: usize = last.groups.iter().map(|g| g.rows.len()).sum();
        let total_cells: usize = last
            .groups
            .iter()
            .flat_map(|g| g.rows.iter())
            .map(Vec::len)
            .sum();

        rows.push(SampleBenchRow {
            sample: case.filename.to_owned(),
            description: case.description.to_owned(),
            pages: last.processed_pages.len(),
            tables: last.groups.len(),
            rows: total_rows,
            cells: total_cells,
            native_pages: last.native_text_pages,
            ocr_pages: last.ocr_pages,
            layout_pages: last.layout_pages,
            median_ms: round_decimals(med, 2),
            min_ms: round_decimals(min, 2),
            max_ms: round_decimals(max, 2),
            pages_per_sec: round_decimals(pages as f64 / (med / 1000.0).max(1e-6), 2),
        });
    }
    Ok(rows)
}

fn run_worker_scaling(
    samples_dir: &Path,
    args: &BenchArgs,
    resolved_device: DeviceMode,
) -> Result<Vec<ScalingBenchRow>, String> {
    let warn_pdf = samples_dir.join("warn_report.pdf");
    if !warn_pdf.is_file() {
        return Ok(Vec::new());
    }

    let worker_configs = [("1 (seq)", 1usize), ("2", 2), ("4", 4), ("0 (auto)", 0)];
    let mut rows = Vec::new();
    let mut baseline_ms: Option<f64> = None;

    for (label, workers) in worker_configs {
        if !args.quiet {
            eprintln!("[bench] scaling warn_report.pdf workers={label}...");
        }
        let mut cfg = base_config(args, resolved_device);
        cfg.workers = workers;
        cfg.borderless_tables = false;

        let _ = extract_tables(InputSource::Path(warn_pdf.clone()), &cfg).map_err(|err| {
            format!("warn_report scaling warm-up (workers={workers}) failed: {err}")
        })?;

        let mut timings_ms = Vec::with_capacity(args.iterations);
        let mut last = None;
        for _ in 0..args.iterations {
            let t0 = Instant::now();
            let res = extract_tables(InputSource::Path(warn_pdf.clone()), &cfg).map_err(|err| {
                format!("warn_report scaling run (workers={workers}) failed: {err}")
            })?;
            timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last = Some(res);
        }

        let res = last.expect("iterations >= 1");
        let med = median_ms(&timings_ms);
        let base = *baseline_ms.get_or_insert(med);
        let pages = res.processed_pages.len().max(1);
        let total_rows: usize = res.groups.iter().map(|g| g.rows.len()).sum();

        rows.push(ScalingBenchRow {
            workers_label: label.to_owned(),
            workers,
            pages: res.processed_pages.len(),
            tables: res.groups.len(),
            rows: total_rows,
            median_ms: round_decimals(med, 2),
            pages_per_sec: round_decimals(pages as f64 / (med / 1000.0).max(1e-6), 2),
            speedup_vs_1: round_decimals(base / med.max(1e-6), 2),
        });
    }

    Ok(rows)
}

fn run_dpi_tradeoff(
    samples_dir: &Path,
    args: &BenchArgs,
    resolved_device: DeviceMode,
) -> Result<Vec<DpiBenchRow>, String> {
    let warn_pdf = samples_dir.join("warn_report.pdf");
    if !warn_pdf.is_file() {
        return Ok(Vec::new());
    }

    let mut rows = Vec::new();
    for dpi in [150_u32, 200, 250] {
        let mut cfg = base_config(args, resolved_device);
        cfg.dpi = dpi;
        cfg.pages = Some("1-3".to_owned());
        cfg.borderless_tables = false;

        let _ = extract_tables(InputSource::Path(warn_pdf.clone()), &cfg)
            .map_err(|err| format!("DPI {dpi} warm-up failed: {err}"))?;

        let mut timings_ms = Vec::with_capacity(args.iterations);
        let mut last = None;
        for _ in 0..args.iterations {
            let t0 = Instant::now();
            let res = extract_tables(InputSource::Path(warn_pdf.clone()), &cfg)
                .map_err(|err| format!("DPI {dpi} timed run failed: {err}"))?;
            timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            last = Some(res);
        }

        let res = last.expect("iterations >= 1");
        let med = median_ms(&timings_ms);
        let pages = res.processed_pages.len().max(1);
        let total_rows: usize = res.groups.iter().map(|g| g.rows.len()).sum();

        rows.push(DpiBenchRow {
            dpi,
            pages: res.processed_pages.len(),
            tables: res.groups.len(),
            rows: total_rows,
            median_ms: round_decimals(med, 2),
            pages_per_sec: round_decimals(pages as f64 / (med / 1000.0).max(1e-6), 2),
        });
    }
    Ok(rows)
}

fn run_cold_vs_warm(
    samples_dir: &Path,
    args: &BenchArgs,
    resolved_device: DeviceMode,
) -> Result<Vec<ColdWarmBenchRow>, String> {
    let mut targets = Vec::new();
    // Only include digital `multiple_tables.pdf` when ONNX stages actually execute on it.
    if matches!(args.text_source, BenchTextSource::Ocr)
        || matches!(args.layout, BenchLayout::Always)
    {
        targets.push(("multiple_tables.pdf", PdfMode::Render));
    }
    targets.push(("foo_scanned.pdf", PdfMode::Embedded));
    let mut rows = Vec::new();

    for (filename, pdf_mode) in targets {
        let path = samples_dir.join(filename);
        if !path.is_file() {
            continue;
        }
        if !args.quiet {
            eprintln!(
                "[bench] cold-vs-warm {filename} (1 cold + {} warm)...",
                args.iterations
            );
        }
        let mut cfg = base_config(args, resolved_device);
        cfg.pdf_mode = pdf_mode;

        clear_shared_layout_cache();
        clear_shared_ocr_cache();

        let t_cold = Instant::now();
        let cold = extract_tables(InputSource::Path(path.clone()), &cfg)
            .map_err(|err| format!("{filename} cold run failed: {err}"))?;
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        rows.push(ColdWarmBenchRow {
            sample: filename.to_owned(),
            phase: "cold (uncached sessions)".to_owned(),
            elapsed_ms: round_decimals(cold_ms, 2),
            tables: cold.groups.len(),
            rows: cold.groups.iter().map(|g| g.rows.len()).sum(),
        });

        let mut warm_timings_ms = Vec::with_capacity(args.iterations);
        let mut last_warm = cold;
        for _ in 0..args.iterations {
            let t_warm = Instant::now();
            last_warm = extract_tables(InputSource::Path(path.clone()), &cfg)
                .map_err(|err| format!("{filename} warm run failed: {err}"))?;
            warm_timings_ms.push(t_warm.elapsed().as_secs_f64() * 1000.0);
        }
        let warm_med = median_ms(&warm_timings_ms);
        rows.push(ColdWarmBenchRow {
            sample: filename.to_owned(),
            phase: format!("warm (median of {})", args.iterations),
            elapsed_ms: round_decimals(warm_med, 2),
            tables: last_warm.groups.len(),
            rows: last_warm.groups.iter().map(|g| g.rows.len()).sum(),
        });
    }
    Ok(rows)
}

fn print_report_tables(report: &BenchmarkReport) {
    let env = &report.environment;
    println!(
        "Benchmark Environment: {} ({} CPUs) | {}/{} | {} v{} | device={} ({}) | text_source={} | layout={} | workers={} | iters={}",
        env.cpu_model,
        env.available_cpus,
        env.os,
        env.arch,
        env.crate_name,
        env.crate_version,
        env.resolved_device,
        env.execution_provider,
        env.text_source,
        env.layout_mode,
        env.workers,
        env.iterations,
    );
    println!();

    if !report.samples.is_empty() {
        println!(
            "1. End-to-End Sample Suite (Warm Steady-State, Median of {} Runs)",
            env.iterations
        );
        let mut table = Table::new();
        table.load_style(UTF8_FULL_CONDENSED);
        table.set_header(vec![
            "Sample",
            "Pages",
            "Tables",
            "Rows",
            "Native/OCR/Layout",
            "Median",
            "Min",
            "Max",
            "Pages/s",
        ]);
        for r in &report.samples {
            table.add_row(vec![
                Cell::new(format!("{} ({})", r.sample, r.description)),
                right_cell(r.pages.to_string()),
                right_cell(r.tables.to_string()),
                right_cell(r.rows.to_string()),
                right_cell(format!(
                    "{}/{}/{}",
                    r.native_pages, r.ocr_pages, r.layout_pages
                )),
                right_cell(format_duration(r.median_ms)),
                right_cell(format_duration(r.min_ms)),
                right_cell(format_duration(r.max_ms)),
                right_cell(format!("{:.2}", r.pages_per_sec)),
            ]);
        }
        println!("{table}\n");
    }

    if !report.worker_scaling.is_empty() {
        println!("2. Multi-Worker Scaling (samples/warn_report.pdf, 16 pages)");
        let mut table = Table::new();
        table.load_style(UTF8_FULL_CONDENSED);
        table.set_header(vec![
            "Workers", "Pages", "Tables", "Rows", "Median", "Pages/s", "Speedup",
        ]);
        for r in &report.worker_scaling {
            table.add_row(vec![
                Cell::new(&r.workers_label),
                right_cell(r.pages.to_string()),
                right_cell(r.tables.to_string()),
                right_cell(r.rows.to_string()),
                right_cell(format_duration(r.median_ms)),
                right_cell(format!("{:.2}", r.pages_per_sec)),
                right_cell(format!("{:.2}x", r.speedup_vs_1)),
            ]);
        }
        println!("{table}\n");
    }

    if !report.dpi_tradeoff.is_empty() {
        println!("3. DPI vs. Speed & Accuracy (samples/warn_report.pdf pages 1-3)");
        let mut table = Table::new();
        table.load_style(UTF8_FULL_CONDENSED);
        table.set_header(vec!["DPI", "Pages", "Tables", "Rows", "Median", "Pages/s"]);
        for r in &report.dpi_tradeoff {
            table.add_row(vec![
                right_cell(r.dpi.to_string()),
                right_cell(r.pages.to_string()),
                right_cell(r.tables.to_string()),
                right_cell(r.rows.to_string()),
                right_cell(format_duration(r.median_ms)),
                right_cell(format!("{:.2}", r.pages_per_sec)),
            ]);
        }
        println!("{table}\n");
    }

    if !report.cold_vs_warm.is_empty() {
        println!("4. Cold-Start vs. Warm Steady-State Latency");
        let mut table = Table::new();
        table.load_style(UTF8_FULL_CONDENSED);
        table.set_header(vec!["Sample", "Phase", "Latency", "Tables", "Rows"]);
        for r in &report.cold_vs_warm {
            table.add_row(vec![
                Cell::new(&r.sample),
                Cell::new(&r.phase),
                right_cell(format_duration(r.elapsed_ms)),
                right_cell(r.tables.to_string()),
                right_cell(r.rows.to_string()),
            ]);
        }
        println!("{table}\n");
    }
}

fn print_markdown_tables(report: &BenchmarkReport) {
    println!("### Markdown Summary\n");
    if !report.samples.is_empty() {
        println!("| Sample | Pages | Tables | Rows | Median | Pages/s | Native / OCR / Layout |");
        println!("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
        for r in &report.samples {
            println!(
                "| `{}` ({}) | {} | {} | {} | {} | {:.2} | {} / {} / {} |",
                r.sample,
                r.description,
                r.pages,
                r.tables,
                r.rows,
                format_duration(r.median_ms),
                r.pages_per_sec,
                r.native_pages,
                r.ocr_pages,
                r.layout_pages,
            );
        }
        println!();
    }
    if !report.worker_scaling.is_empty() {
        println!("| Workers | Pages | Rows | Median | Pages/s | Speedup |");
        println!("| :--- | :---: | :---: | :---: | :---: | :---: |");
        for r in &report.worker_scaling {
            println!(
                "| `{}` | {} | {} | {} | {:.2} | {:.2}× |",
                r.workers_label,
                r.pages,
                r.rows,
                format_duration(r.median_ms),
                r.pages_per_sec,
                r.speedup_vs_1,
            );
        }
        println!();
    }
}

fn run() -> Result<(), String> {
    let args = BenchArgs::parse();
    if args.iterations == 0 {
        return Err("--iterations must be >= 1".to_owned());
    }
    if args.workers > 64 {
        return Err("--workers must be between 0 and 64".to_owned());
    }

    let samples_dir = resolve_samples_dir(args.samples_dir.as_deref()).ok_or_else(|| {
        "samples directory not found; clone the repository or pass --samples-dir <DIR>".to_owned()
    })?;

    let acc = resolve_accelerator(
        args.device.into(),
        args.gpu_id,
        args.strict_device,
        args.lang_dir.as_deref(),
    )
    .map_err(|err| format!("failed to resolve accelerator: {err}"))?;
    for warn in &acc.warnings {
        eprintln!("[bench] warning: {warn}");
    }

    let samples = run_sample_suite(&samples_dir, &args, acc.resolved_device)?;
    if samples.is_empty() {
        return Err(format!(
            "no recognized sample PDFs found in {}",
            samples_dir.display()
        ));
    }

    let worker_scaling = if args.skip_scaling {
        Vec::new()
    } else if acc.resolved_device != DeviceMode::Cpu {
        if !args.quiet {
            eprintln!(
                "[bench] skipping multi-worker scaling on {} (GPU sessions clamp workers=1 to protect VRAM)",
                acc.resolved_device.as_str()
            );
        }
        Vec::new()
    } else {
        run_worker_scaling(&samples_dir, &args, acc.resolved_device)?
    };
    let dpi_tradeoff = if args.skip_dpi {
        Vec::new()
    } else {
        run_dpi_tradeoff(&samples_dir, &args, acc.resolved_device)?
    };
    let cold_vs_warm = if args.skip_cold_warm {
        Vec::new()
    } else {
        run_cold_vs_warm(&samples_dir, &args, acc.resolved_device)?
    };

    let report = BenchmarkReport {
        environment: EnvironmentInfo {
            crate_name: env!("CARGO_PKG_NAME").to_owned(),
            crate_version: env!("CARGO_PKG_VERSION").to_owned(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_model: detect_cpu_model(),
            available_cpus: detect_available_cpus(),
            resolved_device: acc.resolved_device.as_str().to_owned(),
            execution_provider: acc.onnx_primary_provider.clone(),
            text_source: TextSourceMode::from(args.text_source).as_str().to_owned(),
            layout_mode: LayoutMode::from(args.layout).as_str().to_owned(),
            workers: args.workers,
            iterations: args.iterations,
        },
        samples,
        worker_scaling,
        dpi_tradeoff,
        cold_vs_warm,
    };

    print_report_tables(&report);
    if args.markdown {
        print_markdown_tables(&report);
    }

    if let Some(json_path) = &args.json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("failed to create {}: {err}", parent.display()))?;
        }
        let body = serde_json::to_vec_pretty(&report)
            .map_err(|err| format!("failed to serialize benchmark JSON: {err}"))?;
        write_bytes_atomic(json_path, &body)
            .map_err(|err| format!("failed to write {}: {err}", json_path.display()))?;
        println!("Wrote JSON benchmark report -> {}", json_path.display());
    }

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
