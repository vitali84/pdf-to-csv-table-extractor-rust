# pdf-to-csv-table-extractor

[![Crates.io](https://img.shields.io/crates/v/pdf-to-csv-table-extractor)](https://crates.io/crates/pdf-to-csv-table-extractor)
[![docs.rs](https://img.shields.io/docsrs/pdf-to-csv-table-extractor)](https://docs.rs/pdf-to-csv-table-extractor)
[![Guide](https://img.shields.io/badge/docs-guide-blue.svg)](https://vitali84.github.io/pdf-to-csv-table-extractor-rust/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/blob/main/LICENSE)
[![CI](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/actions/workflows/ci.yml)

Fast, lightweight, standalone library (`pdf_table_extractor`) and CLI (`pdf2csv-tables`) written in Rust for extracting tables from digital PDFs, scanned PDFs, and raster images into schema-matched CSVs, ZIP bundles, Markdown, JSON, and structured records — compiled to a single native binary with **low memory usage, constant-RAM streaming, and no Python, PyTorch, Java, Ghostscript, Poppler, Tesseract, or C++ OpenCV required**.

Digital PDF pages read word coordinates directly from the PDF text layer via dynamically loaded PDFium with zero ML overhead on clean bordered tables (up to **99 pages/s**, **20 ms** cold CLI runs, and **26%–55% lower peak RAM** than the Python implementation). Scanned PDFs, raster images, hybrid/stamped pages, borderless/booktabs tables, and pages with broken `/ToUnicode` font maps run compact ONNX document orientation (`pp_lcnet_doc_ori.onnx`, ~6.8 MB), visual page-element layout detection (`docling_layout_egret_medium`, ~40.4 MB INT8 on CPU / ~78.5 MB FP32 on GPU), pure-Rust grid extraction, and ROI-scoped RapidOCR (`PP-OCRv6`/`v5`/`v4` plus built-in Hebrew `SVTRv2` and 4 RTL scripts). Schema-compatible tables across pages merge into one CSV; unrelated tables export separately.

Looking for Python (`pandas` / `polars` DataFrames, `pip` / `uvx`)? See the sibling Python implementation on [GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor), [PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/), and [Read the Docs](https://pdf-to-csv-table-extactor.readthedocs.io/en/latest/). A free browser frontend runs at [tablecsv.com](https://tablecsv.com), with technical notes at [tablecsv.com/blog](https://tablecsv.com/blog).

---

## Install

Requires Rust `1.92+` (Edition `2024`) on Linux, macOS, or Windows.

### CLI (`pdf2csv-tables`)

```bash
# Prebuilt binary via Homebrew (macOS Apple Silicon & Linux x86_64)
brew install vitali84/tap/pdf2csv-tables

# Prebuilt binary via cargo-binstall (Linux, macOS, Windows — no compilation)
cargo binstall pdf-to-csv-table-extractor

# Or build from crates.io (default features include dynamic CUDA / MIGraphX / ROCm EP support)
cargo install pdf-to-csv-table-extractor

# CPU-only build (smaller compile surface, no GPU EP bindings)
cargo install pdf-to-csv-table-extractor --no-default-features

# macOS Apple Silicon (CoreML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features coreml

# Windows (CUDA + DirectML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features cuda,directml

# Or run the pre-warmed offline container image from GHCR
docker run --rm -u "$(id -u):$(id -g)" -e PDF2CSV_OFFLINE=1 -v "$PWD:/data" \
  ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest extract /data/report.pdf -o /data/out
```

Prebuilt archives and `SHA256SUMS.txt` are also attached to [GitHub Releases](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/latest), and full CLI / API / Docker guides are published at [vitali84.github.io/pdf-to-csv-table-extractor-rust](https://vitali84.github.io/pdf-to-csv-table-extractor-rust/).

### Library (`pdf_table_extractor`)

```bash
cargo add pdf-to-csv-table-extractor
```

Or in `Cargo.toml`:

```toml
[dependencies]
pdf-to-csv-table-extractor = "0.1"
```

---

## Quick Start

### CLI (`pdf2csv-tables`)

```bash
# Digital PDF, scanned PDF, image, or folder of images -> CSVs + manifest
pdf2csv-tables extract samples/warn_report.pdf --pages 1 -o output/

# European Excel-friendly CSV (semicolon delimiter, dot-decimal normalization, UTF-8 BOM, CWE-1236 guard) + ZIP archive
pdf2csv-tables extract invoice.pdf \
  --delimiter ";" \
  --normalize-numbers european \
  --utf8-bom \
  --sanitize-formulas non_numeric \
  --zip \
  -o output/

# Folder of scans or multiple image arguments (merged in natural filename order)
pdf2csv-tables extract ./scans/ -o output/
pdf2csv-tables extract page_1.png page_2.png --keep-repeated-headers -o output/
pdf2csv-tables extract doc_a.png doc_b.png --separate-images -o output/

# Tilted scan with auto-rotation, deskew, and debug overlays
pdf2csv-tables extract samples/foo_scanned.pdf --pdf-mode embedded --deskew -o output/ --debug-dir debug_out/

# Fail with exit code 3 if verification gates fire (0 tables, dropped rows, low fill/confidence)
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/
```

Inspect hardware, cached native runtimes, layout ONNX models, and OCR language packs:

```bash
pdf2csv-tables doctor
pdf2csv-tables runtime status
pdf2csv-tables runtime install --variant cpu      # or cuda / migraphx
pdf2csv-tables layout status
pdf2csv-tables layout install --variant auto      # or cpu / gpu / all
pdf2csv-tables languages list
pdf2csv-tables languages install de ru he ar ja
```

### Library (`pdf_table_extractor`)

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

    let result = extract_tables(InputSource::Path("samples/warn_report.pdf".into()), &config)?;
    println!(
        "groups={} native={}p ocr={}p layout={}p",
        result.groups.len(),
        result.native_text_pages,
        result.ocr_pages,
        result.layout_pages,
    );

    for group in &result.groups {
        println!(
            "group={} rows={} cols={} pages={:?}",
            group.slug,
            group.len(),
            group.schema.num_columns,
            group.page_numbers(),
        );
        let _records = group.to_records();   // Vec<BTreeMap<String, String>>
        let _markdown = group.to_markdown(); // GFM table
        let _json = group.to_json(true)?;
    }

    // Passing `None` inherits CSV delimiter, number formatting, UTF-8 BOM, and
    // CWE-1236 `formula_guard` directly from `ExtractionConfig` (pass `Some(&opts)` to override).
    result.export_csvs("output", None)?;
    Ok(())
}
```

---

## Key Capabilities

- **Zero-ML digital fast path (`--layout auto`):** Clean pure-digital bordered PDF pages read word boxes directly via PDFium at 200 DPI grayscale with `0` visual layout evaluations. Scans, images, hybrid/stamped pages, borderless/booktabs tables, and broken `/ToUnicode` font maps route automatically through ONNX orientation, `docling-layout-egret-medium` visual layout gating (vetoing embedded photos, charts, and multi-column prose), and per-ROI native-to-OCR fallback.
- **51 built-in OCR languages + native RTL:** Covers 51 languages across 15 RapidOCR language routes (12 ONNX models) plus built-in Hebrew (`he`, SVTRv2 INT8 CTC), with native Rust `unicode-bidi` + `arabic_reshaper` support for all 4 RTL scripts (`ar`, `fa`, `ur`, `he`) out of the box. `--lang auto` checks `PP-OCRv6` first and probes only locally installed packs when confidence drops. Also supports custom ONNX recognition models and portable `.zip`/folder packs (`pdf2csv-tables languages add|install`).
- **OCR homoglyph cleanup & strict verification:** Automatic per-word mixed-script homoglyph normalization (`Cyrillic ↔ Latin`, `Greek ↔ Latin`, `Greek ↔ Cyrillic`, fullwidth Latin) on OCR output, per-cell OCR confidence tracking, bordered-grid row reconciliation, and `--strict` verification (exit code `3`).
- **Streaming memory bounds & cooperative cancellation:** Pages stream lazily with bounded parallel workers (`--workers 0` auto-scales up to 4 CPU workers while preserving strict page order), configurable `max_pages` / `max_page_pixels` / `max_total_pixels` / `max_image_dimension` (default `3200 px`), tall scrolling-screenshot vertical slicing, and mid-page cooperative cancellation (`extract_tables_with_cancel`).
- **CSV-ready exports:** Configurable delimiters (`,`, `;`, `tab`, `|`), European number normalization (`1.234,56` → `1234.56`), UTF-8 BOM, CWE-1236 formula sanitization (`none`, `non_numeric`, `strict`), ZIP bundles, and structured JSON manifests.

---

## Multi-Core CPU & GPU Acceleration (CUDA, ROCm / MIGraphX, CoreML, DirectML)

Digital PDFs finish in milliseconds on CPU. GPU acceleration targets scanned PDFs, image folders, and `--text-source ocr`, where RapidOCR and visual layout ONNX inference account for 85%–95% of wall time.

### Cargo Features

| Feature | Default | Execution Provider | Platform |
| :--- | :---: | :--- | :--- |
| `cuda` | Yes | `CUDAExecutionProvider` (NVIDIA CUDA 12 + cuDNN) | Linux / Windows x86_64 |
| `migraphx` | Yes | `MIGraphXExecutionProvider` (AMD ROCm + MIGraphX) | Linux x86_64 |
| `rocm` | Yes | `ROCMExecutionProvider` (via custom `ORT_DYLIB_PATH`) | Linux x86_64 |
| `coreml` | No | `CoreMLExecutionProvider` (Apple Silicon / macOS) | macOS |
| `directml` | No | `DmlExecutionProvider` (DirectX 12 GPU) | Windows |
| *(none)* | — | `CPUExecutionProvider` (`--no-default-features`) | All platforms |

### Enabling GPU Execution

1. **NVIDIA CUDA (Linux / Windows x86_64):** Requires host CUDA 12 runtime and cuDNN.
   ```bash
   pdf2csv-tables runtime install --variant cuda
   pdf2csv-tables layout install --variant gpu     # caches FP32 layout model
   pdf2csv-tables doctor
   pdf2csv-tables extract scanned.pdf --device cuda --gpu-id 0 --strict-device -o output/
   ```

2. **AMD ROCm / MIGraphX (Linux x86_64):** Requires host ROCm + MIGraphX runtime libraries (`libmigraphx_c.so`, user in `render`/`video` groups), or an ONNX Runtime shared library built with `ROCMExecutionProvider` pointed to by `ORT_DYLIB_PATH`.
   ```bash
   pdf2csv-tables runtime install --variant migraphx   # alias: --variant rocm
   pdf2csv-tables layout install --variant gpu
   pdf2csv-tables doctor
   pdf2csv-tables extract scanned.pdf --device rocm --gpu-id 0 --strict-device -o output/
   ```

3. **Apple CoreML / Windows DirectML:** Build with `--features coreml` or `--features directml`, point `ORT_DYLIB_PATH` at a matching ONNX Runtime shared library if needed, and pass `--device coreml` or `--device directml`.

How runtime routing behaves:
- `--device auto` automatically selects NVIDIA CUDA or AMD ROCm/MIGraphX when present and falls back cleanly to CPU otherwise; Apple CoreML (`--device coreml`) and Windows DirectML (`--device directml`) are explicitly opt-in via their feature flags and `--device` flag. Pass `--strict-device` to fail fast instead of falling back to CPU.
- Visual layout automatically selects `docling_layout_egret_medium.onnx` (CPU `reduce_range` Conv-INT8) on CPU and `docling_layout_egret_medium_fp32.onnx` (FP32) on GPU execution providers (CUDA, MIGraphX, ROCm, CoreML, DirectML).
- Document orientation (`pp_lcnet_doc_ori.onnx`) runs on CPU (~1 ms).
- Parallel workers clamp to `1` (with `SessionPool` size `1`) when a GPU provider is active to protect VRAM; on CPU, `cv_ops` parallelizes row bands via `rayon` and ONNX Runtime intra-op threads respect Linux cgroup v1/v2 CPU quotas.

---

## Benchmarks

All CPU numbers below were measured locally with the standalone Rust benchmark harness (`benches/benchmark.rs`) on an **`Intel Core Ultra 7 270K Plus`** (24 cores, Linux x86_64), Rust `1.100.1` (`--release`), ONNX Runtime `1.31.1` (`CPUExecutionProvider`), 250 DPI, warm steady-state median of 3 runs (`workers = 0` auto). Per-sample flags match the sibling Python benchmark suite (`--no-borderless` for `background_checks.pdf` and `warn_report.pdf`; `--pdf-mode embedded --deskew` for `foo_scanned.pdf`).

### 1. Rust CPU Performance (`--text-source auto` vs. forced `--text-source ocr`)

| Sample | Pages | Tables | Rows | `--text-source auto` | Forced CPU OCR (`--text-source ocr`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 2 | 10 | **27.6 ms** (36.2 p/s) | **634.2 ms** (1.58 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `foo.pdf` (prose + 7-col table) | 1 | 1 | 5 | **30.7 ms** (32.6 p/s) | **718.0 ms** (1.39 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `twotables_1.pdf` (2 complex tables) | 1 | 2 | 5 | **35.5 ms** (28.2 p/s) | **1.29 s** (0.78 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `background_checks.pdf` (dense 56×25) | 1 | 1 | 56 | **45.5 ms** (22.0 p/s) | **3.16 s** (0.32 p/s) | Digital fast path (`--no-borderless`, `layout=0` in auto) |
| `warn_report.pdf` (all 16 pages) | 16 | 2 | 643 | **161.7 ms** (98.9 p/s) | **12.39 s** (1.29 p/s) | Multi-page merge (`--no-borderless`, `workers=0` auto) |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 1 | 5 | **682.5 ms** (1.47 p/s) | **697.6 ms** (1.43 p/s) | Image-only scan (`--pdf-mode embedded`, `doc_ori` + layout + ROI OCR) |

### 2. Multi-Worker CPU Scaling (`samples/warn_report.pdf`, 16 pages, 643 rows, `--no-borderless`)

| Workers | `--text-source auto` Median | `auto` Pages/s | `auto` Speedup | `--text-source ocr` Median | `ocr` Pages/s | `ocr` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` (sequential) | 263.4 ms | 60.73 | 1.00× | 24.42 s | 0.66 | 1.00× |
| `2` | 256.5 ms | 62.39 | 1.03× | 16.42 s | 0.97 | 1.49× |
| `4` | 171.2 ms | 93.47 | 1.54× | 12.21 s | 1.31 | **2.00×** |
| `0` (auto) | **161.3 ms** | **99.21** | **1.63×** | **12.42 s** | **1.29** | **1.97×** |

### 3. Cold-Start vs. Warm Latency & DPI Tradeoff (CPU, `--text-source auto`)

- **Cold ONNX session init → warm steady-state:** `foo_scanned.pdf` (orientation + visual layout + RapidOCR Det/Rec initialization): `932.4 ms → 664.0 ms`. Pure-digital fast-path PDFs (`multiple_tables.pdf`) load zero ONNX sessions and finish in `~28 ms`.
- **DPI vs. accuracy (`warn_report.pdf` pages 1–3, `--no-borderless`):** `150 DPI`: `45.4 ms` (122 rows), `200 DPI`: `85.6 ms` (122 rows), `250 DPI`: `49.6 ms` (122 rows; triggers the 200-DPI grayscale pure-digital fast path at default `dpi=250`).

### 4. Rust vs. Python Implementation Comparison (Same Hardware, CPU)

Measured side-by-side on the exact same `Intel Core Ultra 7 270K Plus` host against the sibling Python [`pdf-to-csv-table-extractor`](https://github.com/vitali84/pdf-to-csv-table-extactor) ([PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/), `v1.1.6`, Python `3.14.4`, ONNX Runtime `1.32.0`, 250 DPI, identical sample PDFs and extracted row counts):

#### Cold CLI End-to-End (Wall Time & Peak RSS, `--text-source auto`, CPU)

| Sample | Rust CLI Wall | Python CLI Wall | Wall Speedup | Rust Peak RSS | Python Peak RSS | RSS Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` (1p, digital) | **0.02 s** | 0.18 s | **9.0× faster** | **58.8 MiB** | 129.6 MiB | **−55%** |
| `warn_report.pdf` (16p, 643 rows) | **0.21 s** | 0.50 s | **2.38× faster** | **202.7 MiB** | 370.6 MiB | **−45%** |
| `foo_scanned.pdf` (1p, tilted scan) | **1.08 s** | 1.29 s | **1.19× faster** | **345.0 MiB** | 466.1 MiB | **−26%** |

#### Warm In-Process `extract_tables` (CPU, `workers = 0` auto)

| Sample | Mode | Rust Median | Python Median | Rust vs. Python |
| :--- | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` (1p, 10 rows) | `auto` | 27.6 ms | 26.5 ms | 0.96× (parity) |
| `foo.pdf` (1p, 5 rows) | `auto` | **30.7 ms** | 33.8 ms | **1.10× faster** |
| `twotables_1.pdf` (1p, 5 rows) | `auto` | **35.5 ms** | 41.7 ms | **1.17× faster** |
| `background_checks.pdf` (1p, 56 rows) | `auto` | **45.5 ms** | 62.5 ms | **1.37× faster** |
| `warn_report.pdf` (16p, 643 rows) | `auto` | **161.7 ms** (98.9 p/s) | 292.6 ms (54.7 p/s) | **1.81× faster** |
| `foo_scanned.pdf` (1p, 5 rows) | `auto` | 682.5 ms | **562.9 ms** | 0.82× |
| `background_checks.pdf` (1p, 56 rows) | `ocr` | **3.16 s** | 3.29 s | **1.04× faster** |
| `warn_report.pdf` (16p, 643 rows) | `ocr` | **12.39 s** (1.29 p/s) | 14.61 s (1.10 p/s) | **1.18× faster** |

| Aspect | Rust ([`pdf-to-csv-table-extractor` on crates.io](https://crates.io/crates/pdf-to-csv-table-extractor)) | Python ([`pdf-to-csv-table-extractor` on PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/)) |
| :--- | :--- | :--- |
| Runtime footprint | Single native binary (~59–345 MiB RSS, zero interpreter) | Python 3.11–3.14 + NumPy + OpenCV (~130–466 MiB RSS) |
| RTL scripts (`ar`, `fa`, `ur`, `he`) | Built in (`unicode-bidi` + `arabic_reshaper`) | Hebrew built in; `[rtl]` extra needed for `ar`/`fa`/`ur` |
| GPU backends | ONNX Runtime EPs: CUDA, MIGraphX, ROCm, CoreML, DirectML | ONNX Runtime CUDA / MIGraphX + optional PyTorch ROCm HIP |
| Outputs | CSV, ZIP, JSON, Markdown, `BTreeMap` records/columns | CSV, ZIP, JSON, Markdown, Pandas / Polars DataFrames |

### 5. Running Benchmarks Locally (CPU & GPU)

Sample PDFs live in `samples/` in the GitHub repository (excluded from the crates.io package to keep downloads small). Pass `--samples-dir <DIR>` if benchmarking outside a git checkout:

```bash
# CPU auto mode + Markdown summary + JSON report
cargo bench --bench benchmark -- --device cpu --text-source auto --markdown --json benchmarks/results_cpu_auto.json

# Forced CPU OCR mode
cargo bench --bench benchmark -- --device cpu --text-source ocr --markdown --json benchmarks/results_cpu_ocr.json

# NVIDIA CUDA GPU benchmark (after `pdf2csv-tables runtime install --variant cuda && pdf2csv-tables layout install --variant gpu`)
cargo bench --bench benchmark -- --device cuda --gpu-id 0 --strict-device --text-source ocr --markdown --json benchmarks/results_cuda_ocr.json

# AMD ROCm / MIGraphX GPU benchmark (after `pdf2csv-tables runtime install --variant migraphx && pdf2csv-tables layout install --variant gpu`)
cargo bench --bench benchmark -- --device rocm --gpu-id 0 --strict-device --text-source ocr --markdown --json benchmarks/results_rocm_ocr.json
```

> **Note on GPU benchmarks:** GPU speedup depends on host CUDA 12 + cuDNN (NVIDIA) or ROCm + MIGraphX (`libmigraphx_c.so`) / custom `ROCMExecutionProvider` (`ORT_DYLIB_PATH`) libraries being installed on the host. Use `--strict-device` when benchmarking GPUs to verify the GPU execution provider is active rather than falling back to CPU.

---

## Caching, Layout Assets, and Offline Mode

Native shared libraries (`libpdfium` and `libonnxruntime`) and ONNX models download on demand over HTTPS with strict redirect-downgrade checks, byte caps, atomic replacement, and SHA-256 verification into `<lang_dir>` (default standalone path: `<data_dir>/pdf-to-csv-table-extractor-rust/languages`, e.g. `~/.local/share/pdf-to-csv-table-extractor-rust/languages` on Linux). Prebuilt ONNX Runtime downloads are pinned for Linux (`x86_64`, `aarch64`), macOS (`aarch64`, `x86_64`), and Windows (`x86_64`); other targets (such as Windows `aarch64`) can point `ORT_DYLIB_PATH` to a local ONNX Runtime shared library.

- **Layout release assets:** Orientation and visual layout ONNX models download from `https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/<filename>`. Override the base URL with `PDF2CSV_LAYOUT_BASE_URL` or point directly to local `.onnx` files with `PDF2CSV_LAYOUT_MODEL` and `PDF2CSV_ORI_MODEL`.
- **Offline execution:** Pre-populate caches with `pdf2csv-tables runtime install`, `pdf2csv-tables layout install`, and `pdf2csv-tables languages install <codes...>`, then run with `PDF2CSV_OFFLINE=1` to forbid any network requests.

### Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `PDF2CSV_LANG` | Default `--lang` OCR language spec (e.g. `en`, `auto`, `de`, `ru+en`, `he`) |
| `PDF2CSV_LANG_DIR` | Root cache directory for `rapidocr/`, `layout/`, `packs/`, and `runtime/` (`DOCRECAST_LANG_DIR` is honored as a lower-priority compatibility fallback) |
| `PDF2CSV_LAYOUT` | Default `--layout` mode (`auto` or `always`) |
| `PDF2CSV_WORKERS` | Default `--workers` count (`0` = auto, `1` = sequential, max `64`) |
| `PDF2CSV_OFFLINE` | Set `1`/`true`/`yes` to fail fast if any required model or runtime is uncached (`DOCRECAST_OFFLINE` is honored as a lower-priority compatibility fallback) |
| `PDF2CSV_ORI_MODEL` | Override path to `pp_lcnet_doc_ori.onnx` |
| `PDF2CSV_LAYOUT_MODEL` | Override path to `docling_layout_egret_medium*.onnx` |
| `PDF2CSV_LAYOUT_BASE_URL` | Override HTTPS base URL for downloading layout/orientation ONNX assets |
| `PDFIUM_LIB_PATH` | Override path to local `libpdfium.so` / `libpdfium.dylib` / `pdfium.dll` |
| `ORT_DYLIB_PATH` | Override path to local `libonnxruntime.so` / `libonnxruntime.dylib` / `onnxruntime.dll` |

---

## Exit Codes (`pdf2csv-tables`)

| Code | Meaning |
| :--- | :--- |
| `0` | Success |
| `1` | Runtime, I/O, PDF/image decode, missing runtime/model, or `--strict-device` error |
| `2` | Invalid CLI arguments, unsupported `--delimiter`, or out-of-range flag value |
| `3` | `--strict` verification failure (`0` tables, dropped bordered grid rows, or low OCR fill/confidence) |

---

## Development & Testing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo deny check
cargo test --release
cargo package --locked --list
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) and [SECURITY.md](./SECURITY.md) for contributor guidelines and the security model.

---

## License & Third-Party Notices

Licensed under the MIT License ([`LICENSE`](./LICENSE)), Copyright (c) 2019-2026 Vitali Mogilevsky.

Pre-trained ONNX model artifacts (visual layout derived from IBM `docling-layout-egret-medium` / D-FINE, document orientation from `PP-LCNet_x1_0_doc_ori`, and OCR models from RapidOCR / PaddleOCR / `paddleocr-hebrew`), optional on-demand PDFium and ONNX Runtime shared libraries, and all audited Rust crate licenses (including the full Apache-2.0 license text, citations, SHA-256 digests, and modification notices) are listed in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).
