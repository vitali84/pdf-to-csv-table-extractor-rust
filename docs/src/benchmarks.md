# Benchmarks & Comparison

All CPU numbers below were measured locally with the standalone Rust benchmark harness (`benches/benchmark.rs`) on an **`Intel Core Ultra 7 270K Plus`** (24 cores, Linux x86_64), Rust `1.100.1` (`--release`), ONNX Runtime `1.31.1` (`CPUExecutionProvider`), 250 DPI, warm steady-state median of 3 runs (`workers = 0` auto). Per-sample flags match the sibling Python benchmark suite (`--no-borderless` for `background_checks.pdf` and `warn_report.pdf`; `--pdf-mode embedded --deskew` for `foo_scanned.pdf`).

## 1. Rust CPU Performance (`--text-source auto` vs. forced `--text-source ocr`)

| Sample | Pages | Tables | Rows | `--text-source auto` | Forced CPU OCR (`--text-source ocr`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `multiple_tables.pdf` (2 tables + prose) | 1 | 2 | 10 | **27.6 ms** (36.2 p/s) | **634.2 ms** (1.58 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `foo.pdf` (prose + 7-col table) | 1 | 1 | 5 | **30.7 ms** (32.6 p/s) | **718.0 ms** (1.39 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `twotables_1.pdf` (2 complex tables) | 1 | 2 | 5 | **35.5 ms** (28.2 p/s) | **1.29 s** (0.78 p/s) | Digital fast path (`layout=0` in auto; `layout=1` in ocr) |
| `background_checks.pdf` (dense 56×25) | 1 | 1 | 56 | **45.5 ms** (22.0 p/s) | **3.16 s** (0.32 p/s) | Digital fast path (`--no-borderless`, `layout=0` in auto) |
| `warn_report.pdf` (all 16 pages) | 16 | 2 | 643 | **161.7 ms** (98.9 p/s) | **12.39 s** (1.29 p/s) | Multi-page merge (`--no-borderless`, `workers=0` auto) |
| `foo_scanned.pdf` (tilted JPEG scan) | 1 | 1 | 5 | **682.5 ms** (1.47 p/s) | **697.6 ms** (1.43 p/s) | Image-only scan (`--pdf-mode embedded`, `doc_ori` + layout + ROI OCR) |

## 2. Multi-Worker CPU Scaling (`warn_report.pdf`, 16 pages, 643 rows)

| Workers | `--text-source auto` Median | `auto` Pages/s | `auto` Speedup | `--text-source ocr` Median | `ocr` Pages/s | `ocr` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` (sequential) | 263.4 ms | 60.73 | 1.00× | 24.42 s | 0.66 | 1.00× |
| `2` | 256.5 ms | 62.39 | 1.03× | 16.42 s | 0.97 | 1.49× |
| `4` | 171.2 ms | 93.47 | 1.54× | 12.21 s | 1.31 | **2.00×** |
| `0` (auto) | **161.3 ms** | **99.21** | **1.63×** | **12.42 s** | **1.29** | **1.97×** |

## 3. Cold-Start vs. Warm Latency & DPI Tradeoff

- **Cold ONNX session init → warm steady-state:** `foo_scanned.pdf` (orientation + visual layout + RapidOCR Det/Rec): `932.4 ms → 664.0 ms`. Pure-digital fast-path PDFs (`multiple_tables.pdf`) load zero ONNX sessions and finish in `~28 ms`.
- **DPI tradeoff (`warn_report.pdf` pages 1–3, `--no-borderless`):** `150 DPI`: `45.4 ms` (122 rows), `200 DPI`: `85.6 ms` (122 rows), `250 DPI`: `49.6 ms` (122 rows; triggers the 200-DPI grayscale pure-digital fast path at default `dpi=250`).

## 4. Rust vs. Python Comparison (Same Hardware, CPU)

Measured side-by-side against the sibling Python [`pdf-to-csv-table-extractor`](https://github.com/vitali84/pdf-to-csv-table-extactor) ([PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/), `v1.1.6`, Python `3.14.4`, ONNX Runtime `1.32.0`, 250 DPI, identical sample PDFs and extracted row counts):

### Cold CLI End-to-End (Wall Time & Peak RSS, `--text-source auto`)

| Sample | Rust CLI Wall | Python CLI Wall | Wall Speedup | Rust Peak RSS | Python Peak RSS | RSS Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `multiple_tables.pdf` (1p, digital) | **0.02 s** | 0.18 s | **9.0× faster** | **58.8 MiB** | 129.6 MiB | **−55%** |
| `warn_report.pdf` (16p, 643 rows) | **0.21 s** | 0.50 s | **2.38× faster** | **202.7 MiB** | 370.6 MiB | **−45%** |
| `foo_scanned.pdf` (1p, tilted scan) | **1.08 s** | 1.29 s | **1.19× faster** | **345.0 MiB** | 466.1 MiB | **−26%** |

### Warm In-Process `extract_tables` (`workers = 0` auto)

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

## 5. Running Benchmarks Locally (CPU & GPU)

```bash
# CPU auto mode
cargo bench --bench benchmark -- --device cpu --text-source auto --markdown --json benchmarks/results_cpu_auto.json

# Forced CPU OCR mode
cargo bench --bench benchmark -- --device cpu --text-source ocr --markdown --json benchmarks/results_cpu_ocr.json

# NVIDIA CUDA GPU benchmark
cargo bench --bench benchmark -- --device cuda --gpu-id 0 --strict-device --text-source ocr --markdown --json benchmarks/results_cuda_ocr.json

# AMD ROCm / MIGraphX GPU benchmark
cargo bench --bench benchmark -- --device rocm --gpu-id 0 --strict-device --text-source ocr --markdown --json benchmarks/results_rocm_ocr.json
```
