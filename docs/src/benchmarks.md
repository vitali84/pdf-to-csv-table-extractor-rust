# Benchmarks and comparison

Measured locally with `benches/benchmark.rs` on an **Intel Core Ultra 7 270K Plus** (24 cores, Linux x86_64), Rust 1.100.1 (`--release`), ONNX Runtime 1.31.1 (`CPUExecutionProvider`), 250 DPI, warm steady-state median of 3 runs (`workers = 0` auto). Sample flags match the Python benchmark suite (`--no-borderless` for `background_checks.pdf` and `warn_report.pdf`; `--pdf-mode embedded --deskew` for `foo_scanned.pdf`).

## CPU performance

| Sample | Pages | Tables | Rows | Auto mode | Forced OCR | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `multiple_tables.pdf` | 1 | 2 | 10 | **27.6&nbsp;ms** (36.2&nbsp;p/s) | 634.2&nbsp;ms (1.58&nbsp;p/s) | 2 tables + prose; fast path |
| `foo.pdf` | 1 | 1 | 5 | **30.7&nbsp;ms** (32.6&nbsp;p/s) | 718.0&nbsp;ms (1.39&nbsp;p/s) | Prose + 7-col table; fast path |
| `twotables_1.pdf` | 1 | 2 | 5 | **35.5&nbsp;ms** (28.2&nbsp;p/s) | 1.29&nbsp;s (0.78&nbsp;p/s) | 2 complex tables; fast path |
| `background_checks.pdf` | 1 | 1 | 56 | **45.5&nbsp;ms** (22.0&nbsp;p/s) | 3.16&nbsp;s (0.32&nbsp;p/s) | Dense 56×25 grid; fast path |
| `warn_report.pdf` | 16 | 2 | 643 | **161.7&nbsp;ms** (98.9&nbsp;p/s) | 12.39&nbsp;s (1.29&nbsp;p/s) | Multi-page merge; auto workers |
| `foo_scanned.pdf` | 1 | 1 | 5 | **682.5&nbsp;ms** (1.47&nbsp;p/s) | 697.6&nbsp;ms (1.43&nbsp;p/s) | Tilted scan; orientation + layout + OCR |

## Multi-worker scaling

Measured on `warn_report.pdf` (16 pages, 643 rows, `--no-borderless`):

| Workers | Auto median | Auto pages/s | Auto speedup | OCR median | OCR pages/s | OCR speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (sequential) | 263.4&nbsp;ms | 60.73 | 1.00× | 24.42&nbsp;s | 0.66 | 1.00× |
| `2` | 256.5&nbsp;ms | 62.39 | 1.03× | 16.42&nbsp;s | 0.97 | 1.49× |
| `4` | 171.2&nbsp;ms | 93.47 | 1.54× | **12.21&nbsp;s** | **1.31** | **2.00×** |
| `0` (auto) | **161.3&nbsp;ms** | **99.21** | **1.63×** | 12.42&nbsp;s | 1.29 | 1.97× |

## Cold start and DPI

- **Cold ONNX init to warm steady state:** `foo_scanned.pdf` (orientation, visual layout, and RapidOCR Det/Rec initialization) drops from `932.4 ms` cold to `664.0 ms` warm. Pure-digital fast-path PDFs (`multiple_tables.pdf`) load zero ONNX sessions and finish in `~28 ms`.
- **DPI vs. accuracy (`warn_report.pdf` pages 1–3, `--no-borderless`):** `150 DPI` takes `45.4 ms` (122 rows), `200 DPI` takes `85.6 ms` (122 rows), and default `250 DPI` takes `49.6 ms` (122 rows, triggering the 200-DPI grayscale fast path).

## Rust vs. Python

Measured on the same host against the sibling Python [`pdf-to-csv-table-extractor`](https://github.com/vitali84/pdf-to-csv-table-extactor) ([PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/), v1.1.6, Python 3.14.4, ONNX Runtime 1.32.0, 250 DPI, identical extracted row counts).

<div class="bench-charts">
  <div class="bench-card">
    <div class="bench-card-head">
      <span class="bench-card-title">Cold CLI wall time</span>
      <span class="bench-card-sub">lower is faster</span>
    </div>
    <div class="bench-legend">
      <span class="bench-legend-item"><span class="bench-dot is-rust"></span>Rust CLI</span>
      <span class="bench-legend-item"><span class="bench-dot is-py"></span>Python CLI</span>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">multiple_tables.pdf (1p digital)</span>
        <span class="bench-delta">9.0× faster</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 3%"></div></div>
        <span class="bench-val is-rust">0.02 s</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 14%"></div></div>
        <span class="bench-val">0.18 s</span>
      </div>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">warn_report.pdf (16p, 643 rows)</span>
        <span class="bench-delta">2.38× faster</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 16.3%"></div></div>
        <span class="bench-val is-rust">0.21 s</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 38.8%"></div></div>
        <span class="bench-val">0.50 s</span>
      </div>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">foo_scanned.pdf (1p tilted scan)</span>
        <span class="bench-delta">1.19× faster</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 83.7%"></div></div>
        <span class="bench-val is-rust">1.08 s</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 100%"></div></div>
        <span class="bench-val">1.29 s</span>
      </div>
    </div>
  </div>

  <div class="bench-card">
    <div class="bench-card-head">
      <span class="bench-card-title">Peak memory (RSS)</span>
      <span class="bench-card-sub">lower is lighter</span>
    </div>
    <div class="bench-legend">
      <span class="bench-legend-item"><span class="bench-dot is-rust"></span>Rust CLI</span>
      <span class="bench-legend-item"><span class="bench-dot is-py"></span>Python CLI</span>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">multiple_tables.pdf (1p digital)</span>
        <span class="bench-delta">−55% RAM</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 12.6%"></div></div>
        <span class="bench-val is-rust">58.8 MiB</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 27.8%"></div></div>
        <span class="bench-val">129.6 MiB</span>
      </div>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">warn_report.pdf (16p, 643 rows)</span>
        <span class="bench-delta">−45% RAM</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 43.5%"></div></div>
        <span class="bench-val is-rust">202.7 MiB</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 79.5%"></div></div>
        <span class="bench-val">370.6 MiB</span>
      </div>
    </div>
    <div class="bench-group">
      <div class="bench-group-head">
        <span class="bench-sample">foo_scanned.pdf (1p tilted scan)</span>
        <span class="bench-delta">−26% RAM</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Rust</span>
        <div class="bench-track"><div class="bench-fill is-rust" style="width: 74%"></div></div>
        <span class="bench-val is-rust">345.0 MiB</span>
      </div>
      <div class="bench-bar-row">
        <span class="bench-lang">Python</span>
        <div class="bench-track"><div class="bench-fill is-py" style="width: 100%"></div></div>
        <span class="bench-val">466.1 MiB</span>
      </div>
    </div>
  </div>
</div>

### Cold CLI end-to-end

| Sample | Rust wall | Python wall | Speedup | Rust RSS | Python RSS | RSS delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `multiple_tables.pdf` (1p digital) | **0.02&nbsp;s** | 0.18&nbsp;s | **9.0×** | **58.8&nbsp;MiB** | 129.6&nbsp;MiB | **−55%** |
| `warn_report.pdf` (16p, 643 rows) | **0.21&nbsp;s** | 0.50&nbsp;s | **2.38×** | **202.7&nbsp;MiB** | 370.6&nbsp;MiB | **−45%** |
| `foo_scanned.pdf` (1p scan) | **1.08&nbsp;s** | 1.29&nbsp;s | **1.19×** | **345.0&nbsp;MiB** | 466.1&nbsp;MiB | **−26%** |

### Warm in-process extraction

| Sample | Mode | Rust median | Python median | Relative speed |
| :--- | :--- | ---: | ---: | ---: |
| `multiple_tables.pdf` (1p, 10 rows) | `auto` | 27.6&nbsp;ms | 26.5&nbsp;ms | 0.96× (parity) |
| `foo.pdf` (1p, 5 rows) | `auto` | **30.7&nbsp;ms** | 33.8&nbsp;ms | **1.10× faster** |
| `twotables_1.pdf` (1p, 5 rows) | `auto` | **35.5&nbsp;ms** | 41.7&nbsp;ms | **1.17× faster** |
| `background_checks.pdf` (1p, 56 rows) | `auto` | **45.5&nbsp;ms** | 62.5&nbsp;ms | **1.37× faster** |
| `warn_report.pdf` (16p, 643 rows) | `auto` | **161.7&nbsp;ms** (98.9&nbsp;p/s) | 292.6&nbsp;ms (54.7&nbsp;p/s) | **1.81× faster** |
| `foo_scanned.pdf` (1p, 5 rows) | `auto` | 682.5&nbsp;ms | **562.9&nbsp;ms** | 0.82× |
| `background_checks.pdf` (1p, 56 rows) | `ocr` | **3.16&nbsp;s** | 3.29&nbsp;s | **1.04× faster** |
| `warn_report.pdf` (16p, 643 rows) | `ocr` | **12.39&nbsp;s** (1.29&nbsp;p/s) | 14.61&nbsp;s (1.10&nbsp;p/s) | **1.18× faster** |

## Running locally

```bash
# CPU auto mode
cargo bench --bench benchmark -- \
  --device cpu --text-source auto --markdown --json benchmarks/results_cpu_auto.json

# Forced CPU OCR mode
cargo bench --bench benchmark -- \
  --device cpu --text-source ocr --markdown --json benchmarks/results_cpu_ocr.json

# NVIDIA CUDA GPU benchmark
cargo bench --bench benchmark -- \
  --device cuda --gpu-id 0 --strict-device --text-source ocr \
  --markdown --json benchmarks/results_cuda_ocr.json

# AMD ROCm / MIGraphX GPU benchmark
cargo bench --bench benchmark -- \
  --device rocm --gpu-id 0 --strict-device --text-source ocr \
  --markdown --json benchmarks/results_rocm_ocr.json
```
