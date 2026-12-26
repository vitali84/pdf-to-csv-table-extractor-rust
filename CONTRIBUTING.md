# Contributing to `pdf-to-csv-table-extractor`

Bug reports, performance fixes, sample PDFs, language packs, and documentation updates are welcome.

Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md) before opening an issue or pull request.

## Local Setup

Requires Rust `1.92+` (Edition `2024`):

```bash
git clone https://github.com/vitali84/pdf-to-csv-table-extractor-rust.git
cd pdf-to-csv-table-extractor-rust
cargo build --release
```

To pre-populate the local standalone cache (`<data_dir>/pdf-to-csv-table-extractor-rust/languages`) for full E2E tests and benchmarks:

```bash
cargo run --release --bin pdf2csv-tables -- runtime install --variant cpu
cargo run --release --bin pdf2csv-tables -- layout install --variant cpu
cargo run --release --bin pdf2csv-tables -- languages install en
```

## Running Tests & Checks

Before opening a pull request, run the checks from `.github/workflows/ci.yml`:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo deny check
cargo test --release
cargo package --locked --list
```

For a fast offline unit-test pass without cached runtimes or models:

```bash
PDF2CSV_OFFLINE=1 cargo test --lib
PDF2CSV_OFFLINE=1 cargo test --test cv_ops_tests --test cv_tables_tests --test debug_viz_tests \
  --test exporter_tests --test languages_tests --test layout_onnx_tests --test models_tests \
  --test preprocess_tests --test runtime_hardware_tests --test schema_tests
```

To run the standalone Rust benchmark suite:

```bash
cargo bench --bench benchmark -- --text-source auto
cargo bench --bench benchmark -- --text-source ocr --json benchmarks/results.json
```

## Repository Layout

- `src/` — Core Rust library (`pdf_table_extractor`) and CLI (`pdf2csv-tables`):
  - `pipeline.rs` — Streaming parallel extraction orchestrator, layout gating, and per-ROI fallback.
  - `pdf_loader.rs` — Dynamic PDFium wrapper, CMap validation, and raster image/strip loading.
  - `cv_ops/` & `cv_tables/` — Pure-Rust computer vision ops, bordered/borderless grid detection, and cell token mapping.
  - `layout_onnx.rs` — Document orientation (`PP-LCNet`) and visual layout (`docling-layout-egret-medium`) ONNX inference.
  - `ocr/` & `languages/` — Multi-script RapidOCR (Det/Cls/Rec), built-in Hebrew SVTRv2, RTL reordering, and language pack management.
  - `preprocess.rs`, `schema.rs`, `exporter.rs`, `debug_viz.rs` — Deskew, homoglyph cleanup, multi-page schema merging, CSV/ZIP/Markdown/JSON export, and debug overlays.
  - `runtime.rs`, `download.rs`, `hardware.rs`, `ort_session.rs`, `cli.rs` — On-demand verified runtime caching, hardware/EP probing, and CLI.
- `benches/benchmark.rs` — Reproducible standalone Rust benchmark harness.
- `samples/` & `tests/expected/` — Public sample PDFs and golden CSV outputs.
- `tests/` — Unit, CLI, offline, layout E2E, feature E2E, and character-exact fixture E2E suites.

## PR Guidelines

1. Keep pull requests focused on a single fix or feature.
2. Add or update tests for every behavior change (character-exact assertions for fixture E2E tests — no fuzzy OCR thresholds).
3. Keep `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo deny check`, and `cargo test --release` green.
4. Update `README.md` and `CHANGELOG.md` for user-facing API, CLI, or behavior changes.

## Reporting Bugs

Open an issue at https://github.com/vitali84/pdf-to-csv-table-extractor-rust/issues and include:
- Output of `pdf2csv-tables doctor`
- The CLI command or minimal Rust snippet you ran
- Whether the PDF is digital vector, scanned image-only, or hybrid/stamped (plus a redacted sample page if possible)
