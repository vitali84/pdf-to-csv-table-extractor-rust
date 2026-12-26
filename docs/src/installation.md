# Installation

Requires Rust `1.92+` (Edition `2024`) when building from source, or zero Rust toolchain when installing prebuilt binaries via `cargo-binstall`, Homebrew, GitHub Releases, or Docker.

## Prebuilt CLI Binaries (No Compilation)

### 1. Homebrew (macOS Apple Silicon & Linux x86_64)

```bash
brew install vitali84/tap/pdf2csv-tables
```

### 2. `cargo-binstall` (Linux, macOS, Windows)

```bash
cargo binstall pdf-to-csv-table-extractor
```

### 3. Direct Archive Download (GitHub Releases)

Download prebuilt `pdf2csv-tables` binaries and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/latest):

- `pdf2csv-tables-v<ver>-x86_64-unknown-linux-gnu.tar.gz` (compiled with `cuda,migraphx,rocm`)
- `pdf2csv-tables-v<ver>-aarch64-apple-darwin.tar.gz` (compiled with `coreml`)
- `pdf2csv-tables-v<ver>-x86_64-pc-windows-msvc.zip` (compiled with `cuda,directml`)

### 4. Docker / GHCR

```bash
docker run --rm -v "$PWD:/data" ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest extract /data/report.pdf -o /data/out
```

See [Docker & Offline Deployment](docker.md) for CPU, CUDA, and ROCm builds and `docker-compose.yml`.

## Build CLI from crates.io

```bash
# Default features (dynamic CUDA / MIGraphX / ROCm EP bindings)
cargo install pdf-to-csv-table-extractor

# CPU-only build (smaller compile surface)
cargo install pdf-to-csv-table-extractor --no-default-features

# macOS Apple Silicon (CoreML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features coreml

# Windows (CUDA + DirectML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features cuda,directml
```

## Add as a Rust Library Dependency

```bash
cargo add pdf-to-csv-table-extractor
```

Or in `Cargo.toml`:

```toml
[dependencies]
pdf-to-csv-table-extractor = "0.1"
```

The Rust library module name is `pdf_table_extractor`:

```rust
use pdf_table_extractor::{ExtractionConfig, InputSource, extract_tables};
```

### Cargo Features

| Feature | Default | Execution Provider | Platform |
| :--- | :---: | :--- | :--- |
| `cuda` | Yes | `CUDAExecutionProvider` (NVIDIA CUDA 12 + cuDNN) | Linux / Windows x86_64 |
| `migraphx` | Yes | `MIGraphXExecutionProvider` (AMD ROCm + MIGraphX) | Linux x86_64 |
| `rocm` | Yes | `ROCMExecutionProvider` (via custom `ORT_DYLIB_PATH`) | Linux x86_64 |
| `coreml` | No | `CoreMLExecutionProvider` (Apple Silicon / macOS) | macOS |
| `directml` | No | `DmlExecutionProvider` (DirectX 12 GPU) | Windows |
| *(none)* | — | `CPUExecutionProvider` (`--no-default-features`) | All platforms |

## Pre-Warming Native Runtimes & Models (Offline Setup)

Native shared libraries (`libpdfium`, `libonnxruntime`) and ONNX models download lazily on first use with HTTPS redirect checks and SHA-256 verification into `<data_dir>/pdf-to-csv-table-extractor-rust/languages` (override via `PDF2CSV_LANG_DIR`). To pre-warm for air-gapped or offline execution:

```bash
pdf2csv-tables runtime install --variant cpu      # or cuda / migraphx
pdf2csv-tables layout install --variant auto      # or cpu / gpu / all
pdf2csv-tables languages install en de ru he ar
PDF2CSV_OFFLINE=1 pdf2csv-tables doctor
```
