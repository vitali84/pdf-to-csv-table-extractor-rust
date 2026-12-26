# Installation

Building from source requires Rust 1.92+ (Edition 2024). Installing prebuilt binaries via Homebrew, `cargo-binstall`, GitHub Releases, or Docker requires no Rust toolchain.

## Prebuilt CLI binaries

### Homebrew (macOS Apple Silicon and Linux x86_64)

```bash
brew install vitali84/tap/pdf2csv-tables
```

### cargo-binstall (Linux, macOS, and Windows)

```bash
cargo binstall pdf-to-csv-table-extractor
```

### Direct download from GitHub Releases

Download prebuilt `pdf2csv-tables` archives and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/latest):

- `pdf2csv-tables-v<ver>-x86_64-unknown-linux-gnu.tar.gz` (`cuda,migraphx,rocm`)
- `pdf2csv-tables-v<ver>-aarch64-apple-darwin.tar.gz` (`coreml`)
- `pdf2csv-tables-v<ver>-x86_64-pc-windows-msvc.zip` (`cuda,directml`)

### Docker (GHCR)

```bash
docker run --rm -u "$(id -u):$(id -g)" -e PDF2CSV_OFFLINE=1 \
  -v "$PWD:/data" \
  ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest \
  extract /data/report.pdf -o /data/out
```

See [Docker and offline use](docker.md) for CPU, CUDA, and ROCm builds and `docker-compose.yml`.

## Build CLI from crates.io

```bash
# Default features (dynamic CUDA, MIGraphX, and ROCm EP bindings)
cargo install pdf-to-csv-table-extractor

# CPU-only build (smaller compile surface)
cargo install pdf-to-csv-table-extractor --no-default-features

# macOS Apple Silicon (CoreML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features coreml

# Windows (CUDA + DirectML EP)
cargo install pdf-to-csv-table-extractor --no-default-features --features cuda,directml
```

## Add as a Rust library

```bash
cargo add pdf-to-csv-table-extractor
```

Or in `Cargo.toml`:

```toml
[dependencies]
pdf-to-csv-table-extractor = "0.2"
```

Import from `pdf_table_extractor`:

```rust
use pdf_table_extractor::{ExtractionConfig, InputSource, extract_tables};
```

### Cargo features

| Feature | Default | Execution provider | Platform |
| :--- | :---: | :--- | :--- |
| `cuda` | Yes | `CUDAExecutionProvider` (NVIDIA CUDA 12 + cuDNN) | Linux / Windows x86_64 |
| `migraphx` | Yes | `MIGraphXExecutionProvider` (AMD ROCm + MIGraphX) | Linux x86_64 |
| `rocm` | Yes | `ROCMExecutionProvider` (via custom `ORT_DYLIB_PATH`) | Linux x86_64 |
| `coreml` | No | `CoreMLExecutionProvider` (Apple Silicon / macOS) | macOS |
| `directml` | No | `DmlExecutionProvider` (DirectX 12 GPU) | Windows |
| *(none)* | — | `CPUExecutionProvider` (`--no-default-features`) | All platforms |

## Offline pre-warming

Native shared libraries (`libpdfium`, `libonnxruntime`) and ONNX models download on demand over HTTPS with SHA-256 verification into `<data_dir>/pdf-to-csv-table-extractor-rust/languages` (override via `PDF2CSV_LANG_DIR`). Pre-warm them before air-gapped runs:

```bash
pdf2csv-tables runtime install --variant cpu      # or cuda / migraphx
pdf2csv-tables layout install --variant auto      # or cpu / gpu / all
pdf2csv-tables languages install en de ru he ar
PDF2CSV_OFFLINE=1 pdf2csv-tables doctor
```
