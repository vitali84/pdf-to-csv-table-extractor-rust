# Docker and offline use

The repository includes a multi-target [`Dockerfile`](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/blob/main/Dockerfile) (`cpu`, `cuda`, `rocm`) and [`docker-compose.yml`](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/blob/main/docker-compose.yml). The CPU image is 350 MB, contains the compiled native `pdf2csv-tables` binary, and pre-warms `libpdfium`, `libonnxruntime`, layout/orientation ONNX models, and OCR packs under `/opt/languages` (`a+rX`).

Because cached assets are verified read-only before acquiring any lock file, the image runs cleanly offline under `--read-only` and arbitrary non-root UIDs.

## Prebuilt CPU image (GHCR)

```bash
docker pull ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest

# Offline execution under host UID/GID with read-only root filesystem
docker run --rm --read-only -u "$(id -u):$(id -g)" -e PDF2CSV_OFFLINE=1 \
  -v "$PWD:/data" \
  ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest \
  extract /data/report.pdf -o /data/out
```

## Building locally

```bash
# Minimal CPU image (default final stage; Debian bookworm-slim + single Rust binary)
docker build --target cpu -t pdf2csv-tables-rust:cpu .

# NVIDIA CUDA 12 + cuDNN image (dynamic ORT CUDA EP + FP32 layout model)
docker build --target cuda -t pdf2csv-tables-rust:cuda .

# AMD ROCm / MIGraphX image (dynamic ORT MIGraphX EP + FP32 layout model)
docker build --target rocm -t pdf2csv-tables-rust:rocm .
```

Customize pre-warmed models via build arguments:

```bash
# Pre-warm multiple languages for offline --lang auto
docker build --target cpu \
  --build-arg PREWARM_LANGS="en de ru he ar" \
  -t pdf2csv-tables-rust:multi .

# Skip layout ONNX pre-warming for pure-digital PDF containers
docker build --target cpu \
  --build-arg PREWARM_LAYOUT=0 \
  -t pdf2csv-tables-rust:digital .
```

## Docker Compose profiles

Place input files under `./data` and run:

```bash
docker compose --profile cpu  run --rm cpu  extract /data/report.pdf -o /data/out
docker compose --profile cuda run --rm cuda extract /data/report.pdf -o /data/out --device cuda
docker compose --profile rocm run --rm rocm extract /data/report.pdf -o /data/out --device rocm
```
