# Docker & Offline Deployment

The repository ships a multi-target [`Dockerfile`](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/blob/main/Dockerfile) (`cpu`, `cuda`, `rocm`) and [`docker-compose.yml`](https://github.com/vitali84/pdf-to-csv-table-extractor-rust/blob/main/docker-compose.yml) that compile the single native `pdf2csv-tables` binary in a multi-stage Rust build and pre-warm `libpdfium`, `libonnxruntime`, layout/orientation ONNX models, and OCR language packs into `/opt/languages` (`chmod -R a+rX`) for offline non-root execution.

## Prebuilt CPU Image (GitHub Container Registry)

```bash
docker pull ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest

# Run offline under your host UID/GID (zero network calls)
docker run --rm -u "$(id -u):$(id -g)" -e PDF2CSV_OFFLINE=1 \
  -v "$PWD:/data" \
  ghcr.io/vitali84/pdf-to-csv-table-extractor-rust:latest \
  extract /data/report.pdf -o /data/out
```

## Building Targets Locally (`cpu`, `cuda`, `rocm`)

```bash
# Lightweight CPU image (default final stage; Debian bookworm-slim + single Rust binary)
docker build --target cpu -t pdf2csv-tables-rust:cpu .

# NVIDIA CUDA 12 + cuDNN image (dynamic ORT CUDA EP + FP32 layout model)
docker build --target cuda -t pdf2csv-tables-rust:cuda .

# AMD ROCm / MIGraphX image (dynamic ORT MIGraphX EP + FP32 layout model)
docker build --target rocm -t pdf2csv-tables-rust:rocm .
```

Customize pre-warmed models via build arguments:

```bash
# Pre-warm multiple OCR languages into the image for offline --lang auto
docker build --target cpu --build-arg PREWARM_LANGS="en de ru he ar" -t pdf2csv-tables-rust:multi .

# Skip layout ONNX pre-warming for ultra-minimal pure-digital PDF containers
docker build --target cpu --build-arg PREWARM_LAYOUT=0 -t pdf2csv-tables-rust:digital .
```

## Docker Compose Profiles

Place input files under `./data` and run:

```bash
docker compose --profile cpu  run --rm cpu  extract /data/report.pdf -o /data/out
docker compose --profile cuda run --rm cuda extract /data/report.pdf -o /data/out --device cuda
docker compose --profile rocm run --rm rocm extract /data/report.pdf -o /data/out --device rocm
```
