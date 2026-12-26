# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for pdf-to-csv-table-extractor (Rust native binary):
#   docker build --target cpu  -t pdf2csv-tables:cpu  .   (default)
#   docker build --target cuda -t pdf2csv-tables:cuda .   (NVIDIA CUDA 12 + cuDNN)
#   docker build --target rocm -t pdf2csv-tables:rocm .   (AMD ROCm / MIGraphX)

ARG RUST_IMAGE=rust:1-bookworm
ARG CUDA_BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
ARG ROCM_BASE_IMAGE=rocm/dev-ubuntu-24.04:6.2.4
ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1

# ---------------------------------------------------------------------------
# Builder stages (Rust static/dynamic single native binary)
# ---------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS builder-cpu

WORKDIR /build
COPY Cargo.toml Cargo.lock LICENSE THIRD_PARTY_NOTICES.md README.md ./
COPY src ./src
COPY benches ./benches

RUN cargo build --release --locked --no-default-features --bin pdf2csv-tables

FROM ${RUST_IMAGE} AS builder-gpu

WORKDIR /build
COPY Cargo.toml Cargo.lock LICENSE THIRD_PARTY_NOTICES.md README.md ./
COPY src ./src
COPY benches ./benches

RUN cargo build --release --locked --bin pdf2csv-tables

# ---------------------------------------------------------------------------
# Target 1: NVIDIA CUDA (dynamic ORT CUDA EP + CUDA 12 / cuDNN runtime)
# ---------------------------------------------------------------------------
FROM ${CUDA_BASE_IMAGE} AS cuda

ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1

LABEL org.opencontainers.image.title="pdf-to-csv-table-extractor-rust (CUDA)" \
      org.opencontainers.image.description="Fast, lightweight, standalone Rust CLI for PDF and image table extraction (NVIDIA CUDA)" \
      org.opencontainers.image.source="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.url="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.documentation="https://vitali84.github.io/pdf-to-csv-table-extractor-rust/" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgcc-s1 \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-gpu /build/target/release/pdf2csv-tables /usr/local/bin/pdf2csv-tables
COPY --from=builder-gpu /build/LICENSE /build/THIRD_PARTY_NOTICES.md /usr/share/licenses/pdf-to-csv-table-extractor/

RUN groupadd --gid 10001 pdf2csv \
    && useradd --uid 10001 --gid pdf2csv --create-home --shell /usr/sbin/nologin pdf2csv \
    && mkdir -p /opt/languages /data \
    && pdf2csv-tables --version \
    && pdf2csv-tables runtime install --variant cuda \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant all; fi \
    && chown -R pdf2csv:pdf2csv /opt/languages /data \
    && chmod -R a+rX /opt/languages

USER pdf2csv
WORKDIR /data
ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Target 2: AMD ROCm / MIGraphX (dynamic ORT MIGraphX EP)
# ---------------------------------------------------------------------------
FROM ${ROCM_BASE_IMAGE} AS rocm

ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1

LABEL org.opencontainers.image.title="pdf-to-csv-table-extractor-rust (ROCm)" \
      org.opencontainers.image.description="Fast, lightweight, standalone Rust CLI for PDF and image table extraction (AMD ROCm / MIGraphX)" \
      org.opencontainers.image.source="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.url="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.documentation="https://vitali84.github.io/pdf-to-csv-table-extractor-rust/" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=/opt/rocm \
    LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/lib64" \
    PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgcc-s1 \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-gpu /build/target/release/pdf2csv-tables /usr/local/bin/pdf2csv-tables
COPY --from=builder-gpu /build/LICENSE /build/THIRD_PARTY_NOTICES.md /usr/share/licenses/pdf-to-csv-table-extractor/

RUN groupadd --gid 10001 pdf2csv \
    && useradd --uid 10001 --gid pdf2csv --create-home --shell /usr/sbin/nologin pdf2csv \
    && mkdir -p /opt/languages /data \
    && pdf2csv-tables --version \
    && pdf2csv-tables runtime install --variant migraphx \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant all; fi \
    && chown -R pdf2csv:pdf2csv /opt/languages /data \
    && chmod -R a+rX /opt/languages

USER pdf2csv
WORKDIR /data
ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]

# ---------------------------------------------------------------------------
# Target 3: CPU (default final stage — minimal Debian slim image, no GPU drivers)
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS cpu

ARG PREWARM_LANGS=en
ARG PREWARM_LAYOUT=1

LABEL org.opencontainers.image.title="pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.description="Fast, lightweight, standalone Rust CLI for PDF and image table extraction (CPU)" \
      org.opencontainers.image.source="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.url="https://github.com/vitali84/pdf-to-csv-table-extractor-rust" \
      org.opencontainers.image.documentation="https://vitali84.github.io/pdf-to-csv-table-extractor-rust/" \
      org.opencontainers.image.licenses="MIT"

ENV PDF2CSV_LANG_DIR=/opt/languages

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgcc-s1 \
        libgomp1 \
        libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-cpu /build/target/release/pdf2csv-tables /usr/local/bin/pdf2csv-tables
COPY --from=builder-cpu /build/LICENSE /build/THIRD_PARTY_NOTICES.md /usr/share/licenses/pdf-to-csv-table-extractor/

RUN groupadd --gid 10001 pdf2csv \
    && useradd --uid 10001 --gid pdf2csv --create-home --shell /usr/sbin/nologin pdf2csv \
    && mkdir -p /opt/languages /data \
    && pdf2csv-tables --version \
    && pdf2csv-tables runtime install --variant cpu \
    && if [ -n "$PREWARM_LANGS" ]; then pdf2csv-tables languages install $PREWARM_LANGS; fi \
    && if [ "$PREWARM_LAYOUT" = "1" ]; then pdf2csv-tables layout install --variant cpu; fi \
    && chown -R pdf2csv:pdf2csv /opt/languages /data \
    && chmod -R a+rX /opt/languages

USER pdf2csv
WORKDIR /data
ENTRYPOINT ["pdf2csv-tables"]
CMD ["--help"]
