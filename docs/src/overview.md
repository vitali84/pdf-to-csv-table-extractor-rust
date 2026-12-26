# pdf-to-csv-table-extractor (Rust)

Fast, lightweight, standalone Rust library (`pdf_table_extractor`) and native CLI (`pdf2csv-tables`) for extracting tables from digital PDFs, scanned PDFs, and raster images into schema-matched CSVs, ZIP archives, Markdown tables, JSON, and structured records — compiled to a single native binary with **low memory usage, constant-RAM streaming, and no Python, PyTorch, Java, Ghostscript, Poppler, Tesseract, or C++ OpenCV required**.

- **Crate:** [crates.io/crates/pdf-to-csv-table-extractor](https://crates.io/crates/pdf-to-csv-table-extractor)
- **Rust API Reference:** [docs.rs/pdf-to-csv-table-extractor](https://docs.rs/pdf-to-csv-table-extractor)
- **Source & Prebuilt Binaries:** [github.com/vitali84/pdf-to-csv-table-extractor-rust](https://github.com/vitali84/pdf-to-csv-table-extractor-rust)
- **Sibling Python Implementation:** [GitHub](https://github.com/vitali84/pdf-to-csv-table-extactor) · [PyPI](https://pypi.org/project/pdf-to-csv-table-extractor/) · [Read the Docs](https://pdf-to-csv-table-extactor.readthedocs.io/en/latest/)
- **Web Frontend:** [tablecsv.com](https://tablecsv.com) · [tablecsv.com/blog](https://tablecsv.com/blog)

## Pipeline Architecture

```text
Input (PDF / images / folder / bytes)
  │
  ▼
1. Streaming Loader (dynamic PDFium + EXIF-aware image decoder + tall-image vertical slicing)
  │  Bounded parallel window (--workers 0 = auto up to 4 CPU workers, 1 on GPU)
  ▼
2. Fast Path vs. Layout Gate (--layout auto | always)
  ├── Pure-Digital Bordered PDF ──▶ 200 DPI grayscale pure-Rust grid + PDFium word boxes (0 ms ONNX)
  ├── Blank Scan ─────────────────▶ Immediate skip
  └── Scans / Images / Hybrid / Borderless / Broken CMap
        ├── 2a. ONNX Orientation (pp_lcnet_doc_ori.onnx, ~6.8 MB, 0°/90°/180°/270°)
        ├── 2b. ONNX Visual Layout (docling-layout-egret-medium: 40.4 MB INT8 CPU / 78.5 MB FP32 GPU)
        └── 3.  ROI-Scoped Pure-Rust Grid + Per-ROI Native-to-OCR Fallback (RapidOCR / Hebrew SVTRv2)
  │
  ▼
4. Page-Ordered Schema & Merge Engine (stacked headers, captions, continuations, homoglyph cleanup)
  │
  ▼
5. Outputs: Per-schema CSVs, ZIP bundles, JSON manifests, Markdown, structured records, debug overlays
```

## Key Capabilities

- **Zero-ML digital fast path (`--layout auto`):** Clean pure-digital bordered PDF pages extract directly from the PDF text layer via PDFium at up to **99 pages/s** (`20 ms` cold CLI runs, **26%–55% lower peak RAM** than Python) with `0` visual layout evaluations.
- **51 built-in OCR languages + native RTL:** Covers 51 languages across 15 RapidOCR language routes (12 ONNX models) plus built-in Hebrew (`he`, SVTRv2 INT8 CTC), with built-in Rust `unicode-bidi` + `arabic_reshaper` support for all 4 RTL scripts (`ar`, `fa`, `ur`, `he`).
- **OCR homoglyph cleanup & strict verification:** Per-word mixed-script homoglyph normalization (`Cyrillic ↔ Latin`, `Greek ↔ Latin`, `Greek ↔ Cyrillic`, fullwidth Latin), per-cell OCR confidence tracking, bordered-grid row reconciliation, and `--strict` verification (exit code `3`).
- **Constant-RAM streaming & cooperative cancellation:** Lazy page streaming with configurable `max_pages`, `max_page_pixels`, `max_total_pixels`, and `max_image_dimension` bounds plus mid-page `CancelCheck` support.
- **CSV-ready exports:** Configurable delimiters (`,`, `;`, `tab`, `|`), European number normalization (`1.234,56` → `1234.56`), UTF-8 BOM, CWE-1236 formula sanitization (`none`, `non_numeric`, `strict`), ZIP bundles, and JSON manifests.
