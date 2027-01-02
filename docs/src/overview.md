# pdf-to-csv-table-extractor

<p class="lead">Standalone Rust library (<code>pdf_table_extractor</code>) and single-binary CLI (<code>pdf2csv-tables</code>) for extracting tables from digital PDFs, scanned PDFs, and raster images into schema-matched CSVs, ZIP bundles, Markdown, and JSON.</p>

Compiles to one native executable with constant-RAM page streaming and no Python, PyTorch, Java, Ghostscript, Poppler, Tesseract, or C++ OpenCV dependency.

<div class="quick-links">
  <a href="https://crates.io/crates/pdf-to-csv-table-extractor">crates.io</a>
  <span class="sep">·</span>
  <a href="https://docs.rs/pdf-to-csv-table-extractor">docs.rs API</a>
  <span class="sep">·</span>
  <a href="https://github.com/vitali84/pdf-to-csv-table-extractor-rust">GitHub</a>
  <span class="sep">·</span>
  <a href="https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/latest">Prebuilt binaries</a>
  <span class="sep">·</span>
  <a href="https://github.com/vitali84/pdf-to-csv-table-extactor">Python version</a>
  <span class="sep">·</span>
  <a href="https://tablecsv.com">tablecsv.com</a>
  <span class="sep">·</span>
  <a href="https://ocrdocx.com">ocrdocx.com (Word &amp; Searchable PDF)</a>
</div>

## Pipeline architecture

<div class="diagram-frame">
  <img class="diagram-light" src="images/pipeline-light.svg" alt="Pipeline architecture showing the streaming PDFium and image loader splitting between the zero-ML digital fast path and the ONNX orientation, visual layout, and ROI RapidOCR branch, converging into page-ordered schema merging and structured CSV exports" width="840" height="368" />
  <img class="diagram-dark" src="images/pipeline-dark.svg" alt="Pipeline architecture showing the streaming PDFium and image loader splitting between the zero-ML digital fast path and the ONNX orientation, visual layout, and ROI RapidOCR branch, converging into page-ordered schema merging and structured CSV exports" width="840" height="368" />
</div>

## Core capabilities

- **Zero-ML digital fast path:** Under `--layout auto`, clean bordered digital PDF pages read word coordinates directly from PDFium at 200 DPI grayscale with zero ONNX evaluations (up to 99 pages/s, 20 ms cold CLI runs, and 26%–55% lower peak RAM than Python).
- **Visual layout and orientation:** Scans, images, hybrid/stamped pages, borderless/booktabs tables, and broken `/ToUnicode` font maps route through compact ONNX orientation (`pp_lcnet_doc_ori.onnx`, 6.8 MB) and visual layout detection (`docling_layout_egret_medium`, 40.4 MB INT8 on CPU or 78.5 MB FP32 on GPU) to veto charts, photos, and multi-column prose.
- **51 OCR languages and native RTL:** Covers 51 languages across 15 RapidOCR language routes (12 ONNX models) plus built-in Hebrew (`he`, SVTRv2 INT8 CTC), with built-in Rust `unicode-bidi` and `arabic_reshaper` support for Arabic, Persian, Urdu, and Hebrew.
- **Homoglyph cleanup and strict checks:** Normalizes per-word mixed-script OCR homoglyphs (Cyrillic/Latin/Greek/fullwidth), tracks per-cell confidence, reconciles bordered-grid rows, and fails with exit code 3 under `--strict` when quality gates trigger.
- **Bounded streaming and cancellation:** Streams pages lazily across up to 4 CPU workers (1 on GPU) while preserving page order, enforces pixel and page bounds, and supports mid-page cancellation via `CancelCheck`.
- **Spreadsheet-ready exports:** Configurable delimiters (`,`, `;`, `tab`, `|`), European number normalization (`1.234,56` → `1234.56`), UTF-8 BOM, CWE-1236 formula sanitization (`none`, `non_numeric`, `strict`), ZIP archives, and JSON manifests.
