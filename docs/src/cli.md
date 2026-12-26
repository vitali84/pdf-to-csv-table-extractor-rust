# CLI Reference (`pdf2csv-tables`)

Check the installed binary version with `pdf2csv-tables --version` (`-V`).

## Common Extraction Commands

```bash
# Single PDF (digital, scanned, or hybrid/stamped)
pdf2csv-tables extract report.pdf -o output/

# Scanned PDF with automatic script detection across locally installed models
pdf2csv-tables extract scan.pdf --lang auto -o output/

# Single image, multi-frame TIFF, or folder of scans (merged in natural filename order)
pdf2csv-tables extract ./monthly_scans/ -o output/ --zip --utf8-bom

# Multiple image files treated as separate independent documents
pdf2csv-tables extract doc_a.png doc_b.png --separate-images -o output/

# European Excel-friendly CSV (semicolon delimiter, dot-decimal normalization, UTF-8 BOM, CWE-1236 guard)
pdf2csv-tables extract invoice.pdf \
  --delimiter ";" \
  --normalize-numbers european \
  --utf8-bom \
  --sanitize-formulas non_numeric \
  -o output/

# Tilted scan with auto-rotation, deskew, and diagnostic overlays
pdf2csv-tables extract scanned.pdf --pdf-mode embedded --deskew -o output/ --debug-dir debug_out/

# Fail with exit code 3 if verification gates fire (0 tables, dropped rows, low fill/confidence)
pdf2csv-tables extract scanned_ledger.pdf --lang auto --strict -o output/
```

## `extract` Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --output, --output-dir` | `output` | Directory for exported CSVs and `<stem>_manifest.json` |
| `--pages` | all | 1-indexed page/image ranges (e.g. `1-3,5,8-10`) |
| `--text-source` | `auto` | `auto` (native PDF text + OCR fallback), `ocr` (always RapidOCR), or `native` |
| `--layout` | `auto` | `auto` (skip layout ONNX on clean pure-digital bordered pages) or `always` (`PDF2CSV_LAYOUT`) |
| `--pdf-mode` | `render` | `render` (PDFium page render) or `embedded` (extract raw embedded scans) |
| `--fallback-render` / `--no-fallback-render` | `true` | Fall back to rendering when `--pdf-mode embedded` finds no raster scan |
| `--dpi` | `250` | Render DPI for PDF pages (`72`–`600`) |
| `--separate-images` | `false` | Treat multiple image arguments as independent documents instead of pages of one doc |
| `-m, --merge` | `schema` | Table grouping mode: `schema`, `none`, or `all` |
| `--deduplicate-headers` / `--keep-repeated-headers` | `true` | Strip or retain repeated headers when merging multi-page tables |
| `--header-similarity` | `0.85` | Minimum mean fuzzy header similarity (`0.0`–`1.0`) for schema merging |
| `-d, --device` | `auto` | Hardware accelerator: `auto`, `cpu`, `cuda`, `rocm`, `coreml`, or `directml` |
| `--gpu-id` | `0` | GPU device index when using CUDA, ROCm, or DirectML |
| `--strict-device` | `false` | Fail instead of falling back to CPU if the requested GPU EP is unavailable |
| `--borderless` / `--no-borderless` | `true` | Enable or disable whitespace-aligned borderless table detection |
| `--implicit-rows` / `--no-implicit-rows` | `true` | Split tall unruled bands inside bordered tables into individual rows |
| `--min-confidence` | `40` | Minimum OCR token confidence percentage (`0`–`100`) |
| `--auto-rotate` / `--no-auto-rotate` | `true` | Detect and correct 90°/180°/270° rotated scans via ONNX orientation classifier |
| `--deskew` / `--no-deskew` | `true` | Straighten slightly tilted scans before grid detection |
| `--denoise` / `--no-denoise` | `false` | Apply mild edge-preserving denoising for noisy photocopies |
| `--max-pages` | none | Maximum number of pages/images to process per input document |
| `--max-image-dim` | `3200` | Downscale oversized raw raster images to this longest-side cap (`0` disables) |
| `-j, --workers` | `0` | Parallel CPU page workers (`0` = auto up to 4, `1` = sequential, max `64`; `PDF2CSV_WORKERS`) |
| `-l, --lang` | `en` | OCR language spec (`auto`, `en`, `de`, `ru`, `he`, `ar`, `ja`, custom code; `PDF2CSV_LANG`) |
| `--lang-hint` | none | Language hint to disambiguate scripts when `--lang auto` is set |
| `--lang-dir` | user cache | Root directory for `rapidocr/`, `layout/`, `packs/`, and `runtime/` (`PDF2CSV_LANG_DIR`) |
| `--password` / `--password-file` | none | Decrypt password-protected PDFs (use `--password-file` to avoid argv exposure) |
| `--debug-dir` | none | Save annotated overlays highlighting detected tables and group IDs |
| `--debug-format` | `png` | Debug overlay image format: `png` or `jpeg` |
| `--debug-max-width` | none | Maximum pixel width for saved debug overlay images |
| `--max-debug-pages` | none | Maximum number of debug overlay pages written per document |
| `--zip` | `false` | Also write a `.zip` archive per input containing CSVs and manifest |
| `--utf8-bom` | `false` | Prepend UTF-8 BOM to CSV files for Excel compatibility |
| `--delimiter` | `,` | CSV field delimiter: `,`, `;`, `tab` (`\t`), or `|` |
| `--normalize-numbers` | `none` | Numeric formatting: `none` or `european` (`1.234,56` → `1234.56`) |
| `--sanitize-formulas` | `none` | CWE-1236 formula guard: `none`, `non_numeric`, or `strict` |
| `--manifest` / `--no-manifest` | `true` | Write `<stem>_manifest.json` alongside exported CSVs |
| `--strict` | `false` | Exit with code `3` if verification gates fire |
| `-q, --quiet` | `false` | Suppress progress bar and summary output on stdout |
| `--json` | `false` | Print extraction summary and records as JSON on stdout |

## Management & Diagnostic Subcommands

```bash
# Inspect CPUs, compiled EP features, detected GPUs, runtimes, layout models, and languages
pdf2csv-tables doctor
pdf2csv-tables doctor --json

# Manage native shared libraries (libpdfium, libonnxruntime)
pdf2csv-tables runtime status
pdf2csv-tables runtime install --variant cpu      # or cuda / migraphx
pdf2csv-tables runtime remove

# Manage orientation & visual layout ONNX models
pdf2csv-tables layout status
pdf2csv-tables layout install --variant auto      # or cpu / gpu / all
pdf2csv-tables layout remove

# Manage OCR language packs & custom ONNX recognition models
pdf2csv-tables languages list
pdf2csv-tables languages install de ru he ar ja
pdf2csv-tables languages add hy --model ./armenian_rec.onnx --dict ./armenian_keys.txt --name "Armenian"
pdf2csv-tables languages install ./custom_pack.zip
pdf2csv-tables languages remove hy
```

## Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Success |
| `1` | Runtime, I/O, PDF/image decode, missing runtime/model, or `--strict-device` error |
| `2` | Invalid CLI arguments, unsupported `--delimiter`, or out-of-range option value |
| `3` | `--strict` verification failure (`0` tables, dropped bordered grid rows, or low OCR fill/confidence) |

## Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `PDF2CSV_LANG` | Default `--lang` OCR language spec |
| `PDF2CSV_LANG_DIR` | Root cache directory (`DOCRECAST_LANG_DIR` honored as lower-priority fallback) |
| `PDF2CSV_LAYOUT` | Default `--layout` mode (`auto` or `always`) |
| `PDF2CSV_WORKERS` | Default `--workers` count (`0`–`64`) |
| `PDF2CSV_OFFLINE` | Set `1`/`true`/`yes` to forbid network downloads (`DOCRECAST_OFFLINE` lower-priority fallback) |
| `PDF2CSV_ORI_MODEL` | Override path to `pp_lcnet_doc_ori.onnx` |
| `PDF2CSV_LAYOUT_MODEL` | Override path to `docling_layout_egret_medium*.onnx` |
| `PDF2CSV_LAYOUT_BASE_URL` | Override HTTPS base URL for layout/orientation ONNX downloads |
| `PDFIUM_LIB_PATH` | Override path to local `libpdfium.so` / `libpdfium.dylib` / `pdfium.dll` |
| `ORT_DYLIB_PATH` | Override path to local `libonnxruntime.so` / `libonnxruntime.dylib` / `onnxruntime.dll` |
