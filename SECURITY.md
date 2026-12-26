# Security Policy

## Supported Versions

Security fixes are released on the latest minor release line on [crates.io](https://crates.io/crates/pdf-to-csv-table-extractor):

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Do not open public GitHub issues for security vulnerabilities. Report them privately via GitHub Security Advisories:

- Private advisory: https://github.com/vitali84/pdf-to-csv-table-extractor-rust/security/advisories/new

Include:
- A description of the vulnerability and its impact.
- Minimal reproduction steps or a redacted sample input.
- Affected crate version, Rust toolchain version, OS/architecture, enabled Cargo features, and execution mode (`auto`, `ocr`, `native`, or custom language pack).

### Response Process

- **Acknowledgment:** Within 3 business days.
- **Triage & fix:** Confirmed vulnerabilities are patched and published to crates.io.
- **Disclosure:** Coordinated after a fixed release is available on crates.io.

## Security Model

`pdf-to-csv-table-extractor` runs locally and offline:

- **No telemetry or external API calls:** Documents never leave the host. Network requests happen only when downloading uncached native runtimes (`libpdfium`, `libonnxruntime`), base visual layout/orientation ONNX models (`pp_lcnet_doc_ori.onnx`, `docling_layout_egret_medium*.onnx`), or RapidOCR/Hebrew language models on first use or via `pdf2csv-tables runtime|layout|languages install`. `--lang auto` probes only locally installed OCR packs and never initiates network downloads during extraction.
- **Verified downloads & offline mode:** All automatic runtime and model downloads enforce HTTPS URLs (rejecting HTTPS→HTTP redirect downgrades), streaming byte caps, cross-platform atomic `.part` staging, and pinned SHA-256 checksum verification before replacing target files. Set `PDF2CSV_OFFLINE=1` (or the lower-priority `DOCRECAST_OFFLINE=1` compatibility fallback) to forbid any network requests at runtime, or supply explicit local paths via `PDFIUM_LIB_PATH`, `ORT_DYLIB_PATH`, `PDF2CSV_LAYOUT_MODEL`, and `PDF2CSV_ORI_MODEL`. `DOCRECAST_LANG_DIR` is likewise honored as a lower-priority fallback when `PDF2CSV_LANG_DIR` is unset.
- **Archive & language pack validation:** Runtime archive extraction and custom `.zip`/folder language pack installs enforce Zip-Slip / path-traversal containment, reject absolute paths and symlinks, bound entry counts and uncompressed byte sizes, validate pack codes and manifest paths, and perform atomic swaps.
- **Resource bounds:** Enforces configurable `max_pages`, `max_page_pixels`, `max_total_pixels`, and `max_image_dimension` (default `3200 px`) limits against oversized inputs and decompression bombs.
- **CSV formula escaping (CWE-1236):** Optional `FormulaGuardMode::NonNumeric` or `FormulaGuardMode::Strict` (CLI `--sanitize-formulas`) prefixes spreadsheet formula triggers (`=`, `+`, `-`, `@`, `\t`, `\r`, including cell-reference lookalikes like `-EUR100` and `-$A$1`) while preserving plain signed global numbers and currencies in `non_numeric` mode.
- **Dependency supply chain:** Crate licenses, advisories, banned sources, and wildcard dependencies are audited in CI via `cargo-deny` (`deny.toml`).
