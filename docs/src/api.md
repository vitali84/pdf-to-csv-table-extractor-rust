# Rust Library API (`pdf_table_extractor`)

For full type and function signatures, see the generated API documentation on [docs.rs/pdf-to-csv-table-extractor](https://docs.rs/pdf-to-csv-table-extractor).

## Quick Start

```rust
use pdf_table_extractor::{
    DeviceMode, ExtractionConfig, FormulaGuardMode, InputSource, LayoutMode, NumberFormatMode,
    TextSourceMode, extract_tables,
};

fn main() -> pdf_table_extractor::Result<()> {
    let config = ExtractionConfig {
        text_source: TextSourceMode::Auto,
        layout: LayoutMode::Auto,
        device: DeviceMode::Auto,
        ocr_lang: "auto".to_owned(),
        csv_delimiter: ',',
        normalize_numbers: NumberFormatMode::None,
        formula_guard: FormulaGuardMode::NonNumeric,
        ..ExtractionConfig::default()
    };

    let result = extract_tables(InputSource::Path("report.pdf".into()), &config)?;
    println!(
        "groups={} native={}p ocr={}p layout={}p",
        result.groups.len(),
        result.native_text_pages,
        result.ocr_pages,
        result.layout_pages,
    );

    for group in &result.groups {
        let _records = group.to_records();   // Vec<BTreeMap<String, String>>
        let _columns = group.to_columns();   // BTreeMap<String, Vec<String>>
        let _markdown = group.to_markdown(); // GFM table string
        let _json = group.to_json(true)?;
    }

    // Passing `None` inherits delimiter, number format, UTF-8 BOM, and formula_guard from `config`.
    result.export_csvs("output", None)?;
    Ok(())
}
```

## Input Sources (`InputSource`)

`extract_tables` accepts:
- `InputSource::Path(PathBuf)` — single PDF file, single raster image (`.png`, `.jpg`, `.jpeg`, `.webp`, `.tif`, `.tiff`, `.bmp`), or directory of images
- `InputSource::Paths(Vec<PathBuf>)` — ordered list of images treated as pages of one document
- `InputSource::Bytes(&[u8])` — raw in-memory PDF or raster image bytes (convenient for HTTP services and S3/blob pipelines)

## Progress Callbacks & Cooperative Cancellation

Use `extract_tables_with_progress` or `extract_tables_with_cancel` for long multi-page jobs:

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use pdf_table_extractor::{ExtractionConfig, InputSource, extract_tables_with_cancel};

fn run_with_cancel(path: &str, cancelled: Arc<AtomicBool>) -> pdf_table_extractor::Result<()> {
    let config = ExtractionConfig::default();
    let check = move || cancelled.load(Ordering::Relaxed);
    let result = extract_tables_with_cancel(
        InputSource::Path(path.into()),
        &config,
        |done, total, label| eprintln!("[{done}/{total}] {label}"),
        Some(&check),
    )?;
    println!("Extracted {} logical table(s)", result.groups.len());
    Ok(())
}
```

When the cancel closure returns `true`, extraction aborts cleanly mid-page and returns `Err(PdfToCsvError::Cancelled)`.

## Exporting CSVs, ZIPs, and Customizing Output

- `result.export_csvs(dir, None)` writes one RFC 4180 CSV per logical `TableGroup` plus `<stem>_manifest.json`, inheriting `csv_delimiter`, `normalize_numbers`, `utf8_bom`, and `formula_guard` from `ExtractionConfig`.
- `result.export_zip(zip_path, None)` writes a `.zip` bundle atomically.
- `export_result_zip_bytes(&result, &opts)` returns an in-memory `Vec<u8>` ZIP archive without touching disk.
- `group.to_csv_string(&csv_opts)` / `group.to_markdown()` / `group.to_records()` / `group.to_json(true)` serialize individual table groups directly.

## Managing Runtimes, Layout Models, and Languages Programmatically

- Hardware & runtime probing: `probe_hardware`, `resolve_accelerator`, `install_runtimes`, `get_runtime_status`, `init_ort_once`.
- Layout ONNX management: `install_layout_models`, `get_layout_status`, `remove_layout_models`.
- Language packs: `list_languages`, `install_language`, `add_custom_language`, `install_language_pack_from_path`, `remove_language`.
