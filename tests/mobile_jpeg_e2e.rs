//! End-to-end regression suite for mobile/web JPEG table extraction and non-table negatives.

use std::collections::HashMap;
use std::path::PathBuf;

use pdf_table_extractor::extract_pdf_tables;
use pdf_table_extractor::languages::get_languages_dir;
use pdf_table_extractor::models::{DeviceMode, ExtractionConfig, LayoutMode};
use serde_json::Value;

fn mobile_jpeg_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("mobile_jpeg_e2e")
}

fn manifest_path() -> PathBuf {
    mobile_jpeg_dir().join("manifest.json")
}

fn load_manifest() -> Vec<Value> {
    let raw = std::fs::read_to_string(manifest_path()).expect("read mobile_jpeg_e2e manifest.json");
    serde_json::from_str(&raw).expect("parse mobile_jpeg_e2e manifest.json")
}

fn models_and_fixtures_ready() -> bool {
    if !manifest_path().is_file() {
        return false;
    }
    let lang_dir = get_languages_dir(None);
    let rapid = lang_dir.join("rapidocr");
    let layout = lang_dir.join("layout");
    rapid.join("PP-OCRv6_det_small.onnx").is_file()
        && rapid.join("PP-OCRv6_rec_small.onnx").is_file()
        && layout.join("pp_lcnet_doc_ori.onnx").is_file()
        && layout.join("docling_layout_egret_medium.onnx").is_file()
        && pdf_table_extractor::runtime::get_runtime_status(None)
            .iter()
            .all(|s| s.installed)
}

#[test]
fn mobile_jpeg_manifest_assets_present() {
    if !manifest_path().is_file() {
        return;
    }
    let entries = load_manifest();
    assert_eq!(entries.len(), 7);
    let dir = mobile_jpeg_dir();
    for entry in &entries {
        let file = entry["file"].as_str().expect("file field");
        assert!(dir.join(file).is_file(), "missing mobile JPEG asset {file}");
    }
}

#[test]
fn mobile_jpeg_positive_fixtures_extract_expected_tables() {
    if !models_and_fixtures_ready() {
        return;
    }
    let dir = mobile_jpeg_dir();
    let entries: HashMap<String, Value> = load_manifest()
        .into_iter()
        .map(|e| (e["file"].as_str().expect("file").to_owned(), e))
        .collect();

    let cfg = ExtractionConfig {
        device: DeviceMode::Cpu,
        layout: LayoutMode::Auto,
        ocr_lang: "auto".to_owned(),
        borderless_tables: true,
        auto_rotate: true,
        ..Default::default()
    };

    for fixture_name in [
        "thermal_receipt_photo.jpg",
        "invoice_2col_borderless.jpg",
        "tight_crop_borderless_2col.jpg",
        "mobile_app_expense_cards.jpg",
        "desk_photo_borderless_3col.jpg",
    ] {
        let spec = &entries[fixture_name];
        let res = extract_pdf_tables(dir.join(fixture_name), &cfg)
            .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));

        assert_eq!(res.layout_pages, 1, "{fixture_name}: layout_pages");
        assert_eq!(
            res.groups.len(),
            spec["expected_tables"].as_u64().unwrap() as usize,
            "{fixture_name}: expected_tables"
        );
        assert_eq!(
            res.ocr_invoked_pages, 1,
            "{fixture_name}: ocr_invoked_pages"
        );
        assert!(
            !res.layout_label_counts.is_empty(),
            "{fixture_name}: layout_label_counts"
        );

        let tbl = &res.groups[0];
        assert_eq!(
            tbl.schema.num_columns,
            spec["expected_cols"].as_u64().unwrap() as usize,
            "{fixture_name}: expected_cols"
        );
        let all_rows = tbl.csv_rows();
        assert!(
            all_rows.len() >= spec["min_rows"].as_u64().unwrap() as usize,
            "{fixture_name}: got {} rows < min {}",
            all_rows.len(),
            spec["min_rows"]
        );

        if let Some(expected_headers) = spec.get("expected_headers").and_then(Value::as_array) {
            let expected: Vec<&str> = expected_headers
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(tbl.schema.headers, expected, "{fixture_name}: headers");
        }

        let flat_rows: Vec<Vec<String>> = all_rows
            .iter()
            .map(|row| row.iter().map(|c| c.trim().to_owned()).collect())
            .collect();
        if let Some(pairs) = spec.get("must_contain_pairs").and_then(Value::as_array) {
            for pair in pairs {
                let left = pair[0].as_str().unwrap();
                let right = pair[1].as_str().unwrap();
                assert!(
                    flat_rows.iter().any(|row| {
                        row.first().is_some_and(|c| c.contains(left))
                            && row.last().is_some_and(|c| c.contains(right))
                    }),
                    "{fixture_name}: expected pair ({left:?}, {right:?}) not found in {flat_rows:?}"
                );
            }
        }
    }
}

#[test]
fn mobile_jpeg_two_col_article_negative_yields_zero_tables() {
    if !models_and_fixtures_ready() {
        return;
    }
    let res = extract_pdf_tables(
        mobile_jpeg_dir().join("non_table_two_col_article.jpg"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "auto".to_owned(),
            borderless_tables: true,
            auto_rotate: true,
            ..Default::default()
        },
    )
    .expect("non_table_two_col_article.jpg");

    assert_eq!(res.layout_pages, 1);
    assert_eq!(res.ocr_invoked_pages, 0);
    assert!(res.layout_label_counts.get("text").copied().unwrap_or(0) >= 2);
    assert!(res.raw_tables.is_empty());
    assert!(res.groups.is_empty());
}

#[test]
fn mobile_jpeg_noisy_prose_note_photo_negative_yields_zero_tables() {
    if !models_and_fixtures_ready() {
        return;
    }
    let res = extract_pdf_tables(
        mobile_jpeg_dir().join("non_table_prose_note_photo.jpg"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "auto".to_owned(),
            borderless_tables: true,
            auto_rotate: true,
            ..Default::default()
        },
    )
    .expect("non_table_prose_note_photo.jpg");

    assert_eq!(res.layout_pages, 1);
    assert!(res.raw_tables.is_empty());
    assert!(res.groups.is_empty());
}
