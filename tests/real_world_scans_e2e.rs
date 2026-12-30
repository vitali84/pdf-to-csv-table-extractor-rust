//! End-to-end regression suite using real-world public internet scans, photos, and scanned PDFs.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use pdf_table_extractor::extract_pdf_tables;
use pdf_table_extractor::languages::{get_languages_dir, list_languages};
use pdf_table_extractor::models::{DeviceMode, ExtractionConfig, LayoutMode};
use serde_json::Value;

fn real_scans_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("real_world_scans")
}

fn manifest_path() -> PathBuf {
    real_scans_dir().join("manifest.json")
}

fn load_manifest() -> Vec<Value> {
    let raw =
        std::fs::read_to_string(manifest_path()).expect("read real_world_scans manifest.json");
    serde_json::from_str(&raw).expect("parse real_world_scans manifest.json")
}

fn is_expected_lang_available(expected_lang: Option<&str>) -> bool {
    match expected_lang {
        None | Some("en") => true,
        Some(code) => list_languages(None)
            .into_iter()
            .any(|s| s.code == code && s.installed),
    }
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

/// Wrap an image file losslessly into a 1-page image-only PDF scaled for `dpi`.
fn wrap_image_as_scanned_pdf(src_image: &Path, dst_pdf: &Path, dpi: u32) {
    let rgb = image::open(src_image)
        .unwrap_or_else(|e| panic!("open {}: {e}", src_image.display()))
        .to_rgb8();
    let (w, h) = rgb.dimensions();
    let w_pt = f64::from(w) * 72.0 / f64::from(dpi);
    let h_pt = f64::from(h) * 72.0 / f64::from(dpi);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(rgb.as_raw()).expect("zlib compress rgb");
    let compressed = enc.finish().expect("zlib finish");

    let content = format!("q {w_pt:.4} 0 0 {h_pt:.4} 0 0 cm /Im0 Do Q\n");

    let mut pdf = Vec::<u8>::with_capacity(compressed.len() + 2048);
    pdf.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

    let mut offsets = vec![0usize];

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w_pt:.4} {h_pt:.4}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        )
        .as_bytes(),
    );

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "4 0 obj\n<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {} >>\nstream\n",
            compressed.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&compressed);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Length {} >>\nstream\n{content}endstream\nendobj\n",
            content.len()
        )
        .as_bytes(),
    );

    let xref_offset = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            offsets.len()
        )
        .as_bytes(),
    );

    std::fs::write(dst_pdf, &pdf).unwrap_or_else(|e| panic!("write {}: {e}", dst_pdf.display()));
}

#[test]
fn real_world_scans_manifest_assets_present() {
    if !manifest_path().is_file() {
        return;
    }
    let entries = load_manifest();
    assert_eq!(entries.len(), 12);
    let dir = real_scans_dir();
    assert!(dir.join("SOURCES.md").is_file());
    for entry in &entries {
        let file = entry["file"].as_str().expect("file field");
        assert!(dir.join(file).is_file(), "missing real-world asset {file}");
    }
}

#[test]
fn real_world_positive_scans_extract_expected_tables() {
    if !models_and_fixtures_ready() {
        return;
    }
    let dir = real_scans_dir();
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
        "inet_korean_receipt_scan.jpg",
        "inet_cam_swiss_receipt.jpg",
        "inet_german_invoice_1948.jpg",
        "inet_wikimedia_invoice_receipt.png",
        "inet_proforma_invoice_scan.jpg",
        "inet_airline_timetable_scan.jpg",
        "inet_wikimedia_parcelforce_invoice_scan.pdf",
    ] {
        let spec = &entries[fixture_name];
        let expected_lang = spec.get("expected_lang").and_then(Value::as_str);
        if !is_expected_lang_available(expected_lang) {
            eprintln!("skipping {fixture_name}: OCR script pack {expected_lang:?} not installed");
            continue;
        }
        let res = extract_pdf_tables(dir.join(fixture_name), &cfg)
            .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));

        assert_eq!(res.layout_pages, 1, "{fixture_name}: layout_pages");
        assert_eq!(
            res.ocr_invoked_pages, 1,
            "{fixture_name}: ocr_invoked_pages"
        );
        assert!(
            res.ocr_token_count >= 4,
            "{fixture_name}: ocr_token_count={}",
            res.ocr_token_count
        );
        if matches!(
            fixture_name,
            "inet_korean_receipt_scan.jpg"
                | "inet_cam_swiss_receipt.jpg"
                | "inet_german_invoice_1948.jpg"
        ) {
            assert_eq!(
                res.zero_table_fallback_pages, 1,
                "{fixture_name}: zero_table_fallback_pages"
            );
        }
        let min_tables = spec["min_tables"].as_u64().unwrap() as usize;
        let min_groups = spec
            .get("min_groups")
            .and_then(Value::as_u64)
            .map_or(min_tables, |v| v as usize);
        assert!(
            res.groups.len() >= min_groups,
            "{fixture_name}: got {} groups < min_groups {min_groups}",
            res.groups.len(),
        );
        assert!(
            res.raw_tables.len() >= min_tables,
            "{fixture_name}: got {} raw_tables < min_tables {min_tables}",
            res.raw_tables.len(),
        );
        let grouped_sources: usize = res.groups.iter().map(|g| g.sources.len()).sum();
        assert!(
            grouped_sources >= min_tables,
            "{fixture_name}: got {grouped_sources} grouped sources < min_tables {min_tables}",
        );
        if let Some(expected_lang) = spec.get("expected_lang").and_then(Value::as_str) {
            assert_eq!(
                res.detected_ocr_lang.as_deref(),
                Some(expected_lang),
                "{fixture_name}: detected_ocr_lang"
            );
        }

        let max_rows = res
            .groups
            .iter()
            .map(|g| g.csv_rows().len())
            .max()
            .unwrap_or(0);
        let max_cols = res
            .groups
            .iter()
            .map(|g| g.schema.num_columns)
            .max()
            .unwrap_or(0);
        let min_rows = spec["min_rows"].as_u64().unwrap() as usize;
        let min_cols = spec["min_cols"].as_u64().unwrap() as usize;
        assert!(
            max_rows >= min_rows,
            "{fixture_name}: max_rows={max_rows} < {min_rows}"
        );
        assert!(
            max_cols >= min_cols,
            "{fixture_name}: max_cols={max_cols} < {min_cols}"
        );

        let all_text = res
            .groups
            .iter()
            .flat_map(|g| g.csv_rows())
            .map(|row| row.join(" | "))
            .collect::<Vec<_>>()
            .join("\n");
        if let Some(subs) = spec
            .get("must_contain_substrings")
            .and_then(Value::as_array)
        {
            for sub in subs {
                let expected = sub.as_str().unwrap();
                assert!(
                    all_text.contains(expected),
                    "{fixture_name}: expected substring {expected:?} not found in:\n{all_text}"
                );
            }
        }
    }
}

#[test]
fn real_world_negative_scans_yield_zero_tables() {
    if !models_and_fixtures_ready() {
        return;
    }
    let dir = real_scans_dir();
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
        "inet_archive_von_neumann_letter_scan.pdf",
        "inet_archive_war_dept_memo_scan.pdf",
        "inet_usda_water_quality_p3.pdf",
        "inet_belarus_letter_1992.webp",
        "inet_stouffers_menu_scan.jpg",
    ] {
        let spec = &entries[fixture_name];
        let expected_lang = spec.get("expected_lang").and_then(Value::as_str);
        if !is_expected_lang_available(expected_lang) {
            eprintln!("skipping {fixture_name}: OCR script pack {expected_lang:?} not installed");
            continue;
        }
        let res = extract_pdf_tables(dir.join(fixture_name), &cfg)
            .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));

        assert_eq!(res.layout_pages, 1, "{fixture_name}: layout_pages");
        assert!(res.raw_tables.is_empty(), "{fixture_name}: raw_tables");
        assert!(res.groups.is_empty(), "{fixture_name}: groups");
        if spec.get("expect_ocr_zero").and_then(Value::as_bool) == Some(true) {
            assert_eq!(
                res.ocr_invoked_pages, 0,
                "{fixture_name}: ocr_invoked_pages"
            );
        }
    }
}

#[test]
fn real_world_jpeg_and_scanned_pdf_use_same_flow_parity() {
    if !models_and_fixtures_ready() {
        return;
    }
    let dir = real_scans_dir();
    let entries: HashMap<String, Value> = load_manifest()
        .into_iter()
        .map(|e| (e["file"].as_str().expect("file").to_owned(), e))
        .collect();
    let tmp = tempfile::tempdir().expect("tempdir");

    let cfg = ExtractionConfig {
        device: DeviceMode::Cpu,
        layout: LayoutMode::Auto,
        ocr_lang: "auto".to_owned(),
        borderless_tables: true,
        auto_rotate: true,
        ..Default::default()
    };

    for fixture_name in [
        "inet_korean_receipt_scan.jpg",
        "inet_cam_swiss_receipt.jpg",
        "inet_german_invoice_1948.jpg",
    ] {
        let spec = &entries[fixture_name];
        let expected_lang = spec.get("expected_lang").and_then(Value::as_str);
        if !is_expected_lang_available(expected_lang) {
            eprintln!("skipping {fixture_name}: OCR script pack {expected_lang:?} not installed");
            continue;
        }
        let src_jpg = dir.join(fixture_name);
        let stem = src_jpg.file_stem().unwrap().to_string_lossy();
        let wrapped_pdf = tmp.path().join(format!("{stem}_scan.pdf"));
        wrap_image_as_scanned_pdf(&src_jpg, &wrapped_pdf, cfg.dpi);

        let res_jpg = extract_pdf_tables(&src_jpg, &cfg)
            .unwrap_or_else(|e| panic!("{fixture_name} jpg failed: {e}"));
        let res_pdf = extract_pdf_tables(&wrapped_pdf, &cfg)
            .unwrap_or_else(|e| panic!("{fixture_name} wrapped pdf failed: {e}"));

        assert_eq!(res_pdf.layout_pages, 1, "{fixture_name}: pdf layout_pages");
        assert_eq!(res_jpg.layout_pages, 1, "{fixture_name}: jpg layout_pages");
        assert_eq!(
            res_pdf.ocr_invoked_pages, 1,
            "{fixture_name}: pdf ocr_invoked_pages"
        );
        assert_eq!(
            res_jpg.ocr_invoked_pages, 1,
            "{fixture_name}: jpg ocr_invoked_pages"
        );
        assert_eq!(
            res_pdf.zero_table_fallback_pages, 1,
            "{fixture_name}: pdf zero_table_fallback_pages"
        );
        assert_eq!(
            res_jpg.zero_table_fallback_pages, 1,
            "{fixture_name}: jpg zero_table_fallback_pages"
        );
        let expected_lang = spec["expected_lang"].as_str().unwrap();
        assert_eq!(res_pdf.detected_ocr_lang.as_deref(), Some(expected_lang));
        assert_eq!(res_jpg.detected_ocr_lang.as_deref(), Some(expected_lang));
        assert!(res_pdf.groups.len() >= spec["min_tables"].as_u64().unwrap() as usize);

        let max_rows = res_pdf
            .groups
            .iter()
            .map(|g| g.csv_rows().len())
            .max()
            .unwrap_or(0);
        let max_cols = res_pdf
            .groups
            .iter()
            .map(|g| g.schema.num_columns)
            .max()
            .unwrap_or(0);
        assert!(max_rows >= spec["min_rows"].as_u64().unwrap() as usize);
        assert!(max_cols >= spec["min_cols"].as_u64().unwrap() as usize);

        let pdf_text = res_pdf
            .groups
            .iter()
            .flat_map(|g| g.csv_rows())
            .map(|row| row.join(" | "))
            .collect::<Vec<_>>()
            .join("\n");
        if let Some(subs) = spec
            .get("must_contain_substrings")
            .and_then(Value::as_array)
        {
            for sub in subs {
                let expected = sub.as_str().unwrap();
                assert!(
                    pdf_text.contains(expected),
                    "{fixture_name} wrapped PDF: expected substring {expected:?} not found in:\n{pdf_text}"
                );
            }
        }
    }
}
