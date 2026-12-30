use std::path::{Path, PathBuf};

use image::codecs::png::PngEncoder;
use image::{ImageEncoder, Rgb, RgbImage};
use pdf_table_extractor::exporter::CsvExportOptions;
use pdf_table_extractor::languages::get_languages_dir;
use pdf_table_extractor::models::{
    DeviceMode, ExtractionConfig, LayoutMode, MergeMode, TextSourceMode,
};
use pdf_table_extractor::pdf_loader::pdfium_render::prelude::{
    PdfPageObjectsCommon, PdfPagePaperSize, PdfPageTextObject, PdfPoints, PdfRenderConfig,
};
use pdf_table_extractor::pdf_loader::{InputSource, bind_pdfium};
use pdf_table_extractor::{extract_pdf_tables, extract_tables};
use serde_json::Value;

fn samples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("samples")
}

fn layout_e2e_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("layout_e2e")
}

fn feature_e2e_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("feature_e2e")
}

fn models_and_runtime_ready() -> bool {
    if !samples_dir().is_dir()
        || !layout_e2e_dir().join("manifest.json").is_file()
        || !feature_e2e_dir().is_dir()
    {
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

fn read_json(path: &Path) -> Value {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed reading {}: {err}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|err| panic!("failed parsing {}: {err}", path.display()))
}

fn json_str_vec(val: &Value) -> Vec<String> {
    val.as_array()
        .expect("string array")
        .iter()
        .map(|v| v.as_str().expect("string").to_owned())
        .collect()
}

fn json_str_rows(val: &Value) -> Vec<Vec<String>> {
    val.as_array()
        .expect("rows array")
        .iter()
        .map(json_str_vec)
        .collect()
}

fn draw_hline(img: &mut RgbImage, x0: u32, x1: u32, y: u32, width: u32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    for dy in 0..width {
        let py = y + dy;
        if py >= h {
            break;
        }
        for px in x0..=x1.min(w.saturating_sub(1)) {
            img.put_pixel(px, py, color);
        }
    }
}

fn draw_vline(img: &mut RgbImage, x: u32, y0: u32, y1: u32, width: u32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    for dx in 0..width {
        let px = x + dx;
        if px >= w {
            break;
        }
        for py in y0..=y1.min(h.saturating_sub(1)) {
            img.put_pixel(px, py, color);
        }
    }
}

/// Render crisp Helvetica text onto a white `w x h` RGB canvas using PDFium (no external fonts).
fn render_helvetica_canvas(w: u32, h: u32, texts: &[(f32, f32, f32, String)]) -> RgbImage {
    let guard = bind_pdfium(None).expect("bind pdfium");
    let mut doc = guard.pdfium().create_new_pdf().expect("create pdf");
    let mut page = doc
        .pages_mut()
        .create_page_at_end(PdfPagePaperSize::Custom(
            PdfPoints::new(w as f32),
            PdfPoints::new(h as f32),
        ))
        .expect("create page");
    let font = doc.fonts_mut().helvetica();
    for (x, y_top, size_pt, text) in texts {
        let mut obj =
            PdfPageTextObject::new(&doc, text, font, PdfPoints::new(*size_pt)).expect("text obj");
        // PDF origin is bottom-left; convert top-down y to baseline y.
        let pdf_y = (h as f32) - *y_top - (*size_pt * 0.85);
        obj.translate(PdfPoints::new(*x), PdfPoints::new(pdf_y))
            .expect("translate");
        page.objects_mut().add_text_object(obj).expect("add text");
    }
    let render_cfg = PdfRenderConfig::new().set_fixed_size(w as i32, h as i32);
    page.render_with_config(&render_cfg)
        .expect("render page")
        .as_image()
        .expect("bitmap image")
        .into_rgb8()
}

#[test]
fn layout_e2e_manifest_assets_present() {
    let dir = layout_e2e_dir();
    if !dir.join("manifest.json").is_file() {
        return;
    }
    let entries = read_json(&dir.join("manifest.json"));
    let arr = entries.as_array().expect("manifest array");
    assert_eq!(arr.len(), 7);
    for entry in arr {
        let file = entry["file"].as_str().expect("file field");
        assert!(dir.join(file).is_file(), "missing layout asset {file}");
    }
}

#[test]
fn non_table_hard_cases_yield_zero_tables() {
    if !models_and_runtime_ready() {
        return;
    }
    let dir = layout_e2e_dir();
    for fixture_name in [
        "hard_01_two_col_prose.png",
        "hard_02_gridded_bar_chart.png",
        "hard_07_flowchart_diagram.png",
    ] {
        let res = extract_pdf_tables(
            dir.join(fixture_name),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                layout: LayoutMode::Auto,
                ocr_lang: "en".to_owned(),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));
        assert_eq!(res.layout_pages, 1, "{fixture_name}: layout_pages");
        assert!(res.raw_tables.is_empty(), "{fixture_name}: raw_tables");
        assert!(res.groups.is_empty(), "{fixture_name}: groups");
        assert!(res.warnings.is_empty(), "{fixture_name}: warnings");
    }
}

#[test]
fn hard_03_booktabs_financial_extracts_header_and_all_rows() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        layout_e2e_dir().join("hard_03_booktabs_financial.png"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("hard_03_booktabs_financial");
    assert_eq!(res.layout_pages, 1);
    assert_eq!(res.raw_tables.len(), 1);
    assert_eq!(res.groups.len(), 1);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    let tbl = &res.groups[0];
    assert!(tbl.schema.has_header);
    assert_eq!(
        tbl.headers(),
        ["Line Item", "FY 2026", "FY 2025", "FY 2024"]
    );
    assert_eq!(tbl.csv_rows().len(), 13);
    assert_eq!(
        tbl.rows,
        vec![
            vec!["Revenues", "", "", ""],
            vec!["Cloud Subscriptions", "$4,812.4", "$3,940.1", "$3,110.8"],
            vec!["Enterprise Licensing", "1,245.0", "1,198.5", "1,122.0"],
            vec!["Professional Services", "418.2", "389.6", "341.4"],
            vec!["Total Revenues", "$6,475.6", "$5,528.2", "$4,574.2"],
            vec!["Operating Expenses", "", "", ""],
            vec!["Cost of Revenue", "1,520.3", "1,340.0", "1,150.2"],
            vec!["Research & Development", "1,680.5", "1,412.8", "1,195.0"],
            vec!["Sales & Marketing", "1,310.2", "1,180.4", "1,025.6"],
            vec!["General & Administrative", "492.0", "458.1", "410.5"],
            vec![
                "Total Operating Expenses",
                "$5,003.0",
                "$4,391.3",
                "$3,781.3"
            ],
            vec!["Operating Income", "$1,472.6", "$1,136.9", "$792.9"],
        ]
    );
}

#[test]
fn hard_04_zebra_invoice_extracts_6_rows_without_bleed() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        layout_e2e_dir().join("hard_04_zebra_invoice.png"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("hard_04_zebra_invoice");
    assert_eq!(res.layout_pages, 1);
    assert_eq!(res.raw_tables.len(), 1);
    assert_eq!(res.groups.len(), 1);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    let tbl = &res.groups[0];
    assert!(tbl.schema.has_header);
    assert_eq!(
        tbl.headers(),
        [
            "Service Description",
            "SKU",
            "Qty",
            "Unit Price",
            "Line Total"
        ]
    );
    assert_eq!(
        tbl.rows,
        vec![
            vec![
                "Managed Kubernetes Cluster (EU-Central)",
                "K8S-PRO",
                "3",
                "$420.00",
                "$1,260.00"
            ],
            vec![
                "High-IOPS NVMe Block Storage (TB)",
                "NVME-1T",
                "12",
                "$85.00",
                "$1,020.00"
            ],
            vec![
                "Dedicated GPU Inference Node (L40S)",
                "GPU-L40",
                "2",
                "$1,150.00",
                "$2,300.00"
            ],
            vec![
                "Cross-Region Private Egress (TB)",
                "NET-EGR",
                "8",
                "$45.00",
                "$360.00"
            ],
            vec![
                "Enterprise 24/7 SLA Support Tier",
                "SUP-ENT",
                "1",
                "$600.00",
                "$600.00"
            ],
            vec![
                "Automated Compliance Audit Logging",
                "LOG-CMP",
                "4",
                "$90.00",
                "$360.00"
            ],
        ]
    );

    let csv_text = tbl.to_csv_string(&CsvExportOptions::default()).unwrap();
    let serialized_lower = format!("{}\n{csv_text}", tbl.title().unwrap_or("")).to_lowercase();
    assert!(!serialized_lower.contains("bill to"));
    assert!(!serialized_lower.contains("subtotal"));
}

#[test]
fn hard_05_boxed_page_frame_extracts_4_grade_rows() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        layout_e2e_dir().join("hard_05_boxed_page_frame.png"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("hard_05_boxed_page_frame");
    assert_eq!(res.layout_pages, 1);
    assert_eq!(res.raw_tables.len(), 1);
    assert_eq!(res.groups.len(), 1);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    let tbl = &res.groups[0];
    assert!(tbl.schema.has_header);
    assert_eq!(
        tbl.headers(),
        [
            "Grade",
            "Min Tensile (MPa)",
            "Yield Strength (MPa)",
            "Elongation (%)"
        ]
    );
    assert_eq!(
        tbl.rows,
        vec![
            vec!["8.8", "800", "640", "12"],
            vec!["9.8", "900", "720", "10"],
            vec!["10.9", "1040", "940", "9"],
            vec!["12.9", "1220", "1100", "8"],
        ]
    );
}

#[test]
fn hard_06_photo_and_small_kv_table_rejects_photo() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        layout_e2e_dir().join("hard_06_photo_and_small_kv_table.png"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("hard_06_photo_and_small_kv_table");
    assert_eq!(res.layout_pages, 1);
    assert_eq!(res.raw_tables.len(), 1);
    assert_eq!(res.groups.len(), 1);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    let tbl = &res.groups[0];
    assert!(tbl.schema.has_header);
    assert_eq!(tbl.headers(), ["Specimen Property", "Measured Value"]);
    assert_eq!(
        tbl.rows,
        vec![
            vec!["Housing Diameter", "1,420 mm"],
            vec!["Wall Thickness", "28.5 mm"],
            vec!["Surface Roughness (Ra)", "1.6 um"],
            vec!["Ultrasonic Weld Check", "PASS"],
            vec!["Operating Pressure", "14.2 bar"],
        ]
    );
}

#[test]
fn warn_report_pure_digital_fast_path_skips_layout() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        samples_dir().join("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            text_source: TextSourceMode::Auto,
            ..Default::default()
        },
    )
    .expect("warn_report");
    assert_eq!(res.total_pages, 16);
    assert_eq!(res.native_text_pages, 16);
    assert_eq!(res.ocr_pages, 0);
    assert_eq!(res.layout_pages, 0);
    assert_eq!(res.groups.len(), 2);
    let total_rows: usize = res.groups.iter().map(|g| g.rows.len()).sum();
    assert_eq!(total_rows, 643);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);
}

#[test]
fn lab_report_layout_auto_extracts_3_exact_tables() {
    if !models_and_runtime_ready() {
        return;
    }
    let res = extract_pdf_tables(
        feature_e2e_dir().join("lab_report_photos_charts_tables.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            text_source: TextSourceMode::Auto,
            ocr_lang: "en".to_owned(),
            workers: 1,
            deskew: true,
            borderless_tables: true,
            ..Default::default()
        },
    )
    .expect("lab_report");

    assert_eq!(res.total_pages, 4);
    assert_eq!(res.native_text_pages, 3);
    assert_eq!(res.ocr_pages, 1);
    assert_eq!(res.raw_tables.len(), 3);
    assert_eq!(res.groups.len(), 3);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    let agg = &res.groups[0];
    assert_eq!(agg.page_numbers(), vec![2]);
    assert_eq!(agg.title(), Some("AGGREGATE"));
    assert_eq!(agg.schema.num_columns, 7);
    assert_eq!(
        agg.rows,
        vec![
            vec!["1250", "Total sample mass", "", "", "", "", ""],
            vec!["Sieve", "Mass g.", "", "% Pass", "Spec Limits", "", ""],
            vec!["1", "0", "", "100", "100", "", "OK"],
            vec!["3/4", "21.5", "1.7", "98.3", "98", "90", "OK"],
            vec!["1/2", "162.4", "13.0", "85.3", "90", "70", "OK"],
            vec!["4", "388.2", "31.1", "54.2", "58", "42", "OK"],
            vec!["8", "240", "19.2", "35.0", "43", "29", "OK"],
            vec!["30", "332.5", "26.6", "8.4", "23", "10", "NC"],
            vec!["200", "101.2", "8.1", "0.3", "7", "2", "NC"],
        ]
    );

    let binder = &res.groups[1];
    assert_eq!(binder.page_numbers(), vec![2]);
    assert_eq!(binder.title(), Some("Binder Content"));
    assert!(!binder.schema.has_header);
    assert_eq!(binder.schema.num_columns, 2);
    assert_eq!(
        binder.rows,
        vec![
            vec!["Initial Mass", "1040"],
            vec!["Final Mass", "984.6"],
            vec!["Difference", "55.4"],
            vec!["AC Aggregate", "5.6"],
            vec!["AC Mixture", "5.3"],
        ]
    );

    let wtt = &res.groups[2];
    assert_eq!(wtt.page_numbers(), vec![4]);
    assert_eq!(wtt.title(), None);
    assert!(wtt.schema.has_header);
    assert_eq!(
        wtt.headers(),
        ["TSR", "Sample", "WTT - Passes", "WTT - Rut Depth"]
    );
    assert_eq!(
        wtt.rows,
        vec![
            vec!["1.40%", "72%", "3800", "10 mm"],
            vec!["1.60%", "64%", "6100", "10 mm"],
            vec!["1.80%", "61%", "6100", "8 mm"],
        ]
    );
}

#[test]
fn rotated_scans_layout_auto_exact_rotation_and_rows() {
    if !models_and_runtime_ready() {
        return;
    }
    let dir = feature_e2e_dir();
    let manifest = read_json(&dir.join("manifest.json"));
    let fixtures = &manifest["fixtures"];

    for (fixture_name, expected_deg) in [
        ("rotated_90_cw_scan.pdf", 270i32),
        ("rotated_180_upside_down_scan.pdf", 180i32),
        ("rotated_270_ccw_scan.pdf", 90i32),
    ] {
        let spec = &fixtures[fixture_name];
        let res = extract_pdf_tables(
            dir.join(fixture_name),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                layout: LayoutMode::Auto,
                ocr_lang: "auto".to_owned(),
                auto_rotate: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));
        assert_eq!(res.layout_pages, 1, "{fixture_name}: layout_pages");
        assert_eq!(
            res.rotated_pages.get(&1).copied(),
            Some(expected_deg),
            "{fixture_name}: rotated_pages"
        );
        assert_eq!(res.rotated_pages.len(), 1);
        assert_eq!(res.warnings.len(), 1, "{fixture_name}: {:?}", res.warnings);
        assert!(
            res.warnings[0].contains(&format!("Page 1: auto-rotated {expected_deg}°")),
            "{fixture_name}: warning {:?}",
            res.warnings
        );
        assert_eq!(res.groups.len(), 1, "{fixture_name}: group count");
        let tbl = &res.groups[0];
        assert_eq!(tbl.rows.len(), 4);
        assert_eq!(tbl.headers(), json_str_vec(&spec["headers"]).as_slice());
        assert_eq!(tbl.rows, json_str_rows(&spec["rows"]));
    }
}

#[test]
fn tall_scrolling_screenshot_e2e_merges_into_single_table() {
    if !models_and_runtime_ready() {
        return;
    }
    let w = 1100u32;
    let h = 4600u32;
    let col_xs = [60u32, 320, 620, 840, 1040];
    let row_h = 100u32;
    let top = 120u32;
    let n_data_rows = 40usize;
    let total_rows = n_data_rows + 1;
    let headers = ["Item", "Region", "Units", "Total"];
    let regions = ["North", "South", "East", "West"];

    let mut texts: Vec<(f32, f32, f32, String)> = Vec::new();
    for (c, &text) in headers.iter().enumerate() {
        texts.push((
            (col_xs[c] + 16) as f32,
            (top + 32) as f32,
            28.0,
            text.to_owned(),
        ));
    }
    let mut expected_rows: Vec<Vec<String>> = Vec::with_capacity(n_data_rows);
    for i in 1..=n_data_rows {
        let ry = (top + (i as u32) * row_h + 32) as f32;
        let vals = vec![
            format!("Item {i:02}"),
            regions[i % 4].to_owned(),
            (100 + i * 3).to_string(),
            format!("${}.00", 200 + i * 7),
        ];
        expected_rows.push(vals.clone());
        for (c, val) in vals.into_iter().enumerate() {
            texts.push(((col_xs[c] + 16) as f32, ry, 28.0, val));
        }
    }

    let mut img = render_helvetica_canvas(w, h, &texts);
    let bottom = top + (total_rows as u32) * row_h;
    let line_color = Rgb([40, 40, 40]);
    for r in 0..=total_rows {
        let y = top + (r as u32) * row_h;
        draw_hline(
            &mut img,
            col_xs[0],
            *col_xs.last().unwrap(),
            y,
            2,
            line_color,
        );
    }
    for &x in &col_xs {
        draw_vline(&mut img, x, top, bottom, 2, line_color);
    }

    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            image::ExtendedColorType::Rgb8,
        )
        .expect("encode png");

    let res = extract_tables(
        InputSource::Bytes {
            data: &png_bytes,
            filename_hint: Some("tall_scroll.png".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Auto,
            ocr_lang: "en".to_owned(),
            merge: MergeMode::Schema,
            max_image_dimension: Some(3200),
            ..Default::default()
        },
    )
    .expect("tall scrolling screenshot");

    assert_eq!(res.total_pages, 1);
    assert_eq!(
        res.ocr_pages, 1,
        "multi-strip page 1 must count as 1 unique OCR page"
    );
    assert!(
        res.raw_tables.len() >= 2,
        "expected sliced strips to produce >=2 raw tables, got {}",
        res.raw_tables.len()
    );
    assert_eq!(res.groups.len(), 1);
    let tbl = &res.groups[0];
    assert_eq!(tbl.headers(), headers);
    assert_eq!(tbl.rows, expected_rows);
}
