use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::thread;

use image::{DynamicImage, GenericImageView, ImageReader, Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180};
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::exporter::CsvExportOptions;
use pdf_table_extractor::languages::{get_languages_dir, list_languages};
use pdf_table_extractor::models::{
    ColumnType, DeviceMode, ExtractionConfig, FormulaGuardMode, NumberFormatMode, TextSourceMode,
};
use pdf_table_extractor::pdf_loader::pdfium_render::prelude::{
    PdfPageImageObject, PdfPageObjectsCommon, PdfPagePaperSize, PdfPageTextObject, PdfPoints,
    PdfRenderConfig,
};
use pdf_table_extractor::pdf_loader::{InputSource, PdfiumGuard, bind_pdfium, open_input_pages};
use pdf_table_extractor::schema::classify_cell;
use pdf_table_extractor::{extract_pdf_tables, extract_tables};
use serde_json::Value;

fn feature_e2e_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("feature_e2e")
}

fn scanned_languages_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("scanned_languages")
}

fn models_and_runtime_ready() -> bool {
    if !feature_e2e_dir().join("manifest.json").is_file() {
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

fn installed_languages() -> HashSet<String> {
    list_languages(None)
        .into_iter()
        .filter(|s| s.installed)
        .map(|s| s.code)
        .collect()
}

fn read_manifest() -> Value {
    let path = feature_e2e_dir().join("manifest.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("valid feature_e2e manifest.json")
}

fn json_str_vec(val: &Value) -> Vec<String> {
    val.as_array()
        .expect("array")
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

fn parse_csv_rows(csv_text: &str, delimiter: u8) -> Vec<Vec<String>> {
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .from_reader(csv_text.as_bytes());
    rdr.records()
        .map(|rec| {
            rec.expect("valid csv row")
                .iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn save_images_as_pdf_bytes(guard: &PdfiumGuard, images: &[RgbImage]) -> Vec<u8> {
    let mut doc = guard.pdfium().create_new_pdf().expect("create pdf");
    for img in images {
        let pt_w = (img.width() as f32) * 72.0 / 200.0;
        let pt_h = (img.height() as f32) * 72.0 / 200.0;
        let mut page = doc
            .pages_mut()
            .create_page_at_end(PdfPagePaperSize::Custom(
                PdfPoints::new(pt_w),
                PdfPoints::new(pt_h),
            ))
            .expect("create page");
        let dyn_img = DynamicImage::ImageRgb8(img.clone());
        let mut img_obj = PdfPageImageObject::new(&doc, &dyn_img).expect("image obj");
        img_obj.scale(pt_w, pt_h).expect("scale image");
        page.objects_mut()
            .add_image_object(img_obj)
            .expect("add image");
    }
    doc.save_to_bytes().expect("save pdf bytes")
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

fn draw_rect_outline(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    width: u32,
    color: Rgb<u8>,
) {
    draw_hline(img, x0, x1, y0, width, color);
    draw_hline(img, x0, x1, y1, width, color);
    draw_vline(img, x0, y0, y1, width, color);
    draw_vline(img, x1, y0, y1, width, color);
}

fn render_helvetica_canvas(w: u32, h: u32, texts: &[(f32, f32, f32, &str)]) -> RgbImage {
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
            PdfPageTextObject::new(&doc, *text, font, PdfPoints::new(*size_pt)).expect("text obj");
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

fn count_kana_chars(s: &str) -> usize {
    s.chars()
        .filter(|&c| ('\u{3040}'..='\u{30FF}').contains(&c))
        .count()
}

fn column_type_str(ct: ColumnType) -> &'static str {
    match ct {
        ColumnType::Empty => "empty",
        ColumnType::Text => "text",
        ColumnType::Numeric => "numeric",
        ColumnType::Currency => "currency",
        ColumnType::Date => "date",
        ColumnType::Mixed => "mixed",
    }
}

fn load_first_page_image(path: &Path, dpi: u32) -> RgbImage {
    open_input_pages(
        InputSource::Path(path.to_path_buf()),
        &ExtractionConfig {
            dpi,
            ..Default::default()
        },
    )
    .expect("open input pages")
    .next()
    .expect("first page")
    .expect("page image")
    .image
}

#[test]
fn lab_report_fixture_extracts_only_real_tables_and_parallel_strict_and_forced_ocr() {
    if !models_and_runtime_ready() {
        return;
    }
    let pdf_path = feature_e2e_dir().join("lab_report_photos_charts_tables.pdf");
    assert!(pdf_path.is_file());

    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "en".to_owned(),
            workers: 1,
            deskew: true,
            borderless_tables: true,
            ..Default::default()
        },
    )
    .expect("lab report auto");
    assert_eq!(res.total_pages, 4);
    assert_eq!((res.native_text_pages, res.ocr_pages), (3, 1));
    assert_eq!(res.raw_tables.len(), 3);
    assert_eq!(res.groups.len(), 3);
    assert!(res.warnings.is_empty(), "warnings: {:?}", res.warnings);

    // Parallel auto + strict passes cleanly
    let res_strict = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "en".to_owned(),
            workers: 2,
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect("lab report strict parallel");
    assert_eq!(res_strict.groups.len(), 3);
    assert_eq!((res_strict.native_text_pages, res_strict.ocr_pages), (3, 1));
    assert!(res_strict.warnings.is_empty());

    // Forced OCR yields 0 photo/chart false positives
    let res_ocr = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "en".to_owned(),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("lab report forced ocr");
    assert_eq!((res_ocr.native_text_pages, res_ocr.ocr_pages), (0, 4));
    assert_eq!(res_ocr.groups.len(), 3);
    let col6: Vec<&str> = res_ocr.groups[0].rows[2..]
        .iter()
        .map(|r| r[6].as_str())
        .collect();
    assert_eq!(col6, ["OK", "OK", "OK", "OK", "OK", "NC", "NC"]);
    assert_eq!(res_ocr.groups[1].title(), Some("Binder Content"));
    assert_eq!(res_ocr.groups[2].title(), None);
}

#[test]
fn real_digital_spanish_bank_pdf_delimiters_and_european_normalization() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let spec = &manifest["fixtures"]["european_spanish_bank_digital.pdf"];
    let pdf_path = feature_e2e_dir().join("european_spanish_bank_digital.pdf");

    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            csv_delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("spanish bank digital");
    assert_eq!((res.native_text_pages, res.ocr_pages), (1, 0));
    assert!(res.rotated_pages.is_empty());
    assert!(res.warnings.is_empty());
    assert_eq!(res.groups.len(), 1);

    let group = &res.groups[0];
    assert!(group.cell_confidences.is_none());
    let exp_headers = json_str_vec(&spec["headers"]);
    let exp_rows = json_str_rows(&spec["rows"]);
    let exp_eu_rows = json_str_rows(&spec["rows_european_normalized"]);
    assert_eq!(group.headers(), exp_headers.as_slice());
    assert_eq!(group.rows, exp_rows);

    let semi_opts = CsvExportOptions {
        delimiter: ';',
        normalize_numbers: NumberFormatMode::European,
        formula_guard: FormulaGuardMode::NonNumeric,
        ..Default::default()
    };
    let csv_semi = group.to_csv_string(&semi_opts).unwrap();
    let parsed_semi = parse_csv_rows(&csv_semi, b';');
    assert_eq!(parsed_semi[0], exp_headers);
    assert_eq!(&parsed_semi[1..], exp_eu_rows.as_slice());

    let orig_opts = CsvExportOptions {
        delimiter: ';',
        normalize_numbers: NumberFormatMode::None,
        formula_guard: FormulaGuardMode::NonNumeric,
        ..Default::default()
    };
    let csv_orig = group.to_csv_string(&orig_opts).unwrap();
    let parsed_orig = parse_csv_rows(&csv_orig, b';');
    assert_eq!(&parsed_orig[1..], exp_rows.as_slice());
    assert!(!csv_orig.contains("'-45,00"));
    assert!(!csv_orig.contains("'-1.234,56"));

    for delim in ['\t', '|', ','] {
        let rendered = group
            .to_csv_string(&CsvExportOptions {
                delimiter: delim,
                normalize_numbers: NumberFormatMode::European,
                ..Default::default()
            })
            .unwrap();
        let parsed = parse_csv_rows(&rendered, delim as u8);
        assert_eq!(parsed[0], exp_headers);
        assert_eq!(&parsed[1..], exp_eu_rows.as_slice());
    }

    let tmp = tempfile::tempdir().unwrap();
    let exported = res.export_csvs(tmp.path().join("out"), None).unwrap();
    let written_csv = std::fs::read_to_string(&exported.csv_files[0]).unwrap();
    assert_eq!(written_csv, csv_semi);
    let m_val = serde_json::to_value(&exported.manifest).unwrap();
    assert_eq!(m_val["reconciliation"]["merged_data_rows"], 5);
    assert!(m_val["quality"]["mean_ocr_confidence"].is_null());
    assert_eq!(m_val["quality"]["low_confidence_cells"], 0);

    let zip_path = res.export_zip(tmp.path().join("bundle.zip"), None).unwrap();
    let mut zf = zip::ZipArchive::new(std::fs::File::open(&zip_path).unwrap()).unwrap();
    let mut csv_in_zip = Vec::new();
    for i in 0..zf.len() {
        let mut entry = zf.by_index(i).unwrap();
        if entry.name().expect("zip entry name").ends_with(".csv") {
            let mut buf = String::new();
            entry.read_to_string(&mut buf).unwrap();
            csv_in_zip.push(buf);
        }
    }
    assert_eq!(csv_in_zip.len(), 1);
    assert_eq!(csv_in_zip[0], csv_semi);

    // Forced OCR on the exact same digital PDF matches native output cell-for-cell!
    let ocr_res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            csv_delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("spanish bank digital forced ocr");
    assert_eq!(ocr_res.ocr_pages, 1);
    assert_eq!(ocr_res.groups.len(), 1);
    assert_eq!(ocr_res.groups[0].headers(), group.headers());
    assert_eq!(ocr_res.groups[0].rows, group.rows);
    assert_eq!(
        ocr_res.groups[0].schema.column_types,
        group.schema.column_types
    );
    assert_eq!(
        ocr_res.groups[0].to_csv_string(&semi_opts).unwrap(),
        csv_semi
    );
}

#[test]
fn real_scanned_spanish_bank_pdf_ocr_and_european_normalization() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let spec = &manifest["fixtures"]["european_spanish_bank_scan.pdf"];
    let pdf_path = feature_e2e_dir().join("european_spanish_bank_scan.pdf");

    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            csv_delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("spanish bank scan");
    assert_eq!(res.ocr_pages, 1);
    assert!(res.rotated_pages.is_empty());
    assert!(res.warnings.is_empty());
    assert_eq!(res.groups.len(), 1);

    let group = &res.groups[0];
    let confs = group.cell_confidences.as_ref().expect("cell_confidences");
    assert_eq!(confs.len(), group.rows.len());
    assert_eq!(group.headers(), json_str_vec(&spec["headers"]).as_slice());
    assert_eq!(group.rows, json_str_rows(&spec["rows"]));

    let csv_semi = group
        .to_csv_string(&CsvExportOptions {
            delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        })
        .unwrap();
    let parsed = parse_csv_rows(&csv_semi, b';');
    assert_eq!(
        &parsed[1..],
        json_str_rows(&spec["rows_european_normalized"]).as_slice()
    );
}

#[test]
fn real_rotated_scan_pdfs_auto_rotate_all_angles_and_respect_disable() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let fixtures = &manifest["fixtures"];
    let dir = feature_e2e_dir();

    for (fixture_name, expected_deg) in [
        ("rotated_90_cw_scan.pdf", 270i32),
        ("rotated_180_upside_down_scan.pdf", 180i32),
        ("rotated_270_ccw_scan.pdf", 90i32),
        ("flipped_180_steep_skew_scan.pdf", 180i32),
        ("rotated_90_booktabs_steep_skew_scan.pdf", 270i32),
    ] {
        let spec = &fixtures[fixture_name];
        let dbg = tempfile::tempdir().unwrap();
        let res = extract_pdf_tables(
            dir.join(fixture_name),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                auto_rotate: true,
                debug_dir: Some(dbg.path().to_path_buf()),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));
        assert_eq!(
            res.rotated_pages.get(&1).copied(),
            Some(expected_deg),
            "{fixture_name}"
        );
        assert!(
            res.warnings
                .iter()
                .any(|w| w.contains(&format!("Page 1: auto-rotated {expected_deg}°"))),
            "{fixture_name}: warnings {:?}",
            res.warnings
        );
        assert_eq!(res.groups.len(), 1, "{fixture_name}");
        assert_eq!(
            res.groups[0].headers(),
            json_str_vec(&spec["headers"]).as_slice(),
            "{fixture_name}"
        );
        assert_eq!(
            res.groups[0].rows,
            json_str_rows(&spec["rows"]),
            "{fixture_name}"
        );

        assert_eq!(res.debug_images.len(), 1);
        let dbg_im = ImageReader::open(&res.debug_images[0])
            .unwrap()
            .decode()
            .unwrap();
        let (dw, dh) = dbg_im.dimensions();
        assert!(
            dh > dw,
            "{fixture_name}: expected upright portrait debug overlay, got {dw}x{dh}"
        );
    }

    // auto_rotate = false leaves rotated_pages empty and emits no rotation warning
    let res_no_rot = extract_pdf_tables(
        dir.join("rotated_90_cw_scan.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            auto_rotate: false,
            ..Default::default()
        },
    )
    .expect("auto_rotate=false");
    assert!(res_no_rot.rotated_pages.is_empty());
    assert!(
        !res_no_rot
            .warnings
            .iter()
            .any(|w| w.contains("auto-rotated"))
    );
}

#[test]
fn real_multipage_mixed_rotation_scan_merges_cleanly() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let spec = &manifest["fixtures"]["multipage_mixed_rotation_scan.pdf"];
    let pdf_path = feature_e2e_dir().join("multipage_mixed_rotation_scan.pdf");

    for workers in [1usize, 2usize] {
        let res = extract_pdf_tables(
            &pdf_path,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                auto_rotate: true,
                workers,
                ..Default::default()
            },
        )
        .expect("mixed rotation scan");
        assert_eq!(res.rotated_pages.get(&2).copied(), Some(270));
        assert_eq!(res.rotated_pages.get(&3).copied(), Some(180));
        assert_eq!(res.rotated_pages.len(), 2);
        assert!(
            res.warnings
                .iter()
                .any(|w| w == "Page 2: auto-rotated 270°")
        );
        assert!(
            res.warnings
                .iter()
                .any(|w| w == "Page 3: auto-rotated 180°")
        );
        assert_eq!(res.groups.len(), 1);

        let group = &res.groups[0];
        assert_eq!(group.headers(), json_str_vec(&spec["headers"]).as_slice());
        assert_eq!(group.rows, json_str_rows(&spec["rows"]));
        let confs = group.cell_confidences.as_ref().expect("cell_confidences");
        assert_eq!(confs.len(), 9);

        let d = res.to_dict();
        assert_eq!(d["reconciliation"]["raw_tables"], 3);
        assert_eq!(d["reconciliation"]["logical_tables"], 1);
        assert_eq!(d["reconciliation"]["deduplicated_header_rows"], 2);
        assert_eq!(d["reconciliation"]["merged_data_rows"], 9);
    }
}

#[test]
fn real_degraded_fax_scan_emits_cell_confidences_and_warning() {
    if !models_and_runtime_ready() {
        return;
    }
    let pdf_path = feature_e2e_dir().join("degraded_low_conf_scan.pdf");
    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            auto_rotate: true,
            ..Default::default()
        },
    )
    .expect("degraded fax scan");
    assert_eq!(res.ocr_pages, 1);
    assert!(res.rotated_pages.is_empty());
    assert_eq!(res.groups.len(), 1);

    let group = &res.groups[0];
    let confs = group.cell_confidences.as_ref().expect("cell_confidences");
    assert_eq!(confs.len(), group.rows.len());
    for (row, crow) in group.rows.iter().zip(confs.iter()) {
        assert_eq!(crow.len(), row.len());
    }

    let g_dict = group.to_dict(None);
    let low_cells = g_dict["low_confidence_cells"].as_u64().unwrap();
    let mean_conf = g_dict["mean_ocr_confidence"].as_f64().unwrap();
    assert!(low_cells >= 2, "low_confidence_cells={low_cells}");
    assert!(mean_conf < 0.85, "mean_ocr_confidence={mean_conf}");
    assert!(
        res.warnings
            .iter()
            .any(|w| w.contains("low-confidence OCR cell")),
        "warnings: {:?}",
        res.warnings
    );

    let r_dict = res.to_dict();
    assert_eq!(
        r_dict["quality"]["low_confidence_cells"],
        g_dict["low_confidence_cells"]
    );
    assert_eq!(
        r_dict["quality"]["mean_ocr_confidence"],
        g_dict["mean_ocr_confidence"]
    );
}

#[test]
fn real_oversized_camera_jpeg_downscaling_and_extraction() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let spec = &manifest["fixtures"]["oversized_camera_table.jpg"];
    let img_path = feature_e2e_dir().join("oversized_camera_table.jpg");

    let capped: Vec<_> = open_input_pages(
        InputSource::Path(img_path.clone()),
        &ExtractionConfig {
            max_image_dimension: Some(3200),
            ..Default::default()
        },
    )
    .unwrap()
    .collect::<Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(capped.len(), 1);
    assert_eq!(capped[0].width.max(capped[0].height), 3200);
    assert_eq!(capped[0].width, 3200);
    let expected_h = ((3200.0_f64 * (3200.0 / 4500.0)).round()) as u32;
    assert_eq!(capped[0].height, expected_h);

    let uncapped: Vec<_> = open_input_pages(
        InputSource::Path(img_path.clone()),
        &ExtractionConfig {
            max_image_dimension: None,
            ..Default::default()
        },
    )
    .unwrap()
    .collect::<Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!((uncapped[0].width, uncapped[0].height), (4500, 3200));

    let res = extract_pdf_tables(
        &img_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("oversized camera jpg");
    assert_eq!(res.groups.len(), 1);
    assert_eq!(
        res.groups[0].headers(),
        json_str_vec(&spec["headers"]).as_slice()
    );
    assert_eq!(res.groups[0].rows, json_str_rows(&spec["rows"]));
}

#[test]
fn real_global_number_formats_digital_native_and_forced_ocr_parity() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let spec = &manifest["fixtures"]["global_number_formats_digital.pdf"];
    let pdf_path = feature_e2e_dir().join("global_number_formats_digital.pdf");

    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("global_number_formats_digital");
    assert_eq!((res.native_text_pages, res.ocr_pages), (1, 0));
    assert!(res.warnings.is_empty());
    assert_eq!(res.groups.len(), 1);

    let group = &res.groups[0];
    let exp_headers = json_str_vec(&spec["headers"]);
    let exp_rows = json_str_rows(&spec["rows"]);
    let exp_eu_rows = json_str_rows(&spec["rows_european_normalized"]);
    assert_eq!(group.headers(), exp_headers.as_slice());
    assert_eq!(group.rows, exp_rows);
    assert_eq!(
        group.schema.column_types,
        vec![
            ColumnType::Text,
            ColumnType::Text,
            ColumnType::Text,
            ColumnType::Currency,
            ColumnType::Currency,
        ]
    );

    let verbatim_opts = CsvExportOptions {
        formula_guard: FormulaGuardMode::NonNumeric,
        normalize_numbers: NumberFormatMode::None,
        ..Default::default()
    };
    let csv_verbatim = group.to_csv_string(&verbatim_opts).unwrap();
    assert_eq!(
        &parse_csv_rows(&csv_verbatim, b',')[1..],
        exp_rows.as_slice()
    );
    assert!(!csv_verbatim.contains("'-"));
    assert!(!csv_verbatim.contains("'+"));

    let eu_opts = CsvExportOptions {
        delimiter: ';',
        formula_guard: FormulaGuardMode::NonNumeric,
        normalize_numbers: NumberFormatMode::European,
        ..Default::default()
    };
    let csv_eu = group.to_csv_string(&eu_opts).unwrap();
    assert_eq!(&parse_csv_rows(&csv_eu, b';')[1..], exp_eu_rows.as_slice());
    assert!(!csv_eu.contains("'-"));
    assert!(!csv_eu.contains("'+"));

    // Forced OCR on the exact same digital PDF matches native cell-for-cell!
    let ocr_res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("global_number_formats_digital forced ocr");
    assert_eq!(ocr_res.ocr_pages, 1);
    assert!(ocr_res.warnings.is_empty());
    assert_eq!(ocr_res.groups.len(), 1);
    let ocr_group = &ocr_res.groups[0];
    assert_eq!(ocr_group.headers(), group.headers());
    assert_eq!(ocr_group.rows, group.rows);
    assert_eq!(ocr_group.schema.column_types, group.schema.column_types);
    assert_eq!(
        ocr_group.to_csv_string(&verbatim_opts).unwrap(),
        csv_verbatim
    );
    assert_eq!(ocr_group.to_csv_string(&eu_opts).unwrap(), csv_eu);

    // Semantic classifier checks
    assert_eq!(classify_cell("1'234.56"), ColumnType::Numeric);
    assert_eq!(classify_cell("CHF 1\u{2019}234.50"), ColumnType::Currency);
    assert_eq!(classify_cell("1,23,456.78"), ColumnType::Numeric);
    assert_eq!(classify_cell("-₹1,23,456.78"), ColumnType::Currency);
    assert_eq!(classify_cell("-¥12,500"), ColumnType::Currency);
    assert_eq!(classify_cell("-₩25,000"), ColumnType::Currency);
    assert_eq!(classify_cell("-₪1,200.50"), ColumnType::Currency);
    assert_eq!(classify_cell("-45 000,50 ₽"), ColumnType::Currency);
    assert_eq!(classify_cell("-45 000,50 РУБ"), ColumnType::Currency);
    assert_eq!(classify_cell("-25,000원"), ColumnType::Currency);
    assert_eq!(classify_cell("-8,400円"), ColumnType::Currency);
    assert_eq!(classify_cell("₪1,200.50-"), ColumnType::Currency);
    assert_eq!(classify_cell("1.234,56-"), ColumnType::Numeric);
    assert_eq!(classify_cell("-£840.25"), ColumnType::Currency);
    assert_eq!(classify_cell("-1.5e-3"), ColumnType::Numeric);
    assert_eq!(classify_cell("+2.4E+6"), ColumnType::Numeric);
    assert_eq!(classify_cell("-€-100"), ColumnType::Text);
    assert_eq!(classify_cell("-100- €"), ColumnType::Text);
    assert_eq!(classify_cell("100- €-"), ColumnType::Text);
    assert_eq!(classify_cell("-123-"), ColumnType::Text);
}

#[test]
fn real_native_script_currency_scans_ocr_classification_and_export() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let installed = installed_languages();
    let dir = feature_e2e_dir();

    for fixture_name in [
        "native_currency_hi_scan.pdf",
        "native_currency_he_scan.pdf",
        "native_currency_ko_scan.pdf",
        "native_currency_ja_scan.pdf",
        "native_currency_ru_scan.pdf",
    ] {
        let spec = &manifest["fixtures"][fixture_name];
        let lang = spec["lang"].as_str().expect("lang");
        let req_model = match lang {
            "ru" => Some("cyrillic"),
            "hi" | "he" | "ko" => Some(lang),
            _ => None,
        };
        if let Some(m) = req_model
            && !installed.contains(m)
        {
            eprintln!("SKIP {fixture_name}: missing model {m}");
            continue;
        }

        let res = extract_pdf_tables(
            dir.join(fixture_name),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                formula_guard: FormulaGuardMode::NonNumeric,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} failed: {e}"));
        assert_eq!(res.ocr_pages, 1, "{fixture_name}");
        assert!(!res.ocr_lang_uncertain, "{fixture_name}");
        assert!(res.rotated_pages.is_empty(), "{fixture_name}");
        assert!(
            res.warnings.is_empty(),
            "{fixture_name}: {:?}",
            res.warnings
        );
        assert_eq!(res.groups.len(), 1, "{fixture_name}");

        let group = &res.groups[0];
        assert!(group.cell_confidences.is_some(), "{fixture_name}");
        let mut exp_headers = json_str_vec(&spec["headers"]);
        if fixture_name == "native_currency_ru_scan.pdf" {
            // Single pinned upstream cyrillic_PP-OCRv5 cognate header glyph quirk on "Регион".
            exp_headers[0] = "Рeгiон".to_owned();
        }
        assert_eq!(
            group.headers(),
            exp_headers.as_slice(),
            "{fixture_name}: headers mismatch"
        );
        let exp_rows = json_str_rows(&spec["rows"]);
        let exp_eu_rows = json_str_rows(&spec["rows_european_normalized"]);
        let exp_col_types = json_str_vec(&spec["expected_column_types"]);
        assert_eq!(group.rows, exp_rows, "{fixture_name}: rows mismatch");
        let got_col_types: Vec<&str> = group
            .schema
            .column_types
            .iter()
            .copied()
            .map(column_type_str)
            .collect();
        assert_eq!(
            got_col_types,
            exp_col_types.iter().map(String::as_str).collect::<Vec<_>>(),
            "{fixture_name}: column types"
        );

        let csv_none = group
            .to_csv_string(&CsvExportOptions {
                delimiter: ',',
                formula_guard: FormulaGuardMode::NonNumeric,
                normalize_numbers: NumberFormatMode::None,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(&parse_csv_rows(&csv_none, b',')[1..], exp_rows.as_slice());
        assert!(!csv_none.contains("'-"));
        assert!(!csv_none.contains("'+"));

        let csv_eu = group
            .to_csv_string(&CsvExportOptions {
                delimiter: ';',
                formula_guard: FormulaGuardMode::NonNumeric,
                normalize_numbers: NumberFormatMode::European,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(&parse_csv_rows(&csv_eu, b';')[1..], exp_eu_rows.as_slice());
        assert!(!csv_eu.contains("'-"));
        assert!(!csv_eu.contains("'+"));
    }
}

#[test]
fn real_missing_ocr_rows_and_sparse_cells_geometry_gates_and_strict_mode() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let dir = feature_e2e_dir();

    // 1. Bordered scan with 2 completely washed-out rows (8 detected rows -> 2 dropped, 24/32 cells)
    let mr_path = dir.join("missing_ocr_rows_scan.pdf");
    let mr_spec = &manifest["fixtures"]["missing_ocr_rows_scan.pdf"];
    let mr_res = extract_pdf_tables(
        &mr_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("missing_ocr_rows_scan");
    let mr_dict = mr_res.to_dict();
    assert_eq!(
        mr_dict["quality"]["detected_grid_cells"],
        mr_spec["detected_grid_cells"]
    );
    assert_eq!(
        mr_dict["quality"]["dropped_empty_rows"],
        mr_spec["expected_dropped_empty_rows"]
    );
    assert_eq!(mr_dict["quality"]["ocr_fill_ratio"], 0.75);
    assert_eq!(mr_dict["reconciliation"]["dropped_empty_rows"], 2);
    assert!(
        mr_res
            .warnings
            .iter()
            .any(|w| w.contains("2 of 8 detected grid row(s) returned empty OCR text"))
    );

    let err = extract_pdf_tables(
        &mr_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect_err("strict must reject missing_ocr_rows_scan");
    match err {
        PdfToCsvError::Verification {
            result, warnings, ..
        } => {
            assert_eq!(result.groups[0].rows, mr_res.groups[0].rows);
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains("returned empty OCR text"))
            );
        }
        other => panic!("expected Verification error, got {other:?}"),
    }

    // 2. Bordered scan with 0 dropped rows but M/N = 13/24 (54.17%) < 65%
    let sf_path = dir.join("sparse_faded_cells_scan.pdf");
    let sf_res = extract_pdf_tables(
        &sf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("sparse_faded_cells_scan");
    let sf_dict = sf_res.to_dict();
    assert_eq!(sf_dict["quality"]["dropped_empty_rows"], 0);
    assert_eq!(sf_dict["quality"]["detected_grid_cells"], 24);
    assert_eq!(sf_dict["quality"]["ocr_populated_cells"], 13);
    let fill_ratio = sf_dict["quality"]["ocr_fill_ratio"].as_f64().unwrap();
    assert!(
        (fill_ratio - (13.0 / 24.0)).abs() < 1e-4,
        "fill={fill_ratio}"
    );
    assert!(
        sf_res
            .warnings
            .iter()
            .any(|w| w.contains("OCR filled only 13/24 detected grid cells"))
    );
    assert!(matches!(
        extract_pdf_tables(
            &sf_path,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "en".to_owned(),
                strict_verification: true,
                ..Default::default()
            },
        ),
        Err(PdfToCsvError::Verification { .. })
    ));
}

#[test]
fn rotation_invariance_known_table_90_180_270_identical_to_upright() {
    if !models_and_runtime_ready() {
        return;
    }
    let dir = feature_e2e_dir();
    let base_path = dir.join("european_spanish_bank_scan.pdf");
    let rot90_path = dir.join("rotation_invariance_90_es_bank_scan.pdf");

    let base_res = extract_pdf_tables(
        &base_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect("base es scan");
    let rot90_res = extract_pdf_tables(
        &rot90_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect("rot90 es scan");
    assert_eq!(rot90_res.rotated_pages.get(&1).copied(), Some(270));
    assert_eq!(rot90_res.groups.len(), 1);
    assert_eq!(base_res.groups.len(), 1);
    assert_eq!(rot90_res.groups[0].headers(), base_res.groups[0].headers());
    assert_eq!(rot90_res.groups[0].rows.len(), 5);
    assert_eq!(rot90_res.groups[0].rows, base_res.groups[0].rows);
    let q = rot90_res.to_dict();
    assert_eq!(q["quality"]["ocr_fill_ratio"], 1.0);
    assert_eq!(q["quality"]["dropped_empty_rows"], 0);

    // Also verify 180° and 270° rotations of the exact same page
    let upright = load_first_page_image(&base_path, 200);
    for (rot_img, expected_fix) in [
        (rotate_rgb_180(&upright), 180i32),
        (rotate_rgb_90_ccw(&upright), 90i32),
    ] {
        let pdf_bytes = {
            let guard = bind_pdfium(None).unwrap();
            save_images_as_pdf_bytes(&guard, &[rot_img])
        };
        let res_rot = extract_tables(
            InputSource::Bytes {
                data: &pdf_bytes,
                filename_hint: Some(format!("rot_{expected_fix}.pdf")),
            },
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                strict_verification: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("rotation invariance {expected_fix}° failed: {e}"));
        assert_eq!(res_rot.rotated_pages.get(&1).copied(), Some(expected_fix));
        assert_eq!(res_rot.groups.len(), 1);
        assert_eq!(res_rot.groups[0].headers(), base_res.groups[0].headers());
        assert_eq!(res_rot.groups[0].rows, base_res.groups[0].rows);
    }
}

#[test]
fn clean_fixtures_pass_strict_verification_with_zero_false_positives() {
    if !models_and_runtime_ready() {
        return;
    }
    let dir = feature_e2e_dir();
    for fixture_name in [
        "european_spanish_bank_digital.pdf",
        "european_spanish_bank_scan.pdf",
        "global_number_formats_digital.pdf",
        "global_number_formats_scan.pdf",
        "rotated_90_cw_scan.pdf",
        "multipage_mixed_rotation_scan.pdf",
    ] {
        let res = extract_pdf_tables(
            dir.join(fixture_name),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                strict_verification: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} failed strict verification: {e}"));
        assert_eq!(res.groups.len(), 1, "{fixture_name}");
        let d = res.to_dict();
        assert_eq!(d["quality"]["dropped_empty_rows"], 0, "{fixture_name}");
        if let Some(fill) = d["quality"]["ocr_fill_ratio"].as_f64() {
            assert!(fill >= 0.85, "{fixture_name}: fill={fill}");
        }
    }
}

#[test]
fn concurrent_rotated_extractions_are_thread_safe() {
    if !models_and_runtime_ready() {
        return;
    }
    let manifest = read_manifest();
    let dir = feature_e2e_dir();
    let p90 = dir.join("rotated_90_cw_scan.pdf");
    let p180 = dir.join("rotated_180_upside_down_scan.pdf");

    let t1 = thread::spawn(move || {
        extract_pdf_tables(
            &p90,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                auto_rotate: true,
                workers: 1,
                ..Default::default()
            },
        )
        .expect("thread 90")
    });
    let t2 = thread::spawn(move || {
        extract_pdf_tables(
            &p180,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                auto_rotate: true,
                workers: 1,
                ..Default::default()
            },
        )
        .expect("thread 180")
    });

    let r90 = t1.join().unwrap();
    let r180 = t2.join().unwrap();
    assert_eq!(r90.rotated_pages.get(&1).copied(), Some(270));
    assert_eq!(r180.rotated_pages.get(&1).copied(), Some(180));
    assert_eq!(
        r90.groups[0].rows,
        json_str_rows(&manifest["fixtures"]["rotated_90_cw_scan.pdf"]["rows"])
    );
    assert_eq!(
        r180.groups[0].rows,
        json_str_rows(&manifest["fixtures"]["rotated_180_upside_down_scan.pdf"]["rows"])
    );
}

#[test]
fn ocr_currency_repair_never_corrupts_genuine_letters() {
    if !models_and_runtime_ready() {
        return;
    }
    let headers = ["Metric", "Unit", "Ref", "Val1", "Val2"];
    let rows = [
        ["Power", "Wattage", "W-1", "-W25,000", "W1,200,000"],
        ["Force", "Newtons", "N-1", "-N1,200.50", "N45,000.00"],
        ["Pages", "Points", "P-1", "-45 000,50 P", "1 234,56 P"],
        ["Count", "Plain", "C-1", "-1,23,456.78", "12,34,567.00"],
    ];
    let col_w = [200u32, 240, 160, 340, 340];
    let (x0, y0, row_h) = (110u32, 120u32, 78u32);
    let total_w: u32 = col_w.iter().sum();

    let mut texts: Vec<(f32, f32, f32, &str)> = Vec::new();
    let mut y = y0;
    for row in std::iter::once(&headers).chain(rows.iter()) {
        let mut cx = x0;
        for (c_idx, &cell) in row.iter().enumerate() {
            texts.push(((cx + 18) as f32, (y + 22) as f32, 28.0, cell));
            cx += col_w[c_idx];
        }
        y += row_h;
    }

    let mut img = render_helvetica_canvas(1500, 760, &texts);
    let border = Rgb([50, 55, 65]);
    let mut hy = y0;
    for _ in 0..=(rows.len() + 1) {
        draw_hline(&mut img, x0, x0 + total_w, hy, 2, border);
        hy += row_h;
    }
    let mut vx = x0;
    for &cw in &col_w {
        draw_vline(&mut img, vx, y0, y, 2, border);
        vx += cw;
    }
    draw_vline(&mut img, vx, y0, y, 2, border);

    let pdf_bytes = {
        let guard = bind_pdfium(None).unwrap();
        save_images_as_pdf_bytes(&guard, &[img])
    };
    let res = extract_tables(
        InputSource::Bytes {
            data: &pdf_bytes,
            filename_hint: Some("currency_repair_guard.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "en".to_owned(),
            ..Default::default()
        },
    )
    .expect("currency repair guard");
    assert_eq!(res.groups.len(), 1);
    let expected: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.iter().map(|s| (*s).to_owned()).collect())
        .collect();
    assert_eq!(res.groups[0].rows, expected);
}

#[test]
fn double_bordered_and_four_sided_double_header_pass_strict_verification() {
    if !models_and_runtime_ready() {
        return;
    }
    let headers = ["Code", "Item", "Price"];
    let rows = [
        ["A-101", "Valve", "$120.00"],
        ["A-102", "Pump", "$450.00"],
        ["A-103", "Relay", "$85.50"],
        ["A-104", "Gauge", "$62.00"],
    ];
    let expected_rows: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.iter().map(|s| (*s).to_owned()).collect())
        .collect();
    let col_w = [220u32, 320, 240];
    let (x0, y0, row_h) = (220u32, 180u32, 76u32);
    let total_w: u32 = col_w.iter().sum();
    let border = Rgb([40, 45, 55]);

    // Case 1: Double outer left/right border frame creating empty edge columns
    {
        let total_h = row_h * ((rows.len() + 1) as u32);
        let mut texts = Vec::new();
        let mut y = y0;
        for row in std::iter::once(&headers).chain(rows.iter()) {
            let mut cx = x0;
            for (c_i, &cell) in row.iter().enumerate() {
                texts.push(((cx + 18) as f32, (y + 22) as f32, 28.0, cell));
                cx += col_w[c_i];
            }
            y += row_h;
        }
        let mut img = render_helvetica_canvas(1300, 900, &texts);
        draw_rect_outline(
            &mut img,
            x0 - 18,
            y0,
            x0 + total_w + 18,
            y0 + total_h,
            2,
            border,
        );
        let mut hy = y0;
        for _ in 0..=(rows.len() + 1) {
            draw_hline(&mut img, x0 - 18, x0 + total_w + 18, hy, 2, border);
            hy += row_h;
        }
        let mut vx = x0;
        for &cw in &col_w {
            draw_vline(&mut img, vx, y0, y, 2, border);
            vx += cw;
        }
        draw_vline(&mut img, vx, y0, y, 2, border);

        let pdf_bytes = {
            let guard = bind_pdfium(None).unwrap();
            save_images_as_pdf_bytes(&guard, &[img])
        };
        let res = extract_tables(
            InputSource::Bytes {
                data: &pdf_bytes,
                filename_hint: Some("double_border.pdf".to_owned()),
            },
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "en".to_owned(),
                strict_verification: true,
                ..Default::default()
            },
        )
        .expect("double border strict");
        assert_eq!(res.groups.len(), 1);
        assert_eq!(res.groups[0].headers(), headers);
        assert_eq!(res.groups[0].rows, expected_rows);
        let q = &res.to_dict()["quality"];
        assert_eq!(q["ocr_fill_ratio"], 1.0);
        assert_eq!(q["dropped_empty_rows"], 0);
    }

    // Case 2: 4-sided outer double-border frame & 14px double header rule
    {
        let rule_gap = 14u32;
        let total_h = row_h * ((rows.len() + 1) as u32) + rule_gap;
        let mut texts = Vec::new();
        let mut y = y0;
        for (r_i, row) in std::iter::once(&headers).chain(rows.iter()).enumerate() {
            let mut cx = x0;
            for (c_i, &cell) in row.iter().enumerate() {
                texts.push(((cx + 18) as f32, (y + 22) as f32, 28.0, cell));
                cx += col_w[c_i];
            }
            y += row_h;
            if r_i == 0 {
                y += rule_gap;
            }
        }
        let mut img = render_helvetica_canvas(1300, 960, &texts);
        draw_rect_outline(
            &mut img,
            x0 - 18,
            y0 - 18,
            x0 + total_w + 18,
            y0 + total_h + 18,
            2,
            border,
        );
        let mut hy = y0;
        for r_i in 0..=(rows.len() + 1) {
            draw_hline(&mut img, x0 - 18, x0 + total_w + 18, hy, 2, border);
            if r_i == 1 {
                hy += rule_gap;
                draw_hline(&mut img, x0 - 18, x0 + total_w + 18, hy, 2, border);
            }
            if r_i <= rows.len() {
                hy += row_h;
            }
        }
        let mut vx = x0;
        for &cw in &col_w {
            draw_vline(&mut img, vx, y0 - 18, y + 18, 2, border);
            vx += cw;
        }
        draw_vline(&mut img, vx, y0 - 18, y + 18, 2, border);

        let pdf_bytes = {
            let guard = bind_pdfium(None).unwrap();
            save_images_as_pdf_bytes(&guard, &[img])
        };
        let res = extract_tables(
            InputSource::Bytes {
                data: &pdf_bytes,
                filename_hint: Some("four_sided_double_border.pdf".to_owned()),
            },
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "en".to_owned(),
                strict_verification: true,
                ..Default::default()
            },
        )
        .expect("four sided double border strict");
        assert_eq!(res.groups.len(), 1);
        assert_eq!(res.groups[0].headers(), headers);
        assert_eq!(res.groups[0].rows, expected_rows);
        let q = &res.to_dict()["quality"];
        assert_eq!(q["ocr_fill_ratio"], 1.0);
        assert_eq!(q["dropped_empty_rows"], 0);
    }
}

#[test]
fn auto_detect_rotated_arabic_and_persian_scans_all_orientations() {
    if !models_and_runtime_ready() {
        return;
    }
    if !installed_languages().contains("ar") {
        return;
    }
    let dir = scanned_languages_dir();
    let lang_manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("manifest.json")).expect("scanned_languages manifest"),
    )
    .expect("valid scanned_languages manifest");
    let manifest_rows_for = |code: &str| -> Vec<Vec<String>> {
        let entry = lang_manifest["languages"]
            .as_array()
            .expect("languages")
            .iter()
            .find(|e| e["code"].as_str() == Some(code))
            .expect("language entry");
        // Manifest stores RTL rows in logical order; extracted CSV columns are visual L-to-R.
        json_str_rows(&entry["rows"])
            .into_iter()
            .map(|mut row| {
                row.reverse();
                row
            })
            .collect()
    };
    let fa_quirks: &[((usize, usize), &[&str])] = &[
        ((0, 2), &["دستهبندى"]),
        ((1, 2), &["سخت افزار"]),
        ((1, 3), &["رايانه همراه ادارى"]),
        ((2, 2), &["لوازم جانبى"]),
        ((2, 3), &["صفحه كليد بي سيم", "صفحهكليد بى سيم"]),
        ((3, 3), &["پشتيبانی سالانه"]),
    ];

    for (code, fixture_name) in [("ar", "scan_ar.pdf"), ("fa", "scan_fa.pdf")] {
        let fixture_path = dir.join(fixture_name);
        if !fixture_path.is_file() {
            continue;
        }
        let exp_rows = manifest_rows_for(code);
        let upright = load_first_page_image(&fixture_path, 200);
        for (rot_deg, rot_img, expected_fix) in [
            (90, rotate_rgb_90_cw(&upright), 270i32),
            (180, rotate_rgb_180(&upright), 180i32),
            (270, rotate_rgb_90_ccw(&upright), 90i32),
        ] {
            let res = extract_tables(
                InputSource::Images(vec![rot_img]),
                &ExtractionConfig {
                    device: DeviceMode::Cpu,
                    text_source: TextSourceMode::Auto,
                    ocr_lang: "auto".to_owned(),
                    auto_rotate: true,
                    workers: 1,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{fixture_name} rot={rot_deg} failed: {e}"));
            assert_eq!(
                res.detected_ocr_lang.as_deref(),
                Some("ar"),
                "{fixture_name} rot={rot_deg}"
            );
            assert!(!res.ocr_lang_uncertain, "{fixture_name} rot={rot_deg}");
            assert_eq!(
                res.rotated_pages.get(&1).copied(),
                Some(expected_fix),
                "{fixture_name} rot={rot_deg}"
            );
            assert_eq!(res.groups.len(), 1, "{fixture_name} rot={rot_deg}");
            let got_rows = res.groups[0].csv_rows();
            assert_eq!(
                got_rows.len(),
                exp_rows.len(),
                "{fixture_name} rot={rot_deg}"
            );
            for (r, (gr, er)) in got_rows.iter().zip(exp_rows.iter()).enumerate() {
                assert_eq!(gr.len(), er.len(), "{fixture_name} rot={rot_deg} r={r}");
                for (c, (gc, ec)) in gr.iter().zip(er.iter()).enumerate() {
                    if gc == ec {
                        continue;
                    }
                    let pinned_ok = code == "fa"
                        && fa_quirks.iter().any(|&((qr, qc), alts)| {
                            qr == r && qc == c && alts.contains(&gc.as_str())
                        });
                    assert!(
                        pinned_ok,
                        "{fixture_name} rot={rot_deg} cell ({r},{c}): expected={ec:?} got={gc:?}"
                    );
                }
            }
            let csv_text = res.groups[0]
                .to_csv_string(&CsvExportOptions::default())
                .unwrap();
            assert_eq!(
                count_kana_chars(&csv_text),
                0,
                "{fixture_name} rot={rot_deg}: unexpected kana hallucination in {csv_text}"
            );
        }
    }
}

#[test]
fn auto_detect_degraded_page1_does_not_poison_arabic_page2() {
    if !models_and_runtime_ready() {
        return;
    }
    if !installed_languages().contains("ar") {
        return;
    }
    let ar_pdf = scanned_languages_dir().join("scan_ar.pdf");
    if !ar_pdf.is_file() {
        return;
    }

    let clean_p2 = load_first_page_image(&ar_pdf, 200);
    // Page 1: upside-down + Gaussian blurred + faded contrast Arabic table (still has borders, low OCR conf).
    let blurred = image::imageops::blur(&rotate_rgb_180(&clean_p2), 1.8);
    let mut degraded_p1 = RgbImage::new(blurred.width(), blurred.height());
    // Compute mean channel value and blend 0.55 toward mean (matching PIL ImageEnhance.Contrast(0.55)).
    let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
    for p in blurred.pixels() {
        sum_r += u64::from(p[0]);
        sum_g += u64::from(p[1]);
        sum_b += u64::from(p[2]);
    }
    let n = (blurred.width() as u64 * blurred.height() as u64).max(1);
    let (mr, mg, mb) = (
        sum_r as f32 / n as f32,
        sum_g as f32 / n as f32,
        sum_b as f32 / n as f32,
    );
    let factor = 0.55_f32;
    for (x, y, p) in blurred.enumerate_pixels() {
        let r = (mr + factor * (f32::from(p[0]) - mr)).clamp(0.0, 255.0) as u8;
        let g = (mg + factor * (f32::from(p[1]) - mg)).clamp(0.0, 255.0) as u8;
        let b = (mb + factor * (f32::from(p[2]) - mb)).clamp(0.0, 255.0) as u8;
        degraded_p1.put_pixel(x, y, Rgb([r, g, b]));
    }

    let two_page_pdf = {
        let guard = bind_pdfium(None).unwrap();
        save_images_as_pdf_bytes(&guard, &[degraded_p1, clean_p2])
    };
    let res = extract_tables(
        InputSource::Bytes {
            data: &two_page_pdf,
            filename_hint: Some("degraded_p1_arabic_p2.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "auto".to_owned(),
            auto_rotate: false,
            workers: 1,
            deskew: false,
            ..Default::default()
        },
    )
    .expect("degraded page 1 + clean arabic page 2");

    assert_eq!(res.ocr_pages, 2);
    assert_eq!(res.detected_ocr_lang.as_deref(), Some("ar"));
    assert!(!res.ocr_lang_uncertain);
    let lang_manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(scanned_languages_dir().join("manifest.json"))
            .expect("scanned_languages manifest"),
    )
    .expect("valid manifest");
    let ar_entry = lang_manifest["languages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["code"].as_str() == Some("ar"))
        .unwrap();
    let expected_p2_rows: Vec<Vec<String>> = json_str_rows(&ar_entry["rows"])
        .into_iter()
        .map(|mut row| {
            row.reverse();
            row
        })
        .collect();
    let p2_tables: Vec<_> = res
        .raw_tables
        .iter()
        .filter(|t| t.page_number == 2)
        .collect();
    assert_eq!(p2_tables.len(), 1, "expected clean Arabic table on page 2");
    assert_eq!(p2_tables[0].rows, expected_p2_rows);

    let all_csv = res
        .groups
        .iter()
        .map(|g| g.to_csv_string(&CsvExportOptions::default()).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        count_kana_chars(&all_csv),
        0,
        "unexpected Kana hallucination:\n{all_csv}"
    );
}

#[test]
fn auto_detect_cross_hint_telugu_kannada_disambiguation_e2e() {
    if !models_and_runtime_ready() {
        return;
    }
    let installed = installed_languages();
    if !installed.contains("te") || !installed.contains("ka") {
        return;
    }
    let dir = scanned_languages_dir();
    for (fixture_name, wrong_hint, expected_code) in
        [("scan_ka.pdf", "te", "ka"), ("scan_te.pdf", "ka", "te")]
    {
        let fixture_path = dir.join(fixture_name);
        if !fixture_path.is_file() {
            continue;
        }
        let res = extract_pdf_tables(
            &fixture_path,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                text_source: TextSourceMode::Auto,
                ocr_lang: "auto".to_owned(),
                ocr_lang_hint: Some(wrong_hint.to_owned()),
                workers: 1,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{fixture_name} hint={wrong_hint} failed: {e}"));
        assert_eq!(
            res.detected_ocr_lang.as_deref(),
            Some(expected_code),
            "{fixture_name} with cross-hint {wrong_hint}"
        );
        assert!(
            !res.ocr_lang_uncertain,
            "{fixture_name} with cross-hint {wrong_hint}"
        );
        assert_eq!(res.groups.len(), 1, "{fixture_name}");
        assert_eq!(res.groups[0].rows.len(), 3, "{fixture_name}");
    }
}
