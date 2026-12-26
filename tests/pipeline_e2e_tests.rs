use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use image::codecs::png::PngEncoder;
use image::{DynamicImage, GenericImageView, ImageEncoder, ImageReader, Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180};
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::exporter::{CsvExportOptions, compute_result_quality};
use pdf_table_extractor::languages::get_languages_dir;
use pdf_table_extractor::models::{
    DebugImageFormat, DeviceMode, ExtractionConfig, LayoutMode, MatchReason, MergeMode,
    NumberFormatMode, TableGroup, TextSourceMode,
};
use pdf_table_extractor::pdf_loader::pdfium_render::prelude::{
    PdfPageImageObject, PdfPageObjectsCommon, PdfPagePaperSize, PdfPageTextObject, PdfPoints,
};
use pdf_table_extractor::pdf_loader::{InputSource, PdfiumGuard, bind_pdfium, open_input_pages};
use pdf_table_extractor::{extract_pdf_tables, extract_tables, extract_tables_with_progress};

fn sample_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(name)
}

fn local_tests_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests");
    dir.is_dir().then_some(dir)
}

fn models_and_runtime_ready() -> bool {
    if !sample_path("warn_report.pdf").is_file() {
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

fn read_csv_rows(path: &Path) -> Vec<Vec<String>> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .from_path(path)
        .expect("open golden csv");
    rdr.records()
        .map(|rec| {
            rec.expect("csv record")
                .iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn save_images_as_pdf_bytes(guard: &PdfiumGuard, images: &[RgbImage]) -> Vec<u8> {
    let mut doc = guard.pdfium().create_new_pdf().unwrap();
    for img in images {
        // 72 pt/in at 200 DPI equivalent page size so 250 DPI rendering yields crisp detail.
        let pt_w = (img.width() as f32) * 72.0 / 200.0;
        let pt_h = (img.height() as f32) * 72.0 / 200.0;
        let mut page = doc
            .pages_mut()
            .create_page_at_end(PdfPagePaperSize::Custom(
                PdfPoints::new(pt_w),
                PdfPoints::new(pt_h),
            ))
            .unwrap();
        let dyn_img = DynamicImage::ImageRgb8(img.clone());
        let mut img_obj = PdfPageImageObject::new(&doc, &dyn_img).unwrap();
        img_obj.scale(pt_w, pt_h).unwrap();
        page.objects_mut().add_image_object(img_obj).unwrap();
    }
    doc.save_to_bytes().unwrap()
}

fn render_table_image_from_raster_spec(
    cols: &[u32],
    rows: &[&[&str]],
    row_h: u32,
    blank_rows_bottom: usize,
) -> RgbImage {
    let margin_x = 120u32;
    let margin_y = 120u32;
    let total_w: u32 = cols.iter().sum();
    let total_rows = rows.len() + blank_rows_bottom;
    let total_h = row_h * (total_rows as u32);
    let img_w = total_w + margin_x * 2;
    let img_h = total_h + margin_y * 2;
    let mut img = RgbImage::from_pixel(img_w, img_h, Rgb([255, 255, 255]));

    for r in 0..=total_rows {
        let y = margin_y + (r as u32) * row_h;
        for x in margin_x..=(margin_x + total_w) {
            for dy in 0..3u32 {
                if y + dy < img_h && x < img_w {
                    img.put_pixel(x, y + dy, Rgb([20, 20, 20]));
                }
            }
        }
    }
    let mut cx = margin_x;
    let draw_vline = |canvas: &mut RgbImage, vx: u32| {
        for y in margin_y..=(margin_y + total_h) {
            for dx in 0..3u32 {
                if vx + dx < img_w && y < img_h {
                    canvas.put_pixel(vx + dx, y, Rgb([20, 20, 20]));
                }
            }
        }
    };
    draw_vline(&mut img, cx);
    for &cw in cols {
        cx += cw;
        draw_vline(&mut img, cx);
    }

    // Stamp simple crisp 5x7 pixel bitmap text (scale=3 => 15x21px glyphs) inside each cell.
    for (r_idx, row) in rows.iter().enumerate() {
        let mut cell_x = margin_x;
        let cell_y = margin_y + (r_idx as u32) * row_h;
        for (c_idx, &cell) in row.iter().enumerate() {
            draw_ascii_bitmap(
                &mut img,
                cell,
                cell_x + 18,
                cell_y + 22,
                3,
                Rgb([15, 15, 15]),
            );
            cell_x += cols[c_idx];
        }
    }
    img
}

/// Draw crisp uppercase/digit/symbol ASCII glyphs at `scale` without external font dependencies.
fn draw_ascii_bitmap(img: &mut RgbImage, text: &str, x0: u32, y0: u32, scale: u32, color: Rgb<u8>) {
    let mut cx = x0;
    for ch in text.chars() {
        let bits = ascii_5x7(ch);
        for (ry, &row_bits) in bits.iter().enumerate() {
            for rx in 0..5u32 {
                if (row_bits >> (4 - rx)) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = cx + rx * scale + dx;
                            let py = y0 + (ry as u32) * scale + dy;
                            if px < img.width() && py < img.height() {
                                img.put_pixel(px, py, color);
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn ascii_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

fn assert_background_checks_arithmetic(group: &TableGroup) {
    assert_eq!(group.rows.len(), 56);
    assert_eq!(group.rows[55][0], "Totals");
    for col_idx in 1..25 {
        let sum: i64 = group.rows[..55]
            .iter()
            .filter_map(|row| {
                let s = row[col_idx].trim().replace([',', ' '], "");
                (!s.is_empty()).then(|| s.parse::<i64>().expect("numeric NICS cell"))
            })
            .sum();
        let expected: i64 = group.rows[55][col_idx]
            .trim()
            .replace([',', ' '], "")
            .parse()
            .expect("numeric Totals cell");
        assert_eq!(
            sum, expected,
            "background_checks col {col_idx} sum mismatch"
        );
    }
}

fn assert_warn_report_arithmetic(groups: &[TableGroup]) {
    assert_eq!(groups.len(), 2);
    let notices = &groups[0];
    let summary = &groups[1];
    assert_eq!(notices.rows.len(), 633);
    assert_eq!(notices.schema.num_columns, 7);
    assert_eq!(summary.rows.len(), 10);
    assert_eq!(summary.schema.num_columns, 9);

    let active_rows: Vec<&Vec<String>> = notices
        .rows
        .iter()
        .filter(|r| !r[3].to_ascii_uppercase().contains("CANCELLED"))
        .collect();
    assert_eq!(active_rows.len(), 632);
    let total_emp: i64 = active_rows
        .iter()
        .map(|r| r[5].replace(',', "").parse::<i64>().unwrap())
        .sum();
    assert_eq!(total_emp, 53_454);

    for col_idx in 1..9 {
        let sum: i64 = summary.rows[..9]
            .iter()
            .map(|r| r[col_idx].replace(',', "").parse::<i64>().unwrap())
            .sum();
        let expected: i64 = summary.rows[9][col_idx].replace(',', "").parse().unwrap();
        assert_eq!(sum, expected, "warn_report summary col {col_idx}");
    }
}

fn assert_group_matches_golden_if_present(group: &TableGroup, expected_rel: &str) {
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };
    let golden_path = tests_dir.join("expected").join(expected_rel);
    if !golden_path.is_file() {
        return;
    }
    let expected_rows = read_csv_rows(&golden_path);
    assert_eq!(
        group.csv_rows(),
        expected_rows,
        "CSV row mismatch against golden {expected_rel}"
    );
    let expected_text = fs::read_to_string(&golden_path).unwrap();
    let actual_text = group
        .to_csv_string(&CsvExportOptions::default())
        .expect("serialize csv");
    assert_eq!(
        actual_text, expected_text,
        "Serialized CSV text mismatch against {expected_rel}"
    );
}

fn assert_group_matches_golden_exact_with_quirks(
    group: &TableGroup,
    expected_rel: &str,
    known_quirks: &[((usize, usize), &str)],
) {
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };
    let golden_path = tests_dir.join("expected").join(expected_rel);
    if !golden_path.is_file() {
        return;
    }
    let expected_rows = read_csv_rows(&golden_path);
    let actual_rows = group.csv_rows();
    assert_eq!(
        actual_rows.len(),
        expected_rows.len(),
        "{expected_rel}: row count mismatch"
    );
    let mut unexpected = Vec::new();
    for (r, (ar, er)) in actual_rows.iter().zip(expected_rows.iter()).enumerate() {
        assert_eq!(ar.len(), er.len(), "{expected_rel} row {r}: col count");
        for (c, (ac, ec)) in ar.iter().zip(er.iter()).enumerate() {
            if ac == ec {
                continue;
            }
            if known_quirks
                .iter()
                .any(|&((qr, qc), qv)| qr == r && qc == c && ac == qv)
            {
                continue;
            }
            unexpected.push(format!("({r},{c}): expected={ec:?} got={ac:?}"));
        }
    }
    assert!(
        unexpected.is_empty(),
        "{expected_rel}: unexpected forced-OCR cell diffs:\n{}",
        unexpected.join("\n")
    );
}

#[test]
fn config_validation_rejects_invalid_backend_and_bounds() {
    let err_backend = extract_pdf_tables(
        sample_path("foo.pdf"),
        &ExtractionConfig {
            backend: "nonexistent".to_owned(),
            ..Default::default()
        },
    )
    .expect_err("unknown backend must be rejected");
    assert!(matches!(err_backend, PdfToCsvError::InvalidConfig(_)));

    let err_dpi = extract_tables(
        InputSource::Path(sample_path("foo.pdf")),
        &ExtractionConfig {
            dpi: 12,
            ..Default::default()
        },
    )
    .expect_err("invalid DPI must be rejected");
    assert!(matches!(err_dpi, PdfToCsvError::InvalidConfig(_)));
}

#[test]
fn all_six_sample_pdfs_extract_cleanly_with_exact_shapes_and_fast_path() {
    if !models_and_runtime_ready() {
        eprintln!("Skipping E2E test: ONNX models not cached");
        return;
    }

    // 1. foo.pdf (1p digital)
    for text_source in [TextSourceMode::Auto, TextSourceMode::Native] {
        let res = extract_pdf_tables(
            sample_path("foo.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                text_source,
                workers: if text_source == TextSourceMode::Auto {
                    0
                } else {
                    1
                },
                ..Default::default()
            },
        )
        .expect("foo.pdf");
        assert_eq!(res.total_pages, 1);
        assert_eq!(
            (res.native_text_pages, res.ocr_pages, res.layout_pages),
            (1, 0, 0)
        );
        assert_eq!(res.groups.len(), 1);
        assert!(res.groups[0].schema.has_header);
        assert_eq!(res.groups[0].schema.num_columns, 7);
        assert_eq!(res.groups[0].rows.len(), 5);
        assert_eq!(res.groups[0].headers()[0], "Cycle Name");
        assert_eq!(res.groups[0].rows[0][0], "2012_2");
        assert_eq!(res.groups[0].rows[4][0], "4171_1");
        assert_eq!(res.groups[0].rows[4][2], "173.9");
        assert_eq!(res.groups[0].rows[4][6], "0.5%");
        assert_group_matches_golden_if_present(&res.groups[0], "foo/table_01.csv");
    }

    // LayoutMode::Always runs ONNX layout even on pure-digital foo.pdf (`layout_pages == 1`)
    let res_always_layout = extract_pdf_tables(
        sample_path("foo.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            layout: LayoutMode::Always,
            ..Default::default()
        },
    )
    .expect("foo.pdf layout always");
    assert_eq!(res_always_layout.layout_pages, 1);
    assert_eq!(res_always_layout.groups.len(), 1);
    assert_eq!(res_always_layout.groups[0].rows.len(), 5);

    // 2. foo_scanned.pdf (1p scanned)
    let res_scanned = extract_pdf_tables(
        sample_path("foo_scanned.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            deskew: true,
            text_source: TextSourceMode::Auto,
            ..Default::default()
        },
    )
    .expect("foo_scanned.pdf");
    assert_eq!(res_scanned.total_pages, 1);
    assert_eq!(
        (res_scanned.native_text_pages, res_scanned.ocr_pages),
        (0, 1)
    );
    assert_eq!(res_scanned.groups.len(), 1);
    assert!(res_scanned.groups[0].schema.has_header);
    assert_eq!(res_scanned.groups[0].schema.num_columns, 7);
    assert_eq!(res_scanned.groups[0].rows.len(), 5);
    assert_eq!(res_scanned.groups[0].headers()[0], "Cycle Name");
    assert_eq!(res_scanned.groups[0].rows[0][0], "2012_2");
    assert_eq!(res_scanned.groups[0].rows[4][0], "4171_1");
    assert_eq!(res_scanned.groups[0].rows[4][2], "173.9");
    assert_eq!(res_scanned.groups[0].rows[4][6], "0.5%");
    assert_group_matches_golden_if_present(&res_scanned.groups[0], "foo/table_01.csv");

    // TextSourceMode::Native on foo_scanned.pdf skips OCR and extracts 0 tables.
    let res_native_scan = extract_pdf_tables(
        sample_path("foo_scanned.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Native,
            ..Default::default()
        },
    )
    .expect("native on scanned");
    assert_eq!(
        (res_native_scan.native_text_pages, res_native_scan.ocr_pages),
        (1, 0)
    );
    assert!(res_native_scan.groups.is_empty());

    // 3. multiple_tables.pdf (1p digital)
    let res_multi = extract_pdf_tables(
        sample_path("multiple_tables.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .expect("multiple_tables.pdf");
    assert_eq!(res_multi.total_pages, 1);
    assert_eq!((res_multi.native_text_pages, res_multi.ocr_pages), (1, 0));
    assert_eq!(res_multi.groups.len(), 2);
    assert!(!res_multi.groups[0].schema.has_header);
    assert_eq!(
        (
            res_multi.groups[0].rows.len(),
            res_multi.groups[0].schema.num_columns
        ),
        (7, 4)
    );
    assert!(!res_multi.groups[1].schema.has_header);
    assert_eq!(
        (
            res_multi.groups[1].rows.len(),
            res_multi.groups[1].schema.num_columns
        ),
        (3, 3)
    );
    assert_group_matches_golden_if_present(&res_multi.groups[0], "multiple_tables/table_01.csv");
    assert_group_matches_golden_if_present(&res_multi.groups[1], "multiple_tables/table_02.csv");

    // 4. twotables_1.pdf (1p digital)
    let res_two = extract_pdf_tables(
        sample_path("twotables_1.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .expect("twotables_1.pdf");
    assert_eq!(res_two.total_pages, 1);
    assert_eq!((res_two.native_text_pages, res_two.ocr_pages), (1, 0));
    assert_eq!(res_two.groups.len(), 2);
    assert_eq!(
        (
            res_two.groups[0].rows.len(),
            res_two.groups[0].schema.num_columns
        ),
        (2, 10)
    );
    assert_eq!(
        (
            res_two.groups[1].rows.len(),
            res_two.groups[1].schema.num_columns
        ),
        (3, 9)
    );
    assert_eq!(
        res_two.groups[1].title(),
        Some("DISEASE OUTBREAKS OF PREVIOUS WEEKS REPORTED LATE")
    );
    assert_group_matches_golden_if_present(&res_two.groups[0], "twotables_1/table_01.csv");
    assert_group_matches_golden_if_present(&res_two.groups[1], "twotables_1/table_02.csv");

    // 5. background_checks.pdf (1p digital)
    let res_bg = extract_pdf_tables(
        sample_path("background_checks.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            ..Default::default()
        },
    )
    .expect("background_checks.pdf");
    assert_eq!(res_bg.total_pages, 1);
    assert_eq!((res_bg.native_text_pages, res_bg.ocr_pages), (1, 0));
    assert_eq!(res_bg.groups.len(), 1);
    assert_eq!(
        (
            res_bg.groups[0].rows.len(),
            res_bg.groups[0].schema.num_columns
        ),
        (56, 25)
    );
    assert_eq!(
        res_bg.groups[0].title(),
        Some("NICS Firearm Background Checks November - 2015")
    );
    assert_background_checks_arithmetic(&res_bg.groups[0]);
    assert_group_matches_golden_if_present(&res_bg.groups[0], "background_checks/table_01.csv");

    // 6. warn_report.pdf (16p digital, fast path skips ONNX layout!)
    let progress_log: Arc<Mutex<Vec<(usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
    let progress_ref = Arc::clone(&progress_log);
    let res_warn = extract_tables_with_progress(
        InputSource::Path(sample_path("warn_report.pdf")),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            workers: 0,
            ..Default::default()
        },
        move |cur, tot, _lbl| {
            progress_ref.lock().unwrap().push((cur, tot));
        },
    )
    .expect("warn_report.pdf");
    assert_eq!(res_warn.total_pages, 16);
    assert_eq!(res_warn.processed_pages, (1..=16).collect::<Vec<_>>());
    assert_eq!((res_warn.native_text_pages, res_warn.ocr_pages), (16, 0));
    assert_eq!(
        res_warn.layout_pages, 0,
        "pure-digital warn_report must skip ONNX layout"
    );
    assert_eq!(res_warn.groups.len(), 2);
    assert_warn_report_arithmetic(&res_warn.groups);
    assert_group_matches_golden_if_present(&res_warn.groups[0], "warn_report/table_01.csv");
    assert_group_matches_golden_if_present(&res_warn.groups[1], "warn_report/table_02.csv");
    assert_eq!(progress_log.lock().unwrap().len(), 16);
}

#[test]
fn sample_digital_pdfs_forced_ocr_accuracy() {
    if !models_and_runtime_ready() {
        return;
    }

    // foo.pdf forced OCR
    let foo_ocr = extract_pdf_tables(
        sample_path("foo.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .expect("foo ocr");
    assert_eq!((foo_ocr.native_text_pages, foo_ocr.ocr_pages), (0, 1));
    assert_eq!(foo_ocr.groups.len(), 1);
    assert_eq!(
        (
            foo_ocr.groups[0].rows.len(),
            foo_ocr.groups[0].schema.num_columns
        ),
        (5, 7)
    );
    assert_group_matches_golden_exact_with_quirks(&foo_ocr.groups[0], "foo/table_01.csv", &[]);

    // multiple_tables.pdf forced OCR
    let multi_ocr = extract_pdf_tables(
        sample_path("multiple_tables.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .expect("multiple_tables ocr");
    assert_eq!(multi_ocr.groups.len(), 2);
    assert_eq!(
        (
            multi_ocr.groups[0].rows.len(),
            multi_ocr.groups[0].schema.num_columns
        ),
        (7, 4)
    );
    assert_eq!(
        (
            multi_ocr.groups[1].rows.len(),
            multi_ocr.groups[1].schema.num_columns
        ),
        (3, 3)
    );
    assert_group_matches_golden_exact_with_quirks(
        &multi_ocr.groups[0],
        "multiple_tables/table_01.csv",
        &[],
    );
    assert_group_matches_golden_exact_with_quirks(
        &multi_ocr.groups[1],
        "multiple_tables/table_02.csv",
        &[],
    );

    // twotables_1.pdf forced OCR (cell-exact with the 3 explicitly pinned single-model OCR cells)
    let two_ocr = extract_pdf_tables(
        sample_path("twotables_1.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .expect("twotables_1 ocr");
    assert_eq!(two_ocr.groups.len(), 2);
    assert_eq!(
        (
            two_ocr.groups[0].rows.len(),
            two_ocr.groups[0].schema.num_columns
        ),
        (2, 10)
    );
    assert_eq!(
        (
            two_ocr.groups[1].rows.len(),
            two_ocr.groups[1].schema.num_columns
        ),
        (3, 9)
    );
    assert_group_matches_golden_exact_with_quirks(
        &two_ocr.groups[0],
        "twotables_1/table_01.csv",
        &[((2, 3), "XX. Acute Diarrhoeal Disease")],
    );
    assert_group_matches_golden_exact_with_quirks(
        &two_ocr.groups[1],
        "twotables_1/table_02.csv",
        &[((1, 3), "Xxi. Acute Diarrhoeal Disease"), ((2, 0), "")],
    );

    // background_checks.pdf forced OCR
    let bg_ocr = extract_pdf_tables(
        sample_path("background_checks.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .expect("background_checks ocr");
    assert_eq!(bg_ocr.groups.len(), 1);
    assert_background_checks_arithmetic(&bg_ocr.groups[0]);
}

#[test]
fn workers_4_is_bit_identical_to_workers_1_digital_ocr_and_auto_lang() {
    if !models_and_runtime_ready() {
        return;
    }

    // 1. Full 16-page warn_report.pdf digital fast-path: workers=1 vs workers=4
    let res_seq = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            workers: 1,
            ..Default::default()
        },
    )
    .expect("warn workers=1");
    let res_par = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            workers: 4,
            ..Default::default()
        },
    )
    .expect("warn workers=4");

    assert_eq!(res_seq.processed_pages, res_par.processed_pages);
    assert_eq!(res_seq.raw_tables, res_par.raw_tables);
    assert_eq!(res_seq.groups.len(), res_par.groups.len());
    for (g1, g2) in res_seq.groups.iter().zip(res_par.groups.iter()) {
        assert_eq!(
            g1.to_csv_string(&CsvExportOptions::default()).unwrap(),
            g2.to_csv_string(&CsvExportOptions::default()).unwrap(),
        );
        assert_eq!(g1.sources, g2.sources);
    }

    // 2. Multi-page forced OCR (warn_report pages 1..=4): workers=1 vs workers=4
    let ocr_seq = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            pages: Some("1-4".to_owned()),
            borderless_tables: false,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "en".to_owned(),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("ocr workers=1");
    let ocr_par = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            pages: Some("1-4".to_owned()),
            borderless_tables: false,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "en".to_owned(),
            workers: 4,
            ..Default::default()
        },
    )
    .expect("ocr workers=4");
    assert_eq!(ocr_seq.ocr_pages, 4);
    assert_eq!(ocr_par.ocr_pages, 4);
    assert_eq!(ocr_seq.groups.len(), 1);
    assert_eq!(ocr_par.groups.len(), 1);
    assert_eq!(
        ocr_seq.groups[0]
            .to_csv_string(&CsvExportOptions::default())
            .unwrap(),
        ocr_par.groups[0]
            .to_csv_string(&CsvExportOptions::default())
            .unwrap(),
    );

    // 3. Multi-page auto-lang OCR: workers=1 vs workers=4 resolve same detected_ocr_lang & CSV
    let auto_seq = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            pages: Some("1-3".to_owned()),
            borderless_tables: false,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("auto workers=1");
    let auto_par = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            pages: Some("1-3".to_owned()),
            borderless_tables: false,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            workers: 4,
            ..Default::default()
        },
    )
    .expect("auto workers=4");
    assert_eq!(auto_seq.detected_ocr_lang, auto_par.detected_ocr_lang);
    assert_eq!(
        auto_seq.groups[0]
            .to_csv_string(&CsvExportOptions::default())
            .unwrap(),
        auto_par.groups[0]
            .to_csv_string(&CsvExportOptions::default())
            .unwrap(),
    );
}

#[test]
fn mixed_digital_and_scanned_pages_merge_cleanly() {
    if !models_and_runtime_ready() {
        return;
    }

    // Build a 4-page hybrid PDF:
    //   p1: digital foo.pdf
    //   p2: digital warn_report.pdf page 1 (36 data rows)
    //   p3: rasterized scan of warn_report.pdf page 2 (43 data rows) -> merged into warn group (79 rows)
    //   p4: rasterized scan of multiple_tables.pdf -> 2 separate groups
    let warn_opened = open_input_pages(
        InputSource::Path(sample_path("warn_report.pdf")),
        &ExtractionConfig {
            pages: Some("2".to_owned()),
            dpi: 200,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .unwrap();
    let warn_p2_img = warn_opened
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .pop()
        .unwrap()
        .image;

    let multi_opened = open_input_pages(
        InputSource::Path(sample_path("multiple_tables.pdf")),
        &ExtractionConfig {
            dpi: 200,
            text_source: TextSourceMode::Ocr,
            ..Default::default()
        },
    )
    .unwrap();
    let multi_img = multi_opened
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .pop()
        .unwrap()
        .image;

    let hybrid_bytes = {
        let guard = bind_pdfium(None).unwrap();
        let scan_w_bytes = save_images_as_pdf_bytes(&guard, &[warn_p2_img]);
        let scan_m_bytes = save_images_as_pdf_bytes(&guard, &[multi_img]);

        let foo_doc = guard
            .pdfium()
            .load_pdf_from_file(&sample_path("foo.pdf"), None)
            .unwrap();
        let warn_doc = guard
            .pdfium()
            .load_pdf_from_file(&sample_path("warn_report.pdf"), None)
            .unwrap();
        let scan_w_doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&scan_w_bytes, None)
            .unwrap();
        let scan_m_doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&scan_m_bytes, None)
            .unwrap();

        let mut out_doc = guard.pdfium().create_new_pdf().unwrap();
        out_doc
            .pages_mut()
            .copy_pages_from_document(&foo_doc, "1", 0)
            .unwrap();
        out_doc
            .pages_mut()
            .copy_pages_from_document(&warn_doc, "1", 1)
            .unwrap();
        out_doc
            .pages_mut()
            .copy_pages_from_document(&scan_w_doc, "1", 2)
            .unwrap();
        out_doc
            .pages_mut()
            .copy_pages_from_document(&scan_m_doc, "1", 3)
            .unwrap();
        out_doc.save_to_bytes().unwrap()
    };

    let res = extract_tables(
        InputSource::Bytes {
            data: &hybrid_bytes,
            filename_hint: Some("mixed.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            borderless_tables: false,
            text_source: TextSourceMode::Auto,
            merge: MergeMode::Schema,
            ..Default::default()
        },
    )
    .expect("mixed pdf extraction");

    assert_eq!(res.total_pages, 4);
    assert_eq!((res.native_text_pages, res.ocr_pages), (2, 2));
    assert_eq!(res.groups.len(), 4);

    let warn_grp = res
        .groups
        .iter()
        .find(|g| g.page_numbers() == vec![2, 3])
        .expect("warn merged across digital p2 and scanned p3");
    assert_eq!(warn_grp.rows.len(), 79);
    assert_eq!(warn_grp.sources[0].matched_as, MatchReason::Initial);
    assert_eq!(warn_grp.sources[1].matched_as, MatchReason::Continuation);
}

#[test]
fn rotated_scans_auto_rotate_90_180_270_and_bates_hybrid_and_respect_disable() {
    if !models_and_runtime_ready() {
        return;
    }

    let foo_scan = open_input_pages(
        InputSource::Path(sample_path("foo_scanned.pdf")),
        &ExtractionConfig {
            dpi: 200,
            ..Default::default()
        },
    )
    .unwrap()
    .collect::<Result<Vec<_>, _>>()
    .unwrap()
    .pop()
    .unwrap()
    .image;

    for (rot_img, expected_fix_cw) in [
        (rotate_rgb_90_cw(&foo_scan), 270i32),
        (rotate_rgb_180(&foo_scan), 180i32),
        (rotate_rgb_90_ccw(&foo_scan), 90i32),
    ] {
        let pdf_bytes = {
            let guard = bind_pdfium(None).unwrap();
            save_images_as_pdf_bytes(&guard, &[rot_img])
        };

        let dbg = tempfile::tempdir().unwrap();
        let res = extract_tables(
            InputSource::Bytes {
                data: &pdf_bytes,
                filename_hint: Some(format!("rot_{expected_fix_cw}.pdf")),
            },
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                auto_rotate: true,
                deskew: true,
                debug_dir: Some(dbg.path().to_path_buf()),
                ..Default::default()
            },
        )
        .expect("rotated scan");
        assert_eq!(res.rotated_pages.get(&1).copied(), Some(expected_fix_cw));
        assert!(
            res.warnings
                .iter()
                .any(|w| w.contains(&format!("Page 1: auto-rotated {expected_fix_cw}°"))),
            "missing rotation warning in {:?}",
            res.warnings
        );
        assert_eq!(res.groups.len(), 1);
        assert_eq!(
            (res.groups[0].rows.len(), res.groups[0].schema.num_columns),
            (5, 7)
        );
        assert_eq!(res.groups[0].headers()[0], "Cycle Name");

        // Debug overlay should be saved upright
        assert_eq!(res.debug_images.len(), 1);
        let dbg_im = ImageReader::open(&res.debug_images[0])
            .unwrap()
            .decode()
            .unwrap();
        let (dw, dh) = dbg_im.dimensions();
        assert!(dw < dh || (foo_scan.width() > foo_scan.height() && dw > dh));
    }

    // auto_rotate = false leaves rotated_pages empty
    let rot90_bytes = {
        let guard = bind_pdfium(None).unwrap();
        save_images_as_pdf_bytes(&guard, &[rotate_rgb_90_cw(&foo_scan)])
    };
    let res_no_rot = extract_tables(
        InputSource::Bytes {
            data: &rot90_bytes,
            filename_hint: None,
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            auto_rotate: false,
            ..Default::default()
        },
    )
    .expect("auto_rotate false");
    assert!(res_no_rot.rotated_pages.is_empty());
    assert!(
        !res_no_rot
            .warnings
            .iter()
            .any(|w| w.contains("auto-rotated"))
    );

    // Hybrid Bates-stamped 0.0-skew 90° CW rotated scan auto-rotates cleanly
    let straight = render_table_image_from_raster_spec(
        &[220, 320, 240],
        &[
            &["CODE", "ITEM", "AMOUNT"],
            &["B-101", "SENSOR", "$120.00"],
            &["B-102", "MOTOR", "$450.00"],
            &["B-103", "RELAY", "$85.50"],
        ],
        76,
        0,
    );
    let rot_90_cw = rotate_rgb_90_cw(&straight);
    let stamped_bytes = {
        let guard = bind_pdfium(None).unwrap();
        let mut doc = guard.pdfium().create_new_pdf().unwrap();
        let pt_w = (rot_90_cw.width() as f32) * 72.0 / 200.0;
        let pt_h = (rot_90_cw.height() as f32) * 72.0 / 200.0;
        let mut page = doc
            .pages_mut()
            .create_page_at_end(PdfPagePaperSize::Custom(
                PdfPoints::new(pt_w),
                PdfPoints::new(pt_h),
            ))
            .unwrap();
        let mut img_obj =
            PdfPageImageObject::new(&doc, &DynamicImage::ImageRgb8(rot_90_cw)).unwrap();
        img_obj.scale(pt_w, pt_h).unwrap();
        page.objects_mut().add_image_object(img_obj).unwrap();
        let font = doc.fonts_mut().helvetica();
        let mut stamp =
            PdfPageTextObject::new(&doc, "BATES-0001", font, PdfPoints::new(10.0)).unwrap();
        stamp
            .translate(PdfPoints::new(20.0), PdfPoints::new(18.0))
            .unwrap();
        page.objects_mut().add_text_object(stamp).unwrap();
        drop(page);
        doc.save_to_bytes().unwrap()
    };
    let res_hybrid_rot = extract_tables(
        InputSource::Bytes {
            data: &stamped_bytes,
            filename_hint: Some("bates_rot.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            auto_rotate: true,
            deskew: true,
            ..Default::default()
        },
    )
    .expect("bates hybrid rotated");
    assert_eq!(res_hybrid_rot.rotated_pages.get(&1).copied(), Some(270));
    assert_eq!(res_hybrid_rot.groups.len(), 1);
    assert_eq!(res_hybrid_rot.groups[0].rows.len(), 3);
}

#[test]
fn images_directory_bytes_and_merge_modes_e2e() {
    if !models_and_runtime_ready() {
        return;
    }

    let p1 = render_table_image_from_raster_spec(
        &[240, 320, 220],
        &[
            &["ITEM", "CATEGORY", "PRICE"],
            &["ALPHA", "TOOLS", "$12.50"],
            &["BETA", "TOOLS", "$24.00"],
        ],
        78,
        0,
    );
    let p2 = render_table_image_from_raster_spec(
        &[240, 320, 220],
        &[&["GAMMA", "PARTS", "$31.00"], &["DELTA", "PARTS", "$45.00"]],
        78,
        0,
    );
    let p10 = render_table_image_from_raster_spec(
        &[240, 320, 220],
        &[
            &["ITEM", "CATEGORY", "PRICE"],
            &["OMEGA", "TOOLS", "$99.00"],
        ],
        78,
        0,
    );

    let dir = tempfile::tempdir().unwrap();
    let path1 = dir.path().join("page_1.png");
    let path2 = dir.path().join("page_2.png");
    let path10 = dir.path().join("page_10.png");
    p1.save(&path1).unwrap();
    p2.save(&path2).unwrap();
    p10.save(&path10).unwrap();

    // 1. Directory input -> natural sort page_1, page_2, page_10 -> 1 merged schema group with 5 data rows
    let res_dir = extract_tables(
        InputSource::Path(dir.path().to_path_buf()),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            merge: MergeMode::Schema,
            ..Default::default()
        },
    )
    .expect("directory extraction");
    assert_eq!(res_dir.total_pages, 3);
    assert_eq!(res_dir.processed_pages, vec![1, 2, 3]);
    assert_eq!(res_dir.groups.len(), 1);
    assert_eq!(res_dir.groups[0].rows.len(), 5);
    assert_eq!(
        res_dir.groups[0]
            .sources
            .iter()
            .map(|s| s.matched_as)
            .collect::<Vec<_>>(),
        vec![
            MatchReason::Initial,
            MatchReason::Continuation,
            MatchReason::HeaderMatch
        ]
    );

    // 2. MergeMode::None keeps 3 separate groups
    let res_none = extract_tables(
        InputSource::Path(dir.path().to_path_buf()),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            merge: MergeMode::None,
            ..Default::default()
        },
    )
    .expect("merge none");
    assert_eq!(res_none.groups.len(), 3);

    // 3. MergeMode::All merges everything into 1 group
    let res_all = extract_tables(
        InputSource::Images(vec![p1.clone(), p2.clone(), p10.clone()]),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            merge: MergeMode::All,
            ..Default::default()
        },
    )
    .expect("merge all");
    assert_eq!(res_all.groups.len(), 1);
    assert_eq!(res_all.groups[0].page_numbers(), vec![1, 2, 3]);

    // 4. Single image bytes
    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(
            p1.as_raw(),
            p1.width(),
            p1.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
    let res_bytes = extract_tables(
        InputSource::Bytes {
            data: &png_buf,
            filename_hint: Some("scan.png".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .expect("png bytes");
    assert_eq!(res_bytes.total_pages, 1);
    assert_eq!(res_bytes.groups.len(), 1);
    assert_eq!(res_bytes.groups[0].rows.len(), 2);
}

#[test]
fn debug_overlays_cap_jpeg_max_width_and_merge_modes() {
    if !models_and_runtime_ready() {
        return;
    }

    let baseline = extract_pdf_tables(
        sample_path("warn_report.pdf"),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            pages: Some("1-4".to_owned()),
            borderless_tables: false,
            workers: 1,
            merge: MergeMode::Schema,
            ..Default::default()
        },
    )
    .unwrap();

    for (workers, merge) in [
        (1usize, MergeMode::Schema),
        (4usize, MergeMode::Schema),
        (1usize, MergeMode::All),
        (4usize, MergeMode::All),
    ] {
        let dbg = tempfile::tempdir().unwrap();
        let res = extract_pdf_tables(
            sample_path("warn_report.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                pages: Some("1-4".to_owned()),
                borderless_tables: false,
                workers,
                merge,
                debug_dir: Some(dbg.path().to_path_buf()),
                max_debug_pages: Some(2),
                debug_image_format: DebugImageFormat::Jpeg,
                debug_max_width: Some(600),
                ..Default::default()
            },
        )
        .expect("debug extraction");
        assert_eq!(res.processed_pages, vec![1, 2, 3, 4]);
        assert_eq!(res.debug_images.len(), 2);
        for p in &res.debug_images {
            assert!(p.is_file());
            assert_eq!(p.extension().and_then(|e| e.to_str()), Some("jpg"));
            let im = ImageReader::open(p).unwrap().decode().unwrap();
            assert!(im.width() <= 600);
        }
        if merge == MergeMode::Schema {
            assert_eq!(res.groups.len(), baseline.groups.len());
            assert_eq!(res.groups[0].rows, baseline.groups[0].rows);
        } else {
            assert_eq!(res.groups.len(), 1);
            assert_eq!(res.groups[0].page_numbers(), vec![1, 2, 3, 4]);
        }
    }
}

#[test]
fn strict_verification_catches_empty_and_dropped_rows_and_passes_clean_docs() {
    if !models_and_runtime_ready() {
        return;
    }

    // 1. Blank PDF raises PdfToCsvError::Verification in strict mode
    let blank_pdf = {
        let guard = bind_pdfium(None).unwrap();
        save_images_as_pdf_bytes(
            &guard,
            &[RgbImage::from_pixel(800, 1000, Rgb([255, 255, 255]))],
        )
    };
    let err_blank = extract_tables(
        InputSource::Bytes {
            data: &blank_pdf,
            filename_hint: Some("blank.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect_err("blank PDF must fail strict verification");
    match err_blank {
        PdfToCsvError::Verification {
            message,
            result,
            warnings,
        } => {
            assert!(message.contains("Strict verification failed:"));
            assert!(warnings.iter().any(|w| w.contains("No tables extracted")));
            assert!(result.groups.is_empty());
        }
        other => panic!("expected Verification error, got {other:?}"),
    }

    // 2. Bordered scan with 2 washed-out empty bottom rows -> dropped_empty_rows == 2 -> Verification error
    let washed_img = render_table_image_from_raster_spec(
        &[240, 260, 220],
        &[
            &["ITEM", "REGION", "TOTAL"],
            &["A1", "NORTH", "100"],
            &["B2", "SOUTH", "200"],
        ],
        78,
        2,
    );
    let washed_pdf = {
        let guard = bind_pdfium(None).unwrap();
        save_images_as_pdf_bytes(&guard, &[washed_img])
    };
    let non_strict = extract_tables(
        InputSource::Bytes {
            data: &washed_pdf,
            filename_hint: Some("washed.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            strict_verification: false,
            ..Default::default()
        },
    )
    .unwrap();
    let (qual, _) = compute_result_quality(&non_strict);
    assert!(qual.dropped_empty_rows >= 2);
    assert!(
        non_strict
            .warnings
            .iter()
            .any(|w| w.contains("returned empty OCR text")),
        "missing dropped-row warning: {:?}",
        non_strict.warnings
    );

    let err_strict = extract_tables(
        InputSource::Bytes {
            data: &washed_pdf,
            filename_hint: Some("washed.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            strict_verification: true,
            ..Default::default()
        },
    )
    .expect_err("washed scan must fail strict verification");
    match err_strict {
        PdfToCsvError::Verification {
            result, warnings, ..
        } => {
            assert_eq!(result.groups.len(), 1);
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains("returned empty OCR text"))
            );
        }
        other => panic!("expected Verification error, got {other:?}"),
    }

    // 3. Clean digital and scanned PDFs pass strict verification cleanly
    for sample in ["foo.pdf", "foo_scanned.pdf", "warn_report.pdf"] {
        let ok_res = extract_pdf_tables(
            sample_path(sample),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                borderless_tables: false,
                strict_verification: true,
                ..Default::default()
            },
        )
        .expect("clean sample must pass strict verification");
        assert!(!ok_res.groups.is_empty());
    }
}

#[test]
fn feature_e2e_and_scanned_scenarios_if_present() {
    if !models_and_runtime_ready() {
        return;
    }
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };

    // 1. feature_e2e selected fixtures (European number norm + layout + strict + rotation)
    let feature_dir = tests_dir.join("fixtures").join("feature_e2e");
    if feature_dir.is_dir() {
        let es_res = extract_pdf_tables(
            feature_dir.join("european_spanish_bank_scan.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                csv_delimiter: ';',
                normalize_numbers: NumberFormatMode::European,
                strict_verification: true,
                ..Default::default()
            },
        )
        .expect("es bank scan");
        assert_eq!(es_res.ocr_pages, 1);
        assert_eq!(es_res.groups.len(), 1);
        let csv_out = es_res.groups[0]
            .to_csv_string(&es_res.default_export_options().csv_options())
            .unwrap();
        assert!(csv_out.contains("1234.56;12500.00 €"));

        // Missing OCR rows & sparse faded scans trip strict verification
        assert!(matches!(
            extract_pdf_tables(
                feature_dir.join("missing_ocr_rows_scan.pdf"),
                &ExtractionConfig {
                    device: DeviceMode::Cpu,
                    strict_verification: true,
                    ..Default::default()
                },
            ),
            Err(PdfToCsvError::Verification { .. })
        ));
        assert!(matches!(
            extract_pdf_tables(
                feature_dir.join("sparse_faded_cells_scan.pdf"),
                &ExtractionConfig {
                    device: DeviceMode::Cpu,
                    strict_verification: true,
                    ..Default::default()
                },
            ),
            Err(PdfToCsvError::Verification { .. })
        ));

        // Multipage mixed rotation (workers=1 and workers=2)
        let r_seq = extract_pdf_tables(
            feature_dir.join("multipage_mixed_rotation_scan.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                workers: 1,
                ..Default::default()
            },
        )
        .expect("mixed rotation workers=1");
        let r_par = extract_pdf_tables(
            feature_dir.join("multipage_mixed_rotation_scan.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                workers: 2,
                ..Default::default()
            },
        )
        .expect("mixed rotation workers=2");
        assert_eq!(r_seq.rotated_pages, r_par.rotated_pages);
        assert_eq!(r_seq.groups.len(), 1);
        assert_eq!(r_seq.groups[0].rows, r_par.groups[0].rows);
    }

    // 2. scanned_scenarios selected fixtures (multi-language auto detection + digital parallel)
    let scenarios_dir = tests_dir.join("fixtures").join("scanned_scenarios");
    if scenarios_dir.is_dir() {
        let dig_cover = extract_pdf_tables(
            scenarios_dir.join("digital_cover_then_multipage_tables.pdf"),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "auto".to_owned(),
                workers: 3,
                ..Default::default()
            },
        )
        .expect("digital cover multipage");
        assert_eq!((dig_cover.native_text_pages, dig_cover.ocr_pages), (3, 0));
        assert!(dig_cover.detected_ocr_lang.is_none());
        assert_eq!(dig_cover.groups.len(), 1);
        assert_eq!(dig_cover.groups[0].page_numbers(), vec![2, 3]);
    }
}

#[test]
fn scan_ru_extracts_clean_cyrillic_summa_header() {
    if !models_and_runtime_ready() {
        return;
    }
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };
    let ru_pdf = tests_dir
        .join("fixtures")
        .join("scanned_languages")
        .join("scan_ru.pdf");
    let resolved_ru =
        pdf_table_extractor::languages::resolve_ocr_language_by_name(Some("ru"), None).unwrap();
    if !ru_pdf.is_file() || !resolved_ru.model_path.as_ref().is_some_and(|p| p.is_file()) {
        return;
    }

    let res = extract_pdf_tables(
        &ru_pdf,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("scan_ru.pdf");

    assert_eq!(res.detected_ocr_lang.as_deref(), Some("ru"));
    assert_eq!(res.groups.len(), 1);
    let tbl = &res.groups[0];
    assert_eq!(tbl.schema.headers.len(), 4);
    assert_eq!(
        tbl.schema.headers[3],
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}"
    );
    assert!(
        tbl.schema.headers[3]
            .chars()
            .all(|ch| ('\u{0400}'..='\u{04ff}').contains(&ch))
    );
    assert_eq!(tbl.rows.len(), 3);
    assert!(!res.ocr_lang_uncertain);
}

#[test]
fn extract_tables_with_cancel_aborts_mid_page_on_real_fixture() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    if !models_and_runtime_ready() {
        return;
    }
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };
    let scan_pdf = tests_dir
        .join("fixtures")
        .join("scanned_languages")
        .join("scan_en.pdf");
    if !scan_pdf.is_file() {
        return;
    }

    // Abort on the 3rd cooperative checkpoint (mid-page, after extraction starts).
    let hits = AtomicUsize::new(0);
    let cancel_cb = || -> pdf_table_extractor::Result<()> {
        if hits.fetch_add(1, Ordering::SeqCst) >= 3 {
            return Err(PdfToCsvError::cancelled("mid-page abort"));
        }
        Ok(())
    };
    let err = pdf_table_extractor::extract_tables_with_cancel(
        InputSource::Path(scan_pdf),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            ..Default::default()
        },
        &cancel_cb,
    )
    .expect_err("extract_tables_with_cancel must abort mid-page");
    assert!(matches!(err, PdfToCsvError::Cancelled(ref msg) if msg == "mid-page abort"));
    assert!(hits.load(Ordering::SeqCst) >= 4);
}

#[test]
fn auto_lang_uncertain_flagged_on_unreadable_scan_without_packs_and_false_on_clean_scan() {
    if !models_and_runtime_ready() {
        return;
    }
    let Some(tests_dir) = local_tests_dir() else {
        return;
    };
    let scan_en = tests_dir
        .join("fixtures")
        .join("scanned_languages")
        .join("scan_en.pdf");
    if !scan_en.is_file() {
        return;
    }

    // 1. Clean scan -> ocr_lang_uncertain is false and omitted from JSON & manifest.
    let clean = extract_pdf_tables(
        &scan_en,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("clean scan_en");
    assert_eq!(clean.detected_ocr_lang.as_deref(), Some("en"));
    assert!(!clean.ocr_lang_uncertain);
    assert!(clean.to_dict().get("ocr_lang_uncertain").is_none());

    // 2. Real Cyrillic/Arabic scan run against an isolated lang_dir containing only built-in
    //    PP-OCRv6 + layout models (no Cyrillic/Arabic pack installed) -> falls back to PP-OCRv6
    //    with low non-credible confidence and sets `ocr_lang_uncertain = true`!
    let scan_ar = tests_dir
        .join("fixtures")
        .join("scanned_languages")
        .join("scan_ar.pdf");
    if !scan_ar.is_file() {
        return;
    }
    let real_lang_dir = pdf_table_extractor::languages::get_languages_dir(None);
    let iso_dir = tempfile::tempdir().unwrap();
    let iso_rapid = iso_dir.path().join("rapidocr");
    let iso_layout = iso_dir.path().join("layout");
    std::fs::create_dir_all(&iso_rapid).unwrap();
    std::fs::create_dir_all(&iso_layout).unwrap();
    let link_or_copy = |src: &Path, dst: &Path| {
        std::fs::hard_link(src, dst)
            .or_else(|_| std::fs::copy(src, dst).map(|_| ()))
            .unwrap();
    };
    for fname in ["PP-OCRv6_det_small.onnx", "PP-OCRv6_rec_small.onnx"] {
        let src = real_lang_dir.join("rapidocr").join(fname);
        if !src.is_file() {
            return;
        }
        link_or_copy(&src, &iso_rapid.join(fname));
    }
    for fname in ["pp_lcnet_doc_ori.onnx", "docling_layout_egret_medium.onnx"] {
        let src = real_lang_dir.join("layout").join(fname);
        if !src.is_file() {
            return;
        }
        link_or_copy(&src, &iso_layout.join(fname));
    }
    // Also link cached native runtime libraries (PDFium / ONNX Runtime) so the isolated
    // lang_dir test runs strictly offline and never downloads PDFium on every invocation.
    let real_runtime = real_lang_dir.join("runtime");
    if !real_runtime.is_dir() {
        return;
    }
    for subdir in ["pdfium", "onnxruntime"] {
        let src_sub = real_runtime.join(subdir);
        if !src_sub.is_dir() {
            return;
        }
        let dst_sub = iso_dir.path().join("runtime").join(subdir);
        std::fs::create_dir_all(&dst_sub).unwrap();
        let mut linked_any = false;
        for entry in std::fs::read_dir(&src_sub).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_file() {
                link_or_copy(&path, &dst_sub.join(entry.file_name()));
                linked_any = true;
            }
        }
        if !linked_any {
            return;
        }
    }

    let uncertain_res = extract_pdf_tables(
        &scan_ar,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Ocr,
            ocr_lang: "auto".to_owned(),
            lang_dir: Some(iso_dir.path().to_path_buf()),
            workers: 1,
            ..Default::default()
        },
    )
    .expect("scan_ar without ar pack");
    assert!(
        uncertain_res.ocr_lang_uncertain,
        "Arabic scan without ar pack must set ocr_lang_uncertain=true: {:?}",
        uncertain_res.to_dict()
    );
    assert_eq!(
        uncertain_res.to_dict().get("ocr_lang_uncertain"),
        Some(&serde_json::json!(true))
    );
}
