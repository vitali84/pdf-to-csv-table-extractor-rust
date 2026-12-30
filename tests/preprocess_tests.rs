use std::sync::Arc;

use image::{GrayImage, Luma, Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{rgb_to_gray, warp_affine_rgb};
use pdf_table_extractor::models::{ExtractionConfig, OcrToken, PageImage, PageSourceMode};
use pdf_table_extractor::preprocess::{
    clean_cell_text, clean_cell_text_with_options, denoise_image, deskew_image,
    estimate_skew_angle, normalize_ocr_homoglyphs, normalize_ocr_homoglyphs_with_options,
    preprocess_page,
};

fn draw_thick_line(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, thickness: i32) {
    let r = thickness / 2;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;
    loop {
        for oy in -r..=r {
            for ox in -r..=r {
                let px = x + ox;
                let py = y + oy;
                if px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height() {
                    img.put_pixel(px as u32, py as u32, Rgb([0, 0, 0]));
                }
            }
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

fn fill_rect(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
    for py in y..(y + h).min(img.height()) {
        for px in x..(x + w).min(img.width()) {
            img.put_pixel(px, py, Rgb(color));
        }
    }
}

/// Rotate an RGB image clockwise in screen space by `cw_degrees` with expanded white canvas,
/// producing lines with slope `atan2(dy, dx) == cw_degrees`.
fn rotate_for_test(img: &RgbImage, cw_degrees: f32) -> RgbImage {
    if cw_degrees.abs() <= 0.01 {
        return img.clone();
    }
    let (w, h) = (img.width() as f32, img.height() as f32);
    let cx = w / 2.0;
    let cy = h / 2.0;
    let rad = cw_degrees.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let new_w = (h * sin_a.abs() + w * cos_a.abs()).round() as u32;
    let new_h = (h * cos_a.abs() + w * sin_a.abs()).round() as u32;
    let tx = (new_w as f32 / 2.0) - (cos_a * cx - sin_a * cy);
    let ty = (new_h as f32 / 2.0) - (sin_a * cx + cos_a * cy);
    warp_affine_rgb(
        img,
        [cos_a, -sin_a, tx, sin_a, cos_a, ty],
        new_w,
        new_h,
        [255, 255, 255],
    )
}

fn render_synthetic_table(
    width: u32,
    height: u32,
    y_start: i32,
    col_widths: &[i32],
    num_rows: i32,
    row_height: i32,
    cw_skew_degrees: f32,
) -> RgbImage {
    let mut img = RgbImage::from_pixel(width, height, Rgb([255, 255, 255]));
    let x_start = 120i32;
    let total_w: i32 = col_widths.iter().sum();
    let total_h = row_height * num_rows;

    for r_idx in 0..=num_rows {
        let y = y_start + r_idx * row_height;
        draw_thick_line(&mut img, x_start, y, x_start + total_w, y, 3);
    }

    let mut x_cursor = x_start;
    for c_idx in 0..=col_widths.len() {
        draw_thick_line(&mut img, x_cursor, y_start, x_cursor, y_start + total_h, 3);
        if c_idx < col_widths.len() {
            x_cursor += col_widths[c_idx];
        }
    }

    for r_idx in 0..num_rows {
        let mut cell_x = x_start;
        let y_top = y_start + r_idx * row_height;
        for &cw in col_widths {
            // Synthetic glyph blocks inside each cell with generous margin from borders.
            let text_w = ((cw - 60).max(20) / 2) as u32;
            fill_rect(
                &mut img,
                (cell_x + 20) as u32,
                (y_top + 22) as u32,
                text_w,
                18,
                [0, 0, 0],
            );
            cell_x += cw;
        }
    }

    rotate_for_test(&img, cw_skew_degrees)
}

#[test]
fn clean_cell_text_normalizes_whitespace_controls_box_drawing_and_unicode() {
    assert_eq!(clean_cell_text("  44433  \n\x0c"), "44433");
    assert_eq!(clean_cell_text("│ Hello   World │"), "Hello World");
    assert_eq!(clean_cell_text("|x|"), "x");
    assert_eq!(clean_cell_text_with_options("|x|", false), "|x|");
    assert_eq!(clean_cell_text_with_options("|", false), "|");
    assert_eq!(clean_cell_text("Line 1\r\nLine 2"), "Line 1 Line 2");
    assert_eq!(clean_cell_text("Smith, John Inc."), "Smith, John Inc.");
    assert_eq!(clean_cell_text(""), "");

    // Control characters stripped without introducing spaces; Unicode whitespace collapsed
    assert_eq!(clean_cell_text("foo\x00\x0b\x1f\x7fbar"), "foobar");
    assert_eq!(clean_cell_text("foo\u{00a0}\u{00a0}\u{2009}bar"), "foo bar");

    // Box drawing edges stripped while interior pipes and Unicode/RTL/currency preserved
    assert_eq!(clean_cell_text("┌─ | $1,234.50 | ─┘"), "$1,234.50");
    assert_eq!(clean_cell_text("| a | b |"), "a | b");
    assert_eq!(
        clean_cell_text("│ שלום   עולם €42.50 │"),
        "שלום עולם €42.50"
    );
    assert_eq!(clean_cell_text_with_options("│ שלום │", false), "שלום");
}

#[test]
fn tiny_blank_strip_and_insufficient_line_images_return_zero_skew() {
    let tiny = GrayImage::from_pixel(30, 30, Luma([255]));
    assert_eq!(estimate_skew_angle(&tiny), 0.0);

    let blank = GrayImage::from_pixel(600, 600, Luma([255]));
    assert_eq!(estimate_skew_angle(&blank), 0.0);

    // Extreme aspect ratio (>1600px tall, very narrow) must not crash resize_gray
    let tall_strip = GrayImage::from_pixel(55, 4000, Luma([255]));
    assert_eq!(estimate_skew_angle(&tall_strip), 0.0);

    // Single short tilted edge (< 3 qualifying Hough lines) returns 0.0
    let mut single_edge = GrayImage::from_pixel(800, 600, Luma([255]));
    for x in 100..220 {
        let y_edge = 300 + ((x - 100) * 4) / 100;
        for y in y_edge..600 {
            single_edge.put_pixel(x, y, Luma([0]));
        }
    }
    assert_eq!(estimate_skew_angle(&single_edge), 0.0);
}

#[test]
fn straight_table_image_is_not_rotated() {
    let img = render_synthetic_table(1650, 2200, 300, &[300, 300, 300], 3, 68, 0.0);
    let gray = rgb_to_gray(&img);
    assert_eq!(estimate_skew_angle(&gray), 0.0);
    let (out_img, angle) = deskew_image(&img, 15.0);
    assert_eq!(angle, 0.0);
    assert_eq!(out_img.dimensions(), img.dimensions());
}

#[test]
fn deskew_detects_and_corrects_positive_and_negative_tilt() {
    for tilt in [3.5_f32, -2.0_f32, -4.0_f32] {
        let tilted = render_synthetic_table(1650, 2200, 350, &[320, 420, 320], 4, 68, tilt);
        let (corrected, angle) = deskew_image(&tilted, 15.0);
        assert!(
            (angle - tilt).abs() <= 0.6,
            "tilt={tilt}: detected angle {angle} not within ±0.6°"
        );
        let residual = estimate_skew_angle(&rgb_to_gray(&corrected));
        assert!(
            residual.abs() < 0.6,
            "tilt={tilt}: residual skew {residual} exceeded 0.6°"
        );
    }

    // max_angle filters out tilts exceeding the threshold
    let steep = render_synthetic_table(1650, 2200, 350, &[320, 420, 320], 4, 68, 4.0);
    let (unchanged, capped_angle) = deskew_image(&steep, 2.0);
    assert_eq!(capped_angle, 0.0);
    assert_eq!(unchanged.dimensions(), steep.dimensions());
}

#[test]
fn denoise_and_preprocess_page_manage_dimensions_gray_cache_and_native_passthrough() {
    let img = RgbImage::from_pixel(200, 200, Rgb([245, 245, 245]));
    let denoised = denoise_image(&img);
    assert_eq!(denoised.dimensions(), (200, 200));
    assert_eq!(denoised.get_pixel(100, 100).0, [245, 245, 245]);

    let page = PageImage::new(1, 0, img.clone(), PageSourceMode::Render);
    let cfg_both = ExtractionConfig {
        deskew: true,
        denoise: true,
        ..Default::default()
    };
    let out = preprocess_page(page, &cfg_both);
    assert_eq!(out.page_number, 1);
    assert_eq!(out.skew_angle, 0.0);
    assert_eq!(out.width, 200);
    assert_eq!(out.height, 200);
    assert!(out.gray.is_none());

    // Preserve pre-populated gray, render_dpi, ensure_full_rgb, and skew_angle when untouched
    let pre_gray = GrayImage::from_pixel(80, 60, Luma([255]));
    let loader_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let loader_calls_clone = Arc::clone(&loader_calls);
    let loader: pdf_table_extractor::models::FullRgbLoader = Arc::new(move || {
        loader_calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(RgbImage::from_pixel(100, 75, Rgb([255, 255, 255])))
    });
    let mut cached_page = PageImage::new(
        1,
        0,
        RgbImage::from_pixel(80, 60, Rgb([255, 255, 255])),
        PageSourceMode::Render,
    );
    cached_page.gray = Some(pre_gray.clone());
    cached_page.render_dpi = Some(200);
    cached_page.ensure_full_rgb = Some(loader);
    cached_page.skew_angle = -1.75;

    let cfg_noop = ExtractionConfig {
        deskew: false,
        denoise: false,
        ..Default::default()
    };
    let same = preprocess_page(cached_page.clone(), &cfg_noop);
    assert_eq!(same.gray.as_ref(), Some(&pre_gray));
    assert_eq!(same.render_dpi, Some(200));
    assert!(same.ensure_full_rgb.is_some());
    assert_eq!(same.skew_angle, -1.75);

    // Denoising clears gray while keeping ensure_full_rgb and preserving skew_angle
    let cfg_denoise_only = ExtractionConfig {
        deskew: false,
        denoise: true,
        ..Default::default()
    };
    let denoised_page = preprocess_page(cached_page, &cfg_denoise_only);
    assert!(denoised_page.gray.is_none());
    assert_eq!(denoised_page.render_dpi, Some(200));
    assert!(denoised_page.ensure_full_rgb.is_some());
    assert_eq!(denoised_page.skew_angle, -1.75);

    // Running deskew on straight page without pre-existing gray caches produced gray
    let straight_tbl = render_synthetic_table(1200, 700, 180, &[320, 320, 320], 3, 68, 0.0);
    let straight_page = PageImage::new(1, 0, straight_tbl, PageSourceMode::Image);
    let cfg_deskew_only = ExtractionConfig {
        deskew: true,
        denoise: false,
        ..Default::default()
    };
    let straight_out = preprocess_page(straight_page, &cfg_deskew_only);
    assert_eq!(straight_out.skew_angle, 0.0);
    assert!(straight_out.gray.is_some());

    // Pure-vector rendered PDF page with native text skips deskew and preserves tokens
    let mut native_page = PageImage::new(
        1,
        0,
        render_synthetic_table(1200, 700, 180, &[320, 320, 320], 3, 68, 3.5),
        PageSourceMode::Render,
    );
    native_page.has_native_text = true;
    native_page.has_raster_scan = false;
    native_page.native_tokens = Some(vec![OcrToken::new("Header", 10.0, 10.0, 80.0, 30.0)]);
    let native_out = preprocess_page(native_page, &cfg_deskew_only);
    assert_eq!(native_out.skew_angle, 0.0);
    assert!(native_out.has_native_text);
    assert_eq!(native_out.native_tokens.as_ref().map(Vec::len), Some(1));

    // Stamped/hybrid scan (native text + raster scan) DOES deskew when tilted
    let mut hybrid_page = PageImage::new(
        1,
        0,
        render_synthetic_table(1200, 700, 180, &[320, 320, 320], 3, 68, -2.5),
        PageSourceMode::Render,
    );
    hybrid_page.has_native_text = true;
    hybrid_page.has_raster_scan = true;
    hybrid_page.native_tokens = Some(vec![OcrToken::new("BATES-0001", 10.0, 10.0, 90.0, 28.0)]);
    let hybrid_out = preprocess_page(hybrid_page, &cfg_deskew_only);
    assert!((hybrid_out.skew_angle - (-2.5)).abs() <= 0.6);
    assert!(!hybrid_out.has_native_text);
    assert!(hybrid_out.native_tokens.is_none());

    // Empty and sub-50px dimensions do not panic
    let empty_rgb = RgbImage::new(0, 0);
    assert_eq!(deskew_image(&empty_rgb, 15.0).1, 0.0);
    assert_eq!(denoise_image(&empty_rgb).dimensions(), (0, 0));
    assert_eq!(estimate_skew_angle(&GrayImage::new(49, 100)), 0.0);
    assert_eq!(estimate_skew_angle(&GrayImage::new(100, 49)), 0.0);

    // Tilted scan / image clears gray, native_tokens, and ensure_full_rgb
    let tilted_img = render_synthetic_table(1200, 700, 180, &[320, 320, 320], 3, 68, 3.0);
    let tilted_gray = rgb_to_gray(&tilted_img);
    let mut tilted_page = PageImage::new(1, 0, tilted_img, PageSourceMode::Image);
    tilted_page.gray = Some(tilted_gray);
    tilted_page.render_dpi = Some(200);
    tilted_page.has_native_text = true;
    tilted_page.native_tokens = Some(vec![OcrToken::new("Cell", 10.0, 10.0, 50.0, 30.0)]);
    tilted_page.ensure_full_rgb = Some(Arc::new(|| {
        Ok(RgbImage::from_pixel(10, 10, Rgb([255, 255, 255])))
    }));
    let deskewed = preprocess_page(tilted_page, &cfg_deskew_only);
    assert!(deskewed.skew_angle.abs() > 0.5);
    assert!(deskewed.gray.is_none());
    assert!(!deskewed.has_native_text);
    assert!(deskewed.native_tokens.is_none());
    assert!(deskewed.ensure_full_rgb.is_none());
    assert_eq!(loader_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn normalize_ocr_homoglyphs_mixed_cyrillic_and_latin() {
    // Mixed Cyrillic anchored by unambiguous Cyrillic letters -> clean Cyrillic
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0443}M\u{043c}\u{0430}"),
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}"
    ); // CуMма -> Сумма
    assert_eq!(
        normalize_ocr_homoglyphs("CyM\u{043c}\u{0430}"),
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}"
    ); // CyMма -> Сумма
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0443}MM\u{044b}"),
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{044b}"
    ); // CуMMы -> Суммы (anchored by unambiguous ы)
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0443}\u{043c}\u{043c}\u{0430}"),
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}"
    ); // Cумма -> Сумма
    assert_eq!(
        normalize_ocr_homoglyphs("\u{0421}\u{0423}M\u{041c}\u{0410}"),
        "\u{0421}\u{0423}\u{041c}\u{041c}\u{0410}"
    ); // All-caps СУMМА -> СУММА
    assert_eq!(
        normalize_ocr_homoglyphs("\u{0442}oB\u{0430}\u{0440}"),
        "\u{0442}\u{043e}\u{0432}\u{0430}\u{0440}"
    ); // тoBар -> товар
    assert_eq!(
        normalize_ocr_homoglyphs("B\u{0430}\u{0448}"),
        "\u{0412}\u{0430}\u{0448}"
    ); // Bаш -> Ваш
    assert_eq!(
        normalize_ocr_homoglyphs("\u{043a}H\u{0438}\u{0433}\u{0430}"),
        "\u{043a}\u{043d}\u{0438}\u{0433}\u{0430}"
    ); // кHига -> книга
    assert_eq!(
        normalize_ocr_homoglyphs("\u{043f}\u{0440}\u{0438}\u{0432}\u{0435}T"),
        "\u{043f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442}"
    ); // привеT -> привет

    // Mixed Latin anchored by unambiguous Latin letters -> clean Latin (case-preserving)
    assert_eq!(normalize_ocr_homoglyphs("T\u{043e}tal"), "Total");
    assert_eq!(normalize_ocr_homoglyphs("\u{0420}rice"), "Price");
    assert_eq!(normalize_ocr_homoglyphs("\u{0410}m\u{043e}unt"), "Amount");
    assert_eq!(normalize_ocr_homoglyphs("T\u{043e}tal: 100"), "Total: 100");

    // Per-word scope: Cyrillic word fixed while adjacent Latin acronym is untouched
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0443}M\u{043c}\u{0430} (PDF / USB)"),
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430} (PDF / USB)"
    );
}

#[test]
fn normalize_ocr_homoglyphs_preserves_pure_ambiguous_and_mixed_anchor_tokens() {
    for token in [
        "PDF",
        "USB",
        "ISO",
        "A4",
        "M10",
        "\u{041e}\u{041e}\u{041e}",
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}",
        "",
    ] {
        assert_eq!(normalize_ocr_homoglyphs(token), token);
    }

    for token in [
        "CA",
        "POP",
        "MOM",
        "C\u{0410}",
        "\u{0420}O\u{0420}",
        "\u{041c}O\u{041c}",
        "M\u{0443}",
        "C\u{0443}MM\u{0430}",
    ] {
        assert_eq!(normalize_ocr_homoglyphs(token), token);
    }

    for token in [
        "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}d",
        "Total\u{0434}",
        "\u{0421}\u{043b}\u{043e}\u{0432}\u{043e}W",
        "Word\u{0416}",
        "\u{0442}\u{0435}\u{043a}\u{0441}\u{0442}i",
    ] {
        assert_eq!(normalize_ocr_homoglyphs(token), token);
    }
}

#[test]
fn normalize_ocr_homoglyphs_ukrainian_belarusian_i_pair() {
    assert_eq!(
        normalize_ocr_homoglyphs(
            "\u{043f}\u{0456}\u{0434}\u{0442}\u{0440}i\u{043c}\u{043a}\u{0430}"
        ),
        "\u{043f}\u{0456}\u{0434}\u{0442}\u{0440}\u{0456}\u{043c}\u{043a}\u{0430}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("\u{041a}\u{0456}\u{0457}\u{0432}I"),
        "\u{041a}\u{0456}\u{0457}\u{0432}\u{0406}"
    );
    assert_eq!(normalize_ocr_homoglyphs("\u{0406}nvoice"), "Invoice");

    let uk_word_all_latin_i = "\u{041a}i\u{043b}\u{044c}\u{043a}i\u{0441}\u{0442}\u{044c}";
    assert_eq!(
        normalize_ocr_homoglyphs(uk_word_all_latin_i),
        uk_word_all_latin_i
    );
    assert_eq!(
        normalize_ocr_homoglyphs_with_options(uk_word_all_latin_i, true),
        "\u{041a}\u{0456}\u{043b}\u{044c}\u{043a}\u{0456}\u{0441}\u{0442}\u{044c}"
    );
}

#[test]
fn normalize_ocr_homoglyphs_greek_latin_cyrillic_and_si_guards() {
    assert_eq!(
        normalize_ocr_homoglyphs("T\u{03b9}\u{03bc}\u{03ae}"),
        "\u{03a4}\u{03b9}\u{03bc}\u{03ae}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs(
            "K\u{03b1}\u{03c4}\u{03b7}\u{03b3}\u{03bf}\u{03c1}\u{03af}\u{03b1}"
        ),
        "\u{039a}\u{03b1}\u{03c4}\u{03b7}\u{03b3}\u{03bf}\u{03c1}\u{03af}\u{03b1}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("A\u{03b3}o\u{03c1}\u{03ac}"),
        "\u{0391}\u{03b3}\u{03bf}\u{03c1}\u{03ac}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("A\u{03c1}\u{03b9}\u{03b8}\u{03bc}\u{03cc}\u{03c2}"),
        "\u{0391}\u{03c1}\u{03b9}\u{03b8}\u{03bc}\u{03cc}\u{03c2}"
    );

    assert_eq!(normalize_ocr_homoglyphs("T\u{03bf}tal"), "Total");
    assert_eq!(normalize_ocr_homoglyphs("\u{0391}mount"), "Amount");
    assert_eq!(normalize_ocr_homoglyphs("\u{03a1}rice"), "Price");

    assert_eq!(
        normalize_ocr_homoglyphs(
            "\u{039a}\u{03b1}\u{03c4}\u{03b7}\u{03b3}\u{043e}\u{03c1}\u{03af}\u{03b1}"
        ),
        "\u{039a}\u{03b1}\u{03c4}\u{03b7}\u{03b3}\u{03bf}\u{03c1}\u{03af}\u{03b1}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs(
            "\u{041a}\u{03bf}\u{043b}\u{0438}\u{0447}\u{0435}\u{0441}\u{0442}\u{0432}\u{043e}"
        ),
        "\u{041a}\u{043e}\u{043b}\u{0438}\u{0447}\u{0435}\u{0441}\u{0442}\u{0432}\u{043e}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("\u{0391}\u{0434}\u{0440}\u{0435}\u{0441}"),
        "\u{0410}\u{0434}\u{0440}\u{0435}\u{0441}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{03bf}M\u{043c}\u{0430}"),
        "\u{0421}\u{043e}\u{043c}\u{043c}\u{0430}"
    );

    for sci in [
        "\u{03bc}A",
        "\u{03bc}H",
        "\u{03bc}M",
        "\u{03bc}T",
        "\u{03bc}N",
        "\u{03bc}K",
        "\u{03bc}m",
        "\u{03bc}AM",
        "M\u{03a9}",
        "K\u{03a9}",
        "T\u{03a9}",
        "\u{0394}T",
        "\u{0394}P",
        "\u{0394}H",
        "\u{0394}Ho",
        "\u{03a3}X",
        "\u{03b2}OH",
        "\u{03b1}OH",
        "\u{03b2}HB",
        "\u{03b1}AT",
        "\u{03b3}\u{03b4}T",
        "\u{03b2}ATP",
        "\u{03bb}MAX",
        "\u{03c3}MAX",
        "\u{03b8}MIN",
    ] {
        assert_eq!(normalize_ocr_homoglyphs(sci), sci);
    }

    for token in [
        "\u{0391}B\u{0395}",
        "\u{039c}O\u{039c}",
        "\u{03a4}\u{03b9}\u{03bc}\u{03ae}d",
        "Total\u{03b4}",
    ] {
        assert_eq!(normalize_ocr_homoglyphs(token), token);
    }
}

#[test]
fn normalize_ocr_homoglyphs_mixed_fullwidth_latin() {
    assert_eq!(normalize_ocr_homoglyphs("\u{ff34}otal"), "Total");
    assert_eq!(normalize_ocr_homoglyphs("P\u{ff24}F"), "PDF");
    assert_eq!(normalize_ocr_homoglyphs("a\u{ff42}c"), "abc");
    assert_eq!(
        normalize_ocr_homoglyphs("\u{ff21}\u{ff22}\u{ff23}"),
        "\u{ff21}\u{ff22}\u{ff23}"
    );
}

#[test]
fn normalize_ocr_homoglyphs_nfd_combining_marks_and_greek_uk_i() {
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0438}\u{0306}d"),
        "C\u{0438}\u{0306}d"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0443}\u{043c}\u{043c}\u{0430}\u{0301}d"),
        "C\u{0443}\u{043c}\u{043c}\u{0430}\u{0301}d"
    );

    assert_eq!(
        normalize_ocr_homoglyphs("C\u{0435}\u{0308}\u{043c}\u{044c}\u{044f}"),
        "\u{0421}\u{0435}\u{0308}\u{043c}\u{044c}\u{044f}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("K\u{03b1}\u{0301}\u{03c4}\u{03b9}"),
        "\u{039a}\u{03b1}\u{0301}\u{03c4}\u{03b9}"
    );
    assert_eq!(
        normalize_ocr_homoglyphs("T\u{043e}\u{0301}tal"),
        "To\u{0301}tal"
    );

    assert_eq!(
        normalize_ocr_homoglyphs("\u{0399}\u{0457}\u{0436}\u{0430}"),
        "\u{0406}\u{0457}\u{0436}\u{0430}"
    );
}

#[test]
fn deskew_image_caps_rotated_canvas_against_pixel_budget() {
    use pdf_table_extractor::preprocess::deskew_image_with_budget;

    let (w, h) = (2400u32, 400u32);
    let mut base = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for y in [110, 170, 230, 290] {
        draw_thick_line(&mut base, 300, y, 2100, y, 3);
    }
    for x in [300, 900, 1500, 2100] {
        draw_thick_line(&mut base, x, 110, x, 290, 3);
    }
    let rad = 10.0_f64.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    let cx = (w as f64) * 0.5;
    let cy = (h as f64) * 0.5;
    let tx = (1.0 - c) * cx - s * cy;
    let ty = s * cx + (1.0 - c) * cy;
    let tilted = warp_affine_rgb(
        &base,
        [
            c as f32, s as f32, tx as f32, -s as f32, c as f32, ty as f32,
        ],
        w,
        h,
        [255, 255, 255],
    );
    let in_pixels = u64::from(tilted.width()) * u64::from(tilted.height());

    // 1. Tight pixel budget allows input but forbids canvas expansion -> keeps original (w, h) while deskewing.
    let (capped_img, angle) = deskew_image_with_budget(&tilted, 15.0, Some(in_pixels + 1000));
    assert!(
        (6.0..=13.0).contains(&angle.abs()),
        "expected ~10° tilt, got {angle}"
    );
    assert_eq!(capped_img.dimensions(), tilted.dimensions());
    assert!(u64::from(capped_img.width()) * u64::from(capped_img.height()) <= in_pixels + 1000);
    let residual = estimate_skew_angle(&rgb_to_gray(&capped_img));
    assert!(residual.abs() < 1.0, "residual={residual}");

    // 2. Budget smaller than input skips rotation cleanly with angle == 0.0.
    let (skipped_img, skipped_angle) = deskew_image_with_budget(&tilted, 15.0, Some(in_pixels / 2));
    assert_eq!(skipped_angle, 0.0);
    assert_eq!(skipped_img.dimensions(), tilted.dimensions());

    // 3. preprocess_page honors max_page_pixels = None (unlimited) vs Some(small_cap) (skip).
    let cfg_unlimited = ExtractionConfig {
        deskew: true,
        denoise: false,
        max_page_pixels: None,
        ..Default::default()
    };
    let out_unlimited = preprocess_page(
        PageImage::new(1, 0, tilted.clone(), PageSourceMode::Image),
        &cfg_unlimited,
    );
    assert!(
        (6.0..=13.0).contains(&out_unlimited.skew_angle.abs()),
        "expected preprocess_page with max_page_pixels=None to deskew, got {}",
        out_unlimited.skew_angle
    );
    assert!(
        u64::from(out_unlimited.width) * u64::from(out_unlimited.height) > in_pixels,
        "unlimited pixel budget should allow expanded rotated canvas"
    );

    let cfg_capped = ExtractionConfig {
        deskew: true,
        denoise: false,
        max_page_pixels: Some(in_pixels / 2),
        ..Default::default()
    };
    let out_capped = preprocess_page(
        PageImage::new(1, 0, tilted, PageSourceMode::Image),
        &cfg_capped,
    );
    assert_eq!(out_capped.skew_angle, 0.0);
}

#[test]
fn preprocess_page_denoise_refreshes_ensure_full_rgb_and_guards_empty_inputs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Empty / zero-dimension images never panic.
    for (ew, eh) in [(0u32, 0u32), (0, 50), (50, 0)] {
        let empty = RgbImage::new(ew, eh);
        let (out_d, ang) = deskew_image(&empty, 15.0);
        assert_eq!(ang, 0.0);
        assert_eq!(out_d.dimensions(), (ew, eh));
        let out_n = denoise_image(&empty);
        assert_eq!(out_n.dimensions(), (ew, eh));
        let empty_gray = GrayImage::new(ew, eh);
        assert_eq!(estimate_skew_angle(&empty_gray), 0.0);
    }

    // 2. preprocess_page(..., denoise=true) with skew_angle == 0 wraps ensure_full_rgb lazily
    //    so upgrading later returns denoised RGB instead of stale un-denoised raw RGB.
    let mut raw_full_rgb = RgbImage::new(200, 200);
    for y in 0..200u32 {
        for x in 0..200u32 {
            let noise = (((x * 37 + y * 73) % 51) as i32) - 25;
            let v = (220 + noise).clamp(0, 255) as u8;
            raw_full_rgb.put_pixel(x, y, Rgb([v, v, v]));
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let raw_cb = raw_full_rgb.clone();
    let gray_thumb = rgb_to_gray(&raw_full_rgb);
    let mut page = PageImage::new(1, 0, RgbImage::new(0, 0), PageSourceMode::Render);
    page.width = 200;
    page.height = 200;
    page.gray = Some(gray_thumb);
    page.ensure_full_rgb = Some(Arc::new(move || {
        calls_cb.fetch_add(1, Ordering::SeqCst);
        Ok(raw_cb.clone())
    }));

    let cfg = ExtractionConfig {
        deskew: true,
        denoise: true,
        ..Default::default()
    };
    let out = preprocess_page(page, &cfg);
    assert_eq!(out.skew_angle, 0.0);
    assert!(out.ensure_full_rgb.is_some());
    assert_eq!(calls.load(Ordering::SeqCst), 0, "callback must remain lazy");

    let upgraded = out.ensure_full_rgb.as_ref().unwrap()().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let expected = denoise_image(&raw_full_rgb);
    assert_eq!(upgraded.as_raw(), expected.as_raw());
    assert_ne!(upgraded.as_raw(), raw_full_rgb.as_raw());
}
