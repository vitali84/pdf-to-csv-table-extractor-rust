use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;

use image::{Rgb, RgbImage};
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::hardware::{
    CPU_EP, CUDA_EP, MIGRAPHX_EP, ROCM_EP, ResolvedAccelerator, detect_available_cpus,
};
use pdf_table_extractor::languages::{
    RecPadMode, count_script_chars_for, get_languages_dir, resolve_ocr_language_by_name,
};
use pdf_table_extractor::models::TextSourceMode;
use pdf_table_extractor::models::{DeviceMode, ExtractionConfig};
use pdf_table_extractor::ocr::bidi::{
    normalize_arabic_presentation_forms, shape_arabic_logical_to_visual,
};
use pdf_table_extractor::ocr::cls::{ClsConfig, postprocess_cls_logits, preprocess_cls_crop};
use pdf_table_extractor::ocr::det::{
    DetConfig, LimitType, ScoreMode, box_score_fast, get_mini_boxes, order_points_clockwise,
    postprocess_det_map, preprocess_det_rgb, sort_det_boxes, unclip_polygon,
};
use pdf_table_extractor::ocr::rec::{
    load_charset_from_file, load_charset_from_lines, preprocess_rec_batch,
};
use pdf_table_extractor::ocr::{
    AutoLangOptions, AutoLangState, OcrDetQuad, OcrEngineOptions, OcrRecLine, RapidOcrEngine,
    assemble_ocr_tokens, clear_shared_ocr_cache, ctc_greedy_decode, get_shared_ocr_engine,
    get_shared_ocr_engine_for_workers, get_shared_ocr_engine_with_options, is_uk_be_ocr_context,
    reorder_rtl_visual_to_logical,
};
use pdf_table_extractor::pdf_loader::{InputSource, open_input_pages};
use pdf_table_extractor::pipeline::extract_tables;

static CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn sample_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(name)
}

fn cpu_accelerator() -> ResolvedAccelerator {
    ResolvedAccelerator {
        requested: DeviceMode::Cpu,
        resolved_device: DeviceMode::Cpu,
        gpu_id: 0,
        onnx_providers: vec![CPU_EP.to_owned()],
        onnx_primary_provider: CPU_EP.to_owned(),
        warnings: Vec::new(),
    }
}

fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn cached_rapidocr_dir() -> Option<PathBuf> {
    if !sample_path("foo_scanned.pdf").is_file() {
        return None;
    }
    if pdf_table_extractor::download::is_offline_mode()
        && !pdf_table_extractor::runtime::get_runtime_status(None)
            .iter()
            .all(|s| s.installed)
    {
        return None;
    }
    let rapid = get_languages_dir(None).join("rapidocr");
    if rapid.join("PP-OCRv6_det_small.onnx").is_file()
        && rapid.join("PP-OCRv6_rec_small.onnx").is_file()
    {
        Some(rapid)
    } else {
        None
    }
}

#[test]
fn dbnet_unclipping_quad_ordering_box_score_and_sorting() {
    // 1. Axis-aligned & rotated quad ordering -> [TL, TR, BR, BL]
    let shuffled = [(120.0_f32, 40.0), (20.0, 10.0), (20.0, 40.0), (120.0, 10.0)];
    assert_eq!(
        order_points_clockwise(shuffled),
        [(20.0, 10.0), (120.0, 10.0), (120.0, 40.0), (20.0, 40.0)]
    );

    // 45-degree diamond must stay non-intersecting CW [TL, TR, BR, BL]
    let diamond = [(30.0, 50.0), (50.0, 30.0), (10.0, 30.0), (30.0, 10.0)];
    let ordered_diamond = order_points_clockwise(diamond);
    assert_eq!(ordered_diamond[0], (30.0, 10.0));
    assert_eq!(ordered_diamond[1], (50.0, 30.0));
    assert_eq!(ordered_diamond[2], (30.0, 50.0));
    assert_eq!(ordered_diamond[3], (10.0, 30.0));

    // 2. DBNet polygon unclipping with cavalier_contours expands outward for BOTH CW and CCW inputs
    //    Box 100x20: area=2000, perimeter=240, unclip_ratio=1.6 => distance = 2000*1.6/240 = 13.3333
    let cw_rect = [(50.0_f32, 50.0), (150.0, 50.0), (150.0, 70.0), (50.0, 70.0)];
    let ccw_rect = [(50.0_f32, 50.0), (50.0, 70.0), (150.0, 70.0), (150.0, 50.0)];
    for rect in [cw_rect, ccw_rect] {
        let expanded = unclip_polygon(&rect, 1.6);
        let (mini, sside) = get_mini_boxes(&expanded).expect("expanded rect");
        let w = mini[1].0 - mini[0].0;
        let h = mini[3].1 - mini[0].1;
        assert!(
            approx_eq(w, 100.0 + 2.0 * (2000.0 * 1.6 / 240.0), 1.5),
            "w={w}"
        );
        assert!(
            approx_eq(h, 20.0 + 2.0 * (2000.0 * 1.6 / 240.0), 1.5),
            "h={h}"
        );
        assert!(approx_eq(sside, h, 1.5));
    }

    // 3. DBNet probability map preprocessing & postprocessing
    let small = RgbImage::from_pixel(100, 10, Rgb([255, 128, 0]));
    let cfg = DetConfig::default();
    let (chw, rw, rh, _wp, hp, pad_top) =
        preprocess_det_rgb(&small, &cfg, None, false).expect("preprocess det");
    assert_eq!(chw.len(), 3 * rw * rh);
    assert_eq!(rw % 32, 0);
    assert_eq!(rh % 32, 0);
    assert!(pad_top > 0, "wide thin strip should get vertical padding");
    assert!(hp > 10);

    // BGR channel order check in normalized tensor on non-padded image: pixel [255, 128, 0] -> B=0.0->-1.0, R=255->+1.0
    let square = RgbImage::from_pixel(64, 64, Rgb([255, 128, 0]));
    let (sq_chw, sq_rw, sq_rh, _, _, sq_pad_top) =
        preprocess_det_rgb(&square, &cfg, None, false).expect("preprocess square det");
    assert_eq!(sq_pad_top, 0);
    let sq_plane = sq_rw * sq_rh;
    let first_b = sq_chw[0];
    let first_r = sq_chw[2 * sq_plane];
    assert!(approx_eq(first_b, -1.0, 1e-4));
    assert!(approx_eq(first_r, 1.0, 1e-4));

    // OcrDetQuad::bounding_box check
    let q = OcrDetQuad {
        points: [(10.0, 20.0), (50.0, 22.0), (48.0, 42.0), (8.0, 40.0)],
        score: 0.9,
    };
    assert_eq!(q.bounding_box(), (8.0, 20.0, 50.0, 42.0));

    // Synthetic 128x128 probability map with two high-score text regions and one low-score region
    let (mw, mh) = (128usize, 128usize);
    let mut prob_map = vec![0.0_f32; mw * mh];
    let mut fill_region = |x0: usize, y0: usize, x1: usize, y1: usize, val: f32| {
        for y in y0..y1 {
            for x in x0..x1 {
                prob_map[y * mw + x] = val;
            }
        }
    };
    fill_region(16, 20, 56, 30, 0.92); // top-left text box
    fill_region(70, 23, 110, 33, 0.88); // same line (<10px y diff), to the right
    fill_region(16, 70, 56, 80, 0.40); // above thresh=0.30, below box_thresh=0.50 -> dropped!
    fill_region(16, 90, 60, 102, 0.85); // second line

    let score_hi = box_score_fast(
        &prob_map,
        mw,
        mh,
        &[(16.0, 20.0), (55.0, 20.0), (55.0, 29.0), (16.0, 29.0)],
    );
    assert!(score_hi >= 0.85, "expected high fast score, got {score_hi}");

    let score_lo = box_score_fast(
        &prob_map,
        mw,
        mh,
        &[(16.0, 70.0), (55.0, 70.0), (55.0, 79.0), (16.0, 79.0)],
    );
    assert!(score_lo < 0.50, "expected low fast score, got {score_lo}");

    // Completely out-of-bounds quads must score 0.0 instead of clamping onto edge pixels.
    let mut edge_hot = vec![0.0_f32; 16 * 16];
    for y in 0..16 {
        edge_hot[y * 16] = 1.0;
        edge_hot[y * 16 + 15] = 1.0;
    }
    assert_eq!(
        box_score_fast(
            &edge_hot,
            16,
            16,
            &[(-10.0, 2.0), (-2.0, 2.0), (-2.0, 10.0), (-10.0, 10.0)]
        ),
        0.0
    );
    assert_eq!(
        box_score_fast(
            &edge_hot,
            16,
            16,
            &[(20.0, 2.0), (28.0, 2.0), (28.0, 10.0), (20.0, 10.0)]
        ),
        0.0
    );

    let det_cfg = DetConfig {
        limit_type: LimitType::Min,
        score_mode: ScoreMode::Fast,
        ..DetConfig::default()
    };
    let mut quads = postprocess_det_map(&prob_map, mw, mh, 256, 256, 256, 256, 0, &det_cfg);
    assert_eq!(quads.len(), 3, "expected 3 valid boxes, got {quads:?}");
    sort_det_boxes(&mut quads);
    // Line 1: left then right; Line 2: bottom box
    assert!(quads[0].points[0].0 < quads[1].points[0].0);
    assert!(quads[2].points[0].1 > quads[0].points[0].1 + 40.0);
}

#[test]
fn ctc_greedy_decode_embedded_dict_and_external_keys() {
    let chars = load_charset_from_lines("a\nb\nc\n".lines());
    assert_eq!(chars, vec!["<blank>", "a", "b", "c", " "]);

    // Case 1: Already probabilities [1, 7, 5]: blank=0, dup collapse: [1, 1, 0, 1, 2, 2, 4] -> "aab "
    let mut probs = vec![0.0_f32; 7 * 5];
    let steps = [
        (1, 0.90_f32),
        (1, 0.80),
        (0, 0.99),
        (1, 0.85),
        (2, 0.95),
        (2, 0.70),
        (4, 0.80),
    ];
    for (t, (cls, p)) in steps.into_iter().enumerate() {
        let rest = (1.0 - p) / 4.0;
        for c in 0..5 {
            probs[t * 5 + c] = if c == cls { p } else { rest };
        }
    }
    let decoded = ctc_greedy_decode(&probs, 7, 5, &chars).expect("decode probs");
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].text, "aab ");
    let expected_mean = (0.90 + 0.85 + 0.95 + 0.80) / 4.0;
    assert!(approx_eq(decoded[0].confidence, expected_mean, 1e-4));

    // Case 2: Raw logits (not summing to 1) -> softmax applied, all-blank -> ("", 0.0)
    let mut raw_logits = vec![-10.0_f32; 2 * 4 * 5];
    // Batch 0: [3, 0, 2, 2] -> "cb"
    for (t, cls) in [3usize, 0, 2, 2].into_iter().enumerate() {
        raw_logits[t * 5 + cls] = 10.0;
    }
    // Batch 1: all blank [0, 0, 0, 0] -> ""
    for t in 0..4 {
        raw_logits[4 * 5 + t * 5] = 8.0;
    }
    let batch_dec = ctc_greedy_decode(&raw_logits, 4, 5, &chars).expect("decode logits");
    assert_eq!(batch_dec.len(), 2);
    assert_eq!(batch_dec[0].text, "cb");
    assert!(batch_dec[0].confidence > 0.99);
    assert_eq!(
        batch_dec[1],
        OcrRecLine {
            text: String::new(),
            confidence: 0.0
        }
    );

    // Case 3: UTF-8 BOM-prefixed keys file strips leading U+FEFF
    let tmp = tempfile::tempdir().unwrap();
    let bom_keys = tmp.path().join("keys.txt");
    fs::write(&bom_keys, "\u{FEFF}א\r\nב\r\nג\r\n").unwrap();
    let loaded = load_charset_from_file(&bom_keys).unwrap();
    assert_eq!(loaded, vec!["<blank>", "א", "ב", "ג", " "]);

    // Verify cached Hebrew & PP-OCRv6 dict line counts if cached on disk
    let rapid = get_languages_dir(None).join("rapidocr");
    if rapid.join("he_charset_v2f.txt").is_file() {
        let he_chars = load_charset_from_file(&rapid.join("he_charset_v2f.txt")).unwrap();
        assert_eq!(he_chars.len(), 122);
        assert_eq!(he_chars[0], "<blank>");
        assert_eq!(he_chars.last().map(String::as_str), Some(" "));
    }
}

#[test]
fn rec_padding_modes_white_vs_zero_and_cls_preprocess() {
    // 24x24 crop with RGB=(10, 20, 200) -> resized to 48x48
    let crop = RgbImage::from_pixel(24, 24, Rgb([10, 20, 200]));

    // 1. RecPadMode::Zero -> target width 160, right padding filled with 0.0, BGR pixel order
    let (zero_tensor, zero_w) = preprocess_rec_batch(&[&crop], RecPadMode::Zero, 48, 160);
    assert_eq!(zero_w, 160);
    assert_eq!(zero_tensor.len(), 3 * 48 * 160);
    let plane_z = 48 * 160;
    // Left region (x < 48): B=200 -> (200/255 - 0.5)/0.5 > 0.5; R=10 -> < -0.9
    assert!(zero_tensor[0] > 0.5, "channel 0 should be B=200");
    assert!(zero_tensor[2 * plane_z] < -0.9, "channel 2 should be R=10");
    // Padded right region (x >= 48): 0.0
    assert!(approx_eq(zero_tensor[100], 0.0, 1e-6));
    assert!(approx_eq(zero_tensor[plane_z + 100], 0.0, 1e-6));

    // 2. RecPadMode::White -> new_w=48, +4px margin=52, rounded to mult of 16 -> 64, padded with 1.0!
    let (white_tensor, white_w) = preprocess_rec_batch(&[&crop], RecPadMode::White, 48, 160);
    assert_eq!(white_w, 64);
    assert_eq!(white_tensor.len(), 3 * 48 * 64);
    let plane_w = 48 * 64;
    // Left region (x < 48): BGR pixel
    assert!(white_tensor[0] > 0.5);
    assert!(white_tensor[2 * plane_w] < -0.9);
    // Right white margin/padding (x >= 48): 1.0 == (255/255 - 0.5)/0.5
    assert!(approx_eq(white_tensor[50], 1.0, 1e-6));
    assert!(approx_eq(white_tensor[plane_w + 60], 1.0, 1e-6));
    assert!(approx_eq(white_tensor[2 * plane_w + 63], 1.0, 1e-6));

    // 3. CLS preprocessing & postprocessing
    let cls_chw = preprocess_cls_crop(&crop, 48, 192);
    assert_eq!(cls_chw.len(), 3 * 48 * 192);
    let cls_cfg = ClsConfig::default();
    let cls_preds = postprocess_cls_logits(&[0.98, 0.02, 0.04, 0.96, 0.45, 0.55], 3, 2, &cls_cfg)
        .expect("cls postprocess");
    assert_eq!(cls_preds.len(), 3);
    assert!(!cls_preds[0].rotated_180);
    assert!(cls_preds[1].rotated_180);
    assert!(
        !cls_preds[2].rotated_180,
        "score 0.55 <= thresh 0.9 must not flip"
    );
}

#[test]
fn rtl_bidi_visual_to_logical_arabic_shaping_and_hebrew_logical_preservation() {
    // Arabic pure visual -> logical
    assert_eq!(
        reorder_rtl_visual_to_logical("جتنملا مسا", "ar"),
        "اسم المنتج"
    );
    // Arabic + ASCII digits preserved LTR inside RTL
    assert_eq!(reorder_rtl_visual_to_logical("123 رعسلا", "ar"), "السعر 123");
    // Arabic + parentheses mirrored properly (UAX #9 Rule L4)
    assert_eq!(
        reorder_rtl_visual_to_logical("(4) لومحم بوساح", "ar"),
        "حاسوب محمول (4)"
    );
    assert_eq!(
        reorder_rtl_visual_to_logical("(2026) ددعلا", "ar"),
        "العدد (2026)"
    );
    // Arabic + Latin mixed
    assert_eq!(
        reorder_rtl_visual_to_logical("USB-C حيتافم ةحول", "ar"),
        "USB-C لوحة مفاتيح"
    );
    // Persian ("fa") & Urdu ("ur") use same visual->logical recovery
    assert_eq!(reorder_rtl_visual_to_logical("42 تمیق", "fa"), "قیمت 42");
    assert_eq!(reorder_rtl_visual_to_logical("100 رپ", "ur"), "پر 100");

    // Arabic presentation forms + Lam-Alef ligatures normalized to base Arabic U+06xx, preserving Rial sign
    assert_eq!(
        reorder_rtl_visual_to_logical("\u{FEE1}\u{FEFC}\u{FEB3}", "ar"),
        "سلام"
    );
    assert_eq!(
        normalize_arabic_presentation_forms("\u{FB59}\u{FB7A}\u{FDF2} \u{FDFC}"),
        "پچالله ﷼"
    );

    // Round-trip check using arabic_reshaper helper
    let logical_ar = "حاسوب محمول";
    let shaped = shape_arabic_logical_to_visual(logical_ar);
    assert_ne!(
        shaped, logical_ar,
        "arabic_reshaper produces presentation forms"
    );
    assert_eq!(normalize_arabic_presentation_forms(&shaped), logical_ar);

    // CRITICAL: Hebrew SVTRv2 ALREADY outputs logical Unicode order -> NEVER reverse!
    for he_code in ["he", "heb", "iw", "hebrew"] {
        assert_eq!(
            reorder_rtl_visual_to_logical("שלום עולם 100", he_code),
            "שלום עולם 100"
        );
        assert_eq!(
            reorder_rtl_visual_to_logical("תחנת עגינה USB-C", he_code),
            "תחנת עגינה USB-C"
        );
    }

    // LTR languages stay untouched
    assert_eq!(
        reorder_rtl_visual_to_logical("Percent Fuel Savings", "en"),
        "Percent Fuel Savings"
    );
}

#[test]
fn auto_lang_state_installed_only_offline_locking_and_deferral() {
    let acc = cpu_accelerator();

    // 1. Empty lang_dir + offline=true fails with OfflineBlocked and never downloads
    let empty_tmp = tempfile::tempdir().unwrap();
    let state_empty = AutoLangState::new();
    let blank = RgbImage::from_pixel(300, 100, Rgb([255, 255, 255]));
    let err = state_empty
        .resolve_for_page_with_options(
            &blank,
            &acc,
            &AutoLangOptions {
                lang_dir: Some(empty_tmp.path().to_path_buf()),
                offline: Some(true),
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(err, PdfToCsvError::OfflineBlocked(_)));
    assert!(!state_empty.is_locked());
    assert_eq!(state_empty.detected_code(), None);

    // 2. With cached PP-OCRv6 ONLY (no non-v6 script models in temp lang_dir):
    //    must probe 0 non-v6 candidates and work completely offline.
    let Some(rapid) = cached_rapidocr_dir() else {
        return;
    };
    let v6_only_tmp = tempfile::tempdir().unwrap();
    let v6_rapid = v6_only_tmp.path().join("rapidocr");
    fs::create_dir_all(&v6_rapid).unwrap();
    fs::copy(
        rapid.join("PP-OCRv6_det_small.onnx"),
        v6_rapid.join("PP-OCRv6_det_small.onnx"),
    )
    .unwrap();
    fs::copy(
        rapid.join("PP-OCRv6_rec_small.onnx"),
        v6_rapid.join("PP-OCRv6_rec_small.onnx"),
    )
    .unwrap();

    // Load foo_scanned.pdf page 1
    let scan_cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let foo_page = open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &scan_cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();

    let state_v6_only = AutoLangState::new();
    let (det_lang, tokens) = state_v6_only
        .resolve_for_page_with_options(
            &foo_page.image,
            &acc,
            &AutoLangOptions {
                lang_dir: Some(v6_only_tmp.path().to_path_buf()),
                offline: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(det_lang, "en");
    assert!(state_v6_only.is_locked());
    assert_eq!(state_v6_only.detected_code().as_deref(), Some("en"));
    assert!(!tokens.is_empty());

    // 3. Signal 0 (native_text_hint): Cyrillic hint locks 'ru' (or 'uk' with hint) when installed
    if rapid.join("cyrillic_PP-OCRv5_rec_mobile.onnx").is_file() {
        let state_sig0 = AutoLangState::new();
        // Crop a tiny numeric area ("2012_2") or full page with Signal 0 native text hint
        let (sig0_lang, _toks) = state_sig0
            .resolve_for_page_with_options(
                &foo_page.image,
                &acc,
                &AutoLangOptions {
                    hint: Some("uk".to_owned()),
                    native_text_hint: Some("Найменування товару 2026".to_owned()),
                    offline: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(sig0_lang, "uk");
        assert!(state_sig0.is_locked());
        assert_eq!(state_sig0.detected_code().as_deref(), Some("uk"));
    }

    // 4. Case A numeric-only crop defers locking (locked=false), then English page locks 'en'
    let state_defer = AutoLangState::new();
    // Crop strictly the numeric percentage column region from foo_scanned.pdf (no multi-letter words)
    let numeric_crop = image::imageops::crop_imm(&foo_page.image, 1280, 2070, 560, 250).to_image();
    let (_lang1, toks1) = state_defer
        .resolve_for_page_with_options(
            &numeric_crop,
            &acc,
            &AutoLangOptions {
                offline: Some(true),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        !toks1.is_empty(),
        "numeric crop should yield numeric tokens"
    );
    assert!(
        !state_defer.is_locked(),
        "numeric-only page must defer locking AutoLangState"
    );
    assert_eq!(state_defer.detected_code(), None);

    // Page 2 with full English text locks 'en'
    let (lang2, _toks2) = state_defer
        .resolve_for_page(&foo_page.image, &acc, None, None)
        .unwrap();
    assert_eq!(lang2, "en");
    assert!(state_defer.is_locked());
}

#[test]
fn e2e_real_onnx_foo_scanned_en_auto_cls_hebrew_and_concurrency() {
    let Some(rapid) = cached_rapidocr_dir() else {
        return;
    };

    let acc = cpu_accelerator();
    let cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let page = open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();

    // 1. Explicit English (`PP-OCRv6`) + shared engine cache & thread budget check
    let resolved_en = resolve_ocr_language_by_name(Some("en"), None).unwrap();
    let engine_a = {
        let _guard = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a = get_shared_ocr_engine(&resolved_en, &acc).unwrap();
        let b = get_shared_ocr_engine(&resolved_en, &acc).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        a
    };

    let cpus = detect_available_cpus();
    assert!(engine_a.det_pool_capacity() * engine_a.det_intra_threads() <= cpus);
    assert!(engine_a.rec_pool_capacity() * engine_a.rec_intra_threads() <= cpus);

    let tokens_en = engine_a.run_page(&page.image).unwrap();
    assert!(
        tokens_en.len() >= 50,
        "expected >= 50 tokens, got {}",
        tokens_en.len()
    );

    let joined: String = tokens_en
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        joined.contains("Cycle") && joined.contains("Name"),
        "missing 'Cycle Name' in OCR output: {joined}"
    );
    assert!(
        joined.contains("Percent Fuel Savings"),
        "missing 'Percent Fuel Savings' in OCR output: {joined}"
    );
    assert!(
        joined.contains("2012_2") && joined.contains("4171_1"),
        "missing table row cycle IDs in OCR output"
    );

    let mean_conf = tokens_en.iter().map(|t| t.confidence).sum::<f32>() / (tokens_en.len() as f32);
    assert!(
        mean_conf >= 0.80,
        "expected mean confidence >= 0.80, got {mean_conf}"
    );

    // 2. `--lang auto` E2E on foo_scanned.pdf
    let auto_state = AutoLangState::new();
    let (auto_lang, auto_tokens) = auto_state
        .resolve_for_page(&page.image, &acc, None, None)
        .unwrap();
    assert_eq!(auto_lang, "en");
    assert!(auto_state.is_locked());
    assert!(!auto_tokens.is_empty());
    let auto_joined: String = auto_tokens
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(auto_joined.contains("Cycle") && auto_joined.contains("Name"));
    assert!(auto_joined.contains("Percent Fuel Savings"));
    let auto_mean_conf =
        auto_tokens.iter().map(|t| t.confidence).sum::<f32>() / (auto_tokens.len() as f32);
    assert!(auto_mean_conf >= 0.80, "auto mean_conf={auto_mean_conf}");

    // 3. Optional CLS (`use_cls = true`) recovers 180-deg rotated text line crop!
    if rapid.join("ch_ppocr_mobile_v2.0_cls_mobile.onnx").is_file() {
        let pfs_tok = tokens_en
            .iter()
            .find(|t| t.text.contains("Percent Fuel Savings"))
            .expect("Percent Fuel Savings token");
        let crop_rect = image::imageops::crop_imm(
            &page.image,
            (pfs_tok.x1 as u32).saturating_sub(4),
            (pfs_tok.y1 as u32).saturating_sub(4),
            ((pfs_tok.x2 - pfs_tok.x1) as u32 + 8).min(page.image.width()),
            ((pfs_tok.y2 - pfs_tok.y1) as u32 + 8).min(page.image.height()),
        )
        .to_image();
        let upside_down = pdf_table_extractor::cv_ops::rotate_rgb_180(&crop_rect);
        let cls_engine = RapidOcrEngine::new_with_options(
            &resolved_en,
            &acc,
            &OcrEngineOptions {
                use_cls: true,
                workers: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let rec_upside = cls_engine.recognize_crops(&[upside_down]).unwrap();
        assert_eq!(rec_upside.len(), 1);
        assert!(
            rec_upside[0].text.contains("Percent Fuel Savings"),
            "CLS failed to recover 180-deg rotated text: {:?}",
            rec_upside[0]
        );
    }

    // 4. Hebrew `SVTRv2` white-padded INT8 recognition E2E on cropped English/numeric header
    if rapid.join("he_svtrv2_ctc_int8.onnx").is_file() && rapid.join("he_charset_v2f.txt").is_file()
    {
        let resolved_he = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        assert_eq!(resolved_he.rec_pad_mode, RecPadMode::White);
        let he_engine = get_shared_ocr_engine(&resolved_he, &acc).unwrap();
        let pfs_tok = tokens_en
            .iter()
            .find(|t| t.text.contains("Percent Fuel Savings"))
            .unwrap();
        let crop_rect = image::imageops::crop_imm(
            &page.image,
            (pfs_tok.x1 as u32).saturating_sub(4),
            (pfs_tok.y1 as u32).saturating_sub(4),
            ((pfs_tok.x2 - pfs_tok.x1) as u32 + 8).min(page.image.width()),
            ((pfs_tok.y2 - pfs_tok.y1) as u32 + 8).min(page.image.height()),
        )
        .to_image();
        let he_rec = he_engine.recognize_crops(&[crop_rect]).unwrap();
        assert_eq!(he_rec.len(), 1);
        assert!(
            he_rec[0].text.contains("Percent Fuel Savings"),
            "Hebrew SVTRv2 white-padded rec failed on ASCII text: {:?}",
            he_rec[0]
        );
    }

    // 5. Optional local scanned-language fixtures check (Hebrew RTL, Arabic/Persian BiDi, Russian, Korean, Greek)
    let lang_fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("scanned_languages");
    if lang_fixtures.is_dir() {
        for (lang_code, file_name, script_bucket, expected_sub) in [
            ("he", "scan_he.pdf", "he", "מחשב"),
            ("ar", "scan_ar.pdf", "ar", "حاسوب"),
            ("fa", "scan_fa.pdf", "ar", ""),
            ("ru", "scan_ru.pdf", "cyrillic", "Ноутбук"),
            ("ko", "scan_ko.pdf", "ko", ""),
            ("el", "scan_el.pdf", "el", ""),
        ] {
            let fixture = lang_fixtures.join(file_name);
            let resolved = resolve_ocr_language_by_name(Some(lang_code), None).unwrap();
            if fixture.is_file() && resolved.model_path.as_ref().is_some_and(|p| p.is_file()) {
                let fx_page = open_input_pages(InputSource::Path(fixture), &cfg)
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap();
                let fx_auto = AutoLangState::new();
                let hint = if lang_code == "fa" { Some("fa") } else { None };
                let (detected, fx_toks) = fx_auto
                    .resolve_for_page(&fx_page.image, &acc, None, hint)
                    .unwrap();
                assert_eq!(detected, lang_code, "auto detection failed on {file_name}");
                let txt: String = fx_toks
                    .iter()
                    .map(|t| t.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                assert!(
                    count_script_chars_for(&txt, script_bucket) >= 12,
                    "expected >= 12 {script_bucket} chars in {file_name}, got: {txt}"
                );
                if !expected_sub.is_empty() {
                    assert!(
                        txt.contains(expected_sub),
                        "expected logical substring {expected_sub:?} in {file_name}, got: {txt}"
                    );
                }
            }
        }
    }

    // 6. Parallel crop_text_regions & resolve_crops_with_options (>= 8 crops) + error paths
    let det_quads = engine_a.detect(&page.image).unwrap();
    assert!(det_quads.len() >= 16);
    let (_valid_q, multi_crops) = engine_a.crop_text_regions(&page.image, &det_quads);
    assert_eq!(multi_crops.len(), det_quads.len());
    let direct_lines = engine_a.recognize_crops(&multi_crops).unwrap();

    // Unlocked probe over <= 16 crops runs one full recognition pass, so outputs are char-exact
    // identical to direct `recognize_crops` on the exact same slice.
    let sub_crops = &multi_crops[..16];
    let sub_direct = engine_a.recognize_crops(sub_crops).unwrap();
    let sub_auto = AutoLangState::new();
    let (sub_lang, sub_auto_lines) = sub_auto
        .resolve_crops_with_options(sub_crops, &[0, 1], &acc, &AutoLangOptions::default())
        .unwrap();
    assert_eq!(sub_lang, "en");
    assert!(sub_auto.is_locked());
    assert_eq!(sub_direct.len(), sub_auto_lines.len());
    for (a, b) in sub_direct.iter().zip(&sub_auto_lines) {
        assert_eq!(a.text, b.text);
    }

    // Unlocked probe over > 16 crops exercises `stitch_precomputed_crops` (16 probe + remaining);
    // verify exact per-index alignment (pinning only the single known PP-OCRv6 dynamic-batch-width
    // space boundary variant on the 16-crop probe batch), then confirm the locked pass matches
    // `direct_lines` char-exact on every single line.
    let crop_auto = AutoLangState::new();
    let (crop_lang, auto_lines) = crop_auto
        .resolve_crops_with_options(&multi_crops, &[28, 29], &acc, &AutoLangOptions::default())
        .unwrap();
    assert_eq!(crop_lang, "en");
    assert!(crop_auto.is_locked());
    assert_eq!(direct_lines.len(), auto_lines.len());
    for (idx, (a, b)) in direct_lines.iter().zip(&auto_lines).enumerate() {
        let is_known_probe_batch_space_variant = a.text
            == "Table 2-1 takes the analysis of these five cycles from the interim report a step further by"
            && b.text
                == "Table 2-1 takes the analysis of these five cycles from the interim report a step furtherby";
        assert!(
            a.text == b.text || is_known_probe_batch_space_variant,
            "unlocked stitched mismatch at index {idx}: direct={:?}, auto={:?}",
            a.text,
            b.text
        );
    }
    let (locked_lang, locked_lines) = crop_auto
        .resolve_crops_with_options(&multi_crops, &[28, 29], &acc, &AutoLangOptions::default())
        .unwrap();
    assert_eq!(locked_lang, "en");
    assert_eq!(direct_lines.len(), locked_lines.len());
    for (a, b) in direct_lines.iter().zip(&locked_lines) {
        assert_eq!(a.text, b.text);
    }

    assert!(matches!(
        engine_a.detect(&RgbImage::new(0, 0)).unwrap_err(),
        PdfToCsvError::Image(_)
    ));
    assert!(engine_a.recognize_crops(&[]).unwrap().is_empty());
    assert!(engine_a.crop_text_regions(&page.image, &[]).0.is_empty());
    assert!(matches!(
        pdf_table_extractor::ocr::TextDetector::new("/nonexistent/det.onnx", Some(&acc), false)
            .unwrap_err(),
        PdfToCsvError::Io(_)
    ));

    // 6. ROI crop_box offset & min_confidence filtering on foo_scanned.pdf
    let roi_tokens = engine_a
        .run_page_with_options(&page.image, 0.5, Some((100, 1850, 1950, 2380)))
        .unwrap();
    assert!(!roi_tokens.is_empty());
    for tok in &roi_tokens {
        assert!(tok.confidence >= 0.5);
        assert!(tok.x1 >= 100.0 && tok.x2 <= 1950.0);
        assert!(tok.y1 >= 1850.0 && tok.y2 <= 2380.0);
    }
    let roi_joined: String = roi_tokens
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(roi_joined.contains("Percent Fuel Savings"));

    // 7. Concurrent multi-threaded OCR with single-worker cache parity check
    let _cache_guard = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let threads = 3usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let b = Arc::clone(&barrier);
        let acc_c = acc.clone();
        let res_c = resolved_en.clone();
        let img_c = page.image.clone();
        handles.push(thread::spawn(move || {
            b.wait();
            let eng = get_shared_ocr_engine(&res_c, &acc_c).unwrap();
            let toks = eng.run_page(&img_c).unwrap();
            (eng, toks.len())
        }));
    }
    let out: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (eng, cnt) in &out[1..] {
        assert!(Arc::ptr_eq(&out[0].0, eng));
        assert_eq!(*cnt, out[0].1);
    }

    let single =
        get_shared_ocr_engine_for_workers(&resolved_en, &acc, false, Some(1), None).unwrap();
    assert_eq!(single.det_pool_capacity(), 1);
    assert_eq!(single.rec_pool_capacity(), 1);
    if cpus > 1 {
        assert!(!Arc::ptr_eq(&out[0].0, &single));
    }

    // Clearing cache creates fresh instance
    let prev = Arc::clone(&out[0].0);
    clear_shared_ocr_cache();
    let fresh = get_shared_ocr_engine(&resolved_en, &acc).unwrap();
    assert!(!Arc::ptr_eq(&prev, &fresh));
}

#[test]
fn strict_device_missing_ep_feature_errors_before_runtime_init() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_lang_dir = tmp.path();
    let mut resolved = resolve_ocr_language_by_name(Some("en"), Some(empty_lang_dir)).unwrap();
    let dummy_det = empty_lang_dir.join("det.onnx");
    let dummy_rec = empty_lang_dir.join("rec.onnx");
    fs::write(&dummy_det, b"dummy").unwrap();
    fs::write(&dummy_rec, b"dummy").unwrap();
    resolved.det_model_path = Some(dummy_det);
    resolved.model_path = Some(dummy_rec);

    #[cfg(not(feature = "cuda"))]
    {
        let cuda_acc = ResolvedAccelerator {
            requested: DeviceMode::Cuda,
            resolved_device: DeviceMode::Cuda,
            gpu_id: 0,
            onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: CUDA_EP.to_owned(),
            warnings: Vec::new(),
        };
        let err = RapidOcrEngine::new_with_workers(&resolved, &cuda_acc, true, Some(1), None)
            .unwrap_err();
        assert!(matches!(err, PdfToCsvError::Runtime(_)));
        assert!(!empty_lang_dir.join("runtime").exists());
    }

    #[cfg(not(feature = "migraphx"))]
    {
        let mig_acc = ResolvedAccelerator {
            requested: DeviceMode::Rocm,
            resolved_device: DeviceMode::Rocm,
            gpu_id: 0,
            onnx_providers: vec![MIGRAPHX_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: MIGRAPHX_EP.to_owned(),
            warnings: Vec::new(),
        };
        let err =
            RapidOcrEngine::new_with_workers(&resolved, &mig_acc, true, Some(1), None).unwrap_err();
        assert!(matches!(err, PdfToCsvError::Runtime(_)));
    }

    #[cfg(not(feature = "rocm"))]
    {
        let rocm_acc = ResolvedAccelerator {
            requested: DeviceMode::Rocm,
            resolved_device: DeviceMode::Rocm,
            gpu_id: 0,
            onnx_providers: vec![ROCM_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: ROCM_EP.to_owned(),
            warnings: Vec::new(),
        };
        let err = RapidOcrEngine::new_with_workers(&resolved, &rocm_acc, true, Some(1), None)
            .unwrap_err();
        assert!(matches!(err, PdfToCsvError::Runtime(_)));
    }

    #[cfg(not(feature = "coreml"))]
    {
        let coreml_acc = ResolvedAccelerator {
            requested: DeviceMode::CoreMl,
            resolved_device: DeviceMode::CoreMl,
            gpu_id: 0,
            onnx_providers: vec!["CoreMLExecutionProvider".to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: "CoreMLExecutionProvider".to_owned(),
            warnings: Vec::new(),
        };
        let err = RapidOcrEngine::new_with_workers(&resolved, &coreml_acc, true, Some(1), None)
            .unwrap_err();
        assert!(matches!(err, PdfToCsvError::Runtime(_)));
    }

    let _ = (CUDA_EP, MIGRAPHX_EP, ROCM_EP);
}

#[test]
fn engine_cache_key_honors_min_confidence_independently() {
    if cached_rapidocr_dir().is_none() {
        return;
    }
    let resolved_en = resolve_ocr_language_by_name(Some("en"), None).unwrap();

    let cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let page = open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let acc = cpu_accelerator();

    let _cache_guard = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Seed cache with strict min_confidence first, then request default (0.0) and verify isolation.
    clear_shared_ocr_cache();
    let eng_strict = get_shared_ocr_engine_with_options(
        &resolved_en,
        &acc,
        &OcrEngineOptions {
            workers: Some(1),
            min_confidence: 0.9999,
            ..Default::default()
        },
    )
    .unwrap();
    let eng_zero =
        get_shared_ocr_engine_for_workers(&resolved_en, &acc, false, Some(1), None).unwrap();

    assert!(!Arc::ptr_eq(&eng_strict, &eng_zero));
    assert_eq!(eng_strict.default_min_confidence(), 0.9999);
    assert_eq!(eng_zero.default_min_confidence(), 0.0);

    let tokens_zero = eng_zero.run_page(&page.image).unwrap();
    let tokens_strict = eng_strict.run_page(&page.image).unwrap();
    assert!(
        tokens_zero.len() >= 50 && tokens_strict.len() < tokens_zero.len(),
        "expected strict min_confidence=0.9999 ({}) to filter more tokens than default=0.0 ({})",
        tokens_strict.len(),
        tokens_zero.len()
    );
    assert!(tokens_strict.iter().all(|t| t.confidence >= 0.9999));

    // Re-fetching default (0.0) keeps returning the 0.0 engine rather than the strict cached one.
    let eng_zero_again =
        get_shared_ocr_engine_for_workers(&resolved_en, &acc, false, Some(1), None).unwrap();
    assert!(Arc::ptr_eq(&eng_zero, &eng_zero_again));
    assert_eq!(eng_zero_again.default_min_confidence(), 0.0);
}

#[test]
fn auto_lang_use_cls_recovers_180_deg_through_signal_zero_and_non_v6_switch() {
    let Some(rapid) = cached_rapidocr_dir() else {
        return;
    };
    if !rapid.join("ch_ppocr_mobile_v2.0_cls_mobile.onnx").is_file()
        || !rapid.join("he_svtrv2_ctc_int8.onnx").is_file()
        || !rapid.join("he_charset_v2f.txt").is_file()
    {
        return;
    }
    let resolved_en = resolve_ocr_language_by_name(Some("en"), None).unwrap();

    let cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let page = open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let acc = cpu_accelerator();

    let eng = get_shared_ocr_engine_for_workers(&resolved_en, &acc, false, Some(1), None).unwrap();
    let tokens = eng.run_page(&page.image).unwrap();
    let pfs_tok = tokens
        .iter()
        .find(|t| t.text.contains("Percent Fuel Savings"))
        .expect("Percent Fuel Savings token");
    let crop_rect = image::imageops::crop_imm(
        &page.image,
        (pfs_tok.x1 as u32).saturating_sub(4),
        (pfs_tok.y1 as u32).saturating_sub(4),
        ((pfs_tok.x2 - pfs_tok.x1) as u32 + 8).min(page.image.width()),
        ((pfs_tok.y2 - pfs_tok.y1) as u32 + 8).min(page.image.height()),
    )
    .to_image();
    let upside_down = pdf_table_extractor::cv_ops::rotate_rgb_180(&crop_rect);

    // Control without CLS: Signal 0 switches to Hebrew SVTRv2, cannot decode upside-down crop.
    let no_cls_state = AutoLangState::new();
    let no_cls_opts = AutoLangOptions {
        native_text_hint: Some("שלום עולם".to_owned()),
        use_cls: false,
        workers: Some(1),
        ..Default::default()
    };
    let (lang_no_cls, lines_no_cls) = no_cls_state
        .resolve_crops_with_options(std::slice::from_ref(&upside_down), &[], &acc, &no_cls_opts)
        .unwrap();
    assert_eq!(lang_no_cls, "he");
    assert!(!lines_no_cls[0].text.contains("Percent Fuel Savings"));

    // Page 1 through Signal 0 non-v6 switch with `use_cls = true`: CLS flips crop upright on page 1!
    let sig0_state = AutoLangState::new();
    let cls_opts = AutoLangOptions {
        native_text_hint: Some("שלום עולם".to_owned()),
        use_cls: true,
        workers: Some(1),
        ..Default::default()
    };
    let (lang_p1, lines_p1) = sig0_state
        .resolve_crops_with_options(std::slice::from_ref(&upside_down), &[], &acc, &cls_opts)
        .unwrap();
    assert_eq!(lang_p1, "he");
    assert!(sig0_state.is_locked());
    assert!(
        lines_p1[0].text.contains("Percent Fuel Savings"),
        "expected Page 1 Signal 0 non-v6 switch with use_cls=true to recover upright text, got: {:?}",
        lines_p1[0]
    );

    // Page 2 (locked fast path) remains consistent with Page 1.
    let (lang_p2, lines_p2) = sig0_state
        .resolve_crops_with_options(&[upside_down], &[], &acc, &cls_opts)
        .unwrap();
    assert_eq!(lang_p2, "he");
    assert!(
        lines_p2[0].text.contains("Percent Fuel Savings"),
        "expected Page 2 locked fast path with use_cls=true to match Page 1, got: {:?}",
        lines_p2[0]
    );

    // Case C non-v6 switch on 180-deg rotated full Cyrillic page without native_text_hint
    // (verifies page 1 candidate probing & winner stitching orient crops via CLS, matching page 2).
    let ru_fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("scanned_languages")
        .join("scan_ru.pdf");
    let resolved_ru = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
    if ru_fixture.is_file() && resolved_ru.model_path.as_ref().is_some_and(|p| p.is_file()) {
        let ru_page = open_input_pages(InputSource::Path(ru_fixture), &cfg)
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let upside_ru_page = pdf_table_extractor::cv_ops::rotate_rgb_180(&ru_page.image);

        // Control without CLS: rotated Cyrillic crops cannot be decoded upright on Page 1.
        let no_cls_ru = AutoLangState::new();
        let (_lang_nocls, toks_nocls) = no_cls_ru
            .resolve_for_page_with_options(
                &upside_ru_page,
                &acc,
                &AutoLangOptions {
                    use_cls: false,
                    workers: Some(1),
                    ..Default::default()
                },
            )
            .unwrap();
        let txt_nocls: String = toks_nocls
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            !txt_nocls.contains("Ноутбук"),
            "did not expect upright Cyrillic without CLS on 180-deg page: {txt_nocls}"
        );

        let case_c_state = AutoLangState::new();
        let case_c_opts = AutoLangOptions {
            use_cls: true,
            workers: Some(1),
            ..Default::default()
        };
        let (detected_p1, toks_p1) = case_c_state
            .resolve_for_page_with_options(&upside_ru_page, &acc, &case_c_opts)
            .unwrap();
        assert_eq!(detected_p1, "ru");
        assert!(case_c_state.is_locked());
        let txt_p1: String = toks_p1
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            count_script_chars_for(&txt_p1, "cyrillic") >= 12 && txt_p1.contains("Ноутбук"),
            "expected Case C page 1 with use_cls=true on 180-deg scan_ru.pdf to recover Cyrillic, got: {txt_p1}"
        );

        let (detected_p2, toks_p2) = case_c_state
            .resolve_for_page_with_options(&upside_ru_page, &acc, &case_c_opts)
            .unwrap();
        assert_eq!(detected_p2, "ru");
        let txt_p2: String = toks_p2
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(txt_p2.contains("Ноутбук"), "page 2 mismatch: {txt_p2}");
    }
}

#[test]
fn run_page_ocr_applies_per_word_homoglyph_cleanup() {
    let resolved_ru = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
    let sample_texts = [
        "C\u{0443}M\u{043c}\u{0430}", // CуMма -> Сумма
        "T\u{043e}tal",               // Tоtal -> Total
        "PDF",
        "A4",
        "C\u{0410}", // mixed-script all-lookalike CA -> untouched
        "\u{041a}i\u{043b}\u{044c}\u{043a}i\u{0441}\u{0442}\u{044c}", // Кiлькiсть
    ];
    let quads: Vec<OcrDetQuad> = (0..sample_texts.len())
        .map(|i| OcrDetQuad {
            points: [
                (10.0, 10.0 + i as f32 * 16.0),
                (120.0, 10.0 + i as f32 * 16.0),
                (120.0, 24.0 + i as f32 * 16.0),
                (10.0, 24.0 + i as f32 * 16.0),
            ],
            score: 0.95,
        })
        .collect();
    let rec_lines: Vec<OcrRecLine> = sample_texts
        .iter()
        .map(|&s| OcrRecLine {
            text: s.to_owned(),
            confidence: 0.95,
        })
        .collect();

    let uk_ru = is_uk_be_ocr_context("ru", None, Some(&resolved_ru), None);
    assert!(!uk_ru);
    let toks_ru = assemble_ocr_tokens(&quads, &rec_lines, 0.0, 0.0, 0.0, uk_ru);
    assert_eq!(
        toks_ru.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
        vec![
            "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}", // Сумма
            "Total",
            "PDF",
            "A4",
            "C\u{0410}",
            "\u{041a}i\u{043b}\u{044c}\u{043a}i\u{0441}\u{0442}\u{044c}", // untouched under ru
        ]
    );

    let uk_uk = is_uk_be_ocr_context("uk", None, Some(&resolved_ru), None);
    assert!(uk_uk);
    let toks_uk = assemble_ocr_tokens(&quads, &rec_lines, 0.0, 0.0, 0.0, uk_uk);
    assert_eq!(
        toks_uk.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
        vec![
            "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}", // Сумма
            "Total",
            "PDF",
            "A4",
            "C\u{0410}",
            "\u{041a}\u{0456}\u{043b}\u{044c}\u{043a}\u{0456}\u{0441}\u{0442}\u{044c}", // Кількість under uk
        ]
    );

    // Multi-language spec ("ru+uk") also activates Ukrainian/Belarusian I<->І / i<->і cleanup.
    let uk_multi = is_uk_be_ocr_context("ru+uk", None, Some(&resolved_ru), None);
    assert!(uk_multi);
    let toks_multi = assemble_ocr_tokens(&quads, &rec_lines, 0.0, 0.0, 0.0, uk_multi);
    assert_eq!(
        toks_multi.last().unwrap().text,
        "\u{041a}\u{0456}\u{043b}\u{044c}\u{043a}\u{0456}\u{0441}\u{0442}\u{044c}"
    );
}

#[test]
fn selective_page_ocr_homoglyphs_and_native_pdf_bypass() {
    let resolved_ru = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
    let sample_texts = [
        "C\u{0443}M\u{043c}\u{0430}", // CуMма -> Сумма
        "T\u{03b9}\u{03bc}\u{03ae}",  // Tιμή -> Τιμή
        "\u{041a}i\u{043b}\u{044c}\u{043a}i\u{0441}\u{0442}\u{044c}", // Кiлькiсть -> Кількість when uk locked
        "\u{03b2}OH",                                                 // βOH -> untouched
    ];
    let quads: Vec<OcrDetQuad> = (0..sample_texts.len())
        .map(|i| OcrDetQuad {
            points: [
                (10.0, 10.0 + i as f32 * 28.0),
                (160.0, 10.0 + i as f32 * 28.0),
                (160.0, 32.0 + i as f32 * 28.0),
                (10.0, 32.0 + i as f32 * 28.0),
            ],
            score: 0.95,
        })
        .collect();
    let rec_lines: Vec<OcrRecLine> = sample_texts
        .iter()
        .map(|&s| OcrRecLine {
            text: s.to_owned(),
            confidence: 0.95,
        })
        .collect();

    let uk_locked = is_uk_be_ocr_context("auto", None, Some(&resolved_ru), Some("uk"));
    assert!(uk_locked);
    let sel_toks = assemble_ocr_tokens(&quads, &rec_lines, 0.0, 0.0, 0.0, uk_locked);
    assert_eq!(
        sel_toks.iter().map(|t| t.text.as_str()).collect::<Vec<_>>(),
        vec![
            "\u{0421}\u{0443}\u{043c}\u{043c}\u{0430}", // Сумма
            "\u{03a4}\u{03b9}\u{03bc}\u{03ae}",         // Τιμή
            "\u{041a}\u{0456}\u{043b}\u{044c}\u{043a}\u{0456}\u{0441}\u{0442}\u{044c}", // Кількість
            "\u{03b2}OH",                               // untouched
        ]
    );

    // Native PDF tokens bypass OCR homoglyph rewriting verbatim through full table extraction.
    let pdfium_ready = !pdf_table_extractor::download::is_offline_mode()
        || pdf_table_extractor::runtime::get_runtime_status(None)
            .into_iter()
            .any(|s| s.kind == pdf_table_extractor::runtime::RuntimeKind::Pdfium && s.installed);
    if !pdfium_ready {
        return;
    }

    use std::io::Write as _;
    let cmap = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
        "/CMapName /Adobe-Identity-UCS def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
        "8 beginbfchar\n",
        "<0001> <0043>\n", // C
        "<0002> <0443>\n", // у
        "<0003> <004D>\n", // M
        "<0004> <043C>\n", // м
        "<0005> <0430>\n", // а
        "<0006> <0056>\n", // V
        "<0007> <0031>\n", // 1
        "<0008> <0032>\n", // 2
        "endbfchar\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    );
    let content = concat!(
        "q 1.5 w ",
        "60 600 m 360 600 l 360 720 l 60 720 l 60 600 l ",
        "60 660 m 360 660 l ",
        "210 600 m 210 720 l S Q\n",
        "BT /F1 14 Tf 80 685 Td <00010002000300040005> Tj ET\n",
        "BT /F1 14 Tf 230 685 Td <0006> Tj ET\n",
        "BT /F1 14 Tf 80 625 Td <0007> Tj ET\n",
        "BT /F1 14 Tf 230 625 Td <0008> Tj ET"
    );
    let objs: Vec<Vec<u8>> = vec![
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".to_vec(),
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n".to_vec(),
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >> endobj\n".to_vec(),
        b"4 0 obj << /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H /DescendantFonts [5 0 R] /ToUnicode 7 0 R >> endobj\n".to_vec(),
        b"5 0 obj << /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 >> endobj\n".to_vec(),
        format!("6 0 obj << /Length {} >> stream\n{content}\nendstream endobj\n", content.len()).into_bytes(),
        format!("7 0 obj << /Length {} >> stream\n{cmap}\nendstream endobj\n", cmap.len()).into_bytes(),
    ];
    let mut pdf_bytes = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::with_capacity(objs.len());
    for obj in &objs {
        offsets.push(pdf_bytes.len());
        pdf_bytes.extend_from_slice(obj);
    }
    let xref_pos = pdf_bytes.len();
    writeln!(pdf_bytes, "xref\n0 {}", objs.len() + 1).unwrap();
    writeln!(pdf_bytes, "0000000000 65535 f ").unwrap();
    for off in offsets {
        writeln!(pdf_bytes, "{off:010} 00000 n ").unwrap();
    }
    writeln!(
        pdf_bytes,
        "trailer << /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF",
        objs.len() + 1
    )
    .unwrap();

    let raw_mixed = "C\u{0443}M\u{043c}\u{0430}";
    let res_native = extract_tables(
        InputSource::Bytes {
            data: &pdf_bytes,
            filename_hint: Some("native_mixed.pdf".to_owned()),
        },
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Native,
            ocr_lang: "ru".to_owned(),
            ..Default::default()
        },
    )
    .expect("native bypass extract");
    assert_eq!(res_native.native_text_pages, 1);
    assert_eq!(res_native.ocr_pages, 0);
    assert_eq!(res_native.groups.len(), 1);
    assert_eq!(res_native.groups[0].csv_rows()[0][0], raw_mixed);
}

#[test]
fn recognizer_and_auto_lang_obey_mid_batch_cancel_check() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pdf_table_extractor::error::PdfToCsvError;
    use pdf_table_extractor::hardware::resolve_accelerator;
    use pdf_table_extractor::languages::resolve_ocr_language_by_name;
    use pdf_table_extractor::ocr::{AutoLangOptions, AutoLangState, get_shared_ocr_engine};

    let resolved_en = resolve_ocr_language_by_name(Some("en"), None).unwrap();
    let rapid = &resolved_en.model_root_dir;
    let ort_ready = !pdf_table_extractor::download::is_offline_mode()
        || pdf_table_extractor::runtime::get_runtime_status(None)
            .into_iter()
            .any(|s| {
                s.kind == pdf_table_extractor::runtime::RuntimeKind::OnnxRuntime && s.installed
            });
    if !ort_ready
        || !rapid.join("PP-OCRv6_det_small.onnx").is_file()
        || !rapid.join("PP-OCRv6_rec_small.onnx").is_file()
    {
        return;
    }

    let acc = resolve_accelerator(DeviceMode::Cpu, 0, false, None).unwrap();
    let eng_en = get_shared_ocr_engine(&resolved_en, &acc).unwrap();

    // 14 crops -> 3 Zero-pad batches (6 + 6 + 2). Checkpoints: engine entry (#0), rec entry (#1),
    // before batch 1 (#2), before batch 2 (#3 -> cancel!). Batch 1 actually executes before aborting.
    let crops: Vec<RgbImage> = (0..14)
        .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
        .collect();
    let calls = AtomicUsize::new(0);
    let cancel_after_first_batch = || -> pdf_table_extractor::Result<()> {
        if calls.fetch_add(1, Ordering::SeqCst) >= 3 {
            return Err(PdfToCsvError::cancelled("aborted between rec batches"));
        }
        Ok(())
    };
    let err = eng_en
        .recognize_crops_with_cancel(&crops, false, Some(&cancel_after_first_batch))
        .expect_err("Zero-pad TextRecognizer must abort between batches");
    assert!(matches!(err, PdfToCsvError::Cancelled(_)));
    assert_eq!(calls.load(Ordering::SeqCst), 4);

    // Same for White-padded Hebrew SVTRv2 recognizer when cached (10 crops -> 3 batches of 4 + 4 + 2).
    let resolved_he = resolve_ocr_language_by_name(Some("he"), None).unwrap();
    if resolved_he.model_path.as_ref().is_some_and(|p| p.is_file())
        && resolved_he.keys_path.as_ref().is_some_and(|p| p.is_file())
    {
        let eng_he = get_shared_ocr_engine(&resolved_he, &acc).unwrap();
        let he_calls = AtomicUsize::new(0);
        let cancel_he = || -> pdf_table_extractor::Result<()> {
            if he_calls.fetch_add(1, Ordering::SeqCst) >= 3 {
                return Err(PdfToCsvError::cancelled(
                    "aborted between white-pad batches",
                ));
            }
            Ok(())
        };
        let err_he = eng_he
            .recognize_crops_with_cancel(&crops[..10], false, Some(&cancel_he))
            .expect_err("White-pad TextRecognizer must abort between batches");
        assert!(matches!(err_he, PdfToCsvError::Cancelled(_)));
        assert_eq!(he_calls.load(Ordering::SeqCst), 4);
    }

    // AutoLangState::resolve_crops_with_cancel propagates Cancelled immediately.
    let auto = AutoLangState::new();
    assert!(!auto.is_uncertain());
    let immediate_cancel = || -> pdf_table_extractor::Result<()> {
        Err(PdfToCsvError::cancelled("immediate auto-lang cancel"))
    };
    let err_auto = auto
        .resolve_crops_with_cancel(
            &crops[..4],
            &[],
            &acc,
            &AutoLangOptions::default(),
            Some(&immediate_cancel),
        )
        .expect_err("AutoLangState must propagate Cancelled");
    assert!(matches!(err_auto, PdfToCsvError::Cancelled(_)));
    assert!(!auto.is_locked());
    assert!(!auto.is_uncertain());
}
