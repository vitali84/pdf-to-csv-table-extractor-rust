use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Barrier};
use std::thread;

use image::{Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180};
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::hardware::{
    COREML_EP, CPU_EP, CUDA_EP, DIRECTML_EP, MIGRAPHX_EP, ROCM_EP, ResolvedAccelerator,
    compute_ort_intra_threads, detect_available_cpus,
};
use pdf_table_extractor::layout_onnx::{
    DEFAULT_LAYOUT_BASE_URL, LAYOUT_LABELS, LayoutDetector, LayoutModelKey, LayoutRegion,
    LayoutVariant, ORI_CONFIDENCE_THRESHOLD, OrientationClassifier, OrientationPrediction,
    PageLayoutResult, clear_shared_layout_cache, ensure_layout_model_with_offline, get_layout_dir,
    get_layout_status, get_shared_layout_detector, get_shared_layout_detector_for_workers,
    get_shared_orientation_classifier, get_shared_orientation_classifier_for_workers,
    install_layout_models_with_offline, layout_model_spec, layout_model_url,
    layout_model_url_with_base, nms_same_class, postprocess_layout_outputs,
    postprocess_orientation_probs, preprocess_layout_rgb, preprocess_orientation_rgb,
    remove_layout_models, resolve_layout_model_key,
};
use pdf_table_extractor::models::{DeviceMode, ExtractionConfig};
use pdf_table_extractor::pdf_loader::{InputSource, open_input_pages};
use pdf_table_extractor::runtime::get_runtime_status;

fn models_and_runtime_ready() -> bool {
    if !sample_path("warn_report.pdf").is_file() {
        return false;
    }
    let layout = get_layout_dir(None);
    layout.join("pp_lcnet_doc_ori.onnx").is_file()
        && layout.join("docling_layout_egret_medium.onnx").is_file()
        && get_runtime_status(None).iter().all(|s| s.installed)
}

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

#[test]
fn pinned_specs_use_rust_release_urls_and_exact_sha256_digests() {
    assert!(approx_eq(ORI_CONFIDENCE_THRESHOLD, 0.70, 1e-6));
    assert_eq!(LAYOUT_LABELS.len(), 17);
    assert_eq!(LAYOUT_LABELS[0], "caption");
    assert_eq!(LAYOUT_LABELS[6], "picture");
    assert_eq!(LAYOUT_LABELS[8], "table");
    assert_eq!(LAYOUT_LABELS[16], "key_value_region");

    assert_eq!(
        DEFAULT_LAYOUT_BASE_URL,
        "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1"
    );

    let ori = layout_model_spec(LayoutModelKey::Ori);
    assert_eq!(ori.filename, "pp_lcnet_doc_ori.onnx");
    assert_eq!(
        ori.sha256,
        "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
    );
    assert_eq!(ori.max_bytes, 16 * 1024 * 1024);
    assert_eq!(ori.env_var, "PDF2CSV_ORI_MODEL");
    assert_eq!(
        ori.default_url,
        "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/pp_lcnet_doc_ori.onnx"
    );

    let layout = layout_model_spec(LayoutModelKey::Layout);
    assert_eq!(layout.filename, "docling_layout_egret_medium.onnx");
    assert_eq!(
        layout.sha256,
        "5aacfb776ae319125ef4c84ab65bff8b34be9cd9ec87b40e34c6f6f4bfe621c5"
    );
    assert_eq!(layout.max_bytes, 96 * 1024 * 1024);
    assert_eq!(layout.env_var, "PDF2CSV_LAYOUT_MODEL");
    assert_eq!(
        layout.default_url,
        "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/docling_layout_egret_medium.onnx"
    );

    let layout_fp32 = layout_model_spec(LayoutModelKey::LayoutFp32);
    assert_eq!(
        layout_fp32.filename,
        "docling_layout_egret_medium_fp32.onnx"
    );
    assert_eq!(
        layout_fp32.sha256,
        "7861634ce106bd1d80534e6f62bf15512f4077ed9639b71cbadc54292860b79b"
    );
    assert_eq!(layout_fp32.max_bytes, 128 * 1024 * 1024);
    assert_eq!(layout_fp32.env_var, "PDF2CSV_LAYOUT_MODEL");
    assert_eq!(
        layout_fp32.default_url,
        "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/docling_layout_egret_medium_fp32.onnx"
    );

    for spec in [ori, layout, layout_fp32] {
        assert!(!spec.default_url.contains("pdf-to-csv-table-extactor"));
    }

    // PDF2CSV_LAYOUT_BASE_URL override validation (HTTPS-only)
    let custom_url = layout_model_url_with_base(
        LayoutModelKey::Ori,
        Some("https://mirror.example.com/assets/"),
    )
    .unwrap();
    assert_eq!(
        custom_url,
        "https://mirror.example.com/assets/pp_lcnet_doc_ori.onnx"
    );

    for bad_base in [
        "http://insecure.example.com/models",
        "ftp://mirror.example.com/models",
        "file:///tmp/models",
        "https://",
    ] {
        let err = layout_model_url_with_base(LayoutModelKey::Ori, Some(bad_base)).unwrap_err();
        assert!(
            matches!(
                err,
                PdfToCsvError::Security(_) | PdfToCsvError::InvalidConfig(_)
            ),
            "expected security/config error for {bad_base:?}, got {err:?}"
        );
    }
}

#[test]
fn layout_model_key_selection_and_variant_parsing() {
    let cpu_acc = cpu_accelerator();
    let rocm_cpu_fallback = ResolvedAccelerator {
        requested: DeviceMode::Rocm,
        resolved_device: DeviceMode::Cpu,
        gpu_id: 0,
        onnx_providers: vec![CPU_EP.to_owned()],
        onnx_primary_provider: CPU_EP.to_owned(),
        warnings: Vec::new(),
    };
    let cuda_acc = ResolvedAccelerator {
        requested: DeviceMode::Cuda,
        resolved_device: DeviceMode::Cuda,
        gpu_id: 0,
        onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
        onnx_primary_provider: CUDA_EP.to_owned(),
        warnings: Vec::new(),
    };
    let rocm_acc = ResolvedAccelerator {
        requested: DeviceMode::Rocm,
        resolved_device: DeviceMode::Rocm,
        gpu_id: 0,
        onnx_providers: vec![ROCM_EP.to_owned(), CPU_EP.to_owned()],
        onnx_primary_provider: ROCM_EP.to_owned(),
        warnings: Vec::new(),
    };
    let migraphx_acc = ResolvedAccelerator {
        requested: DeviceMode::Rocm,
        resolved_device: DeviceMode::Rocm,
        gpu_id: 0,
        onnx_providers: vec![MIGRAPHX_EP.to_owned(), CPU_EP.to_owned()],
        onnx_primary_provider: MIGRAPHX_EP.to_owned(),
        warnings: Vec::new(),
    };

    assert_eq!(resolve_layout_model_key(None), LayoutModelKey::Layout);
    assert_eq!(
        resolve_layout_model_key(Some(&cpu_acc)),
        LayoutModelKey::Layout
    );
    assert_eq!(
        resolve_layout_model_key(Some(&rocm_cpu_fallback)),
        LayoutModelKey::Layout
    );
    assert_eq!(
        resolve_layout_model_key(Some(&cuda_acc)),
        LayoutModelKey::LayoutFp32
    );
    assert_eq!(
        resolve_layout_model_key(Some(&rocm_acc)),
        LayoutModelKey::LayoutFp32
    );
    let coreml_acc = ResolvedAccelerator {
        requested: DeviceMode::CoreMl,
        resolved_device: DeviceMode::CoreMl,
        gpu_id: 0,
        onnx_providers: vec![COREML_EP.to_owned(), CPU_EP.to_owned()],
        onnx_primary_provider: COREML_EP.to_owned(),
        warnings: Vec::new(),
    };
    let directml_acc = ResolvedAccelerator {
        requested: DeviceMode::DirectMl,
        resolved_device: DeviceMode::DirectMl,
        gpu_id: 0,
        onnx_providers: vec![DIRECTML_EP.to_owned(), CPU_EP.to_owned()],
        onnx_primary_provider: DIRECTML_EP.to_owned(),
        warnings: Vec::new(),
    };
    assert_eq!(
        resolve_layout_model_key(Some(&migraphx_acc)),
        LayoutModelKey::LayoutFp32
    );
    assert_eq!(
        resolve_layout_model_key(Some(&coreml_acc)),
        LayoutModelKey::LayoutFp32
    );
    assert_eq!(
        resolve_layout_model_key(Some(&directml_acc)),
        LayoutModelKey::LayoutFp32
    );

    assert_eq!(
        LayoutVariant::from_str("auto").unwrap(),
        LayoutVariant::Auto
    );
    assert_eq!(
        LayoutVariant::from_str(" CPU ").unwrap(),
        LayoutVariant::Cpu
    );
    assert_eq!(LayoutVariant::from_str("gpu").unwrap(), LayoutVariant::Gpu);
    assert_eq!(LayoutVariant::from_str("All").unwrap(), LayoutVariant::All);
    let bad = LayoutVariant::from_str("tpu").unwrap_err();
    assert!(matches!(bad, PdfToCsvError::InvalidConfig(_)));

    assert_eq!(
        LayoutModelKey::from_str("ori").unwrap(),
        LayoutModelKey::Ori
    );
    assert_eq!(
        LayoutModelKey::from_str("LAYOUT").unwrap(),
        LayoutModelKey::Layout
    );
    assert_eq!(
        LayoutModelKey::from_str("layout_fp32").unwrap(),
        LayoutModelKey::LayoutFp32
    );
    assert!(matches!(
        LayoutModelKey::from_str("unknown").unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));
    assert_eq!(
        layout_model_url(LayoutModelKey::Ori).unwrap(),
        layout_model_spec(LayoutModelKey::Ori).default_url
    );
}

#[test]
fn offline_blocking_status_overrides_and_remove_lifecycle() {
    let tmp = tempfile::tempdir().unwrap();
    let layout_dir = get_layout_dir(Some(tmp.path()));
    assert_eq!(layout_dir, tmp.path().join("layout"));

    let initial = get_layout_status(Some(tmp.path()));
    assert_eq!(initial.len(), 3);
    for st in &initial {
        assert!(!st.installed);
        assert_eq!(st.size_bytes, None);
        assert_eq!(st.sha256_ok, None);
        assert!(!st.override_active);
    }

    // Offline install must fail cleanly with OfflineBlocked and leave cache empty.
    let install_err =
        install_layout_models_with_offline(Some(tmp.path()), false, LayoutVariant::Cpu, Some(true))
            .unwrap_err();
    assert!(matches!(install_err, PdfToCsvError::OfflineBlocked(_)));
    assert!(install_err.to_string().contains("layout install"));
    assert!(!layout_dir.exists());

    let ensure_err = ensure_layout_model_with_offline(
        LayoutModelKey::Layout,
        Some(tmp.path()),
        None,
        Some(true),
    )
    .unwrap_err();
    assert!(matches!(ensure_err, PdfToCsvError::OfflineBlocked(_)));
    assert!(ensure_err.to_string().contains("layout install"));

    // Corrupt cached model -> status flags sha256_ok = Some(false), offline mode blocks.
    fs::create_dir_all(&layout_dir).unwrap();
    let layout_path = layout_dir.join(layout_model_spec(LayoutModelKey::Layout).filename);
    fs::write(&layout_path, b"corrupted-onnx-bytes").unwrap();
    fs::write(layout_dir.join(".stale.part"), b"partial").unwrap();

    let statuses = get_layout_status(Some(tmp.path()));
    let layout_status = statuses.iter().find(|s| s.key == "layout").unwrap();
    assert!(layout_status.installed);
    assert_eq!(layout_status.size_bytes, Some(20));
    assert_eq!(layout_status.sha256_ok, Some(false));
    assert!(!layout_status.override_active);

    let corrupt_err = ensure_layout_model_with_offline(
        LayoutModelKey::Layout,
        Some(tmp.path()),
        None,
        Some(true),
    )
    .unwrap_err();
    assert!(matches!(corrupt_err, PdfToCsvError::OfflineBlocked(_)));

    // Explicit override_path wins even in offline mode, and missing override fails rather than falling back.
    let custom_model = tmp.path().join("custom_egret.onnx");
    fs::write(&custom_model, b"custom-onnx").unwrap();
    let resolved_override = ensure_layout_model_with_offline(
        LayoutModelKey::Layout,
        Some(tmp.path()),
        Some(&custom_model),
        Some(true),
    )
    .unwrap();
    assert_eq!(resolved_override, custom_model);

    let missing_override = tmp.path().join("missing_egret.onnx");
    let missing_err = ensure_layout_model_with_offline(
        LayoutModelKey::Layout,
        Some(tmp.path()),
        Some(&missing_override),
        Some(true),
    )
    .unwrap_err();
    assert!(matches!(missing_err, PdfToCsvError::Io(_)));

    // Remove deletes model files and stale .part artifacts cleanly.
    assert!(remove_layout_models(Some(tmp.path())).unwrap());
    assert!(!layout_path.exists());
    assert!(!layout_dir.join(".stale.part").exists());
    assert!(!remove_layout_models(Some(tmp.path())).unwrap());
}

#[test]
fn orientation_preprocessing_and_angle_mapping_matches_reference() {
    // 600x300 image -> resized short side 256 -> 512x256 -> centered 224x224 crop strictly
    // inside centered 320x280 solid (128, 64, 32) patch.
    let mut img = RgbImage::from_pixel(600, 300, Rgb([0, 0, 0]));
    for y in 10..290 {
        for x in 140..460 {
            img.put_pixel(x, y, Rgb([128, 64, 32]));
        }
    }

    let chw = preprocess_orientation_rgb(&img).unwrap();
    assert_eq!(chw.len(), 3 * 224 * 224);

    let exp_c0 = (128.0_f32 / 255.0 - 0.485) / 0.229;
    let exp_c1 = (64.0_f32 / 255.0 - 0.456) / 0.224;
    let exp_c2 = (32.0_f32 / 255.0 - 0.406) / 0.225;
    let plane = 224 * 224;
    for i in 0..plane {
        assert!(approx_eq(chw[i], exp_c0, 1e-4));
        assert!(approx_eq(chw[plane + i], exp_c1, 1e-4));
        assert!(approx_eq(chw[2 * plane + i], exp_c2, 1e-4));
    }

    let cases = [
        ([0.95_f32, 0.02, 0.02, 0.01], 0, 0, 0.95),
        ([0.02, 0.88, 0.05, 0.05], 90, 270, 0.88),
        ([0.01, 0.02, 0.92, 0.05], 180, 180, 0.92),
        ([0.03, 0.04, 0.03, 0.90], 270, 90, 0.90),
    ];
    for (probs, exp_angle, exp_cw, exp_conf) in cases {
        let pred = postprocess_orientation_probs(&probs).unwrap();
        assert_eq!(pred.angle_deg, exp_angle);
        assert_eq!(pred.rotate_cw_to_upright, exp_cw);
        assert!(approx_eq(pred.confidence, exp_conf, 1e-5));
    }

    // Non-finite outputs safely degrade to upright with confidence 0.0.
    for bad in [
        [f32::NAN, 0.9, 0.05, 0.05],
        [0.9, f32::INFINITY, 0.05, 0.05],
        [0.9, f32::NEG_INFINITY, 0.05, 0.05],
    ] {
        assert_eq!(
            postprocess_orientation_probs(&bad).unwrap(),
            OrientationPrediction {
                angle_deg: 0,
                rotate_cw_to_upright: 0,
                confidence: 0.0,
            }
        );
    }

    assert!(matches!(
        postprocess_orientation_probs(&[0.5, 0.5, 0.0]).unwrap_err(),
        PdfToCsvError::Runtime(_)
    ));
}

#[test]
fn orientation_preprocess_extreme_aspect_ratio_caps_intermediate_memory() {
    // Center-cropping the long axis before resize_rgb keeps extreme-aspect strips fast & bounded.
    for (w, h) in [(100_000u32, 1u32), (1, 100_000), (50_000, 10), (10, 50_000)] {
        let img = RgbImage::from_pixel(w, h, Rgb([180, 180, 180]));
        let chw = preprocess_orientation_rgb(&img).unwrap();
        assert_eq!(chw.len(), 3 * 224 * 224);
        assert!(chw.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn layout_preprocessing_sigmoid_clamping_and_nms_iou_065() {
    let img = RgbImage::from_pixel(800, 1000, Rgb([128, 64, 32]));
    let chw = preprocess_layout_rgb(&img).unwrap();
    assert_eq!(chw.len(), 3 * 640 * 640);
    let plane = 640 * 640;
    assert!(approx_eq(chw[0], 128.0 / 255.0, 1e-6));
    assert!(approx_eq(chw[plane], 64.0 / 255.0, 1e-6));
    assert!(approx_eq(chw[2 * plane], 32.0 / 255.0, 1e-6));

    // Invalid score thresholds must return InvalidConfig.
    for bad_thr in [-0.01_f32, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = postprocess_layout_outputs(&[], &[], 0, 17, 800, 1000, bad_thr).unwrap_err();
        assert!(matches!(err, PdfToCsvError::InvalidConfig(_)));
    }

    let num_queries = 10usize;
    let num_classes = 17usize;
    let mut logits = vec![-1000.0_f32; num_queries * num_classes];
    let mut boxes = vec![0.0_f32; num_queries * 4];
    let set_logit = |logits: &mut [f32], q: usize, cls: usize, val: f32| {
        logits[q * num_classes + cls] = val;
    };
    let set_box = |boxes: &mut [f32], q: usize, b: [f32; 4]| {
        boxes[q * 4..(q + 1) * 4].copy_from_slice(&b);
    };

    // Query 0: table at center -> score = sigmoid(3.0)
    set_logit(&mut logits, 0, 8, 3.0);
    set_box(&mut boxes, 0, [0.5, 0.5, 0.4, 0.3]);

    // Query 1: overlapping duplicate table (IoU >= 0.65) -> suppressed by Query 0
    set_logit(&mut logits, 1, 8, 1.5);
    set_box(&mut boxes, 1, [0.51, 0.5, 0.4, 0.3]);

    // Query 2: overlapping picture (different class -> must NOT be suppressed)
    set_logit(&mut logits, 2, 6, 2.0);
    set_box(&mut boxes, 2, [0.5, 0.5, 0.4, 0.3]);

    // Query 3: caption near bottom-right corner extending outside [0, 1] -> clipped to W=800, H=1000
    set_logit(&mut logits, 3, 0, 2.5);
    set_box(&mut boxes, 3, [0.95, 0.95, 0.3, 0.2]);

    // Query 4: low-score table below 0.45 -> filtered out
    set_logit(&mut logits, 4, 8, -1.0);
    set_box(&mut boxes, 4, [0.2, 0.2, 0.1, 0.1]);

    // Query 5: NaN logit -> dropped
    set_logit(&mut logits, 5, 8, f32::NAN);
    set_box(&mut boxes, 5, [0.5, 0.5, 0.2, 0.2]);

    // Query 6: +inf logit -> dropped
    set_logit(&mut logits, 6, 8, f32::INFINITY);
    set_box(&mut boxes, 6, [0.3, 0.3, 0.2, 0.2]);

    // Query 7 & 8: NaN / +inf box coords -> dropped
    set_logit(&mut logits, 7, 8, 3.5);
    set_box(&mut boxes, 7, [f32::NAN, 0.5, 0.2, 0.2]);
    set_logit(&mut logits, 8, 6, 3.5);
    set_box(&mut boxes, 8, [0.5, f32::INFINITY, 0.2, 0.2]);

    // Query 9: separate table with zero overlap -> kept
    set_logit(&mut logits, 9, 8, 1.2);
    set_box(&mut boxes, 9, [0.2, 0.2, 0.2, 0.2]);

    let result: PageLayoutResult =
        postprocess_layout_outputs(&logits, &boxes, num_queries, num_classes, 800, 1000, 0.45)
            .unwrap();
    assert_eq!(result.regions.len(), 4);
    assert_eq!(result.tables.len(), 2);
    assert_eq!(result.pictures.len(), 1);
    assert_eq!(result.captions.len(), 1);

    let tbl = &result.tables[0];
    assert_eq!(tbl.label, "table");
    assert!(approx_eq(tbl.score, 1.0 / (1.0 + (-3.0_f32).exp()), 1e-5));
    assert!(approx_eq(tbl.x1, 240.0, 1e-3));
    assert!(approx_eq(tbl.y1, 350.0, 1e-3));
    assert!(approx_eq(tbl.x2, 560.0, 1e-3));
    assert!(approx_eq(tbl.y2, 650.0, 1e-3));

    let cap = &result.captions[0];
    assert!(approx_eq(cap.x1, 640.0, 1e-3));
    assert!(approx_eq(cap.y1, 850.0, 1e-3));
    assert!(approx_eq(cap.x2, 800.0, 1e-3));
    assert!(approx_eq(cap.y2, 1000.0, 1e-3));

    // Exact NMS boundary test around IoU = 0.65:
    // Base box [0, 0, 100, 100] (area = 10_000).
    // Box shifted x by +20 => [20, 0, 120, 100], inter = 80*100 = 8000, union = 12_000, IoU = 0.6667 >= 0.65 -> suppressed.
    // Box shifted x by +22 => [22, 0, 122, 100], inter = 78*100 = 7800, union = 12_200, IoU = 0.6393 < 0.65 -> kept.
    let base = LayoutRegion {
        label: "table".to_owned(),
        score: 0.95,
        x1: 0.0,
        y1: 0.0,
        x2: 100.0,
        y2: 100.0,
    };
    let overlap_high = LayoutRegion {
        label: "table".to_owned(),
        score: 0.85,
        x1: 20.0,
        y1: 0.0,
        x2: 120.0,
        y2: 100.0,
    };
    let overlap_low = LayoutRegion {
        label: "table".to_owned(),
        score: 0.80,
        x1: 22.0,
        y1: 0.0,
        x2: 122.0,
        y2: 100.0,
    };
    let kept = nms_same_class(vec![overlap_low, base, overlap_high], 0.65);
    assert_eq!(kept.len(), 2);
    assert!(approx_eq(kept[0].score, 0.95, 1e-6));
    assert!(approx_eq(kept[1].score, 0.80, 1e-6));

    // Empty / out-of-bounds / unknown-class edge cases
    assert_eq!(
        postprocess_layout_outputs(&[], &[], 0, 17, 800, 1000, 0.45).unwrap(),
        PageLayoutResult::default()
    );
    let mut oob_logits = vec![-1000.0_f32; 2 * 18];
    oob_logits[17] = 5.0; // class id 17 >= 17 -> ignored
    oob_logits[18 + 8] = 5.0; // valid table, but box completely outside image -> zero area -> dropped
    let oob_boxes = [-0.5_f32, 0.5, 0.2, 0.2, -0.5, 0.5, 0.2, 0.2];
    let oob_res =
        postprocess_layout_outputs(&oob_logits, &oob_boxes, 2, 18, 800, 1000, 0.45).unwrap();
    assert!(oob_res.regions.is_empty());

    assert!(matches!(
        postprocess_layout_outputs(&[0.0], &[0.0, 0.0, 0.0, 0.0], 1, 17, 800, 1000, 0.45)
            .unwrap_err(),
        PdfToCsvError::Runtime(_)
    ));
}

#[test]
fn e2e_real_onnx_detects_warn_report_table_and_all_four_foo_scanned_orientations() {
    if !models_and_runtime_ready() {
        return;
    }

    // 1. Real docling-layout-egret-medium inference on samples/warn_report.pdf page 1
    let warn_cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let warn_pages: Vec<_> =
        open_input_pages(InputSource::Path(sample_path("warn_report.pdf")), &warn_cfg)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
    assert_eq!(warn_pages.len(), 1);
    let warn_img = &warn_pages[0].image;

    let acc = cpu_accelerator();
    let detector_a = get_shared_layout_detector(&acc, None, None, None).unwrap();
    let detector_b = get_shared_layout_detector(&acc, None, None, None).unwrap();
    assert!(Arc::ptr_eq(&detector_a, &detector_b));

    let layout_res = detector_a.detect(warn_img, 0.45).unwrap();
    assert!(
        !layout_res.tables.is_empty(),
        "expected >= 1 table in warn_report.pdf page 1, got regions: {:?}",
        layout_res.regions
    );
    let main_table = &layout_res.tables[0];
    assert!(
        main_table.score >= 0.85,
        "expected high-confidence main table, got score {}",
        main_table.score
    );
    assert!(
        (main_table.x2 - main_table.x1) > (warn_img.width() as f32) * 0.5,
        "main table bbox {:?} unexpectedly narrow for page width {}",
        main_table,
        warn_img.width()
    );

    // 2. Real PP-LCNet_x1_0_doc_ori inference on samples/foo_scanned.pdf at 0/90/180/270 deg
    let scan_pages: Vec<_> =
        open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &warn_cfg)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
    assert_eq!(scan_pages.len(), 1);
    let upright = &scan_pages[0].image;

    let clf_a = get_shared_orientation_classifier(None, None, None).unwrap();
    let clf_b = get_shared_orientation_classifier(None, None, None).unwrap();
    assert!(Arc::ptr_eq(&clf_a, &clf_b));

    let rot_90_cw = rotate_rgb_90_cw(upright);
    let rot_180 = rotate_rgb_180(upright);
    let rot_270_cw = rotate_rgb_90_ccw(upright);

    for (img, expected_angle, expected_cw) in [
        (upright, 0, 0),
        (&rot_90_cw, 90, 270),
        (&rot_180, 180, 180),
        (&rot_270_cw, 270, 90),
    ] {
        let pred = clf_a.predict(img).unwrap();
        assert_eq!(
            pred.angle_deg, expected_angle,
            "unexpected angle for expected {expected_angle}: {pred:?}"
        );
        assert_eq!(pred.rotate_cw_to_upright, expected_cw);
        assert!(
            pred.confidence >= ORI_CONFIDENCE_THRESHOLD,
            "confidence {} below threshold {ORI_CONFIDENCE_THRESHOLD} for {expected_angle} deg",
            pred.confidence
        );
    }

    // Direct constructors also error cleanly on missing model files, empty images, and bad thresholds.
    let missing_path = Path::new("/nonexistent/does_not_exist.onnx");
    assert!(OrientationClassifier::new(missing_path, None).is_err());
    assert!(LayoutDetector::new(missing_path, Some(&acc), None).is_err());

    let empty_img = RgbImage::new(0, 0);
    assert!(matches!(
        clf_a.predict(&empty_img).unwrap_err(),
        PdfToCsvError::Image(_)
    ));
    assert!(matches!(
        detector_a.detect(&empty_img, 0.45).unwrap_err(),
        PdfToCsvError::Image(_)
    ));
    assert!(matches!(
        detector_a.detect(warn_img, 1.2).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));

    // Verify FP32 layout model also produces accurate table detections on warn_report.pdf.
    let default_statuses = get_layout_status(None);
    let fp32_status = default_statuses
        .iter()
        .find(|s| s.key == "layout_fp32")
        .unwrap();
    if fp32_status.installed && fp32_status.sha256_ok == Some(true) {
        let fp32_det = LayoutDetector::new(&fp32_status.path, Some(&acc), Some(2)).unwrap();
        let fp32_res = fp32_det.detect_default(warn_img).unwrap();
        assert!(!fp32_res.tables.is_empty());
        assert!(fp32_res.tables[0].score >= 0.85);
    }

    // Verified cache succeeds in offline mode too.
    let cached_dir = tempfile::tempdir().unwrap();
    let cached_layout_dir = get_layout_dir(Some(cached_dir.path()));
    fs::create_dir_all(&cached_layout_dir).unwrap();
    let ori_cached = default_statuses.iter().find(|s| s.key == "ori").unwrap();
    let int8_cached = default_statuses.iter().find(|s| s.key == "layout").unwrap();
    assert!(ori_cached.installed && ori_cached.sha256_ok == Some(true));
    assert!(int8_cached.installed && int8_cached.sha256_ok == Some(true));
    fs::copy(
        &ori_cached.path,
        cached_layout_dir.join(&ori_cached.filename),
    )
    .unwrap();
    fs::copy(
        &int8_cached.path,
        cached_layout_dir.join(&int8_cached.filename),
    )
    .unwrap();
    let offline_ok = install_layout_models_with_offline(
        Some(cached_dir.path()),
        false,
        LayoutVariant::Cpu,
        Some(true),
    )
    .unwrap();
    assert_eq!(offline_ok.len(), 2);
}

#[test]
fn concurrent_multithreaded_inference_and_shared_cache_safety() {
    if !models_and_runtime_ready() {
        return;
    }

    let warn_cfg = ExtractionConfig {
        pages: Some("1".to_owned()),
        dpi: 250,
        ..Default::default()
    };
    let warn_img = open_input_pages(InputSource::Path(sample_path("warn_report.pdf")), &warn_cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .image;
    let scan_img = open_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &warn_cfg)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .image;
    let scan_90 = rotate_rgb_90_cw(&scan_img);

    let acc = cpu_accelerator();
    let threads = 4usize;
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::with_capacity(threads);
    for idx in 0..threads {
        let b = Arc::clone(&barrier);
        let acc_c = acc.clone();
        let warn_c = warn_img.clone();
        let scan_c = if idx % 2 == 0 {
            scan_img.clone()
        } else {
            scan_90.clone()
        };
        let expected_angle = if idx % 2 == 0 { 0 } else { 90 };

        handles.push(thread::spawn(move || {
            b.wait();
            let det = get_shared_layout_detector(&acc_c, None, None, None).unwrap();
            let clf = get_shared_orientation_classifier(None, None, None).unwrap();
            let layout = det.detect(&warn_c, 0.45).unwrap();
            let ori = clf.predict(&scan_c).unwrap();
            assert!(!layout.tables.is_empty());
            assert_eq!(ori.angle_deg, expected_angle);
            assert!(ori.confidence >= ORI_CONFIDENCE_THRESHOLD);
            (det, clf)
        }));
    }

    let results: Vec<(Arc<LayoutDetector>, Arc<OrientationClassifier>)> =
        handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (det, clf) in &results[1..] {
        assert!(Arc::ptr_eq(&results[0].0, det));
        assert!(Arc::ptr_eq(&results[0].1, clf));
    }
    assert!(results[0].0.created_sessions() >= 1);
    assert!(results[0].0.created_sessions() <= results[0].0.pool_capacity());
    assert!(results[0].1.created_sessions() >= 1);
    assert!(results[0].1.created_sessions() <= results[0].1.pool_capacity());

    let cpus = detect_available_cpus();
    assert!(results[0].0.pool_capacity() * results[0].0.intra_threads() <= cpus);
    assert!(results[0].1.pool_capacity() * results[0].1.intra_threads() <= cpus);

    // Single-worker callers get a 1-session pool with full intra-op threads and a distinct cache entry.
    let single_det =
        get_shared_layout_detector_for_workers(&acc, false, None, None, Some(1), None).unwrap();
    let single_clf =
        get_shared_orientation_classifier_for_workers(None, None, Some(1), None).unwrap();
    assert_eq!(single_det.pool_capacity(), 1);
    assert_eq!(
        single_det.intra_threads(),
        compute_ort_intra_threads(1, cpus)
    );
    assert_eq!(single_clf.pool_capacity(), 1);
    assert_eq!(
        single_clf.intra_threads(),
        compute_ort_intra_threads(1, cpus).min(4)
    );
    if cpus > 1 {
        assert!(!Arc::ptr_eq(&results[0].0, &single_det));
        assert!(!Arc::ptr_eq(&results[0].1, &single_clf));
    }

    // Clearing cache forces fresh instance allocation on next lookup.
    let prev_clf = Arc::clone(&results[0].1);
    clear_shared_layout_cache();
    let fresh_clf = get_shared_orientation_classifier(None, None, None).unwrap();
    assert!(!Arc::ptr_eq(&prev_clf, &fresh_clf));

    #[cfg(unix)]
    {
        let tmp = tempfile::tempdir().unwrap();
        let real_lang_dir = tmp.path().join("real_lang");
        let link_lang_dir = tmp.path().join("link_lang");
        fs::create_dir_all(real_lang_dir.join("layout")).unwrap();
        let statuses = get_layout_status(None);
        let ori_src = statuses.iter().find(|s| s.key == "ori").unwrap();
        fs::copy(
            &ori_src.path,
            real_lang_dir.join("layout").join(&ori_src.filename),
        )
        .unwrap();
        std::os::unix::fs::symlink(&real_lang_dir, &link_lang_dir).unwrap();

        clear_shared_layout_cache();
        let clf_real = get_shared_orientation_classifier(Some(&real_lang_dir), None, None).unwrap();
        let clf_link = get_shared_orientation_classifier(Some(&link_lang_dir), None, None).unwrap();
        assert!(Arc::ptr_eq(&clf_real, &clf_link));
    }
}
