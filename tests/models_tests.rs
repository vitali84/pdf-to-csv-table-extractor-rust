use std::collections::BTreeSet;
use std::fs;

use image::RgbImage;
use pdf_table_extractor::error::{PdfToCsvError, Result};
use pdf_table_extractor::models::{
    BoundingBox, ColumnType, DebugImageFormat, DeviceMode, ExtractedTable, ExtractionConfig,
    ExtractionResult, FormulaGuardMode, LayoutMode, MatchReason, MergeMode, NumberFormatMode,
    OcrToken, PageImage, PageSourceMode, PdfMode, TableGroup, TableSchema, TableSourceRef,
    TextSourceMode, VALID_CSV_DELIMITERS, unique_column_names, write_bytes_atomic,
};

fn sample_schema(has_header: bool, title: Option<&str>) -> TableSchema {
    TableSchema {
        has_header,
        headers: if has_header {
            vec!["Date".into(), "Amount".into()]
        } else {
            vec!["col_1".into(), "col_2".into()]
        },
        normalized_headers: if has_header {
            vec!["date".into(), "amount".into()]
        } else {
            vec!["col_1".into(), "col_2".into()]
        },
        num_columns: 2,
        column_types: vec![ColumnType::Date, ColumnType::Currency],
        column_x_spans: Some(vec![(0.1, 0.4), (0.4, 0.9)]),
        title: title.map(str::to_owned),
    }
}

fn sample_group(has_header: bool, title: Option<&str>) -> TableGroup {
    let mut group = TableGroup::new(1, "table_01_date_amount", sample_schema(has_header, title));
    group.rows = vec![
        vec!["2026-01-01".into(), "$10.00".into()],
        vec!["2026-01-02".into(), "$25.50".into()],
    ];
    group.sources = vec![
        TableSourceRef {
            page_number: 2,
            image_index: 0,
            table_index_on_page: 1,
            bbox: Some(BoundingBox::new(0.1, 0.1, 0.9, 0.3)),
            row_count: 1,
            header_deduplicated: true,
            matched_as: MatchReason::HeaderMatch,
        },
        TableSourceRef {
            page_number: 1,
            image_index: 0,
            table_index_on_page: 1,
            bbox: Some(BoundingBox::new(0.1, 0.2, 0.9, 0.5)),
            row_count: 1,
            header_deduplicated: false,
            matched_as: MatchReason::Initial,
        },
    ];
    group
}

#[test]
fn config_rejects_out_of_range_bounds_and_redacts_password() {
    let mut cfg = ExtractionConfig::default();
    assert!(cfg.validate().is_ok());
    assert_eq!(cfg.backend, "opencv");
    assert_eq!(cfg.pdf_mode, PdfMode::Render);
    assert!(cfg.fallback_render);
    assert_eq!(cfg.text_source, TextSourceMode::Auto);
    assert_eq!(cfg.dpi, 250);
    assert_eq!(cfg.min_confidence, 40);
    assert_eq!(cfg.ocr_lang, "en");
    assert_eq!(cfg.merge, MergeMode::Schema);
    assert!(cfg.deduplicate_headers);
    assert!((cfg.header_similarity - 0.85).abs() < 1e-6);
    assert!((cfg.min_column_similarity - 0.65).abs() < 1e-6);
    assert!((cfg.continuation_x_iou - 0.65).abs() < 1e-6);
    assert_eq!(cfg.device, DeviceMode::Auto);
    assert_eq!(cfg.gpu_id, 0);
    assert!(!cfg.strict_device);
    assert_eq!(cfg.workers, 0);
    assert!(!cfg.utf8_bom);
    assert_eq!(cfg.formula_guard, FormulaGuardMode::None);
    assert_eq!(cfg.csv_delimiter, ',');
    assert_eq!(cfg.normalize_numbers, NumberFormatMode::None);
    assert!(!cfg.strict_verification);
    assert_eq!(cfg.max_pages, None);
    assert_eq!(cfg.max_page_pixels, Some(85_000_000));
    assert_eq!(cfg.max_total_pixels, None);
    assert_eq!(cfg.max_image_dimension, Some(3200));
    assert_eq!(cfg.debug_image_format, DebugImageFormat::Png);
    assert_eq!(cfg.layout, LayoutMode::Auto);
    assert!((cfg.layout_score_threshold - 0.45).abs() < 1e-6);

    for bad_dpi in [71, 601] {
        cfg.dpi = bad_dpi;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
    }
    cfg.dpi = 72;
    assert!(cfg.validate().is_ok());
    cfg.dpi = 600;
    assert!(cfg.validate().is_ok());
    cfg.dpi = 250;

    cfg.min_confidence = 101;
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.min_confidence = 40;

    for bad_thresh in [0.05_f32, 0.96, f32::NAN, f32::INFINITY] {
        cfg.layout_score_threshold = bad_thresh;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
    }
    cfg.layout_score_threshold = 0.1;
    assert!(cfg.validate().is_ok());
    cfg.layout_score_threshold = 0.95;
    assert!(cfg.validate().is_ok());
    cfg.layout_score_threshold = 0.45;

    for bad_sim in [-0.01_f32, 1.01, f32::NAN] {
        cfg.header_similarity = bad_sim;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
        cfg.header_similarity = 0.85;

        cfg.min_column_similarity = bad_sim;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
        cfg.min_column_similarity = 0.65;

        cfg.continuation_x_iou = bad_sim;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
        cfg.continuation_x_iou = 0.65;
    }

    cfg.workers = 65;
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.workers = 64;
    assert!(cfg.validate().is_ok());
    cfg.workers = 0;

    cfg.max_pages = Some(0);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.max_pages = None;

    cfg.max_page_pixels = Some(0);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.max_page_pixels = Some(85_000_000);

    cfg.max_total_pixels = Some(0);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.max_total_pixels = None;

    cfg.max_image_dimension = Some(255);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.max_image_dimension = Some(256);
    assert!(cfg.validate().is_ok());
    cfg.max_image_dimension = Some(3200);

    cfg.max_debug_pages = Some(0);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.max_debug_pages = None;

    cfg.debug_max_width = Some(0);
    assert!(matches!(
        cfg.validate(),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    cfg.debug_max_width = None;

    for &delim in VALID_CSV_DELIMITERS {
        cfg.csv_delimiter = delim;
        assert!(cfg.validate().is_ok());
    }
    for bad_delim in ['!', ':'] {
        cfg.csv_delimiter = bad_delim;
        assert!(matches!(
            cfg.validate(),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
    }
    cfg.csv_delimiter = ',';

    cfg.password = Some("top-secret-pw".into());
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("top-secret-pw"));
    assert!(dbg.contains("[REDACTED]"));

    let json = serde_json::to_string(&cfg).expect("serialize config");
    assert!(!json.contains("top-secret-pw"));
    let roundtrip: ExtractionConfig = serde_json::from_str(&json).expect("deserialize config");
    assert_eq!(roundtrip.dpi, 250);
    assert_eq!(roundtrip.password, None);
}

#[test]
fn bounding_box_round_trips_pixels_and_table_group_dedupes_columns() {
    let bb = BoundingBox::from_pixels(10.0, 20.0, 110.0, 220.0, 200, 400);
    assert_eq!(bb.to_pixels(200, 400), (10, 20, 110, 220));

    let clamped = BoundingBox::from_pixels(-10.0, 50.0, 1200.0, 500.0, 1000, 1000);
    assert_eq!(clamped.x1, 0.0);
    assert!((clamped.y1 - 0.05).abs() < 1e-6);
    assert_eq!(clamped.x2, 1.0);
    assert!((clamped.y2 - 0.5).abs() < 1e-6);
    assert_eq!(clamped.width(), 1.0);
    assert!((clamped.height() - 0.45).abs() < 1e-6);
    assert!((clamped.area() - 0.45).abs() < 1e-6);
    assert_eq!(clamped.to_pixels(1000, 1000), (0, 50, 1000, 500));

    let nan_clamped = BoundingBox::from_pixels(f32::NAN, 0.0, 10.0, 10.0, 0, 0);
    assert_eq!(nan_clamped.x1, 0.0);
    assert_eq!(nan_clamped.x2, 1.0);
    assert_eq!(nan_clamped.to_pixels(0, 0), (0, 0, 0, 0));

    let schema = TableSchema {
        has_header: true,
        headers: vec!["Amt".into(), "Amt".into(), "".into()],
        normalized_headers: vec!["amt".into(), "amt".into(), "".into()],
        num_columns: 3,
        column_types: vec![ColumnType::Numeric; 3],
        column_x_spans: None,
        title: None,
    };
    let group = TableGroup::new(1, "table_01", schema);
    assert_eq!(group.column_names(), vec!["Amt", "Amt_2", "col_3"]);
}

#[test]
fn ocr_token_and_extracted_table_helpers_work_as_expected() {
    let tok = OcrToken::new("hello", 10.0, 20.0, 10.5, 20.2);
    assert_eq!(tok.confidence, 1.0);
    assert!((tok.cx() - 10.25).abs() < 1e-6);
    assert!((tok.cy() - 20.1).abs() < 1e-6);
    assert_eq!(tok.width(), 1.0);
    assert_eq!(tok.height(), 1.0);

    let empty_tbl = ExtractedTable::new(1, 1, vec![vec![" ".into(), "".into()]]);
    assert!(empty_tbl.is_empty());
    assert_eq!(empty_tbl.num_rows(), 1);
    assert_eq!(empty_tbl.num_columns(), 2);

    let non_empty_tbl =
        ExtractedTable::new(1, 1, vec![vec!["A".into()], vec!["B".into(), "1".into()]]);
    assert!(!non_empty_tbl.is_empty());
    assert_eq!(non_empty_tbl.num_rows(), 2);
    assert_eq!(non_empty_tbl.num_columns(), 2);
}

#[test]
fn table_schema_and_source_ref_json_serialization() {
    let headerless = sample_schema(false, None);
    let mut headerless_no_spans = headerless;
    headerless_no_spans.column_x_spans = None;
    let val = serde_json::to_value(&headerless_no_spans).expect("serialize schema");
    assert!(val.get("title").is_none());
    assert!(val.get("column_x_spans").is_none());

    let src = TableSourceRef {
        page_number: 1,
        image_index: 0,
        table_index_on_page: 2,
        bbox: None,
        row_count: 3,
        header_deduplicated: false,
        matched_as: MatchReason::ForcedAll,
    };
    let src_val = serde_json::to_value(&src).expect("serialize source ref");
    assert_eq!(src_val["bbox"], serde_json::Value::Null);
    assert_eq!(src_val["matched_as"], "forced_all");
}

#[test]
fn table_group_formats_records_columns_json_and_markdown() {
    let dup_schema = TableSchema {
        has_header: true,
        headers: vec![
            "State".into(),
            "Handgun".into(),
            "Handgun".into(),
            "".into(),
        ],
        normalized_headers: vec![
            "state".into(),
            "handgun".into(),
            "handgun".into(),
            "".into(),
        ],
        num_columns: 4,
        column_types: vec![
            ColumnType::Text,
            ColumnType::Numeric,
            ColumnType::Numeric,
            ColumnType::Text,
        ],
        column_x_spans: None,
        title: Some("Sample Report".into()),
    };
    let mut group = TableGroup::new(1, "table_01_state_handgun", dup_schema);
    group.rows = vec![
        vec!["Alabama".into(), "100".into(), "20".into(), "ok".into()],
        vec!["Alaska".into(), "50".into(), "5".into(), "a|b".into()],
    ];
    group.sources = vec![
        TableSourceRef {
            page_number: 3,
            image_index: 0,
            table_index_on_page: 1,
            bbox: None,
            row_count: 1,
            header_deduplicated: true,
            matched_as: MatchReason::Continuation,
        },
        TableSourceRef {
            page_number: 1,
            image_index: 0,
            table_index_on_page: 1,
            bbox: None,
            row_count: 1,
            header_deduplicated: false,
            matched_as: MatchReason::Initial,
        },
        TableSourceRef {
            page_number: 1,
            image_index: 1,
            table_index_on_page: 1,
            bbox: None,
            row_count: 0,
            header_deduplicated: true,
            matched_as: MatchReason::HeaderMatch,
        },
    ];

    assert_eq!(group.len(), 2);
    assert!(!group.is_empty());
    assert_eq!(group.headers(), &["State", "Handgun", "Handgun", ""]);
    assert_eq!(
        group.column_names(),
        vec!["State", "Handgun", "Handgun_2", "col_4"]
    );
    assert_eq!(group.title(), Some("Sample Report"));
    assert_eq!(group.page_numbers(), vec![1, 3]);
    assert_eq!(group.csv_rows().len(), 3);
    assert_eq!(group.to_rows(true).len(), 3);
    assert_eq!(group.to_rows(false).len(), 2);

    let headerless = sample_group(false, None);
    assert_eq!(headerless.csv_rows().len(), 2);

    let records = group.to_records();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["State"], "Alabama");
    assert_eq!(records[0]["Handgun_2"], "20");
    assert_eq!(records[1]["col_4"], "a|b");

    let cols = group.to_columns();
    assert_eq!(cols["State"], vec!["Alabama", "Alaska"]);
    assert_eq!(cols["Handgun_2"], vec!["20", "5"]);

    let json_str = group.to_json(false).expect("group to_json");
    let parsed: Vec<std::collections::BTreeMap<String, String>> =
        serde_json::from_str(&json_str).expect("parse group json");
    assert_eq!(parsed, records);

    let md = group.to_markdown();
    assert!(md.contains("### Sample Report"));
    assert!(md.contains("| State | Handgun | Handgun |  |"));
    assert!(md.contains("a\\|b"));

    let mut cr_group = TableGroup::new(
        2,
        "table_02_cr",
        TableSchema {
            has_header: true,
            headers: vec!["A".into(), "B".into()],
            normalized_headers: vec!["a".into(), "b".into()],
            num_columns: 2,
            column_types: vec![ColumnType::Text, ColumnType::Text],
            column_x_spans: None,
            title: None,
        },
    );
    cr_group.rows = vec![vec!["hello\r\nworld".into(), "x\ry".into()]];
    let cr_md = cr_group.to_markdown();
    assert!(!cr_md.contains('\r'));
    assert!(cr_md.contains("hello world"));
    assert!(cr_md.contains("x y"));

    // Headerless group with empty `headers` and `num_columns > 0` falls back to `col_1`, `col_2`, ...
    let mut empty_headers_group = TableGroup::new(
        3,
        "table_03_headerless",
        TableSchema {
            has_header: false,
            headers: Vec::new(),
            normalized_headers: Vec::new(),
            num_columns: 2,
            column_types: vec![ColumnType::Text, ColumnType::Numeric],
            column_x_spans: None,
            title: None,
        },
    );
    empty_headers_group.rows = vec![vec!["Alpha".into(), "42".into()]];
    let headerless_md = empty_headers_group.to_markdown();
    assert_eq!(
        headerless_md,
        "| col_1 | col_2 |\n| --- | --- |\n| Alpha | 42 |"
    );

    // Truly zero-column group still renders empty Markdown.
    let zero_col_group = TableGroup::new(4, "table_04_empty", TableSchema::default());
    assert!(zero_col_group.to_markdown().is_empty());
}

#[test]
fn unique_column_names_suffix_collision() {
    let headers_a: Vec<String> = vec!["A".into(), "A".into(), "A_2".into()];
    let cols_a = unique_column_names(&headers_a, 3);
    let set_a: BTreeSet<_> = cols_a.iter().collect();
    assert_eq!(cols_a.len(), 3);
    assert_eq!(set_a.len(), 3);

    let headers_b: Vec<String> = vec!["A_2".into(), "A".into(), "A".into()];
    let cols_b = unique_column_names(&headers_b, 3);
    let set_b: BTreeSet<_> = cols_b.iter().collect();
    assert_eq!(cols_b.len(), 3);
    assert_eq!(set_b.len(), 3);
}

#[test]
fn extraction_result_accessors_markdown_and_json_roundtrip() {
    let group = sample_group(true, Some("Monthly Summary"));
    let mut result = ExtractionResult {
        source_pdf: "sample.pdf".into(),
        processed_pages: vec![1, 2],
        total_pages: 2,
        groups: vec![group],
        warnings: vec!["Sample warning".into()],
        ..Default::default()
    };
    result.rotated_pages.insert(2, 90);

    assert_eq!(result.len(), 1);
    assert!(!result.is_empty());
    assert_eq!(result.tables().len(), 1);
    assert_eq!(result.source(), std::path::Path::new("sample.pdf"));
    assert!(result.group_by_slug("table_01_date_amount").is_some());
    assert!(result.group_by_slug("missing").is_none());
    assert_eq!(result.iter().count(), 1);

    let recs = result.to_records();
    assert_eq!(recs["table_01_date_amount"].len(), 2);

    let md = result.to_markdown();
    assert!(md.contains("## table_01_date_amount (pages 1, 2)"));
    assert!(md.contains("### Monthly Summary"));

    let json = serde_json::to_string(&result).expect("serialize result");
    let decoded: ExtractionResult = serde_json::from_str(&json).expect("deserialize result");
    assert_eq!(decoded, result);
}

#[test]
fn enum_serde_representations_and_page_image_error_types() {
    assert_eq!(
        serde_json::to_string(&DeviceMode::CoreMl).unwrap(),
        "\"coreml\""
    );
    assert_eq!(
        serde_json::to_string(&DeviceMode::DirectMl).unwrap(),
        "\"directml\""
    );
    assert_eq!(
        serde_json::to_string(&FormulaGuardMode::NonNumeric).unwrap(),
        "\"non_numeric\""
    );
    assert_eq!(
        serde_json::to_string(&PageSourceMode::Image).unwrap(),
        "\"image\""
    );
    assert_eq!(
        serde_json::to_string(&ColumnType::Mixed).unwrap(),
        "\"mixed\""
    );

    let img = RgbImage::new(32, 16);
    let page = PageImage::new(1, 0, img, PageSourceMode::Render);
    assert_eq!(page.width, 32);
    assert_eq!(page.height, 16);
    assert_eq!(page.page_number, 1);
    let page_dbg = format!("{page:?}");
    assert!(page_dbg.contains("PageImage"));

    let res = ExtractionResult::default();
    let err = PdfToCsvError::verification("0 tables found", res, vec!["empty".into()]);
    assert_eq!(err.to_string(), "0 tables found");
    assert!(matches!(err, PdfToCsvError::Verification { .. }));
}

#[test]
fn extraction_result_layout_diagnostics_serialization() {
    use pdf_table_extractor::exporter::build_manifest;
    use std::collections::BTreeMap;

    let res = ExtractionResult {
        source_pdf: "photo.jpg".into(),
        total_pages: 1,
        processed_pages: vec![1],
        ocr_pages: 1,
        layout_pages: 1,
        ocr_invoked_pages: 1,
        ocr_token_count: 42,
        zero_table_fallback_pages: 1,
        borderless_prose_rejected: 2,
        layout_label_counts: BTreeMap::from([
            ("picture".to_owned(), 1usize),
            ("text".to_owned(), 2usize),
        ]),
        ..Default::default()
    };
    assert_eq!(res.ocr_invoked_pages, 1);
    assert_eq!(res.ocr_token_count, 42);
    assert_eq!(res.zero_table_fallback_pages, 1);
    assert_eq!(res.borderless_prose_rejected, 2);
    assert_eq!(
        res.layout_label_counts,
        BTreeMap::from([("picture".to_owned(), 1), ("text".to_owned(), 2)])
    );

    let as_dict = res.to_dict();
    assert_eq!(as_dict["ocr_invoked_pages"], 1);
    assert_eq!(as_dict["ocr_token_count"], 42);
    assert_eq!(as_dict["zero_table_fallback_pages"], 1);
    assert_eq!(as_dict["borderless_prose_rejected"], 2);
    assert_eq!(
        as_dict["layout_label_counts"],
        serde_json::json!({ "picture": 1, "text": 2 })
    );

    let manifest = build_manifest(&res, None);
    let manifest_json = serde_json::to_value(&manifest).expect("serialize manifest");
    assert_eq!(manifest_json["ocr_invoked_pages"], 1);
    assert_eq!(manifest_json["ocr_token_count"], 42);
    assert_eq!(manifest_json["zero_table_fallback_pages"], 1);
    assert_eq!(manifest_json["borderless_prose_rejected"], 2);
    assert_eq!(
        manifest_json["layout_label_counts"],
        serde_json::json!({ "picture": 1, "text": 2 })
    );

    let default_res = ExtractionResult {
        source_pdf: "digital.pdf".into(),
        total_pages: 1,
        processed_pages: vec![1],
        ..Default::default()
    };
    assert_eq!(default_res.ocr_invoked_pages, 0);
    assert!(default_res.layout_label_counts.is_empty());
    assert!(default_res.to_dict().get("layout_label_counts").is_none());
    let default_manifest_json =
        serde_json::to_value(build_manifest(&default_res, None)).expect("serialize manifest");
    assert!(default_manifest_json.get("layout_label_counts").is_none());
}

#[test]
fn write_bytes_atomic_creates_dirs_overwrites_and_cleans_up() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let target = dir.path().join("nested").join("dir").join("out.csv");

    write_bytes_atomic(&target, b"first")?;
    assert_eq!(fs::read(&target)?, b"first");

    write_bytes_atomic(&target, b"second-longer")?;
    assert_eq!(fs::read(&target)?, b"second-longer");

    let entries: Vec<_> = fs::read_dir(target.parent().unwrap())?
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["out.csv"]);

    // Verify bare relative paths (empty parent()) resolve cleanly without create_dir_all("") errors.
    struct CwdGuard(std::path::PathBuf);
    impl Drop for CwdGuard {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.0);
        }
    }
    let _cwd = CwdGuard(std::env::current_dir()?);
    std::env::set_current_dir(dir.path())?;
    write_bytes_atomic(std::path::Path::new("rel.csv"), b"bare")?;
    assert_eq!(fs::read(dir.path().join("rel.csv"))?, b"bare");

    Ok(())
}
