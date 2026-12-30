use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

static CWD_LOCK: Mutex<()> = Mutex::new(());

struct CwdGuard {
    prev: PathBuf,
    _lock: MutexGuard<'static, ()>,
}

impl CwdGuard {
    fn enter(target: &Path) -> std::io::Result<Self> {
        let lock = CWD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::current_dir()?;
        std::env::set_current_dir(target)?;
        Ok(Self { prev, _lock: lock })
    }
}

impl Drop for CwdGuard {
    fn drop(&mut self) {
        let _ = std::env::set_current_dir(&self.prev);
    }
}

use pdf_table_extractor::error::{PdfToCsvError, Result};
use pdf_table_extractor::exporter::{
    CsvExportOptions, ResultExportOptions, build_manifest, compute_result_quality, export_result,
    export_result_zip, export_result_zip_bytes, normalize_european_number, render_group_csv_text,
    sanitize_csv_cell, write_group_csv,
};
use pdf_table_extractor::models::{
    BoundingBox, ColumnType, DeviceMode, ExtractedTable, ExtractionResult, FormulaGuardMode,
    MatchReason, NumberFormatMode, TableGroup, TableSchema, TableSourceRef,
};
use zip::ZipArchive;

fn sample_group(has_header: bool, title: Option<&str>) -> TableGroup {
    let schema = TableSchema {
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
    };
    let mut group = TableGroup::new(1, "table_01_date_amount", schema);
    group.rows = vec![
        vec!["2026-01-01".into(), "$10.00".into()],
        vec!["2026-01-02".into(), "$25.50".into()],
    ];
    group.sources = vec![
        TableSourceRef {
            page_number: 1,
            image_index: 0,
            table_index_on_page: 1,
            bbox: Some(BoundingBox::new(0.1, 0.2, 0.9, 0.5)),
            row_count: 1,
            header_deduplicated: false,
            matched_as: MatchReason::Initial,
        },
        TableSourceRef {
            page_number: 2,
            image_index: 0,
            table_index_on_page: 1,
            bbox: Some(BoundingBox::new(0.1, 0.1, 0.9, 0.3)),
            row_count: 1,
            header_deduplicated: true,
            matched_as: MatchReason::HeaderMatch,
        },
    ];
    group
}

#[test]
fn review_focus_5_pinned_normalization_and_formula_guard_cases() {
    assert_eq!(normalize_european_number("1.234,56"), "1234.56");
    assert_eq!(normalize_european_number("-45,00 €"), "-45.00 €");
    assert_eq!(
        sanitize_csv_cell("=CMD|' /C calc'!A0", FormulaGuardMode::NonNumeric),
        "'=CMD|' /C calc'!A0"
    );
    assert_eq!(
        sanitize_csv_cell("@SUM(A1:A5)", FormulaGuardMode::NonNumeric),
        "'@SUM(A1:A5)"
    );
    assert_eq!(
        sanitize_csv_cell("-45.00 €", FormulaGuardMode::NonNumeric),
        "-45.00 €"
    );
    assert_eq!(
        sanitize_csv_cell("-45.00 €", FormulaGuardMode::Strict),
        "'-45.00 €"
    );
}

#[test]
fn normalize_european_number_handles_valid_formats_and_guards_false_positives() {
    let cases = [
        ("1.234,56", "1234.56"),
        ("-1.234,56", "-1234.56"),
        ("+1.234,56", "+1234.56"),
        ("12.345.678,90", "12345678.90"),
        ("1 234,56", "1234.56"),
        ("1\u{00a0}234,56", "1234.56"),
        ("1\u{202f}234,56", "1234.56"),
        ("-45,00", "-45.00"),
        ("0,75", "0.75"),
        ("(320,50)", "(320.50)"),
        ("(1.234,56)", "(1234.56)"),
        ("12.500,00 €", "12500.00 €"),
        ("€ 12.500,00", "€ 12500.00"),
        ("-12.500,00 €", "-12500.00 €"),
        ("EUR 1.234,56", "EUR 1234.56"),
        ("(1.234,56 €)", "(1234.56 €)"),
        ("19,5%", "19.5%"),
        ("-3,25 %", "-3.25 %"),
        ("1.234.567", "1234567"),
        ("-1.234.567", "-1234567"),
        ("0,125", "0.125"),
        ("1.234,567", "1234.567"),
        ("1,0825", "1.0825"),
        ("1.234,56-", "1234.56-"),
        ("2.500,00 €-", "2500.00 €-"),
        ("-45 000,50 руб.", "-45000.50 руб."),
        ("-45 000,50 РУБ", "-45000.50 РУБ"),
        // False-positive guards & non-European global formats: MUST remain untouched
        ("$1,250", "$1,250"),
        ("10,000", "10,000"),
        ("¥12,500", "¥12,500"),
        ("-¥12,500", "-¥12,500"),
        ("-25,000원", "-25,000원"),
        ("-8,400円", "-8,400円"),
        ("₪1,200.50-", "₪1,200.50-"),
        ("1'234.56", "1'234.56"),
        ("CHF 1'234.50", "CHF 1'234.50"),
        ("1,23,456.78", "1,23,456.78"),
        ("-₹1,23,456.78", "-₹1,23,456.78"),
        ("-1.5e-3", "-1.5e-3"),
        ("+2.4E+6", "+2.4E+6"),
        ("-1.234,56-", "-1.234,56-"),
        ("05.12.2026", "05.12.2026"),
        ("2026.12.05", "2026.12.05"),
        ("ES91-2100", "ES91-2100"),
        ("FAC-2026.01", "FAC-2026.01"),
        ("1,234.56", "1,234.56"),
        ("1.234", "1.234"),
        ("192.168.100.200", "192.168.100.200"),
        ("1,2,3", "1,2,3"),
        ("Comision 19,5%", "Comision 19,5%"),
        ("Madrid, Spain", "Madrid, Spain"),
        ("EUR\n1,50", "EUR\n1,50"),
        ("١.٢٣٤,٥٦", "١.٢٣٤,٥٦"),
        ("(123,45", "(123,45"),
        ("+-12,34", "+-12,34"),
        ("", ""),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            normalize_european_number(raw),
            expected,
            "normalize_european_number({raw:?})"
        );
    }
}

#[test]
fn sanitize_csv_cell_non_numeric_strict_and_none() {
    let non_numeric_cases = [
        ("-1.234,56", "-1.234,56"),
        ("+1.234,56", "+1.234,56"),
        ("-45,00", "-45,00"),
        ("-1 234,56", "-1 234,56"),
        ("-1\u{00a0}234,56", "-1\u{00a0}234,56"),
        ("-1\u{00a0}234,56\u{00a0}€", "-1\u{00a0}234,56\u{00a0}€"),
        ("-12,5\u{00a0}%", "-12,5\u{00a0}%"),
        ("-EUR\u{00a0}1.234,56", "-EUR\u{00a0}1.234,56"),
        ("-12,5%", "-12,5%"),
        ("-1,234.56", "-1,234.56"),
        ("-$1,234.56", "-$1,234.56"),
        ("-1.234,56 €", "-1.234,56 €"),
        ("-€1.234,56", "-€1.234,56"),
        ("-45 000,50 ₽", "-45 000,50 ₽"),
        ("-45 000,50 руб.", "-45 000,50 руб."),
        ("-45 000,50 РУБ", "-45 000,50 РУБ"),
        ("-1'234.56", "-1'234.56"),
        ("-1,23,456.78", "-1,23,456.78"),
        ("-₹1,23,456.78", "-₹1,23,456.78"),
        ("-Rs. 1,23,456.78", "-Rs. 1,23,456.78"),
        ("-¥12,500", "-¥12,500"),
        ("-8,400円", "-8,400円"),
        ("-25,000원", "-25,000원"),
        ("-KRW 25,000", "-KRW 25,000"),
        ("-ILS 1,200.50", "-ILS 1,200.50"),
        ("-1,200.50 ש״ח", "-1,200.50 ש״ח"),
        ("-1.5e-3", "-1.5e-3"),
        ("+2.4E+6", "+2.4E+6"),
        (" -45.00 €", " -45.00 €"),
        // Actual formula payloads & Excel cell-ref lookalikes MUST still be neutralized
        ("=1+1", "'=1+1"),
        ("-1+1", "'-1+1"),
        ("-$A$1", "'-$A$1"),
        ("-EUR100", "'-EUR100"),
        ("-CAD1", "'-CAD1"),
        ("-INR5", "'-INR5"),
        ("-1.5e-3+2", "'-1.5e-3+2"),
        ("-SUM(A1:A5)", "'-SUM(A1:A5)"),
        ("+CMD|' /C calc'!A0", "'+CMD|' /C calc'!A0"),
        ("@SUM(1,2)", "'@SUM(1,2)"),
        ("\t-45.00", "'\t-45.00"),
        ("\r=1+1", "'\r=1+1"),
        ("  =1+1", "'  =1+1"),
        ("\n=1+1", "'\n=1+1"),
        ("\nfoo", "\nfoo"),
    ];
    for (raw, expected) in non_numeric_cases {
        assert_eq!(
            sanitize_csv_cell(raw, FormulaGuardMode::NonNumeric),
            expected,
            "sanitize_csv_cell({raw:?}, NonNumeric)"
        );
        assert_eq!(
            sanitize_csv_cell(raw, FormulaGuardMode::None),
            raw,
            "sanitize_csv_cell({raw:?}, None)"
        );
    }

    assert_eq!(
        sanitize_csv_cell("-45,00", FormulaGuardMode::Strict),
        "'-45,00"
    );
    assert_eq!(
        sanitize_csv_cell("+2.4E+6", FormulaGuardMode::Strict),
        "'+2.4E+6"
    );
    assert_eq!(
        sanitize_csv_cell("  +10", FormulaGuardMode::Strict),
        "'  +10"
    );
    assert_eq!(
        sanitize_csv_cell("plain", FormulaGuardMode::Strict),
        "plain"
    );
}

#[test]
fn header_row_is_never_number_normalized_but_formula_guarded() -> Result<()> {
    let mut group = TableGroup::new(
        1,
        "table_01",
        TableSchema {
            has_header: true,
            headers: vec!["Fecha".into(), "1,50".into(), "=Header".into()],
            normalized_headers: vec!["fecha".into(), "1 50".into(), "header".into()],
            num_columns: 3,
            column_types: vec![ColumnType::Text, ColumnType::Numeric, ColumnType::Text],
            column_x_spans: None,
            title: None,
        },
    );
    group.rows = vec![vec![
        "05.12.2026".into(),
        "1.234,56".into(),
        "-45,00".into(),
    ]];

    let csv_text = render_group_csv_text(
        &group,
        &CsvExportOptions {
            delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )?;
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(
        lines,
        vec!["Fecha;1,50;'=Header", "05.12.2026;1234.56;-45.00"]
    );
    Ok(())
}

#[test]
fn exporter_csv_delimiters_bom_lf_and_zip_manifest() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let group = sample_group(true, Some("Monthly Summary"));

    let plain_csv = render_group_csv_text(&group, &CsvExportOptions::default())?;
    let bom_csv = render_group_csv_text(
        &group,
        &CsvExportOptions {
            utf8_bom: true,
            ..Default::default()
        },
    )?;
    assert!(!plain_csv.starts_with('\u{feff}'));
    assert!(bom_csv.starts_with("\u{feff}Date,Amount\n"));
    assert!(!plain_csv.contains("\r\n"));

    let bom_file = write_group_csv(
        &group,
        &dir.path().join("bom.csv"),
        &CsvExportOptions {
            utf8_bom: true,
            ..Default::default()
        },
    )?;
    assert!(fs::read(&bom_file)?.starts_with(b"\xef\xbb\xbf"));
    assert_eq!(fs::read_to_string(&bom_file)?, bom_csv);

    for delim in [',', ';', '\t', '|'] {
        let rendered = render_group_csv_text(
            &group,
            &CsvExportOptions {
                delimiter: delim,
                ..Default::default()
            },
        )?;
        assert!(rendered.starts_with(&format!("Date{delim}Amount\n")));
    }

    let bad_delim = render_group_csv_text(
        &group,
        &CsvExportOptions {
            delimiter: ':',
            ..Default::default()
        },
    );
    assert!(matches!(bad_delim, Err(PdfToCsvError::InvalidConfig(_))));

    let headerless = sample_group(false, None);
    assert_eq!(headerless.csv_rows().len(), 2);
    assert!(headerless.to_dict(None)["schema"].get("title").is_none());

    let result = ExtractionResult {
        source_pdf: dir.path().join("report.pdf"),
        backend: "opencv".into(),
        resolved_device: DeviceMode::Cpu,
        execution_provider: "CPUExecutionProvider".into(),
        total_pages: 2,
        processed_pages: vec![1, 2],
        raw_tables: vec![],
        groups: vec![group.clone()],
        warnings: vec!["Sample warning".into()],
        ..Default::default()
    };

    let mut name_map = BTreeMap::new();
    name_map.insert(1usize, "report_table_01_date_amount.csv".to_owned());
    let manifest = build_manifest(&result, Some(&name_map));
    assert_eq!(manifest.logical_table_count, 1);
    assert_eq!(manifest.tables[0]["schema"]["title"], "Monthly Summary");
    assert_eq!(
        manifest.tables[0]["csv_file"],
        "report_table_01_date_amount.csv"
    );

    let out_no_man = export_result(
        &result,
        &dir.path().join("no_man"),
        &ResultExportOptions {
            include_manifest: false,
            ..Default::default()
        },
    )?;
    assert!(out_no_man.manifest_path.is_none());
    assert_eq!(out_no_man.csv_files.len(), 1);

    let out_with_man = export_result(
        &result,
        &dir.path().join("with_man"),
        &ResultExportOptions::default(),
    )?;
    let man_path = out_with_man.manifest_path.expect("manifest written");
    assert!(man_path.is_file());
    let parsed_man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&man_path)?).expect("valid manifest json");
    assert_eq!(
        parsed_man["warnings"],
        serde_json::json!(["Sample warning"])
    );

    let zip_bytes = export_result_zip_bytes(
        &result,
        &ResultExportOptions {
            include_manifest: false,
            utf8_bom: true,
            ..Default::default()
        },
    )?;
    assert!(!zip_bytes.is_empty());

    let zip_path = export_result_zip(
        &result,
        &dir.path().join("nested").join("out.zip"),
        &ResultExportOptions::default(),
    )?;
    let mut archive = ZipArchive::new(Cursor::new(fs::read(&zip_path)?)).expect("open zip");
    let names: BTreeSet<String> = (0..archive.len())
        .map(|i| archive.by_index(i).unwrap().name().unwrap().into_owned())
        .collect();
    assert!(names.contains("report_table_01_date_amount.csv"));
    assert!(names.contains("report_manifest.json"));

    let mut csv_entry = archive.by_name("report_table_01_date_amount.csv").unwrap();
    let mut csv_contents = String::new();
    csv_entry.read_to_string(&mut csv_contents)?;
    assert_eq!(csv_contents, plain_csv);

    Ok(())
}

#[test]
fn exporter_stem_sanitization_and_dotted_directory_stem() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let group = sample_group(true, None);

    // Dotted directory name must keep `.2` in CSV and manifest filenames.
    let dotted_dir = dir.path().join("scans_v1.2");
    fs::create_dir(&dotted_dir)?;
    let dir_result = ExtractionResult {
        source_pdf: dotted_dir.clone(),
        total_pages: 1,
        processed_pages: vec![1],
        groups: vec![group.clone()],
        ..Default::default()
    };

    let out = export_result(
        &dir_result,
        &dir.path().join("dir_csvs"),
        &ResultExportOptions::default(),
    )?;
    assert_eq!(
        out.manifest_path.as_ref().unwrap().file_name().unwrap(),
        "scans_v1.2_manifest.json"
    );
    assert_eq!(
        out.csv_files[0].file_name().unwrap(),
        "scans_v1.2_table_01_date_amount.csv"
    );

    let zip_out = dir_result.export_zip(dir.path().join("dir_zip").join("bundle.zip"), None)?;
    let archive = ZipArchive::new(Cursor::new(fs::read(&zip_out)?)).unwrap();
    let names: BTreeSet<String> = archive
        .file_names()
        .map(|res| res.unwrap().into_owned())
        .collect();
    assert_eq!(
        names,
        BTreeSet::from([
            "scans_v1.2_table_01_date_amount.csv".to_owned(),
            "scans_v1.2_manifest.json".to_owned(),
        ])
    );

    // Path traversal stem_override is stripped to safe leaf.
    let safe_out = export_result(
        &dir_result,
        &dir.path().join("safe_out"),
        &ResultExportOptions {
            stem_override: Some("../../evil/report".into()),
            ..Default::default()
        },
    )?;
    assert!(
        safe_out
            .csv_files
            .iter()
            .all(|p| p.parent() == Some(dir.path().join("safe_out").as_path()))
    );
    assert!(
        safe_out.csv_files[0]
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("report_")
    );

    // Empty / dot-only stem falls back to "output".
    let fallback_out = export_result(
        &dir_result,
        &dir.path().join("fallback_out"),
        &ResultExportOptions {
            stem_override: Some("..".into()),
            ..Default::default()
        },
    )?;
    assert_eq!(
        fallback_out.manifest_path.unwrap().file_name().unwrap(),
        "output_manifest.json"
    );

    // Relative "." directory resolves to the actual directory name.
    let _cwd = CwdGuard::enter(&dotted_dir)?;
    let dot_result = ExtractionResult {
        source_pdf: PathBuf::from("."),
        total_pages: 1,
        processed_pages: vec![1],
        groups: vec![group],
        ..Default::default()
    };
    let dot_out = export_result(
        &dot_result,
        &dir.path().join("dot_out"),
        &ResultExportOptions::default(),
    )?;
    assert_eq!(
        dot_out.manifest_path.unwrap().file_name().unwrap(),
        "scans_v1.2_manifest.json"
    );

    Ok(())
}

#[test]
fn quality_reconciliation_and_model_convenience_methods() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut group = sample_group(true, Some("Monthly Summary"));
    group.cell_confidences = Some(vec![
        vec![Some(0.95), Some(0.60)],
        vec![Some(0.85), Some(0.70)],
    ]);

    let mut raw1 = ExtractedTable::new(
        1,
        1,
        vec![
            vec!["Date".into(), "Amount".into()],
            vec!["2026-01-01".into(), "$10.00".into()],
            vec!["  ".into(), "".into()],
        ],
    );
    raw1.detected_grid_cells = Some(6);
    raw1.ocr_populated_cells = Some(4);
    raw1.dropped_empty_rows = 1;

    let mut raw2 = ExtractedTable::new(
        2,
        1,
        vec![
            vec!["Date".into(), "Amount".into()],
            vec!["2026-01-02".into(), "$25.50".into()],
        ],
    );
    raw2.detected_grid_cells = Some(4);
    raw2.ocr_populated_cells = Some(4);
    raw2.dropped_empty_rows = 0;

    let mut result = ExtractionResult {
        source_pdf: dir.path().join("bank.pdf"),
        total_pages: 2,
        processed_pages: vec![1, 2],
        raw_tables: vec![raw1, raw2],
        groups: vec![group.clone()],
        default_utf8_bom: false,
        default_formula_guard: FormulaGuardMode::NonNumeric,
        default_csv_delimiter: ';',
        default_normalize_numbers: NumberFormatMode::European,
        detected_ocr_lang: Some("es".into()),
        ..Default::default()
    };
    result.rotated_pages.insert(2, 90);

    let (quality, reconciliation) = compute_result_quality(&result);
    assert_eq!(reconciliation.raw_tables, 2);
    assert_eq!(reconciliation.logical_tables, 1);
    assert_eq!(reconciliation.raw_rows_total, 4);
    assert_eq!(reconciliation.header_rows_extracted, 1);
    assert_eq!(reconciliation.deduplicated_header_rows, 1);
    assert_eq!(reconciliation.merged_data_rows, 2);
    assert_eq!(reconciliation.dropped_empty_rows, 1);

    assert_eq!(quality.low_confidence_cells, 2);
    assert!((quality.mean_ocr_confidence.unwrap() - 0.775).abs() < 1e-9);
    assert_eq!(quality.detected_grid_cells, Some(10));
    assert_eq!(quality.ocr_populated_cells, Some(8));
    assert!((quality.ocr_fill_ratio.unwrap() - 0.8).abs() < 1e-9);
    assert_eq!(quality.dropped_empty_rows, 1);
    assert_eq!(quality.rotated_pages.get(&2), Some(&90));

    // TableGroup::to_csv_string & to_csv
    let csv_str = group.to_csv_string(&CsvExportOptions::default())?;
    let csv_disk = group.to_csv(dir.path().join("g.csv"), &CsvExportOptions::default())?;
    assert_eq!(fs::read_to_string(csv_disk)?, csv_str);

    // ExtractionResult::to_dict & to_json
    let dict = result.to_dict();
    assert_eq!(dict["detected_ocr_lang"], "es");
    assert_eq!(dict["rotated_pages"]["2"], 90);
    assert_eq!(dict["quality"]["low_confidence_cells"], 2);
    assert_eq!(dict["reconciliation"]["deduplicated_header_rows"], 1);
    assert_eq!(dict["tables"][0]["records"][0]["Amount"], "$10.00");

    let json_text = result.to_json(true)?;
    let reparsed: serde_json::Value = serde_json::from_str(&json_text).expect("valid result json");
    assert_eq!(reparsed, dict);

    // ExtractionResult::export_csvs & export_zip inherit default_* fields when options is None
    let mut eu_group = TableGroup::new(
        1,
        "table_01",
        TableSchema {
            has_header: true,
            headers: vec!["Fecha".into(), "Importe".into()],
            normalized_headers: vec!["fecha".into(), "importe".into()],
            num_columns: 2,
            column_types: vec![ColumnType::Date, ColumnType::Currency],
            column_x_spans: None,
            title: None,
        },
    );
    eu_group.rows = vec![vec!["05.12.2026".into(), "-1.234,56".into()]];
    result.groups = vec![eu_group];

    let exported = result.export_csvs(dir.path().join("inherited"), None)?;
    let written = fs::read_to_string(&exported.csv_files[0])?;
    assert_eq!(written, "Fecha;Importe\n05.12.2026;-1234.56\n");

    let zip_path = result.export_zip(dir.path().join("inherited.zip"), None)?;
    let mut archive = ZipArchive::new(Cursor::new(fs::read(zip_path)?)).unwrap();
    let mut zip_csv = String::new();
    archive
        .by_name("bank_table_01.csv")
        .unwrap()
        .read_to_string(&mut zip_csv)?;
    assert_eq!(zip_csv, written);

    // Empty path parent edge case for write_group_csv
    let _cwd = CwdGuard::enter(dir.path())?;
    write_group_csv(
        &group,
        Path::new("rel_out.csv"),
        &CsvExportOptions::default(),
    )?;
    assert!(dir.path().join("rel_out.csv").is_file());

    Ok(())
}

#[test]
fn compute_result_quality_counts_dropped_empty_rows_without_ocr_grid_counts() {
    let mut raw_without_grid = ExtractedTable::new(1, 1, vec![vec!["A".into(), "B".into()]]);
    raw_without_grid.detected_grid_cells = None;
    raw_without_grid.ocr_populated_cells = None;
    raw_without_grid.dropped_empty_rows = 3;

    let mut raw_partial_grid = ExtractedTable::new(2, 1, vec![vec!["C".into(), "D".into()]]);
    raw_partial_grid.detected_grid_cells = Some(4);
    raw_partial_grid.ocr_populated_cells = None;
    raw_partial_grid.dropped_empty_rows = 2;

    let result = ExtractionResult {
        raw_tables: vec![raw_without_grid, raw_partial_grid],
        ..Default::default()
    };

    let (quality, reconciliation) = compute_result_quality(&result);
    assert_eq!(quality.detected_grid_cells, None);
    assert_eq!(quality.ocr_populated_cells, None);
    assert_eq!(quality.ocr_fill_ratio, None);
    assert_eq!(quality.dropped_empty_rows, 5);
    assert_eq!(reconciliation.dropped_empty_rows, 5);
}

#[test]
fn render_group_csv_text_handles_ragged_rows() -> Result<()> {
    let mut group = TableGroup::new(
        1,
        "table_01_ragged",
        TableSchema {
            has_header: true,
            headers: vec!["A".into(), "B".into(), "C".into()],
            normalized_headers: vec!["a".into(), "b".into(), "c".into()],
            num_columns: 3,
            column_types: vec![ColumnType::Text; 3],
            column_x_spans: None,
            title: None,
        },
    );
    group.rows = vec![
        vec!["only_one".into()],
        vec!["one".into(), "two".into(), "three".into(), "extra".into()],
    ];

    let rendered = render_group_csv_text(&group, &CsvExportOptions::default())?;
    assert_eq!(rendered, "A,B,C\nonly_one\none,two,three,extra\n");
    Ok(())
}

#[test]
fn normalize_european_number_keeps_percent_and_currency_mutually_exclusive() {
    assert_eq!(normalize_european_number("1.234,56 %"), "1234.56 %");
    assert_eq!(normalize_european_number("1.234,56 EUR"), "1234.56 EUR");
    assert_eq!(
        normalize_european_number("1.234,56 % EUR"),
        "1.234,56 % EUR"
    );
    assert_eq!(normalize_european_number("50,00%€"), "50,00%€");
}

#[test]
fn ocr_lang_uncertain_omitted_when_false_and_serialized_when_true() {
    let mut res = ExtractionResult {
        detected_ocr_lang: Some("en".to_owned()),
        ocr_lang_uncertain: false,
        ..Default::default()
    };

    let dict_clean = res.to_dict();
    assert!(
        dict_clean.get("ocr_lang_uncertain").is_none(),
        "clean result must omit ocr_lang_uncertain: {dict_clean}"
    );
    let manifest_clean = serde_json::to_value(build_manifest(&res, None)).unwrap();
    assert!(
        manifest_clean.get("ocr_lang_uncertain").is_none(),
        "clean manifest must omit ocr_lang_uncertain: {manifest_clean}"
    );

    res.ocr_lang_uncertain = true;
    let dict_unc = res.to_dict();
    assert_eq!(
        dict_unc.get("ocr_lang_uncertain"),
        Some(&serde_json::json!(true))
    );
    let manifest_unc = serde_json::to_value(build_manifest(&res, None)).unwrap();
    assert_eq!(
        manifest_unc.get("ocr_lang_uncertain"),
        Some(&serde_json::json!(true))
    );
}

#[test]
fn exporter_validation_degenerate_stem_and_utf8_byte_cap() -> Result<()> {
    use pdf_table_extractor::exporter::safe_export_stem;

    let dir = tempfile::tempdir()?;
    let group = sample_group(true, None);
    let result = ExtractionResult {
        source_pdf: dir.path().join("doc.pdf"),
        backend: "opencv".to_owned(),
        resolved_device: DeviceMode::Cpu,
        execution_provider: "CPUExecutionProvider".to_owned(),
        total_pages: 1,
        processed_pages: vec![1],
        groups: vec![group.clone()],
        ..Default::default()
    };

    // Invalid delimiters rejected across every export entry point.
    for bad_delim in [':', '\n', ' '] {
        let opts = CsvExportOptions {
            delimiter: bad_delim,
            ..Default::default()
        };
        assert!(render_group_csv_text(&group, &opts).is_err());
        assert!(write_group_csv(&group, &dir.path().join("bad.csv"), &opts).is_err());
        let ropts = ResultExportOptions {
            delimiter: bad_delim,
            ..Default::default()
        };
        assert!(export_result(&result, &dir.path().join("out"), &ropts).is_err());
        assert!(export_result_zip_bytes(&result, &ropts).is_err());
    }

    // Degenerate stems fall back cleanly to "output" (or fallback stem for whitespace-only).
    for (raw_stem, expected) in [
        ("..", "output"),
        (".", "output"),
        ("...", "output"),
        ("///", "output"),
        ("..\\..", "output"),
        ("   ", "fallback"),
    ] {
        assert_eq!(
            safe_export_stem(Some(raw_stem), Path::new("fallback.pdf")),
            expected,
            "raw_stem={raw_stem:?}"
        );
    }
    assert_eq!(safe_export_stem(None, Path::new("...")), "output");

    // Multi-byte UTF-8 stems are capped cleanly at <= 150 bytes without corrupting code points.
    let long_stems = [
        "a".repeat(300),
        "א".repeat(200),
        "日".repeat(100),
        format!("a{}", "日".repeat(100)),
        "𐌀".repeat(80),
    ];
    for (idx, long_stem) in long_stems.iter().enumerate() {
        let safe = safe_export_stem(Some(long_stem), Path::new("doc.pdf"));
        assert!(!safe.is_empty() && safe.len() <= 150);
        let ropts = ResultExportOptions {
            stem_override: Some(long_stem.clone()),
            ..Default::default()
        };
        let exported = export_result(&result, &dir.path().join(format!("utf8_{idx}")), &ropts)?;
        for csv_path in &exported.csv_files {
            assert!(csv_path.file_name().unwrap().to_str().unwrap().len() <= 255);
            assert!(csv_path.is_file());
        }
        let mp = exported.manifest_path.as_ref().unwrap();
        assert!(mp.file_name().unwrap().to_str().unwrap().len() <= 255);
        assert!(mp.is_file());
    }
    Ok(())
}

#[test]
fn formula_guard_blocks_unicode_whitespace_controls_and_bom() {
    let bypass_payloads = [
        "\u{00a0}=1+1",
        " \u{00a0}=1+1",
        "\u{202f}=cmd|a!b",
        "\u{2009}+1+1",
        "\u{3000}@SUM(A1)",
        "\x0b=1+1",
        "\x0c=1+1",
        "\u{feff}=1+1",
        "\u{feff} \u{00a0}=1+1",
        " \u{feff} =HYPERLINK()",
    ];
    for payload in bypass_payloads {
        let expected = format!("'{payload}");
        assert_eq!(
            sanitize_csv_cell(payload, FormulaGuardMode::Strict),
            expected
        );
        assert_eq!(
            sanitize_csv_cell(payload, FormulaGuardMode::NonNumeric),
            expected
        );
    }

    // NonNumeric exemption applies strictly to ASCII leading '+', '-', or ' ' signed numbers.
    let non_ascii_signed = [
        "\u{00a0}-123.45",
        " \u{00a0}-123.45",
        "\u{202f}+42%",
        "\u{feff}-123.45",
        "\x0b-42",
        "\x0c+10",
        " \t-42",
        "\n-42",
        "\x1c=CMD()",
        "\x1f-42",
    ];
    for payload in non_ascii_signed {
        let expected = format!("'{payload}");
        assert_eq!(
            sanitize_csv_cell(payload, FormulaGuardMode::NonNumeric),
            expected
        );
        assert_eq!(
            sanitize_csv_cell(payload, FormulaGuardMode::Strict),
            expected
        );
    }

    assert_eq!(
        sanitize_csv_cell("-123.45", FormulaGuardMode::NonNumeric),
        "-123.45"
    );
    assert_eq!(
        sanitize_csv_cell("  -123.45", FormulaGuardMode::NonNumeric),
        "  -123.45"
    );
    assert_eq!(
        sanitize_csv_cell("+42%", FormulaGuardMode::NonNumeric),
        "+42%"
    );
    assert_eq!(
        sanitize_csv_cell("\u{00a0}hello", FormulaGuardMode::Strict),
        "\u{00a0}hello"
    );
    assert_eq!(
        sanitize_csv_cell("\u{feff}hello", FormulaGuardMode::Strict),
        "\u{feff}hello"
    );
}

#[test]
fn export_sanitizes_group_slug_prevents_traversal_and_zip_slip() -> Result<()> {
    use pdf_table_extractor::exporter::safe_export_stem;

    let dir = tempfile::tempdir()?;
    let schema = TableSchema {
        has_header: true,
        headers: vec!["A".into(), "B".into()],
        normalized_headers: vec!["a".into(), "b".into()],
        num_columns: 2,
        column_types: vec![ColumnType::Text, ColumnType::Text],
        column_x_spans: None,
        title: None,
    };
    let mut g1 = TableGroup::new(1, "/../../escaped", schema.clone());
    g1.rows = vec![vec!["1".into(), "2".into()]];
    let mut g2 = TableGroup::new(2, "..\\..\\escaped", schema.clone());
    g2.rows = vec![vec!["3".into(), "4".into()]];
    let mut g3 = TableGroup::new(3, "..", schema);
    g3.rows = vec![vec!["5".into(), "6".into()]];

    let result = ExtractionResult {
        source_pdf: dir.path().join("doc.pdf"),
        backend: "opencv".to_owned(),
        resolved_device: DeviceMode::Cpu,
        execution_provider: "CPUExecutionProvider".to_owned(),
        total_pages: 1,
        processed_pages: vec![1],
        groups: vec![g1, g2, g3],
        ..Default::default()
    };

    assert_eq!(
        safe_export_stem(Some("..\\..\\evil.onnx"), Path::new("doc.pdf")),
        "evil.onnx"
    );

    let out_dir = dir.path().join("nested").join("out");
    let ropts = ResultExportOptions {
        stem_override: Some("..\\..\\doc".to_owned()),
        ..Default::default()
    };
    let exported = export_result(&result, &out_dir, &ropts)?;
    let canon_out = out_dir.canonicalize()?;
    assert_eq!(exported.csv_files.len(), 3);
    let unique_lower: BTreeSet<String> = exported
        .csv_files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_lowercase())
        .collect();
    assert_eq!(unique_lower.len(), 3);
    for csv_path in &exported.csv_files {
        assert!(csv_path.canonicalize()?.starts_with(&canon_out));
        assert_eq!(csv_path.parent(), Some(out_dir.as_path()));
        assert!(csv_path.is_file());
    }
    assert!(!dir.path().join("escaped.csv").exists());
    assert!(!dir.path().join("nested").join("escaped.csv").exists());

    // ZIP entries must all be flat leaf names with no path separators or '..' components.
    let zip_bytes = export_result_zip_bytes(&result, &ropts)?;
    let mut archive = ZipArchive::new(Cursor::new(zip_bytes)).unwrap();
    assert_eq!(archive.len(), 4);
    let mut names = BTreeSet::new();
    for i in 0..archive.len() {
        let name = archive.by_index(i).unwrap().name().unwrap().into_owned();
        assert!(!name.contains('/'), "zip member had '/': {name}");
        assert!(!name.contains('\\'), "zip member had '\\': {name}");
        assert!(!name.contains(".."), "zip member had '..': {name}");
        names.insert(name);
    }
    assert_eq!(names.len(), 4);
    Ok(())
}

#[cfg(unix)]
#[test]
fn writers_refuse_symlink_targets() -> Result<()> {
    use std::os::unix::fs::symlink;

    use image::{Rgb, RgbImage};
    use pdf_table_extractor::debug_viz::save_debug_overlays;
    use pdf_table_extractor::models::DebugImageFormat;

    let dir = tempfile::tempdir()?;
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, "DO_NOT_OVERWRITE")?;

    let group = sample_group(true, None);
    let mut group_named = group.clone();
    group_named.slug = "table_01".to_owned();
    let result = ExtractionResult {
        source_pdf: dir.path().join("doc.pdf"),
        backend: "opencv".to_owned(),
        resolved_device: DeviceMode::Cpu,
        execution_provider: "CPUExecutionProvider".to_owned(),
        total_pages: 1,
        processed_pages: vec![1],
        groups: vec![group_named.clone()],
        ..Default::default()
    };

    // 1. Direct CSV symlink target
    let csv_link = dir.path().join("evil.csv");
    symlink(&victim, &csv_link)?;
    let err = write_group_csv(&group_named, &csv_link, &CsvExportOptions::default()).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
    assert_eq!(fs::read_to_string(&victim)?, "DO_NOT_OVERWRITE");

    // 2. Pre-planted CSV symlink inside output_dir
    let out_csv_dir = dir.path().join("out_csv");
    fs::create_dir_all(&out_csv_dir)?;
    symlink(&victim, out_csv_dir.join("doc_table_01.csv"))?;
    let err = export_result(&result, &out_csv_dir, &ResultExportOptions::default()).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
    assert_eq!(fs::read_to_string(&victim)?, "DO_NOT_OVERWRITE");

    // 3. Pre-planted manifest symlink inside output_dir
    let out_man_dir = dir.path().join("out_man");
    fs::create_dir_all(&out_man_dir)?;
    symlink(&victim, out_man_dir.join("doc_manifest.json"))?;
    let err = export_result(&result, &out_man_dir, &ResultExportOptions::default()).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
    assert_eq!(fs::read_to_string(&victim)?, "DO_NOT_OVERWRITE");

    // 4. Symlink ZIP target
    let zip_link = dir.path().join("evil.zip");
    symlink(&victim, &zip_link)?;
    let err = export_result_zip(&result, &zip_link, &ResultExportOptions::default()).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
    assert_eq!(fs::read_to_string(&victim)?, "DO_NOT_OVERWRITE");

    // 5. Symlink debug overlay target (save_debug_overlays)
    let dbg_dir = dir.path().join("debug");
    fs::create_dir_all(&dbg_dir)?;
    symlink(&victim, dbg_dir.join("doc_page_001_img_0.png"))?;
    let page_img = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
    let err = save_debug_overlays(
        &[(1, page_img)],
        &result,
        &dbg_dir,
        DebugImageFormat::Png,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
    assert_eq!(fs::read_to_string(&victim)?, "DO_NOT_OVERWRITE");
    Ok(())
}
