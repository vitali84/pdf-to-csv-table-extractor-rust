use std::collections::HashSet;

use pdf_table_extractor::models::{
    BoundingBox, ColumnType, ExtractedTable, ExtractionConfig, MatchReason, MergeMode, TableSchema,
};
use pdf_table_extractor::schema::{
    IncrementalTableGrouper, classify_cell, column_x_iou, detect_header, flatten_stacked_headers,
    group_tables, headers_match, infer_column_types, make_table_slug, normalize_header_text,
    normalize_table_grid, relative_column_x_iou, score_header, strip_title_banner_rows,
};

fn rows(data: &[&[&str]]) -> Vec<Vec<String>> {
    data.iter()
        .map(|r| r.iter().map(|s| (*s).to_owned()).collect())
        .collect()
}

fn norm_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| normalize_header_text(s)).collect()
}

fn make_table(
    page: usize,
    idx: usize,
    data: &[&[&str]],
    spans: Option<&[(f32, f32)]>,
    merges: Option<&[(usize, usize, usize)]>,
) -> ExtractedTable {
    let mut t = ExtractedTable::new(page, idx, rows(data));
    t.column_x_spans = spans.map(|s| s.to_vec());
    t.horizontal_merges = merges.map(|m| m.to_vec());
    t
}

#[test]
fn classify_cell_handles_dates_currencies_numbers_and_text() {
    assert_eq!(classify_cell(""), ColumnType::Empty);
    assert_eq!(classify_cell("   \u{00a0}  "), ColumnType::Empty);

    // Dates
    assert_eq!(classify_cell("2026-01-15"), ColumnType::Date);
    assert_eq!(classify_cell("01/15/2026"), ColumnType::Date);
    assert_eq!(classify_cell("Jan 15, 2026"), ColumnType::Date);
    assert_eq!(classify_cell("5 Jan 2026"), ColumnType::Date);
    assert_eq!(classify_cell("Sept. 9, 2026"), ColumnType::Date);
    assert_eq!(classify_cell("10/11/13"), ColumnType::Date);

    // Currencies (global symbols, negative, parens, European & Polish spacing)
    assert_eq!(classify_cell("$1,234.50"), ColumnType::Currency);
    assert_eq!(classify_cell("-€45.00"), ColumnType::Currency);
    assert_eq!(classify_cell("($45.00)"), ColumnType::Currency);
    assert_eq!(classify_cell("149,50 €"), ColumnType::Currency);
    assert_eq!(classify_cell("€1.234,56"), ColumnType::Currency);
    assert_eq!(classify_cell("$-45.00"), ColumnType::Currency);
    assert_eq!(classify_cell("1 200,00 zł"), ColumnType::Currency);
    assert_eq!(classify_cell("CHF 1'234.50"), ColumnType::Currency);
    assert_eq!(classify_cell("ש\"ח 100"), ColumnType::Currency);
    assert_eq!(classify_cell("100 руб."), ColumnType::Currency);

    // Numeric (plain, grouped, EU, Indian, percentage, scientific, hash)
    assert_eq!(classify_cell("44433"), ColumnType::Numeric);
    assert_eq!(classify_cell("98.5%"), ColumnType::Numeric);
    assert_eq!(classify_cell("1.234,56"), ColumnType::Numeric);
    assert_eq!(classify_cell("12,5%"), ColumnType::Numeric);
    assert_eq!(classify_cell("1,23,456.78"), ColumnType::Numeric);
    assert_eq!(classify_cell("1.5e-3"), ColumnType::Numeric);
    assert_eq!(classify_cell("#12"), ColumnType::Numeric);
    assert_eq!(classify_cell("1\u{202f}234,56"), ColumnType::Numeric);

    // Text (plain words, malformed multi-sign or unmatched double prefix, overlong > 128)
    assert_eq!(classify_cell("Coffee Shop"), ColumnType::Text);
    assert_eq!(classify_cell("(-100)"), ColumnType::Text);
    assert_eq!(classify_cell("1+2+3"), ColumnType::Text);
    assert_eq!(classify_cell(&"a".repeat(129)), ColumnType::Text);
}

#[test]
fn normalize_header_text_is_unicode_and_nfkc_safe() {
    assert_eq!(normalize_header_text("  Total_Amount ($) "), "total amount");
    assert_eq!(normalize_header_text("ﬁle\u{00a0}Ｎａｍｅ"), "file name");
    assert_eq!(normalize_header_text("Straße"), "strasse");
    assert_eq!(normalize_header_text("GROẞE"), "grosse");
    assert_eq!(normalize_header_text("Сумма, ₽"), "сумма");
    assert_eq!(normalize_header_text("מחיר (ש\"ח)"), "מחיר ש ח");
    assert_eq!(normalize_header_text("合計 (円)"), "合計 円");
}

#[test]
fn infer_column_types_resolves_dominant_currency_and_mixed() {
    let data = rows(&[
        &["2026-01-01", "Coffee", "$4.50", "10", "alpha", ""],
        &["2026-01-02", "Lunch", "12.00", "20", "2026-01-02", ""],
        &["2026-01-03", "Tea", "$3.25", "30", "30", ""],
    ]);
    let types = infer_column_types(&data, 6);
    assert_eq!(
        types,
        vec![
            ColumnType::Date,
            ColumnType::Text,
            ColumnType::Currency, // 2 currency + 1 numeric -> Currency
            ColumnType::Numeric,
            ColumnType::Mixed, // 1 text + 1 date + 1 numeric -> Mixed
            ColumnType::Empty,
        ]
    );
    assert_eq!(infer_column_types(&[], 0), Vec::<ColumnType>::new());
}

#[test]
fn detect_and_score_header_cases() {
    // Clear header row with type contrast
    assert!(detect_header(&rows(&[
        &["Date", "Description", "Amount"],
        &["2026-01-01", "Coffee", "$4.50"],
        &["2026-01-02", "Lunch", "$12.00"],
    ])));

    // Headerless data-only table
    assert!(!detect_header(&rows(&[
        &["BlaBla", "laborum", "cupidatat", "44433"],
        &["consequat", "ex", "1321232123", "5656656"],
        &["aliqua", "reprehenderit", "non", "officia"],
    ])));

    // Headerless continuation rows
    assert!(!detect_header(&rows(&[
        &["2026-01-06", "Pharmacy", "$12.75"],
        &["2026-01-07", "Bakery", "$8.40"],
    ])));

    // Financial table with 4-digit year headers
    assert!(detect_header(&rows(&[
        &["Metric", "2024", "2025"],
        &["Revenue", "$1,200,000", "$1,450,000"],
        &["Profit", "$240,000", "$310,000"],
    ])));

    // All-text table with recognizable header keywords
    assert!(detect_header(&rows(&[
        &["Product Name", "Category", "Region"],
        &["Widget A", "hardware", "north"],
        &["Widget B", "software", "south"],
    ])));

    // Wide table with repeated sub-column labels (e.g., FBI NICS Handgun / *Other)
    assert!(detect_header(&rows(&[
        &[
            "State / Territory",
            "Handgun",
            "*Other",
            "Handgun",
            "*Other",
            "Totals"
        ],
        &["Alabama", "23,022", "859", "2,179", "11", "71,137"],
        &["Alaska", "3,062", "191", "100", "0", "7,095"],
    ])));

    // Long sentence penalty rejects prose rows
    let assessment = score_header(&rows(&[
        &[
            "This is a long narrative sentence explaining the table.",
            "This is another full explanatory sentence in row zero.",
        ],
        &["Alpha", "Beta"],
    ]));
    assert!(!assessment.is_header);
    assert!(assessment.score < 3);

    // Title-case header over lowercase all-text body without keywords
    let titled = score_header(&rows(&[
        &["First Label", "Second Label", "Third Label"],
        &["alpha item", "beta item", "gamma item"],
        &["delta item", "epsilon item", "zeta item"],
    ]));
    assert!(titled.is_header);
}

#[test]
fn headers_match_handles_ocr_typos_token_sort_and_short_circuits() {
    let h1 = norm_vec(&["Date", "Description", "Amount"]);
    let h_typo = norm_vec(&["Date", "Descriptlon", "Am0unt"]);
    let h_diff = norm_vec(&["Date", "Merchant", "Balance"]);

    assert!(headers_match(&h1, &h_typo, 0.85, 0.65));
    assert!(!headers_match(&h1, &h_diff, 0.85, 0.65));

    // Reordered words match via token_sort_ratio
    let h_swap_a = norm_vec(&["Total Amount", "Order Date"]);
    let h_swap_b = norm_vec(&["Amount Total", "Date Order"]);
    assert!(headers_match(&h_swap_a, &h_swap_b, 0.99, 0.99));

    // Short-circuit boundary checks for fuzzy header comparison
    assert!(!headers_match(
        &["date", "item", "amount", "notes"],
        &["date", "item", "amount", "completely_different_header"],
        0.80,
        0.55,
    ));
    assert!(headers_match(
        &["date", "item", "amount"],
        &["date", "itern", "am0unt"],
        0.75,
        0.55,
    ));

    // Mismatched lengths or empty header slices
    assert!(!headers_match(&["a"], &["a", "b"], 0.85, 0.65));
    assert!(!headers_match::<&str, &str>(&[], &[], 0.85, 0.65));
    assert!(headers_match(&["", "amount"], &["", "amount"], 0.85, 0.65));
    assert!(!headers_match(
        &["", "amount"],
        &["x", "amount"],
        0.85,
        0.65
    ));
}

#[test]
fn column_x_iou_and_relative_iou_measure_alignment() {
    let a = [(0.1_f32, 0.3), (0.3, 0.7), (0.7, 0.9)];
    let b = [(0.11_f32, 0.31), (0.31, 0.69), (0.70, 0.89)];
    let c = [(0.1_f32, 0.5), (0.5, 0.6), (0.6, 0.9)];
    assert!(column_x_iou(&a, &b) > 0.85);
    assert!(column_x_iou(&a, &c) < 0.6);
    assert_eq!(column_x_iou(&a, &a[..2]), 0.0);
    assert_eq!(column_x_iou(&[], &[]), 0.0);

    let odd_spans = [(0.14_f32, 0.38), (0.38, 0.72), (0.72, 0.94)];
    let even_spans = [(0.05_f32, 0.29), (0.29, 0.63), (0.63, 0.85)];
    assert!(relative_column_x_iou(&odd_spans, &even_spans) > 0.99);

    // Total width mismatch > 15% rejected
    let narrow_spans = [(0.10_f32, 0.25), (0.25, 0.45), (0.45, 0.60)];
    assert_eq!(relative_column_x_iou(&odd_spans, &narrow_spans), 0.0);
}

#[test]
fn group_tables_interleaved_schemas_and_continuations() {
    let tx_spans = [(0.1_f32, 0.3), (0.3, 0.7), (0.7, 0.9)];
    let sum_spans = [(0.1_f32, 0.5), (0.5, 0.8)];

    let mut t1 = make_table(
        1,
        1,
        &[
            &["Date", "Description", "Amount"],
            &["2026-01-01", "Coffee", "$4.50"],
        ],
        Some(&tx_spans),
        None,
    );
    t1.bbox = Some(BoundingBox::new(0.1, 0.1, 0.9, 0.3));

    let mut t2 = make_table(
        1,
        2,
        &[&["Metric", "Total"], &["Subtotal", "$4.50"]],
        Some(&sum_spans),
        None,
    );
    t2.bbox = Some(BoundingBox::new(0.1, 0.5, 0.8, 0.7));

    let p2_spans = [(0.1_f32, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 0.91)];
    let mut t3 = make_table(
        2,
        1,
        &[
            &["Date", "Descriptlon", "Amount", ""],
            &["2026-01-02", "Bookstore", "$24.00", ""],
        ],
        Some(&p2_spans),
        None,
    );
    t3.bbox = Some(BoundingBox::new(0.1, 0.1, 0.9, 0.3));

    let mut t4 = make_table(
        3,
        1,
        &[
            &["2026-01-03", "Pharmacy", "$12.75"],
            &["2026-01-04", "Bakery", "$8.40"],
        ],
        Some(&tx_spans),
        None,
    );
    t4.bbox = Some(BoundingBox::new(0.1, 0.1, 0.9, 0.3));

    let mut t5 = make_table(
        3,
        2,
        &[&["Metric", "Total"], &["Grand Total", "$49.65"]],
        Some(&sum_spans),
        None,
    );
    t5.bbox = Some(BoundingBox::new(0.1, 0.5, 0.8, 0.7));

    let cfg = ExtractionConfig {
        merge: MergeMode::Schema,
        ..Default::default()
    };
    let (groups, mapping) = group_tables(&[t1, t2, t3, t4, t5], &cfg);
    assert_eq!(groups.len(), 2);

    let tx_group = &groups[0];
    let sum_group = &groups[1];
    assert!(tx_group.schema.has_header);
    assert_eq!(
        tx_group.schema.headers,
        vec!["Date", "Description", "Amount"]
    );
    assert_eq!(tx_group.rows.len(), 4);
    assert_eq!(tx_group.page_numbers(), vec![1, 2, 3]);
    let reasons: Vec<MatchReason> = tx_group.sources.iter().map(|s| s.matched_as).collect();
    assert_eq!(
        reasons,
        vec![
            MatchReason::Initial,
            MatchReason::HeaderMatch,
            MatchReason::Continuation,
        ]
    );

    assert!(sum_group.schema.has_header);
    assert_eq!(sum_group.schema.headers, vec!["Metric", "Total"]);
    assert_eq!(sum_group.rows.len(), 2);
    assert_eq!(sum_group.page_numbers(), vec![1, 3]);
    assert_eq!(mapping.get(&(3, 0, 1)), Some(&tx_group.group_id));
    assert_eq!(mapping.get(&(3, 0, 2)), Some(&sum_group.group_id));
}

#[test]
fn group_tables_none_and_all_modes_and_padding() {
    let t1 = make_table(1, 1, &[&["A", "B"], &["1", "2"]], None, None);
    let t2 = make_table(2, 1, &[&["A", "B"], &["3", "4"]], None, None);

    let (groups_none, _) = group_tables(
        &[t1.clone(), t2.clone()],
        &ExtractionConfig {
            merge: MergeMode::None,
            ..Default::default()
        },
    );
    assert_eq!(groups_none.len(), 2);

    let (groups_all, _) = group_tables(
        &[t1, t2],
        &ExtractionConfig {
            merge: MergeMode::All,
            ..Default::default()
        },
    );
    assert_eq!(groups_all.len(), 1);
    assert_eq!(groups_all[0].rows.len(), 2);

    // merge=all pads narrower tables and clears column_x_spans when widened
    let narrow = make_table(
        1,
        1,
        &[&["A", "B"], &["1", "2"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    let wide = make_table(
        2,
        1,
        &[&["A", "B", "C"], &["3", "4", "5"]],
        Some(&[(0.1, 0.4), (0.4, 0.7), (0.7, 0.9)]),
        None,
    );
    let (padded_all, _) = group_tables(
        &[narrow, wide],
        &ExtractionConfig {
            merge: MergeMode::All,
            ..Default::default()
        },
    );
    assert_eq!(padded_all.len(), 1);
    assert_eq!(padded_all[0].schema.num_columns, 3);
    assert_eq!(padded_all[0].schema.column_x_spans, None);
    assert_eq!(padded_all[0].rows.last().unwrap(), &vec!["3", "4", "5"]);

    let wide_first = make_table(1, 1, &[&["A", "B", "C"], &["1", "2", "3"]], None, None);
    let narrow_second = make_table(2, 1, &[&["X", "Y"]], None, None);
    let (padded_tail, _) = group_tables(
        &[wide_first, narrow_second],
        &ExtractionConfig {
            merge: MergeMode::All,
            ..Default::default()
        },
    );
    assert_eq!(padded_tail[0].rows.last().unwrap(), &vec!["X", "Y", ""]);
}

#[test]
fn banner_title_stripping_and_stacked_header_flattening() {
    let raw_banner = rows(&[
        &["DISEASE OUTBREAKS REPORTED LATE", "", "", ""],
        &["District", "Disease", "Cases", "Deaths"],
        &["Madhubani", "Diarrhoea", "69", "0"],
        &["Katihar", "Diarrhoea", "13", "3"],
    ]);
    let (stripped, new_merges, title) = strip_title_banner_rows(&raw_banner, &[(0, 0, 4)], None);
    assert_eq!(title.as_deref(), Some("DISEASE OUTBREAKS REPORTED LATE"));
    assert_eq!(stripped.len(), 3);
    assert!(new_merges.is_empty());

    let banner_tbl = make_table(
        1,
        1,
        &[
            &["DISEASE OUTBREAKS REPORTED LATE", "", "", ""],
            &["District", "Disease", "Cases", "Deaths"],
            &["Madhubani", "Diarrhoea", "69", "0"],
            &["Katihar", "Diarrhoea", "13", "3"],
        ],
        None,
        Some(&[(0, 0, 4)]),
    );
    let (groups, _) = group_tables(&[banner_tbl], &ExtractionConfig::default());
    assert_eq!(groups.len(), 1);
    assert_eq!(
        groups[0].schema.title.as_deref(),
        Some("DISEASE OUTBREAKS REPORTED LATE")
    );
    assert!(groups[0].schema.has_header);
    assert_eq!(
        groups[0].schema.headers,
        vec!["District", "Disease", "Cases", "Deaths"]
    );
    assert_eq!(groups[0].rows.len(), 2);

    // Direct flatten_stacked_headers + group_tables check
    let stacked_rows = rows(&[
        &["Cycle", "Distance", "Percent Fuel Savings", "", ""],
        &[
            "Name",
            "(mi)",
            "Improved Speed",
            "Decreased Accel",
            "Eliminate Stops",
        ],
        &["2012_2", "1.3", "5.9%", "9.5%", "29.2%"],
        &["2145_1", "11.2", "2.4%", "0.1%", "9.5%"],
    ]);
    let (flat_rows, flattened) = flatten_stacked_headers(&stacked_rows, &[(0, 2, 5)]);
    assert!(flattened);
    assert_eq!(flat_rows.len(), 3);
    assert_eq!(
        flat_rows[0],
        vec![
            "Cycle Name",
            "Distance (mi)",
            "Percent Fuel Savings - Improved Speed",
            "Percent Fuel Savings - Decreased Accel",
            "Percent Fuel Savings - Eliminate Stops",
        ]
    );

    let stacked_tbl = make_table(
        1,
        1,
        &[
            &["Cycle", "Distance", "Percent Fuel Savings", "", ""],
            &[
                "Name",
                "(mi)",
                "Improved Speed",
                "Decreased Accel",
                "Eliminate Stops",
            ],
            &["2012_2", "1.3", "5.9%", "9.5%", "29.2%"],
            &["2145_1", "11.2", "2.4%", "0.1%", "9.5%"],
        ],
        None,
        Some(&[(0, 2, 5)]),
    );
    let (s_groups, _) = group_tables(&[stacked_tbl], &ExtractionConfig::default());
    assert_eq!(s_groups.len(), 1);
    assert!(s_groups[0].schema.has_header);
    assert_eq!(s_groups[0].schema.headers, flat_rows[0]);
    assert_eq!(s_groups[0].rows.len(), 2);
}

#[test]
fn slug_collisions_empty_tables_and_non_adjacent_continuation_rejection() {
    let t_empty = make_table(1, 1, &[&[" ", ""]], None, None);
    let t_p1 = make_table(
        1,
        2,
        &[&["2026-01-01", "$10.00"], &["2026-01-02", "$20.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    // Page 4 is > 1 page away from Page 1 -> must not merge as headerless continuation.
    let t_p4 = make_table(
        4,
        1,
        &[&["2026-02-01", "$30.00"], &["2026-02-02", "$40.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    let (groups, _) = group_tables(&[t_empty, t_p1, t_p4], &ExtractionConfig::default());
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].slug, "table_01_2cols");
    assert_eq!(groups[1].slug, "table_02_2cols");

    let mut used = HashSet::new();
    let s1 = make_table_slug(1, &groups[0].schema, &mut used);
    let s2 = make_table_slug(1, &groups[0].schema, &mut used);
    assert_ne!(s1, s2);
    assert!(s2.ends_with("_2"));

    let long_schema = TableSchema {
        has_header: true,
        headers: vec![
            "very_long_first_header_name".into(),
            "very_long_second_header_name".into(),
            "very_long_third_header_name".into(),
            "fourth_ignored".into(),
        ],
        normalized_headers: vec![],
        num_columns: 4,
        column_types: vec![ColumnType::Text; 4],
        column_x_spans: None,
        title: None,
    };
    let s_long = make_table_slug(3, &long_schema, &mut used);
    assert!(s_long.len() <= 56);
    assert!(!s_long.ends_with('_'));
    assert!(!s_long.contains("fourth"));
}

#[test]
fn continuation_rejection_by_gap_geometry_and_column_types() {
    let spans = [(0.05_f32, 0.30), (0.30, 0.65), (0.65, 0.95)];
    let base = make_table(
        1,
        1,
        &[&["Date", "Item", "Amount"], &["2026-01-01", "Pen", "$2.00"]],
        Some(&spans),
        None,
    );
    let far_page = make_table(
        4,
        1,
        &[&["2026-01-09", "Notebook", "$5.00"]],
        Some(&spans),
        None,
    );
    let shifted = make_table(
        2,
        1,
        &[&["2026-01-02", "Paper", "$3.00"]],
        Some(&[(0.05, 0.10), (0.10, 0.20), (0.20, 0.95)]),
        None,
    );
    let (groups, _) = group_tables(&[base, shifted, far_page], &ExtractionConfig::default());
    assert_eq!(groups.len(), 3);

    // Incompatible column types reject adjacent continuation even with identical x-spans
    let two_spans = [(0.1_f32, 0.5), (0.5, 0.9)];
    let date_pair = make_table(
        1,
        1,
        &[&["2026-01-01", "2026-01-02"], &["2026-01-03", "2026-01-04"]],
        Some(&two_spans),
        None,
    );
    let money_pair = make_table(
        2,
        1,
        &[&["$10.00", "42"], &["$20.00", "43"]],
        Some(&two_spans),
        None,
    );
    let (incompat, _) = group_tables(&[date_pair, money_pair], &ExtractionConfig::default());
    assert_eq!(incompat.len(), 2);

    // Numeric + text is compatible with currency + text
    let num_text = make_table(
        1,
        1,
        &[&["10", "Widget"], &["20", "Gadget"]],
        Some(&two_spans),
        None,
    );
    let curr_text = make_table(2, 1, &[&["$30.00", "Bolt"]], Some(&two_spans), None);
    let (compat, _) = group_tables(&[num_text, curr_text], &ExtractionConfig::default());
    assert_eq!(compat.len(), 1);
    assert_eq!(compat[0].rows.len(), 3);
}

#[test]
fn intermittent_repeated_and_headerless_continuations() {
    let spans = [(0.08_f32, 0.28), (0.28, 0.72), (0.72, 0.92)];
    let tables = vec![
        make_table(
            1,
            1,
            &[
                &["Date", "Description", "Amount"],
                &["2026-01-01", "Coffee", "$4.50"],
                &["2026-01-02", "Lunch", "$14.00"],
            ],
            Some(&spans),
            None,
        ),
        make_table(
            2,
            1,
            &[
                &["2026-01-03", "Bookstore", "$22.00"],
                &["2026-01-04", "Taxi", "$18.50"],
            ],
            Some(&spans),
            None,
        ),
        make_table(
            3,
            1,
            &[
                &["Date", "Descriptlon", "Amount"],
                &["2026-01-05", "Hardware", "$35.00"],
            ],
            Some(&spans),
            None,
        ),
        make_table(
            4,
            1,
            &[&["2026-01-06", "Parking", "$9.00"]],
            Some(&spans),
            None,
        ),
    ];

    let (groups, _) = group_tables(
        &tables,
        &ExtractionConfig {
            merge: MergeMode::Schema,
            deduplicate_headers: true,
            ..Default::default()
        },
    );
    assert_eq!(groups.len(), 1);
    let g = &groups[0];
    assert_eq!(g.schema.headers, vec!["Date", "Description", "Amount"]);
    assert_eq!(g.rows.len(), 6);
    assert_eq!(g.page_numbers(), vec![1, 2, 3, 4]);
    assert_eq!(
        g.sources.iter().map(|s| s.matched_as).collect::<Vec<_>>(),
        vec![
            MatchReason::Initial,
            MatchReason::Continuation,
            MatchReason::HeaderMatch,
            MatchReason::Continuation,
        ]
    );
    assert_eq!(
        g.sources
            .iter()
            .map(|s| s.header_deduplicated)
            .collect::<Vec<_>>(),
        vec![false, false, true, false]
    );

    let (kept_groups, _) = group_tables(
        &tables,
        &ExtractionConfig {
            merge: MergeMode::Schema,
            deduplicate_headers: false,
            ..Default::default()
        },
    );
    assert_eq!(kept_groups.len(), 1);
    assert_eq!(kept_groups[0].rows.len(), 7);
    assert_eq!(
        kept_groups[0].rows[4],
        vec!["Date", "Descriptlon", "Amount"]
    );
}

#[test]
fn all_text_borderline_continuation_duplex_shift_and_section_divider() {
    let odd_spans = [(0.14_f32, 0.38), (0.38, 0.72), (0.72, 0.94)];
    let even_spans = [(0.05_f32, 0.29), (0.29, 0.63), (0.63, 0.85)];
    let t1 = make_table(
        1,
        1,
        &[
            &["City", "Location", "Status"],
            &["Boston", "North Depot", "Active"],
            &["Seattle", "West Pier", "Active"],
        ],
        Some(&odd_spans),
        None,
    );
    let t2 = make_table(
        2,
        1,
        &[
            &["New York", "State Park", "Open"],
            &["Chicago", "Main Hub", "Closed"],
        ],
        Some(&even_spans),
        None,
    );
    let (groups, _) = group_tables(&[t1, t2], &ExtractionConfig::default());
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].schema.headers, vec!["City", "Location", "Status"]);
    assert_eq!(groups[0].rows.len(), 4);
    assert_eq!(groups[0].rows[2], vec!["New York", "State Park", "Open"]);

    // Leading 1-cell section divider row on a headerless continuation is preserved
    let spans = [(0.1_f32, 0.3), (0.3, 0.7), (0.7, 0.9)];
    let p1 = make_table(
        1,
        1,
        &[
            &["Date", "Item", "Amount"],
            &["2026-01-01", "Widget", "$10.00"],
        ],
        Some(&spans),
        None,
    );
    let p2 = make_table(
        2,
        1,
        &[
            &["WEST REGION", "", ""],
            &["2026-01-02", "Gadget", "$25.00"],
            &["2026-01-03", "Bolt", "$5.00"],
        ],
        Some(&spans),
        None,
    );
    let (sec_groups, _) = group_tables(&[p1, p2], &ExtractionConfig::default());
    assert_eq!(sec_groups.len(), 1);
    assert_eq!(sec_groups[0].rows[1], vec!["WEST REGION", "", ""]);
    assert_eq!(sec_groups[0].rows.len(), 4);
}

#[test]
fn repeated_stacked_headers_mid_table_headers_and_orphan_banners() {
    let p1 = make_table(
        1,
        1,
        &[
            &["Model", "Fuel Savings", ""],
            &["Name", "City", "Highway"],
            &["Sedan", "5.0%", "8.0%"],
            &[
                "Model Name",
                "Fuel Savings - City",
                "Fuel Savings - Highway",
            ],
            &["Coupe", "4.2%", "7.1%"],
        ],
        None,
        Some(&[(0, 1, 3)]),
    );
    let p2 = make_table(
        2,
        1,
        &[
            &["Model", "Fuel Savings", ""],
            &["Name", "City", "Highway"],
            &["Truck", "2.1%", "3.5%"],
        ],
        None,
        Some(&[(0, 1, 3)]),
    );
    let p3 = make_table(
        3,
        1,
        &[&["Model", "Fuel Savings", ""], &["Name", "City", "Highway"]],
        None,
        Some(&[(0, 1, 3)]),
    );
    let (groups, _) = group_tables(&[p1, p2, p3], &ExtractionConfig::default());
    assert_eq!(groups.len(), 1);
    assert_eq!(
        groups[0].schema.headers,
        vec![
            "Model Name",
            "Fuel Savings - City",
            "Fuel Savings - Highway",
        ]
    );
    assert_eq!(
        groups[0].rows,
        rows(&[
            &["Sedan", "5.0%", "8.0%"],
            &["Coupe", "4.2%", "7.1%"],
            &["Truck", "2.1%", "3.5%"],
        ])
    );

    // Fully headerless multipage merge
    let h1 = make_table(
        1,
        1,
        &[&["2026-01-01", "$10.00"], &["2026-01-02", "$20.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    let h2 = make_table(
        2,
        1,
        &[&["2026-01-03", "$30.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    let (h_groups, _) = group_tables(&[h1, h2], &ExtractionConfig::default());
    assert_eq!(h_groups.len(), 1);
    assert!(!h_groups[0].schema.has_header);
    assert_eq!(h_groups[0].rows.len(), 3);

    // Orphan repeated banner + header (len == 2) deduplicates cleanly (0 rows added)
    let b1 = make_table(
        1,
        1,
        &[
            &["REPORT TITLE", "", ""],
            &["Date", "Item", "Amount"],
            &["2026-01-01", "Widget", "$10.00"],
        ],
        None,
        None,
    );
    let b2 = make_table(
        2,
        1,
        &[&["REPORT TITLE", "", ""], &["Date", "Item", "Amount"]],
        None,
        None,
    );
    let (b_groups, _) = group_tables(&[b1, b2], &ExtractionConfig::default());
    assert_eq!(b_groups.len(), 1);
    assert_eq!(
        b_groups[0].rows,
        rows(&[&["2026-01-01", "Widget", "$10.00"]])
    );

    // merge=All with deduplicate_headers=false keeps repeated header row
    let m1 = make_table(1, 1, &[&["A", "B"], &["1", "2"]], None, None);
    let m2 = make_table(2, 1, &[&["A", "B"], &["3", "4"]], None, None);
    let (m_groups, _) = group_tables(
        &[m1, m2],
        &ExtractionConfig {
            merge: MergeMode::All,
            deduplicate_headers: false,
            ..Default::default()
        },
    );
    assert_eq!(m_groups.len(), 1);
    assert_eq!(
        m_groups[0].rows,
        rows(&[&["1", "2"], &["A", "B"], &["3", "4"]])
    );
}

#[test]
fn stale_merge_guard_1col_banner_guard_and_confidences_alignment() {
    // 1. After flatten_stacked_headers shrinks rows, pre-flatten merges do not re-trigger step 2
    let t1 = make_table(
        1,
        1,
        &[
            &[
                "Region North",
                "Q2 - Sales Q2 - Cost - 100",
                "Q2 - Sales Q2 - Cost - 50",
            ],
            &["Baseline", "1", "2"],
        ],
        None,
        None,
    );
    let t2 = make_table(
        2,
        1,
        &[
            &["Region", "Q2", ""],
            &["", "Sales", "Cost"],
            &["North", "100", "50"],
        ],
        None,
        Some(&[(0, 1, 3)]),
    );
    let (groups, _) = group_tables(&[t1, t2], &ExtractionConfig::default());
    assert_eq!(groups.len(), 2);
    assert_eq!(
        groups[1].schema.headers,
        vec!["Region", "Q2 - Sales", "Q2 - Cost"]
    );
    assert_eq!(groups[1].rows, rows(&[&["North", "100", "50"]]));

    // 2. 1-column table does not trigger orphan banner match and swallow row 0
    let one_col_1 = make_table(1, 1, &[&["Notes"], &["Alpha"]], None, None);
    let one_col_2 = make_table(2, 1, &[&["Intro"], &["Notes"], &["Beta"]], None, None);
    let (one_col_groups, _) = group_tables(&[one_col_1, one_col_2], &ExtractionConfig::default());
    assert!(
        one_col_groups
            .iter()
            .filter(|g| g.rows.iter().any(|r| r.contains(&"Beta".to_owned())))
            .all(|g| {
                g.rows.iter().any(|r| r[0] == "Intro") || g.schema.headers == vec!["Intro"]
            })
    );

    // 3. Cell confidences stay row-aligned through banner strip, header dedup, and continuation
    let spans = [(0.1_f32, 0.3), (0.3, 0.7), (0.7, 0.9)];
    let mut c1 = make_table(
        1,
        1,
        &[
            &["SUMMARY", "", ""],
            &["Date", "Item", "Amount"],
            &["2026-01-01", "Pen", "$2.00"],
        ],
        Some(&spans),
        Some(&[(0, 0, 3)]),
    );
    c1.cell_confidences = Some(vec![
        vec![Some(0.99), None, None],
        vec![Some(0.98), Some(0.97), Some(0.96)],
        vec![Some(0.91), Some(0.92), Some(0.93)],
    ]);
    let c2 = make_table(2, 1, &[&["2026-01-02", "Pad", "$5.00"]], Some(&spans), None);
    let (c_groups, _) = group_tables(&[c1, c2], &ExtractionConfig::default());
    assert_eq!(c_groups.len(), 1);
    assert_eq!(
        c_groups[0].cell_confidences,
        Some(vec![
            vec![Some(0.91), Some(0.92), Some(0.93)],
            vec![None, None, None],
        ])
    );
}

#[test]
fn incremental_grouper_matches_group_tables_and_respects_reading_order() {
    let spans = [(0.05_f32, 0.35), (0.35, 0.65), (0.65, 0.95)];
    let tables = vec![
        make_table(
            1,
            1,
            &[
                &["Region", "Q1", ""],
                &["", "Sales", "Cost"],
                &["North", "$100", "$60"],
            ],
            Some(&spans),
            Some(&[(0, 1, 3)]),
        ),
        make_table(
            2,
            1,
            &[
                &["South", "$200", "$110"],
                &["Region", "Q1 - Sales", "Q1 - Cost"],
                &["West", "$150", "$80"],
            ],
            Some(&spans),
            None,
        ),
        make_table(
            2,
            2,
            &[&["Code", "Status"], &["A1", "OK"]],
            Some(&[(0.1, 0.5), (0.5, 0.9)]),
            None,
        ),
        make_table(
            3,
            1,
            &[
                &["Region", "Q1", ""],
                &["", "Sales", "Cost"],
                &["East", "$300", "$170"],
            ],
            Some(&spans),
            Some(&[(0, 1, 3)]),
        ),
    ];

    for merge in [MergeMode::Schema, MergeMode::None] {
        let cfg = ExtractionConfig {
            merge,
            ..Default::default()
        };
        let (batch_groups, batch_map) = group_tables(&tables, &cfg);
        let mut inc = IncrementalTableGrouper::new(&cfg);
        for tbl in &tables {
            inc.add_table(tbl);
        }
        assert_eq!(inc.table_to_group(), &batch_map);
        assert_eq!(inc.groups(), batch_groups.as_slice());
        for g in inc.groups() {
            assert_eq!(inc.group(g.group_id), Some(g));
        }
        let (owned_groups, owned_map) = inc.into_parts();
        assert_eq!(owned_groups, batch_groups);
        assert_eq!(owned_map, batch_map);
    }

    // Out-of-order input tables are sorted by (page, image_index, bbox.y1, table_index)
    let mut top = make_table(
        1,
        2,
        &[&["Date", "Amount"], &["2026-01-01", "$10.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    top.bbox = Some(BoundingBox::new(0.1, 0.1, 0.9, 0.2));
    let mut bottom = make_table(
        1,
        1,
        &[&["2026-01-02", "$20.00"]],
        Some(&[(0.1, 0.5), (0.5, 0.9)]),
        None,
    );
    bottom.bbox = Some(BoundingBox::new(0.1, 0.5, 0.9, 0.6));
    let (sorted_groups, _) = group_tables(&[bottom, top], &ExtractionConfig::default());
    assert_eq!(sorted_groups.len(), 1);
    assert!(sorted_groups[0].schema.has_header);
    assert_eq!(
        sorted_groups[0].rows,
        rows(&[&["2026-01-01", "$10.00"], &["2026-01-02", "$20.00"]])
    );
}

#[test]
fn lab_report_schema_regressions_and_junk_table_filtering() {
    // Regression 1: AGGREGATE sieve table (page 2 top) - 7-col merged banner above numeric row 0
    let agg_tbl = make_table(
        2,
        1,
        &[
            &["AGGREGATE", "", "", "", "", "", ""],
            &["1250", "100", "100", "100", "100", "100", ""],
            &["Sieve", "Min", "Max", "Low", "High", "Passing", "Status"],
            &["1000", "95", "100", "97", "100", "100", "OK"],
            &["630", "85", "100", "88", "92", "90", "OK"],
            &["315", "65", "85", "68", "72", "70", "OK"],
            &["160", "38", "58", "40", "44", "42", "OK"],
            &["80", "25", "40", "27", "31", "29", "OK"],
            &["63", "8", "20", "9", "11", "10", "NC"],
            &["Filler", "3", "8", "1", "3", "2", "NC"],
        ],
        None,
        Some(&[(0, 0, 7)]),
    );

    // Regression 2: Binder Content (page 2 middle) - 2-col table with explicit (0, 0, 2) banner
    let binder_tbl = make_table(
        2,
        2,
        &[
            &["Binder Content", ""],
            &["Initial Mass", "1040"],
            &["Final Mass", "984.6"],
            &["Difference", "55.4"],
            &["AC Aggregate", "5.6"],
            &["AC Mixture", "5.3"],
        ],
        None,
        Some(&[(0, 0, 2)]),
    );

    // Unmerged 2-column table with empty right cell in row 0 must NOT strip row 0 as title
    let kv_unmerged = make_table(
        3,
        3,
        &[
            &["Metric", ""],
            &["Initial Mass", "1040"],
            &["Final Mass", "984.6"],
        ],
        None,
        None,
    );

    // Regression 3: Native vector table (page 4) - partial super-header "WTT" spanning cols 2..4
    let wtt_tbl = make_table(
        4,
        1,
        &[
            &["", "", "WTT", ""],
            &["TSR", "Sample", "Passes", "Rut Depth"],
            &["1.40%", "72%", "3800", "10 mm"],
            &["1.60%", "64%", "6100", "10 mm"],
            &["1.80%", "61%", "6100", "8 mm"],
        ],
        None,
        Some(&[(0, 2, 4)]),
    );

    // Regression 4: Partial super-header "RCH" spanning cols 2..4 (distinct from WTT)
    let rch_tbl = make_table(
        13,
        1,
        &[
            &["", "", "RCH", ""],
            &["TSR", "Sample", "Past", "Deformation"],
            &["1.40%", "75%", "3800", "10 mm"],
            &["1.60%", "66%", "6100", "10 mm"],
            &["1.80%", "65%", "6100", "8 mm"],
        ],
        None,
        Some(&[(0, 2, 4)]),
    );

    // Single-populated-cell garbage tables are dropped during normalization
    let junk_1x1 = make_table(1, 1, &[&["8"]], None, None);
    let junk_1x3 = make_table(8, 1, &[&["ARIS", "", ""]], None, None);

    let (groups, mapping) = group_tables(
        &[
            junk_1x1,
            agg_tbl,
            binder_tbl,
            kv_unmerged,
            wtt_tbl,
            junk_1x3,
            rch_tbl,
        ],
        &ExtractionConfig::default(),
    );
    assert_eq!(groups.len(), 5);
    assert!(!mapping.contains_key(&(1, 0, 1)));
    assert!(!mapping.contains_key(&(8, 0, 1)));

    let agg = &groups[0];
    assert_eq!(agg.page_numbers(), vec![2]);
    assert_eq!(agg.title(), Some("AGGREGATE"));
    assert_eq!(agg.schema.num_columns, 7);
    assert!(!agg.schema.has_header);
    assert_eq!(agg.rows.len(), 9);
    assert_eq!(agg.rows[0][0], "1250");
    assert_eq!(agg.rows[1][0], "Sieve");
    assert_eq!(
        agg.rows[2..]
            .iter()
            .map(|r| r[6].as_str())
            .collect::<Vec<_>>(),
        vec!["OK", "OK", "OK", "OK", "OK", "NC", "NC"]
    );
    assert_eq!(
        agg.rows[3..]
            .iter()
            .map(|r| r[5].as_str())
            .collect::<Vec<_>>(),
        vec!["90", "70", "42", "29", "10", "2"]
    );

    let binder = &groups[1];
    assert_eq!(binder.page_numbers(), vec![2]);
    assert_eq!(binder.title(), Some("Binder Content"));
    assert!(!binder.schema.has_header);
    assert_eq!(binder.schema.num_columns, 2);
    assert_eq!(
        binder.rows,
        rows(&[
            &["Initial Mass", "1040"],
            &["Final Mass", "984.6"],
            &["Difference", "55.4"],
            &["AC Aggregate", "5.6"],
            &["AC Mixture", "5.3"],
        ])
    );

    let unmerged = &groups[2];
    assert_eq!(unmerged.title(), None);

    let wtt = &groups[3];
    assert_eq!(wtt.page_numbers(), vec![4]);
    assert_eq!(wtt.title(), None);
    assert!(wtt.schema.has_header);
    assert_eq!(
        wtt.schema.headers,
        vec!["TSR", "Sample", "WTT - Passes", "WTT - Rut Depth"]
    );
    assert_eq!(
        wtt.rows,
        rows(&[
            &["1.40%", "72%", "3800", "10 mm"],
            &["1.60%", "64%", "6100", "10 mm"],
            &["1.80%", "61%", "6100", "8 mm"],
        ])
    );

    let rch = &groups[4];
    assert_eq!(rch.title(), None);
    assert!(rch.schema.has_header);
    assert_eq!(
        rch.schema.headers,
        vec!["TSR", "Sample", "RCH - Past", "RCH - Deformation"]
    );
    assert_eq!(rch.rows.len(), 3);
}

#[test]
fn normalize_table_grid_rectifies_ragged_rows_prunes_ghosts_and_remaps_merges() {
    let mut tbl = ExtractedTable::new(
        1,
        1,
        vec![
            vec![" ".into(), "".into()],
            vec!["".into(), "Group".into(), "".into(), "".into(), "".into()],
            vec!["".into(), "A".into(), "".into(), "B".into(), "".into()],
            vec!["".into(), "1".into(), "".into(), "2".into()],
        ],
    );
    tbl.column_x_spans = Some(vec![
        (0.0, 0.05),
        (0.05, 0.40),
        (0.40, 0.41),
        (0.41, 0.90),
        (0.90, 0.95),
    ]);
    // Merge on original row 1 spans cols 1..4 (preserves sliver col 2 because merge covers it).
    tbl.horizontal_merges = Some(vec![(1, 1, 4)]);
    let (norm_rows, norm_spans, norm_merges) = normalize_table_grid(&tbl);
    assert_eq!(norm_rows.len(), 3);
    assert_eq!(norm_rows[0], vec!["Group", "", ""]);
    assert_eq!(norm_merges, vec![(0, 0, 3)]);
    assert_eq!(
        norm_spans,
        Some(vec![(0.05, 0.40), (0.40, 0.41), (0.41, 0.90)])
    );

    // Without a covering merge, tiny interior sliver (< 0.025) and edge ghosts are all pruned.
    tbl.horizontal_merges = None;
    tbl.rows[1] = vec!["".into(), "H1".into(), "".into(), "H2".into(), "".into()];
    let (pruned_rows, pruned_spans, pruned_merges) = normalize_table_grid(&tbl);
    assert_eq!(pruned_rows[0], vec!["H1", "H2"]);
    assert_eq!(pruned_spans, Some(vec![(0.05, 0.40), (0.41, 0.90)]));
    assert!(pruned_merges.is_empty());
}

#[test]
fn strip_title_banner_and_stacked_headers_handle_ragged_and_whitespace_cells() {
    let ragged = vec![
        vec!["".into(), "Report Title".into(), "".into()],
        vec![],
        vec!["Col A".into(), "Col B".into(), "Col C".into()],
        vec!["1".into(), "2".into(), "3".into()],
    ];
    let (stripped, _, title) = strip_title_banner_rows(&ragged, &[], None);
    assert_eq!(stripped.len(), 3);
    assert_eq!(title.as_deref(), Some("Report Title"));

    let ws_stacked = rows(&[
        &["   ", "Region", "   "],
        &["Item", "   (USD)   ", "Qty"],
        &["Widget", "10.00", "5"],
    ]);
    let (flat, did_flatten) = flatten_stacked_headers(&ws_stacked, &[(0, 1, 3)]);
    assert!(did_flatten);
    assert_eq!(flat[0], vec!["Item", "Region - (USD)", "Region - Qty"]);
}

#[test]
fn symbol_only_headers_never_match_or_delete_dash_rows() {
    assert!(!headers_match(
        &norm_vec(&["", "", ""]),
        &norm_vec(&["", "", ""]),
        0.85,
        0.55
    ));
    assert!(!headers_match(
        &norm_vec(&["a", ""]),
        &norm_vec(&["", "b"]),
        0.0,
        0.0
    ));
    assert!(headers_match(
        &norm_vec(&["date", ""]),
        &norm_vec(&["date", ""]),
        0.85,
        0.55
    ));

    let sym_t1 = make_table(
        1,
        1,
        &[
            &["#", "%", "$"],
            &["1", "50%", "$10"],
            &["-", "-", "-"],
            &["2", "60%", "$20"],
        ],
        None,
        None,
    );
    let sym_t2 = make_table(
        2,
        1,
        &[&["*", "†", "‡"], &["foo", "bar", "baz"]],
        None,
        None,
    );
    let (groups, _) = group_tables(&[sym_t1, sym_t2], &ExtractionConfig::default());
    assert_eq!(groups.len(), 2);
    assert_eq!(
        groups[0].rows,
        rows(&[&["1", "50%", "$10"], &["-", "-", "-"], &["2", "60%", "$20"]])
    );
}

#[test]
fn normalize_header_text_preserves_unicode_combining_marks() {
    assert_eq!(normalize_header_text("दिनांक"), "दिनांक");
    let hindi_forms: HashSet<String> = ["राम", "रीम", "रूम"]
        .into_iter()
        .map(normalize_header_text)
        .collect();
    assert_eq!(hindi_forms.len(), 3);
    assert_ne!(normalize_header_text("วันที่"), normalize_header_text("วันที"));
    assert_eq!(
        normalize_header_text("סה״כ"),
        normalize_header_text("סה\"כ")
    );
    assert_eq!(normalize_header_text("foo_bar / baz"), "foo bar baz");

    let hi_1 = make_table(
        1,
        1,
        &[&["राम", "दिनांक"], &["100", "2026-01-01"]],
        None,
        None,
    );
    let hi_2 = make_table(
        2,
        1,
        &[&["रीम", "दिनांक"], &["200", "2026-01-02"]],
        None,
        None,
    );
    let cfg = ExtractionConfig {
        merge: MergeMode::Schema,
        header_similarity: 0.95,
        ..Default::default()
    };
    let (groups, _) = group_tables(&[hi_1, hi_2], &cfg);
    assert_eq!(groups.len(), 2);
}

#[test]
fn wide_empty_edge_column_preserved_for_headerless_continuation() {
    let spans_4 = [(0.05_f32, 0.30), (0.30, 0.45), (0.45, 0.65), (0.65, 0.95)];
    let p1 = make_table(
        1,
        1,
        &[
            &["Item", "Qty", "Price", "Notes"],
            &["Widget", "2", "$10.00", "Priority"],
            &["Gadget", "5", "$25.00", ""],
        ],
        Some(&spans_4),
        None,
    );
    let p2 = make_table(
        2,
        1,
        &[
            &["Cable", "10", "$5.00", ""],
            &["Adapter", "3", "$15.00", ""],
        ],
        Some(&spans_4),
        None,
    );
    let (groups, _) = group_tables(&[p1, p2], &ExtractionConfig::default());
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].schema.num_columns, 4);
    assert_eq!(groups[0].page_numbers(), vec![1, 2]);
    assert_eq!(groups[0].rows.len(), 4);
    assert_eq!(groups[0].rows[2], vec!["Cable", "10", "$5.00", ""]);

    // Narrow ghost border edge column (< 0.06) IS still pruned cleanly.
    let ghost_tbl = make_table(
        1,
        1,
        &[&["", "Key", "Value", ""], &["", "A", "1", ""]],
        Some(&[(0.0, 0.02), (0.05, 0.50), (0.50, 0.95), (0.95, 0.99)]),
        None,
    );
    let (ghost_groups, _) = group_tables(&[ghost_tbl], &ExtractionConfig::default());
    assert_eq!(ghost_groups.len(), 1);
    assert_eq!(ghost_groups[0].schema.num_columns, 2);
}

#[test]
fn schema_mixed_confidences_stacked_group_all_and_boundary_helpers() {
    let spans = [(0.1_f32, 0.5), (0.5, 0.9)];
    let t_native = make_table(
        1,
        1,
        &[&["Item", "Price"], &["Native1", "$10.00"]],
        Some(&spans),
        None,
    );
    let mut t_ocr_narrow = make_table(2, 1, &[&["Ocr2", "$20.00"]], Some(&spans), None);
    t_ocr_narrow.cell_confidences = Some(vec![vec![Some(0.92)]]);
    let t_native_tail = make_table(3, 1, &[&["Native3", "$30.00"]], Some(&spans), None);

    let (g_mixed, _) = group_tables(
        &[t_native, t_ocr_narrow, t_native_tail],
        &ExtractionConfig::default(),
    );
    assert_eq!(g_mixed.len(), 1);
    assert_eq!(g_mixed[0].rows.len(), 3);
    assert_eq!(
        g_mixed[0].cell_confidences,
        Some(vec![
            vec![None, None],
            vec![Some(0.92), None],
            vec![None, None],
        ])
    );

    // merge="all" with stacked headers + mixed confidences aligns lengths cleanly.
    let mut stacked_ocr = make_table(
        1,
        1,
        &[
            &["Item", "Q1", ""],
            &["", "Qty", "Total"],
            &["Desk", "2", "$400"],
        ],
        None,
        Some(&[(0, 1, 3)]),
    );
    stacked_ocr.cell_confidences = Some(vec![
        vec![Some(0.99), Some(0.99), None],
        vec![None, Some(0.98), Some(0.97)],
        vec![Some(0.95), Some(0.91), Some(0.93)],
    ]);
    let plain_native = make_table(2, 1, &[&["Chair", "4"]], None, None);
    let cfg_all = ExtractionConfig {
        merge: MergeMode::All,
        ..Default::default()
    };
    let (g_all, _) = group_tables(&[stacked_ocr, plain_native], &cfg_all);
    assert_eq!(g_all.len(), 1);
    assert_eq!(g_all[0].rows.len(), 2);
    assert_eq!(
        g_all[0].cell_confidences,
        Some(vec![
            vec![Some(0.95), Some(0.91), Some(0.93)],
            vec![None, None, None],
        ])
    );

    // All-empty merge="all" returns empty.
    let (empty_all, empty_map) =
        group_tables(&[make_table(1, 1, &[&[" ", ""]], None, None)], &cfg_all);
    assert!(empty_all.is_empty());
    assert!(empty_map.is_empty());

    // Single-row headerless table under merge="none" exercises single-row schema typing.
    let single_row = make_table(1, 1, &[&["Alpha", "42"]], None, None);
    let (g_none, _) = group_tables(
        &[single_row],
        &ExtractionConfig {
            merge: MergeMode::None,
            ..Default::default()
        },
    );
    assert_eq!(g_none.len(), 1);
    assert_eq!(
        g_none[0].schema.column_types,
        vec![ColumnType::Text, ColumnType::Numeric]
    );

    // relative_column_x_iou width-ratio rejection & degenerate inputs.
    assert_eq!(relative_column_x_iou(&[], &[]), 0.0);
    assert_eq!(relative_column_x_iou(&[(0.1, 0.1)], &[(0.1, 0.5)]), 0.0);
    assert_eq!(
        relative_column_x_iou(&[(0.1, 0.5), (0.5, 0.9)], &[(0.1, 0.25), (0.25, 0.40)]),
        0.0
    );
}
