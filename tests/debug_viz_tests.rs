use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use image::{ImageFormat, Rgb, RgbImage};
use pdf_table_extractor::debug_viz::{
    render_debug_overlay, render_debug_overlay_with_groups, save_debug_overlays,
};
use pdf_table_extractor::models::{
    BoundingBox, ColumnType, DebugImageFormat, ExtractedTable, ExtractionResult, MatchReason,
    TableGroup, TableSchema, TableSourceRef,
};
use tempfile::tempdir;

fn white_page(width: u32, height: u32) -> RgbImage {
    RgbImage::from_pixel(width, height, Rgb([255, 255, 255]))
}

fn sample_group(group_id: usize, has_header: bool) -> TableGroup {
    TableGroup {
        group_id,
        slug: format!("table_{group_id:02}_date_amount"),
        schema: TableSchema {
            has_header,
            headers: if has_header {
                vec!["Date".to_owned(), "Amount".to_owned()]
            } else {
                vec!["col_1".to_owned(), "col_2".to_owned()]
            },
            normalized_headers: if has_header {
                vec!["date".to_owned(), "amount".to_owned()]
            } else {
                vec!["col_1".to_owned(), "col_2".to_owned()]
            },
            num_columns: 2,
            column_types: vec![ColumnType::Date, ColumnType::Currency],
            column_x_spans: Some(vec![(0.1, 0.5), (0.5, 0.9)]),
            title: Some("Summary".to_owned()),
        },
        rows: vec![vec!["2026-01-02".to_owned(), "$25.50".to_owned()]],
        sources: vec![
            TableSourceRef {
                page_number: 1,
                image_index: 0,
                table_index_on_page: 1,
                bbox: Some(BoundingBox::new(0.1, 0.15, 0.9, 0.45)),
                row_count: 1,
                header_deduplicated: false,
                matched_as: MatchReason::Initial,
            },
            TableSourceRef {
                page_number: 2,
                image_index: 0,
                table_index_on_page: 1,
                bbox: Some(BoundingBox::new(0.1, 0.15, 0.9, 0.45)),
                row_count: 1,
                header_deduplicated: true,
                matched_as: MatchReason::Continuation,
            },
        ],
        cell_confidences: None,
    }
}

fn table_with_cells(
    page_number: usize,
    image_index: usize,
    table_index_on_page: usize,
    y1: f32,
    y2: f32,
) -> ExtractedTable {
    let y_mid = 0.5 * (y1 + y2);
    let mut tbl = ExtractedTable::new(
        page_number,
        table_index_on_page,
        vec![
            vec!["Date".to_owned(), "Amount".to_owned()],
            vec!["2026-01-02".to_owned(), "$25.50".to_owned()],
        ],
    );
    tbl.image_index = image_index;
    tbl.bbox = Some(BoundingBox::new(0.1, y1, 0.9, y2));
    tbl.cell_bboxes = Some(vec![
        vec![
            Some(BoundingBox::new(0.1, y1, 0.5, y_mid)),
            Some(BoundingBox::new(0.5, y1, 0.9, y_mid)),
        ],
        vec![Some(BoundingBox::new(0.1, y_mid, 0.5, y2)), None],
    ]);
    tbl
}

#[test]
fn render_debug_overlay_draws_amber_header_tint_group_cell_outlines_and_badges() {
    let page = white_page(800, 600);
    // G1 table in upper half: y in [0.15, 0.45] => pixels [90, 270], mid=180
    // G2 table in lower half: y in [0.55, 0.85] => pixels [330, 510], mid=420
    let tbl_g1 = table_with_cells(2, 0, 1, 0.15, 0.45);
    let tbl_g2 = table_with_cells(2, 0, 2, 0.55, 0.85);
    let mut tbl_unmatched = ExtractedTable::new(2, 3, vec![vec!["X".to_owned(), "Y".to_owned()]]);
    tbl_unmatched.bbox = Some(BoundingBox::new(0.1, 0.88, 0.4, 0.96));

    let mut tbl_no_bbox = ExtractedTable::new(2, 4, vec![vec!["No".to_owned(), "Box".to_owned()]]);
    tbl_no_bbox.bbox = None;

    let mut group_map = HashMap::new();
    group_map.insert((2, 1), 1);
    group_map.insert((2, 2), 2);

    let out = render_debug_overlay(
        &page,
        &[tbl_g1, tbl_g2, tbl_unmatched, tbl_no_bbox],
        &group_map,
        None,
    );
    assert_eq!(out.dimensions(), (800, 600));

    // Row 0 of G1 (x=240, y=135) has amber header tint (R > B, not pure white).
    let header_px = out.get_pixel(240, 135);
    assert!(
        header_px[0] > header_px[2] && header_px[2] < 245,
        "Expected amber header tint (R > B) at row 0 center, got {header_px:?}"
    );

    // Row 1 of G1 (x=240, y=225) has blue G1 tint (B > R).
    let g1_data_px = out.get_pixel(240, 225);
    assert!(
        g1_data_px[2] > g1_data_px[0],
        "Expected blue G1 tint (B > R) at row 1 center, got {g1_data_px:?}"
    );

    // Row 1 of G2 (x=240, y=465) has green G2 tint (G > R and G > B).
    let g2_data_px = out.get_pixel(240, 465);
    assert!(
        g2_data_px[1] > g2_data_px[0] && g2_data_px[1] > g2_data_px[2],
        "Expected green G2 tint (G > R, G > B) at G2 row 1 center, got {g2_data_px:?}"
    );

    // Cell outline between cell (0,0) and (0,1) at x=400, y=135 should be blue-dominant for G1.
    let g1_cell_border = out.get_pixel(400, 135);
    assert!(
        g1_cell_border[2] > g1_cell_border[0],
        "Expected blue G1 cell outline at x=400, y=135, got {g1_cell_border:?}"
    );

    // Cell outline for G2 at x=400, y=465 should be green-dominant.
    let g2_cell_border = out.get_pixel(400, 465);
    assert!(
        g2_cell_border[1] > g2_cell_border[0] && g2_cell_border[1] > g2_cell_border[2],
        "Expected green G2 cell outline at x=400, y=465, got {g2_cell_border:?}"
    );

    // Label badge just above G1 table (x=82..180, y=75..88) contains G1 color and white glyph text.
    let mut saw_g1_badge_bg = false;
    let mut saw_white_text = false;
    for py in 68..89 {
        for px in 80..260 {
            let p = out.get_pixel(px, py).0;
            if u16::from(p[2]) > u16::from(p[0]) + 100 && p[0] < 80 {
                saw_g1_badge_bg = true;
            }
            if p == [255, 255, 255] && (82..255).contains(&px) && (70..88).contains(&py) {
                saw_white_text = true;
            }
        }
    }
    assert!(
        saw_g1_badge_bg,
        "Expected G1 blue badge background above table 1"
    );
    assert!(saw_white_text, "Expected white label text inside G1 badge");

    // Label badge above G2 table contains green G2 background.
    let mut saw_g2_badge_bg = false;
    for py in 308..329 {
        for px in 80..260 {
            let p = out.get_pixel(px, py).0;
            if u16::from(p[1]) > u16::from(p[0]) + 80 && u16::from(p[1]) > u16::from(p[2]) + 40 {
                saw_g2_badge_bg = true;
                break;
            }
        }
    }
    assert!(
        saw_g2_badge_bg,
        "Expected G2 green badge background above table 2"
    );

    // Unmatched table center (x=200, y=552) has neutral gray tint (R == G == B < 255).
    let unmatched_px = out.get_pixel(200, 552);
    assert_eq!(unmatched_px[0], unmatched_px[1]);
    assert_eq!(unmatched_px[1], unmatched_px[2]);
    assert!(
        unmatched_px[0] < 250,
        "Expected gray tint on unmatched table, got {unmatched_px:?}"
    );
}

#[test]
fn render_debug_overlay_max_width_downscales_without_upscaling() {
    let page = white_page(800, 600);
    let tbl = table_with_cells(1, 0, 1, 0.2, 0.6);
    let mut group_map = HashMap::new();
    group_map.insert((1, 1), 1);

    let downscaled = render_debug_overlay(&page, std::slice::from_ref(&tbl), &group_map, Some(400));
    assert_eq!(downscaled.dimensions(), (400, 300));

    let same_size = render_debug_overlay(&page, &[tbl], &group_map, Some(1200));
    assert_eq!(same_size.dimensions(), (800, 600));
}

#[test]
fn render_debug_overlay_empty_tables_and_tiny_image() {
    let page = white_page(400, 300);
    let out = render_debug_overlay(&page, &[], &HashMap::new(), None);
    assert_eq!(out.dimensions(), (400, 300));
    // Body area outside top-left banner stays white.
    assert_eq!(out.get_pixel(200, 150).0, [255, 255, 255]);

    // Tiny image smaller than banner margins does not panic.
    let tiny = white_page(12, 12);
    let tiny_out = render_debug_overlay(&tiny, &[], &HashMap::new(), None);
    assert_eq!(tiny_out.dimensions(), (12, 12));
}

#[test]
fn save_debug_overlays_respects_continuation_header_rule_max_pages_formats_and_order() {
    let tmp = tempdir().unwrap();
    let dbg_png = tmp.path().join("dbg_png");
    let dbg_jpg = tmp.path().join("dbg_jpg");

    let group = sample_group(1, true);
    let tbl_p1 = table_with_cells(1, 0, 1, 0.15, 0.45);
    // Page 2 is a headerless continuation: row 0 must NOT be highlighted in amber.
    let mut tbl_p2_cont = ExtractedTable::new(
        2,
        1,
        vec![vec!["2026-01-03".to_owned(), "$30.00".to_owned()]],
    );
    tbl_p2_cont.bbox = Some(BoundingBox::new(0.1, 0.15, 0.9, 0.45));
    tbl_p2_cont.cell_bboxes = Some(vec![vec![
        Some(BoundingBox::new(0.1, 0.15, 0.5, 0.45)),
        Some(BoundingBox::new(0.5, 0.15, 0.9, 0.45)),
    ]]);

    let result = ExtractionResult {
        source_pdf: PathBuf::from("../../evil/sample.report.pdf"),
        raw_tables: vec![tbl_p1, tbl_p2_cont],
        groups: vec![group],
        total_pages: 4,
        processed_pages: vec![1, 2, 3, 4],
        ..Default::default()
    };

    let pages = vec![
        (1, white_page(800, 600)),
        (2, white_page(800, 600)),
        (3, white_page(800, 600)),
        (4, white_page(800, 600)),
    ];

    // All 4 pages rendered in parallel as PNG in exact page order.
    let saved_png =
        save_debug_overlays(&pages, &result, &dbg_png, DebugImageFormat::Png, None, None).unwrap();
    assert_eq!(saved_png.len(), 4);
    for (idx, path) in saved_png.iter().enumerate() {
        assert!(path.is_file(), "Missing debug PNG at {path:?}");
        assert_eq!(path.parent(), Some(dbg_png.as_path()));
        let fname = path.file_name().unwrap().to_string_lossy();
        assert!(
            fname.starts_with(&format!("sample.report_page_{:03}_img_0.png", idx + 1)),
            "Unexpected filename: {fname}"
        );
        let bytes = fs::read(path).unwrap();
        assert_eq!(image::guess_format(&bytes).unwrap(), ImageFormat::Png);
    }

    // Check no stray temp files remain in debug_dir.
    let entries: Vec<_> = fs::read_dir(&dbg_png).unwrap().collect();
    assert_eq!(entries.len(), 4);

    // Page 1 initial table: row 0 cell (x=240, y=135) MUST be amber (R > B).
    let p1_img = image::open(&saved_png[0]).unwrap().to_rgb8();
    let p1_hdr = p1_img.get_pixel(240, 135);
    assert!(
        p1_hdr[0] > p1_hdr[2],
        "Expected amber header tint on page 1 initial table, got {p1_hdr:?}"
    );

    // Page 2 continuation table: row 0 cell (x=240, y=180) MUST be blue group tint (B > R), NOT amber.
    let p2_img = image::open(&saved_png[1]).unwrap().to_rgb8();
    let p2_row0 = p2_img.get_pixel(240, 180);
    assert!(
        p2_row0[2] > p2_row0[0],
        "Expected blue continuation tint (not amber) on page 2, got {p2_row0:?}"
    );

    // JPEG with max_pages = Some(2) and max_width = Some(320).
    let saved_jpg = save_debug_overlays(
        &pages,
        &result,
        &dbg_jpg,
        DebugImageFormat::Jpeg,
        Some(2),
        Some(320),
    )
    .unwrap();
    assert_eq!(saved_jpg.len(), 2);
    for (idx, path) in saved_jpg.iter().enumerate() {
        assert!(path.is_file());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("jpg"));
        let fname = path.file_name().unwrap().to_string_lossy();
        assert_eq!(
            fname,
            format!("sample.report_page_{:03}_img_0.jpg", idx + 1)
        );
        let bytes = fs::read(path).unwrap();
        assert_eq!(image::guess_format(&bytes).unwrap(), ImageFormat::Jpeg);
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!(decoded.width(), 320);
        assert_eq!(decoded.height(), 240);
    }
}

#[test]
fn save_debug_overlays_handles_multi_image_pages_and_empty_inputs() {
    let tmp = tempdir().unwrap();
    let result = ExtractionResult {
        source_pdf: PathBuf::from("multi.pdf"),
        ..Default::default()
    };

    // Empty pages slice -> empty Vec without error.
    let empty_out = save_debug_overlays(
        &[],
        &result,
        &tmp.path().join("empty"),
        DebugImageFormat::Png,
        None,
        None,
    )
    .unwrap();
    assert!(empty_out.is_empty());

    // Two embedded images on page 2 -> img_0 and img_1 in exact input order.
    let pages = vec![(2, white_page(300, 200)), (2, white_page(300, 200))];
    let saved = save_debug_overlays(
        &pages,
        &result,
        &tmp.path().join("multi"),
        DebugImageFormat::Png,
        None,
        None,
    )
    .unwrap();
    assert_eq!(saved.len(), 2);
    assert_eq!(
        saved[0].file_name().unwrap().to_string_lossy(),
        "multi_page_002_img_0.png"
    );
    assert_eq!(
        saved[1].file_name().unwrap().to_string_lossy(),
        "multi_page_002_img_1.png"
    );

    // max_pages = Some(0) returns empty without creating files.
    let zero_dir = tmp.path().join("zero");
    let zero_out = save_debug_overlays(
        &pages,
        &result,
        &zero_dir,
        DebugImageFormat::Png,
        Some(0),
        None,
    )
    .unwrap();
    assert!(zero_out.is_empty());
    assert!(!zero_dir.exists());
}

#[test]
fn render_debug_overlay_with_groups_distinguishes_headerless_and_large_pages() {
    let page = white_page(1400, 900);
    let tbl_headerless = table_with_cells(1, 1, 1, 0.2, 0.5);
    let mut headerless_group = sample_group(3, false);
    headerless_group.sources = vec![TableSourceRef {
        page_number: 1,
        image_index: 1,
        table_index_on_page: 1,
        bbox: tbl_headerless.bbox,
        row_count: 2,
        header_deduplicated: false,
        matched_as: MatchReason::Initial,
    }];

    let mut map_3 = HashMap::new();
    map_3.insert((1, 1, 1), 3);

    let out = render_debug_overlay_with_groups(
        &page,
        1,
        &[tbl_headerless],
        &map_3,
        &[headerless_group],
        None,
    );
    assert_eq!(out.dimensions(), (1400, 900));

    // Group 3 is red [220, 38, 38]; because has_header=false, row 0 gets red tint (R > B, R > G), not amber (G ~ R).
    let row0_px = out.get_pixel(420, 240);
    assert!(
        row0_px[0] > row0_px[1] && row0_px[0] > row0_px[2],
        "Expected red G3 tint on headerless row 0, got {row0_px:?}"
    );
}

#[test]
fn save_debug_overlays_tallies_multi_image_page_counts_before_max_pages_slice() {
    let tmp = tempdir().unwrap();
    let tbl_img0 = table_with_cells(1, 0, 1, 0.1, 0.4);
    let mut tbl_img1 = table_with_cells(1, 1, 1, 0.5, 0.8);
    tbl_img1.image_index = 1;

    let result = ExtractionResult {
        source_pdf: PathBuf::from("multi_cap.pdf"),
        raw_tables: vec![tbl_img0, tbl_img1],
        groups: vec![sample_group(1, true)],
        total_pages: 1,
        processed_pages: vec![1],
        ..Default::default()
    };
    let pages = vec![(1, white_page(400, 300)), (1, white_page(400, 300))];
    let saved = save_debug_overlays(
        &pages,
        &result,
        &tmp.path().join("capped"),
        DebugImageFormat::Png,
        Some(1),
        None,
    )
    .unwrap();
    assert_eq!(saved.len(), 1);
    assert_eq!(
        saved[0].file_name().unwrap().to_string_lossy(),
        "multi_cap_page_001_img_0.png"
    );
}
