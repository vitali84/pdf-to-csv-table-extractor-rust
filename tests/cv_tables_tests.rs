use std::path::PathBuf;

use image::{GrayImage, Luma, Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{rgb_to_gray, warp_affine_rgb};
use pdf_table_extractor::cv_tables::{
    DetectedGrid, MapTableOptions, build_roi_scoped_table_grid, detect_bordered_tables,
    detect_borderless_tables, filter_bordered_grids_by_layout,
    has_suspicious_digital_bordered_grid, is_valid_roi_bordered_grid, map_tokens_to_table,
    map_tokens_to_table_with_options,
};
use pdf_table_extractor::download::is_offline_mode;
use pdf_table_extractor::models::{ExtractionConfig, OcrToken, PageImage, PageSourceMode};
use pdf_table_extractor::pdf_loader::{InputSource, load_input_pages};
use pdf_table_extractor::runtime::{RuntimeKind, get_runtime_status};

fn pdfium_ready() -> bool {
    if !sample_path("warn_report.pdf").is_file() {
        return false;
    }
    !is_offline_mode()
        || get_runtime_status(None)
            .into_iter()
            .any(|s| s.kind == RuntimeKind::Pdfium && s.installed)
}

fn sample_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(name)
}

fn blank_page(width: u32, height: u32) -> PageImage {
    PageImage::new(
        1,
        0,
        RgbImage::from_pixel(width, height, Rgb([255, 255, 255])),
        PageSourceMode::Render,
    )
}

fn draw_gray_rect(img: &mut GrayImage, x: u32, y: u32, w: u32, h: u32, val: u8) {
    let max_x = (x + w).min(img.width());
    let max_y = (y + h).min(img.height());
    for py in y..max_y {
        for px in x..max_x {
            img.put_pixel(px, py, Luma([val]));
        }
    }
}

fn draw_rgb_rect(img: &mut RgbImage, x: u32, y: u32, w: u32, h: u32, color: [u8; 3]) {
    let max_x = (x + w).min(img.width());
    let max_y = (y + h).min(img.height());
    for py in y..max_y {
        for px in x..max_x {
            img.put_pixel(px, py, Rgb(color));
        }
    }
}

fn draw_gray_hline(img: &mut GrayImage, x1: u32, x2: u32, y: u32, thickness: u32, val: u8) {
    let half = thickness / 2;
    let y0 = y.saturating_sub(half);
    let y1 = (y0 + thickness).min(img.height());
    for py in y0..y1 {
        for px in x1..=x2.min(img.width().saturating_sub(1)) {
            img.put_pixel(px, py, Luma([val]));
        }
    }
}

fn draw_gray_vline(img: &mut GrayImage, x: u32, y1: u32, y2: u32, thickness: u32, val: u8) {
    let half = thickness / 2;
    let x0 = x.saturating_sub(half);
    let x1 = (x0 + thickness).min(img.width());
    for py in y1..=y2.min(img.height().saturating_sub(1)) {
        for px in x0..x1 {
            img.put_pixel(px, py, Luma([val]));
        }
    }
}

fn draw_rgb_hline(img: &mut RgbImage, x1: u32, x2: u32, y: u32, thickness: u32, color: [u8; 3]) {
    let half = thickness / 2;
    let y0 = y.saturating_sub(half);
    let y1 = (y0 + thickness).min(img.height());
    for py in y0..y1 {
        for px in x1..=x2.min(img.width().saturating_sub(1)) {
            img.put_pixel(px, py, Rgb(color));
        }
    }
}

fn draw_rgb_vline(img: &mut RgbImage, x: u32, y1: u32, y2: u32, thickness: u32, color: [u8; 3]) {
    let half = thickness / 2;
    let x0 = x.saturating_sub(half);
    let x1 = (x0 + thickness).min(img.width());
    for py in y1..=y2.min(img.height().saturating_sub(1)) {
        for px in x0..x1 {
            img.put_pixel(px, py, Rgb(color));
        }
    }
}

fn tok(text: &str, x1: f32, y1: f32, x2: f32, y2: f32, conf: f32) -> OcrToken {
    OcrToken {
        text: text.to_owned(),
        x1,
        y1,
        x2,
        y2,
        confidence: conf,
    }
}

fn tokens_for_grid(grid: &DetectedGrid, matrix: &[&[&str]], pad: f32) -> Vec<OcrToken> {
    let mut toks = Vec::new();
    for (r, row) in matrix.iter().enumerate() {
        let y1 = grid.row_bounds[r] as f32 + 10.0;
        let y2 = y1 + 18.0;
        for (c, txt) in row.iter().enumerate() {
            if txt.is_empty() {
                continue;
            }
            let x1 = grid.col_bounds[c] as f32 + pad;
            let x2 = grid.col_bounds[c + 1] as f32 - pad;
            toks.push(tok(txt, x1, y1, x2, y2, 0.99));
        }
    }
    toks
}

#[test]
fn detect_multiple_bordered_tables_and_ignore_page_frame() {
    let mut gray = GrayImage::from_pixel(1650, 2200, Luma([255]));

    // Table 1: 3x3 at y=220
    let t1_xs = [120, 420, 920, 1220];
    let t1_ys = [220, 288, 356, 424];
    for &y in &t1_ys {
        draw_gray_hline(&mut gray, t1_xs[0], t1_xs[3], y, 3, 0);
    }
    for &x in &t1_xs {
        draw_gray_vline(&mut gray, x, t1_ys[0], t1_ys[3], 3, 0);
    }

    // Table 2: 2x2 at y=780
    let t2_xs = [120, 540, 900];
    let t2_ys = [780, 848, 916];
    for &y in &t2_ys {
        draw_gray_hline(&mut gray, t2_xs[0], t2_xs[2], y, 3, 0);
    }
    for &x in &t2_xs {
        draw_gray_vline(&mut gray, x, t2_ys[0], t2_ys[2], 3, 0);
    }

    // Outer decorative page border box around the entire page (must be ignored: 4 joints < 6)
    let (w, h) = gray.dimensions();
    draw_gray_hline(&mut gray, 25, w - 25, 25, 4, 0);
    draw_gray_hline(&mut gray, 25, w - 25, h - 25, 4, 0);
    draw_gray_vline(&mut gray, 25, 25, h - 25, 4, 0);
    draw_gray_vline(&mut gray, w - 25, 25, h - 25, 4, 0);

    let grids = detect_bordered_tables(&gray, 1, 2);
    assert_eq!(grids.len(), 2);
    assert!((grids[0].num_rows(), grids[0].num_cols()) == (3, 3));
    assert!((grids[1].num_rows(), grids[1].num_cols()) == (2, 2));
    assert!(grids[0].has_borders && grids[1].has_borders);

    // min_rows=3 filters out the 2x2 table cleanly
    let filtered = detect_bordered_tables(&gray, 3, 2);
    assert_eq!(filtered.len(), 1);
    assert_eq!((filtered[0].num_rows(), filtered[0].num_cols()), (3, 3));
}

#[test]
fn detect_synthetic_4x5_grid_with_horizontal_merged_header() {
    // 4 rows x 5 cols where Row 0 merges cols 1..4 (missing internal vertical dividers at xs[2], xs[3])
    let mut gray = GrayImage::from_pixel(1200, 800, Luma([255]));
    let xs = [100u32, 280, 480, 680, 880, 1080];
    let ys = [120u32, 200, 280, 360, 440];
    for &y in &ys {
        draw_gray_hline(&mut gray, xs[0], xs[5], y, 3, 0);
    }
    // Outer and unmerged vertical borders
    for &x in &[xs[0], xs[1], xs[4], xs[5]] {
        draw_gray_vline(&mut gray, x, ys[0], ys[4], 3, 0);
    }
    // Internal dividers for cols 2 and 3 start only at row 1 (ys[1])
    for &x in &[xs[2], xs[3]] {
        draw_gray_vline(&mut gray, x, ys[1], ys[4], 3, 0);
    }

    let grids = detect_bordered_tables(&gray, 2, 2);
    assert_eq!(grids.len(), 1);
    let g = &grids[0];
    assert_eq!((g.num_rows(), g.num_cols()), (4, 5));
    assert!(g.has_borders);
    assert!(
        g.cell_merges.contains(&(0, 1, 4)),
        "expected horizontal merge (0, 1, 4), got {:?}",
        g.cell_merges
    );

    let page = blank_page(1200, 800);
    let tokens = vec![
        tok("Metric", 120.0, 145.0, 220.0, 175.0, 0.99),
        tok("Quarterly", 420.0, 145.0, 560.0, 175.0, 0.99),
        tok("Breakdown", 575.0, 145.0, 720.0, 175.0, 0.99),
        tok("Total", 910.0, 145.0, 990.0, 175.0, 0.99),
        tok("Item", 120.0, 225.0, 190.0, 255.0, 0.99),
        tok("Q1", 330.0, 225.0, 380.0, 255.0, 0.99),
        tok("Q2", 530.0, 225.0, 580.0, 255.0, 0.99),
        tok("Q3", 730.0, 225.0, 780.0, 255.0, 0.99),
        tok("Sum", 910.0, 225.0, 980.0, 255.0, 0.99),
        tok("Alpha", 120.0, 305.0, 210.0, 335.0, 0.99),
        tok("10", 330.0, 305.0, 370.0, 335.0, 0.99),
        tok("20", 530.0, 305.0, 570.0, 335.0, 0.99),
        tok("30", 730.0, 305.0, 770.0, 335.0, 0.99),
        tok("60", 910.0, 305.0, 960.0, 335.0, 0.99),
        tok("Beta", 120.0, 385.0, 195.0, 415.0, 0.99),
        tok("5", 330.0, 385.0, 355.0, 415.0, 0.99),
        tok("15", 530.0, 385.0, 570.0, 415.0, 0.99),
        tok("25", 730.0, 385.0, 770.0, 415.0, 0.99),
        tok("45", 910.0, 385.0, 960.0, 415.0, 0.99),
    ];

    let tbl = map_tokens_to_table(&tokens, g, &page, 1, true, false);
    assert_eq!(
        tbl.rows[0],
        vec!["Metric", "Quarterly Breakdown", "", "", "Total"]
    );
    assert_eq!(tbl.rows[1], vec!["Item", "Q1", "Q2", "Q3", "Sum"]);
    assert_eq!(tbl.rows[2], vec!["Alpha", "10", "20", "30", "60"]);
    assert_eq!(tbl.rows[3], vec!["Beta", "5", "15", "25", "45"]);
    assert_eq!(tbl.horizontal_merges, Some(vec![(0, 1, 4)]));
}

#[test]
fn detect_borderless_table_from_aligned_tokens_and_exclude_boxes() {
    let page = blank_page(1200, 1000);
    let tokens = vec![
        tok("Item", 100.0, 200.0, 170.0, 224.0, 0.99),
        tok("Qty", 500.0, 200.0, 550.0, 224.0, 0.99),
        tok("Price", 800.0, 200.0, 880.0, 224.0, 0.99),
        tok("Mouse", 100.0, 260.0, 190.0, 284.0, 0.99),
        tok("2", 500.0, 260.0, 520.0, 284.0, 0.99),
        tok("$25.00", 800.0, 260.0, 895.0, 284.0, 0.99),
        tok("Keyboard", 100.0, 320.0, 230.0, 344.0, 0.99),
        tok("1", 500.0, 320.0, 520.0, 344.0, 0.99),
        tok("$75.00", 800.0, 320.0, 895.0, 344.0, 0.99),
    ];

    let grids = detect_borderless_tables(&tokens, 1200, 1000, &[]);
    assert_eq!(grids.len(), 1);
    assert!(!grids[0].has_borders);
    assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (3, 3));

    let tbl = map_tokens_to_table(&tokens, &grids[0], &page, 1, true, false);
    assert_eq!(
        tbl.rows,
        vec![
            vec!["Item", "Qty", "Price"],
            vec!["Mouse", "2", "$25.00"],
            vec!["Keyboard", "1", "$75.00"],
        ]
    );

    // Excluding the region hides those tokens from borderless detection
    let excluded = detect_borderless_tables(&tokens, 1200, 1000, &[(90.0, 190.0, 910.0, 360.0)]);
    assert!(excluded.is_empty());

    // Excluding an unrelated region preserves detection
    let outside = detect_borderless_tables(&tokens, 1200, 1000, &[(90.0, 500.0, 910.0, 900.0)]);
    assert_eq!(outside.len(), 1);
}

#[test]
fn implicit_subrow_splitting_splits_data_band_but_keeps_wrapped_prose() {
    let page = blank_page(1000, 800);
    let grid = DetectedGrid {
        x1: 50,
        y1: 50,
        x2: 950,
        y2: 550,
        row_bounds: vec![50, 260, 550],
        col_bounds: vec![50, 300, 500, 950],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let tokens = vec![
        // Row band 0: 3 stacked data records across all 3 columns
        tok("Alabama", 70.0, 70.0, 180.0, 92.0, 0.99),
        tok("18,870", 320.0, 70.0, 410.0, 92.0, 0.99),
        tok("71,137", 520.0, 70.0, 610.0, 92.0, 0.99),
        tok("Alaska", 70.0, 125.0, 160.0, 147.0, 0.99),
        tok("209", 320.0, 125.0, 380.0, 147.0, 0.99),
        tok("7,095", 520.0, 125.0, 600.0, 147.0, 0.99),
        tok("Arizona", 70.0, 180.0, 170.0, 202.0, 0.99),
        tok("2,303", 320.0, 180.0, 400.0, 202.0, 0.99),
        tok("27,087", 520.0, 180.0, 610.0, 202.0, 0.99),
        // Row band 1: single record with 3-line wrapped prose only in col 2
        tok("Bankura", 70.0, 320.0, 170.0, 342.0, 0.99),
        tok("46", 320.0, 320.0, 360.0, 342.0, 0.99),
        tok(
            "Cases reported from village",
            520.0,
            300.0,
            880.0,
            322.0,
            0.99,
        ),
        tok(
            "District team investigated",
            520.0,
            340.0,
            870.0,
            362.0,
            0.99,
        ),
        tok("Chlorination completed", 520.0, 380.0, 840.0, 402.0, 0.99),
    ];

    let tbl = map_tokens_to_table(&tokens, &grid, &page, 1, true, false);
    assert_eq!(tbl.rows.len(), 4);
    assert_eq!(tbl.rows[0], vec!["Alabama", "18,870", "71,137"]);
    assert_eq!(tbl.rows[1], vec!["Alaska", "209", "7,095"]);
    assert_eq!(tbl.rows[2], vec!["Arizona", "2,303", "27,087"]);
    assert_eq!(tbl.rows[3][0], "Bankura");
    assert_eq!(tbl.rows[3][1], "46");
    assert!(tbl.rows[3][2].contains("Chlorination completed"));

    let tbl_no_split = map_tokens_to_table(&tokens, &grid, &page, 1, false, false);
    assert_eq!(tbl_no_split.rows.len(), 2);
}

#[test]
fn blank_tiny_and_prose_rejection() {
    let tiny = GrayImage::from_pixel(40, 40, Luma([255]));
    assert!(detect_bordered_tables(&tiny, 1, 2).is_empty());

    let blank = GrayImage::from_pixel(800, 1000, Luma([255]));
    assert!(detect_bordered_tables(&blank, 1, 2).is_empty());

    let prose_tokens = vec![
        tok("This", 80.0, 100.0, 130.0, 120.0, 0.99),
        tok("is", 140.0, 100.0, 160.0, 120.0, 0.99),
        tok("normal", 170.0, 100.0, 240.0, 120.0, 0.99),
        tok("paragraph", 250.0, 100.0, 350.0, 120.0, 0.99),
        tok("text", 360.0, 100.0, 405.0, 120.0, 0.99),
        tok("flowing", 80.0, 130.0, 155.0, 150.0, 0.99),
        tok("across", 165.0, 130.0, 230.0, 150.0, 0.99),
        tok("multiple", 240.0, 130.0, 320.0, 150.0, 0.99),
        tok("lines", 330.0, 130.0, 380.0, 150.0, 0.99),
        tok("without", 80.0, 160.0, 155.0, 180.0, 0.99),
        tok("columns", 165.0, 160.0, 245.0, 180.0, 0.99),
    ];
    assert!(detect_borderless_tables(&prose_tokens, 800, 1000, &[]).is_empty());
}

#[test]
fn light_gray_borders_skewed_wide_grid_and_monotonic_borderless_bounds() {
    // 1. Light-gray table borders (#D9D9D9) are detected as bordered grids.
    let mut gray = GrayImage::from_pixel(900, 600, Luma([255]));
    let xs = [100u32, 350, 600, 800];
    let ys = [100u32, 170, 240, 310];
    for &y in &ys {
        draw_gray_hline(&mut gray, xs[0], xs[3], y, 2, 217);
    }
    for &x in &xs {
        draw_gray_vline(&mut gray, x, ys[0], ys[3], 2, 217);
    }
    let grids = detect_bordered_tables(&gray, 1, 2);
    assert_eq!(grids.len(), 1);
    assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (3, 3));

    // 2. Slightly overlapping vertical token boxes produce strictly monotonic row_bounds.
    let overlapping_tokens = vec![
        tok("A1", 100.0, 100.0, 160.0, 130.0, 0.99),
        tok("B1", 500.0, 100.0, 560.0, 130.0, 0.99),
        tok("A2", 100.0, 128.0, 160.0, 158.0, 0.99),
        tok("B2", 500.0, 128.0, 560.0, 158.0, 0.99),
        tok("A3", 100.0, 156.0, 160.0, 186.0, 0.99),
        tok("B3", 500.0, 156.0, 560.0, 186.0, 0.99),
    ];
    let b_grids = detect_borderless_tables(&overlapping_tokens, 1000, 800, &[]);
    assert_eq!(b_grids.len(), 1);
    assert!(b_grids[0].row_bounds.windows(2).all(|w| w[0] < w[1]));

    // 3. Slightly skewed (~0.40 deg) wide 4x4 bordered table detects all 4 rows and 4 cols.
    let mut wide = RgbImage::from_pixel(1850, 900, Rgb([255, 255, 255]));
    let w_xs = [120u32, 540, 960, 1380, 1740];
    let w_ys = [180u32, 248, 316, 384, 452];
    for &y in &w_ys {
        draw_rgb_hline(&mut wide, w_xs[0], w_xs[4], y, 3, [0, 0, 0]);
    }
    for &x in &w_xs {
        draw_rgb_vline(&mut wide, x, w_ys[0], w_ys[4], 3, [0, 0, 0]);
    }
    let rad = (0.40_f32).to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let cx = 925.0_f32;
    let cy = 450.0_f32;
    let tx = cx - (cos_a * cx - sin_a * cy);
    let ty = cy - (sin_a * cx + cos_a * cy);
    let tilted = warp_affine_rgb(
        &wide,
        [cos_a, -sin_a, tx, sin_a, cos_a, ty],
        1850,
        900,
        [255, 255, 255],
    );
    let tilted_gray = rgb_to_gray(&tilted);
    let tilted_grids = detect_bordered_tables(&tilted_gray, 1, 2);
    assert_eq!(tilted_grids.len(), 1);
    assert_eq!(
        (tilted_grids[0].num_rows(), tilted_grids[0].num_cols()),
        (4, 4)
    );
}

#[test]
fn colored_status_column_and_photo_dense_chart_rejection() {
    // 1. Solid dark green/red filled cells must not shift col dividers into cell center.
    let mut img = RgbImage::from_pixel(1600, 2000, Rgb([255, 255, 255]));
    let xs = [460u32, 560, 700, 820, 920, 1020, 1120, 1220];
    let ys: Vec<u32> = (0..11).map(|i| 300 + i * 40).collect();
    draw_rgb_rect(
        &mut img,
        xs[0],
        ys[0],
        xs[7] - xs[0],
        ys[1] - ys[0],
        [189, 215, 238],
    );
    for r in 3..8 {
        draw_rgb_rect(
            &mut img,
            xs[6],
            ys[r],
            xs[7] - xs[6],
            ys[r + 1] - ys[r],
            [0, 155, 58],
        );
    }
    for r in 8..10 {
        draw_rgb_rect(
            &mut img,
            xs[6],
            ys[r],
            xs[7] - xs[6],
            ys[r + 1] - ys[r],
            [215, 0, 0],
        );
    }
    for &y in &ys {
        draw_rgb_hline(&mut img, xs[0], xs[7], y, 2, [120, 120, 120]);
    }
    for &x in &xs {
        draw_rgb_vline(&mut img, x, ys[0], ys[10], 2, [120, 120, 120]);
    }
    let colored_gray = rgb_to_gray(&img);
    let grids = detect_bordered_tables(&colored_gray, 1, 2);
    assert_eq!(grids.len(), 1);
    assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (10, 7));
    assert!(grids[0].col_bounds[6].abs_diff(xs[6]) <= 8);
    assert!(!grids[0].cell_merges.contains(&(0, 5, 7)));

    // 2. High-contrast equipment photo with dark chassis bars and bright interior panels.
    let mut photo_gray = GrayImage::from_pixel(1700, 2200, Luma([255]));
    draw_gray_rect(&mut photo_gray, 300, 900, 500, 500, 50);
    for &(r0, r1) in &[(28u32, 150u32), (180, 320), (350, 472)] {
        for &(c0, c1) in &[(28u32, 150u32), (180, 320), (350, 472)] {
            draw_gray_rect(&mut photo_gray, 300 + c0, 900 + r0, c1 - c0, r1 - r0, 225);
        }
    }
    assert!(detect_bordered_tables(&photo_gray, 1, 2).is_empty());

    // 3. Dense 20x50 gridded chart plot.
    let mut chart_gray = GrayImage::from_pixel(1700, 2200, Luma([255]));
    let (gx1, gy1, gx2, gy2) = (250u32, 500u32, 1450u32, 820u32);
    for x in (gx1..=gx2).step_by(24) {
        draw_gray_vline(&mut chart_gray, x, gy1, gy2, 1, 200);
    }
    for y in (gy1..=gy2).step_by(16) {
        draw_gray_hline(&mut chart_gray, gx1, gx2, y, 1, 200);
    }
    draw_gray_hline(&mut chart_gray, gx1, gx2, gy1, 2, 40);
    draw_gray_hline(&mut chart_gray, gx1, gx2, gy2, 2, 40);
    draw_gray_vline(&mut chart_gray, gx1, gy1, gy2, 2, 40);
    draw_gray_vline(&mut chart_gray, gx2, gy1, gy2, 2, 40);
    assert!(detect_bordered_tables(&chart_gray, 1, 2).is_empty());
}

#[test]
fn map_tokens_rejects_noise_and_rebalances_straddling_tokens() {
    let page = blank_page(1200, 1000);
    let grid_5x5 = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 600,
        y2: 400,
        row_bounds: vec![100, 160, 220, 280, 340, 400],
        col_bounds: vec![100, 200, 300, 400, 500, 600],
        has_borders: true,
        cell_merges: Vec::new(),
    };

    // Single stray token in 5x5 grid -> rejected (empty table / None)
    let stray = [tok("ARIS", 120.0, 120.0, 180.0, 145.0, 0.62)];
    assert!(map_tokens_to_table(&stray, &grid_5x5, &page, 1, true, false).is_empty());
    assert!(
        map_tokens_to_table_with_options(&stray, &grid_5x5, &page, &MapTableOptions::default())
            .is_none()
    );

    // 2 low-conf tokens in 25-cell grid (8% fill, conf < 0.75) -> rejected
    let sparse_noise = [
        tok("883", 120.0, 120.0, 160.0, 142.0, 0.55),
        tok("O", 520.0, 355.0, 540.0, 378.0, 0.52),
    ];
    assert!(map_tokens_to_table(&sparse_noise, &grid_5x5, &page, 1, true, false).is_empty());

    // Legitimate 1x3 continuation -> preserved
    let grid_1x3 = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 700,
        y2: 160,
        row_bounds: vec![100, 160],
        col_bounds: vec![100, 300, 500, 700],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let cont_toks = [
        tok("2026-01-06", 120.0, 118.0, 250.0, 142.0, 0.98),
        tok("Pharmacy", 320.0, 118.0, 450.0, 142.0, 0.97),
        tok("$12.75", 520.0, 118.0, 620.0, 142.0, 0.99),
    ];
    let cont_tbl = map_tokens_to_table(&cont_toks, &grid_1x3, &page, 1, true, false);
    assert_eq!(
        cont_tbl.rows,
        vec![vec!["2026-01-06", "Pharmacy", "$12.75"]]
    );

    // Border-straddling overflow tokens rebalance cleanly across non-merged dividers
    let rebal_page = blank_page(1000, 800);
    let rebal_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 700,
        y2: 400,
        row_bounds: vec![100, 160, 220, 280, 340, 400],
        col_bounds: vec![100, 220, 340, 500, 700],
        has_borders: true,
        cell_merges: vec![(0, 2, 4)],
    };
    let rebal_tokens = [
        tok("RCH", 480.0, 118.0, 540.0, 142.0, 1.0),
        tok("TSR", 110.0, 178.0, 160.0, 202.0, 1.0),
        tok("Sample", 168.0, 178.0, 252.0, 202.0, 1.0),
        tok("Past", 355.0, 178.0, 415.0, 202.0, 1.0),
        tok("Deformation", 520.0, 178.0, 660.0, 202.0, 1.0),
        tok("1.40%", 120.0, 238.0, 195.0, 262.0, 1.0),
        tok("75%", 228.0, 238.0, 278.0, 262.0, 1.0),
        tok("3800", 290.0, 238.0, 370.0, 262.0, 1.0),
        tok("10 mm", 540.0, 238.0, 620.0, 262.0, 1.0),
        tok("1.60%", 120.0, 298.0, 195.0, 322.0, 1.0),
        tok("66%", 228.0, 298.0, 278.0, 322.0, 1.0),
        tok("6100", 290.0, 298.0, 370.0, 322.0, 1.0),
        tok("10 mm", 540.0, 298.0, 620.0, 322.0, 1.0),
        tok("1.80%", 120.0, 358.0, 195.0, 382.0, 1.0),
        tok("65%", 228.0, 358.0, 278.0, 382.0, 1.0),
        tok("6100", 290.0, 358.0, 370.0, 382.0, 1.0),
        tok("8 mm", 545.0, 358.0, 615.0, 382.0, 1.0),
    ];
    let rebal_tbl = map_tokens_to_table(&rebal_tokens, &rebal_grid, &rebal_page, 1, true, false);
    assert_eq!(
        rebal_tbl.rows,
        vec![
            vec!["", "", "RCH", ""],
            vec!["TSR", "Sample", "Past", "Deformation"],
            vec!["1.40%", "75%", "3800", "10 mm"],
            vec!["1.60%", "66%", "6100", "10 mm"],
            vec!["1.80%", "65%", "6100", "8 mm"],
        ]
    );

    // Guardrail: slight 3px border touch or wrapped multi-line prose cell must NOT spill!
    let guard_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 600,
        y2: 280,
        row_bounds: vec![100, 160, 280],
        col_bounds: vec![100, 350, 600],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let guard_tokens = [
        tok("Item", 115.0, 118.0, 175.0, 140.0, 1.0),
        tok("Notes", 370.0, 118.0, 440.0, 140.0, 1.0),
        tok("Widget", 115.0, 178.0, 220.0, 200.0, 1.0),
        tok("ProMax", 230.0, 178.0, 353.0, 200.0, 1.0),
        tok("Details", 115.0, 220.0, 210.0, 242.0, 1.0),
    ];
    let guard_tbl = map_tokens_to_table(&guard_tokens, &guard_grid, &rebal_page, 1, true, false);
    assert_eq!(guard_tbl.rows[1], vec!["Widget ProMax Details", ""]);
}

#[test]
fn build_roi_scoped_table_grid_booktabs_and_prose_rejection() {
    let page = blank_page(1200, 1000);
    let gray = GrayImage::from_pixel(1200, 1000, Luma([255]));
    let col_x = [
        (100.0, 260.0),
        (400.0, 500.0),
        (620.0, 720.0),
        (840.0, 950.0),
    ];
    let y_rows = [120.0, 160.0, 200.0, 240.0, 280.0, 320.0, 360.0, 400.0];
    let row_h = 22.0;

    let tokens = vec![
        tok(
            "Account",
            col_x[0].0,
            y_rows[0],
            col_x[0].1,
            y_rows[0] + row_h,
            1.0,
        ),
        tok(
            "Q1",
            col_x[1].0,
            y_rows[0],
            col_x[1].1,
            y_rows[0] + row_h,
            1.0,
        ),
        tok(
            "Q2",
            col_x[2].0,
            y_rows[0],
            col_x[2].1,
            y_rows[0] + row_h,
            1.0,
        ),
        tok(
            "Total",
            col_x[3].0,
            y_rows[0],
            col_x[3].1,
            y_rows[0] + row_h,
            1.0,
        ),
        tok(
            "Revenues",
            col_x[0].0,
            y_rows[1],
            col_x[0].1,
            y_rows[1] + row_h,
            1.0,
        ),
        tok(
            "Sales",
            col_x[0].0,
            y_rows[2],
            col_x[0].1,
            y_rows[2] + row_h,
            1.0,
        ),
        tok(
            "100",
            col_x[1].0,
            y_rows[2],
            col_x[1].1,
            y_rows[2] + row_h,
            1.0,
        ),
        tok(
            "120",
            col_x[2].0,
            y_rows[2],
            col_x[2].1,
            y_rows[2] + row_h,
            1.0,
        ),
        tok(
            "220",
            col_x[3].0,
            y_rows[2],
            col_x[3].1,
            y_rows[2] + row_h,
            1.0,
        ),
        tok(
            "Services",
            col_x[0].0,
            y_rows[3],
            col_x[0].1,
            y_rows[3] + row_h,
            1.0,
        ),
        tok(
            "40",
            col_x[1].0,
            y_rows[3],
            col_x[1].1,
            y_rows[3] + row_h,
            1.0,
        ),
        tok(
            "50",
            col_x[2].0,
            y_rows[3],
            col_x[2].1,
            y_rows[3] + row_h,
            1.0,
        ),
        tok(
            "90",
            col_x[3].0,
            y_rows[3],
            col_x[3].1,
            y_rows[3] + row_h,
            1.0,
        ),
        tok(
            "Other",
            col_x[0].0,
            y_rows[4],
            col_x[0].1,
            y_rows[4] + row_h,
            1.0,
        ),
        tok(
            "10",
            col_x[1].0,
            y_rows[4],
            col_x[1].1,
            y_rows[4] + row_h,
            1.0,
        ),
        tok(
            "15",
            col_x[2].0,
            y_rows[4],
            col_x[2].1,
            y_rows[4] + row_h,
            1.0,
        ),
        tok(
            "25",
            col_x[3].0,
            y_rows[4],
            col_x[3].1,
            y_rows[4] + row_h,
            1.0,
        ),
        tok(
            "Expenses",
            col_x[0].0,
            y_rows[5],
            col_x[0].1,
            y_rows[5] + row_h,
            1.0,
        ),
        tok(
            "Payroll",
            col_x[0].0,
            y_rows[6],
            col_x[0].1,
            y_rows[6] + row_h,
            1.0,
        ),
        tok(
            "60",
            col_x[1].0,
            y_rows[6],
            col_x[1].1,
            y_rows[6] + row_h,
            1.0,
        ),
        tok(
            "65",
            col_x[2].0,
            y_rows[6],
            col_x[2].1,
            y_rows[6] + row_h,
            1.0,
        ),
        tok(
            "125",
            col_x[3].0,
            y_rows[6],
            col_x[3].1,
            y_rows[6] + row_h,
            1.0,
        ),
        tok(
            "Rent",
            col_x[0].0,
            y_rows[7],
            col_x[0].1,
            y_rows[7] + row_h,
            1.0,
        ),
        tok(
            "20",
            col_x[1].0,
            y_rows[7],
            col_x[1].1,
            y_rows[7] + row_h,
            1.0,
        ),
        tok(
            "20",
            col_x[2].0,
            y_rows[7],
            col_x[2].1,
            y_rows[7] + row_h,
            1.0,
        ),
        tok(
            "40",
            col_x[3].0,
            y_rows[7],
            col_x[3].1,
            y_rows[7] + row_h,
            1.0,
        ),
    ];

    let global_grids = detect_borderless_tables(&tokens, 1200, 1000, &[]);
    assert_eq!(global_grids.len(), 1);
    assert_eq!(global_grids[0].num_rows(), 3);

    let roi = (90, 110, 970, 440);
    let roi_grid = build_roi_scoped_table_grid(&gray, roi, &tokens).expect("ROI grid expected");
    assert!(!roi_grid.has_borders);
    assert_eq!(roi_grid.num_cols(), 4);
    assert_eq!(roi_grid.num_rows(), 8);
    assert!(roi_grid.col_bounds[0] >= roi.0);
    assert!(*roi_grid.col_bounds.last().unwrap() <= roi.2);
    assert!(roi_grid.row_bounds[0] >= roi.1);
    assert!(*roi_grid.row_bounds.last().unwrap() <= roi.3);
    assert!(roi_grid.col_bounds.windows(2).all(|w| w[0] < w[1]));
    assert!(roi_grid.row_bounds.windows(2).all(|w| w[0] < w[1]));

    let tbl = map_tokens_to_table(&tokens, &roi_grid, &page, 1, true, false);
    assert_eq!(tbl.rows[0], vec!["Account", "Q1", "Q2", "Total"]);
    assert_eq!(tbl.rows[1], vec!["Revenues", "", "", ""]);
    assert_eq!(tbl.rows[5], vec!["Expenses", "", "", ""]);
    assert_eq!(tbl.rows[7], vec!["Rent", "20", "20", "40"]);

    // Rejects single-column prose, empty tokens, and degenerate ROIs
    let prose = [
        tok("First", 100.0, 100.0, 150.0, 120.0, 1.0),
        tok("line", 158.0, 100.0, 198.0, 120.0, 1.0),
        tok("of", 206.0, 100.0, 226.0, 120.0, 1.0),
        tok("prose", 234.0, 100.0, 290.0, 120.0, 1.0),
        tok("Second", 100.0, 130.0, 170.0, 150.0, 1.0),
        tok("line", 178.0, 130.0, 218.0, 150.0, 1.0),
        tok("Third", 100.0, 160.0, 155.0, 180.0, 1.0),
        tok("sentence", 163.0, 160.0, 245.0, 180.0, 1.0),
    ];
    assert!(build_roi_scoped_table_grid(&gray, (90, 90, 600, 300), &prose).is_none());
    assert!(build_roi_scoped_table_grid(&gray, (90, 90, 600, 300), &[]).is_none());
    assert!(build_roi_scoped_table_grid(&gray, (600, 90, 600, 300), &prose).is_none());
}

#[test]
fn layout_picture_veto_roi_validity_and_suspicious_digital_grid() {
    let grid_chart = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 300,
        y2: 300,
        row_bounds: vec![100, 200, 300],
        col_bounds: vec![100, 200, 300],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let grid_both = DetectedGrid {
        x1: 400,
        y1: 100,
        x2: 600,
        y2: 300,
        row_bounds: vec![100, 200, 300],
        col_bounds: vec![400, 500, 600],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let grid_unmatched = DetectedGrid {
        x1: 100,
        y1: 400,
        x2: 300,
        y2: 500,
        row_bounds: vec![400, 450, 500],
        col_bounds: vec![100, 200, 300],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let pictures = [(100.0, 100.0, 270.0, 300.0), (400.0, 100.0, 520.0, 300.0)];
    let tables = [(400.0, 100.0, 540.0, 300.0)];

    let kept = filter_bordered_grids_by_layout(
        vec![grid_chart, grid_both.clone(), grid_unmatched.clone()],
        &tables,
        &pictures,
    );
    assert_eq!(kept, vec![grid_both, grid_unmatched]);

    // is_valid_roi_bordered_grid
    let banner_grid = DetectedGrid {
        x1: 50,
        y1: 100,
        x2: 850,
        y2: 164,
        row_bounds: vec![100, 164],
        col_bounds: vec![50, 300, 600, 850],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    assert!(!is_valid_roi_bordered_grid(&banner_grid, (0, 0, 900, 472)));

    let full_grid = DetectedGrid {
        x1: 50,
        y1: 100,
        x2: 850,
        y2: 460,
        row_bounds: vec![100, 172, 244, 316, 388, 460],
        col_bounds: vec![50, 300, 600, 850],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    assert!(is_valid_roi_bordered_grid(&full_grid, (0, 0, 900, 472)));

    // has_suspicious_digital_bordered_grid
    let banner_tokens = [
        tok("ColA", 70.0, 115.0, 130.0, 140.0, 1.0),
        tok("ColB", 320.0, 115.0, 380.0, 140.0, 1.0),
        tok("ColC", 620.0, 115.0, 680.0, 140.0, 1.0),
    ];
    assert!(has_suspicious_digital_bordered_grid(
        &[banner_grid],
        &banner_tokens,
        1000,
        1000
    ));

    let chart_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 700,
        y2: 600,
        row_bounds: vec![100, 200, 300, 400, 500, 600],
        col_bounds: vec![100, 200, 300, 400, 500, 600, 700],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let chart_tokens = [
        tok("10", 120.0, 130.0, 150.0, 155.0, 1.0),
        tok("20", 320.0, 230.0, 350.0, 255.0, 1.0),
        tok("30", 520.0, 430.0, 550.0, 455.0, 1.0),
    ];
    assert!(has_suspicious_digital_bordered_grid(
        &[chart_grid],
        &chart_tokens,
        1000,
        1000
    ));

    let clean_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 500,
        y2: 450,
        row_bounds: vec![100, 150, 200, 250, 300, 350, 400, 450],
        col_bounds: vec![100, 200, 300, 400, 500],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let mut clean_tokens = Vec::new();
    for r in 0..6 {
        for c in 0..4 {
            let x1 = 100.0 + c as f32 * 100.0 + 15.0;
            let y1 = 100.0 + r as f32 * 50.0 + 12.0;
            clean_tokens.push(tok(&format!("v{r}{c}"), x1, y1, x1 + 40.0, y1 + 20.0, 1.0));
        }
    }
    assert!(!has_suspicious_digital_bordered_grid(
        &[clean_grid],
        &clean_tokens,
        1000,
        1000
    ));
}

#[test]
fn borderless_prose_filter_rejects_newsletters_and_preserves_real_tables() {
    let page = blank_page(1000, 1200);

    // 1. Wide 2-col wrapped-prose article -> rejected
    let article_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 900,
        y2: 400,
        row_bounds: (0..7).map(|i| 100 + i * 50).collect(),
        col_bounds: vec![100, 480, 900],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let article_rows: [&[&str]; 6] = [
        &[
            "The quarterly report discusses how",
            "Recent studies continue to demonstrate",
        ],
        &[
            "market volatility affected regional",
            "that careful liquidity management helps",
        ],
        &[
            "operating margins across several",
            "protect portfolios from unexpected",
        ],
        &[
            "industrial sectors during the",
            "macroeconomic downturns throughout the",
        ],
        &[
            "second half of the fiscal year.",
            "entire business cycle and beyond.",
        ],
        &[
            "Management expects steady growth.",
            "Analysts remain broadly optimistic.",
        ],
    ];
    let article_toks = tokens_for_grid(&article_grid, &article_rows, 25.0);
    assert!(map_tokens_to_table(&article_toks, &article_grid, &page, 1, true, false).is_empty());

    let detected_article = detect_borderless_tables(&article_toks, 1000, 1200, &[]);
    assert!(!detected_article.is_empty());
    for g in &detected_article {
        assert!(map_tokens_to_table(&article_toks, g, &page, 1, true, false).is_empty());
    }

    // 2. Narrower 5x3 newsletter + sidebar -> rejected
    let news_grid = DetectedGrid {
        x1: 440,
        y1: 400,
        x2: 930,
        y2: 650,
        row_bounds: (0..6).map(|i| 400 + i * 50).collect(),
        col_bounds: vec![440, 620, 740, 930],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let news_rows: [&[&str]; 5] = [
        &["Transfer Research", "", "SPOTLIGHT"],
        &["(STTR) program", "", "3 New Resource"],
        &["supports the work", "", "Enhances Tools"],
        &["development and", "", "4 NIAAA Expands"],
        &["commercialization of", "", "Factsheet News"],
    ];
    let news_toks = tokens_for_grid(&news_grid, &news_rows, 8.0);
    assert!(map_tokens_to_table(&news_toks, &news_grid, &page, 1, true, false).is_empty());

    // 3. Exemption A: 6-col borderless RFC bitfield table -> preserved
    let rfc_grid = DetectedGrid {
        x1: 110,
        y1: 400,
        x2: 860,
        y2: 880,
        row_bounds: (0..9).map(|i| 400 + i * 60).collect(),
        col_bounds: vec![110, 180, 250, 320, 390, 460, 860],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let rfc_rows: [&[&str]; 8] = [
        &["0", "0", "1", "0", "0", "Unused."],
        &[
            "0",
            "0",
            "1",
            "0",
            "1",
            "The Gregorian time-based UUID specified in",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "2",
            "this document for timestamp ordering.",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "3",
            "Reserved for DCE Security version, with",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "4",
            "embedded POSIX UUIDs specified here.",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "5",
            "The name-based version specified in this",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "6",
            "document that uses MD5 hashing rules.",
        ],
        &[
            "0",
            "0",
            "1",
            "0",
            "7",
            "Reserved for future UUID definition.",
        ],
    ];
    let rfc_toks = tokens_for_grid(&rfc_grid, &rfc_rows, 8.0);
    let rfc_tbl = map_tokens_to_table(&rfc_toks, &rfc_grid, &page, 1, true, false);
    assert_eq!(rfc_tbl.num_rows(), 8);
    assert_eq!(rfc_tbl.num_columns(), 6);

    // 4. Exemption B: 5x2 invoice block -> preserved
    let inv_grid = DetectedGrid {
        x1: 420,
        y1: 700,
        x2: 910,
        y2: 950,
        row_bounds: (0..6).map(|i| 700 + i * 50).collect(),
        col_bounds: vec![420, 740, 910],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let inv_rows: [&[&str]; 5] = [
        &["auf Betrag von frs.", "207.30"],
        &["netto rabatt abzug", "3393.40"],
        &["warenumsatz steuer", "136.--"],
        &["spesen verpackung", "45.--"],
        &["restbetrag netto", "3074.40"],
    ];
    let inv_toks = tokens_for_grid(&inv_grid, &inv_rows, 8.0);
    let inv_tbl = map_tokens_to_table(&inv_toks, &inv_grid, &page, 1, true, false);
    assert_eq!(inv_tbl.num_rows(), 5);
    assert_eq!(inv_tbl.num_columns(), 2);

    // 5. Bordered tables & filter_borderless_prose=false are preserved
    let mut bordered_article = article_grid.clone();
    bordered_article.has_borders = true;
    assert!(
        !map_tokens_to_table(&article_toks, &bordered_article, &page, 1, true, false).is_empty()
    );

    let opt = MapTableOptions {
        filter_borderless_prose: false,
        ..Default::default()
    };
    assert!(map_tokens_to_table_with_options(&article_toks, &article_grid, &page, &opt).is_some());
}

#[test]
fn rtl_cell_token_ordering_and_column_preservation() {
    let page = blank_page(800, 400);
    let grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 700,
        y2: 220,
        row_bounds: vec![100, 160, 220],
        col_bounds: vec![100, 400, 700],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let tokens = [
        // Row 0: pure ASCII in col 0 stays LTR even when rtl=true; mixed RTL+digits in col 1 reverses
        tok("Hello", 120.0, 120.0, 190.0, 144.0, 0.99),
        tok("World", 210.0, 120.0, 290.0, 144.0, 0.99),
        tok("100", 420.0, 120.0, 460.0, 144.0, 0.99),
        tok("שלום", 500.0, 120.0, 580.0, 144.0, 0.99),
        // Row 1: LTR-majority + RTL token stays LTR when rtl=false, reverses when rtl=true
        tok("Invoice", 120.0, 180.0, 210.0, 204.0, 0.99),
        tok("אב", 230.0, 180.0, 270.0, 204.0, 0.99),
        tok("250", 450.0, 180.0, 500.0, 204.0, 0.99),
    ];

    let tbl_rtl = map_tokens_to_table(&tokens, &grid, &page, 1, true, true);
    assert_eq!(tbl_rtl.rows[0], vec!["Hello World", "שלום 100"]);
    assert_eq!(tbl_rtl.rows[1], vec!["אב Invoice", "250"]);

    let tbl_ltr = map_tokens_to_table(&tokens, &grid, &page, 1, true, false);
    assert_eq!(tbl_ltr.rows[0], vec!["Hello World", "שלום 100"]);
    assert_eq!(tbl_ltr.rows[1], vec!["Invoice אב", "250"]);
}

#[test]
fn real_sample_pdfs_detect_and_map_tables_accurately() {
    if !pdfium_ready() {
        return;
    }

    // 1. samples/multiple_tables.pdf: two stacked tables separated by prose (7x4 and 3x3)
    let cfg1 = ExtractionConfig {
        pages: Some("1".to_owned()),
        ..Default::default()
    };
    let (multi_pages, _) =
        load_input_pages(InputSource::Path(sample_path("multiple_tables.pdf")), &cfg1)
            .expect("load multiple_tables.pdf");
    let mp = &multi_pages[0];
    let m_gray = rgb_to_gray(&mp.image);
    let m_grids = detect_bordered_tables(&m_gray, 1, 2);
    assert_eq!(m_grids.len(), 2, "expected 2 tables in multiple_tables.pdf");
    assert_eq!((m_grids[0].num_rows(), m_grids[0].num_cols()), (7, 4));
    assert_eq!((m_grids[1].num_rows(), m_grids[1].num_cols()), (3, 3));

    let m_toks = mp.native_tokens.as_deref().expect("native tokens");
    let t0 = map_tokens_to_table(m_toks, &m_grids[0], mp, 1, true, false);
    let t1 = map_tokens_to_table(m_toks, &m_grids[1], mp, 2, true, false);
    assert_eq!(t0.rows[0], vec!["1", "Ghfhbdhj", "1", "Hgfdhgjsdhjdsf"]);
    assert_eq!(t0.rows[6], vec!["Hjdhshj", "Hjhjhh", "Ddnj", "dsxv"]);
    assert_eq!(t1.rows[0], vec!["Trtrt", "H", "Gh"]);
    assert_eq!(t1.rows[2], vec!["Hv", "Bhjb", "hg"]);

    // 2. samples/twotables_1.pdf: 3x10 and 5x9 (with horizontal merge (0, 0, 9))
    let (two_pages, _) = load_input_pages(InputSource::Path(sample_path("twotables_1.pdf")), &cfg1)
        .expect("load twotables_1.pdf");
    let tp = &two_pages[0];
    let t_gray = rgb_to_gray(&tp.image);
    let t_grids = detect_bordered_tables(&t_gray, 1, 2);
    assert_eq!(t_grids.len(), 2, "expected 2 tables in twotables_1.pdf");
    assert_eq!((t_grids[0].num_rows(), t_grids[0].num_cols()), (3, 10));
    assert_eq!((t_grids[1].num_rows(), t_grids[1].num_cols()), (5, 9));
    assert!(t_grids[1].cell_merges.contains(&(0, 0, 9)));

    let t_toks = tp.native_tokens.as_deref().expect("native tokens");
    let tw0 = map_tokens_to_table(t_toks, &t_grids[0], tp, 1, true, false);
    let tw1 = map_tokens_to_table(t_toks, &t_grids[1], tp, 2, true, false);
    assert_eq!(tw0.rows[0][0], "Sl. No.");
    assert_eq!(tw0.rows[1][1], "West Bengal");
    assert!(tw1.rows[0][0].contains("DISEASE OUTBREAKS"));
    assert_eq!(tw1.rows[1][0], "Sl. No");

    // 3. samples/warn_report.pdf page 1: 37x7 table, not suspicious digital grid
    let (warn_pages, total_warn) =
        load_input_pages(InputSource::Path(sample_path("warn_report.pdf")), &cfg1)
            .expect("load warn_report.pdf");
    assert_eq!(total_warn, 16);
    let wp = &warn_pages[0];
    let w_gray = rgb_to_gray(&wp.image);
    let w_grids = detect_bordered_tables(&w_gray, 1, 2);
    assert_eq!(w_grids.len(), 1);
    assert_eq!((w_grids[0].num_rows(), w_grids[0].num_cols()), (37, 7));
    let w_toks = wp.native_tokens.as_deref().expect("native tokens");
    assert!(!has_suspicious_digital_bordered_grid(
        &w_grids, w_toks, wp.width, wp.height
    ));
    let wt = map_tokens_to_table(w_toks, &w_grids[0], wp, 1, true, false);
    assert_eq!(wt.rows[0][0], "Notice Date");
    assert_eq!(wt.rows[1][3], "Maxim Integrated Product");

    // 4. samples/foo.pdf: 7x7 with horizontal merge (0, 3, 7)
    let (foo_pages, _) =
        load_input_pages(InputSource::Path(sample_path("foo.pdf")), &cfg1).expect("load foo.pdf");
    let fp = &foo_pages[0];
    let f_gray = rgb_to_gray(&fp.image);
    let f_grids = detect_bordered_tables(&f_gray, 1, 2);
    assert_eq!(f_grids.len(), 1);
    assert_eq!((f_grids[0].num_rows(), f_grids[0].num_cols()), (7, 7));
    assert!(f_grids[0].cell_merges.contains(&(0, 3, 7)));

    // 5. samples/background_checks.pdf: 14x25 bordered bands -> 58 rows with implicit_rows=true
    let (bg_pages, _) = load_input_pages(
        InputSource::Path(sample_path("background_checks.pdf")),
        &cfg1,
    )
    .expect("load background_checks.pdf");
    let bp = &bg_pages[0];
    let b_gray = rgb_to_gray(&bp.image);
    let b_grids = detect_bordered_tables(&b_gray, 1, 2);
    assert_eq!(b_grids.len(), 1);
    assert_eq!((b_grids[0].num_rows(), b_grids[0].num_cols()), (14, 25));
    assert!(b_grids[0].cell_merges.contains(&(0, 0, 25)));
    let b_toks = bp.native_tokens.as_deref().expect("native tokens");
    let bt = map_tokens_to_table(b_toks, &b_grids[0], bp, 1, true, false);
    assert_eq!(bt.num_rows(), 58);
    assert_eq!(bt.num_columns(), 25);

    // 6. Parallel multi-table detection is strictly deterministic across repeated runs
    let t_grids_repeat = detect_bordered_tables(&t_gray, 1, 2);
    assert_eq!(t_grids, t_grids_repeat);
}

#[test]
fn borderless_4col_wide_text_subrows_and_quality_metrics() {
    let page = blank_page(1200, 1000);

    // 1. 4-column borderless token table
    let tokens_4col = [
        tok("Code", 80.0, 100.0, 140.0, 120.0, 0.99),
        tok("Name", 300.0, 100.0, 380.0, 120.0, 0.99),
        tok("Region", 580.0, 100.0, 670.0, 120.0, 0.99),
        tok("Status", 860.0, 100.0, 950.0, 120.0, 0.99),
        tok("A01", 80.0, 150.0, 130.0, 170.0, 0.98),
        tok("Alpha", 300.0, 150.0, 370.0, 170.0, 0.97),
        tok("North", 580.0, 150.0, 650.0, 170.0, 0.96),
        tok("Active", 860.0, 150.0, 940.0, 170.0, 0.99),
        tok("B02", 80.0, 200.0, 130.0, 220.0, 0.98),
        tok("Beta", 300.0, 200.0, 360.0, 220.0, 0.95),
        tok("South", 580.0, 200.0, 650.0, 220.0, 0.94),
        tok("Pending", 860.0, 200.0, 960.0, 220.0, 0.97),
        tok("C03", 80.0, 250.0, 130.0, 270.0, 0.99),
        tok("Gamma", 300.0, 250.0, 390.0, 270.0, 0.98),
        tok("West", 580.0, 250.0, 640.0, 270.0, 0.97),
        tok("Closed", 860.0, 250.0, 940.0, 270.0, 0.99),
    ];
    let bl_grids = detect_borderless_tables(&tokens_4col, 1200, 1000, &[]);
    assert_eq!(bl_grids.len(), 1);
    assert_eq!((bl_grids[0].num_rows(), bl_grids[0].num_cols()), (4, 4));
    let bl_tbl = map_tokens_to_table(&tokens_4col, &bl_grids[0], &page, 1, true, false);
    assert_eq!(bl_tbl.rows[0], vec!["Code", "Name", "Region", "Status"]);
    assert_eq!(bl_tbl.rows[3], vec!["C03", "Gamma", "West", "Closed"]);

    // 2. All-text 3-line tall band with wide gaps (>= 0.65 * median_h) splits into implicit subrows
    //    AND track_cell_confidences computes grid quality counts excluding empty edge ghost cols.
    let grid_with_ghost = DetectedGrid {
        x1: 40,
        y1: 50,
        x2: 960,
        y2: 350,
        row_bounds: vec![50, 56, 300, 350],
        col_bounds: vec![40, 50, 350, 650, 950, 960],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let text_band_tokens = [
        // Row 0 (y=50..56): thin 6px empty decorative sliver
        // Row 1 (y=56..300): 3 widely-spaced all-text records across cols 1..=3
        tok("Alice", 80.0, 70.0, 160.0, 90.0, 0.92),
        tok("Eng", 380.0, 70.0, 440.0, 90.0, 0.95),
        tok("Seattle", 680.0, 70.0, 780.0, 90.0, 0.91),
        tok("Bob", 80.0, 130.0, 140.0, 150.0, 0.94),
        tok("Sales", 380.0, 130.0, 450.0, 150.0, 0.96),
        tok("Boston", 680.0, 130.0, 770.0, 150.0, 0.93),
        tok("Cara", 80.0, 190.0, 150.0, 210.0, 0.97),
        tok("Ops", 380.0, 190.0, 430.0, 210.0, 0.98),
        tok("Austin", 680.0, 190.0, 770.0, 210.0, 0.90),
        // Row 2 (y=300..350): empty row kept in effective grid (not a thin border sliver)
    ];
    let opts = MapTableOptions {
        track_cell_confidences: true,
        ..Default::default()
    };
    let q_tbl = map_tokens_to_table_with_options(&text_band_tokens, &grid_with_ghost, &page, &opts)
        .expect("expected quality-tracked table");
    assert_eq!(q_tbl.num_rows(), 5);
    assert_eq!(q_tbl.rows[1][1..4], ["Alice", "Eng", "Seattle"]);
    assert_eq!(q_tbl.rows[2][1..4], ["Bob", "Sales", "Boston"]);
    assert_eq!(q_tbl.rows[3][1..4], ["Cara", "Ops", "Austin"]);
    assert_eq!(q_tbl.detected_grid_rows, Some(4));
    assert_eq!(q_tbl.detected_grid_cells, Some(12));
    assert_eq!(q_tbl.ocr_populated_cells, Some(9));
    assert_eq!(q_tbl.dropped_empty_rows, 1);
    let confs = q_tbl.cell_confidences.as_ref().expect("cell confidences");
    assert_eq!(confs.len(), 5);
    assert!(confs[1][1].is_some());
    assert!(confs[1][0].is_none());
}

#[test]
fn build_roi_scoped_table_grid_compensates_inflated_native_loose_heights() {
    use pdf_table_extractor::cv_tables::build_roi_scoped_table_grid_with_options;

    let page = blank_page(1200, 1000);
    let gray = image::GrayImage::from_pixel(1200, 1000, image::Luma([255]));
    let row_h = 42.0_f32;
    let y_rows = [120.0_f32, 175.0, 230.0, 285.0];
    let data = [
        ("Item", "Name", "Qty", "Price"),
        ("Blue", "Widget", "12", "19,50"),
        ("Red", "Gadget", "8", "42,00"),
        ("Green", "Sensor", "3", "105,25"),
    ];
    let mut tokens = Vec::new();
    for (&y, &(w1, w2, c1, c2)) in y_rows.iter().zip(data.iter()) {
        tokens.push(tok(w1, 120.0, y, 185.0, y + row_h, 1.0));
        tokens.push(tok(w2, 195.0, y, 260.0, y + row_h, 1.0));
        tokens.push(tok(c1, 312.0, y, 440.0, y + row_h, 1.0));
        tokens.push(tok(c2, 492.0, y, 610.0, y + row_h, 1.0));
    }

    let roi = (100, 100, 800, 350);
    assert!(build_roi_scoped_table_grid(&gray, roi, &tokens).is_none());

    let grid = build_roi_scoped_table_grid_with_options(&gray, roi, &tokens, true)
        .expect("tight_native_gaps=true should recover compact digital table");
    assert_eq!((grid.num_rows(), grid.num_cols()), (4, 3));
    let tbl = map_tokens_to_table(&tokens, &grid, &page, 1, true, false);
    assert_eq!(
        tbl.rows,
        vec![
            vec!["Item Name", "Qty", "Price"],
            vec!["Blue Widget", "12", "19,50"],
            vec!["Red Gadget", "8", "42,00"],
            vec!["Green Sensor", "3", "105,25"],
        ]
    );

    // Guardrail: single-column prose with normal inter-word spaces stays rejected.
    let prose_tokens = [
        tok("First", 120.0, 120.0, 180.0, 162.0, 1.0),
        tok("line", 190.0, 120.0, 240.0, 162.0, 1.0),
        tok("of", 250.0, 120.0, 275.0, 162.0, 1.0),
        tok("prose", 285.0, 120.0, 355.0, 162.0, 1.0),
        tok("Second", 120.0, 175.0, 200.0, 217.0, 1.0),
        tok("line", 210.0, 175.0, 260.0, 217.0, 1.0),
        tok("continues", 270.0, 175.0, 375.0, 217.0, 1.0),
    ];
    assert!(build_roi_scoped_table_grid_with_options(&gray, roi, &prose_tokens, true).is_none());
}

#[test]
fn detect_borderless_tables_recovers_columns_when_summary_row_bridges_gutter() {
    let page = blank_page(1096, 1500);
    // 5 item rows (4 columns) + 1 total row + 1 spanning VAT row that crosses x=386..527.
    let tokens = [
        tok("ItemA", 84.0, 620.0, 342.0, 678.0, 0.99),
        tok("29,000", 527.0, 620.0, 677.0, 678.0, 0.99),
        tok("1", 755.0, 620.0, 786.0, 678.0, 0.99),
        tok("29,000", 886.0, 620.0, 1045.0, 678.0, 0.99),
        tok("ItemB", 86.0, 670.0, 386.0, 728.0, 0.99),
        tok("14,000", 532.0, 670.0, 676.0, 728.0, 0.99),
        tok("1", 755.0, 670.0, 786.0, 728.0, 0.99),
        tok("14,000", 892.0, 670.0, 1045.0, 728.0, 0.99),
        tok("ItemC", 87.0, 720.0, 339.0, 778.0, 0.99),
        tok("13,000", 532.0, 720.0, 676.0, 778.0, 0.99),
        tok("1", 754.0, 720.0, 789.0, 778.0, 0.99),
        tok("13,000", 893.0, 720.0, 1045.0, 778.0, 0.99),
        tok("ItemD", 83.0, 770.0, 342.0, 828.0, 0.99),
        tok("14,000", 534.0, 770.0, 676.0, 828.0, 0.99),
        tok("1", 754.0, 770.0, 789.0, 828.0, 0.99),
        tok("14,000", 894.0, 770.0, 1045.0, 828.0, 0.99),
        tok("Cola", 86.0, 820.0, 184.0, 878.0, 0.99),
        tok("2,000", 549.0, 820.0, 676.0, 878.0, 0.99),
        tok("3", 752.0, 820.0, 788.0, 878.0, 0.99),
        tok("6,000", 909.0, 820.0, 1045.0, 878.0, 0.99),
        // Total row
        tok("Total", 83.0, 920.0, 208.0, 978.0, 0.99),
        tok("76,000", 890.0, 920.0, 1055.0, 978.0, 0.99),
        // Spanning VAT row bridging x=290..721 across Col 1..Col 2
        tok("VAT", 290.0, 1020.0, 449.0, 1078.0, 0.99),
        tok("TaxableBase", 443.0, 1020.0, 721.0, 1078.0, 0.99),
        tok("69,094", 886.0, 1020.0, 1044.0, 1078.0, 0.99),
    ];

    let grids = detect_borderless_tables(&tokens, 1096, 1500, &[]);
    assert_eq!(grids.len(), 1);
    assert!(grids[0].num_cols() >= 3);
    let tbl =
        map_tokens_to_table_with_options(&tokens, &grids[0], &page, &MapTableOptions::default())
            .expect("borderless receipt table must extract");
    assert_eq!(tbl.rows.len(), 7);
    assert_eq!(tbl.rows[0][0], "ItemA");
    assert_eq!(tbl.rows[0].last().unwrap(), "29,000");
    assert_eq!(tbl.rows[5].last().unwrap(), "76,000");
}

#[test]
fn detect_borderless_tables_tight_gutter_closeup_photo_and_prose_guard() {
    let page = blank_page(1200, 1600);
    // 4 receipt item rows modeled on inet_cam_swiss_receipt.jpg (med_h=46, max gap on row 2 = 43px)
    let receipt_tokens = [
        tok("2xLatte Macchiato", 197.0, 592.0, 504.0, 638.0, 0.99),
        tok("à", 544.0, 592.0, 574.0, 638.0, 0.99),
        tok("4.50", 611.0, 592.0, 699.0, 638.0, 0.99),
        tok("CHF", 710.0, 592.0, 778.0, 638.0, 0.99),
        tok("9.00", 836.0, 592.0, 918.0, 638.0, 0.99),
        tok("1xGloki", 201.0, 640.0, 326.0, 686.0, 0.99),
        tok("à", 546.0, 640.0, 575.0, 686.0, 0.99),
        tok("5.00", 610.0, 640.0, 697.0, 686.0, 0.99),
        tok("CHF", 715.0, 640.0, 778.0, 686.0, 0.99),
        tok("5.00", 836.0, 640.0, 919.0, 686.0, 0.99),
        tok("1xSchweinschnitzel", 200.0, 688.0, 522.0, 734.0, 0.99),
        tok("à", 544.0, 688.0, 574.0, 734.0, 0.99),
        tok("22.00", 594.0, 688.0, 699.0, 734.0, 0.99),
        tok("CHF", 717.0, 688.0, 779.0, 734.0, 0.99),
        tok("22.00", 822.0, 688.0, 919.0, 734.0, 0.99),
        tok("1xChässpätzli", 201.0, 736.0, 432.0, 782.0, 0.99),
        tok("à", 549.0, 736.0, 576.0, 782.0, 0.99),
        tok("18.50", 600.0, 736.0, 697.0, 782.0, 0.99),
        tok("CHF", 717.0, 736.0, 781.0, 782.0, 0.99),
        tok("18.50", 826.0, 736.0, 921.0, 782.0, 0.99),
    ];

    let grids = detect_borderless_tables(&receipt_tokens, 1200, 1600, &[]);
    assert_eq!(grids.len(), 1);
    assert!(grids[0].num_cols() >= 3);
    let tbl = map_tokens_to_table_with_options(
        &receipt_tokens,
        &grids[0],
        &page,
        &MapTableOptions::default(),
    )
    .expect("tight-gutter receipt table must extract");
    assert_eq!(tbl.rows.len(), 4);
    assert_eq!(tbl.rows[0][0], "2xLatte Macchiato");
    assert_eq!(tbl.rows[0].last().unwrap(), "9.00");
    assert_eq!(tbl.rows[2][0], "1xSchweinschnitzel");
    assert_eq!(tbl.rows[2].last().unwrap(), "22.00");

    // Guardrail: large-font running prose with staggered normal word gaps must still yield 0 grids.
    let prose_tokens = [
        tok("This", 180.0, 200.0, 290.0, 246.0, 0.99),
        tok("document", 310.0, 200.0, 520.0, 246.0, 0.99),
        tok("contains", 540.0, 200.0, 740.0, 246.0, 0.99),
        tok("ordinary", 760.0, 200.0, 940.0, 246.0, 0.99),
        tok("paragraphs", 180.0, 255.0, 420.0, 301.0, 0.99),
        tok("that", 440.0, 255.0, 535.0, 301.0, 0.99),
        tok("never", 555.0, 255.0, 690.0, 301.0, 0.99),
        tok("form", 710.0, 255.0, 830.0, 301.0, 0.99),
        tok("columns", 180.0, 310.0, 360.0, 356.0, 0.99),
        tok("even", 380.0, 310.0, 490.0, 356.0, 0.99),
        tok("when", 510.0, 310.0, 640.0, 356.0, 0.99),
        tok("photographed", 660.0, 310.0, 950.0, 356.0, 0.99),
        tok("closely", 180.0, 365.0, 340.0, 411.0, 0.99),
        tok("by", 360.0, 365.0, 420.0, 411.0, 0.99),
        tok("a", 440.0, 365.0, 470.0, 411.0, 0.99),
        tok("smartphone", 490.0, 365.0, 760.0, 411.0, 0.99),
    ];
    assert!(detect_borderless_tables(&prose_tokens, 1200, 1600, &[]).is_empty());
}

#[test]
fn consensus_column_bands_preserves_wide_primary_gutter_over_optional_prefix() {
    use pdf_table_extractor::cv_tables::find_consensus_column_bands;

    // 6 rows: left description [100..250], wide 180px primary gutter [250..430], optional "USD"
    // on only 2 of 6 rows [430..470], narrower 35px gutter [470..505], right amount [505..590].
    let lines = vec![
        vec![
            tok("Item 1", 100.0, 100.0, 250.0, 128.0, 0.99),
            tok("USD", 430.0, 100.0, 470.0, 128.0, 0.99),
            tok("10.00", 505.0, 100.0, 590.0, 128.0, 0.99),
        ],
        vec![
            tok("Item 2", 100.0, 140.0, 250.0, 168.0, 0.99),
            tok("20.00", 505.0, 140.0, 590.0, 168.0, 0.99),
        ],
        vec![
            tok("Item 3", 100.0, 180.0, 250.0, 208.0, 0.99),
            tok("USD", 430.0, 180.0, 470.0, 208.0, 0.99),
            tok("30.00", 505.0, 180.0, 590.0, 208.0, 0.99),
        ],
        vec![
            tok("Item 4", 100.0, 220.0, 250.0, 248.0, 0.99),
            tok("40.00", 505.0, 220.0, 590.0, 248.0, 0.99),
        ],
        vec![
            tok("Item 5", 100.0, 260.0, 250.0, 288.0, 0.99),
            tok("50.00", 505.0, 260.0, 590.0, 288.0, 0.99),
        ],
        vec![
            tok("Item 6", 100.0, 300.0, 250.0, 328.0, 0.99),
            tok("60.00", 505.0, 300.0, 590.0, 328.0, 0.99),
        ],
    ];
    let bands = find_consensus_column_bands(&lines, 30.0, 20.0, 0.20, 0.50);
    assert_eq!(bands.len(), 2);
    // Split must occur in the wide primary gutter (x=250..430), keeping "USD" with the price side.
    assert!(bands[0].1 <= 260.0);
    assert!(bands[1].0 >= 420.0);
}

#[test]
fn map_tokens_to_table_with_diagnostics_increments_prose_rejected_counter() {
    use pdf_table_extractor::cv_tables::map_tokens_to_table_with_diagnostics;

    let page = blank_page(1000, 1000);
    let grid = DetectedGrid {
        x1: 50,
        y1: 100,
        x2: 950,
        y2: 400,
        row_bounds: vec![100, 200, 300, 400],
        col_bounds: vec![50, 500, 950],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let tokens = [
        tok(
            "this is a wrapped paragraph line",
            60.0,
            120.0,
            460.0,
            150.0,
            0.99,
        ),
        tok(
            "continuing smoothly in column two",
            520.0,
            120.0,
            920.0,
            150.0,
            0.99,
        ),
        tok(
            "another lowercase prose sentence here",
            60.0,
            220.0,
            460.0,
            250.0,
            0.99,
        ),
        tok(
            "more regular article words flowing",
            520.0,
            220.0,
            920.0,
            250.0,
            0.99,
        ),
        tok(
            "third wrapped paragraph line continuing",
            60.0,
            320.0,
            460.0,
            350.0,
            0.99,
        ),
        tok(
            "final column of continuous text",
            520.0,
            320.0,
            920.0,
            350.0,
            0.99,
        ),
    ];
    let mut rejected = 0usize;
    let res = map_tokens_to_table_with_diagnostics(
        &tokens,
        &grid,
        &page,
        &MapTableOptions::default(),
        Some(&mut rejected),
    );
    assert!(res.is_none());
    assert_eq!(rejected, 1);
}

#[test]
fn consensus_column_bands_handles_inverted_non_finite_and_extreme_coords() {
    use pdf_table_extractor::cv_tables::find_consensus_column_bands;

    let inverted_lines: Vec<Vec<OcrToken>> = (0..4)
        .map(|row| {
            let y = 100.0 + row as f32 * 30.0;
            vec![
                // Inverted token (x1 > x2) must never panic when building occupancy.
                tok("Bad", 300.0, y, 100.0, y + 20.0, 0.99),
                tok("Item", 60.0, y, 160.0, y + 20.0, 0.99),
                tok("12.50", 340.0, y, 420.0, y + 20.0, 0.99),
            ]
        })
        .collect();
    let bands = find_consensus_column_bands(&inverted_lines, 24.0, 12.0, 0.25, 0.50);
    assert_eq!(bands.len(), 2);

    // Purely inverted / non-finite / extreme coordinates return empty cleanly without panicking.
    let extreme_lines: Vec<Vec<OcrToken>> = (0..4)
        .map(|row| {
            let y = 100.0 + row as f32 * 30.0;
            vec![
                tok("A", f32::NEG_INFINITY, y, 100.0, y + 20.0, 0.99),
                tok("B", -1.0e20, y, 1.0e20, y + 20.0, 0.99),
                tok("C", f32::NAN, y, 200.0, y + 20.0, 0.99),
            ]
        })
        .collect();
    assert!(find_consensus_column_bands(&extreme_lines, 24.0, 12.0, 0.25, 0.50).is_empty());
}

#[test]
fn detect_bordered_tables_preserves_dense_60plus_row_and_col_grids() {
    // 1. Crisp 300-DPI A4 page with a 60-row x 5-col bordered table (row_h=48px, th=2880px).
    let (w, h) = (2480u32, 3508u32);
    let mut gray = GrayImage::from_pixel(w, h, Luma([255]));
    let xs: Vec<u32> = (0..=5).map(|i| 200 + i * 400).collect();
    let ys: Vec<u32> = (0..=60).map(|i| 200 + i * 48).collect();
    for &y in &ys {
        draw_gray_rect(&mut gray, xs[0], y, xs[5] - xs[0] + 2, 2, 0);
    }
    for &x in &xs {
        draw_gray_rect(&mut gray, x, ys[0], 2, ys[60] - ys[0] + 2, 0);
    }
    let grids = detect_bordered_tables(&gray, 1, 2);
    assert_eq!(grids.len(), 1);
    assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (60, 5));

    // 2. Dense 4-row x 60-col wide bordered table (col_w=45px, tw=2700px) must not collapse cols.
    let (w2, h2) = (3000u32, 600u32);
    let mut gray2 = GrayImage::from_pixel(w2, h2, Luma([255]));
    let xs2: Vec<u32> = (0..=60).map(|i| 150 + i * 45).collect();
    let ys2: Vec<u32> = (0..=4).map(|i| 100 + i * 90).collect();
    for &y in &ys2 {
        draw_gray_rect(&mut gray2, xs2[0], y, xs2[60] - xs2[0] + 2, 2, 0);
    }
    for &x in &xs2 {
        draw_gray_rect(&mut gray2, x, ys2[0], 2, ys2[4] - ys2[0] + 2, 0);
    }
    let grids2 = detect_bordered_tables(&gray2, 1, 2);
    assert_eq!(grids2.len(), 1);
    assert_eq!((grids2[0].num_rows(), grids2[0].num_cols()), (4, 60));
}

#[test]
fn detect_bordered_tables_sub_deskew_tilt_recovers_vlines_without_false_merges() {
    use pdf_table_extractor::preprocess::estimate_skew_angle;

    let rotate_rgb = |src: &RgbImage, deg: f64| -> RgbImage {
        let (w, h) = src.dimensions();
        let rad = deg.to_radians();
        let c = rad.cos();
        let s = rad.sin();
        let cx = (w as f64) * 0.5;
        let cy = (h as f64) * 0.5;
        let tx = (1.0 - c) * cx - s * cy;
        let ty = s * cx + (1.0 - c) * cy;
        warp_affine_rgb(
            src,
            [
                c as f32, s as f32, tx as f32, -s as f32, c as f32, ty as f32,
            ],
            w,
            h,
            [255, 255, 255],
        )
    };

    let (w, h) = (2400u32, 3000u32);
    let xs = [300u32, 750, 1200, 1650, 2100];
    let ys: Vec<u32> = (0..=15)
        .map(|i| 500 + ((i as f64) * (2000.0 / 15.0)).round() as u32)
        .collect();

    let draw_rgb_line_rect = |img: &mut RgbImage, x: u32, y: u32, rw: u32, rh: u32| {
        for py in y..(y + rh).min(img.height()) {
            for px in x..(x + rw).min(img.width()) {
                img.put_pixel(px, py, Rgb([0, 0, 0]));
            }
        }
    };

    // 1. Crisp 15-row x 4-col tall bordered table tilted 0.35° and 0.40°.
    let mut base = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for &y in &ys {
        draw_rgb_line_rect(&mut base, xs[0], y, xs[4] - xs[0] + 3, 3);
    }
    for &x in &xs {
        draw_rgb_line_rect(&mut base, x, ys[0], 3, ys[15] - ys[0] + 3);
    }
    for tilt_deg in [0.35_f64, 0.40] {
        let tilted = rotate_rgb(&base, tilt_deg);
        let tilted_gray = rgb_to_gray(&tilted);
        if (tilt_deg - 0.35).abs() < 1e-6 {
            assert!(estimate_skew_angle(&tilted_gray).abs() < 0.5);
        }
        let grids = detect_bordered_tables(&tilted_gray, 1, 2);
        assert_eq!(grids.len(), 1, "tilt={tilt_deg}");
        assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (15, 4));
        assert!(
            grids[0].cell_merges.is_empty(),
            "tilt={tilt_deg} emitted false merges: {:?}",
            grids[0].cell_merges
        );
    }

    // 2. Same tilted tall table WITH a real horizontal merge on row 0 across cols 1..3.
    let mut merged_base = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for &y in &ys {
        draw_rgb_line_rect(&mut merged_base, xs[0], y, xs[4] - xs[0] + 3, 3);
    }
    for &x in &[xs[0], xs[1], xs[3], xs[4]] {
        draw_rgb_line_rect(&mut merged_base, x, ys[0], 3, ys[15] - ys[0] + 3);
    }
    draw_rgb_line_rect(&mut merged_base, xs[2], ys[1], 3, ys[15] - ys[1] + 3);
    let merged_tilted = rotate_rgb(&merged_base, 0.35);
    let merged_grids = detect_bordered_tables(&rgb_to_gray(&merged_tilted), 1, 2);
    assert_eq!(merged_grids.len(), 1);
    assert_eq!(
        (merged_grids[0].num_rows(), merged_grids[0].num_cols()),
        (15, 4)
    );
    assert_eq!(merged_grids[0].cell_merges, vec![(0, 1, 3)]);
}

#[test]
fn solid_block_filter_preserves_dark_zebra_tables_and_rejects_dark_photo_panels() {
    let (w, h) = (1400u32, 1000u32);
    let xs = [100u32, 400, 700, 1000, 1300];
    let ys: Vec<u32> = (0..=6).map(|i| 100 + i * 70).collect();

    // 1. Dark-navy zebra-striped 6x4 bordered table.
    let mut zebra = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for r in 0..6 {
        if r % 2 == 0 {
            for py in ys[r]..ys[r + 1] {
                for px in xs[0]..xs[4] {
                    zebra.put_pixel(px, py, Rgb([30, 58, 95]));
                }
            }
        }
    }
    for &y in &ys {
        for dy in 0..2 {
            for px in xs[0]..=xs[4] {
                zebra.put_pixel(px, y + dy, Rgb([0, 0, 0]));
            }
        }
    }
    for &x in &xs {
        for dx in 0..2 {
            for py in ys[0]..=ys[6] {
                zebra.put_pixel(x + dx, py, Rgb([0, 0, 0]));
            }
        }
    }
    let zebra_grids = detect_bordered_tables(&rgb_to_gray(&zebra), 1, 2);
    assert_eq!(zebra_grids.len(), 1);
    assert_eq!(
        (zebra_grids[0].num_rows(), zebra_grids[0].num_cols()),
        (6, 4)
    );

    // 2. All-dark inverted-theme 6x4 table with crisp light borders.
    let mut dark_tbl = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for py in ys[0]..ys[6] {
        for px in xs[0]..xs[4] {
            dark_tbl.put_pixel(px, py, Rgb([30, 58, 95]));
        }
    }
    for &y in &ys {
        for dy in 0..2 {
            for px in xs[0]..=xs[4] {
                dark_tbl.put_pixel(px, y + dy, Rgb([230, 230, 230]));
            }
        }
    }
    for &x in &xs {
        for dx in 0..2 {
            for py in ys[0]..=ys[6] {
                dark_tbl.put_pixel(x + dx, py, Rgb([230, 230, 230]));
            }
        }
    }
    let dark_grids = detect_bordered_tables(&rgb_to_gray(&dark_tbl), 1, 2);
    assert_eq!(dark_grids.len(), 1);
    assert_eq!((dark_grids[0].num_rows(), dark_grids[0].num_cols()), (6, 4));

    // 3. High-contrast dark graphic panel with irregular heights & missing intersections -> [].
    let mut photo = GrayImage::from_pixel(w, h, Luma([255]));
    draw_gray_rect(&mut photo, 200, 150, 500, 500, 35);
    draw_gray_rect(&mut photo, 210, 160, 230, 50, 235);
    draw_gray_rect(&mut photo, 460, 160, 230, 50, 235);
    draw_gray_rect(&mut photo, 210, 240, 230, 400, 70);
    draw_gray_rect(&mut photo, 460, 240, 230, 400, 80);
    assert!(detect_bordered_tables(&photo, 1, 2).is_empty());
}

#[test]
fn consensus_fallback_in_roi_scoped_and_3band_borderless_tables() {
    let gray = GrayImage::from_pixel(1200, 1000, Luma([255]));
    let row_h = 22.0_f32;
    type CellSpan<'a> = (&'a str, f32, f32);
    let base_rows: [(f32, [CellSpan<'_>; 4]); 5] = [
        (
            120.0,
            [
                ("ItemA", 100.0, 250.0),
                ("10", 370.0, 460.0),
                ("5.00", 610.0, 720.0),
                ("50.00", 850.0, 960.0),
            ],
        ),
        (
            165.0,
            [
                ("ItemB", 100.0, 250.0),
                ("20", 370.0, 460.0),
                ("4.00", 610.0, 720.0),
                ("80.00", 850.0, 960.0),
            ],
        ),
        (
            210.0,
            [
                ("ItemC", 100.0, 250.0),
                ("15", 370.0, 460.0),
                ("6.00", 610.0, 720.0),
                ("90.00", 850.0, 960.0),
            ],
        ),
        (
            255.0,
            [
                ("ItemD", 100.0, 250.0),
                ("5", 370.0, 460.0),
                ("8.00", 610.0, 720.0),
                ("40.00", 850.0, 960.0),
            ],
        ),
        (
            300.0,
            [
                ("ItemE", 100.0, 250.0),
                ("8", 370.0, 460.0),
                ("3.00", 610.0, 720.0),
                ("24.00", 850.0, 960.0),
            ],
        ),
    ];
    let mut base_tokens = Vec::new();
    for (y, cols) in base_rows {
        for (txt, x1, x2) in cols {
            base_tokens.push(tok(txt, x1, y, x2, y + row_h, 1.0));
        }
    }

    // 1. ROI table + 1 spanning subtotal across cols 1-3 + col 4 -> must stay 4 cols (not 2!).
    let sub_row = [
        tok(
            "Subtotal across columns 1 to 3",
            100.0,
            345.0,
            740.0,
            345.0 + row_h,
            1.0,
        ),
        tok("284.00", 850.0, 345.0, 960.0, 345.0 + row_h, 1.0),
    ];
    let mut with_sub = base_tokens.clone();
    with_sub.extend_from_slice(&sub_row);
    let g_sub = build_roi_scoped_table_grid(&gray, (80, 100, 1020, 400), &with_sub)
        .expect("ROI table with spanning subtotal should build");
    assert_eq!(g_sub.num_cols(), 4);
    assert_eq!(g_sub.num_rows(), 6);

    // 2. ROI table + BOTH spanning header across cols 2-4 AND spanning subtotal across cols 1-3 -> 4 cols.
    let hdr_row = [
        tok("Code", 100.0, 75.0, 250.0, 75.0 + row_h, 1.0),
        tok(
            "Quantity / Unit Price / Extended Total",
            370.0,
            75.0,
            960.0,
            75.0 + row_h,
            1.0,
        ),
    ];
    let mut with_both = hdr_row.to_vec();
    with_both.extend_from_slice(&base_tokens);
    with_both.extend_from_slice(&sub_row);
    let g_both = build_roi_scoped_table_grid(&gray, (80, 60, 1020, 400), &with_both)
        .expect("ROI table with dual spanning rows should recover all 4 cols");
    assert_eq!(g_both.num_cols(), 4);
    assert_eq!(g_both.num_rows(), 7);

    // 3. detect_borderless_tables: 4-col table where 1 spanning row bridges ONLY cols 1-2 -> 4 cols!
    let mut with_bridge = base_tokens;
    with_bridge.push(tok(
        "Combined Label & Qty",
        100.0,
        345.0,
        460.0,
        345.0 + row_h,
        1.0,
    ));
    with_bridge.push(tok("0.00", 610.0, 345.0, 720.0, 345.0 + row_h, 1.0));
    with_bridge.push(tok("284.00", 850.0, 345.0, 960.0, 345.0 + row_h, 1.0));
    let bl_grids = detect_borderless_tables(&with_bridge, 1200, 1000, &[]);
    assert_eq!(bl_grids.len(), 1);
    assert_eq!(bl_grids[0].num_cols(), 4);
    assert_eq!(bl_grids[0].num_rows(), 6);
}

#[test]
fn borderless_prose_filter_full_width_invoice_and_exemption_boundaries() {
    let (page_w, page_h) = (1000u32, 1200u32);
    let page = blank_page(page_w, page_h);
    let map_rows = |grid: &DetectedGrid, data: &[&[&str]]| -> Option<Vec<Vec<String>>> {
        let mut toks = Vec::new();
        for (r, row) in data.iter().enumerate() {
            let y1 = (grid.row_bounds[r] + 10) as f32;
            for (c, txt) in row.iter().enumerate() {
                toks.push(tok(
                    txt,
                    (grid.col_bounds[c] + 10) as f32,
                    y1,
                    (grid.col_bounds[c + 1] - 10) as f32,
                    y1 + 18.0,
                    0.99,
                ));
            }
        }
        map_tokens_to_table_with_options(&toks, grid, &page, &MapTableOptions::default())
            .map(|t| t.rows)
    };

    // 1. Full-width (w_norm = 0.75 >= 0.60) 3-col financial invoice -> EXEMPTED.
    let wide_inv3_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 850,
        y2: 350,
        row_bounds: vec![100, 150, 200, 250, 300, 350],
        col_bounds: vec![100, 560, 680, 850],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    let wide_inv3_data: &[&[&str]] = &[
        &["Description", "Qty", "Amount"],
        &["monthly cloud hosting and storage service", "2", "$120.00"],
        &["annual domain renewal and dns routing", "1", "$45.50"],
        &["priority enterprise support tier addon", "3", "$310.00"],
        &["dedicated backup snapshot retention fee", "4", "$89.99"],
    ];
    let got3 = map_rows(&wide_inv3_grid, wide_inv3_data)
        .expect("full-width 3-col financial invoice must not be rejected");
    assert_eq!(got3.len(), 5);
    assert_eq!(got3[1][2], "$120.00");

    // 2. Full-width 2-col borderless invoice table -> EXEMPTED.
    let wide_inv2_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 850,
        y2: 300,
        row_bounds: vec![100, 150, 200, 250, 300],
        col_bounds: vec![100, 680, 850],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    assert!(
        map_rows(
            &wide_inv2_grid,
            &[
                &["monthly cloud hosting and storage service", "$120.00"],
                &["annual domain renewal and dns routing", "$45.50"],
                &["priority enterprise support tier addon", "$310.00"],
                &["dedicated backup snapshot retention fee", "$89.99"],
            ]
        )
        .is_some()
    );

    // 3. Full-width 4-col financial table -> EXEMPTED.
    let wide_inv4_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 900,
        y2: 300,
        row_bounds: vec![100, 150, 200, 250, 300],
        col_bounds: vec![100, 420, 580, 740, 900],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    assert!(
        map_rows(
            &wide_inv4_grid,
            &[
                &[
                    "monthly cloud hosting and storage service",
                    "ACCT-2026-0001",
                    "12,345.67 USD",
                    "$12,345.67"
                ],
                &[
                    "annual domain renewal and dns routing",
                    "ACCT-2026-0002",
                    "1,250.00 USD",
                    "$1,250.00"
                ],
                &[
                    "priority enterprise support tier addon",
                    "ACCT-2026-0003",
                    "3,450.25 USD",
                    "$3,450.25"
                ],
                &[
                    "dedicated backup snapshot retention fee",
                    "ACCT-2026-0004",
                    "890.50 USD",
                    "$890.50"
                ],
            ]
        )
        .is_some()
    );

    // 4. Wide 2-col prose with narrow line-number margin (col_w_frac = 0.05 < 0.08) -> REJECTED.
    let margin_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 900,
        y2: 300,
        row_bounds: vec![100, 150, 200, 250, 300],
        col_bounds: vec![100, 140, 900],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    assert!(
        map_rows(
            &margin_grid,
            &[
                &[
                    "1",
                    "the quarterly report discusses how volatility affected"
                ],
                &["2", "operating margins across several industrial sectors"],
                &["3", "during the second half of the fiscal year while"],
                &["4", "management expects steady growth across all regions"],
            ]
        )
        .is_none()
    );

    // 5. Wide 3-col prose newsletter + headline sidebar -> REJECTED.
    let wide_news_grid = DetectedGrid {
        x1: 100,
        y1: 100,
        x2: 850,
        y2: 350,
        row_bounds: vec![100, 150, 200, 250, 300, 350],
        col_bounds: vec![100, 420, 620, 850],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    assert!(
        map_rows(
            &wide_news_grid,
            &[
                &[
                    "The quarterly report discusses how",
                    "Editorial Notes",
                    "SPOTLIGHT"
                ],
                &[
                    "market volatility affected regional",
                    "written by staff",
                    "3 New Resource"
                ],
                &[
                    "operating margins across several",
                    "for spring issue",
                    "Enhances Tools"
                ],
                &[
                    "industrial sectors during the",
                    "published online",
                    "4 NIAAA Expands"
                ],
                &[
                    "second half of the fiscal year.",
                    "archived copies",
                    "Factsheet News"
                ],
            ]
        )
        .is_none()
    );

    // 6. Narrow (< 0.60) invoice block -> EXEMPTED; narrow non-numeric -> REJECTED.
    let narrow_grid = DetectedGrid {
        x1: 420,
        y1: 100,
        x2: 910,
        y2: 300,
        row_bounds: vec![100, 150, 200, 250, 300],
        col_bounds: vec![420, 740, 910],
        has_borders: false,
        cell_merges: Vec::new(),
    };
    assert!(
        map_rows(
            &narrow_grid,
            &[
                &["netto rabatt abzug", "3393.40"],
                &["warenumsatz steuer", "136.--"],
                &["spesen verpackung", "45.--"],
                &["restbetrag netto", "3074.40"],
            ]
        )
        .is_some()
    );
    assert!(
        map_rows(
            &narrow_grid,
            &[
                &["supports the work", "Spotlight"],
                &["development and", "Newsletter"],
                &["commercialization of", "Highlights"],
                &["research programs", "Resources"],
            ]
        )
        .is_none()
    );
}

#[test]
fn map_tokens_preserves_embedded_ltr_phrases_in_rtl_cells() {
    let page = blank_page(1000, 300);
    let grid = DetectedGrid {
        x1: 0,
        y1: 0,
        x2: 950,
        y2: 120,
        row_bounds: vec![0, 60, 120],
        col_bounds: vec![0, 750, 950],
        has_borders: true,
        cell_merges: Vec::new(),
    };
    let cases: &[(&[&str], &str)] = &[
        (&["New", "York", "إلى", "رحلة"], "رحلة إلى New York"),
        (&["ACME", "Global", "Corp", "شركة"], "شركة ACME Global Corp"),
        (&["100", "USD", "المبلغ"], "المبلغ 100 USD"),
        (
            &["غدا", "New", "York", "إلى", "رحلة"],
            "رحلة إلى New York غدا",
        ),
        (&["New", "-", "York", "إلى", "رحلة"], "رحلة إلى New - York"),
        (&["New", "York", ":", "رحلة"], "رحلة : New York"),
        (&["$", "100", "المبلغ"], "المبلغ $ 100"),
        (&["الثاني", "الأول"], "الأول الثاني"),
        (&["ACME", "Global", "Corp"], "ACME Global Corp"),
    ];
    for &(words, expected) in cases {
        let mut toks: Vec<OcrToken> = words
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let x = 10.0 + (i as f32) * 90.0;
                tok(w, x, 10.0, x + 70.0, 35.0, 0.99)
            })
            .collect();
        toks.push(tok("OK", 780.0, 10.0, 900.0, 35.0, 0.99));
        let tbl = map_tokens_to_table(&toks, &grid, &page, 0, false, true);
        assert_eq!(tbl.rows[0][0], expected, "words={words:?}");
    }
}

#[test]
fn detect_bordered_tables_keeps_nested_tables_inside_coarse_outer_frames() {
    let draw_box_outline = |img: &mut GrayImage, x1: u32, y1: u32, x2: u32, y2: u32, w: u32| {
        draw_gray_rect(img, x1, y1, x2 - x1 + w, w, 0);
        draw_gray_rect(img, x1, y2, x2 - x1 + w, w, 0);
        draw_gray_rect(img, x1, y1, w, y2 - y1 + w, 0);
        draw_gray_rect(img, x2, y1, w, y2 - y1 + w, 0);
    };

    // 1. 1400x1400 1-row x 2-col outer form border enclosing an 8-row x 4-col bordered table.
    let (w, h) = (1500u32, 1500u32);
    let mut img = GrayImage::from_pixel(w, h, Luma([255]));
    draw_box_outline(&mut img, 50, 50, 1450, 1450, 3);
    draw_gray_rect(&mut img, 750, 50, 3, 1403, 0);
    let ixs = [780u32, 940, 1100, 1260, 1420];
    let iys: Vec<u32> = (0..=8).map(|i| 200 + i * 100).collect();
    for &y in &iys {
        draw_gray_rect(&mut img, ixs[0], y, ixs[4] - ixs[0] + 2, 2, 0);
    }
    for &x in &ixs {
        draw_gray_rect(&mut img, x, iys[0], 2, iys[8] - iys[0] + 2, 0);
    }
    let grids = detect_bordered_tables(&img, 1, 2);
    assert_eq!(grids.len(), 1);
    assert_eq!((grids[0].num_rows(), grids[0].num_cols()), (8, 4));
    assert!(grids[0].x1 >= 770);

    // 2. 1x2 outer frame enclosing TWO inner bordered tables (one per panel) -> both kept!
    let lxs = [80u32, 280, 480, 680];
    let lys: Vec<u32> = (0..=5).map(|i| 300 + i * 90).collect();
    for &y in &lys {
        draw_gray_rect(&mut img, lxs[0], y, lxs[3] - lxs[0] + 2, 2, 0);
    }
    for &x in &lxs {
        draw_gray_rect(&mut img, x, lys[0], 2, lys[5] - lys[0] + 2, 0);
    }
    let grids_two = detect_bordered_tables(&img, 1, 2);
    assert_eq!(grids_two.len(), 2);
    let mut dims: Vec<(usize, usize)> = grids_two
        .iter()
        .map(|g| (g.num_rows(), g.num_cols()))
        .collect();
    dims.sort_unstable();
    assert_eq!(dims, vec![(5, 3), (8, 4)]);

    // 3. Coarse 2x2 outer form frame enclosing a finer 6x4 table cleanly inside one cell.
    let mut img_2x2 = GrayImage::from_pixel(w, h, Luma([255]));
    draw_box_outline(&mut img_2x2, 50, 50, 1450, 1450, 3);
    draw_gray_rect(&mut img_2x2, 750, 50, 3, 1403, 0);
    draw_gray_rect(&mut img_2x2, 50, 750, 1403, 3, 0);
    let nxs = [780u32, 940, 1100, 1260, 1420];
    let nys: Vec<u32> = (0..=6).map(|i| 800 + i * 90).collect();
    for &y in &nys {
        draw_gray_rect(&mut img_2x2, nxs[0], y, nxs[4] - nxs[0] + 2, 2, 0);
    }
    for &x in &nxs {
        draw_gray_rect(&mut img_2x2, x, nys[0], 2, nys[6] - nys[0] + 2, 0);
    }
    let grids_2x2 = detect_bordered_tables(&img_2x2, 1, 2);
    assert_eq!(grids_2x2.len(), 1);
    assert_eq!((grids_2x2[0].num_rows(), grids_2x2[0].num_cols()), (6, 4));

    // 4. Guardrail: genuine 6x4 table enclosing a tiny 2x2 boxed cell still keeps only the 6x4.
    let mut img_guard = GrayImage::from_pixel(1200, 1000, Luma([255]));
    let gxs = [100u32, 350, 600, 850, 1100];
    let gys: Vec<u32> = (0..=6).map(|i| 100 + i * 130).collect();
    for &y in &gys {
        draw_gray_rect(&mut img_guard, gxs[0], y, gxs[4] - gxs[0] + 3, 3, 0);
    }
    for &x in &gxs {
        draw_gray_rect(&mut img_guard, x, gys[0], 3, gys[6] - gys[0] + 3, 0);
    }
    let sxs = [380u32, 470, 560];
    let sys = [250u32, 295, 340];
    for &y in &sys {
        draw_gray_rect(&mut img_guard, sxs[0], y, sxs[2] - sxs[0] + 2, 2, 0);
    }
    for &x in &sxs {
        draw_gray_rect(&mut img_guard, x, sys[0], 2, sys[2] - sys[0] + 2, 0);
    }
    let grids_guard = detect_bordered_tables(&img_guard, 1, 2);
    assert_eq!(grids_guard.len(), 1);
    assert_eq!(
        (grids_guard[0].num_rows(), grids_guard[0].num_cols()),
        (6, 4)
    );
}
