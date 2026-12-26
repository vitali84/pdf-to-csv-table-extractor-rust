use std::collections::HashSet;

use image::GrayImage;

use crate::cv_tables::DetectedGrid;
use crate::models::OcrToken;

pub(crate) fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Return `true` when `token` center lies inside `(x1, y1, x2, y2)` expanded by `margin`.
pub(crate) fn token_inside_box(token: &OcrToken, bx: (f32, f32, f32, f32), margin: f32) -> bool {
    let cx = token.cx();
    let cy = token.cy();
    cx >= bx.0 - margin && cx <= bx.2 + margin && cy >= bx.1 - margin && cy <= bx.3 + margin
}

/// Cluster indexed `OcrToken` references into horizontal lines sorted top-to-bottom, left-to-right.
///
/// Returns groups of indices into `tokens`.
pub(crate) fn group_tokens_into_lines(tokens: &[&OcrToken], y_tol_factor: f64) -> Vec<Vec<usize>> {
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut ordered: Vec<usize> = (0..tokens.len()).collect();
    ordered.sort_by(|&a, &b| {
        tokens[a]
            .cy()
            .total_cmp(&tokens[b].cy())
            .then_with(|| tokens[a].x1.total_cmp(&tokens[b].x1))
            .then_with(|| a.cmp(&b))
    });

    let mut lines: Vec<Vec<usize>> = Vec::new();
    let mut line_y_sums: Vec<f64> = Vec::new();
    let mut line_ys: Vec<f64> = Vec::new();
    let mut line_hs: Vec<f64> = Vec::new();

    for tok_idx in ordered {
        let tok = tokens[tok_idx];
        let tok_cy = f64::from(tok.cy());
        let tok_h = f64::from(tok.height());
        let mut placed = false;

        for idx in (0..lines.len()).rev() {
            let tol = (y_tol_factor * line_hs[idx].max(tok_h)).max(4.0);
            if (tok_cy - line_ys[idx]).abs() <= tol {
                lines[idx].push(tok_idx);
                let new_sum = line_y_sums[idx] + tok_cy;
                line_y_sums[idx] = new_sum;
                line_ys[idx] = new_sum / (lines[idx].len() as f64);
                if tok_h > line_hs[idx] {
                    line_hs[idx] = tok_h;
                }
                placed = true;
                break;
            }
        }
        if !placed {
            lines.push(vec![tok_idx]);
            line_y_sums.push(tok_cy);
            line_ys.push(tok_cy);
            line_hs.push(tok_h);
        }
    }

    for line in &mut lines {
        line.sort_by(|&a, &b| {
            tokens[a]
                .x1
                .total_cmp(&tokens[b].x1)
                .then_with(|| a.cmp(&b))
        });
    }

    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| line_ys[a].total_cmp(&line_ys[b]).then_with(|| a.cmp(&b)));
    order
        .into_iter()
        .map(|i| std::mem::take(&mut lines[i]))
        .collect()
}

/// Merge nearby tokens on one line into horizontal phrase segments `(x1, x2)`.
fn split_line_into_columns(
    tokens: &[&OcrToken],
    line: &[usize],
    gap_threshold: f64,
) -> Vec<(f64, f64)> {
    if line.is_empty() {
        return Vec::new();
    }
    let first = tokens[line[0]];
    let mut segs: Vec<(f64, f64)> = vec![(f64::from(first.x1), f64::from(first.x2))];
    for &idx in &line[1..] {
        let tok = tokens[idx];
        let last = segs.last_mut().expect("non-empty segs");
        if f64::from(tok.x1) - last.1 <= gap_threshold {
            last.1 = f64::from(tok.x2);
        } else {
            segs.push((f64::from(tok.x1), f64::from(tok.x2)));
        }
    }
    segs
}

/// Merge horizontally overlapping or near-adjacent segments into column x-bands.
fn merge_x_bands(segments: &[(f64, f64)], merge_gap: f64) -> Vec<(f64, f64)> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut ordered = segments.to_vec();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut bands = vec![ordered[0]];
    for (sx1, sx2) in ordered.into_iter().skip(1) {
        let last = bands.last_mut().expect("non-empty bands");
        if sx1 <= last.1 + merge_gap {
            last.1 = last.1.max(sx2);
        } else {
            bands.push((sx1, sx2));
        }
    }
    bands
}

fn build_monotonic_bounds(intervals: &[(f64, f64)], max_dim: u32, pad: f64) -> Vec<u32> {
    let start = ((intervals[0].0 - pad) as i64).max(0) as u32;
    let end = ((intervals.last().expect("non-empty").1 + pad) as i64).min(i64::from(max_dim));
    let mut bounds = Vec::with_capacity(intervals.len() + 1);
    bounds.push(start);
    for pair in intervals.windows(2) {
        let mid = (0.5 * (pair[0].1 + pair[1].0)).round_ties_even() as i64;
        let prev_next = i64::from(*bounds.last().expect("non-empty")) + 1;
        bounds.push(mid.max(prev_next) as u32);
    }
    let prev_next = i64::from(*bounds.last().expect("non-empty")) + 1;
    bounds.push(end.max(prev_next) as u32);
    bounds
}

/// Build strictly increasing integer cell boundaries clamped strictly to `[lo, hi]`.
fn build_clamped_bounds(intervals: &[(f64, f64)], lo: u32, hi: u32, pad: i64) -> Option<Vec<u32>> {
    let n = intervals.len();
    if n < 2 || hi <= lo || (hi - lo) < (n as u32) {
        return None;
    }
    let lo_i = i64::from(lo);
    let hi_i = i64::from(hi);
    let n_i = n as i64;

    let raw_start = (intervals[0].0 - pad as f64) as i64;
    let mut bounds = Vec::with_capacity(n + 1);
    bounds.push(raw_start.clamp(lo_i, hi_i - n_i) as u32);

    for (idx, pair) in intervals.windows(2).enumerate() {
        let raw_mid = (0.5 * (pair[0].1 + pair[1].0)).round_ties_even() as i64;
        let max_allowed = hi_i - (n_i - 1 - idx as i64);
        let prev_next = i64::from(*bounds.last().expect("non-empty")) + 1;
        bounds.push(raw_mid.min(max_allowed).max(prev_next) as u32);
    }

    let raw_end = (intervals[n - 1].1 + pad as f64) as i64;
    let prev_next = i64::from(*bounds.last().expect("non-empty")) + 1;
    bounds.push(raw_end.min(hi_i).max(prev_next) as u32);
    Some(bounds)
}

fn line_y_range(tokens: &[&OcrToken], line: &[usize]) -> (f64, f64) {
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &idx in line {
        let tok = tokens[idx];
        min_y = min_y.min(f64::from(tok.y1));
        max_y = max_y.max(f64::from(tok.y2));
    }
    (min_y, max_y)
}

/// Detect whitespace-aligned borderless tables from OCR tokens outside `exclude_boxes`.
pub fn detect_borderless_tables(
    tokens: &[OcrToken],
    width: u32,
    height: u32,
    exclude_boxes: &[(f32, f32, f32, f32)],
) -> Vec<DetectedGrid> {
    let remaining: Vec<&OcrToken> = tokens
        .iter()
        .filter(|t| !exclude_boxes.iter().any(|&bx| token_inside_box(t, bx, 4.0)))
        .collect();
    if remaining.len() < 6 {
        return Vec::new();
    }

    let lines = group_tokens_into_lines(&remaining, 0.55);
    if lines.len() < 3 {
        return Vec::new();
    }

    let heights: Vec<f64> = remaining.iter().map(|t| f64::from(t.height())).collect();
    let median_h = if heights.is_empty() {
        16.0
    } else {
        median_f64(&heights)
    };
    let gap_threshold = (median_h * 1.8).max(f64::from(width) * 0.03);
    let max_row_gap = (median_h * 3.2).max(f64::from(height) * 0.04);

    let line_segments: Vec<Vec<(f64, f64)>> = lines
        .iter()
        .map(|ln| split_line_into_columns(&remaining, ln, gap_threshold))
        .collect();

    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut current_run: Vec<usize> = Vec::new();
    for (idx, segs) in line_segments.iter().enumerate() {
        if segs.len() >= 2 {
            if let Some(&prev_idx) = current_run.last() {
                let (_, prev_y2) = line_y_range(&remaining, &lines[prev_idx]);
                let (curr_y1, _) = line_y_range(&remaining, &lines[idx]);
                if curr_y1 - prev_y2 > max_row_gap {
                    if current_run.len() >= 3 {
                        runs.push(std::mem::take(&mut current_run));
                    } else {
                        current_run.clear();
                    }
                    current_run.push(idx);
                } else {
                    current_run.push(idx);
                }
            } else {
                current_run.push(idx);
            }
        } else {
            if current_run.len() >= 3 {
                runs.push(std::mem::take(&mut current_run));
            } else {
                current_run.clear();
            }
        }
    }
    if current_run.len() >= 3 {
        runs.push(current_run);
    }

    let mut borderless_grids = Vec::new();
    for run in runs {
        let all_segs: Vec<(f64, f64)> = run
            .iter()
            .flat_map(|&li| line_segments[li].iter().copied())
            .collect();
        let bands = merge_x_bands(&all_segs, median_h * 0.4);
        if bands.len() < 2 {
            continue;
        }

        let mut multi_band_rows = 0usize;
        let mut hit_bands = HashSet::with_capacity(bands.len());
        for &line_idx in &run {
            hit_bands.clear();
            for &(sx1, sx2) in &line_segments[line_idx] {
                for (b_idx, &(bx1, bx2)) in bands.iter().enumerate() {
                    if sx2.min(bx2) - sx1.max(bx1) > 0.0 {
                        hit_bands.insert(b_idx);
                    }
                }
            }
            if hit_bands.len() >= 2 {
                multi_band_rows += 1;
            }
        }
        if (multi_band_rows as f64) / (run.len() as f64) < 0.65 {
            continue;
        }

        let col_bounds = build_monotonic_bounds(&bands, width, 8.0);
        let line_y_ranges: Vec<(f64, f64)> = run
            .iter()
            .map(|&li| line_y_range(&remaining, &lines[li]))
            .collect();
        let row_bounds = build_monotonic_bounds(&line_y_ranges, height, 6.0);

        borderless_grids.push(DetectedGrid {
            x1: col_bounds[0],
            y1: row_bounds[0],
            x2: *col_bounds.last().expect("non-empty col_bounds"),
            y2: *row_bounds.last().expect("non-empty row_bounds"),
            row_bounds,
            col_bounds,
            has_borders: false,
            cell_merges: Vec::new(),
        });
    }

    borderless_grids
}

/// Build a borderless [`DetectedGrid`] inside `roi` while preserving 1-column subheader rows.
pub fn build_roi_scoped_table_grid(
    gray: &GrayImage,
    roi: (u32, u32, u32, u32),
    tokens: &[OcrToken],
) -> Option<DetectedGrid> {
    build_roi_scoped_table_grid_with_options(gray, roi, tokens, false)
}

/// Build a borderless [`DetectedGrid`] inside `roi`, optionally retrying with EM-height-compensated
/// gap thresholds (`tight_native_gaps = true`) for compact digital tables whose PDFium `loose=True`
/// font boxes are ~1.6x-2.1x taller than tight glyph ink heights.
pub fn build_roi_scoped_table_grid_with_options(
    _gray: &GrayImage,
    roi: (u32, u32, u32, u32),
    tokens: &[OcrToken],
    tight_native_gaps: bool,
) -> Option<DetectedGrid> {
    let (rx1, ry1, rx2, ry2) = roi;
    if rx2 <= rx1 || ry2 <= ry1 {
        return None;
    }

    let roi_box = (rx1 as f32, ry1 as f32, rx2 as f32, ry2 as f32);
    let roi_tokens: Vec<&OcrToken> = tokens
        .iter()
        .filter(|t| token_inside_box(t, roi_box, 0.0))
        .collect();
    if roi_tokens.is_empty() {
        return None;
    }

    let lines = group_tokens_into_lines(&roi_tokens, 0.55);
    if lines.len() < 2 {
        return None;
    }

    let heights: Vec<f64> = roi_tokens.iter().map(|t| f64::from(t.height())).collect();
    let med_h = median_f64(&heights);
    let roi_w = (rx2 - rx1).max(1);

    let find_bands = |gap_mult: f64, width_ratio: f64, merge_mult: f64| -> Vec<(f64, f64)> {
        let gap_thr = (med_h * gap_mult).max(f64::from(roi_w) * width_ratio);
        let mut multi_segs = Vec::new();
        for ln in &lines {
            let segs = split_line_into_columns(&roi_tokens, ln, gap_thr);
            if segs.len() >= 2 {
                multi_segs.extend(segs);
            }
        }
        if multi_segs.is_empty() {
            return Vec::new();
        }
        merge_x_bands(&multi_segs, med_h * merge_mult)
    };

    let mut bands = find_bands(1.6, 0.03, 0.4);
    if bands.len() < 2 && tight_native_gaps {
        // PDFium `loose=True` font-metric boxes are ~1.6-2.1x taller than tight ink boxes; retry
        // with an EM-height-compensated gap threshold so compact digital tables don't collapse.
        bands = find_bands(0.95, 0.025, 0.25);
    }
    if bands.len() < 2 {
        return None;
    }

    let col_bounds = build_clamped_bounds(&bands, rx1, rx2, 8)?;
    let line_y_ranges: Vec<(f64, f64)> = lines
        .iter()
        .map(|ln| line_y_range(&roi_tokens, ln))
        .collect();
    let row_bounds = build_clamped_bounds(&line_y_ranges, ry1, ry2, 6)?;

    Some(DetectedGrid {
        x1: col_bounds[0],
        y1: row_bounds[0],
        x2: *col_bounds.last().expect("non-empty col_bounds"),
        y2: *row_bounds.last().expect("non-empty row_bounds"),
        row_bounds,
        col_bounds,
        has_borders: false,
        cell_merges: Vec::new(),
    })
}
