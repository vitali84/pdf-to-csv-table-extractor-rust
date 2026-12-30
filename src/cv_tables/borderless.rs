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

/// Group consecutive multi-segment lines within `max_row_gap` into runs of `>= 3` rows.
fn collect_borderless_runs(
    tokens: &[&OcrToken],
    lines: &[Vec<usize>],
    line_segments: &[Vec<(f64, f64)>],
    max_row_gap: f64,
) -> Vec<Vec<usize>> {
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut current_run: Vec<usize> = Vec::new();
    for (idx, segs) in line_segments.iter().enumerate() {
        if segs.len() >= 2 {
            if let Some(&prev_idx) = current_run.last() {
                let (_, prev_y2) = line_y_range(tokens, &lines[prev_idx]);
                let (curr_y1, _) = line_y_range(tokens, &lines[idx]);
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
        } else if current_run.len() >= 3 {
            runs.push(std::mem::take(&mut current_run));
        } else {
            current_run.clear();
        }
    }
    if current_run.len() >= 3 {
        runs.push(current_run);
    }
    runs
}

/// Find column x-bands from token-level vertical whitespace gutters across `run_lines`.
///
/// Resists isolated spanning summary/tax rows that bridge adjacent columns and cause pure-union
/// `merge_x_bands` to collapse into a single band, and recovers tightly aligned large-font
/// columns when at least one strong primary vertical gutter is confirmed.
pub fn find_consensus_column_bands(
    run_lines: &[Vec<OcrToken>],
    primary_gutter_w: f64,
    secondary_gutter_w: f64,
    max_cross_ratio: f64,
    min_side_ratio: f64,
) -> Vec<(f64, f64)> {
    let ref_lines: Vec<Vec<&OcrToken>> = run_lines.iter().map(|ln| ln.iter().collect()).collect();
    find_consensus_column_bands_refs(
        &ref_lines,
        primary_gutter_w,
        secondary_gutter_w,
        max_cross_ratio,
        min_side_ratio,
    )
}

fn find_consensus_column_bands_refs(
    run_lines: &[Vec<&OcrToken>],
    primary_gutter_w: f64,
    secondary_gutter_w: f64,
    max_cross_ratio: f64,
    min_side_ratio: f64,
) -> Vec<(f64, f64)> {
    let n_rows = run_lines.len();
    if n_rows < 3 {
        return Vec::new();
    }

    let all_toks: Vec<&OcrToken> = run_lines.iter().flat_map(|ln| ln.iter().copied()).collect();
    if all_toks.len() < 6 {
        return Vec::new();
    }

    let mut min_x1 = f64::INFINITY;
    let mut max_x2 = f64::NEG_INFINITY;
    for tok in &all_toks {
        let tx1 = f64::from(tok.x1);
        let tx2 = f64::from(tok.x2);
        if tx1.is_finite() && tx2.is_finite() && tx2 > tx1 {
            min_x1 = min_x1.min(tx1);
            max_x2 = max_x2.max(tx2);
        }
    }
    if !min_x1.is_finite() || !max_x2.is_finite() || max_x2 <= min_x1 {
        return Vec::new();
    }

    let x_min = min_x1.floor() as i64;
    let x_max = max_x2.ceil() as i64;
    let span_i64 = x_max.saturating_sub(x_min);
    let min_span = 16i64.max(primary_gutter_w.ceil().max(0.0) as i64);
    if span_i64 < min_span || span_i64 > 1_000_000 {
        return Vec::new();
    }
    let span = span_i64 as usize;

    // Build per-x row occupancy (at most +1 per row using merged intra-row token spans).
    let mut occ = vec![0i32; span];
    let mut raw_row_spans: Vec<(f64, f64)> = Vec::new();
    for ln in run_lines {
        raw_row_spans.clear();
        raw_row_spans.extend(ln.iter().filter_map(|t| {
            let tx1 = f64::from(t.x1);
            let tx2 = f64::from(t.x2);
            (tx1.is_finite() && tx2.is_finite() && tx2 > tx1).then_some((tx1, tx2))
        }));
        for (sx1, sx2) in merge_x_bands(&raw_row_spans, 0.0) {
            if !sx1.is_finite() || !sx2.is_finite() || sx2 <= sx1 {
                continue;
            }
            let lo = (sx1.floor() as i64)
                .saturating_sub(x_min)
                .clamp(0, span_i64) as usize;
            let hi = (sx2.ceil() as i64).saturating_sub(x_min).clamp(0, span_i64) as usize;
            if hi > lo {
                for slot in &mut occ[lo..hi] {
                    *slot += 1;
                }
            }
        }
    }

    let max_cross = (max_cross_ratio * n_rows as f64).floor() as i32;
    let min_side_rows = 3usize.max((min_side_ratio * n_rows as f64).ceil() as usize);

    let extract_runs = |pred: &dyn Fn(i32) -> bool, min_width: f64| -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        let mut start: Option<usize> = None;
        for (idx, &v) in occ.iter().enumerate() {
            if pred(v) {
                if start.is_none() {
                    start = Some(idx);
                }
            } else if let Some(s) = start.take()
                && s > 0
                && ((idx - s) as f64) >= min_width
            {
                found.push((s, idx));
            }
        }
        found
    };

    let primary_gutters = extract_runs(&|v| v <= max_cross, primary_gutter_w);
    if primary_gutters.is_empty() {
        return Vec::new();
    }

    // Combine confirmed primary gutters with strict zero-crossing secondary gutters.
    let mut candidates = primary_gutters;
    let zero_gutters = extract_runs(&|v| v == 0, secondary_gutter_w);
    for (zg1, zg2) in zero_gutters {
        if !candidates
            .iter()
            .any(|&(pg1, pg2)| zg2.min(pg2) > zg1.max(pg1))
        {
            candidates.push((zg1, zg2));
        }
    }
    candidates.sort_unstable();

    // Keep only gutters that split tokens into populated bands on both sides.
    let mut candidate_splits: Vec<(f64, f64)> = Vec::new();
    for (gx1, gx2) in candidates {
        let mid = (x_min as f64) + 0.5 * ((gx1 + gx2) as f64);
        let left_rows = run_lines
            .iter()
            .filter(|ln| ln.iter().any(|t| f64::from(t.cx()) < mid))
            .count();
        let right_rows = run_lines
            .iter()
            .filter(|ln| ln.iter().any(|t| f64::from(t.cx()) >= mid))
            .count();
        if left_rows >= min_side_rows && right_rows >= min_side_rows {
            candidate_splits.push((mid, (gx2 - gx1) as f64));
        }
    }
    if candidate_splits.is_empty() {
        return Vec::new();
    }

    // Greedily accept splits in descending gutter-width order so a wide primary gutter is never
    // discarded because of a narrow adjacent secondary gutter around an optional sub-token.
    candidate_splits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
    let mut kept_splits: Vec<f64> = Vec::new();
    for (mid, _width) in candidate_splits {
        let pos = kept_splits.partition_point(|&s| s < mid);
        let lo_bound = if pos > 0 {
            kept_splits[pos - 1]
        } else {
            (x_min as f64) - 1.0
        };
        let hi_bound = if pos < kept_splits.len() {
            kept_splits[pos]
        } else {
            (x_max as f64) + 1.0
        };
        let left_pop = run_lines
            .iter()
            .filter(|ln| {
                ln.iter().any(|t| {
                    let cx = f64::from(t.cx());
                    cx >= lo_bound && cx < mid
                })
            })
            .count();
        let right_pop = run_lines
            .iter()
            .filter(|ln| {
                ln.iter().any(|t| {
                    let cx = f64::from(t.cx());
                    cx >= mid && cx < hi_bound
                })
            })
            .count();
        if left_pop >= min_side_rows && right_pop >= min_side_rows {
            kept_splits.insert(pos, mid);
        }
    }
    if kept_splits.is_empty() {
        return Vec::new();
    }

    // Build clean non-overlapping band extents clamped to each split midpoint.
    let mut edges = Vec::with_capacity(kept_splits.len() + 2);
    edges.push(x_min as f64);
    edges.extend_from_slice(&kept_splits);
    edges.push(x_max as f64);

    let mut bands = Vec::with_capacity(edges.len() - 1);
    for bi in 0..(edges.len() - 1) {
        let lo_edge = edges[bi];
        let hi_edge = edges[bi + 1];
        let is_last = bi == edges.len() - 2;
        let mut min_bx1 = f64::INFINITY;
        let mut max_bx2 = f64::NEG_INFINITY;
        let mut any_tok = false;
        for tok in &all_toks {
            let cx = f64::from(tok.cx());
            if (cx >= lo_edge && cx < hi_edge) || (is_last && cx == hi_edge) {
                min_bx1 = min_bx1.min(f64::from(tok.x1));
                max_bx2 = max_bx2.max(f64::from(tok.x2));
                any_tok = true;
            }
        }
        if !any_tok {
            return Vec::new();
        }
        let mut bx1 = lo_edge.max(min_bx1);
        let mut bx2 = hi_edge.min(max_bx2);
        if bx2 <= bx1 {
            bx1 = lo_edge;
            bx2 = hi_edge;
        }
        bands.push((bx1, bx2));
    }
    bands
}

fn build_borderless_grid_from_run(
    tokens: &[&OcrToken],
    lines: &[Vec<usize>],
    run: &[usize],
    bands: &[(f64, f64)],
    width: u32,
    height: u32,
) -> DetectedGrid {
    let col_bounds = build_monotonic_bounds(bands, width, 8.0);
    let line_y_ranges: Vec<(f64, f64)> = run
        .iter()
        .map(|&li| line_y_range(tokens, &lines[li]))
        .collect();
    let row_bounds = build_monotonic_bounds(&line_y_ranges, height, 6.0);

    DetectedGrid {
        x1: col_bounds[0],
        y1: row_bounds[0],
        x2: *col_bounds.last().expect("non-empty col_bounds"),
        y2: *row_bounds.last().expect("non-empty row_bounds"),
        row_bounds,
        col_bounds,
        has_borders: false,
        cell_merges: Vec::new(),
    }
}

fn count_multi_band_rows(run_items: &[Vec<(f64, f64)>], bands: &[(f64, f64)]) -> usize {
    let mut multi_band_rows = 0usize;
    let mut hit_bands = HashSet::with_capacity(bands.len());
    for row_intervals in run_items {
        hit_bands.clear();
        for &(sx1, sx2) in row_intervals {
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
    multi_band_rows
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
    let runs = collect_borderless_runs(&remaining, &lines, &line_segments, max_row_gap);

    let mut borderless_grids = Vec::new();
    for run in runs {
        let all_segs: Vec<(f64, f64)> = run
            .iter()
            .flat_map(|&li| line_segments[li].iter().copied())
            .collect();
        let mut bands = merge_x_bands(&all_segs, median_h * 0.4);
        let mut used_consensus = false;

        // When `merge_x_bands` collapses to 1 band (spanning row bridged all columns) or merges
        // multiple sub-columns into an overly wide band (e.g. summary row bridging Col 1-2 on a
        // 4-column receipt while Col 4 stayed separate), check token-level vertical gutters.
        let min_seg_x = all_segs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
        let max_seg_x = all_segs
            .iter()
            .map(|s| s.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let run_span = (max_seg_x - min_seg_x).max(1.0);
        let has_wide_band = bands
            .iter()
            .any(|&(bx1, bx2)| (bx2 - bx1) >= 0.35 * run_span);
        if bands.len() < 2 || (has_wide_band && run.len() >= 5) {
            let run_tok_lines: Vec<Vec<&OcrToken>> = run
                .iter()
                .map(|&li| lines[li].iter().map(|&ti| remaining[ti]).collect())
                .collect();
            let consensus_bands = find_consensus_column_bands_refs(
                &run_tok_lines,
                (median_h * 0.70).max(f64::from(width) * 0.03),
                (median_h * 0.45).max(f64::from(width) * 0.02),
                0.20,
                0.45,
            );
            if consensus_bands.len() >= 2 && consensus_bands.len() > bands.len() {
                bands = consensus_bands;
                used_consensus = true;
            }
        }

        if bands.len() < 2 {
            continue;
        }

        let row_intervals: Vec<Vec<(f64, f64)>> = if used_consensus {
            run.iter()
                .map(|&li| {
                    lines[li]
                        .iter()
                        .map(|&ti| (f64::from(remaining[ti].x1), f64::from(remaining[ti].x2)))
                        .collect()
                })
                .collect()
        } else {
            run.iter().map(|&li| line_segments[li].clone()).collect()
        };
        let multi_band_rows = count_multi_band_rows(&row_intervals, &bands);
        if (multi_band_rows as f64) / (run.len() as f64) < 0.65 {
            continue;
        }

        borderless_grids.push(build_borderless_grid_from_run(
            &remaining, &lines, &run, &bands, width, height,
        ));
    }

    if borderless_grids.is_empty() {
        // Close-up / large-font photos (e.g. smartphone receipts with med_h ~ 45px) can have
        // clean vertical column gutters narrower than `1.8 * median_h`. Retry with a tighter
        // gap threshold strictly validated by near-zero-crossing vertical gutter consensus.
        let tight_gap_threshold = (median_h * 0.75).max(f64::from(width) * 0.025);
        let tight_row_gap = (median_h * 0.90).max(f64::from(height) * 0.025);
        let tight_segments: Vec<Vec<(f64, f64)>> = lines
            .iter()
            .map(|ln| split_line_into_columns(&remaining, ln, tight_gap_threshold))
            .collect();
        let tight_runs =
            collect_borderless_runs(&remaining, &lines, &tight_segments, tight_row_gap);
        for run in tight_runs {
            let run_tok_lines: Vec<Vec<&OcrToken>> = run
                .iter()
                .map(|&li| lines[li].iter().map(|&ti| remaining[ti]).collect())
                .collect();
            let bands = find_consensus_column_bands_refs(
                &run_tok_lines,
                (median_h * 0.70).max(f64::from(width) * 0.025),
                (median_h * 0.32).max(12.0),
                0.10,
                0.75,
            );
            if bands.len() < 2 {
                continue;
            }
            let row_intervals: Vec<Vec<(f64, f64)>> = run
                .iter()
                .map(|&li| {
                    lines[li]
                        .iter()
                        .map(|&ti| (f64::from(remaining[ti].x1), f64::from(remaining[ti].x2)))
                        .collect()
                })
                .collect();
            if (count_multi_band_rows(&row_intervals, &bands) as f64) / (run.len() as f64) < 0.75 {
                continue;
            }
            borderless_grids.push(build_borderless_grid_from_run(
                &remaining, &lines, &run, &bands, width, height,
            ));
        }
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

    type BandSearchResult<'a> = (Vec<(f64, f64)>, Vec<Vec<&'a OcrToken>>, Vec<(f64, f64)>);
    let find_bands = |gap_mult: f64, width_ratio: f64, merge_mult: f64| -> BandSearchResult<'_> {
        let gap_thr = (med_h * gap_mult).max(f64::from(roi_w) * width_ratio);
        let mut multi_lines = Vec::new();
        let mut multi_segs = Vec::new();
        for ln in &lines {
            let segs = split_line_into_columns(&roi_tokens, ln, gap_thr);
            if segs.len() >= 2 {
                multi_lines.push(ln.iter().map(|&ti| roi_tokens[ti]).collect());
                multi_segs.extend(segs);
            }
        }
        if multi_segs.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let merged = merge_x_bands(&multi_segs, med_h * merge_mult);
        (merged, multi_lines, multi_segs)
    };

    let mut used_tight = false;
    let (mut bands, mut multi_lines, mut multi_segs) = find_bands(1.6, 0.03, 0.4);
    if bands.len() < 2 && tight_native_gaps {
        // PDFium `loose=True` font-metric boxes are ~1.6-2.1x taller than tight ink boxes; retry
        // with an EM-height-compensated gap threshold so compact digital tables don't collapse.
        let (tight_bands, tight_lines, tight_segs) = find_bands(0.95, 0.025, 0.25);
        if tight_bands.len() >= 2 || tight_lines.len() > multi_lines.len() {
            bands = tight_bands;
            multi_lines = tight_lines;
            multi_segs = tight_segs;
            used_tight = true;
        }
    }

    if multi_lines.len() >= 3 {
        let min_seg_x = multi_segs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
        let max_seg_x = multi_segs
            .iter()
            .map(|s| s.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let span = (max_seg_x - min_seg_x).max(1.0);
        let has_wide_band = bands.iter().any(|&(bx1, bx2)| (bx2 - bx1) >= 0.35 * span);
        if bands.len() < 2 || (has_wide_band && multi_lines.len() >= 4) {
            let primary_gw = if used_tight {
                (med_h * 0.50).max(f64::from(roi_w) * 0.025)
            } else {
                (med_h * 0.70).max(f64::from(roi_w) * 0.03)
            };
            let secondary_gw = if used_tight {
                (med_h * 0.30).max(f64::from(roi_w) * 0.015)
            } else {
                (med_h * 0.45).max(f64::from(roi_w) * 0.02)
            };
            let consensus_bands = find_consensus_column_bands_refs(
                &multi_lines,
                primary_gw,
                secondary_gw,
                0.34,
                0.45,
            );
            if consensus_bands.len() >= 2 && consensus_bands.len() > bands.len() {
                bands = consensus_bands;
            }
        }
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
