//! Bordered and borderless table grid detection and token-to-cell mapping.

pub mod bordered;
pub mod borderless;

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use unicode_bidi::{BidiClass, bidi_class};

use crate::models::{BoundingBox, ColumnType, ExtractedTable, OcrToken, PageImage};
use crate::preprocess::clean_cell_text_with_options;
use crate::schema::classify_cell;

pub(crate) use bordered::{BorderedScratch, detect_bordered_tables_with_scratch};
pub use bordered::{
    detect_bordered_tables, filter_bordered_grids_by_layout, is_valid_roi_bordered_grid,
};
pub use borderless::{
    build_roi_scoped_table_grid, build_roi_scoped_table_grid_with_options,
    detect_borderless_tables, find_consensus_column_bands,
};

use borderless::{group_tokens_into_lines, median_f64, token_inside_box};

/// Pixel-space table bounding box and row/column grid boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedGrid {
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
    /// Absolute y coordinates (`len == num_rows() + 1`).
    pub row_bounds: Vec<u32>,
    /// Absolute x coordinates (`len == num_cols() + 1`).
    pub col_bounds: Vec<u32>,
    pub has_borders: bool,
    /// Horizontal cell merges `(row_idx, col_start, col_end_exclusive)` detected from missing v-lines.
    pub cell_merges: Vec<(usize, usize, usize)>,
}

impl DetectedGrid {
    pub fn num_rows(&self) -> usize {
        self.row_bounds.len().saturating_sub(1)
    }

    pub fn num_cols(&self) -> usize {
        self.col_bounds.len().saturating_sub(1)
    }
}

/// Optional parameters for [`map_tokens_to_table_with_options`].
#[derive(Debug, Clone)]
pub struct MapTableOptions<'a> {
    pub table_idx: usize,
    pub backend_name: &'a str,
    pub min_confidence: f32,
    pub implicit_rows: bool,
    pub rtl: bool,
    pub track_cell_confidences: bool,
    pub filter_borderless_prose: bool,
}

impl Default for MapTableOptions<'_> {
    fn default() -> Self {
        Self {
            table_idx: 1,
            backend_name: "opencv",
            min_confidence: 0.4,
            implicit_rows: true,
            rtl: false,
            track_cell_confidences: false,
            filter_borderless_prose: true,
        }
    }
}

fn find_cell_index(val: f32, bounds: &[u32], tolerance: f32) -> Option<usize> {
    let n_cells = bounds.len().saturating_sub(1);
    if n_cells == 0 {
        return None;
    }
    let first = bounds[0] as f32;
    let last = bounds[n_cells] as f32;
    if val < first - tolerance || val > last + tolerance {
        return None;
    }
    if val <= first {
        return Some(0);
    }
    if val >= last {
        return Some(n_cells - 1);
    }
    let pos = bounds.partition_point(|&b| (b as f32) < val);
    pos.checked_sub(1).filter(|&idx| idx < n_cells)
}

/// Flag 1-row banner grids or ultra-sparse gridded charts for layout arbitration.
pub fn has_suspicious_digital_bordered_grid(
    grids: &[DetectedGrid],
    tokens: &[OcrToken],
    _width: u32,
    _height: u32,
) -> bool {
    const MIN_FILL_RATIO: f64 = 0.25;

    for grid in grids {
        let total_cells = grid.num_rows() * grid.num_cols();
        if grid.num_rows() < 2 || total_cells == 0 || grid.x2 <= grid.x1 || grid.y2 <= grid.y1 {
            return true;
        }
        let grid_box = (
            grid.x1 as f32,
            grid.y1 as f32,
            grid.x2 as f32,
            grid.y2 as f32,
        );
        let mut populated: HashSet<(usize, usize)> = HashSet::new();
        for tok in tokens {
            if tok.text.trim().is_empty() {
                continue;
            }
            if !token_inside_box(tok, grid_box, 6.0) {
                continue;
            }
            if let (Some(r), Some(c)) = (
                find_cell_index(tok.cy(), &grid.row_bounds, 6.0),
                find_cell_index(tok.cx(), &grid.col_bounds, 6.0),
            ) {
                populated.insert((r, c));
            }
        }
        if (populated.len() as f64 / total_cells as f64) < MIN_FILL_RATIO {
            return true;
        }
    }
    false
}

fn is_unicode_rtl(ch: char) -> bool {
    matches!(
        bidi_class(ch),
        BidiClass::R | BidiClass::AL | BidiClass::RLE | BidiClass::RLO | BidiClass::RLI
    )
}

fn line_bidi_counts(tokens: &[&OcrToken], line_indices: &[usize]) -> (usize, usize) {
    let mut rtl_chars = 0usize;
    let mut ltr_chars = 0usize;
    for &idx in line_indices {
        for ch in tokens[idx].text.chars() {
            if ch.is_ascii() {
                if ch.is_ascii_alphabetic() {
                    ltr_chars += 1;
                }
            } else if is_unicode_rtl(ch) {
                rtl_chars += 1;
            } else if ch.is_alphabetic() {
                ltr_chars += 1;
            }
        }
    }
    (rtl_chars, ltr_chars)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenBidiKind {
    Rtl,
    Ltr,
    Neutral,
}

fn token_bidi_kind(text: &str) -> TokenBidiKind {
    let mut rtl_chars = 0usize;
    let mut ltr_chars = 0usize;
    let mut num_chars = 0usize;
    for ch in text.chars() {
        match bidi_class(ch) {
            BidiClass::R | BidiClass::AL => rtl_chars += 1,
            BidiClass::L => ltr_chars += 1,
            BidiClass::EN | BidiClass::AN => num_chars += 1,
            _ if ch.is_numeric() => num_chars += 1,
            _ => {}
        }
    }
    if rtl_chars > 0 && rtl_chars >= ltr_chars {
        TokenBidiKind::Rtl
    } else if ltr_chars > 0 || num_chars > 0 {
        TokenBidiKind::Ltr
    } else {
        TokenBidiKind::Neutral
    }
}

/// Convert visual left-to-right token indices on an RTL line into logical reading order.
///
/// Reverses the order of directional runs and reverses RTL tokens within RTL runs while
/// preserving left-to-right token order inside embedded multi-token LTR/numeric phrases.
fn order_rtl_line_tokens(tokens: &[&OcrToken], line: &[usize]) -> Vec<usize> {
    let n = line.len();
    if n <= 1 {
        return line.to_vec();
    }
    let raw_kinds: Vec<TokenBidiKind> = line
        .iter()
        .map(|&i| token_bidi_kind(&tokens[i].text))
        .collect();
    let mut kinds: Vec<TokenBidiKind> = Vec::with_capacity(n);
    for (idx, &kind) in raw_kinds.iter().enumerate() {
        if kind != TokenBidiKind::Neutral {
            kinds.push(kind);
            continue;
        }
        let left_l = idx > 0 && raw_kinds[idx - 1] == TokenBidiKind::Ltr;
        let right_l = idx + 1 < n && raw_kinds[idx + 1] == TokenBidiKind::Ltr;
        if (left_l && right_l) || (idx == 0 && right_l) {
            kinds.push(TokenBidiKind::Ltr);
        } else {
            kinds.push(TokenBidiKind::Rtl);
        }
    }

    let mut runs: Vec<(TokenBidiKind, Vec<usize>)> = Vec::new();
    for (&tok_idx, kind) in line.iter().zip(kinds) {
        if let Some(last) = runs.last_mut()
            && last.0 == kind
        {
            last.1.push(tok_idx);
        } else {
            runs.push((kind, vec![tok_idx]));
        }
    }

    let mut ordered = Vec::with_capacity(n);
    for (kind, run_toks) in runs.into_iter().rev() {
        if kind == TokenBidiKind::Rtl {
            ordered.extend(run_toks.into_iter().rev());
        } else {
            ordered.extend(run_toks);
        }
    }
    ordered
}

pub(crate) fn join_cell_tokens(tokens: &[&OcrToken], rtl: bool) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let lines = group_tokens_into_lines(tokens, 0.55);
    let mut parts: Vec<String> = Vec::with_capacity(lines.len());
    for ln in lines {
        let use_rtl = if ln.iter().all(|&i| tokens[i].text.is_ascii()) {
            false
        } else {
            let (rtl_chars, ltr_chars) = line_bidi_counts(tokens, &ln);
            // Keep pure-LTR lines (e.g. English names/codes in an Arabic invoice) left-to-right
            // even when `rtl=true`, while reordering lines that contain RTL characters.
            (rtl_chars > 0 && rtl_chars >= ltr_chars) || (rtl && rtl_chars > 0)
        };
        let mut line_str = String::new();
        if use_rtl {
            let ordered = order_rtl_line_tokens(tokens, &ln);
            for (pos, i) in ordered.into_iter().enumerate() {
                if pos > 0 {
                    line_str.push(' ');
                }
                line_str.push_str(&tokens[i].text);
            }
        } else {
            for (pos, &i) in ln.iter().enumerate() {
                if pos > 0 {
                    line_str.push(' ');
                }
                line_str.push_str(&tokens[i].text);
            }
        }
        parts.push(line_str);
    }
    // Preserve ASCII `|` from native PDF tokens while cleaning control chars and box-drawing edges.
    clean_cell_text_with_options(&parts.join(" "), false)
}

/// Return `true` when `value` classifies as `numeric`, `currency`, or `date`.
fn is_structured_cell_value(value: &str) -> bool {
    matches!(
        classify_cell(value),
        ColumnType::Numeric | ColumnType::Currency | ColumnType::Date
    )
}

type SplitSubrow = (Vec<String>, Vec<Option<BoundingBox>>, Vec<Option<f32>>);

/// Split a tall bordered row band into implicit sub-rows when it holds stacked data records.
fn try_split_implicit_subrows(
    row_cell_tokens: &[Vec<(usize, &OcrToken)>],
    y_top: u32,
    y_bot: u32,
    col_bounds: &[u32],
    page_w: u32,
    page_h: u32,
    rtl: bool,
) -> Option<Vec<SplitSubrow>> {
    let num_cols = row_cell_tokens.len();
    let populated_cols = row_cell_tokens.iter().filter(|c| !c.is_empty()).count();
    if populated_cols < 2 {
        return None;
    }

    let mut tagged: Vec<(usize, &OcrToken)> = Vec::new();
    for (col_idx, col_toks) in row_cell_tokens.iter().enumerate() {
        for &(_, tok) in col_toks {
            tagged.push((col_idx, tok));
        }
    }
    if tagged.len() < 4 {
        return None;
    }

    // Exact single-line early exit: every token's cy fits inside the minimum line tolerance.
    let mut min_cy = tagged[0].1.cy();
    let mut max_cy = min_cy;
    let mut min_h = tagged[0].1.height();
    for &(_, tok) in &tagged[1..] {
        let cy = tok.cy();
        min_cy = min_cy.min(cy);
        max_cy = max_cy.max(cy);
        min_h = min_h.min(tok.height());
    }
    if f64::from(max_cy - min_cy) <= (0.45 * f64::from(min_h)).max(4.0) {
        return None;
    }

    let heights: Vec<f64> = tagged.iter().map(|&(_, t)| f64::from(t.height())).collect();
    let median_h = median_f64(&heights);
    let all_toks: Vec<&OcrToken> = tagged.iter().map(|&(_, t)| t).collect();
    let y_lines = group_tokens_into_lines(&all_toks, 0.45);
    let num_lines = y_lines.len();
    if num_lines < 2 {
        return None;
    }

    let min_cols_per_line = ((0.45 * populated_cols as f64).ceil() as usize).max(2);
    let mut line_col_maps: Vec<HashMap<usize, Vec<&OcrToken>>> = Vec::with_capacity(num_lines);
    let mut multi_col_line_count = 0usize;
    for line in &y_lines {
        let mut col_map: HashMap<usize, Vec<&OcrToken>> = HashMap::new();
        for &tag_idx in line {
            let (col_idx, tok) = tagged[tag_idx];
            col_map.entry(col_idx).or_default().push(tok);
        }
        if col_map.len() >= min_cols_per_line {
            multi_col_line_count += 1;
        }
        line_col_maps.push(col_map);
    }

    // Reject bands dominated by a single wrapped paragraph column (e.g. Comments column).
    if multi_col_line_count < 2 || (multi_col_line_count as f64 / num_lines as f64) < 0.75 {
        return None;
    }

    let mut joined_cache: HashMap<(usize, usize), String> = HashMap::new();
    let mut has_repeated_structured_col = false;
    for c_idx in 0..num_cols {
        let mut structured_lines = 0usize;
        for (line_k, col_map) in line_col_maps.iter().enumerate() {
            let Some(toks) = col_map.get(&c_idx) else {
                continue;
            };
            let cell_txt = join_cell_tokens(toks, rtl);
            if is_structured_cell_value(&cell_txt) {
                structured_lines += 1;
            }
            joined_cache.insert((line_k, c_idx), cell_txt);
        }
        if structured_lines >= 2 && (structured_lines as f64 / num_lines as f64) >= 0.7 {
            has_repeated_structured_col = true;
            break;
        }
    }

    let mut has_wide_text_gaps = false;
    if !has_repeated_structured_col && num_lines >= 3 {
        let mut min_gap = f64::INFINITY;
        for i in 0..(num_lines - 1) {
            let prev_max_y2 = y_lines[i]
                .iter()
                .map(|&ti| f64::from(tagged[ti].1.y2))
                .fold(f64::NEG_INFINITY, f64::max);
            let next_min_y1 = y_lines[i + 1]
                .iter()
                .map(|&ti| f64::from(tagged[ti].1.y1))
                .fold(f64::INFINITY, f64::min);
            min_gap = min_gap.min(next_min_y1 - prev_max_y2);
        }
        if min_gap.is_finite() && min_gap >= 0.65 * median_h {
            has_wide_text_gaps = true;
        }
    }

    if !has_repeated_structured_col && !has_wide_text_gaps {
        return None;
    }

    let line_y_ranges: Vec<(f64, f64)> = y_lines
        .iter()
        .map(|ln| {
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &ti in ln {
                min_y = min_y.min(f64::from(tagged[ti].1.y1));
                max_y = max_y.max(f64::from(tagged[ti].1.y2));
            }
            (min_y, max_y)
        })
        .collect();

    let mut sub_y_bounds = Vec::with_capacity(num_lines + 1);
    sub_y_bounds.push(y_top);
    for pair in line_y_ranges.windows(2) {
        let mid_y = (0.5 * (pair[0].1 + pair[1].0)).round_ties_even() as i64;
        let prev = i64::from(*sub_y_bounds.last().expect("non-empty"));
        sub_y_bounds.push(mid_y.min(i64::from(y_bot)).max(prev) as u32);
    }
    let last_bound = *sub_y_bounds.last().expect("non-empty");
    sub_y_bounds.push(last_bound.max(y_bot));

    let mut expanded = Vec::with_capacity(num_lines);
    for (k, col_map) in line_col_maps.iter().enumerate() {
        let sy1 = sub_y_bounds[k];
        let sy2 = sub_y_bounds[k + 1];
        let mut sub_row = Vec::with_capacity(num_cols);
        let mut sub_boxes = Vec::with_capacity(num_cols);
        let mut sub_confs = Vec::with_capacity(num_cols);
        for c in 0..num_cols {
            let txt = if let Some(cached) = joined_cache.remove(&(k, c)) {
                cached
            } else if let Some(toks) = col_map.get(&c) {
                join_cell_tokens(toks, rtl)
            } else {
                String::new()
            };
            let conf = if !txt.is_empty() {
                col_map.get(&c).map(|toks| {
                    let min_c = toks
                        .iter()
                        .map(|t| t.confidence)
                        .fold(f32::INFINITY, f32::min);
                    ((f64::from(min_c) * 10_000.0).round() / 10_000.0) as f32
                })
            } else {
                None
            };
            sub_row.push(txt);
            sub_boxes.push(Some(BoundingBox::from_pixels(
                col_bounds[c] as f32,
                sy1 as f32,
                col_bounds[c + 1] as f32,
                sy2 as f32,
                page_w,
                page_h,
            )));
            sub_confs.push(conf);
        }
        if sub_row.iter().any(|cell| !cell.is_empty()) {
            expanded.push((sub_row, sub_boxes, sub_confs));
        }
    }

    (expanded.len() >= 2).then_some(expanded)
}

/// Rebalance overflow tokens that physically cross a vertical rule into an empty neighbor.
fn rebalance_border_straddling_tokens(
    cell_tokens: &mut [Vec<Vec<(usize, &OcrToken)>>],
    grid: &DetectedGrid,
) {
    let num_cols = grid.num_cols();
    if !grid.has_borders || num_cols < 2 {
        return;
    }

    let mut merged_dividers: HashSet<(usize, usize)> = HashSet::new();
    for &(mr, c_start, c_end) in &grid.cell_merges {
        for c in c_start..c_end.min(num_cols).saturating_sub(1) {
            merged_dividers.insert((mr, c));
        }
    }

    let mut populated_cols: HashSet<usize> = HashSet::new();
    for row in cell_tokens.iter() {
        for (c, cell) in row.iter().enumerate() {
            if !cell.is_empty() {
                populated_cols.insert(c);
            }
        }
    }

    let mut candidates: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut dst_counts: HashMap<usize, usize> = HashMap::new();
    let col_bounds = &grid.col_bounds;

    for (r, row) in cell_tokens.iter().enumerate() {
        for (c, cell) in row.iter().enumerate() {
            if cell.len() < 2 {
                continue;
            }
            let raw_toks: Vec<&OcrToken> = cell.iter().map(|&(_, t)| t).collect();
            let lines = group_tokens_into_lines(&raw_toks, 0.55);
            if lines.len() != 1 || lines[0].len() < 2 {
                continue;
            }
            let ln = &lines[0];

            // Trailing token straddling the right divider into an empty neighbor cell.
            if c + 1 < num_cols && !merged_dividers.contains(&(r, c)) && row[c + 1].is_empty() {
                let x_div = col_bounds[c + 1] as f32;
                let next_right = col_bounds[c + 2] as f32;
                let prev_tok = raw_toks[ln[ln.len() - 2]];
                let last_idx = ln[ln.len() - 1];
                let last_tok = raw_toks[last_idx];
                if prev_tok.x2 <= x_div + 4.0
                    && (last_tok.x2 - x_div) >= (0.20 * last_tok.width()).max(6.0)
                    && last_tok.x2 <= next_right + 6.0
                {
                    candidates.push((r, c, c + 1, cell[last_idx].0));
                    *dst_counts.entry(c + 1).or_insert(0) += 1;
                    continue;
                }
            }

            // Mirror check: leading token straddling the left divider into an empty left cell.
            if c > 0 && !merged_dividers.contains(&(r, c - 1)) && row[c - 1].is_empty() {
                let x_div = col_bounds[c] as f32;
                let prev_left = col_bounds[c - 1] as f32;
                let first_idx = ln[0];
                let first_tok = raw_toks[first_idx];
                let next_tok = raw_toks[ln[1]];
                if next_tok.x1 >= x_div - 4.0
                    && (x_div - first_tok.x1) >= (0.20 * first_tok.width()).max(6.0)
                    && first_tok.x1 >= prev_left - 6.0
                {
                    candidates.push((r, c, c - 1, cell[first_idx].0));
                    *dst_counts.entry(c - 1).or_insert(0) += 1;
                }
            }
        }
    }

    for (r, src_c, dst_c, tok_id) in candidates {
        if !populated_cols.contains(&dst_c) && dst_counts.get(&dst_c).copied().unwrap_or(0) < 2 {
            continue;
        }
        if !cell_tokens[r][dst_c].is_empty() {
            continue;
        }
        if let Some(pos) = cell_tokens[r][src_c]
            .iter()
            .position(|&(id, _)| id == tok_id)
        {
            let moved = cell_tokens[r][src_c].remove(pos);
            cell_tokens[r][dst_c].push(moved);
        }
    }
}

fn is_false_positive_borderless_prose(
    grid: &DetectedGrid,
    rows: &[Vec<String>],
    page_w: u32,
) -> bool {
    if grid.has_borders {
        return false;
    }
    let n_cols = grid.num_cols();
    let w_norm = f64::from(grid.x2.saturating_sub(grid.x1)) / f64::from(page_w.max(1));
    if !(n_cols >= 2 && (w_norm >= 0.60 || (n_cols <= 3 && w_norm >= 0.42))) {
        return false;
    }

    let narrow_three_or_fewer = n_cols <= 3 && w_norm < 0.60;
    let min_prose_words = if narrow_three_or_fewer { 2 } else { 4 };
    let min_prose_chars = if narrow_three_or_fewer { 12 } else { 22 };

    let mut prose_col_counts: HashMap<usize, usize> = HashMap::new();
    let mut col_cell_lens: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut col_numeric_counts: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut col_typed_numeric_counts: HashMap<usize, (usize, usize)> = HashMap::new();

    for row in rows {
        for (c, cell) in row.iter().take(n_cols).enumerate() {
            let cell_txt = cell.trim();
            if cell_txt.is_empty() {
                continue;
            }
            let char_len = cell_txt.chars().count();
            col_cell_lens.entry(c).or_default().push(char_len as f64);

            let n_dig = cell_txt.chars().filter(|ch| ch.is_numeric()).count();
            let n_alp = cell_txt.chars().filter(|ch| ch.is_alphabetic()).count();
            let entry = col_numeric_counts.entry(c).or_insert((0, 0));
            let is_num_cell = (n_dig >= 2 && n_alp <= 5) || (n_dig >= 1 && n_alp <= 2);
            if is_num_cell {
                entry.0 += 1;
            }
            entry.1 += 1;

            let typed_entry = col_typed_numeric_counts.entry(c).or_insert((0, 0));
            if matches!(
                classify_cell(cell_txt),
                ColumnType::Numeric | ColumnType::Currency
            ) {
                typed_entry.0 += 1;
            }
            typed_entry.1 += 1;

            let word_count = cell_txt.split_whitespace().count();
            if word_count >= min_prose_words
                && char_len >= min_prose_chars
                && n_alp >= 10
                && n_alp > 2 * n_dig
                && let Some(first_alpha) = cell_txt.chars().find(|ch| ch.is_alphabetic())
                && first_alpha.is_lowercase()
            {
                *prose_col_counts.entry(c).or_insert(0) += 1;
            }
        }
    }

    let grid_w = f64::from(grid.x2.saturating_sub(grid.x1)).max(1.0);
    for (&c, &prose_rows) in &prose_col_counts {
        if prose_rows < 3 || c + 1 >= grid.col_bounds.len() {
            continue;
        }
        let col_w_frac =
            f64::from(grid.col_bounds[c + 1].saturating_sub(grid.col_bounds[c])) / grid_w;
        if col_w_frac < 0.25 {
            continue;
        }
        // Exemption 1: wide structured spec/code tables (e.g. RFC bit-field tables).
        if n_cols >= 4 {
            let short_other_cols = col_cell_lens
                .iter()
                .filter(|&(&oc, lens)| oc != c && lens.len() >= 3 && median_f64(lens) <= 12.0)
                .count();
            if short_other_cols >= 3 {
                continue;
            }
        }
        // Exemption 2: financial/invoice blocks with a numeric/currency column.
        if w_norm < 0.60 {
            let has_numeric_other = col_numeric_counts
                .iter()
                .any(|(&oc, &(num, tot))| oc != c && tot >= 2 && (num as f64 / tot as f64) >= 0.50);
            if has_numeric_other {
                continue;
            }
        } else {
            let has_wide_numeric_other =
                col_typed_numeric_counts.iter().any(|(&oc, &(num, tot))| {
                    oc != c
                        && oc + 1 < grid.col_bounds.len()
                        && (f64::from(grid.col_bounds[oc + 1].saturating_sub(grid.col_bounds[oc]))
                            / grid_w)
                            >= 0.08
                        && tot >= 3
                        && (num as f64 / tot as f64) >= 0.65
                });
            if has_wide_numeric_other {
                continue;
            }
        }
        return true;
    }

    false
}

/// Compute normalized horizontal `[x1, x2]` bounds per column from cell bounding boxes.
pub fn compute_column_x_spans(cell_bboxes: &[Vec<Option<BoundingBox>>]) -> Option<Vec<(f32, f32)>> {
    if cell_bboxes.is_empty() {
        return None;
    }
    let num_cols = cell_bboxes.iter().map(Vec::len).max().unwrap_or(0);
    if num_cols == 0 {
        return None;
    }

    let mut spans = Vec::with_capacity(num_cols);
    for col_idx in 0..num_cols {
        let mut min_x1 = f32::INFINITY;
        let mut max_x2 = f32::NEG_INFINITY;
        let mut found = false;
        for row in cell_bboxes {
            if let Some(Some(b)) = row.get(col_idx)
                && b.width() > 0.0
            {
                min_x1 = min_x1.min(b.x1);
                max_x2 = max_x2.max(b.x2);
                found = true;
            }
        }
        if !found {
            return None;
        }
        spans.push((min_x1, max_x2));
    }
    Some(spans)
}

#[allow(clippy::type_complexity)]
fn compute_bordered_quality_metrics(
    rows: &[Vec<String>],
    cell_bboxes: &[Vec<Option<BoundingBox>>],
    col_spans: Option<&[(f32, f32)]>,
    remapped_merges: &[(usize, usize, usize)],
    page_height: u32,
) -> (usize, usize, usize, usize) {
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut merged_cols: HashSet<usize> = HashSet::new();
    for &(mr, c1, c2) in remapped_merges {
        if mr < rows.len() && c1 < rows[mr].len() && !rows[mr][c1].trim().is_empty() {
            merged_cols.extend(c1..c2.min(width));
        }
    }

    let mut eff_cols: Vec<usize> = Vec::new();
    for col_idx in 0..width {
        let col_empty = rows
            .iter()
            .all(|r| r.get(col_idx).is_none_or(|c| c.trim().is_empty()));
        if !col_empty || merged_cols.contains(&col_idx) {
            eff_cols.push(col_idx);
            continue;
        }
        let is_edge = col_idx == 0 || col_idx + 1 == width;
        let is_tiny = col_spans
            .and_then(|sp| sp.get(col_idx))
            .is_some_and(|&(x1, x2)| (x2 - x1) < 0.025);
        if !is_edge && !is_tiny {
            eff_cols.push(col_idx);
        }
    }
    let eff_col_set: HashSet<usize> = eff_cols.iter().copied().collect();

    let mut row_heights_norm = Vec::with_capacity(cell_bboxes.len());
    let mut row_heights_px = Vec::with_capacity(cell_bboxes.len());
    for r_boxes in cell_bboxes {
        let first_box = r_boxes.iter().flatten().next();
        let norm_h = first_box.map_or(0.0_f64, |b| f64::from((b.y2 - b.y1).max(0.0)));
        row_heights_norm.push(norm_h);
        row_heights_px.push(norm_h * f64::from(page_height));
    }

    let mut pop_heights: Vec<f64> = rows
        .iter()
        .zip(row_heights_px.iter())
        .filter(|&(r, &h)| h > 0.0 && r.iter().any(|c| !c.trim().is_empty()))
        .map(|(_, &h)| h)
        .collect();
    pop_heights.sort_by(f64::total_cmp);
    let median_pop_h = if pop_heights.is_empty() {
        0.0
    } else {
        pop_heights[pop_heights.len() / 2]
    };

    let mut eff_rows: Vec<usize> = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        if row.iter().any(|c| !c.trim().is_empty()) {
            eff_rows.push(r_idx);
            continue;
        }
        let is_row_edge = r_idx == 0 || r_idx + 1 == rows.len();
        let rel_limit = if is_row_edge { 0.45 } else { 0.40 };
        let is_thin_sliver = median_pop_h > 0.0
            && row_heights_px[r_idx] > 0.0
            && row_heights_px[r_idx] < rel_limit * median_pop_h
            && row_heights_norm[r_idx] < 0.025;
        if !is_thin_sliver {
            eff_rows.push(r_idx);
        }
    }
    let eff_row_set: HashSet<usize> = eff_rows.iter().copied().collect();

    let merged_skip: usize = remapped_merges
        .iter()
        .filter(|&&(mr, _, _)| eff_row_set.contains(&mr))
        .map(|&(_, c1, c2)| {
            (c1..c2.min(width))
                .filter(|c| eff_col_set.contains(c))
                .count()
                .saturating_sub(1)
        })
        .sum();

    let detected_grid_rows = eff_rows.len();
    let detected_grid_cells = (eff_rows.len() * eff_cols.len()).saturating_sub(merged_skip);
    let ocr_populated_cells: usize = eff_rows
        .iter()
        .map(|&r_idx| {
            eff_cols
                .iter()
                .filter(|&&c_idx| rows[r_idx].get(c_idx).is_some_and(|c| !c.trim().is_empty()))
                .count()
        })
        .sum();
    let dropped_empty_rows = eff_rows
        .iter()
        .filter(|&&r_idx| rows[r_idx].iter().all(|c| c.trim().is_empty()))
        .count();

    (
        detected_grid_rows,
        detected_grid_cells,
        ocr_populated_cells,
        dropped_empty_rows,
    )
}

/// Populate a [`DetectedGrid`] from page tokens with full rejection and confidence options.
///
/// Returns `None` when the candidate grid has fewer than 2 populated cells, matches false-positive
/// borderless prose, or is an ultra-sparse low-confidence bordered noise grid.
pub fn map_tokens_to_table_with_options(
    tokens: &[OcrToken],
    grid: &DetectedGrid,
    page: &PageImage,
    options: &MapTableOptions<'_>,
) -> Option<ExtractedTable> {
    map_tokens_to_table_with_diagnostics(tokens, grid, page, options, None)
}

/// Populate a [`DetectedGrid`] from page tokens, incrementing `prose_rejected_out` when rejected
/// by the borderless multi-column prose filter.
pub fn map_tokens_to_table_with_diagnostics(
    tokens: &[OcrToken],
    grid: &DetectedGrid,
    page: &PageImage,
    options: &MapTableOptions<'_>,
    prose_rejected_out: Option<&mut usize>,
) -> Option<ExtractedTable> {
    let num_rows = grid.num_rows();
    let num_cols = grid.num_cols();
    if num_rows == 0 || num_cols == 0 {
        return None;
    }

    let mut cell_tokens: Vec<Vec<Vec<(usize, &OcrToken)>>> =
        vec![vec![Vec::new(); num_cols]; num_rows];
    let mut matched_confs: Vec<f32> = Vec::new();
    let grid_box = (
        grid.x1 as f32,
        grid.y1 as f32,
        grid.x2 as f32,
        grid.y2 as f32,
    );

    for (tok_id, tok) in tokens.iter().enumerate() {
        if tok.confidence < options.min_confidence {
            continue;
        }
        if !token_inside_box(tok, grid_box, 6.0) {
            continue;
        }
        if let (Some(r_idx), Some(c_idx)) = (
            find_cell_index(tok.cy(), &grid.row_bounds, 6.0),
            find_cell_index(tok.cx(), &grid.col_bounds, 6.0),
        ) {
            cell_tokens[r_idx][c_idx].push((tok_id, tok));
            matched_confs.push(tok.confidence);
        }
    }

    rebalance_border_straddling_tokens(&mut cell_tokens, grid);

    let mut merges_by_orig_row: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for &(orig_r, c_start, c_end) in &grid.cell_merges {
        merges_by_orig_row
            .entry(orig_r)
            .or_default()
            .push((c_start, c_end));
    }

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut cell_bboxes: Vec<Vec<Option<BoundingBox>>> = Vec::new();
    let mut cell_confs: Option<Vec<Vec<Option<f32>>>> =
        options.track_cell_confidences.then(Vec::new);
    let mut remapped_merges: Vec<(usize, usize, usize)> = Vec::new();

    for (r, row_cells) in cell_tokens.iter_mut().enumerate().take(num_rows) {
        let y1 = grid.row_bounds[r];
        let y2 = grid.row_bounds[r + 1];
        let row_merges = merges_by_orig_row.get(&r).map(Vec::as_slice).unwrap_or(&[]);

        if !row_merges.is_empty() {
            for &(c_start, c_end) in row_merges {
                let mut merged_toks = Vec::new();
                for cell in row_cells.iter_mut().take(c_end.min(num_cols)).skip(c_start) {
                    merged_toks.append(cell);
                }
                if !merged_toks.is_empty() && c_start < num_cols {
                    row_cells[c_start] = merged_toks;
                }
            }
        }

        let subrows = if options.implicit_rows && grid.has_borders && row_merges.is_empty() {
            try_split_implicit_subrows(
                row_cells,
                y1,
                y2,
                &grid.col_bounds,
                page.width,
                page.height,
                options.rtl,
            )
        } else {
            None
        };

        if let Some(expanded) = subrows {
            for (sub_vals, sub_boxes, sub_confs) in expanded {
                rows.push(sub_vals);
                cell_bboxes.push(sub_boxes);
                if let Some(confs) = &mut cell_confs {
                    confs.push(sub_confs);
                }
            }
        } else {
            let new_row_idx = rows.len();
            let mut row_vals = Vec::with_capacity(num_cols);
            let mut row_boxes = Vec::with_capacity(num_cols);
            let mut row_confs = Vec::with_capacity(num_cols);

            for (c, cell) in row_cells.iter().enumerate() {
                let raw: Vec<&OcrToken> = cell.iter().map(|&(_, t)| t).collect();
                let val = join_cell_tokens(&raw, options.rtl);
                if options.track_cell_confidences {
                    if !val.is_empty() && !raw.is_empty() {
                        let min_c = raw
                            .iter()
                            .map(|t| t.confidence)
                            .fold(f32::INFINITY, f32::min);
                        row_confs.push(Some(
                            ((f64::from(min_c) * 10_000.0).round() / 10_000.0) as f32,
                        ));
                    } else {
                        row_confs.push(None);
                    }
                }
                row_vals.push(val);
                row_boxes.push(Some(BoundingBox::from_pixels(
                    grid.col_bounds[c] as f32,
                    y1 as f32,
                    grid.col_bounds[c + 1] as f32,
                    y2 as f32,
                    page.width,
                    page.height,
                )));
            }

            rows.push(row_vals);
            cell_bboxes.push(row_boxes);
            if let Some(confs) = &mut cell_confs {
                confs.push(row_confs);
            }
            for &(c_start, c_end) in row_merges {
                remapped_merges.push((new_row_idx, c_start, c_end));
            }
        }
    }

    let populated_cells = rows
        .iter()
        .flat_map(|row| row.iter())
        .filter(|cell| !cell.trim().is_empty())
        .count();
    if populated_cells < 2 {
        return None;
    }
    if !grid.has_borders
        && options.filter_borderless_prose
        && is_false_positive_borderless_prose(grid, &rows, page.width)
    {
        if let Some(counter) = prose_rejected_out {
            *counter += 1;
        }
        return None;
    }

    let col_spans = compute_column_x_spans(&cell_bboxes);
    let table_bbox = Some(BoundingBox::from_pixels(
        grid.x1 as f32,
        grid.y1 as f32,
        grid.x2 as f32,
        grid.y2 as f32,
        page.width,
        page.height,
    ));

    let avg_conf = if matched_confs.is_empty() {
        None
    } else {
        let sum: f64 = matched_confs.iter().map(|&c| f64::from(c)).sum();
        Some(sum / matched_confs.len() as f64)
    };

    let total_grid_cells = num_rows * num_cols;
    if grid.has_borders
        && total_grid_cells >= 12
        && populated_cells <= 2
        && (populated_cells as f64 / total_grid_cells as f64) < 0.10
        && avg_conf.is_some_and(|c| c < 0.75)
    {
        return None;
    }

    let (detected_grid_rows, detected_grid_cells, ocr_populated_cells, dropped_empty_rows) =
        if grid.has_borders && options.track_cell_confidences {
            let (gr, gc, pc, dr) = compute_bordered_quality_metrics(
                &rows,
                &cell_bboxes,
                col_spans.as_deref(),
                &remapped_merges,
                page.height,
            );
            (Some(gr), Some(gc), Some(pc), dr)
        } else {
            (None, None, None, 0)
        };

    Some(ExtractedTable {
        page_number: page.page_number,
        table_index_on_page: options.table_idx,
        rows,
        bbox: table_bbox,
        cell_bboxes: Some(cell_bboxes),
        column_x_spans: col_spans,
        horizontal_merges: (!remapped_merges.is_empty()).then_some(remapped_merges),
        backend: options.backend_name.to_owned(),
        confidence: avg_conf.map(|c| ((c * 10_000.0).round() / 10_000.0) as f32),
        cell_confidences: cell_confs,
        title: None,
        image_index: page.image_index,
        detected_grid_rows,
        detected_grid_cells,
        ocr_populated_cells,
        dropped_empty_rows,
    })
}

/// Populate a [`DetectedGrid`]'s cells from OCR/native tokens.
///
/// Returns an empty [`ExtractedTable`] (`is_empty() == true`) when the candidate is rejected as
/// single-cell noise, sparse chart noise, or multi-column borderless prose.
pub fn map_tokens_to_table(
    tokens: &[OcrToken],
    grid: &DetectedGrid,
    page: &PageImage,
    table_idx: usize,
    implicit_rows: bool,
    rtl: bool,
) -> ExtractedTable {
    let options = MapTableOptions {
        table_idx,
        implicit_rows,
        rtl,
        ..Default::default()
    };
    map_tokens_to_table_with_options(tokens, grid, page, &options).unwrap_or_else(|| {
        ExtractedTable {
            page_number: page.page_number,
            image_index: page.image_index,
            table_index_on_page: table_idx,
            ..Default::default()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        DetectedGrid, find_cell_index, is_false_positive_borderless_prose,
        is_structured_cell_value, join_cell_tokens,
    };
    use crate::models::OcrToken;

    #[test]
    fn find_cell_index_bisect_tie_breaks() {
        let bounds = [10, 50, 100, 200];
        assert_eq!(find_cell_index(5.0, &bounds, 4.0), None);
        assert_eq!(find_cell_index(10.0, &bounds, 4.0), Some(0));
        assert_eq!(find_cell_index(50.0, &bounds, 4.0), Some(0));
        assert_eq!(find_cell_index(50.1, &bounds, 4.0), Some(1));
        assert_eq!(find_cell_index(100.0, &bounds, 4.0), Some(1));
        assert_eq!(find_cell_index(200.0, &bounds, 4.0), Some(2));
        assert_eq!(find_cell_index(250.0, &bounds, 4.0), None);
    }

    #[test]
    fn structured_cell_classifier_matches_schema_rules() {
        for structured in [
            "18,870",
            "209",
            "$100.00",
            "($45.00)",
            "-45.00 €",
            "06/22/2015",
            "2026-01-01",
            "1.5e-3",
            "1,23,456.78",
            "1.234,56",
            "CHF 1'234.50",
            "46%",
            "#12",
            "1 234,56",
            "10/11/13",
            "Jan 5, 2026",
            "5 Jan 2026",
            "ש\"ח 100",
        ] {
            assert!(
                is_structured_cell_value(structured),
                "expected structured: {structured:?}"
            );
        }
        for plain in ["", "Bankura", "Cases reported", "(-100)", "1+2+3"] {
            assert!(
                !is_structured_cell_value(plain),
                "expected non-structured: {plain:?}"
            );
        }
    }

    #[test]
    fn join_cell_tokens_ascii_fast_path_and_bidi() {
        let t1 = OcrToken::new("Hello", 10.0, 10.0, 60.0, 24.0);
        let t2 = OcrToken::new("World", 70.0, 10.0, 120.0, 24.0);
        assert_eq!(join_cell_tokens(&[&t1, &t2], false), "Hello World");
        assert_eq!(join_cell_tokens(&[&t1, &t2], true), "Hello World");

        let n = OcrToken::new("100", 10.0, 10.0, 40.0, 24.0);
        let h = OcrToken::new("שלום", 80.0, 10.0, 140.0, 24.0);
        assert_eq!(join_cell_tokens(&[&n, &h], true), "שלום 100");
    }

    #[test]
    fn join_cell_tokens_preserves_embedded_ltr_phrases_in_rtl_lines() {
        let line = |words: &[&str]| -> Vec<OcrToken> {
            words
                .iter()
                .enumerate()
                .map(|(i, w)| {
                    let x = 10.0 + (i as f32) * 80.0;
                    OcrToken::new(*w, x, 10.0, x + 60.0, 30.0)
                })
                .collect()
        };

        let ar_ny = line(&["New", "York", "إلى", "رحلة"]);
        let ar_ny_refs: Vec<&OcrToken> = ar_ny.iter().collect();
        assert_eq!(join_cell_tokens(&ar_ny_refs, false), "رحلة إلى New York");
        assert_eq!(join_cell_tokens(&ar_ny_refs, true), "رحلة إلى New York");

        let cases: &[(&[&str], &str)] = &[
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
            let toks = line(words);
            let refs: Vec<&OcrToken> = toks.iter().collect();
            assert_eq!(join_cell_tokens(&refs, true), expected, "words={words:?}");
        }
    }

    #[test]
    fn borderless_prose_filter_exempts_full_width_financial_invoices_and_rejects_prose() {
        let page_w = 1000u32;
        let mk_rows = |data: &[&[&str]]| -> Vec<Vec<String>> {
            data.iter()
                .map(|r| r.iter().map(|s| (*s).to_owned()).collect())
                .collect()
        };

        // 1. Full-width 3-col financial invoice -> exempted.
        let wide_inv3 = DetectedGrid {
            x1: 100,
            y1: 100,
            x2: 850,
            y2: 350,
            row_bounds: vec![100, 150, 200, 250, 300, 350],
            col_bounds: vec![100, 560, 680, 850],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        assert!(!is_false_positive_borderless_prose(
            &wide_inv3,
            &mk_rows(&[
                &["Description", "Qty", "Amount"],
                &["monthly cloud hosting and storage service", "2", "$120.00"],
                &["annual domain renewal and dns routing", "1", "$45.50"],
                &["priority enterprise support tier addon", "3", "$310.00"],
                &["dedicated backup snapshot retention fee", "4", "$89.99"],
            ]),
            page_w
        ));

        // 2. Full-width 2-col financial invoice -> exempted.
        let wide_inv2 = DetectedGrid {
            x1: 100,
            y1: 100,
            x2: 850,
            y2: 300,
            row_bounds: vec![100, 150, 200, 250, 300],
            col_bounds: vec![100, 680, 850],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        assert!(!is_false_positive_borderless_prose(
            &wide_inv2,
            &mk_rows(&[
                &["monthly cloud hosting and storage service", "$120.00"],
                &["annual domain renewal and dns routing", "$45.50"],
                &["priority enterprise support tier addon", "$310.00"],
                &["dedicated backup snapshot retention fee", "$89.99"],
            ]),
            page_w
        ));

        // 3. Full-width 4-col financial table -> exempted.
        let wide_inv4 = DetectedGrid {
            x1: 100,
            y1: 100,
            x2: 900,
            y2: 300,
            row_bounds: vec![100, 150, 200, 250, 300],
            col_bounds: vec![100, 420, 580, 740, 900],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        assert!(!is_false_positive_borderless_prose(
            &wide_inv4,
            &mk_rows(&[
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
            ]),
            page_w
        ));

        // 4. Wide 2-col prose with narrow line-number margin (col_w_frac = 0.05 < 0.08) -> rejected.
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
        assert!(is_false_positive_borderless_prose(
            &margin_grid,
            &mk_rows(&[
                &[
                    "1",
                    "the quarterly report discusses how volatility affected"
                ],
                &["2", "operating margins across several industrial sectors"],
                &["3", "during the second half of the fiscal year while"],
                &["4", "management expects steady growth across all regions"],
            ]),
            page_w
        ));

        // 5. Wide 3-col prose newsletter + headline sidebar -> rejected.
        let wide_news = DetectedGrid {
            x1: 100,
            y1: 100,
            x2: 850,
            y2: 350,
            row_bounds: vec![100, 150, 200, 250, 300, 350],
            col_bounds: vec![100, 420, 620, 850],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        assert!(is_false_positive_borderless_prose(
            &wide_news,
            &mk_rows(&[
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
            ]),
            page_w
        ));

        // 6. Narrow (< 0.60) invoice block exempted vs narrow non-numeric prose rejected.
        let narrow = DetectedGrid {
            x1: 420,
            y1: 100,
            x2: 910,
            y2: 300,
            row_bounds: vec![100, 150, 200, 250, 300],
            col_bounds: vec![420, 740, 910],
            has_borders: false,
            cell_merges: Vec::new(),
        };
        assert!(!is_false_positive_borderless_prose(
            &narrow,
            &mk_rows(&[
                &["netto rabatt abzug", "3393.40"],
                &["warenumsatz steuer", "136.--"],
                &["spesen verpackung", "45.--"],
                &["restbetrag netto", "3074.40"],
            ]),
            page_w
        ));
        assert!(is_false_positive_borderless_prose(
            &narrow,
            &mk_rows(&[
                &["supports the work", "Spotlight"],
                &["development and", "Newsletter"],
                &["commercialization of", "Highlights"],
                &["research programs", "Resources"],
            ]),
            page_w
        ));
    }
}
