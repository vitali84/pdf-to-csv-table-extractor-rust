//! Header detection, column type inference, grid normalization, and cross-page schema-based table grouping.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use rapidfuzz::fuzz;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use crate::models::{
    ColumnType, ExtractedTable, ExtractionConfig, MatchReason, MergeMode, TableGroup, TableSchema,
    TableSourceRef,
};

/// Unique key `(page_number, image_index, table_index_on_page)` identifying an [`ExtractedTable`].
pub type TableKey = (usize, usize, usize);
/// Mapping from [`TableKey`] to 1-based [`TableGroup::group_id`].
pub type TableGroupMap = BTreeMap<TableKey, usize>;
/// Horizontal cell merge span `(row_idx, col_start, col_end_exclusive)`.
pub type HorizontalMerge = (usize, usize, usize);
/// Normalized horizontal column span `(x1, x2)` in `[0.0, 1.0]`.
pub type ColumnXSpan = (f32, f32);
/// Per-cell confidence matrix matching table rows and columns.
pub type CellConfidenceGrid = Vec<Vec<Option<f32>>>;
/// Output of [`normalize_table_grid`]: rectified rows, optional column spans, and remapped merges.
pub type NormalizedTableGrid = (
    Vec<Vec<String>>,
    Option<Vec<ColumnXSpan>>,
    Vec<HorizontalMerge>,
);
/// Output of [`strip_title_banner_rows`]: remaining rows, shifted merges, and resolved title.
pub type StrippedBannerResult = (Vec<Vec<String>>, Vec<HorizontalMerge>, Option<String>);

const MAX_CLASSIFY_LEN: usize = 128;

const SINGLE_CURRENCY_SYMS: &[&str] = &[
    "$", "€", "£", "¥", "₹", "₪", "₽", "₴", "₩", "₺", "원", "円", "元", "ש\"ח", "ש״ח",
];

const CI_CURRENCY_SYMS: &[&str] = &[
    "USD", "EUR", "GBP", "CAD", "AUD", "CHF", "ILS", "NIS", "RUB", "UAH", "PLN", "INR", "JPY",
    "KRW", "BRL", "SEK", "NOK", "DKK", "CZK", "HUF", "RON", "SAR", "AED", "MXN", "SGD", "HKD",
    "NZD", "ZAR", "TRY", "TWD", "THB", "IDR", "MYR", "PHP", "ZŁ", "RS.", "RS", "РУБ.", "РУБ",
];

/// Sorted lowercase column header keywords used as lexical cues in [`score_header`].
const HEADER_KEYWORDS: &[&str] = &[
    "account",
    "address",
    "amount",
    "balance",
    "category",
    "city",
    "code",
    "company",
    "cost",
    "count",
    "country",
    "credit",
    "currency",
    "customer",
    "date",
    "debit",
    "department",
    "desc",
    "description",
    "discount",
    "due",
    "email",
    "fee",
    "hours",
    "id",
    "invoice",
    "item",
    "merchant",
    "metric",
    "month",
    "name",
    "net",
    "no",
    "note",
    "notes",
    "number",
    "order",
    "part",
    "payment",
    "percent",
    "period",
    "phone",
    "price",
    "product",
    "qty",
    "quantity",
    "quarter",
    "rate",
    "ref",
    "reference",
    "region",
    "remarks",
    "sku",
    "state",
    "status",
    "subtotal",
    "summary",
    "supplier",
    "tax",
    "territory",
    "time",
    "title",
    "total",
    "totals",
    "transaction",
    "type",
    "unit",
    "units",
    "user",
    "value",
    "vendor",
    "year",
];

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut first = true;
    for word in s.split_whitespace() {
        if !first {
            out.push(' ');
        }
        out.push_str(word);
        first = false;
    }
    out
}

fn is_month_word(word: &str) -> bool {
    const MONTHS: [&str; 12] = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let bare = word.strip_suffix('.').unwrap_or(word);
    if bare.len() < 3 || !bare.is_ascii() {
        return false;
    }
    let lower = bare.to_ascii_lowercase();
    let prefix = &lower[..3];
    MONTHS.contains(&prefix) && lower[3..].bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_date_str(text: &str) -> bool {
    let mut parts = text.split(' ');
    let Some(p0) = parts.next() else {
        return false;
    };
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) => {
            let segs: Vec<&str> = p0.split(['-', '/', '.']).collect();
            if segs.len() != 3
                || !segs
                    .iter()
                    .all(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            {
                return false;
            }
            (segs[0].len() == 4
                && (1..=2).contains(&segs[1].len())
                && (1..=2).contains(&segs[2].len()))
                || ((1..=2).contains(&segs[0].len())
                    && (1..=2).contains(&segs[1].len())
                    && (2..=4).contains(&segs[2].len()))
        }
        (Some(p1), Some(p2), None) => {
            let p2_year = (2..=4).contains(&p2.len()) && p2.bytes().all(|b| b.is_ascii_digit());
            if !p2_year {
                return false;
            }
            let p1_day = {
                let d = p1.strip_suffix(',').unwrap_or(p1);
                (1..=2).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit())
            };
            let p0_day = (1..=2).contains(&p0.len()) && p0.bytes().all(|b| b.is_ascii_digit());
            (is_month_word(p0) && p1_day) || (p0_day && is_month_word(p1))
        }
        _ => false,
    }
}

fn has_multiple_non_exp_signs(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut exp_sign_idx: Option<usize> = None;
    for i in 0..bytes.len().saturating_sub(2) {
        if matches!(bytes[i], b'e' | b'E')
            && matches!(bytes[i + 1], b'+' | b'-')
            && bytes[i + 2].is_ascii_digit()
        {
            exp_sign_idx = Some(i + 1);
            break;
        }
    }
    bytes
        .iter()
        .enumerate()
        .filter(|&(idx, &b)| Some(idx) != exp_sign_idx && matches!(b, b'+' | b'-'))
        .count()
        > 1
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_grouped_number(s: &str, group_sep: char, dec_sep: Option<char>, indian: bool) -> bool {
    let (int_part, frac_part) = match dec_sep {
        Some(ds) => match s.split_once(ds) {
            Some((i, f)) => (i, Some(f)),
            None => (s, None),
        },
        None => (s, None),
    };
    if let Some(f) = frac_part
        && !all_digits(f)
    {
        return false;
    }
    let groups: Vec<&str> = int_part.split(group_sep).collect();
    if groups.len() < 2 {
        return false;
    }
    if indian {
        if groups.len() < 3 {
            return false;
        }
        (1..=2).contains(&groups[0].len())
            && all_digits(groups[0])
            && groups[1..groups.len() - 1]
                .iter()
                .all(|g| g.len() == 2 && all_digits(g))
            && groups.last().is_some_and(|g| g.len() == 3 && all_digits(g))
    } else {
        (1..=3).contains(&groups[0].len())
            && all_digits(groups[0])
            && groups[1..].iter().all(|g| g.len() == 3 && all_digits(g))
    }
}

fn is_number_part(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if is_grouped_number(s, ',', Some('.'), false)
        || is_grouped_number(s, ',', Some('.'), true)
        || is_grouped_number(s, '.', Some(','), false)
        || is_grouped_number(s, '\'', Some('.'), false)
        || is_grouped_number(s, '\'', Some(','), false)
        || is_grouped_number(s, '’', Some('.'), false)
        || is_grouped_number(s, '’', Some(','), false)
        || is_grouped_number(s, ' ', Some('.'), false)
        || is_grouped_number(s, ' ', Some(','), false)
    {
        return true;
    }
    // Plain or scientific notation: `\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?`
    let (mantissa, exp_ok) = match s.find(['e', 'E']) {
        Some(idx) => {
            let exp = &s[idx + 1..];
            let exp_digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
            (&s[..idx], all_digits(exp_digits))
        }
        None => (s, true),
    };
    if !exp_ok {
        return false;
    }
    match mantissa.split_once(['.', ',']) {
        Some((int_p, frac_p)) => all_digits(int_p) && all_digits(frac_p),
        None => all_digits(mantissa),
    }
}

fn strip_optional_sign_prefix(s: &str, allow_hash: bool) -> &str {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return s;
    };
    let is_prefix = matches!(first, '(' | '-' | '+') || (allow_hash && first == '#');
    if !is_prefix {
        return s;
    }
    let rest = chars.as_str();
    rest.strip_prefix(' ').unwrap_or(rest)
}

fn strip_optional_trailing_sign(s: &str) -> &str {
    if let Some(rest) = s.strip_suffix(['-', '+']) {
        rest.strip_suffix(' ').unwrap_or(rest)
    } else {
        s
    }
}

fn match_currency_symbol_prefix(s: &str) -> Option<&str> {
    for sym in SINGLE_CURRENCY_SYMS {
        if let Some(rest) = s.strip_prefix(sym) {
            return Some(rest);
        }
    }
    for sym in CI_CURRENCY_SYMS {
        let len = sym.len();
        if s.is_char_boundary(len) && s[..len].eq_ignore_ascii_case(sym) {
            return Some(&s[len..]);
        }
        let sym_chars = sym.chars().count();
        let mut end = 0usize;
        let mut count = 0usize;
        for (idx, ch) in s.char_indices() {
            if count == sym_chars {
                break;
            }
            end = idx + ch.len_utf8();
            count += 1;
        }
        if count == sym_chars && s[..end].to_uppercase() == *sym {
            return Some(&s[end..]);
        }
    }
    None
}

fn match_currency_symbol_suffix(s: &str) -> Option<&str> {
    for sym in SINGLE_CURRENCY_SYMS {
        if let Some(rest) = s.strip_suffix(sym) {
            return Some(rest);
        }
    }
    for sym in CI_CURRENCY_SYMS {
        let sym_chars = sym.chars().count();
        let mut start = s.len();
        let mut count = 0usize;
        for (idx, _) in s.char_indices().rev() {
            start = idx;
            count += 1;
            if count == sym_chars {
                break;
            }
        }
        if count == sym_chars && s[start..].to_uppercase() == *sym {
            return Some(&s[..start]);
        }
    }
    None
}

fn is_numeric_str(text: &str) -> bool {
    let mut s = strip_optional_sign_prefix(text, true);
    if let Some(no_paren) = s.strip_suffix(')') {
        s = no_paren.strip_suffix(' ').unwrap_or(no_paren);
    }
    s = strip_optional_trailing_sign(s);
    s = s.strip_suffix('%').unwrap_or(s);
    is_number_part(s)
}

fn is_currency_str(text: &str) -> bool {
    let mut s = strip_optional_sign_prefix(text, false);
    if let Some(no_paren) = s.strip_suffix(')') {
        s = no_paren.strip_suffix(' ').unwrap_or(no_paren);
    }

    // Form 1: <prefix?> <CURR_SYM> <sign?> <NUMBER_PART> <sign?>
    if let Some(after_sym) = match_currency_symbol_prefix(s) {
        let mut rest = after_sym.strip_prefix(' ').unwrap_or(after_sym);
        if let Some(first) = rest.chars().next().filter(|&c| c == '-' || c == '+') {
            rest = &rest[first.len_utf8()..];
            rest = rest.strip_prefix(' ').unwrap_or(rest);
        }
        rest = strip_optional_trailing_sign(rest);
        if is_number_part(rest) {
            return true;
        }
    }

    // Form 2: <prefix?> <NUMBER_PART> <sign?> <CURR_SYM> <sign?>
    let s2 = strip_optional_trailing_sign(s);
    if let Some(before_sym) = match_currency_symbol_suffix(s2) {
        let mut rest = before_sym.strip_suffix(' ').unwrap_or(before_sym);
        rest = strip_optional_trailing_sign(rest);
        if is_number_part(rest) {
            return true;
        }
    }

    false
}

/// Classify a single cell string into a coarse semantic [`ColumnType`] in linear time.
pub fn classify_cell(value: &str) -> ColumnType {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return ColumnType::Empty;
    }
    if trimmed.chars().count() > MAX_CLASSIFY_LEN {
        return ColumnType::Text;
    }
    let text = collapse_ws(trimmed);
    if is_date_str(&text) {
        return ColumnType::Date;
    }
    if !has_multiple_non_exp_signs(&text) {
        if is_currency_str(&text) {
            return ColumnType::Currency;
        }
        if is_numeric_str(&text) {
            return ColumnType::Numeric;
        }
    }
    ColumnType::Text
}

fn is_year_label(value: &str) -> bool {
    let s = value.trim();
    s.len() == 4
        && s.bytes().all(|b| b.is_ascii_digit())
        && (s.starts_with("19") || s.starts_with("20") || s == "2100")
}

#[inline]
fn is_header_word_char(ch: char) -> bool {
    !matches!(
        get_general_category(ch),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::MathSymbol
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::OtherSymbol
            | GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
            | GeneralCategory::SpaceSeparator
            | GeneralCategory::LineSeparator
            | GeneralCategory::ParagraphSeparator
    )
}

/// Normalize a column header (NFKC + Unicode casefold, preserving combining marks) for fuzzy comparison.
pub fn normalize_header_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut pending_space = false;

    let mut push_folded = |fc: char| {
        if is_header_word_char(fc) {
            if pending_space && !out.is_empty() {
                out.push(' ');
            }
            pending_space = false;
            out.push(fc);
        } else if !out.is_empty() {
            pending_space = true;
        }
    };

    if value.is_ascii() {
        for b in value.bytes() {
            if b.is_ascii_alphanumeric() {
                if pending_space && !out.is_empty() {
                    out.push(' ');
                }
                pending_space = false;
                out.push(b.to_ascii_lowercase() as char);
            } else if !out.is_empty() {
                pending_space = true;
            }
        }
        return out;
    }

    for ch in value.nfkc() {
        match ch {
            'ß' | 'ẞ' => {
                push_folded('s');
                push_folded('s');
            }
            'ς' => push_folded('σ'),
            _ => {
                for fc in ch.to_lowercase() {
                    push_folded(fc);
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, Default)]
struct ColumnTypeCounts {
    numeric: usize,
    currency: usize,
    date: usize,
    text: usize,
}

impl ColumnTypeCounts {
    fn add(&mut self, ctype: ColumnType) {
        match ctype {
            ColumnType::Numeric => self.numeric += 1,
            ColumnType::Currency => self.currency += 1,
            ColumnType::Date => self.date += 1,
            ColumnType::Text => self.text += 1,
            ColumnType::Empty | ColumnType::Mixed => {}
        }
    }

    fn resolve(self) -> ColumnType {
        let total = self.numeric + self.currency + self.date + self.text;
        if total == 0 {
            return ColumnType::Empty;
        }
        let candidates = [
            (ColumnType::Numeric, self.numeric),
            (ColumnType::Currency, self.currency),
            (ColumnType::Date, self.date),
            (ColumnType::Text, self.text),
        ];
        let (top_type, top_count) = candidates
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .unwrap_or((ColumnType::Empty, 0));
        if (top_count as f64) / (total as f64) >= 0.6 {
            top_type
        } else if self.date == 0 && self.text == 0 {
            ColumnType::Currency
        } else {
            ColumnType::Mixed
        }
    }
}

fn count_column_types(rows: &[Vec<String>], num_cols: usize) -> Vec<ColumnTypeCounts> {
    let mut counts = vec![ColumnTypeCounts::default(); num_cols];
    for row in rows {
        for (col_idx, bucket) in counts.iter_mut().enumerate() {
            let cell = row.get(col_idx).map_or("", String::as_str);
            bucket.add(classify_cell(cell));
        }
    }
    counts
}

fn counts_to_column_types(counts: &[ColumnTypeCounts]) -> Vec<ColumnType> {
    counts.iter().map(|c| c.resolve()).collect()
}

fn add_row_to_column_counts(
    counts: &mut [ColumnTypeCounts],
    row: &[String],
    row_types: Option<&[ColumnType]>,
) {
    if let Some(types) = row_types {
        for (bucket, &ctype) in counts.iter_mut().zip(types.iter()) {
            bucket.add(ctype);
        }
        return;
    }
    for (col_idx, bucket) in counts.iter_mut().enumerate() {
        let cell = row.get(col_idx).map_or("", String::as_str);
        bucket.add(classify_cell(cell));
    }
}

/// Infer the dominant semantic [`ColumnType`] of each column across data rows.
pub fn infer_column_types(rows: &[Vec<String>], num_cols: usize) -> Vec<ColumnType> {
    counts_to_column_types(&count_column_types(rows, num_cols))
}

type NormalizedGrid = (
    Vec<Vec<String>>,
    Option<Vec<ColumnXSpan>>,
    Vec<HorizontalMerge>,
    Option<CellConfidenceGrid>,
);

fn normalize_table_grid_with_confs(table: &ExtractedTable) -> NormalizedGrid {
    let mut orig_merges_by_row: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    if let Some(merges) = &table.horizontal_merges {
        for &(mr, c1, c2) in merges {
            orig_merges_by_row.entry(mr).or_default().push((c1, c2));
        }
    }

    let kept_rows: Vec<(usize, &Vec<String>)> = table
        .rows
        .iter()
        .enumerate()
        .filter(|(_, row)| row.iter().any(|c| !c.trim().is_empty()))
        .collect();
    if kept_rows.is_empty() {
        return (Vec::new(), None, Vec::new(), None);
    }

    let width = kept_rows.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
    let rows: Vec<Vec<String>> = kept_rows
        .iter()
        .map(|(_, r)| {
            (0..width)
                .map(|i| r.get(i).map_or_else(String::new, |s| s.trim().to_owned()))
                .collect()
        })
        .collect();

    let aligned_confs: Option<Vec<Vec<Option<f32>>>> =
        table.cell_confidences.as_ref().map(|orig| {
            kept_rows
                .iter()
                .map(|&(orig_r, _)| {
                    let src = orig.get(orig_r);
                    (0..width)
                        .map(|i| src.and_then(|r| r.get(i).copied()).flatten())
                        .collect()
                })
                .collect()
        });

    let mut remapped_merges: Vec<(usize, usize, usize)> = Vec::new();
    for (new_r, &(orig_r, _)) in kept_rows.iter().enumerate() {
        if let Some(row_merges) = orig_merges_by_row.get(&orig_r) {
            for &(c1, c2) in row_merges {
                if c1 < width && c2 > c1 {
                    remapped_merges.push((new_r, c1, c2.min(width)));
                }
            }
        }
    }

    let x_spans: Option<&[(f32, f32)]> = table
        .column_x_spans
        .as_deref()
        .filter(|spans| spans.len() == width);

    // Keep columns spanned by a non-empty horizontal merge even when individually empty.
    let mut merged_cols: HashSet<usize> = HashSet::new();
    for &(mr, c1, c2) in &remapped_merges {
        if c1 < width && c2 > c1 && !rows[mr][c1].is_empty() {
            merged_cols.extend(c1..c2.min(width));
        }
    }

    let mut keep_indices: Vec<usize> = Vec::with_capacity(width);
    for col_idx in 0..width {
        let col_empty = rows.iter().all(|row| row[col_idx].is_empty());
        if !col_empty || merged_cols.contains(&col_idx) {
            keep_indices.push(col_idx);
            continue;
        }
        let is_edge = col_idx == 0 || col_idx == width - 1;
        let drop_col = match x_spans {
            Some(xs) => {
                let col_width = xs[col_idx].1 - xs[col_idx].0;
                (is_edge && col_width < 0.06_f32) || (!is_edge && col_width < 0.025_f32)
            }
            None => is_edge,
        };
        if !drop_col {
            keep_indices.push(col_idx);
        }
    }

    if keep_indices.is_empty() {
        return (Vec::new(), None, Vec::new(), None);
    }

    let mut col_remap: HashMap<usize, usize> = HashMap::with_capacity(keep_indices.len());
    for (new_c, &old_c) in keep_indices.iter().enumerate() {
        col_remap.insert(old_c, new_c);
    }

    let pruned_rows: Vec<Vec<String>> = rows
        .iter()
        .map(|row| keep_indices.iter().map(|&i| row[i].clone()).collect())
        .collect();
    let populated_cells = pruned_rows
        .iter()
        .flat_map(|row| row.iter())
        .filter(|cell| !cell.is_empty())
        .count();
    if populated_cells < 2 {
        return (Vec::new(), None, Vec::new(), None);
    }

    let pruned_confs = aligned_confs.map(|confs| {
        confs
            .iter()
            .map(|crow| keep_indices.iter().map(|&i| crow[i]).collect())
            .collect()
    });
    let pruned_spans = x_spans.map(|xs| keep_indices.iter().map(|&i| xs[i]).collect());

    let mut pruned_merges: Vec<(usize, usize, usize)> = Vec::new();
    for &(mr, c1, c2) in &remapped_merges {
        let mapped: Vec<usize> = (c1..c2)
            .filter_map(|c| col_remap.get(&c).copied())
            .collect();
        if mapped.len() >= 2 {
            let min_c = *mapped.iter().min().unwrap_or(&0);
            let max_c = *mapped.iter().max().unwrap_or(&0);
            pruned_merges.push((mr, min_c, max_c + 1));
        }
    }

    (pruned_rows, pruned_spans, pruned_merges, pruned_confs)
}

/// Rectify ragged rows, remove empty rows, prune ghost edge columns, and remap merges.
pub fn normalize_table_grid(table: &ExtractedTable) -> NormalizedTableGrid {
    let (rows, spans, merges, _) = normalize_table_grid_with_confs(table);
    (rows, spans, merges)
}

fn row_has_data_values(
    row: &[String],
    body_types: &[ColumnType],
    row_types: Option<&[ColumnType]>,
) -> bool {
    for (idx, cell) in row.iter().enumerate() {
        let Some(&btype) = body_types.get(idx) else {
            break;
        };
        let ftype = row_types
            .and_then(|rt| rt.get(idx).copied())
            .unwrap_or_else(|| classify_cell(cell));
        match ftype {
            ColumnType::Date | ColumnType::Currency => return true,
            ColumnType::Numeric
                if !(is_year_label(cell)
                    && matches!(
                        btype,
                        ColumnType::Currency | ColumnType::Numeric | ColumnType::Mixed
                    )) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Promote leading single-cell full-width title banner row(s) out of table rows into `title`.
pub fn strip_title_banner_rows(
    rows: &[Vec<String>],
    merges: &[HorizontalMerge],
    existing_title: Option<&str>,
) -> StrippedBannerResult {
    if rows.len() < 3 || rows[0].len() < 2 {
        return (
            rows.to_vec(),
            merges.to_vec(),
            existing_title.map(str::to_owned),
        );
    }

    let num_cols = rows[0].len();
    let mut banner_parts: Vec<String> = Vec::new();
    if let Some(title) = existing_title
        && !title.is_empty()
    {
        banner_parts.push(title.to_owned());
    }

    let mut start_idx = 0usize;
    while start_idx < 2 && (rows.len() - start_idx) >= 3 {
        let cand = &rows[start_idx];
        let non_empty_indices: Vec<usize> = cand
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| (!c.trim().is_empty()).then_some(idx))
            .collect();
        if non_empty_indices.len() != 1 {
            break;
        }
        let col_idx = non_empty_indices[0];
        let row_merges: Vec<(usize, usize)> = merges
            .iter()
            .filter(|&&(mr, _, _)| mr == start_idx)
            .map(|&(_, c1, c2)| (c1, c2))
            .collect();
        let has_full_width_merge = row_merges.iter().any(|&(c1, c2)| c1 == 0 && c2 >= num_cols);
        if num_cols == 2 {
            // 2-column tables require an explicit full-width merge (0, 2) to promote Row 0.
            if !has_full_width_merge {
                break;
            }
        } else {
            // Preserve partial-width super-headers (e.g., "WTT" over cols 2..4) for flattening.
            if row_merges
                .iter()
                .any(|&(c1, c2)| c1 <= col_idx && col_idx < c2 && (c1 > 0 || c2 < num_cols))
            {
                break;
            }
            if row_merges.is_empty()
                && col_idx > 0
                && rows[start_idx + 1]
                    .first()
                    .is_some_and(|c| !c.trim().is_empty())
            {
                break;
            }
        }
        let next_non_empty = rows[start_idx + 1]
            .iter()
            .filter(|c| !c.trim().is_empty())
            .count();
        let later_max = rows[start_idx + 1..(start_idx + 4).min(rows.len())]
            .iter()
            .map(|r| r.iter().filter(|c| !c.trim().is_empty()).count())
            .max()
            .unwrap_or(0);
        if later_max < (num_cols / 2).max(2) && next_non_empty < 2 {
            break;
        }
        let cell_text = cand[col_idx].trim();
        if matches!(
            classify_cell(cell_text),
            ColumnType::Numeric | ColumnType::Currency | ColumnType::Date
        ) {
            break;
        }
        banner_parts.push(cell_text.to_owned());
        start_idx += 1;
    }

    if start_idx == 0 {
        return (
            rows.to_vec(),
            merges.to_vec(),
            existing_title.map(str::to_owned),
        );
    }

    let new_rows = rows[start_idx..].to_vec();
    let new_merges = merges
        .iter()
        .filter(|&&(mr, _, _)| mr >= start_idx)
        .map(|&(mr, c1, c2)| (mr - start_idx, c1, c2))
        .collect();
    let title = if banner_parts.is_empty() {
        None
    } else {
        Some(banner_parts.join(" — "))
    };
    (new_rows, new_merges, title)
}

fn combine_two_header_rows(
    r0: &[String],
    r1: &[String],
    merges: &[(usize, usize, usize)],
) -> Vec<String> {
    let num_cols = r0.len();
    let mut group_label_by_col: HashMap<usize, String> = HashMap::new();
    for &(mr, c1, c2) in merges {
        if mr != 0 {
            continue;
        }
        let parts: Vec<&str> = (c1..c2.min(num_cols))
            .filter_map(|c| {
                let s = r0[c].trim();
                (!s.is_empty()).then_some(s)
            })
            .collect();
        let span_text = parts.join(" ");
        let span_trimmed = span_text.trim();
        if !span_trimmed.is_empty() {
            for c in c1..c2.min(num_cols) {
                group_label_by_col.insert(c, span_trimmed.to_owned());
            }
        }
    }

    let mut merged_header = Vec::with_capacity(num_cols);
    for (c, cell) in r0.iter().enumerate() {
        let top = cell.trim();
        let sub = r1.get(c).map_or("", |s| s.trim());
        if let Some(grp) = group_label_by_col.get(&c) {
            if sub.is_empty() {
                merged_header.push(grp.clone());
            } else {
                merged_header.push(format!("{grp} - {sub}"));
            }
        } else if !top.is_empty() && !sub.is_empty() {
            merged_header.push(format!("{top} {sub}"));
        } else if !top.is_empty() {
            merged_header.push(top.to_owned());
        } else {
            merged_header.push(sub.to_owned());
        }
    }
    merged_header
}

fn has_stacked_header_structure(
    r0: &[String],
    r1: &[String],
    merges: &[(usize, usize, usize)],
) -> (bool, bool) {
    let has_row0_merges = merges.iter().any(|&(mr, _, _)| mr == 0);
    let has_row0_gaps = r0
        .iter()
        .zip(r1.iter())
        .any(|(c0, c1)| c0.trim().is_empty() && !c1.trim().is_empty());
    let has_unit_qualifiers = r1.iter().any(|c1| {
        let t = c1.trim();
        !t.is_empty() && t.starts_with('(') && t.ends_with(')')
    });
    (has_row0_merges, has_row0_gaps || has_unit_qualifiers)
}

fn flatten_stacked_headers_with_types(
    rows: &[Vec<String>],
    merges: &[(usize, usize, usize)],
    body_types: Option<&[ColumnType]>,
    r0_types: Option<&[ColumnType]>,
    r1_types: Option<&[ColumnType]>,
) -> (Vec<Vec<String>>, bool) {
    if rows.len() < 3 || rows[0].len() < 2 {
        return (rows.to_vec(), false);
    }

    let r0 = &rows[0];
    let r1 = &rows[1];
    let body = &rows[2..];
    let num_cols = r0.len();

    let owned_body_types;
    let eff_body_types = match body_types {
        Some(bt) => bt,
        None => {
            owned_body_types = infer_column_types(body, num_cols);
            &owned_body_types
        }
    };

    if row_has_data_values(r0, eff_body_types, r0_types)
        || row_has_data_values(r1, eff_body_types, r1_types)
    {
        return (rows.to_vec(), false);
    }

    let n0: Vec<String> = r0.iter().map(|c| normalize_header_text(c)).collect();
    let n1: Vec<String> = r1.iter().map(|c| normalize_header_text(c)).collect();
    if headers_match(&n0, &n1, 0.85, 0.65) {
        return (rows.to_vec(), false);
    }

    let (has_row0_merges, has_gaps_or_units) = has_stacked_header_structure(r0, r1, merges);
    if !has_row0_merges {
        if !has_gaps_or_units {
            return (rows.to_vec(), false);
        }
        if !eff_body_types.iter().any(|t| {
            matches!(
                t,
                ColumnType::Numeric | ColumnType::Currency | ColumnType::Date
            )
        }) {
            return (rows.to_vec(), false);
        }
    }

    let merged_header = combine_two_header_rows(r0, r1, merges);
    let mut out = Vec::with_capacity(body.len() + 1);
    out.push(merged_header);
    out.extend_from_slice(body);
    (out, true)
}

/// Combine a 2-row stacked or spanning header into a single header row when detected.
pub fn flatten_stacked_headers(
    rows: &[Vec<String>],
    merges: &[(usize, usize, usize)],
) -> (Vec<Vec<String>>, bool) {
    flatten_stacked_headers_with_types(rows, merges, None, None, None)
}

/// Detailed heuristic header classification result for Row 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeaderAssessment {
    pub is_header: bool,
    pub score: i32,
    pub contrast_cols: usize,
    pub keyword_hits: usize,
}

fn is_cased_char(c: char) -> bool {
    c.is_lowercase()
        || c.is_uppercase()
        || c.to_lowercase().ne(std::iter::once(c))
        || c.to_uppercase().ne(std::iter::once(c))
}

fn is_upper_or_title(s: &str) -> bool {
    let mut is_upper = true;
    let mut is_title = true;
    let mut has_cased = false;
    let mut prev_cased = false;

    for c in s.chars() {
        let cased = is_cased_char(c);
        if cased {
            has_cased = true;
            if c.is_lowercase() {
                is_upper = false;
                if !prev_cased {
                    is_title = false;
                }
            } else {
                // Uppercase or titlecase character
                if prev_cased {
                    is_title = false;
                }
            }
            prev_cased = true;
        } else {
            prev_cased = false;
        }
    }

    has_cased && (is_upper || is_title)
}

fn score_header_with_types(
    rows: &[Vec<String>],
    body_types: Option<&[ColumnType]>,
    first_types: Option<&[ColumnType]>,
) -> HeaderAssessment {
    if rows.len() < 2 {
        return HeaderAssessment {
            is_header: false,
            score: 0,
            contrast_cols: 0,
            keyword_hits: 0,
        };
    }

    let first_row = &rows[0];
    let body_rows = &rows[1..];
    let num_cols = first_row.len();
    let non_empty_first: Vec<&str> = first_row
        .iter()
        .map(|c| c.trim())
        .filter(|c| !c.is_empty())
        .collect();
    if non_empty_first.is_empty() {
        return HeaderAssessment {
            is_header: false,
            score: 0,
            contrast_cols: 0,
            keyword_hits: 0,
        };
    }

    let owned_body_types;
    let eff_body_types = match body_types {
        Some(bt) => bt,
        None => {
            owned_body_types = infer_column_types(body_rows, num_cols);
            &owned_body_types
        }
    };
    let owned_first_types;
    let eff_first_types = match first_types {
        Some(ft) => ft,
        None => {
            owned_first_types = first_row
                .iter()
                .map(|c| classify_cell(c))
                .collect::<Vec<_>>();
            &owned_first_types
        }
    };

    let mut data_like_in_first = 0usize;
    let mut contrast_cols = 0usize;
    for ((cell, &ftype), &btype) in first_row
        .iter()
        .zip(eff_first_types.iter())
        .zip(eff_body_types.iter())
    {
        match ftype {
            ColumnType::Empty => continue,
            ColumnType::Date | ColumnType::Currency => data_like_in_first += 1,
            ColumnType::Numeric => {
                if is_year_label(cell)
                    && matches!(
                        btype,
                        ColumnType::Currency | ColumnType::Numeric | ColumnType::Mixed
                    )
                {
                    contrast_cols += 1;
                } else {
                    data_like_in_first += 1;
                }
            }
            ColumnType::Text
                if matches!(
                    btype,
                    ColumnType::Numeric | ColumnType::Currency | ColumnType::Date
                ) =>
            {
                contrast_cols += 1;
            }
            _ => {}
        }
    }

    if data_like_in_first > 0 {
        return HeaderAssessment {
            is_header: false,
            score: -10,
            contrast_cols,
            keyword_hits: 0,
        };
    }

    let mut score = 0i32;
    if contrast_cols >= 1 {
        score += 3;
    }
    if contrast_cols >= 2 || (contrast_cols as f64 / non_empty_first.len() as f64) >= 0.5 {
        score += 2;
    }

    let norm_non_empty: Vec<String> = non_empty_first
        .iter()
        .map(|c| normalize_header_text(c))
        .collect();
    let unique_count = norm_non_empty.iter().collect::<HashSet<_>>().len();
    let unique_ratio = unique_count as f64 / norm_non_empty.len().max(1) as f64;
    if unique_ratio >= 0.9 {
        score += 1;
    } else if unique_ratio < 0.6 {
        score -= 2;
    }

    let mut keyword_hits = 0usize;
    for norm_cell in &norm_non_empty {
        if norm_cell
            .split_whitespace()
            .any(|tok| HEADER_KEYWORDS.binary_search(&tok).is_ok())
        {
            keyword_hits += 1;
        }
    }
    if keyword_hits >= 1 {
        score += 2;
    }
    if keyword_hits >= 2 {
        score += 1;
    }

    let total_chars: usize = non_empty_first.iter().map(|c| c.chars().count()).sum();
    let avg_len = total_chars as f64 / non_empty_first.len() as f64;
    let has_sentence = non_empty_first
        .iter()
        .any(|c| c.ends_with('.') && c.split_whitespace().count() >= 5);
    if avg_len <= 32.0 && !has_sentence {
        score += 1;
    } else if has_sentence {
        score -= 2;
    }

    if contrast_cols == 0 {
        let first_titled = non_empty_first
            .iter()
            .filter(|c| is_upper_or_title(c))
            .count() as f64
            / non_empty_first.len() as f64;
        let body_non_empty: Vec<&str> = body_rows
            .iter()
            .flat_map(|row| row.iter())
            .map(|c| c.trim())
            .filter(|c| !c.is_empty())
            .collect();
        if !body_non_empty.is_empty() {
            let body_titled = body_non_empty
                .iter()
                .filter(|c| is_upper_or_title(c))
                .count() as f64
                / body_non_empty.len() as f64;
            if first_titled >= 0.8 && body_titled <= 0.4 {
                score += 1;
            }
        }
    }

    HeaderAssessment {
        is_header: score >= 3,
        score,
        contrast_cols,
        keyword_hits,
    }
}

/// Heuristically score whether Row 0 is a column header row vs. a data row.
pub fn score_header(rows: &[Vec<String>]) -> HeaderAssessment {
    score_header_with_types(rows, None, None)
}

/// Heuristically classify whether Row 0 is a column header row vs. a data row.
pub fn detect_header(rows: &[Vec<String>]) -> bool {
    score_header(rows).is_header
}

fn sorted_tokens_joined(s: &str) -> String {
    let mut tokens: Vec<&str> = s.split_whitespace().collect();
    if tokens.is_empty() {
        return String::new();
    }
    tokens.sort_unstable();
    tokens.join(" ")
}

fn token_sort_ratio(a: &str, b: &str) -> f64 {
    let sa = sorted_tokens_joined(a);
    let sb = sorted_tokens_joined(b);
    fuzz::ratio(sa.chars(), sb.chars())
}

fn fuzzy_col_score(col_a: &str, col_b: &str) -> f64 {
    if col_a.is_empty() && col_b.is_empty() {
        return 1.0;
    }
    if col_a.is_empty() || col_b.is_empty() {
        return 0.0;
    }
    if col_a == col_b {
        return 1.0;
    }
    let ratio = fuzz::ratio(col_a.chars(), col_b.chars());
    if ratio >= 1.0 {
        return 1.0;
    }
    ratio.max(token_sort_ratio(col_a, col_b))
}

fn headers_match_iter<'a, S1, I>(
    headers_a: &[S1],
    iter_b: I,
    mean_threshold: f64,
    min_col_threshold: f64,
) -> bool
where
    S1: AsRef<str>,
    I: ExactSizeIterator<Item = Cow<'a, str>>,
{
    let n = headers_a.len();
    if n != iter_b.len() || n == 0 || !headers_a.iter().any(|h| !h.as_ref().is_empty()) {
        return false;
    }

    let mut score_sum = 0.0_f64;
    let mut non_empty_pairs = 0usize;
    let min_total = mean_threshold * (n as f64) - 1e-12;
    for (idx, (col_a, col_b)) in headers_a.iter().zip(iter_b).enumerate() {
        let a = col_a.as_ref();
        let b = col_b.as_ref();
        if !a.is_empty() && !b.is_empty() {
            non_empty_pairs += 1;
        }
        let sc = fuzzy_col_score(a, b);
        if sc < min_col_threshold {
            return false;
        }
        score_sum += sc;
        if (score_sum + (n - idx - 1) as f64) < min_total {
            return false;
        }
    }

    non_empty_pairs > 0 && (score_sum / n as f64) >= mean_threshold
}

/// Fuzzy-compare two normalized header slices using `rapidfuzz` ratio and token-sort ratio.
pub fn headers_match<S1: AsRef<str>, S2: AsRef<str>>(
    headers_a: &[S1],
    headers_b: &[S2],
    mean_threshold: f64,
    min_col_threshold: f64,
) -> bool {
    headers_match_iter(
        headers_a,
        headers_b.iter().map(|s| Cow::Borrowed(s.as_ref())),
        mean_threshold,
        min_col_threshold,
    )
}

fn raw_row_matches_headers(
    norm_headers: &[String],
    raw_row: &[String],
    mean_threshold: f64,
    min_col_threshold: f64,
) -> bool {
    headers_match_iter(
        norm_headers,
        raw_row.iter().map(|s| Cow::Owned(normalize_header_text(s))),
        mean_threshold,
        min_col_threshold,
    )
}

fn mean_span_iou_f64<I>(spans: I, len: usize) -> f64
where
    I: Iterator<Item = ((f64, f64), (f64, f64))>,
{
    if len == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for ((a1, a2), (b1, b2)) in spans {
        let inter = (a2.min(b2) - a1.max(b1)).max(0.0);
        let union = a2.max(b2) - a1.min(b1);
        if union > 1e-6 {
            sum += inter / union;
        }
    }
    sum / len as f64
}

/// Mean 1D intersection-over-union between two slices of normalized column x-spans.
pub fn column_x_iou(spans_a: &[(f32, f32)], spans_b: &[(f32, f32)]) -> f64 {
    if spans_a.len() != spans_b.len() || spans_a.is_empty() {
        return 0.0;
    }
    mean_span_iou_f64(
        spans_a
            .iter()
            .zip(spans_b.iter())
            .map(|(&(a1, a2), &(b1, b2))| {
                (
                    (f64::from(a1), f64::from(a2)),
                    (f64::from(b1), f64::from(b2)),
                )
            }),
        spans_a.len(),
    )
}

/// Table-relative 1D column IoU for margin-shifted or duplex-scanned continuations.
pub fn relative_column_x_iou(spans_a: &[(f32, f32)], spans_b: &[(f32, f32)]) -> f64 {
    if spans_a.len() != spans_b.len() || spans_a.is_empty() {
        return 0.0;
    }
    let left_a = f64::from(spans_a[0].0);
    let right_a = f64::from(spans_a[spans_a.len() - 1].1);
    let left_b = f64::from(spans_b[0].0);
    let right_b = f64::from(spans_b[spans_b.len() - 1].1);
    let width_a = right_a - left_a;
    let width_b = right_b - left_b;
    if width_a <= 1e-6 || width_b <= 1e-6 {
        return 0.0;
    }
    if width_a.min(width_b) / width_a.max(width_b) < 0.85 {
        return 0.0;
    }
    mean_span_iou_f64(
        spans_a
            .iter()
            .zip(spans_b.iter())
            .map(|(&(a1, a2), &(b1, b2))| {
                (
                    (
                        (f64::from(a1) - left_a) / width_a,
                        (f64::from(a2) - left_a) / width_a,
                    ),
                    (
                        (f64::from(b1) - left_b) / width_b,
                        (f64::from(b2) - left_b) / width_b,
                    ),
                )
            }),
        spans_a.len(),
    )
}

fn f32_threshold_to_f64(value: f32) -> f64 {
    value
        .to_string()
        .parse::<f64>()
        .unwrap_or_else(|_| f64::from(value))
}

fn strip_repeated_interior_headers_with_confs(
    rows: &[Vec<String>],
    confs: Option<&[Vec<Option<f32>>]>,
    norm_headers: &[String],
    config: &ExtractionConfig,
) -> (Vec<Vec<String>>, Option<CellConfidenceGrid>, bool) {
    if !config.deduplicate_headers || norm_headers.is_empty() || rows.is_empty() {
        return (rows.to_vec(), confs.map(|c| c.to_vec()), false);
    }
    let mean_thr = f32_threshold_to_f64(config.header_similarity);
    let min_col_thr = f32_threshold_to_f64(config.min_column_similarity);
    let mut kept: Vec<Vec<String>> = Vec::with_capacity(rows.len());
    let mut kept_confs: Option<Vec<Vec<Option<f32>>>> = confs.map(|c| Vec::with_capacity(c.len()));
    let mut removed_any = false;

    for (idx, row) in rows.iter().enumerate() {
        if raw_row_matches_headers(norm_headers, row, mean_thr, min_col_thr) {
            removed_any = true;
            continue;
        }
        kept.push(row.clone());
        if let (Some(dst), Some(src)) = (&mut kept_confs, confs)
            && let Some(crow) = src.get(idx)
        {
            dst.push(crow.clone());
        }
    }

    (kept, kept_confs, removed_any)
}

fn extend_group_rows_and_confs(
    group: &mut TableGroup,
    new_rows: Vec<Vec<String>>,
    new_confs: Option<Vec<Vec<Option<f32>>>>,
) {
    let num_cols = group.schema.num_columns;
    let existing_len = group.rows.len();
    let new_rows_len = new_rows.len();
    group.rows.extend(new_rows);

    if group.cell_confidences.is_none() && new_confs.is_none() {
        return;
    }
    let dst_confs = group
        .cell_confidences
        .get_or_insert_with(|| vec![vec![None; num_cols]; existing_len]);
    match new_confs {
        None => {
            dst_confs.extend(std::iter::repeat_n(vec![None; num_cols], new_rows_len));
        }
        Some(confs) => {
            for mut crow in confs {
                crow.truncate(num_cols);
                if crow.len() < num_cols {
                    crow.resize(num_cols, None);
                }
                dst_confs.push(crow);
            }
        }
    }
}

fn column_types_compatible(group_types: &[ColumnType], candidate_types: &[ColumnType]) -> bool {
    if group_types.len() != candidate_types.len() || group_types.is_empty() {
        return false;
    }
    let mut compatible = 0usize;
    let mut compared = 0usize;
    for (&gtype, &ctype) in group_types.iter().zip(candidate_types.iter()) {
        if gtype == ColumnType::Empty || ctype == ColumnType::Empty {
            continue;
        }
        compared += 1;
        let num_curr_pair = matches!(
            (gtype, ctype),
            (ColumnType::Numeric, ColumnType::Currency)
                | (ColumnType::Currency, ColumnType::Numeric)
        );
        if gtype == ctype
            || gtype == ColumnType::Mixed
            || ctype == ColumnType::Mixed
            || num_curr_pair
        {
            compatible += 1;
        }
    }
    if compared == 0 {
        return true;
    }
    (compatible as f64 / compared as f64) >= 0.7
}

fn make_schema(
    rows: &[Vec<String>],
    x_spans: Option<Vec<(f32, f32)>>,
    has_header: bool,
    title: Option<String>,
    column_types: Option<Vec<ColumnType>>,
) -> TableSchema {
    let num_cols = rows[0].len();
    let (headers, normalized_headers, body) = if has_header {
        let raw_headers = rows[0].clone();
        let norm_headers = raw_headers
            .iter()
            .map(|h| normalize_header_text(h))
            .collect();
        (raw_headers, norm_headers, &rows[1..])
    } else {
        let raw_headers: Vec<String> = (0..num_cols).map(|i| format!("col_{}", i + 1)).collect();
        let norm_headers = raw_headers.clone();
        (raw_headers, norm_headers, rows)
    };

    let resolved_types = column_types.unwrap_or_else(|| {
        let target = if body.is_empty() { rows } else { body };
        infer_column_types(target, num_cols)
    });

    TableSchema {
        has_header,
        headers,
        normalized_headers,
        num_columns: num_cols,
        column_types: resolved_types,
        column_x_spans: x_spans,
        title,
    }
}

fn ascii_slug_token(header: &str) -> String {
    let mut out = String::new();
    let mut prev_underscore = false;
    for ch in header.chars() {
        let lc = ch.to_ascii_lowercase();
        if lc.is_ascii_lowercase() || lc.is_ascii_digit() {
            out.push(lc);
            prev_underscore = false;
        } else if !out.is_empty() && !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

/// Generate a unique filesystem-safe slug for a logical [`TableGroup`].
pub fn make_table_slug(
    group_id: usize,
    schema: &TableSchema,
    used_slugs: &mut HashSet<String>,
) -> String {
    let prefix = format!("table_{group_id:02}");
    let suffix = if schema.has_header {
        let mut parts: Vec<String> = Vec::new();
        for header in &schema.headers {
            let token = ascii_slug_token(header);
            if !token.is_empty() {
                parts.push(token.chars().take(18).collect());
            }
            if parts.len() >= 3 {
                break;
            }
        }
        if parts.is_empty() {
            format!("{}cols", schema.num_columns)
        } else {
            parts.join("_")
        }
    } else {
        format!("{}cols", schema.num_columns)
    };

    let raw_candidate = format!("{prefix}_{suffix}");
    let candidate: String = raw_candidate
        .chars()
        .take(56)
        .collect::<String>()
        .trim_end_matches('_')
        .to_owned();

    if used_slugs.insert(candidate.clone()) {
        return candidate;
    }

    let mut counter = 2usize;
    loop {
        let unique = format!("{candidate}_{counter}");
        if used_slugs.insert(unique.clone()) {
            return unique;
        }
        counter += 1;
    }
}

fn find_matching_header_group(
    groups: &[TableGroup],
    candidate_norm_headers: &[String],
    config: &ExtractionConfig,
) -> Option<usize> {
    let mean_thr = f32_threshold_to_f64(config.header_similarity);
    let min_col_thr = f32_threshold_to_f64(config.min_column_similarity);
    groups.iter().position(|group| {
        group.schema.has_header
            && headers_match(
                &group.schema.normalized_headers,
                candidate_norm_headers,
                mean_thr,
                min_col_thr,
            )
    })
}

fn find_continuation_group(
    groups: &[TableGroup],
    page_number: usize,
    rows: &[Vec<String>],
    x_spans: Option<&[(f32, f32)]>,
    config: &ExtractionConfig,
    require_geometry: bool,
    candidate_types: &[ColumnType],
) -> Option<usize> {
    let num_cols = rows[0].len();
    let mut best_group_idx: Option<usize> = None;
    let mut best_score = -1.0_f64;
    let cont_iou = f32_threshold_to_f64(config.continuation_x_iou);
    let min_iou = if require_geometry {
        cont_iou.max(0.75)
    } else {
        cont_iou
    };

    for (idx, group) in groups.iter().enumerate().rev() {
        if group.schema.num_columns != num_cols {
            continue;
        }
        let Some(last_source) = group.sources.last() else {
            continue;
        };
        let last_page = last_source.page_number;
        if page_number < last_page || (page_number - last_page) > 1 {
            continue;
        }
        if !column_types_compatible(&group.schema.column_types, candidate_types) {
            continue;
        }

        let score = if let (Some(g_spans), Some(c_spans)) =
            (group.schema.column_x_spans.as_deref(), x_spans)
        {
            let iou = column_x_iou(g_spans, c_spans);
            if iou >= min_iou {
                iou
            } else {
                let rel_iou = relative_column_x_iou(g_spans, c_spans);
                if rel_iou >= min_iou.max(0.80) {
                    // Discount margin-shifted match so exact page-space matches win ties.
                    rel_iou * 0.9
                } else {
                    continue;
                }
            }
        } else {
            if require_geometry {
                continue;
            }
            if page_number == last_page + 1 {
                0.75
            } else {
                0.7
            }
        };

        if score > best_score {
            best_score = score;
            best_group_idx = Some(idx);
        }
    }

    best_group_idx
}

fn match_repeated_header_group(
    groups: &[TableGroup],
    rows: &[Vec<String>],
    merges: &[(usize, usize, usize)],
    config: &ExtractionConfig,
    skip_stacked: bool,
) -> Option<(usize, usize)> {
    // 1. Direct single-row header match on Row 0.
    let first_row_norm: Vec<String> = rows[0].iter().map(|c| normalize_header_text(c)).collect();
    if let Some(idx) = find_matching_header_group(groups, &first_row_norm, config) {
        return Some((idx, 1));
    }

    if rows.len() >= 2 {
        // 2. Repeated 2-row stacked/spanning header on a subsequent page.
        if !skip_stacked {
            let (has_row0_merges, has_gaps_or_units) =
                has_stacked_header_structure(&rows[0], &rows[1], merges);
            if has_row0_merges || has_gaps_or_units {
                let combined = combine_two_header_rows(&rows[0], &rows[1], merges);
                let combined_norm: Vec<String> =
                    combined.iter().map(|c| normalize_header_text(c)).collect();
                if let Some(idx) = find_matching_header_group(groups, &combined_norm, config) {
                    return Some((idx, 2));
                }
            }
        }

        // 3. Orphan repeated title banner + repeated header row (len == 2).
        if rows[0].len() >= 2 {
            let row0_non_empty = rows[0].iter().filter(|c| !c.trim().is_empty()).count();
            if row0_non_empty == 1 {
                let row1_norm: Vec<String> =
                    rows[1].iter().map(|c| normalize_header_text(c)).collect();
                if let Some(idx) = find_matching_header_group(groups, &row1_norm, config) {
                    return Some((idx, 2));
                }
            }
        }
    }

    None
}

fn build_stacked_confs(
    confs: Option<&[Vec<Option<f32>>]>,
    stacked_header: bool,
    num_cols: usize,
) -> Option<CellConfidenceGrid> {
    confs.map(|sc| {
        if stacked_header && sc.len() >= 2 {
            let mut out = Vec::with_capacity(sc.len() - 1);
            out.push(vec![None; num_cols]);
            out.extend_from_slice(&sc[2..]);
            out
        } else {
            sc.to_vec()
        }
    })
}

/// Online page-ordered table grouper for `MergeMode::Schema` and `MergeMode::None`.
#[derive(Debug, Clone)]
pub struct IncrementalTableGrouper {
    config: ExtractionConfig,
    groups: Vec<TableGroup>,
    used_slugs: HashSet<String>,
    table_to_group: TableGroupMap,
}

impl IncrementalTableGrouper {
    /// Create a fresh grouper configured by `config`.
    pub fn new(config: &ExtractionConfig) -> Self {
        Self {
            config: config.clone(),
            groups: Vec::new(),
            used_slugs: HashSet::new(),
            table_to_group: BTreeMap::new(),
        }
    }

    /// Logical [`TableGroup`]s accumulated so far in creation order.
    pub fn groups(&self) -> &[TableGroup] {
        &self.groups
    }

    /// Look up a group by its 1-based `group_id`.
    pub fn group(&self, group_id: usize) -> Option<&TableGroup> {
        group_id
            .checked_sub(1)
            .and_then(|idx| self.groups.get(idx))
            .filter(|g| g.group_id == group_id)
    }

    /// Mapping from `(page_number, image_index, table_index_on_page)` to `group_id`.
    pub fn table_to_group(&self) -> &TableGroupMap {
        &self.table_to_group
    }

    /// Consume the grouper and return `(groups, table_to_group)`.
    pub fn into_parts(self) -> (Vec<TableGroup>, TableGroupMap) {
        (self.groups, self.table_to_group)
    }

    /// Classify and assign one extracted table, returning its 1-based `group_id` if non-empty.
    pub fn add_table(&mut self, table: &ExtractedTable) -> Option<usize> {
        let (raw_rows, x_spans, raw_merges, raw_confs) = normalize_table_grid_with_confs(table);
        if raw_rows.is_empty() {
            return None;
        }

        let (stripped_rows, stripped_merges, table_title) =
            strip_title_banner_rows(&raw_rows, &raw_merges, table.title.as_deref());
        let banner_drop = raw_rows.len() - stripped_rows.len();
        let banner_stripped = banner_drop > 0;
        let stripped_confs = raw_confs.as_deref().map(|c| &c[banner_drop..]);
        let num_cols = stripped_rows[0].len();

        let (rows, stacked_header, body_counts, body_types_for_score, first_row_types) =
            if stripped_rows.len() >= 3 && num_cols >= 2 {
                let mut tail_counts = count_column_types(&stripped_rows[2..], num_cols);
                let tail_types = counts_to_column_types(&tail_counts);
                let r0_types: Vec<ColumnType> =
                    stripped_rows[0].iter().map(|c| classify_cell(c)).collect();
                let r1_types: Vec<ColumnType> =
                    stripped_rows[1].iter().map(|c| classify_cell(c)).collect();
                let (flat_rows, is_stacked) = flatten_stacked_headers_with_types(
                    &stripped_rows,
                    &stripped_merges,
                    Some(&tail_types),
                    Some(&r0_types),
                    Some(&r1_types),
                );
                if is_stacked {
                    (flat_rows, true, tail_counts, tail_types, None)
                } else {
                    add_row_to_column_counts(&mut tail_counts, &stripped_rows[1], Some(&r1_types));
                    let body_types = counts_to_column_types(&tail_counts);
                    (flat_rows, false, tail_counts, body_types, Some(r0_types))
                }
            } else {
                let (flat_rows, is_stacked) =
                    flatten_stacked_headers(&stripped_rows, &stripped_merges);
                if flat_rows.len() >= 2 {
                    let counts = count_column_types(&flat_rows[1..], num_cols);
                    let body_types = counts_to_column_types(&counts);
                    let r0_types: Vec<ColumnType> =
                        flat_rows[0].iter().map(|c| classify_cell(c)).collect();
                    (flat_rows, is_stacked, counts, body_types, Some(r0_types))
                } else {
                    let counts = count_column_types(&flat_rows, num_cols);
                    let body_types = counts_to_column_types(&counts);
                    (flat_rows, is_stacked, counts, body_types, None)
                }
            };

        let row_confs = build_stacked_confs(stripped_confs, stacked_header, num_cols);

        let key = (
            table.page_number,
            table.image_index,
            table.table_index_on_page,
        );
        let assessment = score_header_with_types(
            &rows,
            (rows.len() >= 2).then_some(body_types_for_score.as_slice()),
            first_row_types.as_deref(),
        );
        let has_header = stacked_header || assessment.is_header;
        let mut all_rows_types: Option<Vec<ColumnType>> = None;

        if self.config.merge == MergeMode::Schema {
            let repeated_merges: &[(usize, usize, usize)] = if stacked_header {
                &[]
            } else {
                &stripped_merges
            };
            if let Some((group_idx, header_row_count)) = match_repeated_header_group(
                &self.groups,
                &rows,
                repeated_merges,
                &self.config,
                stacked_header,
            ) {
                let (data_rows, data_confs, header_dedup) = if self.config.deduplicate_headers {
                    let (kept, kept_confs, _) = strip_repeated_interior_headers_with_confs(
                        &rows[header_row_count..],
                        row_confs.as_deref().map(|c| &c[header_row_count..]),
                        &self.groups[group_idx].schema.normalized_headers,
                        &self.config,
                    );
                    (kept, kept_confs, true)
                } else {
                    (rows, row_confs, false)
                };

                let row_count = data_rows.len();
                let target_group = &mut self.groups[group_idx];
                extend_group_rows_and_confs(target_group, data_rows, data_confs);
                target_group.sources.push(TableSourceRef {
                    page_number: table.page_number,
                    image_index: table.image_index,
                    table_index_on_page: table.table_index_on_page,
                    bbox: table.bbox,
                    row_count,
                    header_deduplicated: header_dedup,
                    matched_as: MatchReason::HeaderMatch,
                });
                let gid = target_group.group_id;
                self.table_to_group.insert(key, gid);
                return Some(gid);
            }

            let borderline_all_text = !stacked_header
                && assessment.contrast_cols == 0
                && assessment.keyword_hits <= 1
                && assessment.score <= 4;
            if !has_header || borderline_all_text {
                let cand_types = if rows.len() >= 2 {
                    let mut all_counts = body_counts.clone();
                    add_row_to_column_counts(&mut all_counts, &rows[0], first_row_types.as_deref());
                    counts_to_column_types(&all_counts)
                } else {
                    body_types_for_score.clone()
                };
                if let Some(group_idx) = find_continuation_group(
                    &self.groups,
                    table.page_number,
                    &rows,
                    x_spans.as_deref(),
                    &self.config,
                    has_header,
                    &cand_types,
                ) {
                    let use_raw_for_cont = banner_stripped && !stacked_header;
                    let (mut cont_rows, mut cont_confs) = if use_raw_for_cont {
                        (raw_rows, raw_confs)
                    } else {
                        (rows, row_confs)
                    };
                    let mut interior_dedup = false;
                    if self.groups[group_idx].schema.has_header {
                        let (kept, kept_confs, deduped) =
                            strip_repeated_interior_headers_with_confs(
                                &cont_rows,
                                cont_confs.as_deref(),
                                &self.groups[group_idx].schema.normalized_headers,
                                &self.config,
                            );
                        cont_rows = kept;
                        cont_confs = kept_confs;
                        interior_dedup = deduped;
                    }
                    let row_count = cont_rows.len();
                    let target_group = &mut self.groups[group_idx];
                    extend_group_rows_and_confs(target_group, cont_rows, cont_confs);
                    target_group.sources.push(TableSourceRef {
                        page_number: table.page_number,
                        image_index: table.image_index,
                        table_index_on_page: table.table_index_on_page,
                        bbox: table.bbox,
                        row_count,
                        header_deduplicated: interior_dedup,
                        matched_as: MatchReason::Continuation,
                    });
                    let gid = target_group.group_id;
                    self.table_to_group.insert(key, gid);
                    return Some(gid);
                }
                all_rows_types = Some(cand_types);
            }
        }

        let group_id = self.groups.len() + 1;
        let schema_col_types = if has_header {
            body_types_for_score
        } else if let Some(types) = all_rows_types {
            types
        } else if rows.len() >= 2 {
            let mut all_counts = body_counts;
            add_row_to_column_counts(&mut all_counts, &rows[0], first_row_types.as_deref());
            counts_to_column_types(&all_counts)
        } else {
            body_types_for_score
        };

        let schema = make_schema(
            &rows,
            x_spans,
            has_header,
            table_title,
            Some(schema_col_types),
        );
        let slug = make_table_slug(group_id, &schema, &mut self.used_slugs);
        let raw_body = if has_header { &rows[1..] } else { &rows[..] };
        let raw_body_confs = row_confs
            .as_deref()
            .map(|c| if has_header { &c[1..] } else { c });

        let (body_rows, body_confs, interior_dedup) = if has_header {
            strip_repeated_interior_headers_with_confs(
                raw_body,
                raw_body_confs,
                &schema.normalized_headers,
                &self.config,
            )
        } else {
            (raw_body.to_vec(), raw_body_confs.map(|c| c.to_vec()), false)
        };

        let row_count = body_rows.len();
        let group = TableGroup {
            group_id,
            slug,
            schema,
            rows: body_rows,
            sources: vec![TableSourceRef {
                page_number: table.page_number,
                image_index: table.image_index,
                table_index_on_page: table.table_index_on_page,
                bbox: table.bbox,
                row_count,
                header_deduplicated: interior_dedup,
                matched_as: MatchReason::Initial,
            }],
            cell_confidences: body_confs,
        };
        self.groups.push(group);
        self.table_to_group.insert(key, group_id);
        Some(group_id)
    }
}

struct NormalizedAllItem<'a> {
    table: &'a ExtractedTable,
    rows: Vec<Vec<String>>,
    confs: Option<Vec<Vec<Option<f32>>>>,
    x_spans: Option<Vec<(f32, f32)>>,
    stacked_header: bool,
    title: Option<String>,
}

fn group_all(
    ordered: &[&ExtractedTable],
    config: &ExtractionConfig,
) -> (Vec<TableGroup>, TableGroupMap) {
    let mut table_to_group: TableGroupMap = BTreeMap::new();
    let mut normalized_items: Vec<NormalizedAllItem<'_>> = Vec::new();

    for &table in ordered {
        let (rows, x_spans, merges, raw_confs) = normalize_table_grid_with_confs(table);
        if rows.is_empty() {
            continue;
        }
        let pre_len = rows.len();
        let (rows, merges, table_title) =
            strip_title_banner_rows(&rows, &merges, table.title.as_deref());
        let drop = pre_len - rows.len();
        let stripped_confs = raw_confs.as_deref().map(|c| &c[drop..]);
        let (rows, stacked_header) = flatten_stacked_headers(&rows, &merges);
        let confs = build_stacked_confs(stripped_confs, stacked_header, rows[0].len());
        normalized_items.push(NormalizedAllItem {
            table,
            rows,
            confs,
            x_spans,
            stacked_header,
            title: table_title,
        });
    }

    if normalized_items.is_empty() {
        return (Vec::new(), table_to_group);
    }

    let first = &normalized_items[0];
    let first_has_header = first.stacked_header || detect_header(&first.rows);
    let first_schema = make_schema(
        &first.rows,
        first.x_spans.clone(),
        first_has_header,
        first.title.clone(),
        None,
    );

    let max_cols = normalized_items
        .iter()
        .map(|item| item.rows[0].len())
        .max()
        .unwrap_or(0);
    let mut padded_headers = first_schema.headers.clone();
    for i in padded_headers.len()..max_cols {
        padded_headers.push(format!("col_{}", i + 1));
    }
    let normalized_headers: Vec<String> = padded_headers
        .iter()
        .map(|h| normalize_header_text(h))
        .collect();
    let mut padded_types = first_schema.column_types.clone();
    padded_types.resize(max_cols, ColumnType::Empty);

    let merged_schema = TableSchema {
        has_header: first_has_header,
        headers: padded_headers,
        normalized_headers,
        num_columns: max_cols,
        column_types: padded_types,
        column_x_spans: if max_cols == first_schema.num_columns {
            first_schema.column_x_spans.clone()
        } else {
            None
        },
        title: first_schema.title.clone(),
    };

    let mut used_slugs = HashSet::new();
    let slug = make_table_slug(1, &merged_schema, &mut used_slugs);
    let mut group = TableGroup::new(1, slug, merged_schema);
    let mean_thr = f32_threshold_to_f64(config.header_similarity);
    let min_col_thr = f32_threshold_to_f64(config.min_column_similarity);

    for (idx, item) in normalized_items.into_iter().enumerate() {
        let table = item.table;
        let key = (
            table.page_number,
            table.image_index,
            table.table_index_on_page,
        );
        let mut dedup = false;
        let (body, body_confs, reason) = if idx == 0 {
            let slice_start = usize::from(first_has_header);
            let raw_body = &item.rows[slice_start..];
            let raw_confs = item.confs.as_deref().map(|c| &c[slice_start..]);
            let (b, bc, d) = if first_has_header {
                strip_repeated_interior_headers_with_confs(
                    raw_body,
                    raw_confs,
                    &first_schema.normalized_headers,
                    config,
                )
            } else {
                (raw_body.to_vec(), raw_confs.map(|c| c.to_vec()), false)
            };
            dedup = d;
            (b, bc, MatchReason::Initial)
        } else {
            let first_norm: Vec<String> = item.rows[0]
                .iter()
                .map(|c| normalize_header_text(c))
                .collect();
            if first_has_header
                && headers_match(
                    &first_schema.normalized_headers,
                    &first_norm,
                    mean_thr,
                    min_col_thr,
                )
            {
                let (b, bc) = if config.deduplicate_headers {
                    dedup = true;
                    let (kept, kept_confs, _) = strip_repeated_interior_headers_with_confs(
                        &item.rows[1..],
                        item.confs.as_deref().map(|c| &c[1..]),
                        &first_schema.normalized_headers,
                        config,
                    );
                    (kept, kept_confs)
                } else {
                    (item.rows, item.confs)
                };
                (b, bc, MatchReason::HeaderMatch)
            } else {
                let (b, bc) = if first_has_header {
                    let (kept, kept_confs, d) = strip_repeated_interior_headers_with_confs(
                        &item.rows,
                        item.confs.as_deref(),
                        &first_schema.normalized_headers,
                        config,
                    );
                    dedup = d;
                    (kept, kept_confs)
                } else {
                    (item.rows, item.confs)
                };
                (b, bc, MatchReason::ForcedAll)
            }
        };

        let padded_body: Vec<Vec<String>> = body
            .into_iter()
            .map(|mut r| {
                r.resize(max_cols, String::new());
                r
            })
            .collect();
        let row_count = padded_body.len();
        extend_group_rows_and_confs(&mut group, padded_body, body_confs);
        group.sources.push(TableSourceRef {
            page_number: table.page_number,
            image_index: table.image_index,
            table_index_on_page: table.table_index_on_page,
            bbox: table.bbox,
            row_count,
            header_deduplicated: dedup,
            matched_as: reason,
        });
        table_to_group.insert(key, 1);
    }

    (vec![group], table_to_group)
}

/// Group extracted tables into logical [`TableGroup`]s according to `config.merge`.
pub fn group_tables(
    tables: &[ExtractedTable],
    config: &ExtractionConfig,
) -> (Vec<TableGroup>, TableGroupMap) {
    let mut ordered: Vec<&ExtractedTable> = tables.iter().collect();
    ordered.sort_by(|a, b| {
        let ya = a.bbox.map_or(a.table_index_on_page as f32, |bb| bb.y1);
        let yb = b.bbox.map_or(b.table_index_on_page as f32, |bb| bb.y1);
        a.page_number
            .cmp(&b.page_number)
            .then_with(|| a.image_index.cmp(&b.image_index))
            .then_with(|| ya.total_cmp(&yb))
            .then_with(|| a.table_index_on_page.cmp(&b.table_index_on_page))
    });

    if config.merge == MergeMode::All {
        return group_all(&ordered, config);
    }

    let mut grouper = IncrementalTableGrouper::new(config);
    for table in ordered {
        grouper.add_table(table);
    }
    grouper.into_parts()
}

#[cfg(test)]
mod tests {
    use super::{HEADER_KEYWORDS, column_types_compatible};
    use crate::models::ColumnType;

    #[test]
    fn header_keywords_are_strictly_sorted() {
        assert!(HEADER_KEYWORDS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn column_types_compatible_is_symmetric() {
        assert!(!column_types_compatible(
            &[ColumnType::Date, ColumnType::Date],
            &[ColumnType::Currency, ColumnType::Numeric],
        ));
        assert!(!column_types_compatible(
            &[ColumnType::Currency, ColumnType::Numeric],
            &[ColumnType::Date, ColumnType::Date],
        ));
        assert!(!column_types_compatible(
            &[ColumnType::Text, ColumnType::Text],
            &[ColumnType::Date, ColumnType::Currency],
        ));
        assert!(!column_types_compatible(
            &[ColumnType::Date, ColumnType::Currency],
            &[ColumnType::Text, ColumnType::Text],
        ));
        assert!(column_types_compatible(
            &[ColumnType::Numeric, ColumnType::Text],
            &[ColumnType::Currency, ColumnType::Text],
        ));
    }
}
