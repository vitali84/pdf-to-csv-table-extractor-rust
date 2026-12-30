//! RFC 4180 CSV, ZIP archive, JSON manifest export, European number normalization, and CWE-1236 formula sanitization.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

use csv::QuoteStyle;
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::error::{PdfToCsvError, Result};
use crate::models::{
    DeviceMode, ExtractionResult, FormulaGuardMode, NumberFormatMode, TableGroup,
    VALID_CSV_DELIMITERS, write_bytes_atomic,
};

const MAX_NORMALIZE_LEN: usize = 96;
/// Maximum UTF-8 byte length for sanitized export filename stems.
pub const MAX_EXPORT_STEM_BYTES: usize = 150;
/// Maximum UTF-8 byte length for sanitized table-group filename slugs.
pub const MAX_EXPORT_SLUG_BYTES: usize = 80;

const SINGLE_CURR_CHARS: &[char] = &['$', '€', '£', '¥', '₹', '₪', '₽', '₴', '₩', '₺'];

const LITERAL_CURR_CODES: &[&str] = &["ש\"ח", "ש״ח", "원", "円", "元"];

// Ordered so longer dotted variants (`rs.`, `руб.`) match before bare variants (`rs`, `руб`).
const CI_CURR_CODES: &[&str] = &[
    "usd", "eur", "gbp", "cad", "aud", "chf", "ils", "nis", "rub", "uah", "pln", "inr", "jpy",
    "krw", "brl", "sek", "nok", "dkk", "czk", "huf", "ron", "sar", "aed", "mxn", "sgd", "hkd",
    "nzd", "zar", "try", "twd", "thb", "idr", "myr", "php", "zł", "rs.", "rs", "руб.", "руб",
];

/// Options controlling CSV serialization and cell sanitization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CsvExportOptions {
    pub utf8_bom: bool,
    pub formula_guard: FormulaGuardMode,
    pub delimiter: char,
    pub normalize_numbers: NumberFormatMode,
}

impl Default for CsvExportOptions {
    fn default() -> Self {
        Self {
            utf8_bom: false,
            formula_guard: FormulaGuardMode::None,
            delimiter: ',',
            normalize_numbers: NumberFormatMode::None,
        }
    }
}

/// Options controlling multi-table directory and ZIP exports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResultExportOptions {
    pub utf8_bom: bool,
    pub formula_guard: FormulaGuardMode,
    pub delimiter: char,
    pub normalize_numbers: NumberFormatMode,
    pub include_manifest: bool,
    pub stem_override: Option<String>,
}

impl Default for ResultExportOptions {
    fn default() -> Self {
        Self {
            utf8_bom: false,
            formula_guard: FormulaGuardMode::None,
            delimiter: ',',
            normalize_numbers: NumberFormatMode::None,
            include_manifest: true,
            stem_override: None,
        }
    }
}

impl ResultExportOptions {
    /// Extract the CSV formatting options portion of these export options.
    pub fn csv_options(&self) -> CsvExportOptions {
        CsvExportOptions {
            utf8_bom: self.utf8_bom,
            formula_guard: self.formula_guard,
            delimiter: self.delimiter,
            normalize_numbers: self.normalize_numbers,
        }
    }
}

/// OCR quality metrics computed across all logical tables and raw page tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualitySummary {
    pub low_confidence_cells: usize,
    pub mean_ocr_confidence: Option<f64>,
    pub detected_grid_cells: Option<usize>,
    pub ocr_populated_cells: Option<usize>,
    pub ocr_fill_ratio: Option<f64>,
    pub dropped_empty_rows: usize,
    pub rotated_pages: BTreeMap<usize, i32>,
}

/// Row and table count reconciliation metrics across raw and grouped tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationSummary {
    pub raw_tables: usize,
    pub logical_tables: usize,
    pub raw_rows_total: usize,
    pub header_rows_extracted: usize,
    pub deduplicated_header_rows: usize,
    pub merged_data_rows: usize,
    pub dropped_empty_rows: usize,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// JSON-serializable extraction manifest written alongside exported CSV files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractionManifest {
    pub source_pdf: String,
    pub backend: String,
    pub resolved_device: DeviceMode,
    pub execution_provider: String,
    pub total_pages: usize,
    pub processed_pages: Vec<usize>,
    pub native_text_pages: usize,
    pub ocr_pages: usize,
    pub layout_pages: usize,
    #[serde(default)]
    pub ocr_invoked_pages: usize,
    #[serde(default)]
    pub ocr_token_count: usize,
    #[serde(default)]
    pub zero_table_fallback_pages: usize,
    #[serde(default)]
    pub borderless_prose_rejected: usize,
    pub raw_table_count: usize,
    pub logical_table_count: usize,
    pub reconciliation: ReconciliationSummary,
    pub quality: QualitySummary,
    pub tables: Vec<serde_json::Value>,
    pub warnings: Vec<String>,
    pub debug_images: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layout_label_counts: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detected_ocr_lang: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub ocr_lang_uncertain: bool,
    #[serde(skip_serializing_if = "BTreeMap::is_empty", default)]
    pub rotated_pages: BTreeMap<usize, i32>,
}

/// Output paths and manifest produced by [`export_result`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportResultReport {
    pub output_dir: PathBuf,
    pub csv_files: Vec<PathBuf>,
    pub manifest_path: Option<PathBuf>,
    pub manifest: ExtractionManifest,
}

fn is_inline_sp(ch: char) -> bool {
    matches!(ch, ' ' | '\u{00a0}' | '\u{202f}')
}

fn is_edge_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\r' | '\n' | '\u{00a0}' | '\u{202f}')
}

fn strip_one_inline_sp(s: &str) -> Option<&str> {
    s.chars()
        .next()
        .filter(|&ch| is_inline_sp(ch))
        .map(|ch| &s[ch.len_utf8()..])
}

fn strip_inline_sp_star(s: &str) -> (&str, &str) {
    let split_idx = s
        .char_indices()
        .find(|&(_, ch)| !is_inline_sp(ch))
        .map_or(s.len(), |(idx, _)| idx);
    (&s[..split_idx], &s[split_idx..])
}

fn all_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

pub(crate) fn round_to_4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn validate_csv_delimiter(delimiter: char) -> Result<()> {
    if VALID_CSV_DELIMITERS.contains(&delimiter) {
        Ok(())
    } else {
        Err(PdfToCsvError::InvalidConfig(format!(
            "Unsupported csv_delimiter: {delimiter:?}. Expected one of {VALID_CSV_DELIMITERS:?}."
        )))
    }
}

fn match_curr_char_prefix(s: &str) -> Option<usize> {
    s.chars()
        .next()
        .filter(|ch| SINGLE_CURR_CHARS.contains(ch))
        .map(char::len_utf8)
}

fn starts_with_ci_unicode(s: &str, lower_pat: &str) -> Option<usize> {
    let mut s_chars = s.char_indices();
    let mut p_chars = lower_pat.chars();
    let mut end_idx = 0usize;
    for p_ch in &mut p_chars {
        let (idx, s_ch) = s_chars.next()?;
        let mut lowered = s_ch.to_lowercase();
        if lowered.next() != Some(p_ch) || lowered.next().is_some() {
            return None;
        }
        end_idx = idx + s_ch.len_utf8();
    }
    Some(end_idx)
}

fn match_curr_code_prefix(s: &str) -> Option<usize> {
    for lit in LITERAL_CURR_CODES {
        if s.starts_with(lit) {
            return Some(lit.len());
        }
    }
    for code in CI_CURR_CODES {
        if let Some(len) = starts_with_ci_unicode(s, code) {
            return Some(len);
        }
    }
    None
}

fn match_any_curr_prefix(s: &str) -> Option<usize> {
    match_curr_char_prefix(s).or_else(|| match_curr_code_prefix(s))
}

fn is_grouped_int_part(int_part: &str, sep: impl Fn(char) -> bool) -> bool {
    let mut groups = int_part.split(sep);
    let Some(first) = groups.next() else {
        return false;
    };
    if !(1..=3).contains(&first.len()) || !all_ascii_digits(first) {
        return false;
    }
    let mut count = 0usize;
    for g in groups {
        if g.len() != 3 || !all_ascii_digits(g) {
            return false;
        }
        count += 1;
    }
    count >= 1
}

fn is_indian_int_part(int_part: &str) -> bool {
    let groups: Vec<&str> = int_part.split(',').collect();
    if groups.len() < 3 {
        return false;
    }
    (1..=2).contains(&groups[0].len())
        && all_ascii_digits(groups[0])
        && groups[1..groups.len() - 1]
            .iter()
            .all(|g| g.len() == 2 && all_ascii_digits(g))
        && groups
            .last()
            .is_some_and(|g| g.len() == 3 && all_ascii_digits(g))
}

fn parse_eur_prefix(s: &str) -> (&str, &str) {
    let mut idx = 0usize;
    if let Some(rest) = s[idx..].strip_prefix(['+', '-']) {
        let (sp, _) = strip_inline_sp_star(rest);
        idx += 1 + sp.len();
    }
    if let Some(len) = match_any_curr_prefix(&s[idx..]) {
        let (sp, _) = strip_inline_sp_star(&s[idx + len..]);
        idx += len + sp.len();
    }
    if let Some(rest) = s[idx..].strip_prefix(['+', '-']) {
        let (sp, _) = strip_inline_sp_star(rest);
        idx += 1 + sp.len();
    }
    (&s[..idx], &s[idx..])
}

fn parse_eur_suffix(mut s: &str) -> bool {
    let (_, after_sp) = strip_inline_sp_star(s);
    if let Some(rest) = after_sp.strip_prefix(['+', '-']) {
        s = rest;
    }
    let (_, after_sp) = strip_inline_sp_star(s);
    if let Some(rest) = after_sp.strip_prefix('%') {
        s = rest;
    } else if let Some(len) = match_any_curr_prefix(after_sp) {
        s = &after_sp[len..];
    }
    let (_, after_sp) = strip_inline_sp_star(s);
    if let Some(rest) = after_sp.strip_prefix(['+', '-']) {
        s = rest;
    }
    s.is_empty()
}

fn normalize_eur_core(core: &str) -> Option<String> {
    if let Some((int_part, frac_part)) = core.split_once(',') {
        if !all_ascii_digits(frac_part) {
            return None;
        }
        if is_grouped_int_part(int_part, |c| c == '.') {
            let mut out = String::with_capacity(core.len());
            for ch in int_part.chars() {
                if ch != '.' {
                    out.push(ch);
                }
            }
            out.push('.');
            out.push_str(frac_part);
            return Some(out);
        }
        if is_grouped_int_part(int_part, is_inline_sp) {
            let mut out = String::with_capacity(core.len());
            for ch in int_part.chars() {
                if !is_inline_sp(ch) {
                    out.push(ch);
                }
            }
            out.push('.');
            out.push_str(frac_part);
            return Some(out);
        }
        if all_ascii_digits(int_part) && (int_part == "0" || frac_part.len() != 3) {
            return Some(format!("{int_part}.{frac_part}"));
        }
        return None;
    }

    // `dot_int`: `[1-9][0-9]{0,2}(?:\.[0-9]{3}){2}`
    let groups: Vec<&str> = core.split('.').collect();
    if groups.len() == 3
        && (1..=3).contains(&groups[0].len())
        && all_ascii_digits(groups[0])
        && !groups[0].starts_with('0')
        && groups[1].len() == 3
        && all_ascii_digits(groups[1])
        && groups[2].len() == 3
        && all_ascii_digits(groups[2])
    {
        return Some(format!("{}{}{}", groups[0], groups[1], groups[2]));
    }
    None
}

/// Convert unambiguous European-formatted numeric cells to dot-decimal format.
///
/// Leaves dates (`05.12.2026`), IDs (`ES91-2100`, `FAC-2026.01`), IPv4 addresses,
/// US-formatted numbers (`1,234.56`), and ambiguous single-dot numbers (`1.234`) untouched.
pub fn normalize_european_number(value: &str) -> String {
    if value.is_empty()
        || value.chars().count() > MAX_NORMALIZE_LEN
        || (!value.contains(',') && !value.contains('.'))
    {
        return value.to_owned();
    }

    let lead_end = value
        .char_indices()
        .find(|&(_, ch)| !is_edge_ws(ch))
        .map_or(value.len(), |(idx, _)| idx);
    let lead_ws = &value[..lead_end];
    let after_lead = &value[lead_end..];

    let trail_start = after_lead
        .char_indices()
        .rev()
        .find(|&(_, ch)| !is_edge_ws(ch))
        .map_or(0, |(idx, ch)| idx + ch.len_utf8());
    let trail_ws = &after_lead[trail_start..];
    let inner = &after_lead[..trail_start];

    let (open_paren, after_open) = if let Some(rest) = inner.strip_prefix('(') {
        let (sp, _) = strip_inline_sp_star(rest);
        (&inner[..1 + sp.len()], &inner[1 + sp.len()..])
    } else {
        ("", inner)
    };

    let (body, close_paren) = if let Some(before_close) = after_open.strip_suffix(')') {
        let trimmed_end = before_close
            .char_indices()
            .rev()
            .find(|&(_, ch)| !is_inline_sp(ch))
            .map_or(0, |(idx, ch)| idx + ch.len_utf8());
        (&before_close[..trimmed_end], &after_open[trimmed_end..])
    } else {
        (after_open, "")
    };

    if open_paren.is_empty() != close_paren.is_empty() {
        return value.to_owned();
    }

    let (prefix, rest) = parse_eur_prefix(body);
    let Some(last_digit_idx) = rest
        .char_indices()
        .rev()
        .find(|&(_, ch)| ch.is_ascii_digit())
        .map(|(idx, _)| idx + 1)
    else {
        return value.to_owned();
    };

    let core_str = &rest[..last_digit_idx];
    let suffix = &rest[last_digit_idx..];

    if !parse_eur_suffix(suffix) {
        return value.to_owned();
    }
    let sign_count = prefix
        .bytes()
        .chain(suffix.bytes())
        .filter(|&b| b == b'+' || b == b'-')
        .count();
    if sign_count > 1 {
        return value.to_owned();
    }

    let Some(normalized_core) = normalize_eur_core(core_str) else {
        return value.to_owned();
    };

    format!("{lead_ws}{open_paren}{prefix}{normalized_core}{suffix}{close_paren}{trail_ws}")
}

fn is_signed_number_core(core: &str) -> bool {
    // 1. US grouped: `[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?`
    // 2. Indian grouped: `[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\.[0-9]+)?`
    {
        let (int_p, frac_ok) = match core.split_once('.') {
            Some((i, f)) => (i, all_ascii_digits(f)),
            None => (core, true),
        };
        if frac_ok && (is_grouped_int_part(int_p, |c| c == ',') || is_indian_int_part(int_p)) {
            return true;
        }
    }
    // 3. EU dot grouped: `[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?`
    {
        let (int_p, frac_ok) = match core.split_once(',') {
            Some((i, f)) => (i, all_ascii_digits(f)),
            None => (core, true),
        };
        if frac_ok && is_grouped_int_part(int_p, |c| c == '.') {
            return true;
        }
    }
    // 4. Swiss apostrophe grouped & 5. Space grouped
    {
        let (int_p, frac_ok) = match core.split_once(['.', ',']) {
            Some((i, f)) => (i, all_ascii_digits(f)),
            None => (core, true),
        };
        if frac_ok
            && (is_grouped_int_part(int_p, |c| c == '\'' || c == '’')
                || is_grouped_int_part(int_p, is_inline_sp))
        {
            return true;
        }
    }
    // 6. Plain or scientific: `[0-9]+(?:[.,][0-9]+)?(?:[eE][+-]?[0-9]+)?`
    let (mantissa, exp_ok) = match core.find(['e', 'E']) {
        Some(idx) => {
            let exp = &core[idx + 1..];
            let exp_digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
            (&core[..idx], all_ascii_digits(exp_digits))
        }
        None => (core, true),
    };
    if !exp_ok {
        return false;
    }
    match mantissa.split_once(['.', ',']) {
        Some((int_p, frac_p)) => all_ascii_digits(int_p) && all_ascii_digits(frac_p),
        None => all_ascii_digits(mantissa),
    }
}

fn is_signed_number_suffix(suffix: &str) -> bool {
    if suffix.is_empty() {
        return true;
    }
    let after_sp = strip_one_inline_sp(suffix).unwrap_or(suffix);
    if after_sp == "%" {
        return true;
    }
    match_any_curr_prefix(after_sp).is_some_and(|len| len == after_sp.len())
}

fn matches_signed_number(s: &str) -> bool {
    let Some(mut rest) = s.strip_prefix(['+', '-']) else {
        return false;
    };
    let after_opt_sp = strip_one_inline_sp(rest).unwrap_or(rest);
    if let Some(len) = match_curr_char_prefix(after_opt_sp) {
        let after_curr = &after_opt_sp[len..];
        rest = strip_one_inline_sp(after_curr).unwrap_or(after_curr);
    } else if let Some(len) = match_curr_code_prefix(after_opt_sp) {
        // Alpha/code prefixes require a separating space so Excel cell refs like `-EUR100` stay escaped.
        let Some(after_sep) = strip_one_inline_sp(&after_opt_sp[len..]) else {
            return false;
        };
        rest = after_sep;
    }

    let Some(core_end) = rest
        .char_indices()
        .rev()
        .find(|&(_, ch)| ch.is_ascii_digit())
        .map(|(idx, _)| idx + 1)
    else {
        return false;
    };

    is_signed_number_core(&rest[..core_end]) && is_signed_number_suffix(&rest[core_end..])
}

/// Neutralize spreadsheet formula triggers (CWE-1236) according to `formula_guard`.
pub fn sanitize_csv_cell(value: &str, formula_guard: FormulaGuardMode) -> String {
    if formula_guard == FormulaGuardMode::None || value.is_empty() {
        return value.to_owned();
    }
    let Some(first) = value.chars().next() else {
        return value.to_owned();
    };
    let is_formula_ws = |c: char| c.is_whitespace() || matches!(c, '\u{feff}' | '\x1c'..='\x1f');
    let first_is_trigger = matches!(first, '=' | '+' | '-' | '@' | '\t' | '\r');
    if !(first_is_trigger || is_formula_ws(first)) {
        return value.to_owned();
    }
    let starts_trigger = if first_is_trigger {
        true
    } else {
        value
            .trim_start_matches(is_formula_ws)
            .starts_with(['=', '+', '-', '@'])
    };
    if !starts_trigger {
        return value.to_owned();
    }
    if formula_guard == FormulaGuardMode::NonNumeric
        && matches!(first, '+' | '-' | ' ')
        && matches_signed_number(value.trim_start_matches(' '))
    {
        return value.to_owned();
    }
    format!("'{value}")
}

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = 0usize;
    for (idx, ch) in text.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    &text[..end]
}

fn sanitize_filename_component(raw: &str, fallback: &str, max_bytes: usize) -> String {
    let normalized_sep = raw.replace('\\', "/");
    let leaf = normalized_sep
        .split('/')
        .rfind(|seg| !seg.is_empty())
        .unwrap_or("");

    let mut collapsed = String::with_capacity(leaf.len());
    let mut prev_unsafe = false;
    for ch in leaf.chars() {
        if ch.is_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            collapsed.push(ch);
            prev_unsafe = false;
        } else if !prev_unsafe {
            collapsed.push('_');
            prev_unsafe = true;
        }
    }
    let trimmed = collapsed.trim_matches(['.', '_']);
    let bounded = truncate_utf8_bytes(trimmed, max_bytes).trim_matches(['.', '_']);
    if bounded.is_empty() || bounded == "." || bounded == ".." {
        fallback.to_owned()
    } else {
        bounded.to_owned()
    }
}

/// Compute a sanitized, traversal-safe, byte-bounded export filename stem for `source_pdf` or `stem_override`.
pub fn safe_export_stem(stem_override: Option<&str>, source_pdf: &Path) -> String {
    let raw: String = if let Some(override_str) = stem_override.filter(|s| !s.trim().is_empty()) {
        override_str.to_owned()
    } else if source_pdf.is_dir() {
        source_pdf
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .or_else(|| {
                source_pdf
                    .canonicalize()
                    .ok()
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            })
            .unwrap_or_default()
    } else {
        source_pdf
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };

    sanitize_filename_component(&raw, "output", MAX_EXPORT_STEM_BYTES)
}

/// Return a filesystem- and archive-safe, byte-bounded slug component for a [`TableGroup`].
pub fn safe_group_slug(slug: &str, group_id: usize) -> String {
    let fallback = format!("table_{group_id:02}");
    sanitize_filename_component(slug, &fallback, MAX_EXPORT_SLUG_BYTES)
}

/// Append `_{suffix}` to `base_stem` while keeping the result within [`MAX_EXPORT_STEM_BYTES`].
pub fn append_stem_suffix(base_stem: &str, suffix: usize) -> String {
    let tag = format!("_{suffix}");
    let budget = MAX_EXPORT_STEM_BYTES.saturating_sub(tag.len()).max(1);
    let prefix = truncate_utf8_bytes(base_stem, budget).trim_end_matches(['.', '_']);
    let prefix = if prefix.is_empty() { "output" } else { prefix };
    format!("{prefix}{tag}")
}

pub(crate) fn validate_archive_member_name(name: &str) -> Result<String> {
    let leaf_ok = Path::new(name)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == name);
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name == "."
        || name == ".."
        || !leaf_ok
    {
        return Err(PdfToCsvError::Security(format!(
            "Unsafe export filename: {name:?}"
        )));
    }
    Ok(name.to_owned())
}

fn unique_export_filename(
    stem: &str,
    safe_slug: &str,
    ext: &str,
    used: &mut HashSet<String>,
) -> Result<String> {
    let mut candidate = format!("{stem}_{safe_slug}{ext}");
    let mut suffix = 2usize;
    while used.contains(&candidate.to_lowercase()) {
        let tag = format!("_{suffix}");
        let budget = MAX_EXPORT_SLUG_BYTES.saturating_sub(tag.len()).max(1);
        let short_slug = truncate_utf8_bytes(safe_slug, budget).trim_end_matches(['.', '_']);
        let short_slug = if short_slug.is_empty() {
            "table"
        } else {
            short_slug
        };
        candidate = format!("{stem}_{short_slug}{tag}{ext}");
        suffix += 1;
    }
    used.insert(candidate.to_lowercase());
    validate_archive_member_name(&candidate)
}

pub(crate) fn ensure_within_directory(dest: &Path, root_dir: &Path) -> Result<PathBuf> {
    if let Ok(meta) = fs::symlink_metadata(dest)
        && meta.file_type().is_symlink()
    {
        return Err(PdfToCsvError::Security(format!(
            "Refusing to write to symlink path: {}",
            dest.display()
        )));
    }
    let resolved_root = fs::canonicalize(root_dir)?;
    let resolved_dest = if dest.exists() {
        fs::canonicalize(dest)?
    } else {
        let parent = dest.parent().ok_or_else(|| {
            PdfToCsvError::Security(format!(
                "Export path escapes target directory: {}",
                dest.display()
            ))
        })?;
        let fname = dest.file_name().ok_or_else(|| {
            PdfToCsvError::Security(format!(
                "Export path escapes target directory: {}",
                dest.display()
            ))
        })?;
        fs::canonicalize(parent)?.join(fname)
    };
    if !resolved_dest.starts_with(&resolved_root) || resolved_dest == resolved_root {
        return Err(PdfToCsvError::Security(format!(
            "Export path escapes target directory: {}",
            dest.display()
        )));
    }
    Ok(dest.to_path_buf())
}

fn guarded_csv_rows(group: &TableGroup, options: &CsvExportOptions) -> Vec<Vec<String>> {
    let mut rows = group.csv_rows();
    if options.normalize_numbers == NumberFormatMode::European {
        let start_idx = usize::from(group.schema.has_header && !rows.is_empty());
        for row in &mut rows[start_idx..] {
            for cell in row.iter_mut() {
                *cell = normalize_european_number(cell);
            }
        }
    }
    if options.formula_guard != FormulaGuardMode::None {
        for row in &mut rows {
            for cell in row.iter_mut() {
                *cell = sanitize_csv_cell(cell, options.formula_guard);
            }
        }
    }
    rows
}

/// Serialize a [`TableGroup`] to an RFC 4180 CSV string with LF line endings.
pub fn render_group_csv_text(group: &TableGroup, options: &CsvExportOptions) -> Result<String> {
    validate_csv_delimiter(options.delimiter)?;
    let rows = guarded_csv_rows(group, options);

    let mut writer = csv::WriterBuilder::new()
        .delimiter(options.delimiter as u8)
        .quote(b'"')
        .quote_style(QuoteStyle::Necessary)
        .terminator(csv::Terminator::Any(b'\n'))
        .flexible(true)
        .from_writer(Vec::new());

    for row in &rows {
        writer
            .write_record(row)
            .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
    }
    let raw_bytes = writer
        .into_inner()
        .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
    let body =
        String::from_utf8(raw_bytes).map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;

    if options.utf8_bom {
        let mut with_bom = String::with_capacity(3 + body.len());
        with_bom.push('\u{feff}');
        with_bom.push_str(&body);
        Ok(with_bom)
    } else {
        Ok(body)
    }
}

/// Atomically write a [`TableGroup`] to a UTF-8 CSV file with LF line endings.
pub fn write_group_csv(
    group: &TableGroup,
    path: &Path,
    options: &CsvExportOptions,
) -> Result<PathBuf> {
    let text = render_group_csv_text(group, options)?;
    write_bytes_atomic(path, text.as_bytes())
}

/// Compute OCR confidence quality metrics and row reconciliation counts for `result`.
pub fn compute_result_quality(
    result: &ExtractionResult,
) -> (QualitySummary, ReconciliationSummary) {
    let raw_rows_total: usize = result
        .raw_tables
        .iter()
        .map(|tbl| {
            tbl.rows
                .iter()
                .filter(|row| row.iter().any(|c| !c.trim().is_empty()))
                .count()
        })
        .sum();
    let merged_data_rows: usize = result.groups.iter().map(|g| g.rows.len()).sum();
    let header_rows_extracted = result.groups.iter().filter(|g| g.schema.has_header).count();
    let deduplicated_header_rows = result
        .groups
        .iter()
        .flat_map(|g| g.sources.iter())
        .filter(|src| src.header_deduplicated)
        .count();

    let mut ocr_confs = Vec::new();
    for group in &result.groups {
        if let Some(conf_grid) = &group.cell_confidences {
            for conf_row in conf_grid {
                for val in conf_row.iter().flatten() {
                    ocr_confs.push(f64::from(*val));
                }
            }
        }
    }

    let low_confidence_cells = ocr_confs.iter().filter(|&&c| c < 0.75).count();
    let mean_ocr_confidence = if ocr_confs.is_empty() {
        None
    } else {
        Some(round_to_4(
            ocr_confs.iter().sum::<f64>() / ocr_confs.len() as f64,
        ))
    };

    let mut geom_detected_cells = 0usize;
    let mut geom_populated_cells = 0usize;
    let mut dropped_empty_rows = 0usize;
    for tbl in &result.raw_tables {
        dropped_empty_rows += tbl.dropped_empty_rows;
        if let (Some(detected), Some(populated)) =
            (tbl.detected_grid_cells, tbl.ocr_populated_cells)
        {
            geom_detected_cells += detected;
            geom_populated_cells += populated;
        }
    }
    let ocr_fill_ratio = if geom_detected_cells > 0 {
        Some(round_to_4(
            geom_populated_cells as f64 / geom_detected_cells as f64,
        ))
    } else {
        None
    };

    let reconciliation = ReconciliationSummary {
        raw_tables: result.raw_tables.len(),
        logical_tables: result.groups.len(),
        raw_rows_total,
        header_rows_extracted,
        deduplicated_header_rows,
        merged_data_rows,
        dropped_empty_rows,
    };
    let quality = QualitySummary {
        low_confidence_cells,
        mean_ocr_confidence,
        detected_grid_cells: (geom_detected_cells > 0).then_some(geom_detected_cells),
        ocr_populated_cells: (geom_detected_cells > 0).then_some(geom_populated_cells),
        ocr_fill_ratio,
        dropped_empty_rows,
        rotated_pages: result.rotated_pages.clone(),
    };
    (quality, reconciliation)
}

/// Create a JSON-serializable extraction manifest for `result`.
pub fn build_manifest(
    result: &ExtractionResult,
    csv_filenames: Option<&BTreeMap<usize, String>>,
) -> ExtractionManifest {
    let (quality, reconciliation) = compute_result_quality(result);
    let tables = result
        .groups
        .iter()
        .map(|group| {
            let csv_file = csv_filenames
                .and_then(|map| map.get(&group.group_id))
                .map(String::as_str);
            group.to_dict(csv_file)
        })
        .collect();

    ExtractionManifest {
        source_pdf: result.source_pdf.to_string_lossy().into_owned(),
        backend: result.backend.clone(),
        resolved_device: result.resolved_device,
        execution_provider: result.execution_provider.clone(),
        total_pages: result.total_pages,
        processed_pages: result.processed_pages.clone(),
        native_text_pages: result.native_text_pages,
        ocr_pages: result.ocr_pages,
        layout_pages: result.layout_pages,
        ocr_invoked_pages: result.ocr_invoked_pages,
        ocr_token_count: result.ocr_token_count,
        zero_table_fallback_pages: result.zero_table_fallback_pages,
        borderless_prose_rejected: result.borderless_prose_rejected,
        raw_table_count: result.raw_tables.len(),
        logical_table_count: result.groups.len(),
        reconciliation,
        quality,
        tables,
        warnings: result.warnings.clone(),
        debug_images: result
            .debug_images
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        layout_label_counts: result.layout_label_counts.clone(),
        detected_ocr_lang: result.detected_ocr_lang.clone(),
        ocr_lang_uncertain: result.ocr_lang_uncertain,
        rotated_pages: result.rotated_pages.clone(),
    }
}

/// Export all logical table groups in `result` to CSVs and optional `manifest.json` atomically.
pub fn export_result(
    result: &ExtractionResult,
    output_dir: &Path,
    options: &ResultExportOptions,
) -> Result<ExportResultReport> {
    let csv_opts = options.csv_options();
    validate_csv_delimiter(csv_opts.delimiter)?;
    fs::create_dir_all(output_dir)?;

    let stem = safe_export_stem(options.stem_override.as_deref(), &result.source_pdf);
    let mut csv_files = Vec::with_capacity(result.groups.len());
    let mut csv_name_map = BTreeMap::new();
    let mut used_filenames: HashSet<String> = HashSet::new();

    for group in &result.groups {
        let safe_slug = safe_group_slug(&group.slug, group.group_id);
        let filename = unique_export_filename(&stem, &safe_slug, ".csv", &mut used_filenames)?;
        let dest = ensure_within_directory(&output_dir.join(&filename), output_dir)?;
        write_group_csv(group, &dest, &csv_opts)?;
        csv_files.push(dest);
        csv_name_map.insert(group.group_id, filename);
    }

    let manifest = build_manifest(result, Some(&csv_name_map));
    let manifest_path = if options.include_manifest {
        let manifest_filename = validate_archive_member_name(&format!("{stem}_manifest.json"))?;
        let path = ensure_within_directory(&output_dir.join(&manifest_filename), output_dir)?;
        let json_text = serde_json::to_string_pretty(&manifest)
            .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
        write_bytes_atomic(&path, json_text.as_bytes())?;
        Some(path)
    } else {
        None
    };

    Ok(ExportResultReport {
        output_dir: output_dir.to_path_buf(),
        csv_files,
        manifest_path,
        manifest,
    })
}

/// Create an in-memory ZIP archive containing all CSVs and optional `manifest.json`.
pub fn export_result_zip_bytes(
    result: &ExtractionResult,
    options: &ResultExportOptions,
) -> Result<Vec<u8>> {
    let csv_opts = options.csv_options();
    validate_csv_delimiter(csv_opts.delimiter)?;
    let stem = safe_export_stem(options.stem_override.as_deref(), &result.source_pdf);
    let mut csv_name_map = BTreeMap::new();
    let mut used_filenames: HashSet<String> = HashSet::new();

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut cursor);
        let file_opts =
            SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        for group in &result.groups {
            let safe_slug = safe_group_slug(&group.slug, group.group_id);
            let filename = unique_export_filename(&stem, &safe_slug, ".csv", &mut used_filenames)?;
            csv_name_map.insert(group.group_id, filename.clone());
            let csv_text = render_group_csv_text(group, &csv_opts)?;
            writer
                .start_file(&filename, file_opts)
                .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
            writer.write_all(csv_text.as_bytes())?;
        }

        if options.include_manifest {
            let manifest = build_manifest(result, Some(&csv_name_map));
            let manifest_member = validate_archive_member_name(&format!("{stem}_manifest.json"))?;
            let json_text = serde_json::to_string_pretty(&manifest)
                .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
            writer
                .start_file(&manifest_member, file_opts)
                .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
            writer.write_all(json_text.as_bytes())?;
        }

        writer
            .finish()
            .map_err(|err| PdfToCsvError::Runtime(err.to_string()))?;
    }

    Ok(cursor.into_inner())
}

/// Atomically write a ZIP archive containing all CSVs and optional `manifest.json` to disk.
pub fn export_result_zip(
    result: &ExtractionResult,
    zip_path: &Path,
    options: &ResultExportOptions,
) -> Result<PathBuf> {
    if let Ok(meta) = fs::symlink_metadata(zip_path)
        && meta.file_type().is_symlink()
    {
        return Err(PdfToCsvError::Security(format!(
            "Refusing to write to symlink path: {}",
            zip_path.display()
        )));
    }
    let bytes = export_result_zip_bytes(result, options)?;
    write_bytes_atomic(zip_path, &bytes)
}
