use std::collections::HashMap;
use std::path::Path;

use unicode_script::{Script, UnicodeScript};

use super::catalog::{external_builtin_model, rapidocr_route_for_lang};
use super::{
    get_language_registry, get_languages_dir, is_rtl_language_in_dir, parse_language_spec,
};

/// Fast mobile non-v6 script models ordered before heavyweight Hebrew `SVTRv2` INT8.
pub const AUTO_PROBE_CORE_SCRIPTS: [&str; 7] = ["cyrillic", "ar", "ko", "hi", "th", "el", "he"];

/// Secondary non-v6 probe scripts checked only if core scripts do not short-circuit.
pub const AUTO_PROBE_EXTRA_SCRIPTS: [&str; 3] = ["ta", "te", "ka"];

const DEFAULT_MIN_DETECT_CHARS: usize = 4;

/// Return `true` when automatic script detection (`--lang auto`) was requested.
pub fn is_auto_language(spec: &str) -> bool {
    spec.trim().eq_ignore_ascii_case("auto")
}

fn classify_script_char(ch: char) -> Option<&'static str> {
    match ch.script() {
        Script::Cyrillic => Some("cyrillic"),
        Script::Arabic => Some("ar"),
        Script::Hebrew => Some("he"),
        Script::Hangul => Some("ko"),
        Script::Devanagari => Some("hi"),
        Script::Thai => Some("th"),
        Script::Greek => Some("el"),
        Script::Tamil => Some("ta"),
        Script::Telugu => Some("te"),
        Script::Kannada => Some("ka"),
        Script::Hiragana | Script::Katakana => Some("ja"),
        Script::Han => Some("zh"),
        Script::Latin if !ch.is_ascii() => Some("latin_ext"),
        _ => None,
    }
}

fn normalize_script_bucket(script_code: &str) -> Option<&'static str> {
    match script_code.trim().to_ascii_lowercase().as_str() {
        "cyrillic" | "ru" | "uk" | "bg" | "sr" | "be" | "eslav" => Some("cyrillic"),
        "ar" | "fa" | "ur" | "arabic" => Some("ar"),
        "he" | "heb" | "iw" | "hebrew" => Some("he"),
        "ko" | "kor" | "korean" => Some("ko"),
        "hi" | "mr" | "ne" | "devanagari" => Some("hi"),
        "th" | "thai" => Some("th"),
        "el" | "greek" => Some("el"),
        "ta" | "tamil" => Some("ta"),
        "te" | "telugu" => Some("te"),
        "ka" | "kannada" => Some("ka"),
        "ja" | "jp" | "japan" | "japanese" => Some("ja"),
        "zh" | "zh_tw" | "zh-tw" | "ch" | "chinese" => Some("zh"),
        "latin_ext" => Some("latin_ext"),
        _ => None,
    }
}

/// Count characters per Unicode script bucket across `text`.
pub fn count_script_chars(text: &str) -> HashMap<&'static str, usize> {
    let mut counts = HashMap::new();
    for ch in text.chars() {
        if let Some(bucket) = classify_script_char(ch) {
            *counts.entry(bucket).or_insert(0) += 1;
        }
    }
    counts
}

/// Count characters in `text` belonging to `script_code`'s Unicode script range(s).
pub fn count_script_chars_for(text: &str, script_code: &str) -> usize {
    let Some(target) = normalize_script_bucket(script_code) else {
        return 0;
    };
    text.chars()
        .filter(|&ch| classify_script_char(ch) == Some(target))
        .count()
}

/// Return the dominant non-PP-OCRv6 probe script in `text` (`min_chars = 4`), or `None`.
pub fn detect_non_v6_script_from_text(text: &str) -> Option<&'static str> {
    detect_non_v6_script_from_text_with_min(text, DEFAULT_MIN_DETECT_CHARS)
}

/// Return the dominant non-PP-OCRv6 probe script in `text` meeting `min_chars`, or `None`.
pub fn detect_non_v6_script_from_text_with_min(
    text: &str,
    min_chars: usize,
) -> Option<&'static str> {
    if text.is_empty() {
        return None;
    }
    let counts = count_script_chars(text);
    let mut best_code: Option<&'static str> = None;
    let mut best_count = 0usize;
    for code in AUTO_PROBE_CORE_SCRIPTS
        .iter()
        .chain(AUTO_PROBE_EXTRA_SCRIPTS.iter())
    {
        let cnt = counts.get(code).copied().unwrap_or(0);
        if cnt > best_count {
            best_count = cnt;
            best_code = Some(*code);
        }
    }
    if best_count >= min_chars {
        best_code
    } else {
        None
    }
}

/// Map a detected script family code into its default canonical ISO/pack language code.
pub fn canonical_detected_lang_code(code: &str) -> &'static str {
    match code.trim().to_ascii_lowercase().as_str() {
        "cyrillic" | "eslav" | "ru" => "ru",
        "uk" => "uk",
        "bg" => "bg",
        "sr" => "sr",
        "be" => "be",
        "ar" | "arabic" => "ar",
        "fa" => "fa",
        "ur" => "ur",
        "hi" | "devanagari" => "hi",
        "mr" => "mr",
        "ne" => "ne",
        "he" | "heb" | "iw" | "hebrew" => "he",
        "ko" | "kor" | "korean" => "ko",
        "th" | "thai" => "th",
        "el" | "greek" => "el",
        "ta" | "tamil" => "ta",
        "te" | "telugu" => "te",
        "ka" | "kannada" => "ka",
        "ja" | "jp" | "japan" | "japanese" => "ja",
        "zh" | "ch" | "chinese" => "zh",
        "zh_tw" | "zh-tw" => "zh_tw",
        _ => "en",
    }
}

/// Convert an auto-detected script family into a canonical ISO/pack language code using
/// optional user `hint` and recognized `sample_text`.
pub fn canonical_detected_lang_code_with_hint(
    winning_script: &str,
    hint: Option<&str>,
    sample_text: &str,
    lang_dir: Option<&Path>,
) -> String {
    let script = winning_script.trim().to_ascii_lowercase();
    let mut hint_code: Option<String> = None;
    if let Some(h) = hint
        && !h.trim().is_empty()
        && !is_auto_language(h)
        && let Ok(spec) = parse_language_spec(Some(h), lang_dir)
    {
        let non_en = spec.codes.iter().find(|c| c.as_str() != "en").cloned();
        hint_code = Some(non_en.unwrap_or_else(|| spec.primary().to_owned()));
    }

    if script == "cyrillic" {
        return match hint_code.as_deref() {
            Some(c @ ("ru" | "uk" | "bg" | "sr" | "be")) => c.to_owned(),
            _ => "ru".to_owned(),
        };
    }
    if script == "ar" {
        return match hint_code.as_deref() {
            Some(c @ ("ar" | "fa" | "ur")) => c.to_owned(),
            _ => "ar".to_owned(),
        };
    }
    if script == "hi" {
        return match hint_code.as_deref() {
            Some(c @ ("hi" | "mr" | "ne")) => c.to_owned(),
            _ => "hi".to_owned(),
        };
    }
    if matches!(
        script.as_str(),
        "he" | "ko" | "th" | "el" | "ta" | "te" | "ka"
    ) {
        return script;
    }

    // Default PP-OCRv6 winner (EN + 48 Latin + ZH + ZH_TW + JA).
    let counts = count_script_chars(sample_text);
    if counts.get("ja").copied().unwrap_or(0) >= 2 {
        return "ja".to_owned();
    }
    if counts.get("zh").copied().unwrap_or(0) >= 2 {
        if hint_code.as_deref() == Some("ja") {
            return "ja".to_owned();
        }
        return if hint_code.as_deref() == Some("zh_tw") {
            "zh_tw".to_owned()
        } else {
            "zh".to_owned()
        };
    }
    if let Some(hc) = hint_code
        && counts.get("latin_ext").copied().unwrap_or(0) >= 1
    {
        let reg = get_language_registry(lang_dir);
        if let Some(pack) = reg.packs.get(&hc)
            && pack
                .rapidocr_lang
                .as_deref()
                .is_some_and(|l| l.eq_ignore_ascii_case("EN") || l.eq_ignore_ascii_case("LATIN"))
        {
            return hc;
        }
    }
    "en".to_owned()
}

/// Map an optional user/locale language hint to a non-PP-OCRv6 auto-probe script key.
pub fn map_hint_to_probe_script(
    hint: Option<&str>,
    lang_dir: Option<&Path>,
) -> Option<&'static str> {
    let raw = hint?;
    if raw.trim().is_empty() || is_auto_language(raw) {
        return None;
    }
    let reg = get_language_registry(lang_dir);
    let spec = parse_language_spec(Some(raw), lang_dir).ok()?;
    for code in spec.codes {
        if let Some(&probe) = AUTO_PROBE_CORE_SCRIPTS
            .iter()
            .chain(AUTO_PROBE_EXTRA_SCRIPTS.iter())
            .find(|&&s| s == code)
        {
            return Some(probe);
        }
        let Some(pack) = reg.packs.get(&code) else {
            continue;
        };
        if pack.code == "he" {
            return Some("he");
        }
        let Some(rapid) = pack.rapidocr_lang.as_deref() else {
            continue;
        };
        let mapped = match rapid.to_ascii_uppercase().as_str() {
            "CYRILLIC" | "ESLAV" => Some("cyrillic"),
            "ARABIC" => Some("ar"),
            "KOREAN" => Some("ko"),
            "DEVANAGARI" => Some("hi"),
            "TH" => Some("th"),
            "EL" => Some("el"),
            "TA" => Some("ta"),
            "TE" => Some("te"),
            "KA" => Some("ka"),
            _ => None,
        };
        if mapped.is_some() {
            return mapped;
        }
    }
    None
}

pub(crate) fn is_script_model_installed(code: &str, lang_dir: Option<&Path>) -> bool {
    let reg = get_language_registry(lang_dir);
    let clean = code.trim().to_ascii_lowercase();
    let canonical = reg
        .aliases
        .get(&clean)
        .map(String::as_str)
        .unwrap_or(&clean);
    let Some(pack) = reg.packs.get(canonical) else {
        return false;
    };
    if let Some(model_path) = &pack.model_path {
        return model_path.is_file();
    }
    let rapid_dir = get_languages_dir(lang_dir).join("rapidocr");
    if let Some(ext) = external_builtin_model(canonical) {
        return rapid_dir.join(ext.model.filename).is_file()
            && rapid_dir.join(ext.keys.filename).is_file();
    }
    if let Some(lang_rec) = pack.rapidocr_lang.as_deref()
        && let Some(route) = rapidocr_route_for_lang(lang_rec)
    {
        return rapid_dir.join(route.model.filename).is_file();
    }
    false
}

/// Return `(core, extra)` locally installed non-PP-OCRv6 script codes prioritized by `hint`.
///
/// Only locally cached models are returned so `--lang auto` never triggers surprise downloads.
pub fn list_installed_auto_probe_candidates_partitioned(
    lang_dir: Option<&Path>,
    hint: Option<&str>,
) -> (Vec<String>, Vec<String>) {
    let mut core: Vec<String> = AUTO_PROBE_CORE_SCRIPTS
        .iter()
        .filter(|&&c| is_script_model_installed(c, lang_dir))
        .map(|&c| c.to_owned())
        .collect();
    let mut extra: Vec<String> = AUTO_PROBE_EXTRA_SCRIPTS
        .iter()
        .filter(|&&c| is_script_model_installed(c, lang_dir))
        .map(|&c| c.to_owned())
        .collect();

    if let Some(hint_script) = map_hint_to_probe_script(hint, lang_dir) {
        if let Some(pos) = core.iter().position(|c| c == hint_script) {
            let item = core.remove(pos);
            core.insert(0, item);
        } else if let Some(pos) = extra.iter().position(|c| c == hint_script) {
            let item = extra.remove(pos);
            core.insert(0, item);
        }
    }

    (core, extra)
}

/// Return all locally installed non-PP-OCRv6 auto-probe script codes in probe order
/// (optional `hint` first, fast mobile scripts before `he`, then extra scripts).
pub fn list_installed_auto_probe_candidates(
    lang_dir: Option<&Path>,
    hint: Option<&str>,
) -> Vec<String> {
    let (mut core, extra) = list_installed_auto_probe_candidates_partitioned(lang_dir, hint);
    core.extend(extra);
    core
}

/// Re-export for convenience in script detection contexts.
pub fn is_detected_code_rtl(code: &str, lang_dir: Option<&Path>) -> bool {
    is_rtl_language_in_dir(code, lang_dir)
}
