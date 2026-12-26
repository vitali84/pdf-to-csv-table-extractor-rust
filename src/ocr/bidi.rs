use std::collections::HashMap;
use std::sync::OnceLock;

use arabic_reshaper::ArabicReshaper;
use unicode_bidi::BidiInfo;

static PRESENTATION_TO_BASE: OnceLock<HashMap<char, String>> = OnceLock::new();

fn presentation_form_map() -> &'static HashMap<char, String> {
    PRESENTATION_TO_BASE.get_or_init(|| {
        let reshaper = ArabicReshaper::new();
        let mut map: HashMap<char, String> = HashMap::with_capacity(512);

        let mut insert_form = |shaped_char: Option<char>, base: &str| {
            if let Some(ch) = shaped_char
                && ('\u{FB50}'..='\u{FEFF}').contains(&ch)
            {
                map.entry(ch).or_insert_with(|| base.to_owned());
            }
        };

        for cp in 0x0621_u32..=0x06D5_u32 {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            if ch == '\u{0640}' {
                continue;
            }
            let base = ch.to_string();
            let iso = reshaper.reshape(&base);
            let mut iso_chars = iso.chars();
            if let (Some(sc), None) = (iso_chars.next(), iso_chars.next()) {
                insert_form(Some(sc), &base);
            }

            let init = reshaper.reshape(&format!("{ch}\u{0640}"));
            let mut init_chars = init.chars();
            if let (Some(sc), Some('\u{0640}'), None) =
                (init_chars.next(), init_chars.next(), init_chars.next())
            {
                insert_form(Some(sc), &base);
            }

            let med = reshaper.reshape(&format!("\u{0640}{ch}\u{0640}"));
            let mut med_chars = med.chars();
            if let (Some('\u{0640}'), Some(sc), Some('\u{0640}'), None) = (
                med_chars.next(),
                med_chars.next(),
                med_chars.next(),
                med_chars.next(),
            ) {
                insert_form(Some(sc), &base);
            }

            let fin = reshaper.reshape(&format!("\u{0640}{ch}"));
            let mut fin_chars = fin.chars();
            if let (Some('\u{0640}'), Some(sc), None) =
                (fin_chars.next(), fin_chars.next(), fin_chars.next())
            {
                insert_form(Some(sc), &base);
            }
        }

        for lig in ["لا", "لأ", "لإ", "لآ", "الله"] {
            let iso = reshaper.reshape(lig);
            let mut iso_chars = iso.chars();
            if let (Some(sc), None) = (iso_chars.next(), iso_chars.next()) {
                insert_form(Some(sc), lig);
            }
            let fin = reshaper.reshape(&format!("\u{0640}{lig}"));
            let mut fin_chars = fin.chars();
            if let (Some('\u{0640}'), Some(sc), None) =
                (fin_chars.next(), fin_chars.next(), fin_chars.next())
            {
                insert_form(Some(sc), lig);
            }
        }

        // Additional Presentation Forms-A letters present in PP-OCRv5 Arabic/Urdu dicts.
        for (pres, base) in [
            ('\u{FB56}', "\u{067E}"),
            ('\u{FB57}', "\u{067E}"),
            ('\u{FB58}', "\u{067E}"),
            ('\u{FB59}', "\u{067E}"),
            ('\u{FB5A}', "\u{0680}"),
            ('\u{FB5B}', "\u{0680}"),
            ('\u{FB5C}', "\u{0680}"),
            ('\u{FB5D}', "\u{0680}"),
            ('\u{FB6A}', "\u{06A4}"),
            ('\u{FB6B}', "\u{06A4}"),
            ('\u{FB6C}', "\u{06A4}"),
            ('\u{FB6D}', "\u{06A4}"),
            ('\u{FB7A}', "\u{0686}"),
            ('\u{FB7B}', "\u{0686}"),
            ('\u{FB7C}', "\u{0686}"),
            ('\u{FB7D}', "\u{0686}"),
            ('\u{FB7E}', "\u{0687}"),
            ('\u{FB7F}', "\u{0687}"),
            ('\u{FB80}', "\u{0687}"),
            ('\u{FB81}', "\u{0687}"),
            ('\u{FDF2}', "\u{0627}\u{0644}\u{0644}\u{0647}"),
            ('\u{FEFB}', "\u{0644}\u{0627}"),
            ('\u{FEFC}', "\u{0644}\u{0627}"),
        ] {
            map.entry(pres).or_insert_with(|| base.to_owned());
        }

        // Keep U+FDFC (RIAL SIGN) as an intact currency symbol.
        map.remove(&'\u{FDFC}');
        map
    })
}

/// Shape logical Arabic letters into contextual presentation forms using `arabic_reshaper`.
pub fn shape_arabic_logical_to_visual(logical: &str) -> String {
    arabic_reshaper::arabic_reshape(logical)
}

/// Convert Arabic Presentation Forms-A/B (`U+FB50..=U+FEFF`) back to canonical base Arabic letters.
pub fn normalize_arabic_presentation_forms(text: &str) -> String {
    if !text.chars().any(|c| ('\u{FB50}'..='\u{FEFF}').contains(&c)) {
        return text.to_owned();
    }
    let map = presentation_form_map();
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if let Some(base) = map.get(&ch) {
            out.push_str(base);
        } else {
            out.push(ch);
        }
    }
    out
}

fn is_visual_arabic_lang(lang_code: &str) -> bool {
    matches!(
        lang_code.trim().to_ascii_lowercase().as_str(),
        "ar" | "ara"
            | "arabic"
            | "fa"
            | "fas"
            | "per"
            | "persian"
            | "farsi"
            | "ur"
            | "urd"
            | "urdu"
            | "ug"
            | "uig"
            | "uyghur"
    )
}

fn bidi_mirror_char(ch: char) -> char {
    match ch {
        '(' => ')',
        ')' => '(',
        '[' => ']',
        ']' => '[',
        '{' => '}',
        '}' => '{',
        '<' => '>',
        '>' => '<',
        '«' => '»',
        '»' => '«',
        '‹' => '›',
        '›' => '‹',
        '（' => '）',
        '）' => '（',
        '［' => '］',
        '］' => '［',
        '｛' => '｝',
        '｝' => '｛',
        '＜' => '＞',
        '＞' => '＜',
        '⟨' => '⟩',
        '⟩' => '⟨',
        '⟪' => '⟫',
        '⟫' => '⟪',
        '「' => '」',
        '」' => '「',
        '『' => '』',
        '』' => '『',
        '【' => '】',
        '】' => '【',
        '〔' => '〕',
        '〕' => '〔',
        '〈' => '〉',
        '〉' => '〈',
        '《' => '》',
        '》' => '《',
        '≤' => '≥',
        '≥' => '≤',
        '≦' => '≧',
        '≧' => '≦',
        '⊂' => '⊃',
        '⊃' => '⊂',
        '⊆' => '⊇',
        '⊇' => '⊆',
        '∈' => '∋',
        '∋' => '∈',
        '∉' => '∌',
        '∌' => '∉',
        _ => ch,
    }
}

/// Recover logical Unicode text order from visual-order OCR output when `lang_code` is
/// Arabic/Persian/Urdu (`PP-OCRv5` `ARABIC`).
///
/// Hebrew `SVTRv2` (`he`) and LTR languages already emit logical Unicode order and are returned
/// unchanged without reversal.
pub fn reorder_rtl_visual_to_logical(text: &str, lang_code: &str) -> String {
    if text.is_empty() || !is_visual_arabic_lang(lang_code) {
        return text.to_owned();
    }

    let bidi = BidiInfo::new(text, None);
    let mut reordered = String::with_capacity(text.len());
    for para in &bidi.paragraphs {
        let (levels, runs) = bidi.visual_runs(para, para.range.clone());
        for run in runs {
            let slice = &text[run.clone()];
            if levels[run.start].is_rtl() {
                reordered.extend(slice.chars().rev().map(bidi_mirror_char));
            } else {
                reordered.push_str(slice);
            }
        }
    }

    normalize_arabic_presentation_forms(&reordered)
}
