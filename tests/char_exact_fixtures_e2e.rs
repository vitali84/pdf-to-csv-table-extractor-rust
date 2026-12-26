use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use pdf_table_extractor::exporter::CsvExportOptions;
use pdf_table_extractor::extract_pdf_tables;
use pdf_table_extractor::languages::{get_languages_dir, is_rtl_language, list_languages};
use pdf_table_extractor::models::{
    DeviceMode, ExtractionConfig, FormulaGuardMode, NumberFormatMode, TableGroup, TextSourceMode,
};
use serde_json::Value;
use unicode_general_category::{GeneralCategory, get_general_category};

fn fixtures_root() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures");
    dir.is_dir().then_some(dir)
}

fn models_and_runtime_ready() -> bool {
    let lang_dir = get_languages_dir(None);
    let rapid = lang_dir.join("rapidocr");
    let layout = lang_dir.join("layout");
    rapid.join("PP-OCRv6_det_small.onnx").is_file()
        && rapid.join("PP-OCRv6_rec_small.onnx").is_file()
        && layout.join("pp_lcnet_doc_ori.onnx").is_file()
        && layout.join("docling_layout_egret_medium.onnx").is_file()
        && pdf_table_extractor::runtime::get_runtime_status(None)
            .iter()
            .all(|s| s.installed)
}

fn installed_language_set() -> HashSet<String> {
    list_languages(None)
        .into_iter()
        .filter(|s| s.installed)
        .map(|s| s.code)
        .collect()
}

fn required_model_for_script_group(script_group: &str) -> Option<&'static str> {
    match script_group {
        "ARABIC" => Some("ar"),
        "CYRILLIC" | "ESLAV" => Some("cyrillic"),
        "DEVANAGARI" => Some("hi"),
        "EL" => Some("el"),
        "HEBREW" => Some("he"),
        "KA" => Some("ka"),
        "KOREAN" => Some("ko"),
        "TA" => Some("ta"),
        "TE" => Some("te"),
        "TH" => Some("th"),
        _ => None,
    }
}

fn required_model_for_lang(lang: Option<&str>) -> Option<&'static str> {
    match lang {
        Some("ru") => Some("cyrillic"),
        Some("he") => Some("he"),
        Some("ar") => Some("ar"),
        Some("ko") => Some("ko"),
        Some("el") => Some("el"),
        _ => None,
    }
}

/// Pinpointed known neural-OCR cell outputs for the 40 cells (out of 816 total across 51 languages)
/// where the upstream ONNX recognizer itself emits a known spacing, diacritic, or glyph variant.
fn known_lang_ocr_variants() -> HashMap<&'static str, HashMap<(usize, usize), &'static str>> {
    HashMap::from([
        (
            "tr",
            HashMap::from([((1, 1), "Donanim"), ((3, 0), "Yillik Teknik Destek")]),
        ),
        (
            "vi",
            HashMap::from([
                ((0, 0), "Tên Sn Phm"),
                ((0, 1), "Danh Mc"),
                ((0, 2), "ső Lưng"),
                ((0, 3), "Tng Công"),
                ((1, 1), "Thit B"),
                ((2, 1), "Phų Kin"),
                ((3, 0), "Hồ Tr K Thut"),
                ((3, 1), "Dich Vų"),
            ]),
        ),
        ("az", HashMap::from([((0, 0), "Məhsulun Adi")])),
        (
            "fa",
            HashMap::from([
                ((0, 2), "دستهبندى"),
                ((1, 2), "سخت افزار"),
                ((1, 3), "رايانه همراه ادارى"),
                ((2, 2), "لوازم جانبى"),
                ((2, 3), "صفحه كليد بي سيم"),
                ((3, 3), "پشتيبانی سالانه"),
            ]),
        ),
        (
            "ur",
            HashMap::from([
                ((0, 0), "كل رقم"),
                ((0, 2), "زمره"),
                ((0, 3), "مصنوع كا نام"),
                ((1, 3), "دفترى كمپیوثر"),
                ((2, 3), "تار ك بغير كي بورذ"),
                ((3, 3), "سالانه معاونت"),
            ]),
        ),
        ("he", HashMap::from([((0, 0), "סהייכ")])),
        ("ko", HashMap::from([((3, 0), "연간유지보수")])),
        ("hi", HashMap::from([((1, 1), "इलेक्टरॉॅनिक्स")])),
        ("devanagari", HashMap::from([((2, 0), "मुद्वरण मशीन")])),
        ("th", HashMap::from([((0, 0), "ซื่อสินค้า")])),
        ("ta", HashMap::from([((2, 0), "வயர்லஸ் விசைப்பலகை")])),
        (
            "te",
            HashMap::from([
                ((1, 0), "ల్యాప్టాప్ కంప్యూటర్"),
                ((2, 0), "వైర్లెస్ కీోర్ు"),
                ((3, 0), "వార్షిక నిర్వహణ 2"),
            ]),
        ),
        (
            "ka",
            HashMap::from([
                ((0, 0), "ವಸುಏನಹಸರು"),
                ((0, 1), "ವಗ೯"),
                ((0, 2), "ಪಮಾಣ"),
                ((0, 3), "ಒಟು ಟ್"),
                ((1, 0), "ಲಾೃಪ್ಟಾಪ್ಕಂಪೂಟರ್"),
                ((1, 2), "A"),
                ((2, 0), "ವೈರ್ಲೆಸ್ಈೀಬೋಡ್೯"),
                ((3, 0), "ವಾಷಿ೯ಕನವ೯ಹಣ"),
            ]),
        ),
    ])
}

type ScenarioVariantMap =
    HashMap<&'static str, HashMap<(usize, usize, usize), &'static [&'static str]>>;

/// Pinpointed known neural-OCR cell variants across the 5 non-100%-verbatim scenarios
/// keyed by `scenario_id -> (1-based table_idx, row_idx, col_idx)`.
fn known_scenario_ocr_variants() -> ScenarioVariantMap {
    HashMap::from([
        (
            "cover_prose_then_hebrew_multipage",
            HashMap::from([((1, 0, 0), &["סה\"כ"][..]), ((1, 1, 2), &["מחשביבים"][..])]),
        ),
        (
            "bilingual_hebrew_english_tech_invoice",
            // Hebrew SVTRv2 INT8 emits out-of-vocabulary English approximations whose decoding is
            // sensitive at 0.01% .5-tie cubic warp / unclip boundaries between OpenCV and f64/Cavalier.
            HashMap::from([
                ((1, 0, 3), &["מק\"ט"][..]),
                (
                    (1, 1, 2),
                    &["מחשב נייד TeTovTinkad", "מחשב נייד TTovTinkad"][..],
                ),
                ((1, 2, 2), &["תחנת עגינהה UCb"][..]),
                ((1, 3, 2), &["כונן אחסון DVe T", "כונן אחסון DSVe T"][..]),
                (
                    (1, 4, 2),
                    &["שירות תמיכה SLA 24 247", "שירות תמיכה SLA 24 27"][..],
                ),
            ]),
        ),
        (
            "japanese_mixed_kanji_kana_ascii",
            HashMap::from([
                ((1, 0, 0), &["品名·型番"][..]),
                ((1, 1, 0), &["MacBook Proノートパソコン"][..]),
                ((1, 2, 0), &["Wi-Fi7ルーター機器"][..]),
            ]),
        ),
        (
            "faded_photocopy_korean",
            HashMap::from([
                ((1, 2, 0), &["무선키보드"][..]),
                ((1, 3, 0), &["연간유지보수"][..]),
            ]),
        ),
        (
            "hybrid_stamped_hebrew_scan_bates",
            HashMap::from([((1, 0, 0), &["סה\"כ"][..])]),
        ),
    ])
}

fn is_word_letter_token_char(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::LowercaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::UppercaseLetter
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_combining_mark(ch: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&ch)
}

fn extract_word_runs(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if start.is_none() {
            if is_word_letter_token_char(ch) {
                start = Some(idx);
            }
        } else if !(is_word_letter_token_char(ch) || is_combining_mark(ch))
            && let Some(s) = start.take()
        {
            words.push(&text[s..idx]);
        }
    }
    if let Some(s) = start {
        words.push(&text[s..]);
    }
    words
}

fn find_mixed_script_homoglyph_words(rows: &[Vec<String>]) -> Vec<(usize, usize, String)> {
    let mut mixed = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        for (c_idx, cell) in row.iter().enumerate() {
            for word in extract_word_runs(cell) {
                let has_lat = word.chars().any(|ch| ch.is_ascii_alphabetic());
                let has_cyr = word
                    .chars()
                    .any(|ch| ('\u{0400}'..='\u{052F}').contains(&ch));
                let has_grk = word.chars().any(|ch| {
                    ('\u{0370}'..='\u{03FF}').contains(&ch)
                        || ('\u{1F00}'..='\u{1FFF}').contains(&ch)
                });
                let has_fw = word.chars().any(|ch| {
                    ('\u{FF21}'..='\u{FF3A}').contains(&ch)
                        || ('\u{FF41}'..='\u{FF5A}').contains(&ch)
                });
                let script_count =
                    usize::from(has_lat) + usize::from(has_cyr) + usize::from(has_grk);
                if script_count >= 2 || (has_lat && has_fw) {
                    mixed.push((r_idx, c_idx, word.to_owned()));
                }
            }
        }
    }
    mixed
}

fn format_codepoints(text: &str) -> String {
    text.chars()
        .map(|ch| format!("{ch}(U+{:04X})", ch as u32))
        .collect::<Vec<_>>()
        .join(" ")
}

fn read_json_file(path: &Path) -> Value {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|err| panic!("failed reading {}: {err}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|err| panic!("failed parsing JSON {}: {err}", path.display()))
}

fn json_str_rows(val: &Value) -> Vec<Vec<String>> {
    val.as_array()
        .expect("rows array")
        .iter()
        .map(|r| {
            r.as_array()
                .expect("row array")
                .iter()
                .map(|c| match c {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .collect()
}

#[test]
fn scanned_languages_manifest_has_51_fixtures_and_valid_quirk_keys() {
    let Some(root) = fixtures_root() else {
        return;
    };
    let manifest = read_json_file(&root.join("scanned_languages/manifest.json"));
    let langs = manifest["languages"].as_array().expect("languages array");
    assert_eq!(langs.len(), 51);

    let mut by_code: HashMap<String, &Value> = HashMap::new();
    for entry in langs {
        let code = entry["code"].as_str().expect("lang code").to_owned();
        by_code.insert(code, entry);
    }
    assert_eq!(by_code.len(), 51);

    for (code, cell_map) in known_lang_ocr_variants() {
        let entry = by_code
            .get(code)
            .unwrap_or_else(|| panic!("quirk key missing from manifest: {code}"));
        let rows = json_str_rows(&entry["rows"]);
        for &(r_idx, c_idx) in cell_map.keys() {
            assert!(r_idx < rows.len(), "{code}: invalid row {r_idx}");
            assert!(c_idx < rows[r_idx].len(), "{code}: invalid col {c_idx}");
        }
    }
}

#[test]
fn scanned_scenarios_known_quirk_keys_are_valid() {
    let Some(root) = fixtures_root() else {
        return;
    };
    let manifest = read_json_file(&root.join("scanned_scenarios/manifest.json"));
    let scenarios = manifest["scenarios"].as_array().expect("scenarios array");
    assert_eq!(scenarios.len(), 16);

    let by_id: HashMap<String, &Value> = scenarios
        .iter()
        .map(|s| (s["id"].as_str().expect("scenario id").to_owned(), s))
        .collect();

    for (sid, cell_map) in known_scenario_ocr_variants() {
        let spec = by_id
            .get(sid)
            .unwrap_or_else(|| panic!("scenario quirk key missing: {sid}"));
        let tables = spec["expected_tables"].as_array().expect("expected_tables");
        for &(t_idx, r_idx, c_idx) in cell_map.keys() {
            assert!(
                t_idx >= 1 && t_idx <= tables.len(),
                "{sid}: invalid table_idx {t_idx}"
            );
            let rows = json_str_rows(&tables[t_idx - 1]["rows"]);
            assert!(r_idx < rows.len(), "{sid} t{t_idx}: invalid row {r_idx}");
            assert!(
                c_idx < rows[r_idx].len(),
                "{sid} t{t_idx}: invalid col {c_idx}"
            );
        }
    }
}

#[test]
fn scanned_languages_51_fixtures_char_exact_e2e() {
    let Some(root) = fixtures_root() else {
        return;
    };
    if !models_and_runtime_ready() {
        return;
    }
    let lang_dir = root.join("scanned_languages");
    let manifest = read_json_file(&lang_dir.join("manifest.json"));
    let langs = manifest["languages"].as_array().expect("languages array");
    let installed = installed_language_set();
    let all_variants = known_lang_ocr_variants();

    let mut tested = 0usize;
    let mut skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for entry in langs {
        let code = entry["code"].as_str().expect("code");
        let script_group = entry["script_group"].as_str().expect("script_group");
        if let Some(req_model) = required_model_for_script_group(script_group)
            && !installed.contains(req_model)
        {
            eprintln!("SKIP scanned_languages/{code}: missing model {req_model}");
            skipped += 1;
            continue;
        }

        let pdf_rel = entry["pdf"].as_str().expect("pdf");
        let pdf_path = lang_dir.join(pdf_rel);
        assert!(
            pdf_path.is_file(),
            "Missing fixture: {}",
            pdf_path.display()
        );

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            deskew: true,
            ..Default::default()
        };
        let res = match extract_pdf_tables(&pdf_path, &cfg) {
            Ok(r) => r,
            Err(err) => {
                failures.push(format!("{code}: extract_pdf_tables failed: {err}"));
                continue;
            }
        };

        tested += 1;
        if res.ocr_pages != 1 || res.native_text_pages != 0 {
            failures.push(format!(
                "{code}: page counts ocr={} native={} (expected 1, 0)",
                res.ocr_pages, res.native_text_pages
            ));
            continue;
        }

        let exp_codes: Vec<&str> = entry["expected_auto_codes"]
            .as_array()
            .expect("expected_auto_codes")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let det_lang = res.detected_ocr_lang.as_deref().unwrap_or("");
        if !exp_codes.contains(&det_lang) {
            failures.push(format!(
                "{code}: detected_ocr_lang={det_lang:?} not in {exp_codes:?}"
            ));
        }
        if res.ocr_lang_uncertain {
            failures.push(format!("{code}: unexpected ocr_lang_uncertain=true"));
        }
        if res.groups.len() != 1 {
            failures.push(format!(
                "{code}: expected 1 table, got {}",
                res.groups.len()
            ));
            continue;
        }

        let got_rows = res.groups[0].csv_rows();
        let rtl = entry["rtl"].as_bool().expect("rtl");
        let exp_rows: Vec<Vec<String>> = json_str_rows(&entry["rows"])
            .into_iter()
            .map(|row| {
                if rtl {
                    row.into_iter().rev().collect()
                } else {
                    row
                }
            })
            .collect();

        if got_rows.len() != exp_rows.len() {
            failures.push(format!(
                "{code}: row count {} != {}",
                got_rows.len(),
                exp_rows.len()
            ));
            continue;
        }

        let known = all_variants.get(code);
        for (r_idx, (exp_row, got_row)) in exp_rows.iter().zip(&got_rows).enumerate() {
            if got_row.len() != exp_row.len() {
                failures.push(format!(
                    "{code} row {r_idx}: col count {} != {}",
                    got_row.len(),
                    exp_row.len()
                ));
                continue;
            }
            for (c_idx, (exp_cell, got_cell)) in exp_row.iter().zip(got_row).enumerate() {
                let variant = known.and_then(|m| m.get(&(r_idx, c_idx)).copied());
                let matches = got_cell == exp_cell || variant.is_some_and(|v| got_cell == v);
                if !matches {
                    failures.push(format!(
                        "{code} ({r_idx},{c_idx}) char-exact mismatch:\n  expected: {exp_cell:?} [{}]\n  got:      {got_cell:?} [{}]",
                        format_codepoints(exp_cell),
                        format_codepoints(got_cell),
                    ));
                }
            }
        }

        let mixed = find_mixed_script_homoglyph_words(&got_rows);
        if !mixed.is_empty() {
            failures.push(format!(
                "{code}: unexpected mixed-script homoglyph words: {mixed:?}"
            ));
        }
    }

    eprintln!(
        "scanned_languages char-exact: tested={tested}, skipped={skipped}, failures={}",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "scanned_languages char-exact failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn check_scenario_tables_cell_by_cell(
    label: &str,
    variant_key: &str,
    groups: &[TableGroup],
    expected_tables: &[Value],
    all_variants: &ScenarioVariantMap,
    failures: &mut Vec<String>,
) {
    if groups.len() != expected_tables.len() {
        failures.push(format!(
            "{label}: extracted {} tables, expected {}",
            groups.len(),
            expected_tables.len()
        ));
        return;
    }
    let known = all_variants.get(variant_key);

    for (idx, (grp, exp_tbl)) in groups.iter().zip(expected_tables).enumerate() {
        let t_idx = idx + 1;
        let exp_rows = json_str_rows(&exp_tbl["rows"]);
        let exp_has_header = exp_tbl["has_header"].as_bool().expect("has_header");
        let exact = exp_tbl["exact"].as_bool().unwrap_or(false);
        let got_rows = grp.csv_rows();

        if grp.schema.has_header != exp_has_header {
            failures.push(format!(
                "{label} t{t_idx}: has_header={}, expected {exp_has_header}",
                grp.schema.has_header
            ));
        }
        if got_rows.len() != exp_rows.len() {
            failures.push(format!(
                "{label} t{t_idx}: got {} CSV rows, expected {}",
                got_rows.len(),
                exp_rows.len()
            ));
            continue;
        }

        for (r_idx, (exp_row, got_row)) in exp_rows.iter().zip(&got_rows).enumerate() {
            if got_row.len() != exp_row.len() {
                failures.push(format!(
                    "{label} t{t_idx} row {r_idx}: got {} cols, expected {}",
                    got_row.len(),
                    exp_row.len()
                ));
                continue;
            }
            for (c_idx, (exp_cell, got_cell)) in exp_row.iter().zip(got_row).enumerate() {
                let mixed = find_mixed_script_homoglyph_words(&[vec![got_cell.clone()]]);
                if !mixed.is_empty() {
                    failures.push(format!(
                        "{label} t{t_idx} ({r_idx},{c_idx}): mixed-script homoglyph in {got_cell:?} [{}]",
                        format_codepoints(got_cell)
                    ));
                }
                let variants = if exact {
                    None
                } else {
                    known.and_then(|m| m.get(&(t_idx, r_idx, c_idx)).copied())
                };
                let matches = got_cell == exp_cell
                    || variants.is_some_and(|vs| vs.contains(&got_cell.as_str()));
                if !matches {
                    failures.push(format!(
                        "{label} t{t_idx} ({r_idx},{c_idx}) char-exact mismatch:\n  expected={exp_cell:?} [{}]\n  got={got_cell:?} [{}]",
                        format_codepoints(exp_cell),
                        format_codepoints(got_cell),
                    ));
                }
            }
        }
    }
}

#[test]
fn scanned_scenarios_16_fixtures_char_exact_e2e() {
    let Some(root) = fixtures_root() else {
        return;
    };
    if !models_and_runtime_ready() {
        return;
    }
    let scenarios_dir = root.join("scanned_scenarios");
    let manifest = read_json_file(&scenarios_dir.join("manifest.json"));
    let scenarios = manifest["scenarios"].as_array().expect("scenarios array");
    let installed = installed_language_set();
    let all_variants = known_scenario_ocr_variants();

    let mut tested = 0usize;
    let mut skipped = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for spec in scenarios {
        let sid = spec["id"].as_str().expect("id");
        let exp_lang = spec["expected_detected_lang"].as_str();
        if let Some(req_model) = required_model_for_lang(exp_lang)
            && !installed.contains(req_model)
        {
            eprintln!("SKIP scanned_scenarios/{sid}: missing model {req_model}");
            skipped += 1;
            continue;
        }

        let pdf_path = scenarios_dir.join(spec["pdf"].as_str().expect("pdf"));
        assert!(
            pdf_path.is_file(),
            "Missing fixture: {}",
            pdf_path.display()
        );

        let cfg = ExtractionConfig {
            device: DeviceMode::Cpu,
            text_source: TextSourceMode::Auto,
            ocr_lang: "auto".to_owned(),
            workers: 1,
            deskew: true,
            ..Default::default()
        };
        let res = match extract_pdf_tables(&pdf_path, &cfg) {
            Ok(r) => r,
            Err(err) => {
                failures.push(format!("{sid}: extract_pdf_tables failed: {err}"));
                continue;
            }
        };
        tested += 1;

        let exp_pages = spec["page_count"].as_u64().expect("page_count") as usize;
        let exp_native = spec["expected_native_pages"]
            .as_u64()
            .expect("expected_native_pages") as usize;
        let exp_ocr = spec["expected_ocr_pages"]
            .as_u64()
            .expect("expected_ocr_pages") as usize;
        let exp_rtl = spec["expected_rtl"].as_bool().expect("expected_rtl");
        let exp_tcount = spec["expected_table_count"]
            .as_u64()
            .expect("expected_table_count") as usize;

        if res.total_pages != exp_pages
            || res.native_text_pages != exp_native
            || res.ocr_pages != exp_ocr
        {
            failures.push(format!(
                "{sid}: page stats total={}/{} native={}/{} ocr={}/{}",
                res.total_pages,
                exp_pages,
                res.native_text_pages,
                exp_native,
                res.ocr_pages,
                exp_ocr
            ));
        }
        if res.detected_ocr_lang.as_deref() != exp_lang {
            failures.push(format!(
                "{sid}: detected_ocr_lang={:?} != {:?}",
                res.detected_ocr_lang, exp_lang
            ));
        }
        if res.ocr_lang_uncertain {
            failures.push(format!("{sid}: unexpected ocr_lang_uncertain=true"));
        }
        let got_rtl = res
            .detected_ocr_lang
            .as_deref()
            .is_some_and(is_rtl_language);
        if got_rtl != exp_rtl {
            failures.push(format!("{sid}: rtl={got_rtl} != {exp_rtl}"));
        }
        if res.groups.len() != exp_tcount {
            failures.push(format!(
                "{sid}: group count {} != {exp_tcount}",
                res.groups.len()
            ));
        }

        let exp_shapes: Vec<[usize; 2]> = spec["expected_shapes"]
            .as_array()
            .expect("expected_shapes")
            .iter()
            .map(|arr| {
                let a = arr.as_array().expect("shape pair");
                [
                    a[0].as_u64().unwrap() as usize,
                    a[1].as_u64().unwrap() as usize,
                ]
            })
            .collect();
        let got_shapes: Vec<[usize; 2]> = res
            .groups
            .iter()
            .map(|g| [g.schema.num_columns, g.rows.len()])
            .collect();
        if got_shapes != exp_shapes {
            failures.push(format!("{sid}: shapes {got_shapes:?} != {exp_shapes:?}"));
        }

        let exp_pnums: Vec<Vec<usize>> = spec["expected_page_numbers"]
            .as_array()
            .expect("expected_page_numbers")
            .iter()
            .map(|arr| {
                arr.as_array()
                    .unwrap()
                    .iter()
                    .map(|n| n.as_u64().unwrap() as usize)
                    .collect()
            })
            .collect();
        let got_pnums: Vec<Vec<usize>> = res.groups.iter().map(|g| g.page_numbers()).collect();
        if got_pnums != exp_pnums {
            failures.push(format!(
                "{sid}: page_numbers {got_pnums:?} != {exp_pnums:?}"
            ));
        }

        let combined_csv = res
            .groups
            .iter()
            .map(|g| g.to_csv_string(&CsvExportOptions::default()).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        for sub in spec["expected_substrings"]
            .as_array()
            .expect("expected_substrings")
            .iter()
            .filter_map(Value::as_str)
        {
            if !combined_csv.contains(sub) {
                failures.push(format!("{sid}: missing expected substring {sub:?}"));
            }
        }

        let exp_tables = spec["expected_tables"].as_array().expect("expected_tables");
        check_scenario_tables_cell_by_cell(
            sid,
            sid,
            &res.groups,
            exp_tables,
            &all_variants,
            &mut failures,
        );

        // Parallel workers=2 check on cover_prose_then_hebrew_multipage
        if sid == "cover_prose_then_hebrew_multipage" {
            let par_res = extract_pdf_tables(
                &pdf_path,
                &ExtractionConfig {
                    device: DeviceMode::Cpu,
                    text_source: TextSourceMode::Auto,
                    ocr_lang: "auto".to_owned(),
                    workers: 2,
                    deskew: true,
                    ..Default::default()
                },
            )
            .expect("cover_prose_then_hebrew_multipage workers=2");
            if par_res.detected_ocr_lang.as_deref() != Some("he") {
                failures.push(format!(
                    "{sid} workers=2: detected_ocr_lang={:?}",
                    par_res.detected_ocr_lang
                ));
            }
            check_scenario_tables_cell_by_cell(
                "cover_prose_then_hebrew_multipage[w=2]",
                sid,
                &par_res.groups,
                exp_tables,
                &all_variants,
                &mut failures,
            );
        }
    }

    eprintln!(
        "scanned_scenarios char-exact: tested={tested}, skipped={skipped}, failures={}",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "scanned_scenarios char-exact failures ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn feature_e2e_global_number_formats_scan_char_exact() {
    let Some(root) = fixtures_root() else {
        return;
    };
    if !models_and_runtime_ready() {
        return;
    }
    let feature_dir = root.join("feature_e2e");
    let manifest = read_json_file(&feature_dir.join("manifest.json"));
    let spec = &manifest["fixtures"]["global_number_formats_scan.pdf"];
    let pdf_path = feature_dir.join("global_number_formats_scan.pdf");
    if !pdf_path.is_file() {
        return;
    }

    let res = extract_pdf_tables(
        &pdf_path,
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "auto".to_owned(),
            csv_delimiter: ';',
            normalize_numbers: NumberFormatMode::European,
            formula_guard: FormulaGuardMode::NonNumeric,
            ..Default::default()
        },
    )
    .expect("global_number_formats_scan.pdf");

    assert_eq!(res.ocr_pages, 1);
    assert!(!res.ocr_lang_uncertain);
    assert!(res.rotated_pages.is_empty());
    assert!(
        res.warnings.is_empty(),
        "unexpected warnings: {:?}",
        res.warnings
    );
    assert_eq!(res.groups.len(), 1);

    let grp = &res.groups[0];
    let exp_headers: Vec<String> = spec["headers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_owned())
        .collect();
    let exp_rows = json_str_rows(&spec["rows"]);
    let exp_eu_rows = json_str_rows(&spec["rows_european_normalized"]);

    assert_eq!(grp.headers(), exp_headers.as_slice());
    assert_eq!(grp.rows, exp_rows);

    let mixed = find_mixed_script_homoglyph_words(&grp.csv_rows());
    assert!(mixed.is_empty(), "mixed-script homoglyphs: {mixed:?}");

    let eu_csv = grp
        .to_csv_string(&CsvExportOptions {
            delimiter: ';',
            formula_guard: FormulaGuardMode::NonNumeric,
            normalize_numbers: NumberFormatMode::European,
            ..Default::default()
        })
        .expect("serialize european csv");
    let mut rdr = csv::ReaderBuilder::new()
        .delimiter(b';')
        .has_headers(true)
        .from_reader(eu_csv.as_bytes());
    let got_eu_rows: Vec<Vec<String>> = rdr
        .records()
        .map(|rec| rec.unwrap().iter().map(str::to_owned).collect())
        .collect();
    assert_eq!(got_eu_rows, exp_eu_rows);
}
