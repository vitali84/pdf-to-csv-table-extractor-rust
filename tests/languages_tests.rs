use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::languages::{
    AUTO_PROBE_CORE_SCRIPTS, AUTO_PROBE_EXTRA_SCRIPTS, CustomLanguageOptions, LanguagePack,
    LanguageSource, LanguageSpec, MAX_PACK_ZIP_FILES, MAX_PACK_ZIP_UNCOMPRESSED_BYTES, RecPadMode,
    add_custom_language, add_custom_language_with_options, canonical_detected_lang_code,
    canonical_detected_lang_code_with_hint, count_script_chars, count_script_chars_for,
    detect_non_v6_script_from_text, get_languages_dir, install_language,
    install_language_pack_from_path, install_language_pack_from_path_with_limits,
    install_language_with_offline, is_auto_language, is_rtl_language, is_rtl_language_in_dir,
    list_installed_auto_probe_candidates, list_installed_auto_probe_candidates_partitioned,
    list_languages, load_installed_languages, load_installed_languages_with_warnings,
    map_hint_to_probe_script, parse_language_spec, register_language, remove_language,
    remove_language_with_warnings, resolve_ocr_language, resolve_ocr_language_by_name,
    unregister_language,
};
use zip::CompressionMethod;
use zip::write::SimpleFileOptions;

static REGISTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

struct UnregisterGuard(&'static str);

impl Drop for UnregisterGuard {
    fn drop(&mut self) {
        unregister_language(self.0);
    }
}

fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let file = File::create(path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for &(name, data) in entries {
        writer.start_file(name, opts).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap();
}

fn write_symlink_zip(path: &Path, link_entry: &str, link_target: &str, manifest_json: &str) {
    let file = File::create(path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    let sym_opts = SimpleFileOptions::default();
    writer
        .add_symlink(link_entry, link_target, sym_opts)
        .unwrap();

    let reg_opts = SimpleFileOptions::default().unix_permissions(0o100644);
    writer.start_file("pack/language.json", reg_opts).unwrap();
    writer.write_all(manifest_json.as_bytes()).unwrap();
    writer.finish().unwrap();
}

fn touch_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn builtin_catalog_has_51_languages_and_all_resolve_without_warnings() {
    let _guard = REGISTRY_TEST_LOCK.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty_langs");
    fs::create_dir_all(&empty_dir).unwrap();

    let statuses = list_languages(Some(&empty_dir));
    assert_eq!(statuses.len(), 51);
    assert!(
        statuses
            .iter()
            .all(|s| s.source == LanguageSource::Builtin && !s.installed)
    );

    let expected_codes = [
        "en",
        "latin",
        "de",
        "fr",
        "es",
        "it",
        "pt",
        "nl",
        "pl",
        "sv",
        "da",
        "fi",
        "no",
        "cs",
        "hu",
        "ro",
        "tr",
        "vi",
        "id",
        "sw",
        "tl",
        "ms",
        "uz",
        "az",
        "af",
        "ca",
        "hr",
        "cyrillic",
        "ru",
        "uk",
        "bg",
        "sr",
        "be",
        "eslav",
        "ar",
        "fa",
        "ur",
        "he",
        "zh",
        "zh_tw",
        "ja",
        "ko",
        "hi",
        "mr",
        "ne",
        "devanagari",
        "th",
        "el",
        "ta",
        "te",
        "ka",
    ];
    let status_map: HashMap<&str, _> = statuses.iter().map(|s| (s.code.as_str(), s)).collect();
    for code in expected_codes {
        assert!(
            status_map.contains_key(code),
            "missing built-in code {code}"
        );
        let spec = parse_language_spec(Some(code), Some(&empty_dir)).unwrap();
        let resolved = resolve_ocr_language(&spec, Some(&empty_dir)).unwrap();
        assert!(
            resolved.warnings.is_empty(),
            "unexpected warning for built-in {code}: {:?}",
            resolved.warnings
        );
        assert!(resolved.rec_model_spec.is_some());

        let expected_rtl = matches!(code, "ar" | "fa" | "ur" | "he");
        assert_eq!(
            is_rtl_language(code),
            expected_rtl,
            "RTL mismatch for {code}"
        );
        assert_eq!(
            resolved.rtl, expected_rtl,
            "resolved RTL mismatch for {code}"
        );
    }

    // Script route checks matching RapidOCR v3.10.0 ONNX models:
    // the 25 named Latin packs route directly to PP-OCRv6 (`EN`), while explicit `latin`
    // and regional aliases (`sk`, `lv`, etc.) preserve `LATIN` (`latin_PP-OCRv5`).
    let route_checks = [
        ("en", "EN", "PP-OCRv6_rec_small.onnx"),
        ("latin", "LATIN", "latin_PP-OCRv5_rec_mobile.onnx"),
        ("de", "EN", "PP-OCRv6_rec_small.onnx"),
        ("fr,en", "EN", "PP-OCRv6_rec_small.onnx"),
        ("es", "EN", "PP-OCRv6_rec_small.onnx"),
        ("da", "EN", "PP-OCRv6_rec_small.onnx"),
        ("fi", "EN", "PP-OCRv6_rec_small.onnx"),
        ("cs", "EN", "PP-OCRv6_rec_small.onnx"),
        ("hu", "EN", "PP-OCRv6_rec_small.onnx"),
        ("ro", "EN", "PP-OCRv6_rec_small.onnx"),
        ("pl", "EN", "PP-OCRv6_rec_small.onnx"),
        ("tr", "EN", "PP-OCRv6_rec_small.onnx"),
        ("vi", "EN", "PP-OCRv6_rec_small.onnx"),
        ("az", "EN", "PP-OCRv6_rec_small.onnx"),
        ("id", "EN", "PP-OCRv6_rec_small.onnx"),
        ("sw", "EN", "PP-OCRv6_rec_small.onnx"),
        ("fil", "EN", "PP-OCRv6_rec_small.onnx"),
        ("ms", "EN", "PP-OCRv6_rec_small.onnx"),
        ("sk", "LATIN", "latin_PP-OCRv5_rec_mobile.onnx"),
        ("ru", "CYRILLIC", "cyrillic_PP-OCRv5_rec_mobile.onnx"),
        ("uk+en", "CYRILLIC", "cyrillic_PP-OCRv5_rec_mobile.onnx"),
        ("mn", "CYRILLIC", "cyrillic_PP-OCRv5_rec_mobile.onnx"),
        ("eslav", "ESLAV", "eslav_PP-OCRv5_rec_mobile.onnx"),
        ("ar", "ARABIC", "arabic_PP-OCRv5_rec_mobile.onnx"),
        ("fa", "ARABIC", "arabic_PP-OCRv5_rec_mobile.onnx"),
        ("ur", "ARABIC", "arabic_PP-OCRv5_rec_mobile.onnx"),
        ("ug", "ARABIC", "arabic_PP-OCRv5_rec_mobile.onnx"),
        ("zh", "CH", "PP-OCRv6_rec_small.onnx"),
        ("zh_tw", "CHINESE_CHT", "PP-OCRv6_rec_small.onnx"),
        ("ja", "JAPAN", "PP-OCRv6_rec_small.onnx"),
        ("ko", "KOREAN", "korean_PP-OCRv5_rec_mobile.onnx"),
        ("hi", "DEVANAGARI", "devanagari_PP-OCRv5_rec_mobile.onnx"),
        ("mr", "DEVANAGARI", "devanagari_PP-OCRv5_rec_mobile.onnx"),
        ("ne", "DEVANAGARI", "devanagari_PP-OCRv5_rec_mobile.onnx"),
        ("sa", "DEVANAGARI", "devanagari_PP-OCRv5_rec_mobile.onnx"),
        ("th", "TH", "th_PP-OCRv5_rec_mobile.onnx"),
        ("el", "EL", "el_PP-OCRv5_rec_mobile.onnx"),
        ("ta", "TA", "ta_PP-OCRv5_rec_mobile.onnx"),
        ("te", "TE", "te_PP-OCRv5_rec_mobile.onnx"),
        ("ka", "KA", "ka_PP-OCRv4_rec_mobile.onnx"),
    ];
    for (lang, expected_rec, expected_filename) in route_checks {
        let resolved = resolve_ocr_language_by_name(Some(lang), Some(&empty_dir)).unwrap();
        assert_eq!(
            resolved.lang_rec, expected_rec,
            "lang_rec mismatch for {lang}"
        );
        assert_eq!(
            resolved.rec_model_spec.unwrap().filename,
            expected_filename,
            "model filename mismatch for {lang}"
        );
        assert!(resolved.warnings.is_empty());
    }

    assert!(is_rtl_language("ug"));
    assert!(is_rtl_language("hebrew"));
    assert!(is_rtl_language("en,ar"));
    assert!(!is_rtl_language("auto"));
    assert!(!is_rtl_language("en"));
}

#[test]
fn hebrew_resolves_to_svtrv2_white_pad_with_pinned_sha256() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty_langs");
    fs::create_dir_all(&empty_dir).unwrap();

    for alias in ["he", "heb", "iw", "hebrew"] {
        let spec = parse_language_spec(Some(alias), Some(&empty_dir)).unwrap();
        assert_eq!(spec.codes, vec!["he"]);
    }

    let resolved = resolve_ocr_language_by_name(Some("he"), Some(&empty_dir)).unwrap();
    assert!(resolved.warnings.is_empty());
    assert_eq!(resolved.rec_pad_mode, RecPadMode::White);
    assert!(resolved.rtl);
    assert_eq!(resolved.external_model_code.as_deref(), Some("he"));
    let pack = resolved.pack.as_ref().unwrap();
    assert_eq!(pack.code, "he");
    assert!(pack.rtl);

    let rec_spec = resolved.rec_model_spec.unwrap();
    assert_eq!(rec_spec.filename, "he_svtrv2_ctc_int8.onnx");
    assert_eq!(
        rec_spec.sha256,
        "c1121cc6470eefe091cfaa72cd72ee5d257f9adde57badb1bbf54297622830d7"
    );

    let keys_spec = resolved.keys_spec.unwrap();
    assert_eq!(keys_spec.filename, "he_charset_v2f.txt");
    assert_eq!(
        keys_spec.sha256,
        "1bdb9e6baaf155ba0661c1a0687bd84ad2bb140a912e0a7c8e5c10eb496b4766"
    );

    assert_eq!(resolved.det_model_spec.filename, "PP-OCRv6_det_small.onnx");
    assert_eq!(
        resolved.det_model_spec.sha256,
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"
    );
}

#[test]
fn parse_language_spec_aliases_multi_lang_and_unknown_fallback() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("langs");

    assert_eq!(
        parse_language_spec(None, Some(&empty_dir)).unwrap().codes,
        vec!["en"]
    );
    assert_eq!(
        parse_language_spec(Some(""), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["en"]
    );
    assert_eq!(
        parse_language_spec(Some("English"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["en"]
    );
    assert_eq!(
        parse_language_spec(Some("german"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["de"]
    );
    assert_eq!(
        parse_language_spec(Some("norwegian"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["no"]
    );
    assert_eq!(
        parse_language_spec(Some("czech"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["cs"]
    );
    assert_eq!(
        parse_language_spec(Some("ru, en; ru"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["ru", "en"]
    );
    assert_eq!(
        parse_language_spec(Some("ru+en"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["ru", "en"]
    );
    assert_eq!(
        parse_language_spec(Some("zh-tw"), Some(&empty_dir))
            .unwrap()
            .codes,
        vec!["zh_tw"]
    );

    // Bilingual en+ru prioritizes non-English script.
    let bilingual = resolve_ocr_language_by_name(Some("en,ru"), Some(&empty_dir)).unwrap();
    assert_eq!(bilingual.lang_rec, "CYRILLIC");
    assert!(bilingual.warnings.is_empty());

    // Unknown language falls back safely to English with actionable `languages add` hint.
    let unknown = resolve_ocr_language_by_name(Some("am"), Some(&empty_dir)).unwrap();
    assert_eq!(unknown.lang_rec, "EN");
    assert!(
        unknown
            .warnings
            .iter()
            .any(|w| w.contains("languages add am"))
    );
}

#[test]
fn get_languages_dir_respects_explicit_and_default_path() {
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(get_languages_dir(Some(tmp.path())), tmp.path());
    if std::env::var_os("PDF2CSV_LANG_DIR")
        .and_then(|v| v.into_string().ok())
        .is_none_or(|s| s.trim().is_empty())
        && std::env::var_os("DOCRECAST_LANG_DIR")
            .and_then(|v| v.into_string().ok())
            .is_none_or(|s| s.trim().is_empty())
    {
        let default_dir = get_languages_dir(None);
        assert!(
            default_dir.ends_with(Path::new("pdf-to-csv-table-extractor-rust").join("languages"))
        );
    }
}

#[test]
fn offline_mode_blocks_install_without_network_and_uses_valid_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty_langs");
    fs::create_dir_all(&empty_dir).unwrap();

    let err = install_language_with_offline("ru", Some(&empty_dir), true, Some(true)).unwrap_err();
    assert!(matches!(err, PdfToCsvError::OfflineBlocked(_)));
    assert!(!empty_dir.join("rapidocr").exists());

    let he_err =
        install_language_with_offline("he", Some(&empty_dir), true, Some(true)).unwrap_err();
    assert!(matches!(he_err, PdfToCsvError::OfflineBlocked(_)));
    assert!(!empty_dir.join("rapidocr").exists());

    let auto_err =
        install_language_with_offline("auto", Some(&empty_dir), true, Some(true)).unwrap_err();
    assert!(matches!(auto_err, PdfToCsvError::InvalidConfig(_)));

    let unk_err = install_language_with_offline("unknown_xyz", Some(&empty_dir), true, Some(true))
        .unwrap_err();
    assert!(matches!(unk_err, PdfToCsvError::InvalidConfig(_)));

    // Corrupt cached files in an isolated temp dir must fail SHA-256 verification offline.
    let rapid_dir = empty_dir.join("rapidocr");
    fs::create_dir_all(&rapid_dir).unwrap();
    fs::write(rapid_dir.join("he_svtrv2_ctc_int8.onnx"), b"corrupt-model").unwrap();
    let corrupt_err =
        install_language_with_offline("he", Some(&empty_dir), true, Some(true)).unwrap_err();
    assert!(matches!(corrupt_err, PdfToCsvError::OfflineBlocked(_)));
}

#[test]
fn script_detection_counts_canonical_codes_and_auto_probe_ordering() {
    assert!(is_auto_language("auto"));
    assert!(is_auto_language(" AUTO "));
    assert!(!is_auto_language("en"));
    assert!(!is_auto_language(""));

    assert_eq!(count_script_chars_for("台灣繁體字", "zh-tw"), 5);
    assert_eq!(count_script_chars_for("台灣繁體字", "zh_tw"), 5);

    assert_eq!(
        count_script_chars("Наименование товара 123")
            .get("cyrillic")
            .copied(),
        Some(18)
    );
    assert_eq!(
        count_script_chars("שם המוצר USB-C").get("he").copied(),
        Some(7)
    );
    assert_eq!(
        count_script_chars("لوحة مفاتيح 123").get("ar").copied(),
        Some(10)
    );
    assert_eq!(
        count_script_chars("무선 키보드 500").get("ko").copied(),
        Some(5)
    );
    assert_eq!(
        count_script_chars("वार्षिक रखरखाव").get("hi").copied(),
        Some(13)
    );
    assert_eq!(count_script_chars("คอมพิวเตอร์").get("th").copied(), Some(11));
    assert_eq!(
        count_script_chars("Ετήσια Υποστήριξη").get("el").copied(),
        Some(16)
    );
    assert_eq!(
        count_script_chars("ワイヤレスマウス").get("ja").copied(),
        Some(8)
    );
    assert_eq!(count_script_chars("合計金額").get("zh").copied(), Some(4));
    assert!(count_script_chars("Total 100 USD").is_empty());

    assert_eq!(count_script_chars_for("Наименование товара 123", "ru"), 18);
    assert_eq!(count_script_chars_for("Höhenverstellbar", "latin_ext"), 1);

    assert_eq!(detect_non_v6_script_from_text("Total 100 USD"), None);
    assert_eq!(
        detect_non_v6_script_from_text("Отчет за квартал 2026"),
        Some("cyrillic")
    );
    assert_eq!(
        detect_non_v6_script_from_text("חשבונית מס קבלה"),
        Some("he")
    );
    assert_eq!(detect_non_v6_script_from_text("فاتورة ضريبية"), Some("ar"));
    assert_eq!(
        detect_non_v6_script_from_text("연간 유지보수 계약"),
        Some("ko")
    );

    assert_eq!(map_hint_to_probe_script(Some("ru"), None), Some("cyrillic"));
    assert_eq!(map_hint_to_probe_script(Some("uk"), None), Some("cyrillic"));
    assert_eq!(map_hint_to_probe_script(Some("fa"), None), Some("ar"));
    assert_eq!(map_hint_to_probe_script(Some("he"), None), Some("he"));
    assert_eq!(map_hint_to_probe_script(Some("iw"), None), Some("he"));
    assert_eq!(map_hint_to_probe_script(Some("ko"), None), Some("ko"));
    assert_eq!(map_hint_to_probe_script(Some("mr"), None), Some("hi"));
    assert_eq!(map_hint_to_probe_script(Some("en"), None), None);
    assert_eq!(map_hint_to_probe_script(Some("auto"), None), None);

    assert_eq!(canonical_detected_lang_code("cyrillic"), "ru");
    assert_eq!(canonical_detected_lang_code("ar"), "ar");
    assert_eq!(canonical_detected_lang_code("hi"), "hi");
    assert_eq!(canonical_detected_lang_code("he"), "he");
    assert_eq!(canonical_detected_lang_code("ko"), "ko");
    assert_eq!(canonical_detected_lang_code("th"), "th");
    assert_eq!(canonical_detected_lang_code("el"), "el");
    assert_eq!(canonical_detected_lang_code("ta"), "ta");
    assert_eq!(canonical_detected_lang_code("te"), "te");
    assert_eq!(canonical_detected_lang_code("ka"), "ka");
    assert_eq!(canonical_detected_lang_code("en"), "en");

    assert_eq!(
        canonical_detected_lang_code_with_hint("cyrillic", Some("uk"), "", None),
        "uk"
    );
    assert_eq!(
        canonical_detected_lang_code_with_hint("cyrillic", Some("en"), "", None),
        "ru"
    );
    assert_eq!(
        canonical_detected_lang_code_with_hint("ar", Some("fa"), "", None),
        "fa"
    );
    assert_eq!(
        canonical_detected_lang_code_with_hint("en", None, "ワイヤレスマウス 合計", None),
        "ja"
    );
    assert_eq!(
        canonical_detected_lang_code_with_hint("en", None, "商品总价 数量", None),
        "zh"
    );
    assert_eq!(
        canonical_detected_lang_code_with_hint("en", Some("de"), "Höhenverstellbar", None),
        "de"
    );

    // Empty lang_dir returns zero candidates (never downloads anything).
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("auto_langs");
    fs::create_dir_all(&lang_dir).unwrap();
    assert!(list_installed_auto_probe_candidates(Some(&lang_dir), Some("ru")).is_empty());

    // Partial Hebrew install (missing he_charset_v2f.txt) does not advertise `he`.
    let rapid = lang_dir.join("rapidocr");
    touch_file(&rapid.join("he_svtrv2_ctc_int8.onnx"), b"he-model");
    assert!(list_installed_auto_probe_candidates(Some(&lang_dir), None).is_empty());

    // Complete Hebrew + mobile script models: `he` appears AFTER fast mobile core scripts.
    touch_file(&rapid.join("he_charset_v2f.txt"), b"a\nb\n");
    touch_file(&rapid.join("cyrillic_PP-OCRv5_rec_mobile.onnx"), b"cyr");
    touch_file(&rapid.join("arabic_PP-OCRv5_rec_mobile.onnx"), b"ar");
    touch_file(&rapid.join("korean_PP-OCRv5_rec_mobile.onnx"), b"ko");
    touch_file(&rapid.join("ta_PP-OCRv5_rec_mobile.onnx"), b"ta");
    touch_file(&rapid.join("ka_PP-OCRv4_rec_mobile.onnx"), b"ka");

    let unhinted = list_installed_auto_probe_candidates(Some(&lang_dir), None);
    assert_eq!(unhinted, vec!["cyrillic", "ar", "ko", "he", "ta", "ka"]);

    let (core_hinted, extra_hinted) =
        list_installed_auto_probe_candidates_partitioned(Some(&lang_dir), Some("ka"));
    assert_eq!(core_hinted, vec!["ka", "cyrillic", "ar", "ko", "he"]);
    assert_eq!(extra_hinted, vec!["ta"]);

    assert_eq!(
        list_installed_auto_probe_candidates(Some(&lang_dir), Some("uk")),
        vec!["cyrillic", "ar", "ko", "he", "ta", "ka"]
    );
    assert_eq!(
        list_installed_auto_probe_candidates(Some(&lang_dir), Some("ko")),
        vec!["ko", "cyrillic", "ar", "he", "ta", "ka"]
    );
    assert_eq!(
        list_installed_auto_probe_candidates(Some(&lang_dir), Some("he")),
        vec!["he", "cyrillic", "ar", "ko", "ta", "ka"]
    );
    assert_eq!(AUTO_PROBE_CORE_SCRIPTS.last(), Some(&"he"));
    assert_eq!(AUTO_PROBE_EXTRA_SCRIPTS, ["ta", "te", "ka"]);
}

#[test]
fn custom_language_add_resolve_list_collision_and_remove() {
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("langs");
    let src_model = tmp.path().join("hebrew_rec.onnx");
    let src_keys = tmp.path().join("hebrew_keys.txt");
    fs::write(&src_model, b"mock-onnx-bytes").unwrap();
    fs::write(&src_keys, "א\nב\nג\n").unwrap();

    let pack = add_custom_language(
        "he_custom",
        &src_model,
        &src_keys,
        None,
        true,
        Some(&lang_dir),
    )
    .unwrap();
    assert_eq!(pack.code, "he_custom");
    assert_eq!(pack.source, LanguageSource::Installed);
    assert!(pack.rtl);
    assert!(pack.model_path.as_ref().unwrap().is_file());
    assert!(pack.keys_path.as_ref().unwrap().is_file());
    assert!(lang_dir.join("packs/he_custom/language.json").is_file());

    let resolved = resolve_ocr_language_by_name(Some("he_custom,en"), Some(&lang_dir)).unwrap();
    assert!(resolved.warnings.is_empty());
    assert_eq!(resolved.model_path, pack.model_path);
    assert_eq!(resolved.keys_path, pack.keys_path);
    assert!(is_rtl_language_in_dir("he_custom", Some(&lang_dir)));

    let statuses: HashMap<String, _> = list_languages(Some(&lang_dir))
        .into_iter()
        .map(|s| (s.code.clone(), s))
        .collect();
    assert_eq!(statuses["he_custom"].source, LanguageSource::Installed);
    assert!(statuses["he_custom"].installed);
    assert!(
        statuses["he_custom"]
            .rapidocr_target
            .contains("hebrew_rec.onnx")
    );
    assert!(statuses["he_custom"].size_bytes > 0);

    assert!(remove_language("he_custom", Some(&lang_dir)).unwrap());
    assert!(!lang_dir.join("packs/he_custom").exists());
    assert!(!remove_language("he_custom", Some(&lang_dir)).unwrap());

    // Options API: collision disambiguation, rapidocr_lang preservation, and validation before mkdir.
    let rec_dir = tmp.path().join("rec_src");
    let det_dir = tmp.path().join("det_src");
    touch_file(&rec_dir.join("model.onnx"), b"rec-bytes");
    touch_file(&det_dir.join("model.onnx"), b"det-bytes");

    let coll_pack = add_custom_language_with_options(
        "same_name",
        CustomLanguageOptions {
            name: Some("Arabic Custom"),
            aliases: &["ar_c", "arabic_custom"],
            model_path: Some(&rec_dir.join("model.onnx")),
            det_model_path: Some(&det_dir.join("model.onnx")),
            rapidocr_lang: Some("ARABIC"),
            rtl: true,
            lang_dir: Some(&lang_dir),
            ..Default::default()
        },
    )
    .unwrap();
    assert_ne!(coll_pack.model_path, coll_pack.det_model_path);
    assert_eq!(
        fs::read(coll_pack.model_path.as_ref().unwrap()).unwrap(),
        b"rec-bytes"
    );
    assert_eq!(
        fs::read(coll_pack.det_model_path.as_ref().unwrap()).unwrap(),
        b"det-bytes"
    );

    let reloaded = load_installed_languages(Some(&lang_dir));
    assert_eq!(
        reloaded.iter().map(|p| p.code.as_str()).collect::<Vec<_>>(),
        vec!["same_name"]
    );
    let resolved_alias =
        resolve_ocr_language_by_name(Some("arabic_custom"), Some(&lang_dir)).unwrap();
    assert_eq!(resolved_alias.lang_rec, "ARABIC");
    assert_eq!(resolved_alias.model_path, coll_pack.model_path);

    // Validation error paths leave packs/ clean.
    assert!(matches!(
        add_custom_language_with_options(
            "BAD CODE!",
            CustomLanguageOptions {
                rapidocr_lang: Some("LATIN"),
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    assert!(matches!(
        add_custom_language_with_options(
            "empty_pack",
            CustomLanguageOptions {
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    // Unrouted RapidOCR language names such as "CH_DOC" must be rejected.
    assert!(matches!(
        add_custom_language_with_options(
            "ch_doc_bad",
            CustomLanguageOptions {
                rapidocr_lang: Some("CH_DOC"),
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    assert!(matches!(
        add_custom_language_with_options(
            "broken_pack",
            CustomLanguageOptions {
                model_path: Some(&tmp.path().join("nope.onnx")),
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::Io(_))
    ));
    assert!(!lang_dir.join("packs/broken_pack").exists());
    assert!(matches!(
        add_custom_language_with_options(
            "bad_rapid",
            CustomLanguageOptions {
                rapidocr_lang: Some("NOT_A_LANG"),
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
    assert!(!lang_dir.join("packs/bad_rapid").exists());
    assert!(matches!(
        add_custom_language_with_options(
            "ar_nocopy",
            CustomLanguageOptions {
                model_path: Some(&src_model),
                copy_files: false,
                lang_dir: Some(&lang_dir),
                ..Default::default()
            }
        ),
        Err(PdfToCsvError::InvalidConfig(_))
    ));
}

#[test]
fn install_language_pack_from_zip_and_dir_and_in_place_reinstall() {
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("langs");

    let manifest = serde_json::json!({
        "code": "hy",
        "name": "Armenian",
        "aliases": ["hye", "armenian"],
        "model_path": "armenian_rec.onnx",
        "keys_path": "armenian_keys.txt",
    })
    .to_string();
    let zip_path = tmp.path().join("hy_pack.zip");
    write_zip(
        &zip_path,
        &[
            ("hy_pack/armenian_rec.onnx", b"onnx-data"),
            ("hy_pack/armenian_keys.txt", "Ա\nԲ\n".as_bytes()),
            ("hy_pack/language.json", manifest.as_bytes()),
        ],
    );

    let installed_paths =
        install_language(zip_path.to_str().unwrap(), Some(&lang_dir), false).unwrap();
    assert_eq!(installed_paths.len(), 1);
    assert!(installed_paths[0].is_dir());

    let resolved = resolve_ocr_language_by_name(Some("armenian"), Some(&lang_dir)).unwrap();
    assert!(resolved.warnings.is_empty());
    assert_eq!(
        resolved.model_path.as_ref().unwrap().file_name().unwrap(),
        "armenian_rec.onnx"
    );

    // Install from folder and reinstall in place.
    let folder_pack = tmp.path().join("custom_dir_pack");
    touch_file(&folder_pack.join("rec.onnx"), b"onnx-dir");
    touch_file(
        &folder_pack.join("language.json"),
        br#"{"code":"hy_dir","name":"Armenian Dir","model_path":"rec.onnx"}"#,
    );
    let installed = install_language_pack_from_path(&folder_pack, Some(&lang_dir)).unwrap();
    assert_eq!(installed.code, "hy_dir");
    let reinstalled =
        install_language_pack_from_path(installed.pack_dir.as_ref().unwrap(), Some(&lang_dir))
            .unwrap();
    assert!(reinstalled.model_path.as_ref().unwrap().is_file());

    // Empty manifest (neither model_path nor rapidocr_lang) is rejected.
    let empty_pack = tmp.path().join("empty_pack");
    touch_file(
        &empty_pack.join("language.json"),
        br#"{"code":"empty_one","name":"E"}"#,
    );
    let err = install_language_pack_from_path(&empty_pack, Some(&lang_dir)).unwrap_err();
    assert!(matches!(err, PdfToCsvError::InvalidConfig(_)));
}

#[test]
fn security_pack_zip_slip_bomb_symlinks_traversal_and_corrupt_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("langs");
    let packs_dir = lang_dir.join("packs");
    fs::create_dir_all(&packs_dir).unwrap();

    // 1. Path traversal in remove_language() must not touch outside packs/.
    let victim_dir = tmp.path().join("victim_dir");
    touch_file(&victim_dir.join("important.txt"), b"keep me");
    let rm_err = remove_language("../../victim_dir", Some(&lang_dir)).unwrap_err();
    assert!(matches!(rm_err, PdfToCsvError::Security(_)));
    assert!(victim_dir.join("important.txt").is_file());

    // 2. Zip-slip `../evil.txt` entry rejected and leaves packs/ clean.
    let evil_zip = tmp.path().join("evil_slip.zip");
    write_zip(
        &evil_zip,
        &[
            ("../evil.txt", b"boom"),
            (
                "language.json",
                br#"{"code":"evil_slip","rapidocr_lang":"LATIN"}"#,
            ),
        ],
    );
    let err = install_language_pack_from_path(&evil_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)));
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 3. Zip exceeding MAX_PACK_ZIP_FILES (> 64 entries) rejected cleanly.
    let many_zip = tmp.path().join("many.zip");
    let many_entries: Vec<(String, Vec<u8>)> = (0..=MAX_PACK_ZIP_FILES)
        .map(|i| (format!("f_{i}.txt"), b"x".to_vec()))
        .collect();
    let many_refs: Vec<(&str, &[u8])> = many_entries
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    write_zip(&many_zip, &many_refs);
    let many_err = install_language_pack_from_path(&many_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(many_err, PdfToCsvError::Security(_)));
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 4. Zip claiming > 512 MiB uncompressed size (patched central-directory size) rejected.
    let bomb_claim_zip = tmp.path().join("bomb_claim.zip");
    write_zip(
        &bomb_claim_zip,
        &[
            (
                "pack/language.json",
                br#"{"code":"bomb","rapidocr_lang":"LATIN"}"#,
            ),
            ("pack/payload.bin", b"AAAAAAAAAA"),
        ],
    );
    let mut raw = fs::read(&bomb_claim_zip).unwrap();
    let cd_idx = raw
        .windows(4)
        .rposition(|w| w == b"PK\x01\x02")
        .expect("central directory header");
    let oversized_claim: u32 = (MAX_PACK_ZIP_UNCOMPRESSED_BYTES as u32) + 1024;
    raw[cd_idx + 24..cd_idx + 28].copy_from_slice(&oversized_claim.to_le_bytes());
    let forged_claim_zip = tmp.path().join("forged_claim.zip");
    fs::write(&forged_claim_zip, &raw).unwrap();
    let claim_err =
        install_language_pack_from_path(&forged_claim_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(claim_err, PdfToCsvError::Security(_)));
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 5. Streaming decompressed cap enforced on real payload exceeding byte cap.
    let stream_bomb_zip = tmp.path().join("stream_bomb.zip");
    let payload = vec![b'A'; 10_000];
    write_zip(
        &stream_bomb_zip,
        &[
            (
                "pack/language.json",
                br#"{"code":"bomb2","rapidocr_lang":"LATIN"}"#,
            ),
            ("pack/payload.bin", &payload),
        ],
    );
    let stream_err = install_language_pack_from_path_with_limits(
        &stream_bomb_zip,
        Some(&lang_dir),
        MAX_PACK_ZIP_FILES,
        4096,
    )
    .unwrap_err();
    assert!(matches!(stream_err, PdfToCsvError::Security(_)));
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 5b. Forged tiny central-directory file_size=10 on a 10,000-byte payload rejected.
    let mut forged_small_raw = fs::read(&stream_bomb_zip).unwrap();
    let cd_idx_small = forged_small_raw
        .windows(4)
        .rposition(|w| w == b"PK\x01\x02")
        .expect("central directory header");
    forged_small_raw[cd_idx_small + 24..cd_idx_small + 28].copy_from_slice(&10u32.to_le_bytes());
    let forged_small_zip = tmp.path().join("forged_small.zip");
    fs::write(&forged_small_zip, &forged_small_raw).unwrap();
    let forged_small_err = install_language_pack_from_path_with_limits(
        &forged_small_zip,
        Some(&lang_dir),
        MAX_PACK_ZIP_FILES,
        4096,
    )
    .unwrap_err();
    assert!(matches!(forged_small_err, PdfToCsvError::Security(_)));
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 6. Crafted zip declaring absolute or escaping paths inside language.json rejected.
    let secret = tmp.path().join("secret.txt");
    fs::write(&secret, b"top-secret").unwrap();
    let abs_zip = tmp.path().join("abs_manifest.zip");
    let abs_manifest = serde_json::json!({
        "code": "evil1",
        "model_path": secret.to_string_lossy(),
    })
    .to_string();
    write_zip(&abs_zip, &[("language.json", abs_manifest.as_bytes())]);
    let abs_err = install_language_pack_from_path(&abs_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(abs_err, PdfToCsvError::Security(_)));

    let rel_zip = tmp.path().join("rel_escape.zip");
    write_zip(
        &rel_zip,
        &[(
            "pack/language.json",
            br#"{"code":"evil2","keys_path":"../../../secret.txt"}"#,
        )],
    );
    let rel_err = install_language_pack_from_path(&rel_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(rel_err, PdfToCsvError::Security(_)));

    // 7. Zip containing a POSIX symlink entry rejected.
    let sym_zip = tmp.path().join("sym_pack.zip");
    write_symlink_zip(
        &sym_zip,
        "pack/link.onnx",
        &secret.to_string_lossy(),
        r#"{"code":"evil3","model_path":"link.onnx"}"#,
    );
    let sym_zip_err = install_language_pack_from_path(&sym_zip, Some(&lang_dir)).unwrap_err();
    assert!(matches!(sym_zip_err, PdfToCsvError::Security(_)));

    // 8. Directory containing a symlink (and symlink source itself) rejected on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let sym_dir = tmp.path().join("sym_dir_pack");
        fs::create_dir_all(&sym_dir).unwrap();
        symlink(&secret, sym_dir.join("rec.onnx")).unwrap();
        fs::write(
            sym_dir.join("language.json"),
            r#"{"code":"evil4","model_path":"rec.onnx"}"#,
        )
        .unwrap();
        let sym_dir_err = install_language_pack_from_path(&sym_dir, Some(&lang_dir)).unwrap_err();
        assert!(matches!(sym_dir_err, PdfToCsvError::Security(_)));

        let sym_link = tmp.path().join("pack_symlink");
        symlink(&sym_dir, &sym_link).unwrap();
        let sym_src_err = install_language_pack_from_path(&sym_link, Some(&lang_dir)).unwrap_err();
        assert!(matches!(sym_src_err, PdfToCsvError::Security(_)));
    }
    assert_eq!(fs::read_dir(&packs_dir).unwrap().count(), 0);

    // 9. Tampered installed pack on disk is skipped with a warning on reload.
    let bad_pack = packs_dir.join("evil");
    touch_file(
        &bad_pack.join("language.json"),
        br#"{"code":"evil","name":"Evil","model_path":"../../etc/passwd"}"#,
    );
    let (loaded, warns) = load_installed_languages_with_warnings(Some(&lang_dir));
    assert!(loaded.iter().all(|p| p.code != "evil"));
    assert!(
        warns
            .iter()
            .any(|w| w.contains("Skipping invalid installed language pack"))
    );
}

#[test]
fn register_language_precedence_and_unregister() {
    let _guard = REGISTRY_TEST_LOCK.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("langs");
    let custom_onnx = tmp.path().join("override_ka.onnx");
    fs::write(&custom_onnx, b"override-onnx").unwrap();

    let mut pack = LanguagePack::new("ka_reg_test");
    pack.name = "Georgian Override".to_owned();
    pack.aliases = vec!["georgian_reg".to_owned()];
    pack.model_path = Some(custom_onnx.clone());
    register_language(pack);
    let _unreg = UnregisterGuard("ka_reg_test");

    let resolved = resolve_ocr_language_by_name(Some("georgian_reg"), Some(&empty_dir)).unwrap();
    assert!(resolved.warnings.is_empty());
    assert_eq!(resolved.model_path.as_deref(), Some(custom_onnx.as_path()));
    assert_eq!(
        resolved.pack.as_ref().unwrap().source,
        LanguageSource::Registered
    );

    assert!(unregister_language("ka_reg_test"));
    assert!(!unregister_language("ka_reg_test"));

    let fallback = resolve_ocr_language_by_name(Some("georgian_reg"), Some(&empty_dir)).unwrap();
    assert!(!fallback.warnings.is_empty());
}

#[test]
fn remove_language_warns_when_removing_shared_builtin_model() {
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("shared_langs");
    let cyr_model = lang_dir
        .join("rapidocr")
        .join("cyrillic_PP-OCRv5_rec_mobile.onnx");
    touch_file(&cyr_model, b"mock-cyrillic");

    let resolved = resolve_ocr_language_by_name(Some("ru"), Some(&lang_dir)).unwrap();
    assert_eq!(resolved.model_path.as_deref(), Some(cyr_model.as_path()));

    let (removed, warnings) = remove_language_with_warnings("ru", Some(&lang_dir)).unwrap();
    assert!(removed);
    assert!(!cyr_model.exists());
    assert!(warnings.iter().any(|w| w.contains("shared model")));
    assert!(!remove_language("ru", Some(&lang_dir)).unwrap());
}

#[test]
fn language_spec_primary_defaults_to_en_when_empty() {
    let spec = LanguageSpec {
        raw: String::new(),
        codes: Vec::new(),
    };
    assert_eq!(spec.primary(), "en");
}

#[test]
fn custom_pack_install_requires_base_det_when_requested_and_canonicalizes_root() {
    let tmp = tempfile::tempdir().unwrap();
    let real_lang_dir = tmp.path().join("real_langs");
    fs::create_dir_all(&real_lang_dir).unwrap();
    let src_rec = tmp.path().join("custom_rec.onnx");
    let src_det = tmp.path().join("custom_det.onnx");
    fs::write(&src_rec, b"rec-bytes").unwrap();
    fs::write(&src_det, b"det-bytes").unwrap();

    #[cfg(unix)]
    let target_lang_dir = {
        let link = tmp.path().join("link_langs");
        std::os::unix::fs::symlink(&real_lang_dir, &link).unwrap();
        link
    };
    #[cfg(not(unix))]
    let target_lang_dir = real_lang_dir.clone();

    let pack_no_det = add_custom_language_with_options(
        "cust_nodet",
        CustomLanguageOptions {
            model_path: Some(&src_rec),
            lang_dir: Some(&target_lang_dir),
            ..Default::default()
        },
    )
    .unwrap();
    let canon_root = fs::canonicalize(&real_lang_dir).unwrap();
    assert!(
        pack_no_det
            .pack_dir
            .as_ref()
            .unwrap()
            .starts_with(&canon_root)
    );

    // Without base models, succeeds offline without det.
    let no_base =
        install_language_with_offline("cust_nodet", Some(&target_lang_dir), false, Some(true))
            .unwrap();
    assert_eq!(no_base.len(), 1);

    // With include_base_models=true and det_model_path=None, uncached base det fails offline.
    let err = install_language_with_offline("cust_nodet", Some(&target_lang_dir), true, Some(true))
        .unwrap_err();
    assert!(matches!(err, PdfToCsvError::OfflineBlocked(_)));

    // Custom pack with its own det_model_path does NOT require downloading base det.
    let _pack_with_det = add_custom_language_with_options(
        "cust_det",
        CustomLanguageOptions {
            model_path: Some(&src_rec),
            det_model_path: Some(&src_det),
            lang_dir: Some(&target_lang_dir),
            ..Default::default()
        },
    )
    .unwrap();
    let own_det =
        install_language_with_offline("cust_det", Some(&target_lang_dir), true, Some(true))
            .unwrap();
    assert_eq!(own_det.len(), 1);
}

#[test]
fn bom_custom_rapidocr_fields_dot_backups_backslash_traversal_and_shape_validation() {
    use pdf_table_extractor::languages::try_register_language;

    let _guard = REGISTRY_TEST_LOCK.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let lang_dir = tmp.path().join("langs");
    fs::create_dir_all(&lang_dir).unwrap();

    // 1. BOM U+FEFF must NOT count as Arabic; U+FEFC still counts.
    assert_eq!(
        count_script_chars_for("\u{feff}\u{feff}\u{feff}\u{feff}\u{feff}", "ar"),
        0
    );
    assert_eq!(
        detect_non_v6_script_from_text("\u{feff}\u{feff}\u{feff}\u{feff}Hello World"),
        None
    );
    assert_eq!(count_script_chars_for("\u{fefc}", "ar"), 1);

    // 2. Custom pack using `rapidocr_lang` forwards det_model_path, keys_path, rec_img_shape, rec_pad_mode.
    let custom_det = tmp.path().join("c_det.onnx");
    let custom_keys = tmp.path().join("c_keys.txt");
    fs::write(&custom_det, b"det").unwrap();
    fs::write(&custom_keys, "a\nb\n").unwrap();
    let mut pack = LanguagePack::new("custom_latin_opts");
    pack.name = "Custom Latin Opts".to_owned();
    pack.rapidocr_lang = Some("LATIN".to_owned());
    pack.det_model_path = Some(custom_det.clone());
    pack.keys_path = Some(custom_keys.clone());
    pack.rec_img_shape = Some((3, 48, 320));
    pack.rec_pad_mode = RecPadMode::White;
    try_register_language(pack).unwrap();
    let _unreg = UnregisterGuard("custom_latin_opts");
    let res_opts =
        resolve_ocr_language_by_name(Some("custom_latin_opts"), Some(&lang_dir)).unwrap();
    assert_eq!(res_opts.lang_rec, "LATIN");
    assert_eq!(
        res_opts.det_model_path.as_deref(),
        Some(custom_det.as_path())
    );
    assert_eq!(res_opts.keys_path.as_deref(), Some(custom_keys.as_path()));
    assert_eq!(res_opts.rec_img_shape, Some((3, 48, 320)));
    assert_eq!(res_opts.rec_pad_mode, RecPadMode::White);

    // 3. Leftover dot-prefixed backup dirs under packs/ are ignored by loader.
    let dot_lang_dir = tmp.path().join("dot_packs");
    let bak_dir = dot_lang_dir.join("packs/.ghost_bak_999_deadbeef");
    touch_file(&bak_dir.join("rec.onnx"), b"old");
    touch_file(
        &bak_dir.join("language.json"),
        br#"{"code":"ghost","model_path":"rec.onnx"}"#,
    );
    assert!(load_installed_languages(Some(&dot_lang_dir)).is_empty());

    // 4. rec_img_shape validation rejects invalid channels / zero dimensions everywhere.
    for bad_shape in [
        (3, 0, 320),
        (0, 48, 320),
        (2, 48, 320),
        (4, 48, 320),
        (3, 48, 0),
    ] {
        let mut p = LanguagePack::new("badshape_reg");
        p.rapidocr_lang = Some("LATIN".to_owned());
        p.rec_img_shape = Some(bad_shape);
        assert!(
            matches!(
                try_register_language(p),
                Err(PdfToCsvError::InvalidConfig(_))
            ),
            "expected error for {bad_shape:?}"
        );
        assert!(matches!(
            add_custom_language_with_options(
                "badshape_add",
                CustomLanguageOptions {
                    rapidocr_lang: Some("LATIN"),
                    rec_img_shape: Some(bad_shape),
                    lang_dir: Some(&lang_dir),
                    ..Default::default()
                }
            ),
            Err(PdfToCsvError::InvalidConfig(_))
        ));
    }
    let bad_shape_dir = tmp.path().join("bad_shape_manifest");
    touch_file(
        &bad_shape_dir.join("language.json"),
        br#"{"code":"bad_json_shape","rapidocr_lang":"LATIN","rec_img_shape":[2,48,320]}"#,
    );
    assert!(matches!(
        install_language_pack_from_path(&bad_shape_dir, Some(&lang_dir)),
        Err(PdfToCsvError::InvalidConfig(_))
    ));

    // 5. Backslash traversal in language.json and ZIP entries, dot entries, malformed manifests.
    let bs_manifest_zip = tmp.path().join("bs_manifest.zip");
    write_zip(
        &bs_manifest_zip,
        &[(
            "pack/language.json",
            br#"{"code":"win_esc","model_path":"..\\..\\evil.onnx"}"#,
        )],
    );
    assert!(matches!(
        install_language_pack_from_path(&bs_manifest_zip, Some(&lang_dir)),
        Err(PdfToCsvError::Security(_))
    ));

    let bs_entry_zip = tmp.path().join("bs_entry.zip");
    write_zip(&bs_entry_zip, &[("..\\..\\evil.onnx", b"boom")]);
    assert!(matches!(
        install_language_pack_from_path(&bs_entry_zip, Some(&lang_dir)),
        Err(PdfToCsvError::Security(_))
    ));

    let dot_zip = tmp.path().join("dot_entry.zip");
    write_zip(&dot_zip, &[(".", b"not-a-dir")]);
    assert!(matches!(
        install_language_pack_from_path(&dot_zip, Some(&lang_dir)),
        Err(PdfToCsvError::Security(_))
    ));

    let no_manifest_zip = tmp.path().join("no_manifest.zip");
    write_zip(&no_manifest_zip, &[("readme.txt", b"hi")]);
    assert!(matches!(
        install_language_pack_from_path(&no_manifest_zip, Some(&lang_dir)),
        Err(PdfToCsvError::InvalidConfig(_))
    ));

    let nondict_dir = tmp.path().join("nondict_dir");
    touch_file(&nondict_dir.join("language.json"), b"[]");
    assert!(matches!(
        install_language_pack_from_path(&nondict_dir, Some(&lang_dir)),
        Err(PdfToCsvError::InvalidConfig(_))
    ));

    let missing_ref_dir = tmp.path().join("missing_ref_dir");
    touch_file(
        &missing_ref_dir.join("language.json"),
        br#"{"code":"miss_m","model_path":"absent.onnx"}"#,
    );
    assert!(matches!(
        install_language_pack_from_path(&missing_ref_dir, Some(&lang_dir)),
        Err(PdfToCsvError::Io(_))
    ));
}

#[test]
fn named_latin_packs_route_to_ppocrv6_and_preserve_explicit_latin_compat() {
    let _guard = REGISTRY_TEST_LOCK.lock().unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty_langs");
    fs::create_dir_all(&empty_dir).unwrap();

    let migrated_latin_codes = [
        "de", "fr", "es", "it", "pt", "nl", "pl", "sv", "da", "fi", "no", "cs", "hu", "ro", "tr",
        "vi", "id", "sw", "tl", "ms", "uz", "az", "af", "ca", "hr",
    ];
    for code in migrated_latin_codes {
        let resolved = resolve_ocr_language_by_name(Some(code), Some(&empty_dir)).unwrap();
        assert!(resolved.warnings.is_empty(), "code={code}");
        assert_eq!(resolved.lang_rec, "EN", "code={code}");
        assert_eq!(
            resolved.rec_model_spec.unwrap().filename,
            "PP-OCRv6_rec_small.onnx",
            "code={code}"
        );
        assert_eq!(resolved.pack.as_ref().unwrap().code, code);
    }

    // Bilingual specs with English still preserve the named pack and PP-OCRv6 route.
    for (bilingual, expected_code) in [("hu,en", "hu"), ("de+en", "de"), ("en,ro", "ro")] {
        let res_bi = resolve_ocr_language_by_name(Some(bilingual), Some(&empty_dir)).unwrap();
        assert!(res_bi.warnings.is_empty());
        assert_eq!(res_bi.lang_rec, "EN");
        assert_eq!(
            res_bi.rec_model_spec.unwrap().filename,
            "PP-OCRv6_rec_small.onnx"
        );
        assert_eq!(res_bi.pack.as_ref().unwrap().code, expected_code);
    }

    // Explicit `latin` and regional aliases remain on `LATIN` (`latin_PP-OCRv5_rec_mobile.onnx`).
    for legacy_code in ["latin", "la", "sk", "sl", "lt", "lv", "et", "is"] {
        let res_lat = resolve_ocr_language_by_name(Some(legacy_code), Some(&empty_dir)).unwrap();
        assert!(res_lat.warnings.is_empty(), "legacy={legacy_code}");
        assert_eq!(res_lat.lang_rec, "LATIN", "legacy={legacy_code}");
        assert_eq!(
            res_lat.rec_model_spec.unwrap().filename,
            "latin_PP-OCRv5_rec_mobile.onnx",
            "legacy={legacy_code}"
        );
        assert_eq!(res_lat.pack.as_ref().unwrap().code, "latin");
    }

    // Custom pack explicitly requesting rapidocr_lang="LATIN" still resolves to LATIN.
    let custom_dir = tmp.path().join("custom_latin_compat");
    add_custom_language_with_options(
        "my_latin_v5",
        CustomLanguageOptions {
            name: Some("Explicit Latin v5 Pack"),
            rapidocr_lang: Some("LATIN"),
            lang_dir: Some(&custom_dir),
            ..Default::default()
        },
    )
    .unwrap();
    let res_custom_lat =
        resolve_ocr_language_by_name(Some("my_latin_v5"), Some(&custom_dir)).unwrap();
    assert!(res_custom_lat.warnings.is_empty());
    assert_eq!(res_custom_lat.lang_rec, "LATIN");
    assert_eq!(
        res_custom_lat.rec_model_spec.unwrap().filename,
        "latin_PP-OCRv5_rec_mobile.onnx"
    );

    // `canonical_detected_lang_code_with_hint` preserves migrated named Latin hints & `latin`.
    for (hint_lang, sample_text, expected) in [
        ("hu", "Vezeték Nélküli Billentyű", "hu"),
        ("hu,en", "Kiegészítő", "hu"),
        ("de", "Höhenverstellbar Größe", "de"),
        ("ro", "Tastatură Fără Fir", "ro"),
        ("pl", "Usługi Ilość", "pl"),
        ("tr", "Ürün Adı", "tr"),
        ("cs", "Přenosný Počítač", "cs"),
        ("fr", "Catégorie Matériel", "fr"),
        ("az", "Məhsulun Adı", "az"),
        ("latin", "Größe", "latin"),
        ("hu", "Plain ASCII Total 3200", "en"),
        ("ru", "Café Größe", "en"),
        ("zh", "Café Größe", "en"),
        ("he", "Café Größe", "en"),
    ] {
        assert_eq!(
            canonical_detected_lang_code_with_hint("en", Some(hint_lang), sample_text, None),
            expected,
            "hint={hint_lang:?} text={sample_text:?}"
        );
    }
}

#[test]
fn offline_mode_migrated_latin_packs_work_with_only_ppocrv6_cached_and_live_e2e() {
    use std::path::PathBuf;

    use image::imageops::{FilterType, blur, resize};
    use image::{ImageFormat, RgbImage};
    use pdf_table_extractor::extract_pdf_tables;
    use pdf_table_extractor::models::{DeviceMode, ExtractionConfig};
    use pdf_table_extractor::pdf_loader::{InputSource, load_input_pages};
    use pdf_table_extractor::runtime::get_runtime_status;

    let tmp = tempfile::tempdir().unwrap();
    let ro_dir = tmp.path().join("ro_v6_only");
    let ro_rapid = ro_dir.join("rapidocr");
    let v6_rec = ro_rapid.join("PP-OCRv6_rec_small.onnx");
    let v6_det = ro_rapid.join("PP-OCRv6_det_small.onnx");
    touch_file(&v6_rec, b"v6-rec-only");
    touch_file(&v6_det, b"v6-det-only");

    #[cfg(unix)]
    struct RestorePermsGuard(Vec<PathBuf>);
    #[cfg(unix)]
    impl Drop for RestorePermsGuard {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            for p in &self.0 {
                let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o755));
            }
        }
    }

    {
        #[cfg(unix)]
        let _ro_guard = {
            use std::os::unix::fs::PermissionsExt;
            let guard = RestorePermsGuard(vec![ro_dir.clone(), ro_rapid.clone()]);
            fs::set_permissions(&ro_rapid, fs::Permissions::from_mode(0o555)).unwrap();
            fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).unwrap();
            guard
        };

        for lang_code in ["en", "hu", "ro", "pl", "tr", "de", "fr", "cs", "hu,en"] {
            let cfg = resolve_ocr_language_by_name(Some(lang_code), Some(&ro_dir)).unwrap();
            assert!(cfg.warnings.is_empty(), "lang={lang_code}");
            assert_eq!(cfg.lang_rec, "EN", "lang={lang_code}");
            assert_eq!(cfg.model_path.as_deref(), Some(v6_rec.as_path()));
            assert_eq!(cfg.det_model_path.as_deref(), Some(v6_det.as_path()));
        }

        // Explicit `latin` still requires `latin_PP-OCRv5_rec_mobile.onnx` offline.
        let lat_err =
            install_language_with_offline("latin", Some(&ro_dir), false, Some(true)).unwrap_err();
        assert!(matches!(lat_err, PdfToCsvError::OfflineBlocked(_)));
    }

    // Once `latin_PP-OCRv5_rec_mobile.onnx` is cached, explicit `latin` resolves cleanly.
    let cached_latin = ro_rapid.join("latin_PP-OCRv5_rec_mobile.onnx");
    fs::write(&cached_latin, b"latin-v5-cached").unwrap();
    let cfg_latin = resolve_ocr_language_by_name(Some("latin"), Some(&ro_dir)).unwrap();
    assert_eq!(cfg_latin.lang_rec, "LATIN");
    assert_eq!(
        cfg_latin.model_path.as_deref(),
        Some(cached_latin.as_path())
    );

    // Live E2E check when real models & fixtures are available locally.
    let fixtures_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scanned_languages");
    let real_lang_dir = get_languages_dir(None);
    let real_rec = real_lang_dir.join("rapidocr/PP-OCRv6_rec_small.onnx");
    let real_det = real_lang_dir.join("rapidocr/PP-OCRv6_det_small.onnx");
    let real_ori = real_lang_dir.join("layout/pp_lcnet_doc_ori.onnx");
    let real_layout = real_lang_dir.join("layout/docling_layout_egret_medium.onnx");
    if !(fixtures_dir.join("manifest.json").is_file()
        && real_rec.is_file()
        && real_det.is_file()
        && real_ori.is_file()
        && real_layout.is_file()
        && get_runtime_status(None).iter().all(|s| s.installed))
    {
        return;
    }

    // Stage an isolated directory containing ONLY PP-OCRv6 (zero latin_PP-OCRv5_rec_mobile.onnx),
    // plus the cached native runtime shared libraries (`runtime/`) required by offline Rust runs.
    let live_ro = tmp.path().join("live_ro_v6_only");
    let live_rapid = live_ro.join("rapidocr");
    fs::create_dir_all(&live_rapid).unwrap();
    for (src, dst_name) in [
        (&real_rec, "PP-OCRv6_rec_small.onnx"),
        (&real_det, "PP-OCRv6_det_small.onnx"),
    ] {
        let dst = live_rapid.join(dst_name);
        if fs::hard_link(src, &dst).is_err() {
            fs::copy(src, &dst).unwrap();
        }
    }
    let real_runtime = real_lang_dir.join("runtime");
    if real_runtime.is_dir() {
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real_runtime, live_ro.join("runtime")).unwrap();
        #[cfg(not(unix))]
        {
            for st in get_runtime_status(None) {
                if let Some(rel) = st.path.strip_prefix(&real_lang_dir).ok() {
                    let dst = live_ro.join(rel);
                    if let Some(parent) = dst.parent() {
                        fs::create_dir_all(parent).unwrap();
                    }
                    fs::copy(&st.path, &dst).unwrap();
                }
            }
        }
    }
    assert!(!live_rapid.join("latin_PP-OCRv5_rec_mobile.onnx").exists());

    // Live offline extraction of `scan_hu.pdf` with ONLY PP-OCRv6 cached in a read-only dir.
    let hu_pdf = fixtures_dir.join("scan_hu.pdf");
    let res_hu = {
        #[cfg(unix)]
        let _live_ro_guard = {
            use std::os::unix::fs::PermissionsExt;
            let guard = RestorePermsGuard(vec![live_ro.clone(), live_rapid.clone()]);
            fs::set_permissions(&live_rapid, fs::Permissions::from_mode(0o555)).unwrap();
            fs::set_permissions(&live_ro, fs::Permissions::from_mode(0o555)).unwrap();
            guard
        };
        extract_pdf_tables(
            &hu_pdf,
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: "hu".to_owned(),
                lang_dir: Some(live_ro.clone()),
                ori_model_path: Some(real_ori.clone()),
                layout_model_path: Some(real_layout.clone()),
                workers: 1,
                deskew: true,
                ..Default::default()
            },
        )
        .unwrap()
    };
    assert!(res_hu.warnings.is_empty(), "warnings={:?}", res_hu.warnings);
    assert_eq!(res_hu.groups.len(), 1);
    let got_hu = res_hu.groups[0].csv_rows();
    assert_eq!(got_hu[2][0], "Vezeték Nélküli Billentyű");
    assert_eq!(got_hu[2][1], "Kiegészítő");

    // Explicit migrated Latin packs (`hu`, `ro`, `pl`, `tr`) exact diacritics.
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixtures_dir.join("manifest.json")).unwrap())
            .unwrap();
    let entries: HashMap<String, &serde_json::Value> = manifest["languages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e["code"].as_str().unwrap().to_owned(), e))
        .collect();

    for (code, req_cells) in [
        (
            "hu",
            &[
                "Vezeték Nélküli Billentyű",
                "Kiegészítő",
                "Hordozható Számítógép",
                "Összeg",
            ][..],
        ),
        ("ro", &["Tastatură Fără Fir", "Întreținere Anuală"][..]),
        (
            "pl",
            &["Usługi", "Ilość", "Komputer Przenośny", "Sprzęt"][..],
        ),
    ] {
        let entry = entries[code];
        let res = extract_pdf_tables(
            fixtures_dir.join(entry["pdf"].as_str().unwrap()),
            &ExtractionConfig {
                device: DeviceMode::Cpu,
                ocr_lang: code.to_owned(),
                workers: 1,
                deskew: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.ocr_pages, 1);
        assert_eq!(res.groups.len(), 1);
        let got_rows = res.groups[0].csv_rows();
        let exp_rows: Vec<Vec<String>> = entry["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c.as_str().unwrap().to_owned())
                    .collect()
            })
            .collect();
        assert_eq!(got_rows, exp_rows, "explicit ocr_lang={code}");
        for req in req_cells {
            assert!(got_rows.iter().flatten().any(|c| c == req), "missing {req}");
        }
    }

    // Explicit `tr` preserves Turkish dotless-i in `Ürün Adı` and `Taşınabilir`.
    let tr_entry = entries["tr"];
    let res_tr = extract_pdf_tables(
        fixtures_dir.join(tr_entry["pdf"].as_str().unwrap()),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "tr".to_owned(),
            workers: 1,
            deskew: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_tr.ocr_pages, 1);
    assert_eq!(res_tr.groups.len(), 1);
    let tr_rows = res_tr.groups[0].csv_rows();
    assert_eq!(tr_rows.len(), 4);
    assert!(tr_rows.iter().all(|r| r.len() == 4));
    assert_eq!(tr_rows[0][0], "Ürün Adı");
    assert_eq!(tr_rows[1][0], "Taşınabilir Bilgisayar");

    // Degraded Hungarian scan (0.72x downscale -> upscale, blur, low-contrast 0.82, JPEG q=55)
    // retains exact 16/16 cells and high OCR confidence under explicit `ocr_lang="hu"`.
    let hu_entry = entries["hu"];
    let hu_exp_rows: Vec<Vec<String>> = hu_entry["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap().to_owned())
                .collect()
        })
        .collect();
    let (hu_pages, _) = load_input_pages(
        InputSource::Path(hu_pdf),
        &ExtractionConfig {
            dpi: 200,
            ..Default::default()
        },
    )
    .unwrap();
    let src_hu = &hu_pages[0].image;
    let (w, h) = src_hu.dimensions();
    let small = resize(
        src_hu,
        ((w as f32) * 0.72) as u32,
        ((h as f32) * 0.72) as u32,
        FilterType::Triangle,
    );
    let up = resize(&small, w, h, FilterType::Triangle);
    let blurred = blur(&up, 0.8);
    let mut low_contrast = RgbImage::new(w, h);
    let mut mean_acc = 0u64;
    for p in blurred.pixels() {
        mean_acc += u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
    }
    let mean = (mean_acc as f32) / (3.0 * (w as f32) * (h as f32));
    for (x, y, p) in blurred.enumerate_pixels() {
        let adj = |v: u8| -> u8 { (mean + (f32::from(v) - mean) * 0.82).clamp(0.0, 255.0) as u8 };
        low_contrast.put_pixel(x, y, image::Rgb([adj(p[0]), adj(p[1]), adj(p[2])]));
    }
    let mut jbuf = std::io::Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jbuf, 55)
        .encode_image(&low_contrast)
        .unwrap();
    let deg_img = image::load_from_memory_with_format(jbuf.get_ref(), ImageFormat::Jpeg)
        .unwrap()
        .to_rgb8();
    let deg_res = pdf_table_extractor::extract_tables(
        InputSource::Images(vec![deg_img]),
        &ExtractionConfig {
            device: DeviceMode::Cpu,
            ocr_lang: "hu".to_owned(),
            workers: 1,
            deskew: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(deg_res.ocr_pages, 1);
    assert_eq!(deg_res.groups.len(), 1);
    let deg_grp = &deg_res.groups[0];
    assert_eq!(deg_grp.csv_rows(), hu_exp_rows);
    let deg_confs: Vec<f32> = deg_grp
        .cell_confidences
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .copied()
        .collect();
    assert!(!deg_confs.is_empty());
    assert!(deg_confs.iter().copied().fold(f32::INFINITY, f32::min) >= 0.90);
    let mean_conf = pdf_table_extractor::exporter::compute_result_quality(&deg_res)
        .0
        .mean_ocr_confidence
        .unwrap();
    assert!(mean_conf >= 0.95, "mean_conf={mean_conf}");
}
