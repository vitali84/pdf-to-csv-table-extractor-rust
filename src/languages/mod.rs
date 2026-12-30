//! OCR language catalog, script detection, language pack management, and custom model registration.

pub mod catalog;
pub mod custom_packs;
pub mod script_detect;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use crate::download::{
    acquire_path_lock, download_verified_https_with_options_unlocked, is_offline_mode, sha256_file,
};
use crate::error::{PdfToCsvError, Result};
use crate::runtime::resolve_languages_dir;

pub use catalog::{
    BUILTIN_PACK_COUNT, CH_PPOCR_MOBILE_V2_CLS, ExternalModelSpec, HE_KEYS_FILE, HE_MODEL_FILE,
    LanguagePack, LanguageSource, PP_OCRV6_DET_SMALL, PinnedModelFile, RapidOcrRoute, RecPadMode,
    builtin_packs, external_builtin_model, rapidocr_route_for_lang, validate_rapidocr_lang_name,
};
use custom_packs::expand_user_path;
pub use custom_packs::{
    CustomLanguageOptions, MAX_PACK_ZIP_FILES, MAX_PACK_ZIP_UNCOMPRESSED_BYTES,
    add_custom_language, add_custom_language_with_options, install_language_pack_from_path,
    install_language_pack_from_path_with_limits, load_installed_languages,
    load_installed_languages_with_warnings,
};
pub use script_detect::{
    AUTO_PROBE_CORE_SCRIPTS, AUTO_PROBE_EXTRA_SCRIPTS, canonical_detected_lang_code,
    canonical_detected_lang_code_with_hint, count_script_chars, count_script_chars_for,
    detect_non_v6_script_from_text, detect_non_v6_script_from_text_with_min, is_auto_language,
    list_installed_auto_probe_candidates, list_installed_auto_probe_candidates_partitioned,
    map_hint_to_probe_script,
};

const MAX_MODEL_DOWNLOAD_BYTES: u64 = 128 * 1024 * 1024;

/// Normalized representation of a user's `--lang` / `PDF2CSV_LANG` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageSpec {
    pub raw: String,
    pub codes: Vec<String>,
}

impl LanguageSpec {
    /// Return the first resolved language code, defaulting to `"en"`.
    pub fn primary(&self) -> &str {
        self.codes.first().map(String::as_str).unwrap_or("en")
    }
}

/// Concrete ONNX recognition & detection configuration resolved for a [`LanguageSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedOcrLanguage {
    pub lang_rec: String,
    pub ocr_version: Option<String>,
    pub model_type: Option<String>,
    pub rec_model_spec: Option<PinnedModelFile>,
    pub keys_spec: Option<PinnedModelFile>,
    pub det_model_spec: PinnedModelFile,
    pub model_path: Option<PathBuf>,
    pub keys_path: Option<PathBuf>,
    pub det_model_path: Option<PathBuf>,
    pub rec_img_shape: Option<(usize, usize, usize)>,
    pub rec_pad_mode: RecPadMode,
    pub rtl: bool,
    pub external_model_code: Option<String>,
    pub model_root_dir: PathBuf,
    pub pack: Option<LanguagePack>,
    pub warnings: Vec<String>,
}

/// Inventory record returned by [`list_languages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageStatus {
    pub code: String,
    pub name: String,
    pub source: LanguageSource,
    pub aliases: Vec<String>,
    pub rapidocr_target: String,
    pub installed: bool,
    pub model_file: Option<PathBuf>,
    pub size_bytes: u64,
    pub rtl: bool,
    pub description: String,
}

/// Merged view of built-in, user-installed, and in-process registered languages.
#[derive(Debug, Clone)]
pub struct LanguageRegistry {
    pub packs: HashMap<String, LanguagePack>,
    pub order: Vec<String>,
    pub aliases: HashMap<String, String>,
}

static REGISTERED_PACKS: OnceLock<RwLock<Vec<LanguagePack>>> = OnceLock::new();

fn registered_packs_lock() -> &'static RwLock<Vec<LanguagePack>> {
    REGISTERED_PACKS.get_or_init(|| RwLock::new(Vec::new()))
}

/// Return the root directory where language packs and RapidOCR ONNX models are stored.
///
/// Honors explicit `lang_dir`, then `PDF2CSV_LANG_DIR`, then
/// `<data_dir>/pdf-to-csv-table-extractor-rust/languages`.
pub fn get_languages_dir(lang_dir: Option<&Path>) -> PathBuf {
    resolve_languages_dir(lang_dir)
}

/// Register a custom [`LanguagePack`] in-process (highest resolution precedence).
///
/// # Panics
/// Panics if `pack.code` or `pack.rec_img_shape` is invalid; use [`try_register_language`] for fallible registration.
pub fn register_language(pack: LanguagePack) {
    try_register_language(pack).expect("invalid LanguagePack passed to register_language");
}

/// Fallibly register a custom [`LanguagePack`] in-process (highest resolution precedence).
pub fn try_register_language(pack: LanguagePack) -> Result<LanguagePack> {
    let code = catalog::normalize_code(&pack.code);
    if !catalog::is_valid_pack_code(&code) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Invalid language code {:?}. Use lowercase letters, digits, '_' or '-'.",
            pack.code
        )));
    }
    let valid_rec_img_shape = pack
        .rec_img_shape
        .map(catalog::validate_rec_img_shape)
        .transpose()?;
    let normalized = LanguagePack {
        code: code.clone(),
        name: if pack.name.trim().is_empty() {
            code.clone()
        } else {
            pack.name
        },
        aliases: pack
            .aliases
            .into_iter()
            .map(|a| a.trim().to_ascii_lowercase())
            .filter(|a| !a.is_empty())
            .collect(),
        source: LanguageSource::Registered,
        rapidocr_lang: pack
            .rapidocr_lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_uppercase),
        model_path: pack.model_path,
        keys_path: pack.keys_path,
        det_model_path: pack.det_model_path,
        rec_img_shape: valid_rec_img_shape,
        rec_pad_mode: pack.rec_pad_mode,
        rtl: pack.rtl,
        description: pack.description,
        pack_dir: pack.pack_dir,
    };

    let mut guard = registered_packs_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.iter_mut().find(|p| p.code == normalized.code) {
        *existing = normalized.clone();
    } else {
        guard.push(normalized.clone());
    }
    drop(guard);
    crate::ocr::clear_shared_ocr_cache();
    Ok(normalized)
}

/// Remove an in-process registered language pack; returns `true` if one was removed.
pub fn unregister_language(code: &str) -> bool {
    let key = catalog::normalize_code(code);
    let mut guard = registered_packs_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let before = guard.len();
    guard.retain(|p| p.code != key);
    let removed = guard.len() != before;
    drop(guard);
    if removed {
        crate::ocr::clear_shared_ocr_cache();
    }
    removed
}

/// Build the merged language registry respecting source precedence:
/// built-in < user-installed `<lang_dir>/packs/` < in-process registered.
pub fn get_language_registry(lang_dir: Option<&Path>) -> LanguageRegistry {
    let mut packs: HashMap<String, LanguagePack> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut aliases: HashMap<String, String> = HashMap::new();

    let mut apply = |pack: LanguagePack| {
        if !packs.contains_key(&pack.code) {
            order.push(pack.code.clone());
        }
        aliases.insert(pack.code.clone(), pack.code.clone());
        for alias in &pack.aliases {
            aliases.insert(alias.to_ascii_lowercase(), pack.code.clone());
        }
        packs.insert(pack.code.clone(), pack);
    };

    for pack in builtin_packs() {
        apply(pack);
    }
    for pack in load_installed_languages(lang_dir) {
        apply(pack);
    }
    let snapshot: Vec<LanguagePack> = {
        let guard = registered_packs_lock()
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    for pack in snapshot {
        apply(pack);
    }

    LanguageRegistry {
        packs,
        order,
        aliases,
    }
}

fn parse_language_tokens(
    raw_input: Option<&str>,
    alias_map: &HashMap<String, String>,
) -> LanguageSpec {
    let raw = raw_input.unwrap_or("en").trim();
    if raw.is_empty() {
        return LanguageSpec {
            raw: "en".to_owned(),
            codes: vec!["en".to_owned()],
        };
    }

    let mut codes = Vec::new();
    for part in raw.split([',', '+', ';']) {
        let tok = part.trim().to_ascii_lowercase();
        if tok.is_empty() {
            continue;
        }
        let underscored = tok.replace('-', "_");
        let canonical = alias_map
            .get(&tok)
            .or_else(|| alias_map.get(&underscored))
            .cloned()
            .unwrap_or(tok);
        if !codes.contains(&canonical) {
            codes.push(canonical);
        }
    }

    if codes.is_empty() {
        codes.push("en".to_owned());
    }
    LanguageSpec {
        raw: raw.to_owned(),
        codes,
    }
}

/// Parse flexible language strings like `"en"`, `"de"`, `"ru+en"`, `"german"`, or custom codes.
pub fn parse_language_spec(raw: Option<&str>, lang_dir: Option<&Path>) -> Result<LanguageSpec> {
    if let Some(text) = raw
        && text.contains('\0')
    {
        return Err(PdfToCsvError::InvalidConfig(
            "language specification must not contain NUL bytes".to_owned(),
        ));
    }
    let reg = get_language_registry(lang_dir);
    Ok(parse_language_tokens(raw, &reg.aliases))
}

/// Return `true` if the resolved primary language pack is right-to-left.
pub fn is_rtl_language(code: &str) -> bool {
    is_rtl_language_in_dir(code, None)
}

/// Return `true` if the resolved primary language pack (including custom packs in `lang_dir`) is RTL.
pub fn is_rtl_language_in_dir(code: &str, lang_dir: Option<&Path>) -> bool {
    if is_auto_language(code) {
        return false;
    }
    let reg = get_language_registry(lang_dir);
    let spec = parse_language_tokens(Some(code), &reg.aliases);
    for c in spec
        .codes
        .iter()
        .filter(|c| c.as_str() != "en")
        .chain(spec.codes.iter().filter(|c| c.as_str() == "en"))
    {
        if let Some(pack) = reg.packs.get(c) {
            return pack.rtl;
        }
    }
    false
}

fn cached_det_path(rapid_dir: &Path) -> Option<PathBuf> {
    let p = rapid_dir.join(PP_OCRV6_DET_SMALL.filename);
    p.is_file().then_some(p)
}

/// Resolve an already-parsed [`LanguageSpec`] into ONNX model routes, cached paths, and warnings.
pub fn resolve_ocr_language(
    spec: &LanguageSpec,
    lang_dir: Option<&Path>,
) -> Result<ResolvedOcrLanguage> {
    let reg = get_language_registry(lang_dir);
    let managed_rapid_dir = get_languages_dir(lang_dir).join("rapidocr");
    let cached_det = cached_det_path(&managed_rapid_dir);

    if is_auto_language(&spec.raw) || (spec.codes.len() == 1 && is_auto_language(&spec.codes[0])) {
        let route = rapidocr_route_for_lang("EN").expect("EN route must exist");
        let cached_rec = managed_rapid_dir.join(route.model.filename);
        return Ok(ResolvedOcrLanguage {
            lang_rec: "EN".to_owned(),
            ocr_version: Some(route.ocr_version.to_owned()),
            model_type: Some(route.model_type.to_owned()),
            rec_model_spec: Some(route.model),
            keys_spec: None,
            det_model_spec: PP_OCRV6_DET_SMALL,
            model_path: cached_rec.is_file().then_some(cached_rec),
            keys_path: None,
            det_model_path: cached_det,
            rec_img_shape: None,
            rec_pad_mode: RecPadMode::Zero,
            rtl: false,
            external_model_code: None,
            model_root_dir: managed_rapid_dir,
            pack: reg.packs.get("en").cloned(),
            warnings: Vec::new(),
        });
    }

    let mut warnings = Vec::new();
    for code in spec
        .codes
        .iter()
        .filter(|c| c.as_str() != "en")
        .chain(spec.codes.iter().filter(|c| c.as_str() == "en"))
    {
        let pack = reg.packs.get(code);

        // 1. Custom ONNX recognition model from a registered or installed pack.
        if let Some(p) = pack
            && let Some(model_path) = &p.model_path
        {
            if !model_path.is_file() {
                warnings.push(format!(
                    "Language pack {:?} references missing ONNX model {}.",
                    p.code,
                    model_path.display()
                ));
                continue;
            }
            let custom_lang_rec = p
                .rapidocr_lang
                .as_deref()
                .filter(|r| validate_rapidocr_lang_name(r).is_ok())
                .unwrap_or("EN")
                .to_owned();
            return Ok(ResolvedOcrLanguage {
                lang_rec: custom_lang_rec,
                ocr_version: None,
                model_type: None,
                rec_model_spec: None,
                keys_spec: None,
                det_model_spec: PP_OCRV6_DET_SMALL,
                model_path: Some(model_path.clone()),
                keys_path: p.keys_path.clone(),
                det_model_path: p.det_model_path.clone().or(cached_det),
                rec_img_shape: p.rec_img_shape,
                rec_pad_mode: p.rec_pad_mode,
                rtl: p.rtl,
                external_model_code: None,
                model_root_dir: managed_rapid_dir,
                pack: Some(p.clone()),
                warnings,
            });
        }

        // 2. Built-in external verified ONNX model (Hebrew SVTRv2 INT8 CTC).
        if let Some(p) = pack
            && let Some(ext) = external_builtin_model(&p.code)
        {
            let m_path = managed_rapid_dir.join(ext.model.filename);
            let k_path = managed_rapid_dir.join(ext.keys.filename);
            let both_cached = m_path.is_file() && k_path.is_file();
            return Ok(ResolvedOcrLanguage {
                lang_rec: "EN".to_owned(),
                ocr_version: None,
                model_type: None,
                rec_model_spec: Some(ext.model),
                keys_spec: Some(ext.keys),
                det_model_spec: PP_OCRV6_DET_SMALL,
                model_path: both_cached.then_some(m_path),
                keys_path: both_cached.then_some(k_path),
                det_model_path: p.det_model_path.clone().or(cached_det),
                rec_img_shape: None,
                rec_pad_mode: ext.rec_pad_mode,
                rtl: p.rtl,
                external_model_code: Some(p.code.clone()),
                model_root_dir: managed_rapid_dir,
                pack: Some(p.clone()),
                warnings,
            });
        }

        // 3. Built-in RapidOCR `LangRec` route.
        let enum_name = pack
            .and_then(|p| p.rapidocr_lang.as_deref())
            .map(str::to_ascii_uppercase)
            .unwrap_or_else(|| code.to_ascii_uppercase());
        if let Some(route) = rapidocr_route_for_lang(&enum_name) {
            let cached_rec = managed_rapid_dir.join(route.model.filename);
            return Ok(ResolvedOcrLanguage {
                lang_rec: route.lang_rec.to_owned(),
                ocr_version: Some(route.ocr_version.to_owned()),
                model_type: Some(route.model_type.to_owned()),
                rec_model_spec: Some(route.model),
                keys_spec: None,
                det_model_spec: PP_OCRV6_DET_SMALL,
                model_path: cached_rec.is_file().then_some(cached_rec),
                keys_path: pack.and_then(|p| p.keys_path.clone()),
                det_model_path: pack.and_then(|p| p.det_model_path.clone()).or(cached_det),
                rec_img_shape: pack.and_then(|p| p.rec_img_shape),
                rec_pad_mode: pack.map_or(RecPadMode::Zero, |p| p.rec_pad_mode),
                rtl: pack.is_some_and(|p| p.rtl),
                external_model_code: None,
                model_root_dir: managed_rapid_dir,
                pack: pack.cloned(),
                warnings,
            });
        }
    }

    warnings.push(format!(
        "Language {:?} is not built into RapidOCR; falling back to English. \
         Install a custom ONNX language pack with \
         `pdf2csv-tables languages add {} --model <rec.onnx> [--dict <keys.txt>]` \
         or run `pdf2csv-tables languages` to list available languages.",
        spec.raw,
        spec.primary()
    ));

    let en_route = rapidocr_route_for_lang("EN").expect("EN route must exist");
    let cached_en = managed_rapid_dir.join(en_route.model.filename);
    Ok(ResolvedOcrLanguage {
        lang_rec: "EN".to_owned(),
        ocr_version: Some(en_route.ocr_version.to_owned()),
        model_type: Some(en_route.model_type.to_owned()),
        rec_model_spec: Some(en_route.model),
        keys_spec: None,
        det_model_spec: PP_OCRV6_DET_SMALL,
        model_path: cached_en.is_file().then_some(cached_en),
        keys_path: None,
        det_model_path: cached_det,
        rec_img_shape: None,
        rec_pad_mode: RecPadMode::Zero,
        rtl: false,
        external_model_code: None,
        model_root_dir: managed_rapid_dir,
        pack: reg.packs.get("en").cloned(),
        warnings,
    })
}

/// Parse `ocr_lang` and resolve its OCR configuration in one step.
pub fn resolve_ocr_language_by_name(
    ocr_lang: Option<&str>,
    lang_dir: Option<&Path>,
) -> Result<ResolvedOcrLanguage> {
    let spec = parse_language_spec(ocr_lang, lang_dir)?;
    resolve_ocr_language(&spec, lang_dir)
}

pub(crate) fn ensure_pinned_model_file(
    target_dir: &Path,
    spec: PinnedModelFile,
    offline: Option<bool>,
) -> Result<PathBuf> {
    let dest = target_dir.join(spec.filename);
    let dest_exists = dest.is_file();
    if dest_exists && sha256_file(&dest)? == spec.sha256 {
        return Ok(dest);
    }
    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    if effective_offline {
        let reason = if dest_exists {
            "failed SHA-256 verification"
        } else {
            "is not cached"
        };
        return Err(PdfToCsvError::OfflineBlocked(format!(
            "OCR model {} {reason} at {} and offline mode is enabled. \
             Run `pdf2csv-tables languages install <lang>` online first.",
            spec.filename,
            dest.display()
        )));
    }
    let _lock = acquire_path_lock(&dest)?;
    if dest.is_file() && sha256_file(&dest)? == spec.sha256 {
        return Ok(dest);
    }
    fs::create_dir_all(target_dir)?;
    download_verified_https_with_options_unlocked(
        spec.url,
        &dest,
        spec.sha256,
        MAX_MODEL_DOWNLOAD_BYTES,
        Some(false),
    )
}

/// Ensure a built-in external ONNX model (e.g. Hebrew `SVTRv2`) and its charset are cached & verified.
pub fn ensure_external_builtin_model(
    code: &str,
    lang_dir: Option<&Path>,
    offline: Option<bool>,
) -> Result<(PathBuf, PathBuf)> {
    let spec = external_builtin_model(code).ok_or_else(|| {
        PdfToCsvError::InvalidConfig(format!(
            "Unknown external built-in language model: {code:?}"
        ))
    })?;
    let target_dir = get_languages_dir(lang_dir).join("rapidocr");
    let model_path = ensure_pinned_model_file(&target_dir, spec.model, offline)?;
    let keys_path = ensure_pinned_model_file(&target_dir, spec.keys, offline)?;
    Ok((model_path, keys_path))
}

/// Download and verify a built-in language model (or install a local folder/`.zip` pack).
pub fn install_language(
    lang: &str,
    lang_dir: Option<&Path>,
    include_base_models: bool,
) -> Result<Vec<PathBuf>> {
    install_language_with_offline(lang, lang_dir, include_base_models, None)
}

/// Deterministic variant of [`install_language`] accepting an explicit `offline` override
/// so callers and parallel tests never mutate process-wide environment variables.
pub fn install_language_with_offline(
    lang: &str,
    lang_dir: Option<&Path>,
    include_base_models: bool,
    offline: Option<bool>,
) -> Result<Vec<PathBuf>> {
    if is_auto_language(lang) {
        return Err(PdfToCsvError::InvalidConfig(
            "Cannot install 'auto' directly — specify concrete language codes to pre-download, \
             e.g. `pdf2csv-tables languages install de ru he ar ja`."
                .to_owned(),
        ));
    }

    // Check known language codes/aliases BEFORE CWD paths so a stray `./en` or `./de` file
    // never shadows built-in language installation.
    let reg = get_language_registry(lang_dir);
    let clean_key = catalog::normalize_code(lang);
    let looks_like_path = lang.contains('/')
        || lang.contains('\\')
        || lang.starts_with('.')
        || lang.to_ascii_lowercase().ends_with(".zip");
    if looks_like_path || !reg.aliases.contains_key(&clean_key) {
        let maybe_path = expand_user_path(Path::new(lang));
        if fs::symlink_metadata(&maybe_path).is_ok() {
            let installed_pack = install_language_pack_from_path(&maybe_path, lang_dir)?;
            return Ok(installed_pack.pack_dir.into_iter().collect());
        }
    }

    let resolved = resolve_ocr_language_by_name(Some(lang), lang_dir)?;
    let rapid_dir = get_languages_dir(lang_dir).join("rapidocr");
    let mut downloaded = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |path: PathBuf| {
        if seen.insert(path.clone()) {
            downloaded.push(path);
        }
    };

    if let Some(pack) = &resolved.pack
        && let Some(model_path) = &pack.model_path
    {
        push_unique(model_path.clone());
        if include_base_models && pack.det_model_path.is_none() {
            let det_path = ensure_pinned_model_file(&rapid_dir, PP_OCRV6_DET_SMALL, offline)?;
            push_unique(det_path);
        }
        return Ok(downloaded);
    }
    if !resolved.warnings.is_empty() {
        return Err(PdfToCsvError::InvalidConfig(resolved.warnings.join(" ")));
    }

    if let Some(ext_code) = resolved.external_model_code.as_deref() {
        let (ext_model, ext_keys) = ensure_external_builtin_model(ext_code, lang_dir, offline)?;
        push_unique(ext_model);
        push_unique(ext_keys);
    } else if let Some(rec_spec) = resolved.rec_model_spec {
        let rec_path = ensure_pinned_model_file(&rapid_dir, rec_spec, offline)?;
        push_unique(rec_path);
    } else {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "No downloadable RapidOCR ONNX model found for language {lang:?}."
        )));
    }

    if include_base_models {
        let det_path = ensure_pinned_model_file(&rapid_dir, PP_OCRV6_DET_SMALL, offline)?;
        push_unique(det_path);
    }

    Ok(downloaded)
}

/// Remove an installed custom pack, registered override, or cached RapidOCR model for `code`.
pub fn remove_language(code: &str, lang_dir: Option<&Path>) -> Result<bool> {
    Ok(remove_language_with_warnings(code, lang_dir)?.0)
}

/// Variant of [`remove_language`] returning `(removed, warnings)` (e.g. when removing a model
/// shared by multiple built-in languages).
pub fn remove_language_with_warnings(
    code: &str,
    lang_dir: Option<&Path>,
) -> Result<(bool, Vec<String>)> {
    if code.contains("..") || code.contains('/') || code.contains('\\') || code.contains('\0') {
        return Err(PdfToCsvError::Security(format!(
            "Invalid language code {code:?}: path separators and traversal are not allowed."
        )));
    }

    let reg = get_language_registry(lang_dir);
    let clean = catalog::normalize_code(code);
    let canonical = reg.aliases.get(&clean).cloned().unwrap_or(clean);

    if !catalog::is_valid_pack_code(&canonical) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Invalid language code {code:?}. Use lowercase letters, digits, '_' or '-'."
        )));
    }

    let mut removed = false;
    let mut warnings = Vec::new();
    let packs_root = get_languages_dir(lang_dir).join("packs");
    let pack_dir = packs_root.join(&canonical);
    if pack_dir.is_dir() {
        fs::remove_dir_all(&pack_dir)?;
        removed = true;
    }

    if unregister_language(&canonical) {
        removed = true;
    }

    let rapid_dir = get_languages_dir(lang_dir).join("rapidocr");
    if let Some(ext) = external_builtin_model(&canonical) {
        for fname in [ext.model.filename, ext.keys.filename] {
            let p = rapid_dir.join(fname);
            if p.is_file() && crate::download::remove_file_with_retry(&p)? {
                removed = true;
            }
        }
    }

    if let Some(pack) = reg.packs.get(&canonical)
        && let Some(lang_rec) = pack.rapidocr_lang.as_deref()
        && let Some(route) = rapidocr_route_for_lang(lang_rec)
    {
        let model_file = rapid_dir.join(route.model.filename);
        if model_file.is_file() {
            let shared_others: Vec<String> = builtin_packs()
                .into_iter()
                .filter(|p| p.rapidocr_lang.as_deref() == Some(lang_rec) && p.code != canonical)
                .map(|p| p.code)
                .collect();
            if !shared_others.is_empty() {
                let preview = shared_others
                    .iter()
                    .take(6)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                let suffix = if shared_others.len() > 6 { "..." } else { "" };
                warnings.push(format!(
                    "Removing cached RapidOCR {lang_rec} model for {canonical:?} also removes the shared model used by: {preview}{suffix}"
                ));
            }
            if crate::download::remove_file_with_retry(&model_file)? {
                removed = true;
            }
        }
    }

    if removed {
        crate::ocr::clear_shared_ocr_cache();
    }
    Ok((removed, warnings))
}

fn dir_size_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return fs::metadata(path).map_or(0, |m| m.len());
    }
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if entry.file_type().is_ok_and(|ft| ft.is_symlink()) {
            continue;
        }
        if p.is_dir() {
            total = total.saturating_add(dir_size_bytes(&p));
        } else if p.is_file() {
            total = total.saturating_add(fs::metadata(&p).map_or(0, |m| m.len()));
        }
    }
    total
}

/// Return full status inventory for all built-in, user-installed, and registered languages.
pub fn list_languages(lang_dir: Option<&Path>) -> Vec<LanguageStatus> {
    let reg = get_language_registry(lang_dir);
    let rapid_dir = get_languages_dir(lang_dir).join("rapidocr");
    let mut statuses = Vec::with_capacity(reg.order.len());

    for code in &reg.order {
        let Some(pack) = reg.packs.get(code) else {
            continue;
        };
        let mut rapid_target = "custom".to_owned();
        let mut installed = false;
        let mut model_file = None;
        let mut size_bytes = 0u64;

        if let Some(mp) = &pack.model_path {
            let fname = mp
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.onnx");
            rapid_target = format!("custom: {fname}");
            installed = mp.is_file();
            if installed {
                model_file = Some(mp.clone());
            }
            if let Some(pdir) = &pack.pack_dir
                && pdir.is_dir()
            {
                size_bytes = dir_size_bytes(pdir);
            } else if installed {
                size_bytes = fs::metadata(mp).map_or(0, |m| m.len());
            }
        } else if let Some(ext) = external_builtin_model(&pack.code) {
            rapid_target = ext.target_label.to_owned();
            let mp = rapid_dir.join(ext.model.filename);
            let kp = rapid_dir.join(ext.keys.filename);
            if mp.is_file() && kp.is_file() {
                installed = true;
                size_bytes = fs::metadata(&mp).map_or(0, |m| m.len())
                    + fs::metadata(&kp).map_or(0, |m| m.len());
                model_file = Some(mp);
            }
        } else if let Some(lang_rec) = pack.rapidocr_lang.as_deref() {
            rapid_target = lang_rec.to_owned();
            if let Some(route) = rapidocr_route_for_lang(lang_rec) {
                let mp = rapid_dir.join(route.model.filename);
                if mp.is_file() {
                    installed = true;
                    size_bytes = fs::metadata(&mp).map_or(0, |m| m.len());
                    model_file = Some(mp);
                }
            }
        }

        statuses.push(LanguageStatus {
            code: pack.code.clone(),
            name: if pack.name.is_empty() {
                pack.code.clone()
            } else {
                pack.name.clone()
            },
            source: pack.source,
            aliases: pack.aliases.clone(),
            rapidocr_target: rapid_target,
            installed,
            model_file,
            size_bytes,
            rtl: pack.rtl,
            description: pack.description.clone(),
        });
    }
    statuses
}
