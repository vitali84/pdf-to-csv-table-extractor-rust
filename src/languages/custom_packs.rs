use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};

use serde_json::Value;
use zip::ZipArchive;

use crate::error::{PdfToCsvError, Result};

use super::catalog::{
    LanguagePack, LanguageSource, RecPadMode, is_valid_pack_code, normalize_code,
    validate_rapidocr_lang_name,
};
use super::get_languages_dir;

/// Maximum entries permitted in a user-provided custom language pack `.zip`.
pub const MAX_PACK_ZIP_FILES: usize = 64;

/// Maximum cumulative uncompressed payload permitted when extracting a pack `.zip` (512 MiB).
pub const MAX_PACK_ZIP_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;

const EXTRACT_CHUNK_BYTES: usize = 64 * 1024;

/// Full options for [`add_custom_language_with_options`].
#[derive(Debug, Clone)]
pub struct CustomLanguageOptions<'a> {
    pub name: Option<&'a str>,
    pub aliases: &'a [&'a str],
    pub model_path: Option<&'a Path>,
    pub keys_path: Option<&'a Path>,
    pub det_model_path: Option<&'a Path>,
    pub rec_img_shape: Option<(usize, usize, usize)>,
    pub rapidocr_lang: Option<&'a str>,
    pub rec_pad_mode: RecPadMode,
    pub rtl: bool,
    pub description: Option<&'a str>,
    pub copy_files: bool,
    pub lang_dir: Option<&'a Path>,
}

impl Default for CustomLanguageOptions<'_> {
    fn default() -> Self {
        Self {
            name: None,
            aliases: &[],
            model_path: None,
            keys_path: None,
            det_model_path: None,
            rec_img_shape: None,
            rapidocr_lang: None,
            rec_pad_mode: RecPadMode::Zero,
            rtl: false,
            description: None,
            copy_files: true,
            lang_dir: None,
        }
    }
}

pub(crate) fn expand_user_path(raw: &Path) -> PathBuf {
    let raw_str = raw.to_string_lossy();
    if raw_str == "~"
        && let Ok(home) = etcetera::home_dir()
    {
        return home;
    }
    if let Some(rest) = raw_str
        .strip_prefix("~/")
        .or_else(|| raw_str.strip_prefix("~\\"))
        && let Ok(home) = etcetera::home_dir()
    {
        return home.join(rest);
    }
    raw.to_path_buf()
}

/// Reject any symlinks anywhere inside `root` without following links.
pub(crate) fn ensure_no_symlinks_in_tree(root: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(root)?;
    if meta.file_type().is_symlink() {
        return Err(PdfToCsvError::Security(format!(
            "Symlinks are not allowed in language pack directory: {}",
            root.display()
        )));
    }
    if !meta.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            return Err(PdfToCsvError::Security(format!(
                "Symlinks are not allowed in language pack directory: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            ensure_no_symlinks_in_tree(&path)?;
        }
    }
    Ok(())
}

/// Atomically swap `staged_dir` into `dst_dir`, rolling back on failure.
pub(crate) fn swap_directory_atomically(staged_dir: &Path, dst_dir: &Path) -> Result<()> {
    let mut backup_dir: Option<PathBuf> = None;
    if dst_dir.exists() {
        let parent = dst_dir.parent().ok_or_else(|| {
            PdfToCsvError::InvalidConfig("pack directory must have a parent".to_owned())
        })?;
        let bak_tmp = tempfile::Builder::new()
            .prefix(".pack_bak_")
            .tempdir_in(parent)?;
        let bak_path = bak_tmp.keep();
        let _ = fs::remove_dir(&bak_path);
        crate::download::rename_with_retry(dst_dir, &bak_path)?;
        backup_dir = Some(bak_path);
    }

    if let Err(err) = crate::download::rename_with_retry(staged_dir, dst_dir) {
        if let Some(bak) = &backup_dir
            && bak.exists()
            && !dst_dir.exists()
        {
            let _ = crate::download::rename_with_retry(bak, dst_dir);
        }
        return Err(err.into());
    }

    if let Some(bak) = backup_dir
        && bak.exists()
    {
        let _ = fs::remove_dir_all(bak);
    }
    Ok(())
}

fn validate_src_file(src: Option<&Path>, label: &str) -> Result<Option<PathBuf>> {
    let Some(raw) = src else {
        return Ok(None);
    };
    let expanded = expand_user_path(raw);
    let canon = fs::canonicalize(&expanded).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{label} file not found: {}", expanded.display()),
            )
        } else {
            err
        }
    })?;
    if !canon.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("{label} file not found: {}", canon.display()),
        )
        .into());
    }
    Ok(Some(canon))
}

/// Install a custom ONNX language pack into `<lang_dir>/packs/<code>/language.json`.
pub fn add_custom_language(
    code: &str,
    model: &Path,
    dict: &Path,
    det: Option<&Path>,
    rtl: bool,
    lang_dir: Option<&Path>,
) -> Result<LanguagePack> {
    add_custom_language_with_options(
        code,
        CustomLanguageOptions {
            model_path: Some(model),
            keys_path: Some(dict),
            det_model_path: det,
            rtl,
            lang_dir,
            ..Default::default()
        },
    )
}

/// Install a custom language pack with full optional metadata and RapidOCR routing overrides.
pub fn add_custom_language_with_options(
    code: &str,
    opts: CustomLanguageOptions<'_>,
) -> Result<LanguagePack> {
    let clean_code = normalize_code(code);
    if !is_valid_pack_code(&clean_code) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Invalid language code {code:?}. Use lowercase letters, digits, '_' or '-'."
        )));
    }

    if !opts.copy_files {
        return Err(PdfToCsvError::InvalidConfig(
            "`copy_files=false` is unsupported because installed language packs must keep all \
             referenced model/dictionary files contained inside their pack directory."
                .to_owned(),
        ));
    }

    if opts.model_path.is_none() && opts.rapidocr_lang.is_none() {
        return Err(PdfToCsvError::InvalidConfig(
            "Provide either `model_path` (path to a custom RapidOCR/PaddleOCR `.onnx` \
             recognition model) or `rapidocr_lang` (a built-in RapidOCR script like 'LATIN')."
                .to_owned(),
        ));
    }

    let normalized_rapidocr = match opts.rapidocr_lang {
        Some(raw) if !raw.trim().is_empty() => Some(validate_rapidocr_lang_name(raw)?),
        _ => None,
    };
    let valid_rec_img_shape = opts
        .rec_img_shape
        .map(super::catalog::validate_rec_img_shape)
        .transpose()?;

    // Validate all source files BEFORE creating any directories on disk.
    let valid_model = validate_src_file(opts.model_path, "ONNX recognition model")?;
    let valid_keys = validate_src_file(opts.keys_path, "Character dictionary")?;
    let valid_det = validate_src_file(opts.det_model_path, "ONNX detection model")?;

    let packs_root = get_languages_dir(opts.lang_dir).join("packs");
    fs::create_dir_all(&packs_root)?;
    let canon_packs_root = fs::canonicalize(&packs_root)?;
    let pack_dir = canon_packs_root.join(&clean_code);

    let staging_temp = tempfile::Builder::new()
        .prefix(&format!(".{clean_code}_add_"))
        .tempdir_in(&canon_packs_root)?;
    let staged_dir = staging_temp.path().join(&clean_code);
    fs::create_dir_all(&staged_dir)?;

    let mut used_names: HashSet<String> = HashSet::from(["language.json".to_owned()]);
    let mut stage_file = |src_opt: Option<&Path>, prefix: &str| -> Result<Option<PathBuf>> {
        let Some(src_path) = src_opt else {
            return Ok(None);
        };
        let base_name = src_path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty())
            .unwrap_or("asset.bin");
        let mut target_name = base_name.to_owned();
        while used_names.contains(&target_name) {
            target_name = format!("{prefix}_{target_name}");
        }
        used_names.insert(target_name.clone());
        fs::copy(src_path, staged_dir.join(&target_name))?;
        Ok(Some(pack_dir.join(target_name)))
    };

    let staged_model = stage_file(valid_model.as_deref(), "rec")?;
    let staged_keys = stage_file(valid_keys.as_deref(), "keys")?;
    let staged_det = stage_file(valid_det.as_deref(), "det")?;

    let display_name = opts
        .name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&clean_code)
        .to_owned();
    let aliases: Vec<String> = opts
        .aliases
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut pack = LanguagePack {
        code: clean_code,
        name: display_name,
        aliases,
        source: LanguageSource::Installed,
        rapidocr_lang: normalized_rapidocr,
        model_path: staged_model,
        keys_path: staged_keys,
        det_model_path: staged_det,
        rec_img_shape: valid_rec_img_shape,
        rec_pad_mode: opts.rec_pad_mode,
        rtl: opts.rtl,
        description: opts.description.unwrap_or("").trim().to_owned(),
        pack_dir: Some(pack_dir.clone()),
    };

    let json_val = pack.to_json_value(Some(&pack_dir));
    let mut serialized = serde_json::to_string_pretty(&json_val).map_err(|err| {
        PdfToCsvError::InvalidConfig(format!("failed to serialize language.json: {err}"))
    })?;
    serialized.push('\n');
    fs::write(staged_dir.join("language.json"), serialized.as_bytes())?;

    swap_directory_atomically(&staged_dir, &pack_dir)?;
    crate::ocr::clear_shared_ocr_cache();
    let canon_pack_dir = fs::canonicalize(&pack_dir).unwrap_or(pack_dir);
    pack.pack_dir = Some(canon_pack_dir.clone());
    if let Some(p) = &mut pack.model_path
        && let Some(fname) = p.file_name().map(PathBuf::from)
    {
        *p = canon_pack_dir.join(fname);
    }
    if let Some(p) = &mut pack.keys_path
        && let Some(fname) = p.file_name().map(PathBuf::from)
    {
        *p = canon_pack_dir.join(fname);
    }
    if let Some(p) = &mut pack.det_model_path
        && let Some(fname) = p.file_name().map(PathBuf::from)
    {
        *p = canon_pack_dir.join(fname);
    }

    Ok(pack)
}

fn sanitize_zip_entry_rel_path(raw: &str, is_dir: bool) -> Result<Option<PathBuf>> {
    if raw.contains('\0') {
        return Err(PdfToCsvError::Security(format!(
            "Unsafe NUL path in language pack archive: {raw:?}"
        )));
    }
    if raw.starts_with('/')
        || raw.starts_with('\\')
        || (raw.len() >= 2 && raw.as_bytes()[1] == b':')
    {
        return Err(PdfToCsvError::Security(format!(
            "Unsafe path in language pack archive: {raw:?}"
        )));
    }

    let mut rel = PathBuf::new();
    for seg in raw.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                return Err(PdfToCsvError::Security(format!(
                    "Unsafe path in language pack archive: {raw:?}"
                )));
            }
            part => {
                let comp = Path::new(part).components().next();
                if matches!(comp, Some(Component::Normal(_))) {
                    rel.push(part);
                } else {
                    return Err(PdfToCsvError::Security(format!(
                        "Unsafe path in language pack archive: {raw:?}"
                    )));
                }
            }
        }
    }

    if rel.as_os_str().is_empty() {
        if is_dir {
            return Ok(None);
        }
        return Err(PdfToCsvError::Security(format!(
            "Unsafe path in language pack archive: {raw:?}"
        )));
    }
    Ok(Some(rel))
}

fn find_manifest_dirs(root: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    collect_manifests_recursive(root, 0, &mut found)?;
    found.sort_by(|(depth_a, path_a), (depth_b, path_b)| {
        depth_a.cmp(depth_b).then_with(|| path_a.cmp(path_b))
    });
    Ok(found.into_iter().map(|(_, p)| p).collect())
}

fn collect_manifests_recursive(
    dir: &Path,
    depth: usize,
    out: &mut Vec<(usize, PathBuf)>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            return Err(PdfToCsvError::Security(format!(
                "Symlinks are not allowed in language pack directory: {}",
                path.display()
            )));
        }
        if ft.is_dir() {
            collect_manifests_recursive(&path, depth + 1, out)?;
        } else if ft.is_file() && entry.file_name() == "language.json" {
            out.push((depth, dir.to_path_buf()));
        }
    }
    Ok(())
}

fn copy_dir_no_symlinks(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let src_child = entry.path();
        if ft.is_symlink() {
            return Err(PdfToCsvError::Security(format!(
                "Symlinks are not allowed in language pack directory: {}",
                src_child.display()
            )));
        }
        let dst_child = dst.join(entry.file_name());
        if ft.is_dir() {
            copy_dir_no_symlinks(&src_child, &dst_child)?;
        } else if ft.is_file() {
            fs::copy(&src_child, &dst_child)?;
        }
    }
    Ok(())
}

fn extract_zip_pack_safely(
    src_path: &Path,
    work_root: &Path,
    max_zip_files: usize,
    max_zip_uncompressed_bytes: u64,
) -> Result<PathBuf> {
    let file = File::open(src_path)?;
    let mut zip = ZipArchive::new(BufReader::new(file)).map_err(|err| {
        PdfToCsvError::InvalidConfig(format!("invalid language pack zip archive: {err}"))
    })?;

    if zip.len() > max_zip_files {
        return Err(PdfToCsvError::Security(format!(
            "Language pack archive contains too many entries ({} > {max_zip_files}).",
            zip.len()
        )));
    }

    let mut total_declared: u64 = 0;
    let mut plan: Vec<(usize, Option<PathBuf>, bool)> = Vec::with_capacity(zip.len());
    for idx in 0..zip.len() {
        let entry = zip.by_index(idx).map_err(|err| {
            PdfToCsvError::Security(format!(
                "invalid or tampered language pack archive entry {idx}: {err}"
            ))
        })?;
        let is_symlink_mode = entry
            .unix_mode()
            .is_some_and(|mode| (mode & 0o170000) == 0o120000);
        if entry.is_symlink() || is_symlink_mode {
            let entry_label = String::from_utf8_lossy(entry.name_raw());
            return Err(PdfToCsvError::Security(format!(
                "Symlinks are not allowed in language pack archive: {entry_label}"
            )));
        }
        let raw_name = entry
            .name()
            .map_err(|err| {
                PdfToCsvError::Security(format!("Unsafe non-UTF8 path in language pack zip: {err}"))
            })?
            .into_owned();
        let rel = sanitize_zip_entry_rel_path(&raw_name, entry.is_dir())?;
        total_declared = total_declared.saturating_add(entry.size());
        if total_declared > max_zip_uncompressed_bytes {
            return Err(PdfToCsvError::Security(format!(
                "Language pack archive exceeds maximum uncompressed size limit ({} MiB).",
                max_zip_uncompressed_bytes / (1024 * 1024)
            )));
        }
        plan.push((idx, rel, entry.is_dir()));
    }

    let mut actual_uncompressed: u64 = 0;
    let mut buf = vec![0u8; EXTRACT_CHUNK_BYTES];
    for (idx, rel_opt, is_dir) in plan {
        let Some(rel) = rel_opt else {
            continue;
        };
        let target = work_root.join(&rel);
        if is_dir {
            fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut entry = zip.by_index(idx).map_err(|err| {
            PdfToCsvError::Security(format!("failed extracting zip entry {idx}: {err}"))
        })?;
        let mut out_file = File::create(&target)?;
        loop {
            let n = entry.read(&mut buf).map_err(|err| {
                PdfToCsvError::Security(format!(
                    "corrupted or forged stream in language pack archive: {err}"
                ))
            })?;
            if n == 0 {
                break;
            }
            actual_uncompressed = actual_uncompressed.saturating_add(n as u64);
            if actual_uncompressed > max_zip_uncompressed_bytes {
                return Err(PdfToCsvError::Security(format!(
                    "Language pack archive exceeds maximum uncompressed size limit ({} MiB).",
                    max_zip_uncompressed_bytes / (1024 * 1024)
                )));
            }
            out_file.write_all(&buf[..n])?;
        }
    }

    ensure_no_symlinks_in_tree(work_root)?;
    let candidates = find_manifest_dirs(work_root)?;
    candidates.into_iter().next().ok_or_else(|| {
        PdfToCsvError::InvalidConfig(format!(
            "Archive {} does not contain a `language.json` file.",
            src_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("archive.zip")
        ))
    })
}

/// Install a custom language pack from a local folder or `.zip` containing `language.json`.
pub fn install_language_pack_from_path(
    source: &Path,
    lang_dir: Option<&Path>,
) -> Result<LanguagePack> {
    install_language_pack_from_path_with_limits(
        source,
        lang_dir,
        MAX_PACK_ZIP_FILES,
        MAX_PACK_ZIP_UNCOMPRESSED_BYTES,
    )
}

/// Install a custom language pack with explicit ZIP file/byte safety bounds (useful for tests).
pub fn install_language_pack_from_path_with_limits(
    source: &Path,
    lang_dir: Option<&Path>,
    max_zip_files: usize,
    max_zip_uncompressed_bytes: u64,
) -> Result<LanguagePack> {
    let expanded = expand_user_path(source);
    let src_meta = fs::symlink_metadata(&expanded).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("Language pack source not found: {}", expanded.display()),
            )
        } else {
            err
        }
    })?;
    if src_meta.file_type().is_symlink() {
        return Err(PdfToCsvError::Security(format!(
            "Symlinks are not allowed as language pack source: {}",
            expanded.display()
        )));
    }
    let src_path = fs::canonicalize(&expanded)?;

    let work_tmp = tempfile::Builder::new()
        .prefix("pdf2csv_langpack_")
        .tempdir()?;
    let work_root = fs::canonicalize(work_tmp.path())?;

    let is_zip = src_path.is_file()
        && src_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zip"));

    let pack_src_dir = if is_zip {
        extract_zip_pack_safely(
            &src_path,
            &work_root,
            max_zip_files,
            max_zip_uncompressed_bytes,
        )?
    } else if src_path.is_dir() {
        ensure_no_symlinks_in_tree(&src_path)?;
        if !src_path.join("language.json").is_file() {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "Directory {} does not contain a `language.json` file.",
                src_path.display()
            )));
        }
        src_path.clone()
    } else {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Expected a directory or .zip archive containing language.json, got: {}",
            src_path.display()
        )));
    };

    let manifest_text = fs::read_to_string(pack_src_dir.join("language.json"))?;
    let manifest_val: Value = serde_json::from_str(&manifest_text).map_err(|err| {
        PdfToCsvError::InvalidConfig(format!("Invalid JSON in `language.json`: {err}"))
    })?;

    let parsed = LanguagePack::from_json_value(
        &manifest_val,
        Some(&pack_src_dir),
        LanguageSource::Installed,
        true,
    )?;

    if parsed.model_path.is_none() && parsed.rapidocr_lang.is_none() {
        return Err(PdfToCsvError::InvalidConfig(
            "`language.json` must define at least one of `model_path` or `rapidocr_lang`."
                .to_owned(),
        ));
    }

    for (path_opt, label) in [
        (parsed.model_path.as_deref(), "model_path"),
        (parsed.keys_path.as_deref(), "keys_path"),
        (parsed.det_model_path.as_deref(), "det_model_path"),
    ] {
        if let Some(p) = path_opt
            && !p.is_file()
        {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Language pack missing {label}: {}", p.display()),
            )
            .into());
        }
    }

    let packs_root = get_languages_dir(lang_dir).join("packs");
    fs::create_dir_all(&packs_root)?;
    let canon_packs_root = fs::canonicalize(&packs_root)?;
    let dst_dir = canon_packs_root.join(&parsed.code);

    // Guard in-place reinstall when `source` already points to the installed pack directory.
    if fs::canonicalize(&pack_src_dir)? == dst_dir {
        return Ok(parsed);
    }

    let staging_tmp = tempfile::Builder::new()
        .prefix(&format!(".{}_inst_", parsed.code))
        .tempdir_in(&canon_packs_root)?;
    let staged_dir = staging_tmp.path().join(&parsed.code);
    copy_dir_no_symlinks(&pack_src_dir, &staged_dir)?;
    swap_directory_atomically(&staged_dir, &dst_dir)?;
    crate::ocr::clear_shared_ocr_cache();

    let installed_text = fs::read_to_string(dst_dir.join("language.json"))?;
    let installed_val: Value = serde_json::from_str(&installed_text).map_err(|err| {
        PdfToCsvError::InvalidConfig(format!("Invalid JSON in installed `language.json`: {err}"))
    })?;
    LanguagePack::from_json_value(
        &installed_val,
        Some(&dst_dir),
        LanguageSource::Installed,
        true,
    )
}

/// Load valid user-installed custom packs from `<lang_dir>/packs/*/language.json`.
pub fn load_installed_languages(lang_dir: Option<&Path>) -> Vec<LanguagePack> {
    load_installed_languages_with_warnings(lang_dir).0
}

/// Load user-installed custom packs and return `(packs, warnings)` for skipped invalid manifests.
pub fn load_installed_languages_with_warnings(
    lang_dir: Option<&Path>,
) -> (Vec<LanguagePack>, Vec<String>) {
    let packs_root = get_languages_dir(lang_dir).join("packs");
    if !packs_root.is_dir() {
        return (Vec::new(), Vec::new());
    }

    let Ok(entries) = fs::read_dir(&packs_root) else {
        return (Vec::new(), Vec::new());
    };
    let mut pack_dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    pack_dirs.sort();

    let mut installed = Vec::new();
    let mut warnings = Vec::new();
    for dir in pack_dirs {
        let manifest_path = dir.join("language.json");
        if !manifest_path.is_file() {
            continue;
        }
        let parsed = (|| -> Result<LanguagePack> {
            ensure_no_symlinks_in_tree(&dir)?;
            let raw = fs::read_to_string(&manifest_path)?;
            let val: Value = serde_json::from_str(&raw)
                .map_err(|err| PdfToCsvError::InvalidConfig(format!("invalid JSON: {err}")))?;
            LanguagePack::from_json_value(&val, Some(&dir), LanguageSource::Installed, true)
        })();
        match parsed {
            Ok(pack) => installed.push(pack),
            Err(err) => warnings.push(format!(
                "Skipping invalid installed language pack {}: {err}",
                manifest_path.display()
            )),
        }
    }
    (installed, warnings)
}
