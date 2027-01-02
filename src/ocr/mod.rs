//! Built-in ONNX RapidOCR (`PP-OCRv6`/`v5`/`v4`) and Hebrew (`SVTRv2`) detection, classification, recognition, and RTL BiDi assembly.

pub mod bidi;
pub mod cls;
pub mod det;
pub mod rec;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use image::RgbImage;
use rayon::prelude::*;

use crate::cv_ops::{rotate_rgb_90_ccw, warp_perspective_rgb_open};
use crate::error::{CancelCheck, PdfToCsvError, Result, check_cancelled};
use crate::hardware::{ResolvedAccelerator, detect_available_cpus};
use crate::languages::{
    AUTO_PROBE_CORE_SCRIPTS, CH_PPOCR_MOBILE_V2_CLS, RecPadMode, ResolvedOcrLanguage,
    canonical_detected_lang_code_with_hint, count_script_chars_for, detect_non_v6_script_from_text,
    ensure_external_builtin_model, ensure_pinned_model_file,
    list_installed_auto_probe_candidates_partitioned, resolve_ocr_language_by_name,
};
use crate::models::OcrToken;
use crate::ort_session::resolve_pool_thread_budget;
use crate::preprocess::{clean_cell_text, normalize_ocr_homoglyphs_with_options};

pub use bidi::reorder_rtl_visual_to_logical;
pub use cls::{ClsConfig, ClsPrediction, TextLineClassifier};
pub use det::{DetConfig, LimitType, OcrDetQuad, ScoreMode, TextDetector};
pub use rec::{OcrRecLine, TextRecognizer, ctc_greedy_decode};

const DEFAULT_MAX_SIDE_LEN: u32 = 2560;
const NARROW_BOX_ASPECT_RATIO: f32 = 1.6;
const NARROW_BOX_HPAD_PX: f32 = 2.0;
const PARALLEL_WARP_THRESHOLD: usize = 8;

const MAX_CACHED_DET_MODELS: usize = 2;
const MAX_CACHED_CLS_MODELS: usize = 2;
const MAX_CACHED_REC_MODELS: usize = 12;
const MAX_CACHED_ENGINES: usize = 8;

// Auto script-detection thresholds calibrated across EN/DE/JA/RU/AR/HE/KO/HI/TH/EL.
const AUTO_PROBE_SAMPLE_CROPS: usize = 16;
const AUTO_PROBE_MAX_HEADER_CROPS: usize = 10;
const AUTO_PROBE_CAND_CROPS: usize = 10;
const AUTO_LOW_CONF_THRESHOLD: f32 = 0.70;
const AUTO_MAX_FAST_PATH_LOW_RATIO: f32 = 0.25;
const AUTO_FAST_PATH_MIN_CONF: f32 = 0.88;
const AUTO_NUMERIC_PAGE_MIN_CONF: f32 = 0.90;
const AUTO_SHORT_CIRCUIT_CONF: f32 = 0.90;
const AUTO_SHORT_CIRCUIT_MARGIN: f32 = 0.08;
const AUTO_CORE_SHORT_CIRCUIT_CONF: f32 = 0.80;
const AUTO_CORE_SHORT_CIRCUIT_CHARS: usize = 15;
const AUTO_CORE_SHORT_CIRCUIT_MARGIN: f32 = 0.30;
const AUTO_CORE_SKIP_EXTRA_MIN_CHARS: usize = 10;
const AUTO_CORE_SKIP_EXTRA_MIN_MARGIN: f32 = 0.20;
const AUTO_WINNER_MIN_CONF: f32 = 0.72;
const AUTO_WINNER_MIN_MARGIN: f32 = 0.06;
const AUTO_DEGRADED_WINNER_MIN_CONF: f32 = 0.64;
const AUTO_DEGRADED_WINNER_MIN_CHARS: usize = 12;
const AUTO_DEGRADED_WINNER_MIN_MARGIN: f32 = 0.22;
const AUTO_CAND_LOW_V6_MIN_MEDIAN: f32 = 0.55;
const AUTO_FALLBACK_LOCK_MIN_CONF: f32 = 0.78;
const AUTO_FALLBACK_LOCK_MAX_LOW_RATIO: f32 = 0.40;
const AUTO_MAX_DEFERRED_PROBE_PAGES: usize = 3;
const AUTO_MIN_NATIVE_CHARS: usize = 4;
const AUTO_MIN_NATIVE_RATIO: f32 = 0.35;

pub(crate) const ORIENT_HIGH_CONF_SHORTCIRCUIT: f32 = 0.82;
pub(crate) const ORIENT_180_MIN_SCORE: f32 = 0.75;
pub(crate) const ORIENT_180_MIN_MARGIN: f32 = 0.10;
pub(crate) const ORIENT_SIDEWAYS_MIN_SCORE: f32 = 0.45;
pub(crate) const ORIENT_CORE_SHORTCIRCUIT_CONF: f32 = 0.78;
pub(crate) const ORIENT_CORE_SHORTCIRCUIT_CHARS: usize = 10;
pub(crate) const ORIENT_CORE_SHORTCIRCUIT_MARGIN: f32 = 0.18;
pub(crate) const ORIENT_SKIP_EXTRA_CONF: f32 = 0.70;
pub(crate) const ORIENT_SKIP_EXTRA_MARGIN: f32 = 0.15;

/// Coverage-penalized length-weighted mean OCR confidence.
///
/// Multi-character words outweigh single-char noise, and empty/unreadable crops apply a
/// scale-invariant penalty weight (`0.5 * mean_word_weight` per missing crop) so 2 symmetric
/// numeric tokens on an inverted page cannot outscore 12 readable upright crops.
pub(crate) fn weighted_rec_score(lines: &[OcrRecLine], expected_count: Option<usize>) -> f32 {
    let mut w_sum = 0.0_f64;
    let mut t_sum = 0.0_f64;
    let mut total = 0usize;
    let mut non_empty = 0usize;
    for line in lines {
        total += 1;
        let trimmed = line.text.trim();
        if trimmed.is_empty() || !line.confidence.is_finite() {
            continue;
        }
        let w = (trimmed.chars().count().min(12)) as f64;
        w_sum += w;
        t_sum += w * f64::from(line.confidence);
        non_empty += 1;
    }
    let denom = expected_count.map_or(total, |e| total.max(e));
    if w_sum <= 0.0 || non_empty == 0 || denom == 0 {
        return 0.0;
    }
    let empty_count = denom.saturating_sub(non_empty);
    let coverage = (non_empty as f64) / ((non_empty as f64) + 0.5 * (empty_count as f64));
    ((t_sum / w_sum) * coverage) as f32
}

pub(crate) fn is_core_probe_script(code: &str) -> bool {
    AUTO_PROBE_CORE_SCRIPTS.contains(&code)
}

/// Promote `script` to `core_cands[0]` if it is present in either candidate list.
pub(crate) fn prioritize_probe_script(
    core_cands: &mut Vec<String>,
    extra_cands: &mut Vec<String>,
    script: Option<&str>,
) {
    let Some(script) = script.filter(|s| !s.is_empty()) else {
        return;
    };
    if let Some(pos) = core_cands.iter().position(|c| c == script) {
        let item = core_cands.remove(pos);
        core_cands.insert(0, item);
    } else if let Some(pos) = extra_cands.iter().position(|c| c == script) {
        let item = extra_cands.remove(pos);
        core_cands.insert(0, item);
    }
}

fn is_v6_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
    )
}

fn is_starved_wide_probe(wide_count: usize, starved_count: usize) -> bool {
    wide_count >= 4 && starved_count >= 3 && (starved_count as f32 / wide_count as f32) >= 0.35
}

/// Find wide text crops where the default PP-OCRv6 probe produced near-empty or severely
/// under-filled output (characteristic of non-Latin Cyrillic/Arabic/Indic/Korean lines read by
/// the English/Latin/CJK model). Returns `(wide_crop_count, starved_indices)`.
fn find_starved_wide_crop_indices(crops: &[RgbImage], lines: &[OcrRecLine]) -> (usize, Vec<usize>) {
    let mut wide_count = 0usize;
    let mut starved = Vec::new();
    for (idx, (crop, line)) in crops.iter().zip(lines.iter()).enumerate() {
        let (w, h) = crop.dimensions();
        if h < 10 || w < 48 {
            continue;
        }
        let aspect = (w as f32) / (h as f32);
        if aspect < 3.0 {
            continue;
        }
        wide_count += 1;
        if !line.confidence.is_finite() || line.confidence < 0.65 {
            starved.push(idx);
            continue;
        }
        let alnum_len = line.text.chars().filter(|c| c.is_alphanumeric()).count();
        let est_latin_chars = aspect * 1.4;
        let cjk_count = line.text.chars().filter(|&c| is_v6_cjk_char(c)).count();
        if cjk_count >= 2
            && ((alnum_len as f32) + 1.5 * (cjk_count as f32)) >= 0.25 * est_latin_chars
        {
            continue;
        }
        let is_starved = alnum_len == 0
            || (alnum_len <= 2 && aspect >= 5.0)
            || ((alnum_len as f32) < 0.25 * est_latin_chars && aspect >= 6.0);
        if is_starved {
            starved.push(idx);
        }
    }
    (wide_count, starved)
}

/// Evaluate whether recognized candidate `lines` satisfy native-script probe thresholds.
///
/// Returns `Some((median_native_conf, native_chars, native_indices))` when `lines` contain at
/// least `AUTO_MIN_NATIVE_CHARS` characters of `cand_code`, `>= AUTO_MIN_NATIVE_RATIO` native
/// alpha ratio, and enough native-bearing crops (`>= 2` when `crop_count >= 4`, else `>= 1`).
pub(crate) fn evaluate_candidate_native_lines(
    lines: &[OcrRecLine],
    cand_code: &str,
    crop_count: usize,
) -> Option<(f32, usize, Vec<usize>)> {
    if lines.is_empty() {
        return None;
    }
    let native_chars: usize = lines
        .iter()
        .map(|l| count_script_chars_for(&l.text, cand_code))
        .sum();
    let total_alpha: usize = lines
        .iter()
        .map(|l| l.text.chars().filter(|c| c.is_alphabetic()).count())
        .sum();
    if native_chars < AUTO_MIN_NATIVE_CHARS || total_alpha == 0 {
        return None;
    }
    if (native_chars as f32 / total_alpha as f32) < AUTO_MIN_NATIVE_RATIO {
        return None;
    }

    let mut native_scores = Vec::new();
    let mut native_indices = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if line.confidence.is_finite() && count_script_chars_for(&line.text, cand_code) >= 2 {
            native_scores.push(line.confidence);
            native_indices.push(idx);
        }
    }
    let min_native_crops = if crop_count >= 4 { 2 } else { 1 };
    if native_scores.len() < min_native_crops {
        return None;
    }
    Some((median_f32(&native_scores), native_chars, native_indices))
}

/// Interleaved 180° orientation check inputs and outputs passed into auto-language probing.
pub(crate) struct Orientation180Probe<'a> {
    pub raw_h_crops: &'a [RgbImage],
    pub crops_180: &'a [RgbImage],
    pub rotate_cw: &'a mut Option<i32>,
    pub checked_180: &'a mut bool,
}

/// Return `true` when a language spec string (including multi-lang `+` / `,` specs) targets Ukrainian or Belarusian.
pub fn is_uk_be_lang_spec(spec: &str) -> bool {
    spec.split(|ch: char| ch == '+' || ch == ',' || ch.is_whitespace())
        .any(|tok| {
            matches!(
                tok.trim().to_ascii_lowercase().as_str(),
                "uk" | "ua" | "ukr" | "ukrainian" | "be" | "bel" | "belarusian"
            )
        })
}

/// Return `true` when active OCR configuration, resolved pack, or auto-detected script targets Ukrainian or Belarusian.
pub fn is_uk_be_ocr_context(
    ocr_lang: &str,
    ocr_lang_hint: Option<&str>,
    resolved: Option<&ResolvedOcrLanguage>,
    auto_detected_code: Option<&str>,
) -> bool {
    is_uk_be_lang_spec(ocr_lang)
        || ocr_lang_hint.is_some_and(is_uk_be_lang_spec)
        || resolved
            .and_then(|r| r.pack.as_ref())
            .is_some_and(|p| is_uk_be_lang_spec(&p.code))
        || auto_detected_code.is_some_and(is_uk_be_lang_spec)
}

fn normalize_min_confidence(min_confidence: f32) -> f32 {
    if min_confidence.is_finite() {
        let clamped = min_confidence.clamp(0.0, 1.0);
        if clamped == 0.0 { 0.0 } else { clamped }
    } else {
        0.0
    }
}

/// Runtime options controlling [`RapidOcrEngine`] construction and caching.
#[derive(Debug, Clone)]
pub struct OcrEngineOptions {
    pub strict_device: bool,
    pub workers: Option<usize>,
    pub intra_threads: Option<usize>,
    pub use_cls: bool,
    pub cls_model_path: Option<PathBuf>,
    pub max_side_len: u32,
    pub min_confidence: f32,
    pub offline: Option<bool>,
}

impl Default for OcrEngineOptions {
    fn default() -> Self {
        Self {
            strict_device: false,
            workers: None,
            intra_threads: None,
            use_cls: false,
            cls_model_path: None,
            max_side_len: DEFAULT_MAX_SIDE_LEN,
            min_confidence: 0.0,
            offline: None,
        }
    }
}

/// Ensure the text detection ONNX model for `lang` is present locally (downloading if allowed).
pub fn ensure_det_model_with_offline(
    lang: &ResolvedOcrLanguage,
    offline: Option<bool>,
) -> Result<PathBuf> {
    if let Some(path) = &lang.det_model_path
        && path.is_file()
    {
        return Ok(path.clone());
    }
    ensure_pinned_model_file(&lang.model_root_dir, lang.det_model_spec, offline)
}

/// Ensure the text recognition ONNX model (and optional dictionary file) for `lang` is cached.
pub fn ensure_rec_model_with_offline(
    lang: &ResolvedOcrLanguage,
    offline: Option<bool>,
) -> Result<(PathBuf, Option<PathBuf>)> {
    if let Some(model_path) = &lang.model_path
        && model_path.is_file()
    {
        if let Some(keys_path) = &lang.keys_path
            && keys_path.is_file()
        {
            return Ok((model_path.clone(), Some(keys_path.clone())));
        }
        if let Some(ext_code) = &lang.external_model_code {
            let (ext_m, ext_k) =
                ensure_external_builtin_model(ext_code, lang.model_root_dir.parent(), offline)?;
            return Ok((ext_m, Some(ext_k)));
        }
        return Ok((model_path.clone(), lang.keys_path.clone()));
    }

    if let Some(ext_code) = &lang.external_model_code {
        let (ext_m, ext_k) =
            ensure_external_builtin_model(ext_code, lang.model_root_dir.parent(), offline)?;
        return Ok((ext_m, Some(ext_k)));
    }
    if let Some(rec_spec) = lang.rec_model_spec {
        let m_path = ensure_pinned_model_file(&lang.model_root_dir, rec_spec, offline)?;
        return Ok((m_path, lang.keys_path.clone()));
    }

    Err(PdfToCsvError::Ocr(
        "No recognition ONNX model configured or cached for resolved language".to_owned(),
    ))
}

fn ensure_cls_model_with_offline(
    model_root_dir: &Path,
    override_path: Option<&Path>,
    offline: Option<bool>,
) -> Result<PathBuf> {
    if let Some(path) = override_path {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(PdfToCsvError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("configured CLS ONNX model not found: {}", path.display()),
        )));
    }
    ensure_pinned_model_file(model_root_dir, CH_PPOCR_MOBILE_V2_CLS, offline)
}

fn pad_narrow_det_box(pts: [(f32, f32); 4], img_w: u32) -> [(f32, f32); 4] {
    let min_x = pts.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let max_x = pts.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let min_y = pts.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let max_y = pts.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    if bh <= 0.0 || bw >= NARROW_BOX_ASPECT_RATIO * bh {
        return pts;
    }

    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| pts[a].0.total_cmp(&pts[b].0));
    let mut padded = pts;
    let max_wf = img_w as f32;
    padded[order[0]].0 = (padded[order[0]].0 - NARROW_BOX_HPAD_PX).clamp(0.0, max_wf);
    padded[order[1]].0 = (padded[order[1]].0 - NARROW_BOX_HPAD_PX).clamp(0.0, max_wf);
    padded[order[2]].0 = (padded[order[2]].0 + NARROW_BOX_HPAD_PX).clamp(0.0, max_wf);
    padded[order[3]].0 = (padded[order[3]].0 + NARROW_BOX_HPAD_PX).clamp(0.0, max_wf);
    padded
}

#[inline]
fn dist_pts(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn crop_single_quad(rgb: &RgbImage, quad: &OcrDetQuad) -> Option<RgbImage> {
    let (img_w, img_h) = rgb.dimensions();
    if img_w == 0 || img_h == 0 {
        return None;
    }
    let (x1, y1, x2, y2) = quad.bounding_box();
    if (x2 - x1) < 2.0 || (y2 - y1) < 2.0 {
        return None;
    }
    let pts = pad_narrow_det_box(quad.points, img_w);
    let w_f = dist_pts(pts[0], pts[1]).max(dist_pts(pts[2], pts[3]));
    let h_f = dist_pts(pts[0], pts[3]).max(dist_pts(pts[1], pts[2]));
    if w_f < 2.0 || h_f < 2.0 {
        return None;
    }
    let crop_w = (w_f.trunc() as u32).max(2);
    let crop_h = (h_f.trunc() as u32).max(2);
    let warped = warp_perspective_rgb_open(rgb, pts, crop_w, crop_h);
    if warped.height() as f32 / warped.width().max(1) as f32 >= 1.5 {
        Some(rotate_rgb_90_ccw(&warped))
    } else {
        Some(warped)
    }
}

/// Unified RapidOCR ONNX Runtime engine (`PP-OCRv6`/`v5`/`v4` + white-padded Hebrew `SVTRv2` + RTL BiDi).
pub struct RapidOcrEngine {
    det: Arc<TextDetector>,
    cls: Option<Arc<TextLineClassifier>>,
    rec: Arc<TextRecognizer>,
    lang_rec: String,
    rtl: bool,
    default_min_confidence: f32,
    default_include_uk_be_i: bool,
}

impl std::fmt::Debug for RapidOcrEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RapidOcrEngine")
            .field("lang_rec", &self.lang_rec)
            .field("rtl", &self.rtl)
            .field("has_cls", &self.cls.is_some())
            .field("det", &self.det)
            .field("rec", &self.rec)
            .finish()
    }
}

impl RapidOcrEngine {
    /// Construct a [`RapidOcrEngine`] for `lang` and `acc` with default options (`use_cls = false`).
    pub fn new(lang: &ResolvedOcrLanguage, acc: &ResolvedAccelerator) -> Result<Self> {
        Self::new_with_options(lang, acc, &OcrEngineOptions::default())
    }

    /// Construct a [`RapidOcrEngine`] sized for `workers` concurrent callers and optional `intra_threads`.
    pub fn new_with_workers(
        lang: &ResolvedOcrLanguage,
        acc: &ResolvedAccelerator,
        strict_device: bool,
        workers: Option<usize>,
        intra_threads: Option<usize>,
    ) -> Result<Self> {
        let opts = OcrEngineOptions {
            strict_device,
            workers,
            intra_threads,
            ..Default::default()
        };
        Self::new_with_options(lang, acc, &opts)
    }

    /// Construct a [`RapidOcrEngine`] with full [`OcrEngineOptions`].
    pub fn new_with_options(
        lang: &ResolvedOcrLanguage,
        acc: &ResolvedAccelerator,
        options: &OcrEngineOptions,
    ) -> Result<Self> {
        let det_path = ensure_det_model_with_offline(lang, options.offline)?;
        let (rec_path, keys_path) = ensure_rec_model_with_offline(lang, options.offline)?;
        let det_cfg = DetConfig {
            max_side_len: options.max_side_len.max(32),
            ..DetConfig::default()
        };
        let lang_dir = lang.model_root_dir.parent();
        let det = Arc::new(TextDetector::new_with_workers(
            det_path,
            Some(acc),
            options.strict_device,
            options.workers,
            options.intra_threads,
            lang_dir,
            det_cfg,
        )?);
        let cls = if options.use_cls {
            let cls_path = ensure_cls_model_with_offline(
                &lang.model_root_dir,
                options.cls_model_path.as_deref(),
                options.offline,
            )?;
            Some(Arc::new(TextLineClassifier::new_with_workers(
                cls_path,
                Some(acc),
                options.strict_device,
                options.workers,
                options.intra_threads,
                lang_dir,
                ClsConfig::default(),
            )?))
        } else {
            None
        };
        let bidi_code = lang
            .pack
            .as_ref()
            .map(|p| p.code.as_str())
            .unwrap_or(lang.lang_rec.as_str());
        let rec = Arc::new(TextRecognizer::new_with_workers(
            rec_path,
            keys_path.as_deref(),
            &lang.lang_rec,
            bidi_code,
            lang.rec_pad_mode,
            lang.rec_img_shape,
            Some(acc),
            options.strict_device,
            options.workers,
            options.intra_threads,
            lang_dir,
        )?);
        Ok(Self {
            det,
            cls,
            rec,
            lang_rec: lang.lang_rec.clone(),
            rtl: lang.rtl,
            default_min_confidence: normalize_min_confidence(options.min_confidence),
            default_include_uk_be_i: is_uk_be_ocr_context("", None, Some(lang), None),
        })
    }

    pub fn lang_rec(&self) -> &str {
        &self.lang_rec
    }

    pub fn default_min_confidence(&self) -> f32 {
        self.default_min_confidence
    }

    pub fn rec_pad_mode(&self) -> RecPadMode {
        self.rec.rec_pad_mode()
    }

    pub fn rtl(&self) -> bool {
        self.rtl
    }

    pub fn det_pool_capacity(&self) -> usize {
        self.det.pool_capacity()
    }

    pub fn rec_pool_capacity(&self) -> usize {
        self.rec.pool_capacity()
    }

    pub fn det_intra_threads(&self) -> usize {
        self.det.intra_threads()
    }

    pub fn rec_intra_threads(&self) -> usize {
        self.rec.intra_threads()
    }

    /// Detect text quadrilaterals in `rgb`.
    pub fn detect(&self, rgb: &RgbImage) -> Result<Vec<OcrDetQuad>> {
        self.det.detect(rgb)
    }

    /// Detect text quadrilaterals with adaptive sizing and upscale controls.
    pub fn detect_with_options(
        &self,
        rgb: &RgbImage,
        target_size: Option<(u32, u32)>,
        bypass_min_upscale: bool,
        max_side_len_override: Option<u32>,
    ) -> Result<Vec<OcrDetQuad>> {
        self.det
            .detect_with_options(rgb, target_size, bypass_min_upscale, max_side_len_override)
    }

    /// Perspective-warp valid detected quadrilaterals from `rgb` into horizontal crops.
    ///
    /// Uses `rayon` when `quads.len() >= 8` while preserving exact order and returns `(valid_quads, crops)`.
    pub fn crop_text_regions(
        &self,
        rgb: &RgbImage,
        quads: &[OcrDetQuad],
    ) -> (Vec<OcrDetQuad>, Vec<RgbImage>) {
        if quads.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let maybe_crops: Vec<Option<RgbImage>> = if quads.len() >= PARALLEL_WARP_THRESHOLD {
            quads.par_iter().map(|q| crop_single_quad(rgb, q)).collect()
        } else {
            quads.iter().map(|q| crop_single_quad(rgb, q)).collect()
        };
        let mut valid_quads = Vec::with_capacity(quads.len());
        let mut crops = Vec::with_capacity(quads.len());
        for (&quad, maybe) in quads.iter().zip(maybe_crops) {
            if let Some(crop) = maybe {
                valid_quads.push(quad);
                crops.push(crop);
            }
        }
        (valid_quads, crops)
    }

    /// Run optional 0°/180° CLS and CTC text recognition on pre-cropped RGB lines.
    pub fn recognize_crops(&self, crops: &[RgbImage]) -> Result<Vec<OcrRecLine>> {
        self.recognize_crops_with_options(crops, true)
    }

    /// Run optional 0°/180° CLS and CTC text recognition with configurable aspect-ratio batch splitting.
    pub fn recognize_crops_with_options(
        &self,
        crops: &[RgbImage],
        split_wh_ratio: bool,
    ) -> Result<Vec<OcrRecLine>> {
        self.recognize_crops_with_cancel(crops, split_wh_ratio, None)
    }

    /// Run optional 0°/180° CLS and CTC text recognition, checking `cancel_check` between batches.
    pub fn recognize_crops_with_cancel(
        &self,
        crops: &[RgbImage],
        split_wh_ratio: bool,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrRecLine>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        check_cancelled(cancel_check)?;
        if let Some(cls) = &self.cls {
            let (oriented, _preds) = cls.classify_and_orient_with_cancel(crops, cancel_check)?;
            self.rec
                .recognize_crops_with_cancel(&oriented, split_wh_ratio, cancel_check)
        } else {
            self.rec
                .recognize_crops_with_cancel(crops, split_wh_ratio, cancel_check)
        }
    }

    /// Run full-page text detection + recognition and return [`OcrToken`]s.
    pub fn run_page(&self, rgb: &RgbImage) -> Result<Vec<OcrToken>> {
        self.run_page_with_options(rgb, self.default_min_confidence, None)
    }

    /// Run page or ROI-cropped OCR with explicit `min_confidence` in `[0.0, 1.0]`.
    pub fn run_page_with_options(
        &self,
        rgb: &RgbImage,
        min_confidence: f32,
        crop_box: Option<(u32, u32, u32, u32)>,
    ) -> Result<Vec<OcrToken>> {
        self.run_page_with_homoglyph_context(
            rgb,
            min_confidence,
            crop_box,
            self.default_include_uk_be_i,
        )
    }

    /// Run page or ROI-cropped OCR with explicit `min_confidence` and Ukrainian/Belarusian homoglyph context.
    pub fn run_page_with_homoglyph_context(
        &self,
        rgb: &RgbImage,
        min_confidence: f32,
        crop_box: Option<(u32, u32, u32, u32)>,
        include_uk_be_i: bool,
    ) -> Result<Vec<OcrToken>> {
        self.run_page_with_cancel(rgb, min_confidence, crop_box, include_uk_be_i, None)
    }

    /// Run page or ROI-cropped OCR checking `cancel_check` before Det, CLS, and Rec batches.
    pub fn run_page_with_cancel(
        &self,
        rgb: &RgbImage,
        min_confidence: f32,
        crop_box: Option<(u32, u32, u32, u32)>,
        include_uk_be_i: bool,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrToken>> {
        let (img_w, img_h) = rgb.dimensions();
        if img_w == 0 || img_h == 0 {
            return Ok(Vec::new());
        }
        check_cancelled(cancel_check)?;

        let cropped_owned: Option<RgbImage>;
        let (work_rgb, x_off, y_off) = if let Some((cx1, cy1, cx2, cy2)) = crop_box {
            let x1 = cx1.min(img_w);
            let y1 = cy1.min(img_h);
            let x2 = cx2.min(img_w);
            let y2 = cy2.min(img_h);
            if x2 <= x1 || y2 <= y1 {
                return Ok(Vec::new());
            }
            cropped_owned =
                Some(image::imageops::crop_imm(rgb, x1, y1, x2 - x1, y2 - y1).to_image());
            (
                cropped_owned.as_ref().expect("cropped image"),
                x1 as f32,
                y1 as f32,
            )
        } else {
            (rgb, 0.0_f32, 0.0_f32)
        };

        let raw_quads = self.detect(work_rgb)?;
        if raw_quads.is_empty() {
            return Ok(Vec::new());
        }
        let (valid_quads, crops) = self.crop_text_regions(work_rgb, &raw_quads);
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let rec_lines = self.recognize_crops_with_cancel(&crops, false, cancel_check)?;
        Ok(assemble_ocr_tokens(
            &valid_quads,
            &rec_lines,
            min_confidence,
            x_off,
            y_off,
            include_uk_be_i,
        ))
    }
}

/// Filter low-confidence recognition lines and clean/normalize per-word OCR homoglyphs into [`OcrToken`]s.
pub fn assemble_ocr_tokens(
    quads: &[OcrDetQuad],
    lines: &[OcrRecLine],
    min_confidence: f32,
    x_off: f32,
    y_off: f32,
    include_uk_be_i: bool,
) -> Vec<OcrToken> {
    let eff_min = normalize_min_confidence(min_confidence);
    let mut tokens = Vec::with_capacity(quads.len().min(lines.len()));
    for (quad, line) in quads.iter().zip(lines) {
        if !line.confidence.is_finite() || line.confidence < eff_min {
            continue;
        }
        let cleaned =
            normalize_ocr_homoglyphs_with_options(&clean_cell_text(&line.text), include_uk_be_i);
        if cleaned.is_empty() {
            continue;
        }
        let (bx1, by1, bx2, by2) = quad.bounding_box();
        tokens.push(OcrToken {
            text: cleaned,
            x1: bx1 + x_off,
            y1: by1 + y_off,
            x2: bx2 + x_off,
            y2: by2 + y_off,
            confidence: line.confidence,
        });
    }
    tokens
}

// --- Shared Thread-Safe Single-Flight LRU Cache ---

struct LruState<K, V> {
    entries: HashMap<K, V>,
    lru: VecDeque<K>,
    in_flight: HashSet<K>,
    epoch: u64,
}

impl<K, V> Default for LruState<K, V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            in_flight: HashSet::new(),
            epoch: 0,
        }
    }
}

struct SingleFlightLru<K, V> {
    max_entries: usize,
    state: Mutex<LruState<K, V>>,
    condvar: Condvar,
}

impl<K, V> SingleFlightLru<K, V>
where
    K: Eq + Hash + Clone,
    V: Clone,
{
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            state: Mutex::new(LruState::default()),
            condvar: Condvar::new(),
        }
    }

    fn clear(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.entries.clear();
        guard.lru.clear();
        guard.epoch = guard.epoch.saturating_add(1);
        self.condvar.notify_all();
    }

    fn touch_lru(lru: &mut VecDeque<K>, key: &K) {
        if let Some(pos) = lru.iter().position(|k| k == key) {
            lru.remove(pos);
        }
        lru.push_back(key.clone());
    }

    fn get_or_create<F>(&self, key: K, build: F) -> Result<V>
    where
        F: FnOnce() -> Result<V>,
    {
        struct InFlightGuard<'a, K: Eq + Hash + Clone, V: Clone> {
            cache: &'a SingleFlightLru<K, V>,
            key: Option<K>,
        }

        impl<K: Eq + Hash + Clone, V: Clone> Drop for InFlightGuard<'_, K, V> {
            fn drop(&mut self) {
                if let Some(k) = self.key.take() {
                    let mut guard = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
                    guard.in_flight.remove(&k);
                    self.cache.condvar.notify_all();
                }
            }
        }

        let start_epoch = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(found) = guard.entries.get(&key).cloned() {
                    Self::touch_lru(&mut guard.lru, &key);
                    return Ok(found);
                }
                if !guard.in_flight.contains(&key) {
                    guard.in_flight.insert(key.clone());
                    break guard.epoch;
                }
                guard = self.condvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };

        let mut in_flight_guard = InFlightGuard {
            cache: self,
            key: Some(key.clone()),
        };
        let built = build()?;

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = in_flight_guard.key.take() {
            guard.in_flight.remove(&k);
        }
        self.condvar.notify_all();

        if guard.epoch == start_epoch {
            if let Some(existing) = guard.entries.get(&key).cloned() {
                Self::touch_lru(&mut guard.lru, &key);
                return Ok(existing);
            }
            guard.entries.insert(key.clone(), built.clone());
            Self::touch_lru(&mut guard.lru, &key);
            while guard.entries.len() > self.max_entries {
                if let Some(oldest) = guard.lru.pop_front() {
                    guard.entries.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        Ok(built)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DetCacheKey {
    path_key: String,
    providers: Vec<String>,
    gpu_id: u32,
    strict_device: bool,
    pool_size: usize,
    intra_threads: usize,
    max_side_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ClsCacheKey {
    path_key: String,
    providers: Vec<String>,
    gpu_id: u32,
    strict_device: bool,
    pool_size: usize,
    intra_threads: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RecCacheKey {
    path_key: String,
    keys_key: String,
    pad_mode: RecPadMode,
    is_arabic_bidi: bool,
    rec_shape: (usize, usize, usize),
    providers: Vec<String>,
    gpu_id: u32,
    strict_device: bool,
    pool_size: usize,
    intra_threads: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct EngineCacheKey {
    det: DetCacheKey,
    cls: Option<ClsCacheKey>,
    rec: RecCacheKey,
    lang_rec: String,
    rtl: bool,
    min_confidence_bits: u32,
    default_include_uk_be_i: bool,
}

struct SharedOcrCaches {
    det: SingleFlightLru<DetCacheKey, Arc<TextDetector>>,
    cls: SingleFlightLru<ClsCacheKey, Arc<TextLineClassifier>>,
    rec: SingleFlightLru<RecCacheKey, Arc<TextRecognizer>>,
    engines: SingleFlightLru<EngineCacheKey, Arc<RapidOcrEngine>>,
}

impl SharedOcrCaches {
    fn new() -> Self {
        Self {
            det: SingleFlightLru::new(MAX_CACHED_DET_MODELS),
            cls: SingleFlightLru::new(MAX_CACHED_CLS_MODELS),
            rec: SingleFlightLru::new(MAX_CACHED_REC_MODELS),
            engines: SingleFlightLru::new(MAX_CACHED_ENGINES),
        }
    }

    fn clear(&self) {
        self.engines.clear();
        self.det.clear();
        self.cls.clear();
        self.rec.clear();
    }
}

static SHARED_OCR_CACHES: OnceLock<SharedOcrCaches> = OnceLock::new();

fn shared_caches() -> &'static SharedOcrCaches {
    SHARED_OCR_CACHES.get_or_init(SharedOcrCaches::new)
}

/// Clear all cached shared OCR detectors, recognizers, classifiers, and engines.
pub fn clear_shared_ocr_cache() {
    shared_caches().clear();
}

fn path_cache_key(path: &Path) -> String {
    let abs = crate::download::lexical_normalize_path(
        &std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
    );
    if cfg!(windows) {
        abs.to_string_lossy().to_lowercase()
    } else {
        fs::canonicalize(&abs)
            .unwrap_or(abs)
            .to_string_lossy()
            .into_owned()
    }
}

/// Return a shared, thread-safe [`RapidOcrEngine`] for `lang` and `acc` with default options.
pub fn get_shared_ocr_engine(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
) -> Result<Arc<RapidOcrEngine>> {
    get_shared_ocr_engine_with_options(lang, acc, &OcrEngineOptions::default())
}

/// Return a shared [`RapidOcrEngine`] sized for `workers` concurrent callers.
pub fn get_shared_ocr_engine_for_workers(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
    strict_device: bool,
    workers: Option<usize>,
    intra_threads: Option<usize>,
) -> Result<Arc<RapidOcrEngine>> {
    let opts = OcrEngineOptions {
        strict_device,
        workers,
        intra_threads,
        ..Default::default()
    };
    get_shared_ocr_engine_with_options(lang, acc, &opts)
}

fn build_rec_cache_key(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
    rec_path: &Path,
    keys_path: Option<&Path>,
    strict_device: bool,
    rec_pool: usize,
    rec_intra: usize,
) -> RecCacheKey {
    let gpu_id = if acc.use_gpu() { acc.gpu_id } else { 0 };
    let eff_rec_shape = rec::default_rec_img_shape(lang.rec_img_shape, &lang.lang_rec);
    let is_arabic_bidi =
        lang.rec_pad_mode != RecPadMode::White && lang.lang_rec.eq_ignore_ascii_case("ARABIC");
    RecCacheKey {
        path_key: path_cache_key(rec_path),
        keys_key: keys_path.map(path_cache_key).unwrap_or_default(),
        pad_mode: lang.rec_pad_mode,
        is_arabic_bidi,
        rec_shape: eff_rec_shape,
        providers: acc.onnx_providers.clone(),
        gpu_id,
        strict_device,
        pool_size: rec_pool,
        intra_threads: rec_intra,
    }
}

fn get_or_create_shared_rec(
    rec_key: RecCacheKey,
    rec_path: &Path,
    keys_path: Option<&Path>,
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
) -> Result<Arc<TextRecognizer>> {
    let bidi_code = lang
        .pack
        .as_ref()
        .map(|p| p.code.as_str())
        .unwrap_or(lang.lang_rec.as_str());
    let lang_dir = lang.model_root_dir.parent();
    let strict_device = rec_key.strict_device;
    let rec_pool = rec_key.pool_size;
    let rec_intra = rec_key.intra_threads;
    shared_caches().rec.get_or_create(rec_key, || {
        Ok(Arc::new(TextRecognizer::new_with_workers(
            rec_path,
            keys_path,
            &lang.lang_rec,
            bidi_code,
            lang.rec_pad_mode,
            lang.rec_img_shape,
            Some(acc),
            strict_device,
            Some(rec_pool),
            Some(rec_intra),
            lang_dir,
        )?))
    })
}

fn build_cls_cache_key(
    cls_path: &Path,
    acc: &ResolvedAccelerator,
    strict_device: bool,
    cls_pool: usize,
    cls_intra: usize,
) -> ClsCacheKey {
    let gpu_id = if acc.use_gpu() { acc.gpu_id } else { 0 };
    ClsCacheKey {
        path_key: path_cache_key(cls_path),
        providers: acc.onnx_providers.clone(),
        gpu_id,
        strict_device,
        pool_size: cls_pool,
        intra_threads: cls_intra,
    }
}

fn get_or_create_shared_cls(
    cls_key: ClsCacheKey,
    cls_path: &Path,
    acc: &ResolvedAccelerator,
    lang_dir: Option<&Path>,
) -> Result<Arc<TextLineClassifier>> {
    let strict_device = cls_key.strict_device;
    let cls_pool = cls_key.pool_size;
    let cls_intra = cls_key.intra_threads;
    shared_caches().cls.get_or_create(cls_key, || {
        Ok(Arc::new(TextLineClassifier::new_with_workers(
            cls_path,
            Some(acc),
            strict_device,
            Some(cls_pool),
            Some(cls_intra),
            lang_dir,
            ClsConfig::default(),
        )?))
    })
}

fn get_shared_cls_only(
    model_root_dir: &Path,
    acc: &ResolvedAccelerator,
    options: &OcrEngineOptions,
) -> Result<Arc<TextLineClassifier>> {
    let cls_path = ensure_cls_model_with_offline(
        model_root_dir,
        options.cls_model_path.as_deref(),
        options.offline,
    )?;
    let cpus = detect_available_cpus();
    let (cls_pool, cls_intra) =
        resolve_pool_thread_budget(acc, options.workers, options.intra_threads, cpus, Some(4));
    let cls_key = build_cls_cache_key(&cls_path, acc, options.strict_device, cls_pool, cls_intra);
    get_or_create_shared_cls(cls_key, &cls_path, acc, model_root_dir.parent())
}

/// Return a shared [`RapidOcrEngine`] honoring full [`OcrEngineOptions`] with decoupled Det/Cls/Rec LRU reuse.
pub fn get_shared_ocr_engine_with_options(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
    options: &OcrEngineOptions,
) -> Result<Arc<RapidOcrEngine>> {
    let det_path = ensure_det_model_with_offline(lang, options.offline)?;
    let (rec_path, keys_path) = ensure_rec_model_with_offline(lang, options.offline)?;
    let cls_path = if options.use_cls {
        Some(ensure_cls_model_with_offline(
            &lang.model_root_dir,
            options.cls_model_path.as_deref(),
            options.offline,
        )?)
    } else {
        None
    };

    let cpus = detect_available_cpus();
    let gpu_id = if acc.use_gpu() { acc.gpu_id } else { 0 };
    let (det_pool, det_intra) =
        resolve_pool_thread_budget(acc, options.workers, options.intra_threads, cpus, None);
    let (cls_pool, cls_intra) =
        resolve_pool_thread_budget(acc, options.workers, options.intra_threads, cpus, Some(4));
    let (rec_pool, rec_intra) =
        resolve_pool_thread_budget(acc, options.workers, options.intra_threads, cpus, Some(8));

    let max_side_len = options.max_side_len.max(32);
    let det_key = DetCacheKey {
        path_key: path_cache_key(&det_path),
        providers: acc.onnx_providers.clone(),
        gpu_id,
        strict_device: options.strict_device,
        pool_size: det_pool,
        intra_threads: det_intra,
        max_side_len,
    };
    let cls_key = cls_path
        .as_ref()
        .map(|cp| build_cls_cache_key(cp, acc, options.strict_device, cls_pool, cls_intra));
    let rec_key = build_rec_cache_key(
        lang,
        acc,
        &rec_path,
        keys_path.as_deref(),
        options.strict_device,
        rec_pool,
        rec_intra,
    );

    let min_confidence = normalize_min_confidence(options.min_confidence);
    let default_include_uk_be_i = is_uk_be_ocr_context("", None, Some(lang), None);
    let engine_key = EngineCacheKey {
        det: det_key.clone(),
        cls: cls_key.clone(),
        rec: rec_key.clone(),
        lang_rec: lang.lang_rec.clone(),
        rtl: lang.rtl,
        min_confidence_bits: min_confidence.to_bits(),
        default_include_uk_be_i,
    };

    let caches = shared_caches();
    let lang_dir = lang.model_root_dir.parent();
    caches.engines.get_or_create(engine_key, || {
        let det = caches.det.get_or_create(det_key, || {
            let det_cfg = DetConfig {
                max_side_len,
                ..DetConfig::default()
            };
            Ok(Arc::new(TextDetector::new_with_workers(
                &det_path,
                Some(acc),
                options.strict_device,
                Some(det_pool),
                Some(det_intra),
                lang_dir,
                det_cfg,
            )?))
        })?;

        let cls = match (cls_path.as_ref(), cls_key) {
            (Some(cp), Some(ck)) => Some(get_or_create_shared_cls(ck, cp, acc, lang_dir)?),
            _ => None,
        };

        let rec = get_or_create_shared_rec(rec_key, &rec_path, keys_path.as_deref(), lang, acc)?;

        Ok(Arc::new(RapidOcrEngine {
            det,
            cls,
            rec,
            lang_rec: lang.lang_rec.clone(),
            rtl: lang.rtl,
            default_min_confidence: min_confidence,
            default_include_uk_be_i,
        }))
    })
}

fn get_shared_rec_only(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
    options: &OcrEngineOptions,
) -> Result<Arc<TextRecognizer>> {
    let (rec_path, keys_path) = ensure_rec_model_with_offline(lang, Some(true))?;
    let cpus = detect_available_cpus();
    let (rec_pool, rec_intra) =
        resolve_pool_thread_budget(acc, options.workers, options.intra_threads, cpus, Some(8));
    let rec_key = build_rec_cache_key(
        lang,
        acc,
        &rec_path,
        keys_path.as_deref(),
        options.strict_device,
        rec_pool,
        rec_intra,
    );
    get_or_create_shared_rec(rec_key, &rec_path, keys_path.as_deref(), lang, acc)
}

pub(crate) fn recognize_crops_rec_only_offline_with_cancel(
    lang: &ResolvedOcrLanguage,
    acc: &ResolvedAccelerator,
    options: &OcrEngineOptions,
    crops: &[RgbImage],
    cancel_check: Option<CancelCheck<'_>>,
) -> Result<Vec<OcrRecLine>> {
    if crops.is_empty() {
        return Ok(Vec::new());
    }
    check_cancelled(cancel_check)?;
    let rec = get_shared_rec_only(lang, acc, options)?;
    rec.recognize_crops_with_cancel(crops, false, cancel_check)
}

// --- Document-level Automatic Script Detection (`--lang auto`) ---

/// Options controlling [`AutoLangState`] page/crop script detection.
#[derive(Debug, Clone)]
pub struct AutoLangOptions {
    pub lang_dir: Option<PathBuf>,
    pub hint: Option<String>,
    pub native_text_hint: Option<String>,
    pub min_confidence: f32,
    pub workers: Option<usize>,
    pub strict_device: bool,
    pub use_cls: bool,
    pub max_side_len: u32,
    pub offline: Option<bool>,
    /// Split recognition batches on large width/height ratio jumps (`true` by default for
    /// table-cell crops; set `false` for fixed RapidOCR-style batching).
    pub split_wh_ratio: bool,
}

impl Default for AutoLangOptions {
    fn default() -> Self {
        Self {
            lang_dir: None,
            hint: None,
            native_text_hint: None,
            min_confidence: 0.0,
            workers: None,
            strict_device: false,
            use_cls: false,
            max_side_len: DEFAULT_MAX_SIDE_LEN,
            offline: None,
            split_wh_ratio: true,
        }
    }
}

impl AutoLangOptions {
    fn to_engine_options(&self, offline_override: Option<bool>) -> OcrEngineOptions {
        OcrEngineOptions {
            strict_device: self.strict_device,
            workers: self.workers,
            intra_threads: None,
            use_cls: self.use_cls,
            cls_model_path: None,
            max_side_len: self.max_side_len,
            min_confidence: self.min_confidence,
            offline: offline_override.or(self.offline),
        }
    }
}

#[derive(Debug, Default, Clone)]
struct AutoLangInner {
    resolved: Option<ResolvedOcrLanguage>,
    detected_code: Option<String>,
    locked: bool,
    uncertain: bool,
    failed_probe_pages: usize,
    probe_hint_script: Option<String>,
}

/// Document-level state tracking dynamically detected OCR script under `--lang auto`.
///
/// Safe for concurrent multi-page extraction: once locked, worker threads skip probing and share
/// the winning cached [`RapidOcrEngine`] without holding locks across inference.
pub struct AutoLangState {
    inner: Mutex<AutoLangInner>,
    probe_mutex: Mutex<()>,
    parent: Option<Arc<AutoLangState>>,
}

impl Default for AutoLangState {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for AutoLangState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("AutoLangState")
            .field("detected_code", &guard.detected_code)
            .field("locked", &guard.locked)
            .field("uncertain", &guard.uncertain)
            .field("failed_probe_pages", &guard.failed_probe_pages)
            .field("probe_hint_script", &guard.probe_hint_script)
            .finish()
    }
}

fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn select_probe_indices(crops: &[RgbImage], header_crop_indices: &[usize]) -> Vec<usize> {
    let mut indexed: Vec<(usize, u32)> = crops
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.width()))
        .collect();
    let non_tiny: Vec<(usize, u32)> = indexed.iter().copied().filter(|&(_, w)| w >= 12).collect();
    if !non_tiny.is_empty() {
        indexed = non_tiny;
    }

    let header_set: HashSet<usize> = header_crop_indices.iter().copied().collect();
    let mut header_pool: Vec<(usize, u32)> = indexed
        .iter()
        .copied()
        .filter(|(i, _)| header_set.contains(i))
        .collect();
    let mut body_pool: Vec<(usize, u32)> = indexed
        .iter()
        .copied()
        .filter(|(i, _)| !header_set.contains(i))
        .collect();
    header_pool.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    body_pool.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen: Vec<usize> = header_pool
        .iter()
        .take(AUTO_PROBE_MAX_HEADER_CROPS)
        .map(|&(i, _)| i)
        .collect();
    let rem_slots = AUTO_PROBE_SAMPLE_CROPS.saturating_sub(chosen.len());
    chosen.extend(body_pool.iter().take(rem_slots).map(|&(i, _)| i));
    if chosen.len() < AUTO_PROBE_SAMPLE_CROPS {
        let extra = AUTO_PROBE_SAMPLE_CROPS - chosen.len();
        chosen.extend(
            header_pool
                .iter()
                .skip(AUTO_PROBE_MAX_HEADER_CROPS)
                .take(extra)
                .map(|&(i, _)| i),
        );
    }
    chosen
}

fn stitch_precomputed_crops<F>(
    crops: &[RgbImage],
    precomputed_indices: &[usize],
    precomputed_lines: &[OcrRecLine],
    recognize_rem: F,
) -> Result<Vec<OcrRecLine>>
where
    F: FnOnce(&[RgbImage]) -> Result<Vec<OcrRecLine>>,
{
    let n = crops.len();
    let mut out = vec![
        OcrRecLine {
            text: String::new(),
            confidence: 0.0,
        };
        n
    ];
    let mut done = vec![false; n];
    for (&orig_idx, line) in precomputed_indices.iter().zip(precomputed_lines) {
        if orig_idx < n {
            out[orig_idx] = line.clone();
            done[orig_idx] = true;
        }
    }
    let rem_indices: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
    if !rem_indices.is_empty() {
        let rem_crops: Vec<RgbImage> = rem_indices.iter().map(|&i| crops[i].clone()).collect();
        let rem_lines = recognize_rem(&rem_crops)?;
        for (&orig_idx, line) in rem_indices.iter().zip(rem_lines) {
            out[orig_idx] = line;
        }
    }
    Ok(out)
}

struct ProbeCandidateOutcome<W = Arc<TextRecognizer>> {
    score: f32,
    native_chars: usize,
    cfg: ResolvedOcrLanguage,
    sample_text: String,
    lines: Vec<OcrRecLine>,
    rec: W,
    native_indices: Vec<usize>,
}

trait AutoProbeOps {
    type Winner;

    fn recognize_v6(
        &self,
        crops: &[RgbImage],
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrRecLine>>;

    fn probe_candidate(
        &self,
        crops: &[RgbImage],
        cand_code: &str,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Option<ProbeCandidateOutcome<Self::Winner>>>;

    fn recognize_winner(
        &self,
        winner: &Self::Winner,
        crops: &[RgbImage],
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrRecLine>>;
}

struct RealAutoProbeOps<'a> {
    default_engine: &'a RapidOcrEngine,
    split_v6: bool,
    split_winner: bool,
    acc: &'a ResolvedAccelerator,
    lang_dir: Option<&'a Path>,
    probe_engine_opts: OcrEngineOptions,
}

impl AutoProbeOps for RealAutoProbeOps<'_> {
    type Winner = Arc<TextRecognizer>;

    fn recognize_v6(
        &self,
        crops: &[RgbImage],
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrRecLine>> {
        self.default_engine
            .rec
            .recognize_crops_with_cancel(crops, self.split_v6, cancel_check)
    }

    fn probe_candidate(
        &self,
        crops: &[RgbImage],
        cand_code: &str,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Option<ProbeCandidateOutcome<Self::Winner>>> {
        AutoLangState::probe_candidate_rec(
            crops,
            cand_code,
            self.acc,
            self.lang_dir,
            &self.probe_engine_opts,
            cancel_check,
        )
    }

    fn recognize_winner(
        &self,
        winner: &Self::Winner,
        crops: &[RgbImage],
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Vec<OcrRecLine>> {
        winner.recognize_crops_with_cancel(crops, self.split_winner, cancel_check)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum NativeTextHintAction {
    None,
    HardLock {
        script: String,
        cleaned_text: String,
    },
    PrioritizeOnly {
        script: String,
    },
}

fn classify_native_text_hint(
    native_hint: Option<&str>,
    installed_set: &HashSet<String>,
) -> NativeTextHintAction {
    let Some(native_hint) = native_hint else {
        return NativeTextHintAction::None;
    };
    let cleaned_native = native_hint.replace('\u{feff}', "");
    if cleaned_native.trim().is_empty() {
        return NativeTextHintAction::None;
    }
    let Some(hinted_script) = detect_non_v6_script_from_text(&cleaned_native) else {
        return NativeTextHintAction::None;
    };
    if !installed_set.contains(hinted_script) {
        return NativeTextHintAction::None;
    }
    let native_chars = count_script_chars_for(&cleaned_native, hinted_script);
    let total_alpha = cleaned_native.chars().filter(|c| c.is_alphabetic()).count();
    if native_chars >= AUTO_MIN_NATIVE_CHARS
        && total_alpha > 0
        && (native_chars as f32 / total_alpha as f32) >= AUTO_MIN_NATIVE_RATIO
    {
        NativeTextHintAction::HardLock {
            script: hinted_script.to_owned(),
            cleaned_text: cleaned_native,
        }
    } else {
        NativeTextHintAction::PrioritizeOnly {
            script: hinted_script.to_owned(),
        }
    }
}

impl AutoLangState {
    /// Create a fresh unlocked [`AutoLangState`].
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(AutoLangInner::default()),
            probe_mutex: Mutex::new(()),
            parent: None,
        }
    }

    pub(crate) fn new_with_probe_state(
        failed_probe_pages: usize,
        uncertain: bool,
        probe_hint_script: Option<String>,
    ) -> Self {
        Self {
            inner: Mutex::new(AutoLangInner {
                failed_probe_pages,
                uncertain,
                probe_hint_script,
                ..AutoLangInner::default()
            }),
            probe_mutex: Mutex::new(()),
            parent: None,
        }
    }

    fn root(&self) -> &Self {
        self.parent.as_deref().unwrap_or(self)
    }

    /// Return any orientation-discovered script ordering hint from `self` or its root.
    pub(crate) fn probe_hint_script(&self) -> Option<String> {
        {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref hint) = guard.probe_hint_script {
                return Some(hint.clone());
            }
        }
        self.parent.as_ref().and_then(|parent| {
            parent
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .probe_hint_script
                .clone()
        })
    }

    /// Remember a non-v6 script that won orientation or language probing so subsequent passes try it first.
    pub(crate) fn record_probe_hint_script(&self, script: Option<&str>) {
        let Some(script) = script.filter(|s| !s.is_empty()) else {
            return;
        };
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.probe_hint_script = Some(script.to_owned());
        }
        if let Some(ref parent) = self.parent {
            let mut guard = parent.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.probe_hint_script = Some(script.to_owned());
        }
    }

    /// If `self` is a tentative clone whose root became locked by another worker, adopt the root's lock.
    pub(crate) fn sync_from_parent_if_locked(&self) {
        let Some(ref parent) = self.parent else {
            return;
        };
        let parent_snap = {
            let guard = parent.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.locked {
                return;
            }
            guard.clone()
        };
        let mut self_inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self_inner.resolved = parent_snap.resolved;
        self_inner.detected_code = parent_snap.detected_code;
        self_inner.locked = true;
        self_inner.uncertain = parent_snap.uncertain;
        if let Some(hint) = parent_snap.probe_hint_script {
            self_inner.probe_hint_script = Some(hint);
        }
    }

    /// Clone an unlocked [`AutoLangState`] for speculative passes (e.g. `doc_ori` rotated passes).
    ///
    /// Already-locked states return a shared `Arc::clone` of the root with zero copying.
    pub(crate) fn clone_tentative(auto: Option<&Arc<Self>>) -> Option<Arc<Self>> {
        let state = auto?;
        let root = state.parent.as_ref().unwrap_or(state);
        let _probe_guard = root.probe_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let (root_locked, root_hint) = {
            let guard = root.inner.lock().unwrap_or_else(|e| e.into_inner());
            (guard.locked, guard.probe_hint_script.clone())
        };
        if root_locked {
            return Some(Arc::clone(root));
        }
        let (failed_probe_pages, uncertain, state_hint) = {
            let guard = state.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.failed_probe_pages,
                guard.uncertain,
                guard.probe_hint_script.clone(),
            )
        };
        Some(Arc::new(Self {
            inner: Mutex::new(AutoLangInner {
                failed_probe_pages,
                uncertain,
                probe_hint_script: root_hint.or(state_hint),
                ..AutoLangInner::default()
            }),
            probe_mutex: Mutex::new(()),
            parent: Some(Arc::clone(root)),
        }))
    }

    /// Commit a speculative [`AutoLangState`] back to `target` unless `target` is already locked.
    pub(crate) fn commit_tentative(target: Option<&Arc<Self>>, scratch: Option<&Arc<Self>>) {
        let (Some(target), Some(scratch)) = (target, scratch) else {
            return;
        };
        if Arc::ptr_eq(target, scratch) {
            return;
        }
        let scratch_inner = scratch
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // Serialize with active probes (`root.probe_mutex -> inner`) under AutoLangState.
        let _probe_guard = target
            .root()
            .probe_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut target_inner = target.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref hint) = scratch_inner.probe_hint_script
            && target_inner.probe_hint_script.is_none()
        {
            target_inner.probe_hint_script = Some(hint.clone());
        }
        if target_inner.locked {
            return;
        }
        target_inner.failed_probe_pages = target_inner
            .failed_probe_pages
            .max(scratch_inner.failed_probe_pages);
        if scratch_inner.locked {
            target_inner.resolved = scratch_inner.resolved;
            target_inner.detected_code = scratch_inner.detected_code;
            target_inner.locked = true;
            target_inner.uncertain = scratch_inner.uncertain;
        } else {
            target_inner.uncertain = target_inner.uncertain || scratch_inner.uncertain;
        }
    }

    pub(crate) fn commit_from_probe(&self, probe: &Self) {
        let probe_inner = probe
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ref hint) = probe_inner.probe_hint_script {
            self.record_probe_hint_script(Some(hint));
        }
        let mut self_inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self_inner.locked {
            return;
        }
        self_inner.failed_probe_pages = self_inner
            .failed_probe_pages
            .max(probe_inner.failed_probe_pages);
        if probe_inner.locked {
            self_inner.resolved = probe_inner.resolved;
            self_inner.detected_code = probe_inner.detected_code;
            self_inner.locked = true;
            self_inner.uncertain = probe_inner.uncertain;
        } else {
            self_inner.uncertain = self_inner.uncertain || probe_inner.uncertain;
        }
    }

    pub(crate) fn lock_probe(&self) -> std::sync::MutexGuard<'_, ()> {
        self.root()
            .probe_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn detected_code(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .detected_code
            .clone()
    }

    pub fn is_locked(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).locked
    }

    /// Return `true` when auto-language detection fell back without credible script confidence.
    pub fn is_uncertain(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .uncertain
    }

    pub fn resolved_language(&self) -> Option<ResolvedOcrLanguage> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolved
            .clone()
    }

    pub fn failed_probe_pages(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .failed_probe_pages
    }

    #[cfg(test)]
    pub(crate) fn set_test_state(
        &self,
        resolved: Option<ResolvedOcrLanguage>,
        detected_code: Option<String>,
        locked: bool,
        uncertain: bool,
        failed_probe_pages: usize,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.resolved = resolved;
        guard.detected_code = detected_code;
        guard.locked = locked;
        guard.uncertain = uncertain;
        guard.failed_probe_pages = failed_probe_pages;
    }

    fn snapshot_locked(&self) -> Option<(ResolvedOcrLanguage, String)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.locked
            && let (Some(resolved), Some(code)) = (&guard.resolved, &guard.detected_code)
        {
            return Some((resolved.clone(), code.clone()));
        }
        None
    }

    /// Detect (or reuse locked) OCR language for `rgb` and return `(detected_lang, Vec<OcrToken>)`.
    pub fn resolve_for_page(
        &self,
        rgb: &RgbImage,
        acc: &ResolvedAccelerator,
        lang_dir: Option<&Path>,
        hint: Option<&str>,
    ) -> Result<(String, Vec<OcrToken>)> {
        let options = AutoLangOptions {
            lang_dir: lang_dir.map(Path::to_path_buf),
            hint: hint.map(str::to_owned),
            ..Default::default()
        };
        self.resolve_for_page_with_options(rgb, acc, &options)
    }

    /// Detect (or reuse locked) OCR language for `rgb` with full [`AutoLangOptions`].
    pub fn resolve_for_page_with_options(
        &self,
        rgb: &RgbImage,
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
    ) -> Result<(String, Vec<OcrToken>)> {
        self.resolve_for_page_with_cancel(rgb, acc, options, None)
    }

    /// Detect (or reuse locked) OCR language for `rgb`, checking `cancel_check` mid-page.
    pub fn resolve_for_page_with_cancel(
        &self,
        rgb: &RgbImage,
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<(String, Vec<OcrToken>)> {
        check_cancelled(cancel_check)?;
        // Fast path: already locked -> run page OCR concurrently with zero probing lock contention.
        if let Some((locked_cfg, locked_code)) = self.snapshot_locked() {
            let engine = get_shared_ocr_engine_with_options(
                &locked_cfg,
                acc,
                &options.to_engine_options(None),
            )?;
            let include_uk_be_i = is_uk_be_ocr_context(
                "auto",
                options.hint.as_deref(),
                Some(&locked_cfg),
                Some(&locked_code),
            );
            let tokens = engine.run_page_with_cancel(
                rgb,
                options.min_confidence,
                None,
                include_uk_be_i,
                cancel_check,
            )?;
            return Ok((locked_code, tokens));
        }

        let default_en = resolve_ocr_language_by_name(Some("en"), options.lang_dir.as_deref())?;
        let base_engine =
            get_shared_ocr_engine_with_options(&default_en, acc, &options.to_engine_options(None))?;

        check_cancelled(cancel_check)?;
        let raw_quads = base_engine.detect(rgb)?;
        if raw_quads.is_empty() {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }
        let (valid_quads, crops) = base_engine.crop_text_regions(rgb, &raw_quads);
        if crops.is_empty() {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }

        let (code, rec_lines) = self.resolve_crops_inner(
            &crops,
            &[],
            acc,
            options,
            Some((default_en, base_engine)),
            None,
            cancel_check,
        )?;
        let resolved_lang = self.resolved_language();
        let include_uk_be_i = is_uk_be_ocr_context(
            "auto",
            options.hint.as_deref(),
            resolved_lang.as_ref(),
            Some(&code),
        );
        let tokens = assemble_ocr_tokens(
            &valid_quads,
            &rec_lines,
            options.min_confidence,
            0.0,
            0.0,
            include_uk_be_i,
        );
        Ok((code, tokens))
    }

    /// Detect (or reuse locked) OCR script over pre-cropped text lines (for table-ROI pipelines).
    pub fn resolve_crops_with_options(
        &self,
        crops: &[RgbImage],
        header_crop_indices: &[usize],
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
    ) -> Result<(String, Vec<OcrRecLine>)> {
        self.resolve_crops_with_cancel(crops, header_crop_indices, acc, options, None)
    }

    /// Detect (or reuse locked) OCR script over pre-cropped text lines, checking `cancel_check`.
    pub fn resolve_crops_with_cancel(
        &self,
        crops: &[RgbImage],
        header_crop_indices: &[usize],
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<(String, Vec<OcrRecLine>)> {
        self.resolve_crops_inner(
            crops,
            header_crop_indices,
            acc,
            options,
            None,
            None,
            cancel_check,
        )
    }

    /// Detect OCR script while interleaving 180° orientation checks when orientation is unconfirmed.
    pub(crate) fn resolve_crops_with_orientation_cancel(
        &self,
        crops: &[RgbImage],
        header_crop_indices: &[usize],
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
        orientation_180: Option<Orientation180Probe<'_>>,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<(String, Vec<OcrRecLine>)> {
        self.resolve_crops_inner(
            crops,
            header_crop_indices,
            acc,
            options,
            None,
            orientation_180,
            cancel_check,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_crops_inner(
        &self,
        crops: &[RgbImage],
        header_crop_indices: &[usize],
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
        preloaded_v6: Option<(ResolvedOcrLanguage, Arc<RapidOcrEngine>)>,
        orientation_180: Option<Orientation180Probe<'_>>,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<(String, Vec<OcrRecLine>)> {
        check_cancelled(cancel_check)?;
        if let Some((locked_cfg, locked_code)) = self.snapshot_locked() {
            let engine = get_shared_ocr_engine_with_options(
                &locked_cfg,
                acc,
                &options.to_engine_options(None),
            )?;
            let lines =
                engine.recognize_crops_with_cancel(crops, options.split_wh_ratio, cancel_check)?;
            return Ok((locked_code, lines));
        }

        if crops.is_empty() {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }

        let _probe_guard = self.lock_probe();
        self.sync_from_parent_if_locked();
        check_cancelled(cancel_check)?;
        if let Some((locked_cfg, locked_code)) = self.snapshot_locked() {
            drop(_probe_guard);
            let engine = get_shared_ocr_engine_with_options(
                &locked_cfg,
                acc,
                &options.to_engine_options(None),
            )?;
            let lines =
                engine.recognize_crops_with_cancel(crops, options.split_wh_ratio, cancel_check)?;
            return Ok((locked_code, lines));
        }

        let lang_dir = options.lang_dir.as_deref();
        let hint = options.hint.as_deref();
        let (core_cands, extra_cands) =
            list_installed_auto_probe_candidates_partitioned(lang_dir, hint);
        let installed_set: HashSet<String> = core_cands
            .iter()
            .chain(extra_cands.iter())
            .cloned()
            .collect();

        // Orient crops once upfront when `use_cls = true` so Signal 0, PP-OCRv6 probing,
        // Case C candidate probing/stitching, and Page 2+ fast-paths stay consistent without double-CLS.
        let oriented_storage: Option<Vec<RgbImage>> = if options.use_cls {
            check_cancelled(cancel_check)?;
            let cls = if let Some((_, ref eng)) = preloaded_v6
                && let Some(ref c) = eng.cls
            {
                Arc::clone(c)
            } else {
                let en_cfg = resolve_ocr_language_by_name(Some("en"), lang_dir)?;
                get_shared_cls_only(
                    &en_cfg.model_root_dir,
                    acc,
                    &options.to_engine_options(None),
                )?
            };
            let (oriented, _preds) = cls.classify_and_orient_with_cancel(crops, cancel_check)?;
            Some(oriented)
        } else {
            None
        };
        let work_crops: &[RgbImage] = oriented_storage.as_deref().unwrap_or(crops);

        // Signal 0 (0 ms): Embedded PDF Unicode text on hybrid pages reveals dominant non-v6
        // script directly. Require a dominant alpha ratio before hard-locking so English/Latin/CJK
        // pages containing a few Greek SI symbols or a stray foreign name never poison the lock;
        // low-ratio hits are kept only as a candidate-ordering hint if Case C runs.
        let mut native_priority_script: Option<String> = None;
        match classify_native_text_hint(options.native_text_hint.as_deref(), &installed_set) {
            NativeTextHintAction::None => {}
            NativeTextHintAction::PrioritizeOnly { script } => {
                native_priority_script = Some(script);
            }
            NativeTextHintAction::HardLock {
                script,
                cleaned_text,
            } => {
                check_cancelled(cancel_check)?;
                let win_cfg = resolve_ocr_language_by_name(Some(&script), lang_dir)?;
                let detected_code =
                    canonical_detected_lang_code_with_hint(&script, hint, &cleaned_text, lang_dir);
                let engine_opts = options.to_engine_options(Some(true));
                let win_rec = get_shared_rec_only(&win_cfg, acc, &engine_opts)?;
                let lines = win_rec.recognize_crops_with_cancel(
                    work_crops,
                    options.split_wh_ratio,
                    cancel_check,
                )?;
                {
                    let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if !guard.locked {
                        guard.resolved = Some(win_cfg);
                        guard.detected_code = Some(detected_code.clone());
                        guard.locked = true;
                        guard.uncertain = false;
                    }
                }
                return Ok((detected_code, lines));
            }
        }

        let (default_resolved, default_engine, split_v6) = match preloaded_v6 {
            Some((res, eng)) => (res, eng, false),
            None => {
                let res = resolve_ocr_language_by_name(Some("en"), lang_dir)?;
                let eng = get_shared_ocr_engine_with_options(
                    &res,
                    acc,
                    &options.to_engine_options(None),
                )?;
                (res, eng, options.split_wh_ratio)
            }
        };

        let ops = RealAutoProbeOps {
            default_engine: &default_engine,
            split_v6,
            split_winner: options.split_wh_ratio,
            acc,
            lang_dir,
            probe_engine_opts: options.to_engine_options(Some(true)),
        };
        self.resolve_crops_decision_with_ops(
            work_crops,
            header_crop_indices,
            &default_resolved,
            lang_dir,
            hint,
            core_cands,
            extra_cands,
            native_priority_script.as_deref(),
            orientation_180,
            cancel_check,
            &ops,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_crops_decision_with_ops<O: AutoProbeOps>(
        &self,
        work_crops: &[RgbImage],
        header_crop_indices: &[usize],
        default_resolved: &ResolvedOcrLanguage,
        lang_dir: Option<&Path>,
        hint: Option<&str>,
        mut core_cands: Vec<String>,
        mut extra_cands: Vec<String>,
        native_priority_script: Option<&str>,
        orientation_180: Option<Orientation180Probe<'_>>,
        cancel_check: Option<CancelCheck<'_>>,
        ops: &O,
    ) -> Result<(String, Vec<OcrRecLine>)> {
        let probe_indices = select_probe_indices(work_crops, header_crop_indices);
        let probing_all = probe_indices.len() == work_crops.len();
        let probe_crops_owned: Vec<RgbImage>;
        let probe_crops: &[RgbImage] = if probing_all {
            work_crops
        } else {
            probe_crops_owned = probe_indices
                .iter()
                .map(|&i| work_crops[i].clone())
                .collect();
            &probe_crops_owned
        };
        if probe_crops.is_empty() {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }
        let eff_probe_indices: Vec<usize> = if probing_all {
            (0..work_crops.len()).collect()
        } else {
            probe_indices
        };

        // Step 1: Run default PP-OCRv6 (covers EN + 48 Latin + ZH + ZH_TW + JA in one model).
        // Call `rec.recognize_crops_with_cancel` directly because `work_crops` already ran CLS above when `use_cls = true`.
        let v6_lines = ops.recognize_v6(probe_crops, cancel_check)?;
        let mut v6_alpha_scores = Vec::new();
        let mut v6_all_scores = Vec::with_capacity(v6_lines.len());
        let mut v6_sample_parts = Vec::with_capacity(v6_lines.len());
        let mut v6_confident_parts = Vec::new();

        for line in &v6_lines {
            let alpha_cnt = line.text.chars().filter(|c| c.is_alphabetic()).count();
            if line.confidence.is_finite() && alpha_cnt >= 2 {
                v6_alpha_scores.push(line.confidence);
            }
            let sc = if !line.text.trim().is_empty() && line.confidence.is_finite() {
                line.confidence
            } else {
                0.0
            };
            v6_all_scores.push(sc);
            v6_sample_parts.push(line.text.as_str());
            if line.confidence.is_finite() && line.confidence >= AUTO_LOW_CONF_THRESHOLD {
                v6_confident_parts.push(line.text.as_str());
            }
        }

        let v6_med_alpha = median_f32(&v6_alpha_scores);
        let v6_med_all = median_f32(&v6_all_scores);
        let v6_low_count = v6_all_scores
            .iter()
            .filter(|&&s| s < AUTO_LOW_CONF_THRESHOLD)
            .count();
        let v6_low_ratio = v6_low_count as f32 / (v6_all_scores.len().max(1) as f32);
        let v6_sample_text = v6_sample_parts.join(" ");
        let v6_confident_text = v6_confident_parts.join(" ");
        let v6_greek_chars = count_script_chars_for(&v6_sample_text, "el");
        let (wide_probe_count, starved_probe_indices) =
            find_starved_wide_crop_indices(probe_crops, &v6_lines);
        let v6_starved = is_starved_wide_probe(wide_probe_count, starved_probe_indices.len());
        let mut starved_mask = vec![false; probe_crops.len()];
        if v6_starved {
            for &idx in &starved_probe_indices {
                if let Some(slot) = starved_mask.get_mut(idx) {
                    *slot = true;
                }
            }
        }

        let finish_v6 = |lock: bool,
                         set_uncertain: Option<bool>,
                         inc_failed: bool|
         -> Result<(String, Vec<OcrRecLine>)> {
            let code =
                canonical_detected_lang_code_with_hint("en", hint, &v6_confident_text, lang_dir);
            let lines = if probing_all {
                v6_lines.clone()
            } else {
                stitch_precomputed_crops(work_crops, &eff_probe_indices, &v6_lines, |rem| {
                    ops.recognize_v6(rem, cancel_check)
                })?
            };
            {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.locked {
                    if inc_failed {
                        guard.failed_probe_pages += 1;
                    }
                    if let Some(u) = set_uncertain {
                        guard.uncertain = u;
                    }
                    let should_lock = lock
                        || (inc_failed
                            && guard.failed_probe_pages >= AUTO_MAX_DEFERRED_PROBE_PAGES);
                    if should_lock {
                        guard.resolved = Some(default_resolved.clone());
                        guard.detected_code = Some(code.clone());
                        guard.locked = true;
                    }
                }
            }
            Ok((code, lines))
        };

        // Case A: Pure numeric/date page where v6 cleanly recognized almost every crop -> defer locking.
        if !v6_starved
            && v6_alpha_scores.len() < 2
            && v6_med_all >= AUTO_NUMERIC_PAGE_MIN_CONF
            && v6_low_count <= 1
        {
            return finish_v6(false, None, false);
        }

        // Case A2: Too few crops/glyph-width to reliably classify a document script (e.g. a lone
        // cover-page logo or footer stamp on a mostly-digital hybrid PDF). Skip non-v6 probing
        // and defer locking WITHOUT setting `uncertain = true`.
        if probe_crops.len() <= 1 {
            return finish_v6(false, None, false);
        }
        if v6_alpha_scores.len() < 2 && probe_crops.len() == 2 {
            let low_dims: Vec<(u32, u32)> = v6_all_scores
                .iter()
                .zip(probe_crops.iter())
                .filter(|&(&sc, _)| sc < AUTO_LOW_CONF_THRESHOLD)
                .map(|(_, crop)| (crop.width(), crop.height()))
                .collect();
            let max_v6_all = v6_all_scores.iter().copied().fold(0.0_f32, f32::max);
            if low_dims.len() == 1 && max_v6_all >= AUTO_NUMERIC_PAGE_MIN_CONF {
                let (lw, lh) = low_dims[0];
                if lw < 36 || lw < ((1.5_f32 * (lh.max(8) as f32)) as u32) {
                    return finish_v6(false, None, false);
                }
            } else if !low_dims.is_empty() {
                let est_low_chars: f32 = low_dims
                    .iter()
                    .map(|&(lw, lh)| lw as f32 / (lh.max(8) as f32))
                    .sum();
                let v6_non_ws_chars: usize =
                    v6_lines.iter().map(|l| l.text.trim().chars().count()).sum();
                if est_low_chars < 3.0 && v6_non_ws_chars < AUTO_MIN_NATIVE_CHARS {
                    return finish_v6(false, None, false);
                }
            }
        }

        // Case B: Clear PP-OCRv6 fast path -> zero extra candidate probes.
        if !v6_starved
            && v6_alpha_scores.len() >= 2
            && v6_med_alpha >= AUTO_FAST_PATH_MIN_CONF
            && v6_greek_chars < 3
            && v6_low_ratio < AUTO_MAX_FAST_PATH_LOW_RATIO
        {
            return finish_v6(true, Some(false), false);
        }

        let v6_credible = !v6_starved
            && v6_alpha_scores.len() >= 2
            && v6_med_alpha >= AUTO_FALLBACK_LOCK_MIN_CONF
            && v6_low_ratio < AUTO_FALLBACK_LOCK_MAX_LOW_RATIO;

        let finish_v6_with_deferral = || -> Result<(String, Vec<OcrRecLine>)> {
            // Do not permanently lock a multi-page document to PP-OCRv6 when page 1 was degraded,
            // sparse, or mis-oriented and no script achieved credible confidence; defer up to
            // `AUTO_MAX_DEFERRED_PROBE_PAGES` so subsequent readable pages can still detect scripts
            // and clear `uncertain`.
            if !v6_credible {
                finish_v6(false, Some(true), true)
            } else {
                finish_v6(true, Some(false), false)
            }
        };

        // Case C: Probe locally installed non-v6 script models on crops where v6 scored lowest.
        // When orientation is unconfirmed, check already-loaded PP-OCRv6 on 180°-rotated crops
        // FIRST so upside-down EN/Latin/CJK scans short-circuit in 1 pass, and interleave 180°
        // checks per candidate so upside-down non-Latin scans stop as soon as their script wins.
        let v6_weighted_upright = weighted_rec_score(&v6_lines, Some(probe_crops.len()));
        let v6_non_empty_upright = v6_lines
            .iter()
            .filter(|l| !l.text.trim().is_empty())
            .count();
        let mut active_180_probe = orientation_180.filter(|p| {
            !p.crops_180.is_empty()
                && (v6_starved
                    || v6_weighted_upright < ORIENT_HIGH_CONF_SHORTCIRCUIT
                    || v6_non_empty_upright < 3)
        });

        let mut sa_v6_on_h: Option<f32> = None;
        let get_sa_v6_on_h = |cache: &mut Option<f32>, raw_h_crops: &[RgbImage]| -> Result<f32> {
            if let Some(val) = *cache {
                return Ok(val);
            }
            let val = if !raw_h_crops.is_empty() {
                let h_lines = ops.recognize_v6(raw_h_crops, cancel_check)?;
                let (h_wide, h_starved) = find_starved_wide_crop_indices(raw_h_crops, &h_lines);
                if is_starved_wide_probe(h_wide, h_starved.len()) {
                    0.0
                } else {
                    weighted_rec_score(&h_lines, Some(raw_h_crops.len()))
                }
            } else if v6_starved {
                0.0
            } else {
                v6_weighted_upright
            };
            *cache = Some(val);
            Ok(val)
        };

        let mut best_180_score: f32 = 0.0;
        let best_180_code: Option<String> = None;
        if let Some(ref mut probe_180) = active_180_probe {
            let v6_180_lines = ops.recognize_v6(probe_180.crops_180, cancel_check)?;
            let (w180, s180) = find_starved_wide_crop_indices(probe_180.crops_180, &v6_180_lines);
            let sb_v6 = if is_starved_wide_probe(w180, s180.len()) {
                0.0
            } else {
                weighted_rec_score(&v6_180_lines, Some(probe_180.crops_180.len()))
            };
            best_180_score = sb_v6;
            if sb_v6 >= ORIENT_180_MIN_SCORE {
                let sa_h = get_sa_v6_on_h(&mut sa_v6_on_h, probe_180.raw_h_crops)?;
                if sb_v6 > sa_h + ORIENT_180_MIN_MARGIN {
                    *probe_180.rotate_cw = Some(180);
                    return Ok((
                        self.detected_code().unwrap_or_else(|| "en".to_owned()),
                        Vec::new(),
                    ));
                }
            }
        }

        if core_cands.is_empty() && extra_cands.is_empty() {
            if let Some(probe_180) = active_180_probe {
                *probe_180.checked_180 = true;
            }
            return finish_v6_with_deferral();
        }

        let mut ranked_for_cand: Vec<usize> = (0..probe_crops.len()).collect();
        ranked_for_cand.sort_by(|&a, &b| {
            let sa = if starved_mask[a] {
                0.0
            } else {
                v6_all_scores[a]
            };
            let sb = if starved_mask[b] {
                0.0
            } else {
                v6_all_scores[b]
            };
            sa.total_cmp(&sb)
                .then_with(|| probe_crops[b].width().cmp(&probe_crops[a].width()))
        });
        ranked_for_cand.truncate(AUTO_PROBE_CAND_CROPS);

        let cand_orig_indices: Vec<usize> = ranked_for_cand
            .iter()
            .map(|&i| eff_probe_indices[i])
            .collect();
        let cand_probe_crops: Vec<RgbImage> = ranked_for_cand
            .iter()
            .map(|&i| probe_crops[i].clone())
            .collect();
        let v6_cand_scores: Vec<f32> = ranked_for_cand.iter().map(|&i| v6_all_scores[i]).collect();
        let v6_cand_eff_scores: Vec<f32> = ranked_for_cand
            .iter()
            .map(|&i| {
                if starved_mask[i] {
                    0.0
                } else {
                    v6_all_scores[i]
                }
            })
            .collect();
        let starved_cand_positions: Vec<usize> = ranked_for_cand
            .iter()
            .enumerate()
            .filter_map(|(pos, &orig_idx)| starved_mask[orig_idx].then_some(pos))
            .collect();
        let v6_starved_alnum: usize = starved_cand_positions
            .iter()
            .map(|&pos| {
                v6_lines[ranked_for_cand[pos]]
                    .text
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count()
            })
            .sum();
        let v6_cand_baseline = median_f32(&v6_cand_scores);
        let v6_cand_eff_baseline = median_f32(&v6_cand_eff_scores);
        let low_v6_indices: Vec<usize> = v6_cand_eff_scores
            .iter()
            .enumerate()
            .filter_map(|(idx, &s)| (s < AUTO_LOW_CONF_THRESHOLD).then_some(idx))
            .collect();

        // Promote orientation-discovered script hint first, then native-text priority script,
        // then Greek if PP-OCRv6 already emitted >= 3 Greek characters (highest precedence last).
        let hint_script = self.probe_hint_script();
        prioritize_probe_script(&mut core_cands, &mut extra_cands, hint_script.as_deref());
        prioritize_probe_script(&mut core_cands, &mut extra_cands, native_priority_script);
        if v6_greek_chars >= 3 {
            prioritize_probe_script(&mut core_cands, &mut extra_cands, Some("el"));
        }

        type BestCandidate<W> = (f32, f32, f32, String, ProbeCandidateOutcome<W>);
        struct ProbeLoopState<'a, W> {
            best: Option<BestCandidate<W>>,
            active_180_probe: Option<Orientation180Probe<'a>>,
            sa_v6_on_h: Option<f32>,
            best_180_score: f32,
            best_180_code: Option<String>,
            detected_180_early: bool,
            best_upright_cand_weighted: f32,
        }
        let mut loop_state = ProbeLoopState {
            best: None,
            active_180_probe,
            sa_v6_on_h,
            best_180_score,
            best_180_code,
            detected_180_early: false,
            best_upright_cand_weighted: 0.0,
        };
        let mut short_circuited = false;

        let evaluate_candidate = |cand_code: &str,
                                  st: &mut ProbeLoopState<'_, O::Winner>|
         -> Result<bool> {
            check_cancelled(cancel_check)?;
            let is_core_script = is_core_probe_script(cand_code);
            let maybe_outcome = ops.probe_candidate(&cand_probe_crops, cand_code, cancel_check)?;
            let mut qualifies = false;

            if let Some(outcome) = maybe_outcome {
                if st.active_180_probe.is_some() {
                    let sa_cand = weighted_rec_score(&outcome.lines, Some(cand_probe_crops.len()));
                    if sa_cand > st.best_upright_cand_weighted {
                        st.best_upright_cand_weighted = sa_cand;
                    }
                }
                let matched_raw: Vec<f32> = outcome
                    .native_indices
                    .iter()
                    .filter_map(|&idx| v6_cand_scores.get(idx).copied())
                    .collect();
                let raw_baseline = if matched_raw.is_empty() {
                    v6_cand_baseline
                } else {
                    median_f32(&matched_raw)
                };
                let cand_score = outcome.score;
                let cand_chars = outcome.native_chars;
                let total_alpha = outcome
                    .sample_text
                    .chars()
                    .filter(|c| c.is_alphabetic())
                    .count();
                let total_alnum = outcome
                    .sample_text
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .count();
                let cand_starved_alnum: usize = starved_cand_positions
                    .iter()
                    .filter_map(|&pos| outcome.lines.get(pos))
                    .map(|l| l.text.chars().filter(|c| c.is_alphanumeric()).count())
                    .sum();
                let cand_baseline = if v6_starved
                    && !starved_cand_positions.is_empty()
                    && cand_chars >= 12
                    && cand_starved_alnum
                        >= ((v6_starved_alnum as f32) * 2.0).ceil().max(15.0) as usize
                {
                    let matched_eff: Vec<f32> = outcome
                        .native_indices
                        .iter()
                        .filter_map(|&idx| v6_cand_eff_scores.get(idx).copied())
                        .collect();
                    if matched_eff.is_empty() {
                        v6_cand_eff_baseline
                    } else {
                        median_f32(&matched_eff)
                    }
                } else {
                    raw_baseline
                };
                let margin = cand_score - cand_baseline;
                let core_ratio_credible = total_alpha > 0
                    && (cand_chars as f32 / total_alpha as f32) >= 0.70
                    && (total_alnum == 0 || (cand_chars as f32 / total_alnum as f32) >= 0.45);
                // Guard against sparse hallucinations on severely degraded / upside-down foreign-script
                // pages where a candidate emits empty/low-conf noise on most low-v6 crops but lucky
                // strokes on 2-3 crops push `median(native_scores)` past `AUTO_WINNER_MIN_CONF`.
                let low_v6_cand_credible = if low_v6_indices.len() >= 4 {
                    let low_v6_cand_scores: Vec<f32> = low_v6_indices
                        .iter()
                        .filter_map(|&idx| outcome.lines.get(idx))
                        .map(|line| {
                            if !line.text.trim().is_empty() && line.confidence.is_finite() {
                                line.confidence
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    low_v6_cand_scores.len() < 4
                        || median_f32(&low_v6_cand_scores) >= AUTO_CAND_LOW_V6_MIN_MEDIAN
                } else {
                    true
                };
                let clean_qualifies = cand_chars >= AUTO_MIN_NATIVE_CHARS
                    && cand_score >= AUTO_WINNER_MIN_CONF
                    && margin >= AUTO_WINNER_MIN_MARGIN;
                let degraded_qualifies = cand_chars >= AUTO_DEGRADED_WINNER_MIN_CHARS
                    && cand_score >= AUTO_DEGRADED_WINNER_MIN_CONF
                    && margin >= AUTO_DEGRADED_WINNER_MIN_MARGIN;
                qualifies = low_v6_cand_credible && (clean_qualifies || degraded_qualifies);
                if qualifies {
                    let better = st.best.as_ref().is_none_or(|cur| {
                        (cand_score, margin)
                            .partial_cmp(&(cur.0, cur.1))
                            .is_some_and(|o| o.is_gt())
                    });
                    if better {
                        st.best = Some((
                            cand_score,
                            margin,
                            cand_baseline,
                            cand_code.to_owned(),
                            outcome,
                        ));
                    }
                }

                if qualifies
                    && cand_score >= AUTO_SHORT_CIRCUIT_CONF
                    && cand_chars >= 6
                    && margin >= AUTO_SHORT_CIRCUIT_MARGIN
                {
                    return Ok(true);
                }
                // Disjoint core scripts (cyrillic/ar/ko/hi/th/el/he) with strong native char count,
                // strong native script share (preventing e.g. Thai from hallucinating sparse glyphs
                // mixed with ASCII digits/Latin on Hebrew scans and short-circuiting before `he`),
                // and wide margin over v6 can short-circuit immediately without probing remaining
                // scripts; NEVER apply `< 0.90` short-circuit to extra scripts (even when promoted
                // into `core_cands[0]` via hint — preserves Telugu vs Kannada disambiguation).
                if qualifies
                    && is_core_script
                    && core_ratio_credible
                    && cand_score >= AUTO_CORE_SHORT_CIRCUIT_CONF
                    && cand_chars >= AUTO_CORE_SHORT_CIRCUIT_CHARS
                    && margin >= AUTO_CORE_SHORT_CIRCUIT_MARGIN
                {
                    return Ok(true);
                }
            }

            // If orientation is unconfirmed and no upright script has qualified yet, immediately
            // test the same already-cached `cand_code` model on 180°-rotated horizontal crops so
            // upside-down non-Latin scans trigger 180° rotation without probing all remaining packs.
            if !qualifies
                && st.best.is_none()
                && let Some(ref mut probe_180) = st.active_180_probe
                && let Some(out_180) =
                    ops.probe_candidate(probe_180.crops_180, cand_code, cancel_check)?
            {
                let wb_180 = weighted_rec_score(&out_180.lines, Some(probe_180.crops_180.len()));
                if wb_180 > st.best_180_score {
                    st.best_180_score = wb_180;
                    st.best_180_code = Some(cand_code.to_owned());
                }
                let strong_180 = wb_180 >= 0.88
                    || (is_core_script
                        && wb_180 >= ORIENT_CORE_SHORTCIRCUIT_CONF
                        && out_180.native_chars >= ORIENT_CORE_SHORTCIRCUIT_CHARS);
                if strong_180 && wb_180 >= ORIENT_180_MIN_SCORE {
                    let sa_h = get_sa_v6_on_h(&mut st.sa_v6_on_h, probe_180.raw_h_crops)?;
                    let sa_base = sa_h.max(st.best_upright_cand_weighted);
                    if wb_180 > sa_base + ORIENT_180_MIN_MARGIN {
                        *probe_180.rotate_cw = Some(180);
                        self.record_probe_hint_script(Some(cand_code));
                        st.detected_180_early = true;
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        };

        for cand_code in &core_cands {
            if evaluate_candidate(cand_code, &mut loop_state)? {
                short_circuited = true;
                break;
            }
        }
        if loop_state.detected_180_early {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }

        let core_clearly_won =
            loop_state
                .best
                .as_ref()
                .is_some_and(|(score, margin, _, code, outcome)| {
                    is_core_probe_script(code)
                        && *score >= AUTO_WINNER_MIN_CONF
                        && outcome.native_chars >= AUTO_CORE_SKIP_EXTRA_MIN_CHARS
                        && *margin >= AUTO_CORE_SKIP_EXTRA_MIN_MARGIN
                });
        if !short_circuited && !core_clearly_won {
            for cand_code in &extra_cands {
                if evaluate_candidate(cand_code, &mut loop_state)? {
                    break;
                }
            }
        }
        if loop_state.detected_180_early {
            return Ok((
                self.detected_code().unwrap_or_else(|| "en".to_owned()),
                Vec::new(),
            ));
        }

        if loop_state.best.is_none()
            && let Some(probe_180) = loop_state.active_180_probe
        {
            if loop_state.best_180_score >= ORIENT_180_MIN_SCORE {
                let sa_post_base =
                    get_sa_v6_on_h(&mut loop_state.sa_v6_on_h, probe_180.raw_h_crops)?
                        .max(loop_state.best_upright_cand_weighted);
                if loop_state.best_180_score > sa_post_base + ORIENT_180_MIN_MARGIN {
                    *probe_180.rotate_cw = Some(180);
                    self.record_probe_hint_script(loop_state.best_180_code.as_deref());
                    return Ok((
                        self.detected_code().unwrap_or_else(|| "en".to_owned()),
                        Vec::new(),
                    ));
                }
            }
            *probe_180.checked_180 = true;
        }

        if let Some((_best_score, _margin, _best_baseline, best_code, outcome)) = loop_state.best {
            let detected_code = canonical_detected_lang_code_with_hint(
                &best_code,
                hint,
                &outcome.sample_text,
                lang_dir,
            );
            let win_rec = outcome.rec;
            let lines =
                stitch_precomputed_crops(work_crops, &cand_orig_indices, &outcome.lines, |rem| {
                    ops.recognize_winner(&win_rec, rem, cancel_check)
                })?;
            {
                let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.locked {
                    guard.resolved = Some(outcome.cfg);
                    guard.detected_code = Some(detected_code.clone());
                    guard.locked = true;
                    guard.uncertain = false;
                }
            }
            self.record_probe_hint_script(Some(&best_code));
            return Ok((detected_code, lines));
        }

        finish_v6_with_deferral()
    }

    fn probe_candidate_rec(
        probe_crops: &[RgbImage],
        cand_code: &str,
        acc: &ResolvedAccelerator,
        lang_dir: Option<&Path>,
        engine_opts: &OcrEngineOptions,
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<Option<ProbeCandidateOutcome>> {
        use std::sync::atomic::{AtomicBool, Ordering};

        check_cancelled(cancel_check)?;
        let Ok(cand_cfg) = resolve_ocr_language_by_name(Some(cand_code), lang_dir) else {
            return Ok(None);
        };
        let Ok(rec) = get_shared_rec_only(&cand_cfg, acc, engine_opts) else {
            return Ok(None);
        };
        let tripped = AtomicBool::new(false);
        let trip_cb = cancel_check.map(|cb| {
            let tripped_ref = &tripped;
            move || -> Result<()> {
                let res = cb();
                if res.is_err() {
                    tripped_ref.store(true, Ordering::Relaxed);
                }
                res
            }
        });
        let lines = match rec.recognize_crops_with_cancel(
            probe_crops,
            false,
            trip_cb.as_ref().map(|f| f as CancelCheck<'_>),
        ) {
            Ok(lines) => lines,
            Err(err)
                if tripped.load(Ordering::Relaxed)
                    || matches!(err, PdfToCsvError::Cancelled(_)) =>
            {
                return Err(err);
            }
            Err(_) => return Ok(None),
        };
        let Some((score, native_chars, native_indices)) =
            evaluate_candidate_native_lines(&lines, cand_code, probe_crops.len())
        else {
            return Ok(None);
        };

        let sample_text = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Some(ProbeCandidateOutcome {
            score,
            native_chars,
            cfg: cand_cfg,
            sample_text,
            lines,
            rec,
            native_indices,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::resolve_accelerator;
    use crate::models::DeviceMode;

    #[test]
    fn normalize_min_confidence_clamps_and_canonicalizes_zero_and_non_finite() {
        assert_eq!(normalize_min_confidence(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(normalize_min_confidence(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(normalize_min_confidence(-0.25), 0.0);
        assert_eq!(normalize_min_confidence(f32::NAN), 0.0);
        assert_eq!(normalize_min_confidence(f32::INFINITY), 0.0);
        assert_eq!(normalize_min_confidence(0.85), 0.85);
        assert_eq!(normalize_min_confidence(1.75), 1.0);
    }

    #[test]
    fn engine_cache_separates_min_confidence_while_sharing_submodels() {
        let resolved_en = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let rapid = &resolved_en.model_root_dir;
        let ort_ready = !crate::download::is_offline_mode()
            || crate::runtime::get_runtime_status(None)
                .into_iter()
                .any(|s| s.kind == crate::runtime::RuntimeKind::OnnxRuntime && s.installed);
        if !ort_ready
            || !rapid.join("PP-OCRv6_det_small.onnx").is_file()
            || !rapid.join("PP-OCRv6_rec_small.onnx").is_file()
        {
            return;
        }
        let acc = resolve_accelerator(DeviceMode::Cpu, 0, false, None).unwrap();
        let eng_default = get_shared_ocr_engine(&resolved_en, &acc).unwrap();
        let eng_neg_zero = get_shared_ocr_engine_with_options(
            &resolved_en,
            &acc,
            &OcrEngineOptions {
                min_confidence: -0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let eng_high = get_shared_ocr_engine_with_options(
            &resolved_en,
            &acc,
            &OcrEngineOptions {
                min_confidence: 0.85,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(Arc::ptr_eq(&eng_default, &eng_neg_zero));
        assert!(!Arc::ptr_eq(&eng_default, &eng_high));
        assert_eq!(eng_default.default_min_confidence(), 0.0);
        assert_eq!(eng_high.default_min_confidence(), 0.85);
        assert!(Arc::ptr_eq(&eng_default.det, &eng_high.det));
        assert!(Arc::ptr_eq(&eng_default.rec, &eng_high.rec));
    }

    #[test]
    fn auto_lang_state_tentative_clone_and_monotonic_commit() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();

        let target = Arc::new(AutoLangState::new());
        let scratch = AutoLangState::clone_tentative(Some(&target)).unwrap();
        assert!(!Arc::ptr_eq(&target, &scratch));

        // Tainting scratch must NOT mutate target until explicitly committed.
        scratch.set_test_state(Some(en_cfg.clone()), Some("en".to_owned()), true, true, 2);
        assert!(!target.is_locked());
        assert!(!target.is_uncertain());
        assert_eq!(target.failed_probe_pages(), 0);

        // Once target is locked cleanly, committing a tainted scratch is a monotonic no-op.
        target.set_test_state(Some(ar_cfg.clone()), Some("ar".to_owned()), true, false, 0);
        AutoLangState::commit_tentative(Some(&target), Some(&scratch));
        assert_eq!(target.detected_code().as_deref(), Some("ar"));
        assert!(!target.is_uncertain());
        assert_eq!(target.failed_probe_pages(), 0);

        // Cloning an already-locked state reuses the shared Arc without allocating a scratch clone.
        let locked_clone = AutoLangState::clone_tentative(Some(&target)).unwrap();
        assert!(Arc::ptr_eq(&target, &locked_clone));

        // Committing an unlocked uncertain scratch onto an unlocked target propagates both counters.
        let target2 = Arc::new(AutoLangState::new());
        let scratch2 = AutoLangState::clone_tentative(Some(&target2)).unwrap();
        scratch2.set_test_state(None, None, false, true, 2);
        AutoLangState::commit_tentative(Some(&target2), Some(&scratch2));
        assert!(!target2.is_locked());
        assert!(target2.is_uncertain());
        assert_eq!(target2.failed_probe_pages(), 2);

        // Committing a clean locked scratch clears uncertainty on target2.
        let scratch3 = AutoLangState::clone_tentative(Some(&target2)).unwrap();
        scratch3.set_test_state(Some(ar_cfg), Some("ar".to_owned()), true, false, 2);
        AutoLangState::commit_tentative(Some(&target2), Some(&scratch3));
        assert!(target2.is_locked());
        assert_eq!(target2.detected_code().as_deref(), Some("ar"));
        assert!(!target2.is_uncertain());
    }

    #[test]
    fn auto_lang_ignores_low_conf_ja_hallucinations_and_defers_lock_on_degraded_page() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();
        let crops5: Vec<RgbImage> = (0..5)
            .map(|_| RgbImage::from_pixel(160, 32, image::Rgb([255, 255, 255])))
            .collect();
        let crops6: Vec<RgbImage> = (0..6)
            .map(|_| RgbImage::from_pixel(160, 32, image::Rgb([255, 255, 255])))
            .collect();

        struct MockAutoOps {
            v6: Vec<OcrRecLine>,
            cand: Option<ProbeCandidateOutcome<()>>,
        }
        impl AutoProbeOps for MockAutoOps {
            type Winner = ();
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(self.v6.iter().take(crops.len()).cloned().collect())
            }
            fn probe_candidate(
                &self,
                _crops: &[RgbImage],
                _cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                Ok(self.cand.as_ref().map(|c| ProbeCandidateOutcome {
                    score: c.score,
                    native_chars: c.native_chars,
                    cfg: c.cfg.clone(),
                    sample_text: c.sample_text.clone(),
                    lines: c.lines.clone(),
                    rec: (),
                    native_indices: c.native_indices.clone(),
                }))
            }
            fn recognize_winner(
                &self,
                _winner: &(),
                crops: &[RgbImage],
                cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                check_cancelled(cancel_check)?;
                Ok(vec![
                    OcrRecLine {
                        text: "ok".to_owned(),
                        confidence: 0.95,
                    };
                    crops.len()
                ])
            }
        }

        let make_lines = |pairs: &[(&str, f32)]| -> Vec<OcrRecLine> {
            pairs
                .iter()
                .map(|(t, c)| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: *c,
                })
                .collect()
        };

        // 1. Confident English crops + low-conf (<0.70) Hiragana hallucinations -> locks 'en', NEVER 'ja'.
        let state_halluc = AutoLangState::new();
        let ops_halluc = MockAutoOps {
            v6: make_lines(&[
                ("Quarterly Report", 0.96),
                ("Revenue Summary", 0.95),
                ("Total Sales", 0.94),
                ("Net Margin", 0.93),
                ("A33つ", 0.55),
                ("Rらっっ", 0.32),
            ]),
            cand: None,
        };
        let (code1, _) = state_halluc
            .resolve_crops_decision_with_ops(
                &crops6,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_halluc,
            )
            .unwrap();
        assert_eq!(code1, "en");
        assert!(state_halluc.is_locked());
        assert_eq!(state_halluc.detected_code().as_deref(), Some("en"));
        assert!(!state_halluc.is_uncertain());

        // 2. Degraded page 1 (v6 low-conf Kana + ar < 0.72) -> defers lock with uncertain=true;
        //    clean Arabic page 2 then probes & locks 'ar' and resets uncertain=false!
        let state_multi = AutoLangState::new();
        let degraded_v6 = make_lines(&[
            ("A33つ", 0.55),
            ("Rらっっ", 0.32),
            ("かう", 0.12),
            ("100", 0.85),
            ("こ", 0.21),
        ]);
        let ops_deg_p1 = MockAutoOps {
            v6: degraded_v6.clone(),
            cand: Some(ProbeCandidateOutcome {
                score: 0.48,
                native_chars: 8,
                cfg: ar_cfg.clone(),
                sample_text: "ي ل ا ع".to_owned(),
                lines: make_lines(&[("ي ل ا ع", 0.48); 5]),
                rec: (),
                native_indices: vec![0, 1, 2],
            }),
        };
        state_multi
            .resolve_crops_decision_with_ops(
                &crops5,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_deg_p1,
            )
            .unwrap();
        assert!(!state_multi.is_locked());
        assert_eq!(state_multi.detected_code(), None);
        assert!(state_multi.is_uncertain());
        assert_eq!(state_multi.failed_probe_pages(), 1);

        let ops_clean_p2 = MockAutoOps {
            v6: degraded_v6.clone(),
            cand: Some(ProbeCandidateOutcome {
                score: 0.96,
                native_chars: 18,
                cfg: ar_cfg.clone(),
                sample_text: "الإجمالي الكمية الفئة".to_owned(),
                lines: make_lines(&[
                    ("الإجمالي", 0.97),
                    ("الكمية", 0.98),
                    ("الفئة", 0.95),
                    ("100", 0.99),
                    ("حاسوب", 0.96),
                ]),
                rec: (),
                native_indices: vec![0, 1, 2, 4],
            }),
        };
        let (code2, _) = state_multi
            .resolve_crops_decision_with_ops(
                &crops5,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_clean_p2,
            )
            .unwrap();
        assert_eq!(code2, "ar");
        assert!(state_multi.is_locked());
        assert_eq!(state_multi.detected_code().as_deref(), Some("ar"));
        assert!(!state_multi.is_uncertain());

        // 3. Repeatedly degraded pages cap deferred probes at 3 pages, lock 'en' (never 'ja'),
        //    and keep uncertain=true.
        let state_cap = AutoLangState::new();
        let ops_fail = MockAutoOps {
            v6: degraded_v6,
            cand: None,
        };
        for page_i in 1..=2 {
            state_cap
                .resolve_crops_decision_with_ops(
                    &crops5,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec!["ar".to_owned()],
                    vec![],
                    None,
                    None,
                    None,
                    &ops_fail,
                )
                .unwrap();
            assert!(!state_cap.is_locked(), "page {page_i} should defer");
            assert!(
                state_cap.is_uncertain(),
                "page {page_i} should be uncertain"
            );
        }
        state_cap
            .resolve_crops_decision_with_ops(
                &crops5,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_fail,
            )
            .unwrap();
        assert!(state_cap.is_locked());
        assert_eq!(state_cap.detected_code().as_deref(), Some("en"));
        assert!(state_cap.is_uncertain());
    }

    #[test]
    fn starved_wide_non_latin_crops_bypass_v6_fast_path_and_lock_cyrillic() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ru_cfg = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let wide_crops: Vec<RgbImage> = (0..6)
            .map(|_| RgbImage::from_pixel(300, 24, image::Rgb([255, 255, 255])))
            .collect();
        let make_lines = |pairs: &[(&str, f32)]| -> Vec<OcrRecLine> {
            pairs
                .iter()
                .map(|(t, c)| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: *c,
                })
                .collect()
        };

        struct StarvedMockOps {
            v6: Vec<OcrRecLine>,
            ru_cfg: Option<ResolvedOcrLanguage>,
            ru_lines: Vec<OcrRecLine>,
            probed_cands: std::sync::atomic::AtomicUsize,
        }
        impl AutoProbeOps for StarvedMockOps {
            type Winner = ();
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(self.v6.iter().take(crops.len()).cloned().collect())
            }
            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                cand_code: &str,
                _: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<Self::Winner>>> {
                self.probed_cands
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if cand_code == "cyrillic"
                    && let Some(ref cfg) = self.ru_cfg
                    && let Some((score, native_chars, native_indices)) =
                        evaluate_candidate_native_lines(&self.ru_lines, cand_code, crops.len())
                {
                    let sample_text = self
                        .ru_lines
                        .iter()
                        .map(|l| l.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    Ok(Some(ProbeCandidateOutcome {
                        score,
                        native_chars,
                        cfg: cfg.clone(),
                        sample_text,
                        lines: self.ru_lines.clone(),
                        rec: (),
                        native_indices,
                    }))
                } else {
                    Ok(None)
                }
            }
            fn recognize_winner(
                &self,
                _: &Self::Winner,
                crops: &[RgbImage],
                _: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: "Вардарска Дивизија".to_owned(),
                        confidence: 0.92,
                    };
                    crops.len()
                ])
            }
        }

        // 1. PP-OCRv6 emits high-conf 1-2 char homoglyphs on wide 300x24 Cyrillic lines ->
        //    must be flagged starved, skip Case B fast-path, probe Cyrillic, and lock "ru".
        let starved_ops = StarvedMockOps {
            v6: make_lines(&[
                ("12", 0.93),
                ("AH", 0.91),
                ("OM", 0.90),
                ("", 0.0),
                ("P", 0.89),
                ("X", 0.88),
            ]),
            ru_cfg: Some(ru_cfg),
            ru_lines: make_lines(&[
                ("Поред наше Дивизије", 0.92),
                ("Вардарска Дивизија", 0.91),
                ("Драгутин Милутиновић", 0.90),
                ("у Ђаковици је било", 0.91),
                ("пуно других јединица", 0.92),
                ("главна јединица била", 0.90),
            ]),
            probed_cands: std::sync::atomic::AtomicUsize::new(0),
        };
        let state_ru = AutoLangState::new();
        let (code, _) = state_ru
            .resolve_crops_decision_with_ops(
                &wide_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &starved_ops,
            )
            .unwrap();
        assert_eq!(code, "ru");
        assert!(state_ru.is_locked());
        assert_eq!(
            starved_ops
                .probed_cands
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );

        // 2. Normal wide English lines must NOT be flagged starved -> Case B fast-path with 0 probes.
        let en_ops = StarvedMockOps {
            v6: make_lines(&[
                ("Quarterly Revenue Summary", 0.96),
                ("Operating Expenses Total", 0.95),
                ("North America Commercial", 0.94),
                ("Gross Operating Margin", 0.95),
                ("Customer Support Costs", 0.93),
                ("Consolidated Net Income", 0.96),
            ]),
            ru_cfg: None,
            ru_lines: Vec::new(),
            probed_cands: std::sync::atomic::AtomicUsize::new(0),
        };
        let state_en = AutoLangState::new();
        let (code_en, _) = state_en
            .resolve_crops_decision_with_ops(
                &wide_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &en_ops,
            )
            .unwrap();
        assert_eq!(code_en, "en");
        assert!(state_en.is_locked());
        assert_eq!(
            en_ops
                .probed_cands
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        // 3. Credible multi-char Japanese/Chinese text in wide crops must NOT be flagged starved,
        //    whereas low-confidence CJK, single-glyph CJK hallucinations, and Korean Hangul MUST be.
        let (_, cjk_starved) = find_starved_wide_crop_indices(
            &wide_crops,
            &make_lines(&[
                ("売上高", 0.95),
                ("営業利益", 0.94),
                ("経常利益", 0.93),
                ("当期純利益", 0.96),
                ("総資産", 0.94),
                ("純資産", 0.95),
            ]),
        );
        assert!(cjk_starved.is_empty());

        let (_, cjk_halluc_starved) = find_starved_wide_crop_indices(
            &wide_crops,
            &make_lines(&[
                ("一", 0.89),       // single Han stroke hallucination
                ("売上高", 0.45),   // low-conf CJK
                ("합계", 0.92),     // Korean Hangul (non-v6 script)
                ("口", 0.86),       // single Han stroke hallucination
                ("金額", f32::NAN), // non-finite conf
                ("총액", 0.91),     // Korean Hangul
            ]),
        );
        assert_eq!(cjk_halluc_starved, vec![0, 1, 2, 3, 4, 5]);

        // 4. Mixed bilingual/numeric table (4 starved wide Cyrillic headers + 6 non-starved
        //    numeric/English cells): the 2.0x alnum gate evaluates strictly over starved crops so
        //    non-starved numeric cells never drown out Cyrillic recovery.
        let mut mixed_crops: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(300, 24, image::Rgb([255, 255, 255])))
            .collect();
        mixed_crops
            .extend((0..6).map(|_| RgbImage::from_pixel(90, 24, image::Rgb([255, 255, 255]))));
        let mixed_v6 = make_lines(&[
            ("12", 0.92),
            ("AH", 0.91),
            ("OM", 0.90),
            ("P", 0.89),
            ("2026-01-15", 0.98),
            ("INV-004821", 0.97),
            ("USD 14,500", 0.98),
            ("SKU-998812", 0.96),
            ("QTY 12,340", 0.97),
            ("TAX 08.50%", 0.96),
        ]);
        // Ranked order puts the 4 starved crops first (0..4), then the 6 non-starved numeric cells.
        let mixed_ru_lines = make_lines(&[
            ("Поред наше Дивизије", 0.92),
            ("Вардарска Дивизија", 0.91),
            ("Драгутин Милутиновић", 0.90),
            ("главна јединица била", 0.91),
            ("2026-01", 0.95),
            ("004821", 0.94),
            ("14,500", 0.96),
            ("998812", 0.95),
            ("12,340", 0.95),
            ("08.50%", 0.94),
        ]);
        let mixed_ru_cfg = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let mixed_ops = StarvedMockOps {
            v6: mixed_v6,
            ru_cfg: Some(mixed_ru_cfg),
            ru_lines: mixed_ru_lines,
            probed_cands: std::sync::atomic::AtomicUsize::new(0),
        };
        let state_mixed = AutoLangState::new();
        let (code_mixed, _) = state_mixed
            .resolve_crops_decision_with_ops(
                &mixed_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &mixed_ops,
            )
            .unwrap();
        assert_eq!(code_mixed, "ru");
        assert!(state_mixed.is_locked());
    }

    #[test]
    fn auto_lang_uncertain_transitions_and_stage2_winner_cancel_check() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();
        let crops4: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();

        struct Stage2CancelOps {
            v6: Vec<OcrRecLine>,
            cand: Option<ProbeCandidateOutcome<()>>,
            stage2_called: AtomicBool,
        }
        impl AutoProbeOps for Stage2CancelOps {
            type Winner = ();
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                check_cancelled(cancel_check)?;
                Ok(self.v6.iter().cycle().take(crops.len()).cloned().collect())
            }
            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                _cand_code: &str,
                cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                check_cancelled(cancel_check)?;
                Ok(self.cand.as_ref().map(|c| ProbeCandidateOutcome {
                    score: c.score,
                    native_chars: c.native_chars,
                    cfg: c.cfg.clone(),
                    sample_text: c.sample_text.clone(),
                    lines: c.lines.iter().cycle().take(crops.len()).cloned().collect(),
                    rec: (),
                    native_indices: (0..crops.len()).collect(),
                }))
            }
            fn recognize_winner(
                &self,
                _winner: &(),
                crops: &[RgbImage],
                cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                self.stage2_called.store(true, Ordering::SeqCst);
                check_cancelled(cancel_check)?;
                Ok(vec![
                    OcrRecLine {
                        text: "حاسوب".to_owned(),
                        confidence: 0.96,
                    };
                    crops.len()
                ])
            }
        }

        // 1. Clean pure-numeric page (Case A): deferred, NOT uncertain.
        let num_state = AutoLangState::new();
        let num_ops = Stage2CancelOps {
            v6: ["100", "200", "300", "400"]
                .iter()
                .map(|t| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: 0.97,
                })
                .collect(),
            cand: None,
            stage2_called: AtomicBool::new(false),
        };
        num_state
            .resolve_crops_decision_with_ops(
                &crops4,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &num_ops,
            )
            .unwrap();
        assert!(!num_state.is_locked());
        assert!(!num_state.is_uncertain());

        // 2. Offline fallback (no candidate models installed) with non-credible v6 -> defers up
        //    to AUTO_MAX_DEFERRED_PROBE_PAGES (3) so later readable v6 pages (e.g. ja/zh) can still
        //    lock cleanly, then locks with uncertain=true on page 3.
        let offline_state = AutoLangState::new();
        let offline_ops = Stage2CancelOps {
            v6: vec![
                OcrRecLine {
                    text: "??".to_owned(),
                    confidence: 0.35,
                },
                OcrRecLine {
                    text: "x".to_owned(),
                    confidence: 0.30,
                },
                OcrRecLine {
                    text: "1".to_owned(),
                    confidence: 0.42,
                },
                OcrRecLine {
                    text: String::new(),
                    confidence: 0.20,
                },
            ],
            cand: None,
            stage2_called: AtomicBool::new(false),
        };
        for page_i in 1..=2 {
            offline_state
                .resolve_crops_decision_with_ops(
                    &crops4,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec![],
                    vec![],
                    None,
                    None,
                    None,
                    &offline_ops,
                )
                .unwrap();
            assert!(
                !offline_state.is_locked(),
                "offline page {page_i} should defer"
            );
            assert!(offline_state.is_uncertain());
        }
        offline_state
            .resolve_crops_decision_with_ops(
                &crops4,
                &[],
                &en_cfg,
                None,
                None,
                vec![],
                vec![],
                None,
                None,
                None,
                &offline_ops,
            )
            .unwrap();
        assert!(offline_state.is_locked());
        assert!(offline_state.is_uncertain());

        // 2b. Offline recovery: degraded page 1 (uncertain=true, unlocked) followed by clean
        //     Japanese page 2 with Kana clears `uncertain` and locks `"ja"` even with zero candidates!
        let offline_ja_state = AutoLangState::new();
        offline_ja_state
            .resolve_crops_decision_with_ops(
                &crops4,
                &[],
                &en_cfg,
                None,
                None,
                vec![],
                vec![],
                None,
                None,
                None,
                &offline_ops,
            )
            .unwrap();
        assert!(!offline_ja_state.is_locked());
        assert!(offline_ja_state.is_uncertain());
        let ja_ops = Stage2CancelOps {
            v6: ["合計です", "単価データ", "数量リスト", "備考メモ"]
                .iter()
                .map(|t| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: 0.96,
                })
                .collect(),
            cand: None,
            stage2_called: AtomicBool::new(false),
        };
        let (ja_code, _) = offline_ja_state
            .resolve_crops_decision_with_ops(
                &crops4,
                &[],
                &en_cfg,
                None,
                None,
                vec![],
                vec![],
                None,
                None,
                None,
                &ja_ops,
            )
            .unwrap();
        assert_eq!(ja_code, "ja");
        assert!(offline_ja_state.is_locked());
        assert_eq!(offline_ja_state.detected_code().as_deref(), Some("ja"));
        assert!(!offline_ja_state.is_uncertain());

        // 3. Stage-2 winning non-v6 recognizer receives cancel_check on remaining non-probe crops.
        let crops20: Vec<RgbImage> = (0..20)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();
        let stage2_state = AutoLangState::new();
        let stage2_ops = Stage2CancelOps {
            v6: vec![OcrRecLine {
                text: "??".to_owned(),
                confidence: 0.30,
            }],
            cand: Some(ProbeCandidateOutcome {
                score: 0.95,
                native_chars: 18,
                cfg: ar_cfg,
                sample_text: "المنتج الكمية السعر".to_owned(),
                lines: vec![OcrRecLine {
                    text: "المنتج".to_owned(),
                    confidence: 0.95,
                }],
                rec: (),
                native_indices: vec![0, 1, 2],
            }),
            stage2_called: AtomicBool::new(false),
        };
        let cancel_on_stage2 = || -> Result<()> {
            if stage2_ops.stage2_called.load(Ordering::SeqCst) {
                return Err(PdfToCsvError::cancelled("stage2 winner aborted"));
            }
            Ok(())
        };
        let err = stage2_state
            .resolve_crops_decision_with_ops(
                &crops20,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                Some(&cancel_on_stage2),
                &stage2_ops,
            )
            .expect_err("Stage-2 winning recognizer must obey cancel_check");
        assert!(matches!(err, PdfToCsvError::Cancelled(ref m) if m == "stage2 winner aborted"));
        assert!(stage2_ops.stage2_called.load(Ordering::SeqCst));
        // Cancelling mid-Stage-2 must not leave the public AutoLangState locked/mutated.
        assert!(!stage2_state.is_locked());
        assert_eq!(stage2_state.detected_code(), None);
        assert!(!stage2_state.is_uncertain());
    }

    #[test]
    fn commit_tentative_serializes_with_probe_mutex_and_commit_from_probe_is_monotonic() {
        use std::sync::Barrier;

        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();

        // 1. commit_from_probe must never overwrite an already-locked state.
        let locked_target = Arc::new(AutoLangState::new());
        locked_target.set_test_state(Some(ar_cfg.clone()), Some("ar".to_owned()), true, false, 0);
        let stale_probe = AutoLangState::new();
        stale_probe.set_test_state(Some(en_cfg.clone()), Some("en".to_owned()), true, true, 3);
        locked_target.commit_from_probe(&stale_probe);
        assert!(locked_target.is_locked());
        assert_eq!(locked_target.detected_code().as_deref(), Some("ar"));
        assert!(!locked_target.is_uncertain());
        assert_eq!(locked_target.failed_probe_pages(), 0);

        // 2. commit_tentative waits on target.probe_mutex so an active probe finishes cleanly first.
        let shared = Arc::new(AutoLangState::new());
        let scratch = AutoLangState::clone_tentative(Some(&shared)).unwrap();
        scratch.set_test_state(Some(en_cfg), Some("en".to_owned()), true, true, 2);

        let barrier = Arc::new(Barrier::new(2));
        let shared_t = Arc::clone(&shared);
        let barrier_t = Arc::clone(&barrier);
        let handle = std::thread::spawn(move || {
            barrier_t.wait();
            AutoLangState::commit_tentative(Some(&shared_t), Some(&scratch));
        });

        {
            let _probe_guard = shared.lock_probe();
            barrier.wait();
            // While holding probe_mutex, commit_tentative in the other thread must block.
            std::thread::sleep(std::time::Duration::from_millis(15));
            assert!(!shared.is_locked());
            let clean_probe = AutoLangState::new();
            clean_probe.set_test_state(Some(ar_cfg), Some("ar".to_owned()), true, false, 0);
            shared.commit_from_probe(&clean_probe);
        }
        handle.join().unwrap();

        // Clean probe won under probe_mutex; delayed commit_tentative must be a monotonic no-op.
        assert!(shared.is_locked());
        assert_eq!(shared.detected_code().as_deref(), Some("ar"));
        assert!(!shared.is_uncertain());
        assert_eq!(shared.failed_probe_pages(), 0);
    }

    #[test]
    fn hebrew_short_circuit_does_not_fire_on_earlier_non_hebrew_best_candidate() {
        struct MultiCandOps {
            en_cfg: ResolvedOcrLanguage,
            ar_cfg: ResolvedOcrLanguage,
            he_cfg: ResolvedOcrLanguage,
            ru_cfg: ResolvedOcrLanguage,
            probed: Mutex<Vec<String>>,
        }

        impl AutoProbeOps for MultiCandOps {
            type Winner = String;

            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(crops
                    .iter()
                    .map(|_| OcrRecLine {
                        text: "??".to_owned(),
                        confidence: 0.45,
                    })
                    .collect())
            }

            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<Self::Winner>>> {
                self.probed.lock().unwrap().push(cand_code.to_owned());
                let mk = |score: f32, native_chars: usize, cfg: ResolvedOcrLanguage, txt: &str| {
                    Some(ProbeCandidateOutcome {
                        score,
                        native_chars,
                        cfg,
                        sample_text: txt.to_owned(),
                        lines: crops
                            .iter()
                            .map(|_| OcrRecLine {
                                text: txt.to_owned(),
                                confidence: score,
                            })
                            .collect(),
                        rec: cand_code.to_owned(),
                        native_indices: (0..crops.len()).collect(),
                    })
                };
                match cand_code {
                    "ar" => Ok(mk(
                        0.78,
                        20,
                        self.ar_cfg.clone(),
                        "المنتج الكمية السعر الإجمالي",
                    )),
                    "he" => Ok(mk(0.40, 10, self.he_cfg.clone(), "שלום עולם בדיקה")),
                    "cyrillic" => Ok(mk(
                        0.96,
                        20,
                        self.ru_cfg.clone(),
                        "Наименование Количество Сумма",
                    )),
                    _ => Ok(mk(0.10, 0, self.en_cfg.clone(), "")),
                }
            }

            fn recognize_winner(
                &self,
                _winner: &Self::Winner,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(crops
                    .iter()
                    .map(|_| OcrRecLine {
                        text: "Сумма".to_owned(),
                        confidence: 0.96,
                    })
                    .collect())
            }
        }

        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        let ru_cfg = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let ops = MultiCandOps {
            en_cfg: en_cfg.clone(),
            ar_cfg,
            he_cfg,
            ru_cfg,
            probed: Mutex::new(Vec::new()),
        };
        let crops: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();
        let state = AutoLangState::new();
        let (code, _lines) = state
            .resolve_crops_decision_with_ops(
                &crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned(), "he".to_owned(), "cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops,
            )
            .unwrap();
        assert_eq!(code, "ru");
        assert_eq!(
            *ops.probed.lock().unwrap(),
            vec!["ar".to_owned(), "he".to_owned(), "cyrillic".to_owned()]
        );
        assert!(state.is_locked());
        assert_eq!(state.detected_code().as_deref(), Some("ru"));
    }

    #[test]
    fn auto_lang_rejects_sparse_candidate_hallucination_on_degraded_crops() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();

        struct SparseHallucOps {
            v6: Vec<OcrRecLine>,
            cand_lines: Vec<OcrRecLine>,
            cand_score: f32,
            cand_chars: usize,
            cand_cfg: ResolvedOcrLanguage,
            cand_sample: String,
            native_indices: Vec<usize>,
        }
        impl AutoProbeOps for SparseHallucOps {
            type Winner = ();
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(self.v6.iter().take(crops.len()).cloned().collect())
            }
            fn probe_candidate(
                &self,
                _crops: &[RgbImage],
                _cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                Ok(Some(ProbeCandidateOutcome {
                    score: self.cand_score,
                    native_chars: self.cand_chars,
                    cfg: self.cand_cfg.clone(),
                    sample_text: self.cand_sample.clone(),
                    lines: self.cand_lines.clone(),
                    rec: (),
                    native_indices: self.native_indices.clone(),
                }))
            }
            fn recognize_winner(
                &self,
                _winner: &(),
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: "ok".to_owned(),
                        confidence: 0.95,
                    };
                    crops.len()
                ])
            }
        }

        let mk = |pairs: &[(&str, f32)]| -> Vec<OcrRecLine> {
            pairs
                .iter()
                .map(|(t, c)| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: *c,
                })
                .collect()
        };

        // 10 degraded low-v6 crops where Hebrew only matches 3 noisy crops (median=0.75)
        // while emitting empty/low-conf garbage on the other 7 crops (low-v6 median ~0.36 < 0.55).
        let crops10: Vec<RgbImage> = (0..10)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();
        let degraded_ops = SparseHallucOps {
            v6: mk(&[
                ("a", 0.30),
                ("b", 0.32),
                ("c", 0.34),
                ("d", 0.35),
                ("e", 0.38),
                ("f", 0.40),
                ("g", 0.42),
                ("h", 0.44),
                ("i", 0.46),
                ("j", 0.48),
            ]),
            cand_lines: mk(&[
                ("ן ן סי", 0.52),
                ("v", 0.71),
                ("", 0.0),
                ("", 0.0),
                ("לייו", 0.75),
                ("o", 0.35),
                ("", 0.0),
                ("7", 0.37),
                ("", 0.45),
                ("ן ן", 0.75),
            ]),
            cand_score: 0.75,
            cand_chars: 10,
            cand_cfg: he_cfg.clone(),
            cand_sample: "ן ן סי לייו ן ן".to_owned(),
            native_indices: vec![0, 4, 9],
        };
        let state = AutoLangState::new();
        state
            .resolve_crops_decision_with_ops(
                &crops10,
                &[],
                &en_cfg,
                None,
                None,
                vec!["he".to_owned()],
                vec![],
                None,
                None,
                None,
                &degraded_ops,
            )
            .unwrap();
        assert!(!state.is_locked(), "sparse hallucination must not lock");
        assert!(state.is_uncertain());
        assert_eq!(state.detected_code(), None);

        // Clean Arabic page 2 can now still probe and lock `ar`.
        let clean_ar_ops = SparseHallucOps {
            v6: mk(&[
                ("??", 0.30),
                ("??", 0.32),
                ("??", 0.35),
                ("100", 0.96),
                ("200", 0.97),
            ]),
            cand_lines: mk(&[
                ("الإجمالي", 0.97),
                ("الكمية", 0.98),
                ("الفئة", 0.96),
                ("100", 0.99),
                ("200", 0.99),
            ]),
            cand_score: 0.97,
            cand_chars: 18,
            cand_cfg: ar_cfg,
            cand_sample: "الإجمالي الكمية الفئة".to_owned(),
            native_indices: vec![0, 1, 2],
        };
        let (code, _) = state
            .resolve_crops_decision_with_ops(
                &crops10[..5],
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &clean_ar_ops,
            )
            .unwrap();
        assert_eq!(code, "ar");
        assert!(state.is_locked());
        assert!(!state.is_uncertain());

        // Mixed bilingual table: 3 low-v6 Hebrew headers + 7 confident English/numeric crops still locks `he`.
        let mixed_state = AutoLangState::new();
        let mixed_he_ops = SparseHallucOps {
            v6: mk(&[
                ("??", 0.35),
                ("??", 0.40),
                ("??", 0.42),
                ("100", 0.96),
                ("200", 0.97),
                ("300", 0.98),
                ("400", 0.95),
                ("500", 0.96),
                ("600", 0.97),
                ("700", 0.98),
            ]),
            cand_lines: mk(&[
                ("סהכ", 0.95),
                ("מחיר", 0.94),
                ("כמות", 0.96),
                ("100", 0.98),
                ("200", 0.98),
                ("300", 0.98),
                ("400", 0.98),
                ("500", 0.98),
                ("600", 0.98),
                ("700", 0.98),
            ]),
            cand_score: 0.95,
            cand_chars: 11,
            cand_cfg: he_cfg,
            cand_sample: "סהכ מחיר כמות".to_owned(),
            native_indices: vec![0, 1, 2],
        };
        let (mixed_code, _) = mixed_state
            .resolve_crops_decision_with_ops(
                &crops10,
                &[],
                &en_cfg,
                None,
                None,
                vec!["he".to_owned()],
                vec![],
                None,
                None,
                None,
                &mixed_he_ops,
            )
            .unwrap();
        assert_eq!(mixed_code, "he");
        assert!(mixed_state.is_locked());
        assert!(!mixed_state.is_uncertain());
    }

    #[test]
    fn weighted_rec_score_penalizes_empty_crops() {
        // 12 readable crops at ~0.783 vs 2 numeric crops at 0.95/0.94 + 10 empty crops (< 0.35).
        let readable: Vec<OcrRecLine> = (0..12)
            .map(|_| OcrRecLine {
                text: "Сумма".to_owned(),
                confidence: 0.783,
            })
            .collect();
        let mut sparse_numeric = vec![
            OcrRecLine {
                text: "100".to_owned(),
                confidence: 0.95,
            },
            OcrRecLine {
                text: "200".to_owned(),
                confidence: 0.94,
            },
        ];
        sparse_numeric.extend((0..10).map(|_| OcrRecLine {
            text: String::new(),
            confidence: 0.0,
        }));

        let s_read = weighted_rec_score(&readable, Some(12));
        let s_sparse = weighted_rec_score(&sparse_numeric, Some(12));
        assert!(
            (s_read - 0.783).abs() < 1e-3,
            "expected ~0.783 for 12 readable crops, got {s_read}"
        );
        assert!(
            s_sparse < 0.35,
            "expected < 0.35 for 2 numeric + 10 empty crops, got {s_sparse}"
        );
        assert!(s_read > s_sparse + 0.40);
    }

    #[test]
    fn signal0_native_text_hint_requires_dominant_ratio_and_prioritizes_low_ratio() {
        let installed: HashSet<String> = ["ar", "cyrillic", "el"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // 1. English engineering text with 4 Greek SI symbols must NOT hard-lock "el".
        let si_text = "Voltage drop ΔV across load R1 = 4.7 MΩ with leakage current 12 μA \
                       and total sum ΣP = 42.5 W";
        assert_eq!(
            classify_native_text_hint(Some(si_text), &installed),
            NativeTextHintAction::PrioritizeOnly {
                script: "el".to_owned()
            }
        );

        // 2. Text containing 4 UTF-8 BOMs (`\u{feff}`) must NOT lock "ar" or prioritize anything.
        assert_eq!(
            classify_native_text_hint(Some("AB \u{feff}\u{feff}\u{feff}\u{feff}"), &installed),
            NativeTextHintAction::None
        );

        // 3. Low-ratio Greek name in English boilerplate returns PrioritizeOnly("el"), which
        //    promotes `"el"` to `core_cands[0]` during Case C probing so `"el"` is probed first!
        let greek_name_text = "Quarterly Financial Report Prepared By Νίκος For Board Review";
        let action3 = classify_native_text_hint(Some(greek_name_text), &installed);
        assert_eq!(
            action3,
            NativeTextHintAction::PrioritizeOnly {
                script: "el".to_owned()
            }
        );

        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let el_cfg = resolve_ocr_language_by_name(Some("el"), None).unwrap();
        let ru_cfg = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let crops: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();

        struct PrioOps {
            el_cfg: ResolvedOcrLanguage,
            ru_cfg: ResolvedOcrLanguage,
            probed: Mutex<Vec<String>>,
            v6_good: bool,
        }
        impl AutoProbeOps for PrioOps {
            type Winner = String;
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                if self.v6_good {
                    let texts = ["Voltage", "Current", "Power", "42.5 W"];
                    return Ok((0..crops.len())
                        .map(|i| OcrRecLine {
                            text: texts[i % texts.len()].to_owned(),
                            confidence: 0.96,
                        })
                        .collect());
                }
                let pairs = [("?", 0.30), ("x", 0.25), ("", 0.0), ("1", 0.40)];
                Ok((0..crops.len())
                    .map(|i| OcrRecLine {
                        text: pairs[i % pairs.len()].0.to_owned(),
                        confidence: pairs[i % pairs.len()].1,
                    })
                    .collect())
            }
            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<Self::Winner>>> {
                self.probed.lock().unwrap().push(cand_code.to_owned());
                if cand_code == "el" {
                    let texts = ["Τιμή", "Ποσότητα", "Σύνολο", "100"];
                    return Ok(Some(ProbeCandidateOutcome {
                        score: 0.95,
                        native_chars: 20,
                        cfg: self.el_cfg.clone(),
                        sample_text: "Τιμή Ποσότητα Σύνολο".to_owned(),
                        lines: (0..crops.len())
                            .map(|i| OcrRecLine {
                                text: texts[i % texts.len()].to_owned(),
                                confidence: 0.95,
                            })
                            .collect(),
                        rec: "el".to_owned(),
                        native_indices: vec![0, 1, 2],
                    }));
                }
                Ok(Some(ProbeCandidateOutcome {
                    score: 0.20,
                    native_chars: 0,
                    cfg: self.ru_cfg.clone(),
                    sample_text: String::new(),
                    lines: vec![
                        OcrRecLine {
                            text: String::new(),
                            confidence: 0.20,
                        };
                        crops.len()
                    ],
                    rec: cand_code.to_owned(),
                    native_indices: Vec::new(),
                }))
            }
            fn recognize_winner(
                &self,
                _winner: &Self::Winner,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: "Τιμή".to_owned(),
                        confidence: 0.95,
                    };
                    crops.len()
                ])
            }
        }

        // Case 1 via Case B fast path: SI symbols priority does NOT interfere -> locks "en" with 0 probes.
        let ops_si = PrioOps {
            el_cfg: el_cfg.clone(),
            ru_cfg: ru_cfg.clone(),
            probed: Mutex::new(Vec::new()),
            v6_good: true,
        };
        let st_si = AutoLangState::new();
        let (code_si, _) = st_si
            .resolve_crops_decision_with_ops(
                &crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned(), "cyrillic".to_owned(), "el".to_owned()],
                vec![],
                Some("el"),
                None,
                None,
                &ops_si,
            )
            .unwrap();
        assert_eq!(code_si, "en");
        assert!(st_si.is_locked());
        assert!(ops_si.probed.lock().unwrap().is_empty());

        // Case 3 via Case C: low-ratio Greek name promotes "el" ahead of "ar"/"cyrillic" -> probes ["el"] only.
        let ops_prio = PrioOps {
            el_cfg,
            ru_cfg,
            probed: Mutex::new(Vec::new()),
            v6_good: false,
        };
        let st_prio = AutoLangState::new();
        let (code_prio, _) = st_prio
            .resolve_crops_decision_with_ops(
                &crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned(), "cyrillic".to_owned(), "el".to_owned()],
                vec![],
                Some("el"),
                None,
                None,
                &ops_prio,
            )
            .unwrap();
        assert_eq!(code_prio, "el");
        assert!(st_prio.is_locked());
        assert_eq!(*ops_prio.probed.lock().unwrap(), vec!["el".to_owned()]);

        // 4. Dominant non-v6 native text (>= 35% alpha ratio, ignoring digits) hard-locks at 0 ms!
        let dominant_ru = "2026-01-01 100.00 200.00 Сумма Итого";
        match classify_native_text_hint(Some(dominant_ru), &installed) {
            NativeTextHintAction::HardLock {
                script,
                cleaned_text,
            } => {
                assert_eq!(script, "cyrillic");
                assert_eq!(
                    canonical_detected_lang_code_with_hint(&script, None, &cleaned_text, None),
                    "ru"
                );
            }
            other => panic!("expected HardLock(cyrillic), got {other:?}"),
        }
    }

    #[test]
    fn auto_lang_sparse_crop_skips_probe_without_uncertain_while_tiny_foreign_table_still_detects()
    {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ru_cfg = resolve_ocr_language_by_name(Some("ru"), None).unwrap();
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();

        struct SparseOps {
            v6: Vec<OcrRecLine>,
            winner_code: &'static str,
            winner_cfg: ResolvedOcrLanguage,
            winner_text: &'static str,
            winner_chars: usize,
            probed: Mutex<Vec<String>>,
        }
        impl AutoProbeOps for SparseOps {
            type Winner = ();
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(self.v6.iter().take(crops.len()).cloned().collect())
            }
            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                self.probed.lock().unwrap().push(cand_code.to_owned());
                if cand_code == self.winner_code {
                    return Ok(Some(ProbeCandidateOutcome {
                        score: 0.96,
                        native_chars: self.winner_chars,
                        cfg: self.winner_cfg.clone(),
                        sample_text: self.winner_text.to_owned(),
                        lines: crops
                            .iter()
                            .map(|_| OcrRecLine {
                                text: self.winner_text.to_owned(),
                                confidence: 0.96,
                            })
                            .collect(),
                        rec: (),
                        native_indices: (0..crops.len()).collect(),
                    }));
                }
                Ok(None)
            }
            fn recognize_winner(
                &self,
                _winner: &(),
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: self.winner_text.to_owned(),
                        confidence: 0.96,
                    };
                    crops.len()
                ])
            }
        }

        let mk = |pairs: &[(&str, f32)]| -> Vec<OcrRecLine> {
            pairs
                .iter()
                .map(|(t, c)| OcrRecLine {
                    text: (*t).to_owned(),
                    confidence: *c,
                })
                .collect()
        };

        // 1. Lone crop (len == 1) -> 0 probes, unlocked, !uncertain.
        let lone_crop = vec![RgbImage::from_pixel(40, 24, image::Rgb([255, 255, 255]))];
        let ops_lone = SparseOps {
            v6: mk(&[("?", 0.20)]),
            winner_code: "cyrillic",
            winner_cfg: ru_cfg.clone(),
            winner_text: "Сумма",
            winner_chars: 10,
            probed: Mutex::new(Vec::new()),
        };
        let st_lone = AutoLangState::new();
        st_lone
            .resolve_crops_decision_with_ops(
                &lone_crop,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned(), "ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_lone,
            )
            .unwrap();
        assert!(ops_lone.probed.lock().unwrap().is_empty());
        assert!(!st_lone.is_locked());
        assert!(!st_lone.is_uncertain());

        // 1b. Empty crops -> clean no-op with 0 probes.
        let (empty_code, empty_lines) = st_lone
            .resolve_crops_decision_with_ops(
                &[],
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_lone,
            )
            .unwrap();
        assert_eq!(empty_code, "en");
        assert!(empty_lines.is_empty());
        assert!(ops_lone.probed.lock().unwrap().is_empty());

        // 2. 2 crops: 1 confident digit ("1") + 1 tiny 24x24 logo -> 0 probes, unlocked, !uncertain.
        let two_sparse = vec![
            RgbImage::from_pixel(30, 24, image::Rgb([255, 255, 255])),
            RgbImage::from_pixel(24, 24, image::Rgb([255, 255, 255])),
        ];
        let ops_two_sparse = SparseOps {
            v6: mk(&[("1", 0.96), ("", 0.15)]),
            winner_code: "cyrillic",
            winner_cfg: ru_cfg.clone(),
            winner_text: "Сумма",
            winner_chars: 10,
            probed: Mutex::new(Vec::new()),
        };
        let st_two_sparse = AutoLangState::new();
        st_two_sparse
            .resolve_crops_decision_with_ops(
                &two_sparse,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned(), "ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_two_sparse,
            )
            .unwrap();
        assert!(ops_two_sparse.probed.lock().unwrap().is_empty());
        assert!(!st_two_sparse.is_locked());
        assert!(!st_two_sparse.is_uncertain());

        // 3. Tiny 2x2 Russian table (4 crops) -> probes and locks "ru".
        let tiny_ru_crops: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(140, 28, image::Rgb([255, 255, 255])))
            .collect();
        let ops_ru = SparseOps {
            v6: mk(&[("?", 0.25), ("?", 0.28), ("100", 0.95), ("200", 0.94)]),
            winner_code: "cyrillic",
            winner_cfg: ru_cfg,
            winner_text: "Товар Сумма",
            winner_chars: 10,
            probed: Mutex::new(Vec::new()),
        };
        let st_ru = AutoLangState::new();
        let (code_ru, _) = st_ru
            .resolve_crops_decision_with_ops(
                &tiny_ru_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["cyrillic".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_ru,
            )
            .unwrap();
        assert_eq!(code_ru, "ru");
        assert!(st_ru.is_locked());
        assert!(!st_ru.is_uncertain());

        // 4. Tiny 2-cell wide Hebrew table (2 crops of 160x28) -> probes and locks "he".
        let tiny_he_crops = vec![
            RgbImage::from_pixel(160, 28, image::Rgb([255, 255, 255])),
            RgbImage::from_pixel(160, 28, image::Rgb([255, 255, 255])),
        ];
        let ops_he = SparseOps {
            v6: mk(&[("?", 0.22), ("?", 0.25)]),
            winner_code: "he",
            winner_cfg: he_cfg,
            winner_text: "מחשב נייד",
            winner_chars: 8,
            probed: Mutex::new(Vec::new()),
        };
        let st_he = AutoLangState::new();
        let (code_he, _) = st_he
            .resolve_crops_decision_with_ops(
                &tiny_he_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["he".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_he,
            )
            .unwrap();
        assert_eq!(code_he, "he");
        assert!(st_he.is_locked());
        assert!(!st_he.is_uncertain());

        // 5. 1 confident numeric ("100") + 1 wide Arabic text crop (160x28) -> probes and locks "ar".
        let mixed_ar_crops = vec![
            RgbImage::from_pixel(40, 28, image::Rgb([255, 255, 255])),
            RgbImage::from_pixel(160, 28, image::Rgb([255, 255, 255])),
        ];
        let ops_ar = SparseOps {
            v6: mk(&[("100", 0.96), ("?", 0.24)]),
            winner_code: "ar",
            winner_cfg: ar_cfg,
            winner_text: "حاسوب محمول",
            winner_chars: 10,
            probed: Mutex::new(Vec::new()),
        };
        let st_ar = AutoLangState::new();
        let (code_ar, _) = st_ar
            .resolve_crops_decision_with_ops(
                &mixed_ar_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["ar".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_ar,
            )
            .unwrap();
        assert_eq!(code_ar, "ar");
        assert!(st_ar.is_locked());
        assert!(!st_ar.is_uncertain());
    }

    #[test]
    fn auto_lang_rotated_180_interleaving_core_shortcircuit_degraded_winner_and_promoted_extra_guard()
     {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let ar_cfg = resolve_ocr_language_by_name(Some("ar"), None).unwrap();
        let te_cfg = resolve_ocr_language_by_name(Some("te"), None).unwrap();
        let ka_cfg = resolve_ocr_language_by_name(Some("ka"), None).unwrap();

        let make_crops = |n: usize, tag: u8| -> Vec<RgbImage> {
            (0..n)
                .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([tag, tag, tag])))
                .collect()
        };
        fn is_180_tag(crops: &[RgbImage]) -> bool {
            crops.first().is_some_and(|c| c.get_pixel(0, 0)[0] == 180)
        }
        let upright_crops = make_crops(4, 255);
        let raw_h_crops = make_crops(4, 255);
        let crops_180 = make_crops(4, 180);

        // 1. Upside-down EN detected by v6 on crops_180 with 0 non-v6 probes; state stays unlocked.
        {
            struct En180Ops {
                probed: Mutex<Vec<String>>,
            }
            impl AutoProbeOps for En180Ops {
                type Winner = ();
                fn recognize_v6(
                    &self,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    if is_180_tag(crops) {
                        return Ok(vec![
                            OcrRecLine {
                                text: "Quarterly Revenue".to_owned(),
                                confidence: 0.94,
                            };
                            crops.len()
                        ]);
                    }
                    Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.18,
                        };
                        crops.len()
                    ])
                }
                fn probe_candidate(
                    &self,
                    _crops: &[RgbImage],
                    cand_code: &str,
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                    self.probed.lock().unwrap().push(cand_code.to_owned());
                    Ok(None)
                }
                fn recognize_winner(
                    &self,
                    _winner: &(),
                    _crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(Vec::new())
                }
            }
            let st = AutoLangState::new();
            let ops = En180Ops {
                probed: Mutex::new(Vec::new()),
            };
            let mut rotate_cw = None;
            let mut checked_180 = false;
            let (_code, lines) = st
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec!["cyrillic".to_owned(), "ar".to_owned()],
                    vec!["te".to_owned()],
                    None,
                    Some(Orientation180Probe {
                        raw_h_crops: &raw_h_crops,
                        crops_180: &crops_180,
                        rotate_cw: &mut rotate_cw,
                        checked_180: &mut checked_180,
                    }),
                    None,
                    &ops,
                )
                .unwrap();
            assert_eq!(rotate_cw, Some(180));
            assert!(lines.is_empty());
            assert!(ops.probed.lock().unwrap().is_empty());
            assert!(!st.is_locked());
        }

        // 2. Upside-down AR stops on `ar` 180° (`probed == ["cyrillic", "cyrillic", "ar", "ar"]`),
        //    skips ko/he/ta/te/ka, and records `probe_hint_script == Some("ar")`.
        {
            struct Ar180Ops {
                ar_cfg: ResolvedOcrLanguage,
                probed: Mutex<Vec<String>>,
            }
            impl AutoProbeOps for Ar180Ops {
                type Winner = ();
                fn recognize_v6(
                    &self,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.15,
                        };
                        crops.len()
                    ])
                }
                fn probe_candidate(
                    &self,
                    crops: &[RgbImage],
                    cand_code: &str,
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                    self.probed.lock().unwrap().push(cand_code.to_owned());
                    if cand_code == "ar" && is_180_tag(crops) {
                        return Ok(Some(ProbeCandidateOutcome {
                            score: 0.94,
                            native_chars: 24,
                            cfg: self.ar_cfg.clone(),
                            sample_text: "الإجمالي الكمية السعر".to_owned(),
                            lines: vec![
                                OcrRecLine {
                                    text: "الإجمالي".to_owned(),
                                    confidence: 0.94,
                                };
                                crops.len()
                            ],
                            rec: (),
                            native_indices: (0..crops.len()).collect(),
                        }));
                    }
                    Ok(Some(ProbeCandidateOutcome {
                        score: 0.22,
                        native_chars: 2,
                        cfg: self.ar_cfg.clone(),
                        sample_text: String::new(),
                        lines: vec![
                            OcrRecLine {
                                text: "?".to_owned(),
                                confidence: 0.22,
                            };
                            crops.len()
                        ],
                        rec: (),
                        native_indices: Vec::new(),
                    }))
                }
                fn recognize_winner(
                    &self,
                    _winner: &(),
                    _crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(Vec::new())
                }
            }
            let st = AutoLangState::new();
            let ops = Ar180Ops {
                ar_cfg: ar_cfg.clone(),
                probed: Mutex::new(Vec::new()),
            };
            let mut rotate_cw = None;
            let mut checked_180 = false;
            st.resolve_crops_decision_with_ops(
                &upright_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec![
                    "cyrillic".to_owned(),
                    "ar".to_owned(),
                    "ko".to_owned(),
                    "he".to_owned(),
                ],
                vec!["ta".to_owned(), "te".to_owned(), "ka".to_owned()],
                None,
                Some(Orientation180Probe {
                    raw_h_crops: &raw_h_crops,
                    crops_180: &crops_180,
                    rotate_cw: &mut rotate_cw,
                    checked_180: &mut checked_180,
                }),
                None,
                &ops,
            )
            .unwrap();
            assert_eq!(rotate_cw, Some(180));
            assert_eq!(
                *ops.probed.lock().unwrap(),
                vec![
                    "cyrillic".to_owned(),
                    "cyrillic".to_owned(),
                    "ar".to_owned(),
                    "ar".to_owned(),
                ]
            );
            assert_eq!(st.probe_hint_script().as_deref(), Some("ar"));
            assert!(!st.is_locked());
        }

        // 3. Core short-circuit (`ar` @ 0.83, 20 chars, margin >= 0.30) stops on ["cyrillic", "ar"].
        // 4. Degraded noisy AR (0.67, 16 chars, margin +0.37) locks "ar" cleanly (!uncertain).
        {
            struct ScoreOps {
                ar_cfg: ResolvedOcrLanguage,
                v6_conf: f32,
                ar_score: f32,
                ar_chars: usize,
                probed: Mutex<Vec<String>>,
            }
            impl AutoProbeOps for ScoreOps {
                type Winner = ();
                fn recognize_v6(
                    &self,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: self.v6_conf,
                        };
                        crops.len()
                    ])
                }
                fn probe_candidate(
                    &self,
                    crops: &[RgbImage],
                    cand_code: &str,
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                    self.probed.lock().unwrap().push(cand_code.to_owned());
                    if cand_code == "ar" {
                        return Ok(Some(ProbeCandidateOutcome {
                            score: self.ar_score,
                            native_chars: self.ar_chars,
                            cfg: self.ar_cfg.clone(),
                            sample_text: "الإجمالي الكمية السعر المنتج".to_owned(),
                            lines: vec![
                                OcrRecLine {
                                    text: "الإجمالي".to_owned(),
                                    confidence: self.ar_score,
                                };
                                crops.len()
                            ],
                            rec: (),
                            native_indices: (0..crops.len()).collect(),
                        }));
                    }
                    Ok(None)
                }
                fn recognize_winner(
                    &self,
                    _winner: &(),
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: "الإجمالي".to_owned(),
                            confidence: self.ar_score,
                        };
                        crops.len()
                    ])
                }
            }

            let st_core_sc = AutoLangState::new();
            let ops_core_sc = ScoreOps {
                ar_cfg: ar_cfg.clone(),
                v6_conf: 0.30,
                ar_score: 0.83,
                ar_chars: 20,
                probed: Mutex::new(Vec::new()),
            };
            let (code_sc, _) = st_core_sc
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec!["cyrillic".to_owned(), "ar".to_owned(), "he".to_owned()],
                    vec!["te".to_owned()],
                    None,
                    None,
                    None,
                    &ops_core_sc,
                )
                .unwrap();
            assert_eq!(code_sc, "ar");
            assert_eq!(
                *ops_core_sc.probed.lock().unwrap(),
                vec!["cyrillic".to_owned(), "ar".to_owned()]
            );
            assert!(st_core_sc.is_locked());
            assert!(!st_core_sc.is_uncertain());

            let st_deg = AutoLangState::new();
            let ops_deg = ScoreOps {
                ar_cfg: ar_cfg.clone(),
                v6_conf: 0.30,
                ar_score: 0.67,
                ar_chars: 16,
                probed: Mutex::new(Vec::new()),
            };
            let (code_deg, _) = st_deg
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec!["ar".to_owned()],
                    vec![],
                    None,
                    None,
                    None,
                    &ops_deg,
                )
                .unwrap();
            assert_eq!(code_deg, "ar");
            assert!(st_deg.is_locked());
            assert!(!st_deg.is_uncertain());
        }

        // 5. Cloned tentative AutoLangState preserves parent link & probe_hint_script and
        //    inherits parent lock via sync_from_parent_if_locked.
        {
            let parent = Arc::new(AutoLangState::new());
            parent.record_probe_hint_script(Some("ar"));
            let clone = AutoLangState::clone_tentative(Some(&parent)).unwrap();
            assert_eq!(clone.probe_hint_script().as_deref(), Some("ar"));
            assert!(!clone.is_locked());

            parent.set_test_state(Some(ar_cfg.clone()), Some("ar".to_owned()), true, false, 0);
            clone.sync_from_parent_if_locked();
            assert!(clone.is_locked());
            assert_eq!(clone.detected_code().as_deref(), Some("ar"));
            assert!(!clone.is_uncertain());
        }

        // 6a/6b. Promoted extra scripts (te @ 0.85 on Kannada page, ka @ 0.79 on Telugu page)
        //        in core_cands[0] NEVER short-circuit < 0.90 or skip extra_cands -> probe & lock true script.
        {
            struct CrossExtraOps {
                first_code: &'static str,
                first_score: f32,
                first_cfg: ResolvedOcrLanguage,
                true_code: &'static str,
                true_score: f32,
                true_cfg: ResolvedOcrLanguage,
                true_sample: &'static str,
                probed: Mutex<Vec<String>>,
            }
            impl AutoProbeOps for CrossExtraOps {
                type Winner = String;
                fn recognize_v6(
                    &self,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.20,
                        };
                        crops.len()
                    ])
                }
                fn probe_candidate(
                    &self,
                    crops: &[RgbImage],
                    cand_code: &str,
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Option<ProbeCandidateOutcome<String>>> {
                    self.probed.lock().unwrap().push(cand_code.to_owned());
                    if cand_code == self.first_code {
                        return Ok(Some(ProbeCandidateOutcome {
                            score: self.first_score,
                            native_chars: 24,
                            cfg: self.first_cfg.clone(),
                            sample_text: "promoted".to_owned(),
                            lines: vec![
                                OcrRecLine {
                                    text: "promoted".to_owned(),
                                    confidence: self.first_score,
                                };
                                crops.len()
                            ],
                            rec: cand_code.to_owned(),
                            native_indices: (0..crops.len()).collect(),
                        }));
                    }
                    if cand_code == self.true_code {
                        return Ok(Some(ProbeCandidateOutcome {
                            score: self.true_score,
                            native_chars: 28,
                            cfg: self.true_cfg.clone(),
                            sample_text: self.true_sample.to_owned(),
                            lines: vec![
                                OcrRecLine {
                                    text: self.true_sample.to_owned(),
                                    confidence: self.true_score,
                                };
                                crops.len()
                            ],
                            rec: cand_code.to_owned(),
                            native_indices: (0..crops.len()).collect(),
                        }));
                    }
                    Ok(None)
                }
                fn recognize_winner(
                    &self,
                    _winner: &String,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: self.true_sample.to_owned(),
                            confidence: self.true_score,
                        };
                        crops.len()
                    ])
                }
            }

            // 6a: `te` promoted into core_cands[0] scores 0.85 on Kannada page -> still probes `ka` @ 0.96 -> locks `ka`.
            let st_ka = AutoLangState::new();
            let ops_ka = CrossExtraOps {
                first_code: "te",
                first_score: 0.85,
                first_cfg: te_cfg.clone(),
                true_code: "ka",
                true_score: 0.96,
                true_cfg: ka_cfg.clone(),
                true_sample: "ಉತ್ಪನ್ನ ಬೆಲೆ ಪ್ರಮಾಣ",
                probed: Mutex::new(Vec::new()),
            };
            let (code_ka, _) = st_ka
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    Some("te"),
                    vec!["te".to_owned(), "ar".to_owned()],
                    vec!["ta".to_owned(), "ka".to_owned()],
                    None,
                    None,
                    None,
                    &ops_ka,
                )
                .unwrap();
            assert_eq!(code_ka, "ka");
            assert!(ops_ka.probed.lock().unwrap().contains(&"ka".to_owned()));
            assert!(st_ka.is_locked());
            assert!(!st_ka.is_uncertain());

            // 6b: `ka` promoted into core_cands[0] scores 0.79 on Telugu page -> still probes `te` @ 0.96 -> locks `te`.
            let st_te = AutoLangState::new();
            let ops_te = CrossExtraOps {
                first_code: "ka",
                first_score: 0.79,
                first_cfg: ka_cfg,
                true_code: "te",
                true_score: 0.96,
                true_cfg: te_cfg,
                true_sample: "ఉత్పత్తి ధర పరిమాణం",
                probed: Mutex::new(Vec::new()),
            };
            let (code_te, _) = st_te
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    Some("ka"),
                    vec!["ka".to_owned(), "ar".to_owned()],
                    vec!["ta".to_owned(), "te".to_owned()],
                    None,
                    None,
                    None,
                    &ops_te,
                )
                .unwrap();
            assert_eq!(code_te, "te");
            assert!(ops_te.probed.lock().unwrap().contains(&"te".to_owned()));
            assert!(st_te.is_locked());
            assert!(!st_te.is_uncertain());
        }

        // 7. Post-loop 180° guard compares against best upright candidate weighted score (0.72),
        //    not just v6 (0.15): wb_180 = 0.76 (margin 0.04 < 0.10) MUST NOT trigger 180° rotation
        //    while setting checked_180 = true.
        {
            struct PostLoop180GuardOps {
                ar_cfg: ResolvedOcrLanguage,
            }
            impl AutoProbeOps for PostLoop180GuardOps {
                type Winner = ();
                fn recognize_v6(
                    &self,
                    crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(vec![
                        OcrRecLine {
                            text: "??".to_owned(),
                            confidence: 0.15,
                        };
                        crops.len()
                    ])
                }
                fn probe_candidate(
                    &self,
                    crops: &[RgbImage],
                    _cand_code: &str,
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Option<ProbeCandidateOutcome<()>>> {
                    if is_180_tag(crops) {
                        // wb_180 = 0.76 (below 0.88 & core shortcircuit 0.82 -> checked post-loop).
                        return Ok(Some(ProbeCandidateOutcome {
                            score: 0.76,
                            native_chars: 12,
                            cfg: self.ar_cfg.clone(),
                            sample_text: "الإجمالي".to_owned(),
                            lines: vec![
                                OcrRecLine {
                                    text: "الإجمالي".to_owned(),
                                    confidence: 0.76,
                                };
                                crops.len()
                            ],
                            rec: (),
                            native_indices: (0..crops.len()).collect(),
                        }));
                    }
                    // Upright candidate weighted score = 0.72, but fails `qualifies` because native_chars < 6.
                    Ok(Some(ProbeCandidateOutcome {
                        score: 0.72,
                        native_chars: 2,
                        cfg: self.ar_cfg.clone(),
                        sample_text: "اب".to_owned(),
                        lines: vec![
                            OcrRecLine {
                                text: "اب".to_owned(),
                                confidence: 0.72,
                            };
                            crops.len()
                        ],
                        rec: (),
                        native_indices: Vec::new(),
                    }))
                }
                fn recognize_winner(
                    &self,
                    _winner: &(),
                    _crops: &[RgbImage],
                    _cancel_check: Option<CancelCheck<'_>>,
                ) -> Result<Vec<OcrRecLine>> {
                    Ok(Vec::new())
                }
            }

            let st_guard = AutoLangState::new();
            let ops_guard = PostLoop180GuardOps { ar_cfg };
            let mut rotate_cw = None;
            let mut checked_180 = false;
            st_guard
                .resolve_crops_decision_with_ops(
                    &upright_crops,
                    &[],
                    &en_cfg,
                    None,
                    None,
                    vec!["ar".to_owned()],
                    vec![],
                    None,
                    Some(Orientation180Probe {
                        raw_h_crops: &raw_h_crops,
                        crops_180: &crops_180,
                        rotate_cw: &mut rotate_cw,
                        checked_180: &mut checked_180,
                    }),
                    None,
                    &ops_guard,
                )
                .unwrap();
            assert_eq!(
                rotate_cw, None,
                "0.76 vs upright 0.72 (margin 0.04 < 0.10) must not rotate"
            );
            assert!(checked_180);
        }
    }

    #[test]
    fn auto_lang_core_shortcircuit_requires_credible_native_script_share() {
        let en_cfg = resolve_ocr_language_by_name(Some("en"), None).unwrap();
        let th_cfg = resolve_ocr_language_by_name(Some("th"), None).unwrap();
        let he_cfg = resolve_ocr_language_by_name(Some("he"), None).unwrap();
        let upright_crops: Vec<RgbImage> = (0..4)
            .map(|_| RgbImage::from_pixel(120, 32, image::Rgb([255, 255, 255])))
            .collect();

        struct RatioGuardOps {
            th_cfg: ResolvedOcrLanguage,
            he_cfg: ResolvedOcrLanguage,
            th_sample: &'static str,
            th_native_chars: usize,
            probed: Mutex<Vec<String>>,
        }
        impl AutoProbeOps for RatioGuardOps {
            type Winner = String;
            fn recognize_v6(
                &self,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: "??".to_owned(),
                        confidence: 0.22,
                    };
                    crops.len()
                ])
            }
            fn probe_candidate(
                &self,
                crops: &[RgbImage],
                cand_code: &str,
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Option<ProbeCandidateOutcome<String>>> {
                self.probed.lock().unwrap().push(cand_code.to_owned());
                if cand_code == "th" {
                    return Ok(Some(ProbeCandidateOutcome {
                        score: 0.83,
                        native_chars: self.th_native_chars,
                        cfg: self.th_cfg.clone(),
                        sample_text: self.th_sample.to_owned(),
                        lines: vec![
                            OcrRecLine {
                                text: self.th_sample.to_owned(),
                                confidence: 0.83,
                            };
                            crops.len()
                        ],
                        native_indices: (0..crops.len()).collect(),
                        rec: "th".to_owned(),
                    }));
                }
                if cand_code == "he" {
                    return Ok(Some(ProbeCandidateOutcome {
                        score: 0.97,
                        native_chars: 28,
                        cfg: self.he_cfg.clone(),
                        sample_text: "חשבונית מס קבלה פריט כמות מחיר סהכ".to_owned(),
                        lines: vec![
                            OcrRecLine {
                                text: "חשבונית".to_owned(),
                                confidence: 0.97,
                            };
                            crops.len()
                        ],
                        native_indices: (0..crops.len()).collect(),
                        rec: "he".to_owned(),
                    }));
                }
                Ok(None)
            }
            fn recognize_winner(
                &self,
                winner: &String,
                crops: &[RgbImage],
                _cancel_check: Option<CancelCheck<'_>>,
            ) -> Result<Vec<OcrRecLine>> {
                Ok(vec![
                    OcrRecLine {
                        text: winner.clone(),
                        confidence: 0.95,
                    };
                    crops.len()
                ])
            }
        }

        // Case A: sparse Thai glyphs mixed with ASCII Latin (18 / 43 alpha = 0.42 < 0.70)
        // must NOT short-circuit < 0.90 before `he` is probed.
        let st_alpha = AutoLangState::new();
        let ops_alpha = RatioGuardOps {
            th_cfg: th_cfg.clone(),
            he_cfg: he_cfg.clone(),
            th_sample: "Invoice Item Total Amount Tax กขคงจฉชซฌญฎฏฐฑฒณดต",
            th_native_chars: 18,
            probed: Mutex::new(Vec::new()),
        };
        let (code_alpha, _) = st_alpha
            .resolve_crops_decision_with_ops(
                &upright_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["th".to_owned(), "he".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_alpha,
            )
            .unwrap();
        assert_eq!(code_alpha, "he");
        assert_eq!(
            *ops_alpha.probed.lock().unwrap(),
            vec!["th".to_owned(), "he".to_owned()]
        );

        // Case B: sparse Thai glyphs overwhelmed by ASCII digits (16 / 46 alnum = 0.35 < 0.45)
        // must NOT short-circuit < 0.90 before `he` is probed.
        let st_alnum = AutoLangState::new();
        let ops_alnum = RatioGuardOps {
            th_cfg: th_cfg.clone(),
            he_cfg: he_cfg.clone(),
            th_sample: "123456789012345678901234567890 กขคงจฉชซฌญฎฏฐฑฒณ",
            th_native_chars: 16,
            probed: Mutex::new(Vec::new()),
        };
        let (code_alnum, _) = st_alnum
            .resolve_crops_decision_with_ops(
                &upright_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["th".to_owned(), "he".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_alnum,
            )
            .unwrap();
        assert_eq!(code_alnum, "he");
        assert_eq!(
            *ops_alnum.probed.lock().unwrap(),
            vec!["th".to_owned(), "he".to_owned()]
        );

        // Case C (control): genuine Thai text (20/20 alpha = 1.0, 20/24 alnum = 0.83)
        // still short-circuits cleanly without probing `he`.
        let st_ctrl = AutoLangState::new();
        let ops_ctrl = RatioGuardOps {
            th_cfg,
            he_cfg,
            th_sample: "กขคงจฉชซฌญฎฏฐฑฒณดตถท 1234",
            th_native_chars: 20,
            probed: Mutex::new(Vec::new()),
        };
        let (code_ctrl, _) = st_ctrl
            .resolve_crops_decision_with_ops(
                &upright_crops,
                &[],
                &en_cfg,
                None,
                None,
                vec!["th".to_owned(), "he".to_owned()],
                vec![],
                None,
                None,
                None,
                &ops_ctrl,
            )
            .unwrap();
        assert_eq!(code_ctrl, "th");
        assert_eq!(*ops_ctrl.probed.lock().unwrap(), vec!["th".to_owned()]);
    }
}
