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
    CH_PPOCR_MOBILE_V2_CLS, RecPadMode, ResolvedOcrLanguage,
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
const MAX_CACHED_REC_MODELS: usize = 8;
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
const AUTO_HE_SHORT_CIRCUIT_CONF: f32 = 0.80;
const AUTO_HE_SHORT_CIRCUIT_CHARS: usize = 15;
const AUTO_HE_SHORT_CIRCUIT_MARGIN: f32 = 0.30;
const AUTO_WINNER_MIN_CONF: f32 = 0.72;
const AUTO_WINNER_MIN_MARGIN: f32 = 0.06;
const AUTO_CAND_LOW_V6_MIN_MEDIAN: f32 = 0.55;
const AUTO_FALLBACK_LOCK_MIN_CONF: f32 = 0.78;
const AUTO_FALLBACK_LOCK_MAX_LOW_RATIO: f32 = 0.40;
const AUTO_MAX_DEFERRED_PROBE_PAGES: usize = 3;
const AUTO_MIN_NATIVE_CHARS: usize = 4;
const AUTO_MIN_NATIVE_RATIO: f32 = 0.35;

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
}

/// Document-level state tracking dynamically detected OCR script under `--lang auto`.
///
/// Safe for concurrent multi-page extraction: once locked, worker threads skip probing and share
/// the winning cached [`RapidOcrEngine`] without holding locks across inference.
pub struct AutoLangState {
    inner: Mutex<AutoLangInner>,
    probe_mutex: Mutex<()>,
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

impl AutoLangState {
    /// Create a fresh unlocked [`AutoLangState`].
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(AutoLangInner::default()),
            probe_mutex: Mutex::new(()),
        }
    }

    pub(crate) fn new_with_probe_state(failed_probe_pages: usize, uncertain: bool) -> Self {
        Self {
            inner: Mutex::new(AutoLangInner {
                failed_probe_pages,
                uncertain,
                ..AutoLangInner::default()
            }),
            probe_mutex: Mutex::new(()),
        }
    }

    /// Clone an unlocked [`AutoLangState`] for speculative passes (e.g. `doc_ori` rotated passes).
    ///
    /// Already-locked states are returned as a shared `Arc::clone` with zero copying.
    pub(crate) fn clone_tentative(auto: Option<&Arc<Self>>) -> Option<Arc<Self>> {
        let state = auto?;
        let guard = state.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.locked {
            return Some(Arc::clone(state));
        }
        Some(Arc::new(Self::new_with_probe_state(
            guard.failed_probe_pages,
            guard.uncertain,
        )))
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
        // Serialize with active probes (`probe_mutex -> inner`) under AutoLangState.
        let _probe_guard = target.probe_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let mut target_inner = target.inner.lock().unwrap_or_else(|e| e.into_inner());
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
        self.probe_mutex.lock().unwrap_or_else(|e| e.into_inner())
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
        self.resolve_crops_inner(crops, header_crop_indices, acc, options, None, cancel_check)
    }

    fn resolve_crops_inner(
        &self,
        crops: &[RgbImage],
        header_crop_indices: &[usize],
        acc: &ResolvedAccelerator,
        options: &AutoLangOptions,
        preloaded_v6: Option<(ResolvedOcrLanguage, Arc<RapidOcrEngine>)>,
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

        let _probe_guard = self.probe_mutex.lock().unwrap_or_else(|e| e.into_inner());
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

        // Signal 0 (0 ms): Embedded PDF Unicode text on hybrid pages reveals non-v6 script directly.
        if let Some(native_hint) = options.native_text_hint.as_deref()
            && !native_hint.trim().is_empty()
            && let Some(hinted_script) = detect_non_v6_script_from_text(native_hint)
            && installed_set.contains(hinted_script)
        {
            check_cancelled(cancel_check)?;
            let win_cfg = resolve_ocr_language_by_name(Some(hinted_script), lang_dir)?;
            let detected_code =
                canonical_detected_lang_code_with_hint(hinted_script, hint, native_hint, lang_dir);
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
        if v6_alpha_scores.len() < 2
            && v6_med_all >= AUTO_NUMERIC_PAGE_MIN_CONF
            && v6_low_count <= 1
        {
            return finish_v6(false, None, false);
        }

        // Case B: Clear PP-OCRv6 fast path -> zero extra candidate probes.
        if v6_alpha_scores.len() >= 2
            && v6_med_alpha >= AUTO_FAST_PATH_MIN_CONF
            && v6_greek_chars < 3
            && v6_low_ratio < AUTO_MAX_FAST_PATH_LOW_RATIO
        {
            return finish_v6(true, Some(false), false);
        }

        let v6_credible = v6_alpha_scores.len() >= 2
            && v6_med_alpha >= AUTO_FALLBACK_LOCK_MIN_CONF
            && v6_low_ratio < AUTO_FALLBACK_LOCK_MAX_LOW_RATIO;

        // Case C: Probe locally installed non-v6 script models on crops where v6 scored lowest.
        if core_cands.is_empty() && extra_cands.is_empty() {
            return finish_v6(true, Some(!v6_credible), false);
        }

        let mut ranked_for_cand: Vec<usize> = (0..probe_crops.len()).collect();
        ranked_for_cand.sort_by(|&a, &b| {
            v6_all_scores[a]
                .total_cmp(&v6_all_scores[b])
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
        let v6_cand_baseline = median_f32(&v6_cand_scores);
        let low_v6_indices: Vec<usize> = v6_cand_scores
            .iter()
            .enumerate()
            .filter_map(|(idx, &s)| (s < AUTO_LOW_CONF_THRESHOLD).then_some(idx))
            .collect();

        if v6_greek_chars >= 3 {
            if let Some(pos) = core_cands.iter().position(|c| c == "el") {
                let item = core_cands.remove(pos);
                core_cands.insert(0, item);
            } else if let Some(pos) = extra_cands.iter().position(|c| c == "el") {
                let item = extra_cands.remove(pos);
                core_cands.insert(0, item);
            }
        }

        type BestCandidate<W> = (f32, f32, f32, String, ProbeCandidateOutcome<W>);
        let mut best: Option<BestCandidate<O::Winner>> = None;
        let mut short_circuited = false;

        let mut evaluate_candidate = |cand_code: &str, is_core: bool| -> Result<bool> {
            check_cancelled(cancel_check)?;
            let Some(outcome) = ops.probe_candidate(&cand_probe_crops, cand_code, cancel_check)?
            else {
                return Ok(false);
            };
            let matched: Vec<f32> = outcome
                .native_indices
                .iter()
                .filter_map(|&idx| v6_cand_scores.get(idx).copied())
                .collect();
            let cand_baseline = if matched.is_empty() {
                v6_cand_baseline
            } else {
                median_f32(&matched)
            };
            let cand_score = outcome.score;
            let cand_chars = outcome.native_chars;
            let margin = cand_score - cand_baseline;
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
            let qualifies = low_v6_cand_credible
                && cand_chars >= AUTO_MIN_NATIVE_CHARS
                && cand_score >= AUTO_WINNER_MIN_CONF
                && margin >= AUTO_WINNER_MIN_MARGIN;
            if qualifies {
                let better = best.as_ref().is_none_or(|cur| {
                    (cand_score, margin)
                        .partial_cmp(&(cur.0, cur.1))
                        .is_some_and(|o| o.is_gt())
                });
                if better {
                    best = Some((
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
            if qualifies
                && is_core
                && cand_code == "he"
                && cand_score >= AUTO_HE_SHORT_CIRCUIT_CONF
                && cand_chars >= AUTO_HE_SHORT_CIRCUIT_CHARS
                && margin >= AUTO_HE_SHORT_CIRCUIT_MARGIN
            {
                return Ok(true);
            }
            Ok(false)
        };

        for cand_code in &core_cands {
            if evaluate_candidate(cand_code, true)? {
                short_circuited = true;
                break;
            }
        }
        if !short_circuited {
            for cand_code in &extra_cands {
                if evaluate_candidate(cand_code, false)? {
                    break;
                }
            }
        }

        if let Some((best_score, _margin, best_baseline, best_code, outcome)) = best
            && outcome.native_chars >= AUTO_MIN_NATIVE_CHARS
            && best_score >= AUTO_WINNER_MIN_CONF
            && best_score >= best_baseline + AUTO_WINNER_MIN_MARGIN
        {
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
            return Ok((detected_code, lines));
        }

        if !v6_credible {
            return finish_v6(false, Some(true), true);
        }
        finish_v6(true, Some(false), false)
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
        if lines.is_empty() {
            return Ok(None);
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
            return Ok(None);
        }
        if (native_chars as f32 / total_alpha as f32) < AUTO_MIN_NATIVE_RATIO {
            return Ok(None);
        }

        let mut native_scores = Vec::new();
        let mut native_indices = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            if line.confidence.is_finite() && count_script_chars_for(&line.text, cand_code) >= 2 {
                native_scores.push(line.confidence);
                native_indices.push(idx);
            }
        }
        let min_native_crops = if probe_crops.len() >= 4 { 2 } else { 1 };
        if native_scores.len() < min_native_crops {
            return Ok(None);
        }

        let sample_text = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Some(ProbeCandidateOutcome {
            score: median_f32(&native_scores),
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
                &ops_fail,
            )
            .unwrap();
        assert!(state_cap.is_locked());
        assert_eq!(state_cap.detected_code().as_deref(), Some("en"));
        assert!(state_cap.is_uncertain());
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
                &num_ops,
            )
            .unwrap();
        assert!(!num_state.is_locked());
        assert!(!num_state.is_uncertain());

        // 2. Offline fallback (no candidate models installed) with non-credible v6 -> locked + uncertain=true.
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
                &offline_ops,
            )
            .unwrap();
        assert!(offline_state.is_locked());
        assert!(offline_state.is_uncertain());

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
                        0.82,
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
                &mixed_he_ops,
            )
            .unwrap();
        assert_eq!(mixed_code, "he");
        assert!(mixed_state.is_locked());
        assert!(!mixed_state.is_uncertain());
    }
}
