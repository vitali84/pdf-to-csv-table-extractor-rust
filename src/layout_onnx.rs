//! ONNX document orientation classification (`pp_lcnet_doc_ori`) and visual page-element layout detection (`docling-layout-egret-medium`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use image::RgbImage;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::cv_ops::{ResizeFilter, resize_rgb};
use crate::download::{
    acquire_path_lock, download_verified_https_with_options_unlocked, is_offline_mode, sha256_file,
    validate_https_url,
};
use crate::error::{PdfToCsvError, Result};
use crate::hardware::{
    COREML_EP, CPU_EP, CUDA_EP, DIRECTML_EP, MIGRAPHX_EP, ROCM_EP, ResolvedAccelerator,
    detect_available_cpus, probe_hardware,
};
use crate::languages::get_languages_dir;
use crate::ort_session::{
    SessionConfig, SessionPool, cpu_accelerator_default, resolve_pool_thread_budget,
};
use crate::runtime::{env_override_path, expand_user_path};

/// Default base URL hosting custom layout and orientation ONNX models.
pub const DEFAULT_LAYOUT_BASE_URL: &str = "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1";

/// Minimum confidence for `PP-LCNet_x1_0_doc_ori` before falling back to OCR orientation probing.
pub const ORI_CONFIDENCE_THRESHOLD: f32 = 0.70;

const ORI_RESIZE_SHORT_SIDE: u32 = 256;
const ORI_CROP_SIZE: usize = 224;
const ORI_ANGLES: [i32; 4] = [0, 90, 180, 270];
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

const EGRET_INPUT_SIZE: usize = 640;
const LAYOUT_NMS_IOU_THRESHOLD: f32 = 0.65;
const DEFAULT_LAYOUT_SCORE_THRESHOLD: f32 = 0.45;
const MAX_CACHED_LAYOUT_MODELS: usize = 8;

/// 17 DocLayNet classes emitted by `docling-project/docling-layout-egret-medium`.
pub const LAYOUT_LABELS: [&str; 17] = [
    "caption",
    "footnote",
    "formula",
    "list_item",
    "page_footer",
    "page_header",
    "picture",
    "section_header",
    "table",
    "text",
    "title",
    "document_index",
    "code",
    "checkbox_selected",
    "checkbox_unselected",
    "form",
    "key_value_region",
];

/// Identifier for one pinned visual layout or orientation ONNX model asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LayoutModelKey {
    Ori,
    Layout,
    LayoutFp32,
}

impl LayoutModelKey {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ori => "ori",
            Self::Layout => "layout",
            Self::LayoutFp32 => "layout_fp32",
        }
    }
}

impl fmt::Display for LayoutModelKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LayoutModelKey {
    type Err = PdfToCsvError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ori" => Ok(Self::Ori),
            "layout" => Ok(Self::Layout),
            "layout_fp32" => Ok(Self::LayoutFp32),
            other => Err(PdfToCsvError::InvalidConfig(format!(
                "unknown layout model key {other:?}; expected 'ori', 'layout', or 'layout_fp32'"
            ))),
        }
    }
}

/// Variant selector for [`install_layout_models`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayoutVariant {
    #[default]
    Auto,
    Cpu,
    Gpu,
    All,
}

impl LayoutVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::All => "all",
        }
    }
}

impl fmt::Display for LayoutVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LayoutVariant {
    type Err = PdfToCsvError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "all" => Ok(Self::All),
            other => Err(PdfToCsvError::InvalidConfig(format!(
                "unsupported layout model variant {other:?}; expected 'auto', 'cpu', 'gpu', or 'all'"
            ))),
        }
    }
}

/// Pinned release URL, SHA-256, byte limit, and override metadata for one layout/orientation ONNX model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutModelSpec {
    pub key: LayoutModelKey,
    pub filename: &'static str,
    pub default_url: &'static str,
    pub sha256: &'static str,
    pub max_bytes: u64,
    pub env_var: &'static str,
    pub config_field: &'static str,
}

const ORI_MODEL_SPEC: LayoutModelSpec = LayoutModelSpec {
    key: LayoutModelKey::Ori,
    filename: "pp_lcnet_doc_ori.onnx",
    default_url: "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/pp_lcnet_doc_ori.onnx",
    sha256: "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92",
    max_bytes: 16 * 1024 * 1024,
    env_var: "PDF2CSV_ORI_MODEL",
    config_field: "ori_model_path",
};

const LAYOUT_MODEL_SPEC: LayoutModelSpec = LayoutModelSpec {
    key: LayoutModelKey::Layout,
    filename: "docling_layout_egret_medium.onnx",
    default_url: "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/docling_layout_egret_medium.onnx",
    sha256: "5aacfb776ae319125ef4c84ab65bff8b34be9cd9ec87b40e34c6f6f4bfe621c5",
    max_bytes: 96 * 1024 * 1024,
    env_var: "PDF2CSV_LAYOUT_MODEL",
    config_field: "layout_model_path",
};

const LAYOUT_FP32_MODEL_SPEC: LayoutModelSpec = LayoutModelSpec {
    key: LayoutModelKey::LayoutFp32,
    filename: "docling_layout_egret_medium_fp32.onnx",
    default_url: "https://github.com/vitali84/pdf-to-csv-table-extractor-rust/releases/download/layout-models-v1/docling_layout_egret_medium_fp32.onnx",
    sha256: "7861634ce106bd1d80534e6f62bf15512f4077ed9639b71cbadc54292860b79b",
    max_bytes: 128 * 1024 * 1024,
    env_var: "PDF2CSV_LAYOUT_MODEL",
    config_field: "layout_model_path",
};

const ALL_LAYOUT_KEYS: [LayoutModelKey; 3] = [
    LayoutModelKey::Ori,
    LayoutModelKey::Layout,
    LayoutModelKey::LayoutFp32,
];

/// Return the pinned [`LayoutModelSpec`] for `key`.
pub const fn layout_model_spec(key: LayoutModelKey) -> LayoutModelSpec {
    match key {
        LayoutModelKey::Ori => ORI_MODEL_SPEC,
        LayoutModelKey::Layout => LAYOUT_MODEL_SPEC,
        LayoutModelKey::LayoutFp32 => LAYOUT_FP32_MODEL_SPEC,
    }
}

/// Resolve the HTTPS download URL for `key`, applying `base_url_override` or `PDF2CSV_LAYOUT_BASE_URL` when set.
pub fn layout_model_url_with_base(
    key: LayoutModelKey,
    base_url_override: Option<&str>,
) -> Result<String> {
    let spec = layout_model_spec(key);
    let env_base;
    let raw_base = match base_url_override {
        Some(b) => Some(b),
        None => {
            env_base = std::env::var("PDF2CSV_LAYOUT_BASE_URL").ok();
            env_base.as_deref()
        }
    };

    if let Some(base) = raw_base {
        let trimmed = base.trim();
        if !trimmed.is_empty() {
            validate_https_url(trimmed)?;
            let clean = trimmed.trim_end_matches('/');
            return Ok(format!("{clean}/{}", spec.filename));
        }
    }
    Ok(spec.default_url.to_owned())
}

/// Resolve the HTTPS download URL for `key`, honoring `PDF2CSV_LAYOUT_BASE_URL`.
pub fn layout_model_url(key: LayoutModelKey) -> Result<String> {
    layout_model_url_with_base(key, None)
}

/// Select FP32 ONNX for GPU ONNX Runtime EPs and `reduce_range=True` INT8 for CPU.
pub fn resolve_layout_model_key(accelerator: Option<&ResolvedAccelerator>) -> LayoutModelKey {
    if accelerator.is_some_and(|acc| acc.onnx_primary_provider != CPU_EP) {
        LayoutModelKey::LayoutFp32
    } else {
        LayoutModelKey::Layout
    }
}

/// Single detected visual page element in original page pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutRegion {
    pub label: String,
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// Post-processed page layout detections partitioned by key element types.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PageLayoutResult {
    pub regions: Vec<LayoutRegion>,
    pub tables: Vec<LayoutRegion>,
    pub pictures: Vec<LayoutRegion>,
    pub captions: Vec<LayoutRegion>,
}

/// Predicted document orientation and clockwise rotation needed to make the page upright.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrientationPrediction {
    pub angle_deg: i32,
    pub rotate_cw_to_upright: i32,
    pub confidence: f32,
}

/// Cache and SHA-256 verification status for one base layout or orientation ONNX model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutModelStatus {
    pub key: String,
    pub filename: String,
    pub path: PathBuf,
    pub installed: bool,
    pub size_bytes: Option<u64>,
    pub sha256_ok: Option<bool>,
    pub override_active: bool,
}

/// Return the cache directory storing base visual layout and orientation ONNX models.
pub fn get_layout_dir(lang_dir: Option<&Path>) -> PathBuf {
    get_languages_dir(lang_dir).join("layout")
}

fn resolve_target_model_path_inner(
    key: LayoutModelKey,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    env_override: Option<PathBuf>,
) -> (PathBuf, bool) {
    let spec = layout_model_spec(key);
    if let Some(path) = override_path {
        return (expand_user_path(path), true);
    }
    if let Some(env_path) = env_override {
        return (env_path, true);
    }
    (get_layout_dir(lang_dir).join(spec.filename), false)
}

fn resolve_target_model_path(
    key: LayoutModelKey,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
) -> (PathBuf, bool) {
    let spec = layout_model_spec(key);
    resolve_target_model_path_inner(
        key,
        lang_dir,
        override_path,
        env_override_path(spec.env_var),
    )
}

fn offline_layout_error(spec: &LayoutModelSpec, target_path: &Path, reason: &str) -> PdfToCsvError {
    let install_cmd = if spec.key == LayoutModelKey::LayoutFp32 {
        "pdf2csv-tables layout install --variant gpu"
    } else {
        "pdf2csv-tables layout install"
    };
    PdfToCsvError::OfflineBlocked(format!(
        "Layout model {:?} {reason} at {} and offline mode is enabled. \
         Run `{install_cmd}` to cache base models locally, or set {} / ExtractionConfig.{}.",
        spec.filename,
        target_path.display(),
        spec.env_var,
        spec.config_field
    ))
}

/// Deterministic variant of [`ensure_layout_model`] accepting an explicit `offline` override
/// so parallel tests never mutate process-wide environment variables.
pub fn ensure_layout_model_with_offline(
    key: LayoutModelKey,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    offline: Option<bool>,
) -> Result<PathBuf> {
    let spec = layout_model_spec(key);
    let (target_path, is_override) = resolve_target_model_path(key, lang_dir, override_path);
    if is_override {
        if !target_path.is_file() {
            return Err(PdfToCsvError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "configured {} / {} model not found: {}",
                    spec.config_field,
                    spec.env_var,
                    target_path.display()
                ),
            )));
        }
        return Ok(target_path);
    }

    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    if target_path.is_file() && sha256_file(&target_path)? == spec.sha256 {
        return Ok(target_path);
    }
    if effective_offline {
        let reason = if target_path.is_file() {
            "failed SHA-256 verification"
        } else {
            "is not cached"
        };
        return Err(offline_layout_error(&spec, &target_path, reason));
    }

    let _lock = acquire_path_lock(&target_path)?;
    if target_path.is_file() && sha256_file(&target_path)? == spec.sha256 {
        return Ok(target_path);
    }

    let url = layout_model_url(key)?;
    download_verified_https_with_options_unlocked(
        &url,
        &target_path,
        spec.sha256,
        spec.max_bytes,
        Some(effective_offline),
    )
}

/// Return path to a ready-to-load layout ONNX model, downloading and verifying SHA-256 if uncached.
pub fn ensure_layout_model(
    key: LayoutModelKey,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
) -> Result<PathBuf> {
    ensure_layout_model_with_offline(key, lang_dir, override_path, None)
}

/// Return cache, size, SHA-256 verification, and override status for base layout models.
pub fn get_layout_status(lang_dir: Option<&Path>) -> Vec<LayoutModelStatus> {
    ALL_LAYOUT_KEYS
        .iter()
        .map(|&key| {
            let spec = layout_model_spec(key);
            let (path, override_active) = resolve_target_model_path(key, lang_dir, None);
            let installed = path.is_file();
            let size_bytes = installed
                .then(|| fs::metadata(&path).ok().map(|m| m.len()))
                .flatten();
            let sha256_ok = if installed && !override_active {
                sha256_file(&path).ok().map(|digest| digest == spec.sha256)
            } else {
                None
            };
            LayoutModelStatus {
                key: spec.key.as_str().to_owned(),
                filename: spec.filename.to_owned(),
                path,
                installed,
                size_bytes,
                sha256_ok,
                override_active,
            }
        })
        .collect()
}

fn has_gpu_ort_provider(lang_dir: Option<&Path>) -> bool {
    let hw = probe_hardware(lang_dir);
    let has_feature = |feat: &str| hw.compiled_ep_features.iter().any(|f| f == feat);
    hw.onnxruntime_providers.iter().any(|ep| {
        (ep == CUDA_EP && has_feature("cuda"))
            || (ep == MIGRAPHX_EP && has_feature("migraphx"))
            || (ep == ROCM_EP && has_feature("rocm"))
            || (ep == COREML_EP && has_feature("coreml"))
            || (ep == DIRECTML_EP && has_feature("directml"))
    })
}

fn resolve_install_keys(variant: LayoutVariant, lang_dir: Option<&Path>) -> Vec<LayoutModelKey> {
    match variant {
        LayoutVariant::Cpu => vec![LayoutModelKey::Ori, LayoutModelKey::Layout],
        LayoutVariant::Gpu => vec![LayoutModelKey::Ori, LayoutModelKey::LayoutFp32],
        LayoutVariant::All => vec![
            LayoutModelKey::Ori,
            LayoutModelKey::Layout,
            LayoutModelKey::LayoutFp32,
        ],
        LayoutVariant::Auto => {
            if has_gpu_ort_provider(lang_dir) {
                vec![
                    LayoutModelKey::Ori,
                    LayoutModelKey::Layout,
                    LayoutModelKey::LayoutFp32,
                ]
            } else {
                vec![LayoutModelKey::Ori, LayoutModelKey::Layout]
            }
        }
    }
}

struct CacheClearOnDrop {
    should_clear: bool,
}

impl Drop for CacheClearOnDrop {
    fn drop(&mut self) {
        if self.should_clear {
            clear_shared_layout_cache();
        }
    }
}

/// Deterministic variant of [`install_layout_models`] accepting an explicit `offline` override.
pub fn install_layout_models_with_offline(
    lang_dir: Option<&Path>,
    force: bool,
    variant: LayoutVariant,
    offline: Option<bool>,
) -> Result<Vec<PathBuf>> {
    let keys = resolve_install_keys(variant, lang_dir);
    let layout_dir = get_layout_dir(lang_dir);
    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    let mut installed = Vec::with_capacity(keys.len());
    let mut cache_guard = CacheClearOnDrop {
        should_clear: force,
    };

    for key in keys {
        let spec = layout_model_spec(key);
        let target_path = layout_dir.join(spec.filename);
        let _lock = acquire_path_lock(&target_path)?;

        if !force && target_path.is_file() && sha256_file(&target_path)? == spec.sha256 {
            installed.push(target_path);
            continue;
        }
        if effective_offline {
            let reason = if target_path.is_file() {
                "failed SHA-256 verification"
            } else {
                "is not cached"
            };
            return Err(offline_layout_error(&spec, &target_path, reason));
        }

        cache_guard.should_clear = true;
        let url = layout_model_url(key)?;
        let saved = download_verified_https_with_options_unlocked(
            &url,
            &target_path,
            spec.sha256,
            spec.max_bytes,
            Some(effective_offline),
        )?;
        installed.push(saved);
    }

    Ok(installed)
}

/// Download and SHA-256 verify base layout and orientation ONNX models into `<lang_dir>/layout/`.
pub fn install_layout_models(
    lang_dir: Option<&Path>,
    force: bool,
    variant: LayoutVariant,
) -> Result<Vec<PathBuf>> {
    install_layout_models_with_offline(lang_dir, force, variant, None)
}

/// Remove cached layout and orientation ONNX models from `<lang_dir>/layout/`.
pub fn remove_layout_models(lang_dir: Option<&Path>) -> Result<bool> {
    let layout_dir = get_layout_dir(lang_dir);
    let mut removed = false;

    for key in ALL_LAYOUT_KEYS {
        let model_file = layout_dir.join(layout_model_spec(key).filename);
        let _lock = acquire_path_lock(&model_file)?;
        if model_file.is_file() && crate::download::remove_file_with_retry(&model_file)? {
            removed = true;
        }
    }

    if layout_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(&layout_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("part") {
                    let _ = crate::download::remove_file_with_retry(&path);
                }
            }
        }
        let _ = fs::remove_dir(&layout_dir);
    }

    clear_shared_layout_cache();
    Ok(removed)
}

/// Resize (`short_side = 256`), center-crop (`224x224`), and ImageNet-normalize an RGB image into
/// a contiguous `[1, 3, 224, 224]` planar NCHW float buffer for `PP-LCNet_x1_0_doc_ori`.
pub fn preprocess_orientation_rgb(rgb: &RgbImage) -> Result<Vec<f32>> {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Image(
            "Input image must be non-empty".to_owned(),
        ));
    }

    // Center-crop the long axis BEFORE resizing to the exact source window feeding the
    // 224x224 center crop (+4px bilinear margin), capping resize RAM to ~200 KB even on
    // extreme aspect ratios like 100000x1.
    let crop_u32 = ORI_CROP_SIZE as u32;
    let crop_span_ratio = f64::from(crop_u32 + 4) / f64::from(ORI_RESIZE_SHORT_SIDE);
    let (cropped_buf, new_w, new_h) = if w < h {
        let max_src_h = ((f64::from(w) * crop_span_ratio).ceil() as u32).max(1);
        let (buf, eff_h) = if h > max_src_h {
            let y0 = (h - max_src_h) / 2;
            (
                Some(image::imageops::crop_imm(rgb, 0, y0, w, max_src_h).to_image()),
                max_src_h,
            )
        } else {
            (None, h)
        };
        let nh = ((f64::from(eff_h) * f64::from(ORI_RESIZE_SHORT_SIDE) / f64::from(w)).round()
            as u32)
            .max(crop_u32);
        (buf, ORI_RESIZE_SHORT_SIDE, nh)
    } else {
        let max_src_w = ((f64::from(h) * crop_span_ratio).ceil() as u32).max(1);
        let (buf, eff_w) = if w > max_src_w {
            let x0 = (w - max_src_w) / 2;
            (
                Some(image::imageops::crop_imm(rgb, x0, 0, max_src_w, h).to_image()),
                max_src_w,
            )
        } else {
            (None, w)
        };
        let nw = ((f64::from(eff_w) * f64::from(ORI_RESIZE_SHORT_SIDE) / f64::from(h)).round()
            as u32)
            .max(crop_u32);
        (buf, nw, ORI_RESIZE_SHORT_SIDE)
    };

    let src_rgb = cropped_buf.as_ref().unwrap_or(rgb);
    let resized = resize_rgb(src_rgb, new_w, new_h, ResizeFilter::Linear);
    let left = (new_w - crop_u32) / 2;
    let top = (new_h - crop_u32) / 2;

    let plane = ORI_CROP_SIZE * ORI_CROP_SIZE;
    let mut chw = vec![0.0_f32; 3 * plane];
    let (plane_r, rest) = chw.split_at_mut(plane);
    let (plane_g, plane_b) = rest.split_at_mut(plane);

    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_std = [
        1.0_f32 / IMAGENET_STD[0],
        1.0_f32 / IMAGENET_STD[1],
        1.0_f32 / IMAGENET_STD[2],
    ];
    let raw = resized.as_raw();
    let stride = new_w as usize * 3;
    let left_off = left as usize * 3;

    for row in 0..ORI_CROP_SIZE {
        let src_row_start = (top as usize + row) * stride + left_off;
        let dst_row_start = row * ORI_CROP_SIZE;
        let src_row = &raw[src_row_start..src_row_start + ORI_CROP_SIZE * 3];
        for (col, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            let dst = dst_row_start + col;
            plane_r[dst] = (f32::from(px[0]) * inv_255 - IMAGENET_MEAN[0]) * inv_std[0];
            plane_g[dst] = (f32::from(px[1]) * inv_255 - IMAGENET_MEAN[1]) * inv_std[1];
            plane_b[dst] = (f32::from(px[2]) * inv_255 - IMAGENET_MEAN[2]) * inv_std[2];
        }
    }

    Ok(chw)
}

/// Map 4-way `PP-LCNet_x1_0_doc_ori` probabilities to `(angle_deg, rotate_cw_to_upright, confidence)`.
pub fn postprocess_orientation_probs(probs: &[f32]) -> Result<OrientationPrediction> {
    if probs.len() < ORI_ANGLES.len() {
        return Err(PdfToCsvError::Runtime(format!(
            "unexpected doc_ori output length {}; expected >= {}",
            probs.len(),
            ORI_ANGLES.len()
        )));
    }
    let probs_4 = &probs[..ORI_ANGLES.len()];
    if probs_4.iter().any(|v| !v.is_finite()) {
        return Ok(OrientationPrediction {
            angle_deg: 0,
            rotate_cw_to_upright: 0,
            confidence: 0.0,
        });
    }

    let mut best_idx = 0usize;
    let mut best_val = probs_4[0];
    for (idx, &val) in probs_4.iter().enumerate().skip(1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }

    let angle_deg = ORI_ANGLES[best_idx];
    let rotate_cw_to_upright = (360 - angle_deg).rem_euclid(360);
    Ok(OrientationPrediction {
        angle_deg,
        rotate_cw_to_upright,
        confidence: best_val,
    })
}

/// Resize to `640x640` and scale to `[0.0, 1.0]` in planar `[1, 3, 640, 640]` NCHW order
/// for `docling-layout-egret-medium`.
pub fn preprocess_layout_rgb(rgb: &RgbImage) -> Result<Vec<f32>> {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Image(
            "Input image must be non-empty".to_owned(),
        ));
    }

    let size_u32 = EGRET_INPUT_SIZE as u32;
    let resized = resize_rgb(rgb, size_u32, size_u32, ResizeFilter::Linear);

    let plane = EGRET_INPUT_SIZE * EGRET_INPUT_SIZE;
    let mut chw = vec![0.0_f32; 3 * plane];
    let (plane_r, rest) = chw.split_at_mut(plane);
    let (plane_g, plane_b) = rest.split_at_mut(plane);

    let inv_255 = 1.0_f32 / 255.0_f32;
    for (idx, px) in resized.as_raw().as_chunks::<3>().0.iter().enumerate() {
        plane_r[idx] = f32::from(px[0]) * inv_255;
        plane_g[idx] = f32::from(px[1]) * inv_255;
        plane_b[idx] = f32::from(px[2]) * inv_255;
    }

    Ok(chw)
}

fn region_iou(a: &LayoutRegion, b: &LayoutRegion) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}

/// Apply class-aware greedy non-maximum suppression sorting descending by `score`.
pub fn nms_same_class(mut regions: Vec<LayoutRegion>, iou_threshold: f32) -> Vec<LayoutRegion> {
    regions.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<LayoutRegion> = Vec::with_capacity(regions.len());
    for region in regions {
        if kept
            .iter()
            .any(|k| k.label == region.label && region_iou(k, &region) >= iou_threshold)
        {
            continue;
        }
        kept.push(region);
    }
    kept
}

/// Decode `docling-layout-egret-medium` `logits` `[Q, C]` and `pred_boxes` `[Q, 4]` into
/// pixel-space [`PageLayoutResult`] with clamped sigmoid probabilities and class-aware NMS (`0.65`).
pub fn postprocess_layout_outputs(
    logits: &[f32],
    pred_boxes: &[f32],
    num_queries: usize,
    num_classes: usize,
    image_width: u32,
    image_height: u32,
    score_threshold: f32,
) -> Result<PageLayoutResult> {
    if !score_threshold.is_finite() || !(0.0..=1.0).contains(&score_threshold) {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "score_threshold must be a finite float in [0.0, 1.0], got {score_threshold}"
        )));
    }
    let expected_logits = num_queries.saturating_mul(num_classes);
    let expected_boxes = num_queries.saturating_mul(4);
    if logits.len() < expected_logits || pred_boxes.len() < expected_boxes {
        return Err(PdfToCsvError::Runtime(format!(
            "unexpected layout model output buffers: logits len {} (expected >= {expected_logits}), boxes len {} (expected >= {expected_boxes})",
            logits.len(),
            pred_boxes.len()
        )));
    }
    if num_queries == 0 || num_classes == 0 || image_width == 0 || image_height == 0 {
        return Ok(PageLayoutResult::default());
    }

    let w_f = image_width as f32;
    let h_f = image_height as f32;
    let mut raw_regions = Vec::new();

    for q in 0..num_queries {
        let row_logits = &logits[q * num_classes..(q + 1) * num_classes];
        let mut has_non_finite = false;
        let mut best_cid = 0usize;
        let mut best_prob = f32::NEG_INFINITY;
        let mut best_logit = 0.0_f32;

        for (cid, &raw_logit) in row_logits.iter().enumerate() {
            if !raw_logit.is_finite() {
                has_non_finite = true;
                break;
            }
            // Clamp -logit to [-88, 88] so exp() never overflows f32.
            let neg = (-raw_logit).clamp(-88.0, 88.0);
            let prob = 1.0_f32 / (1.0_f32 + neg.exp());
            if prob > best_prob {
                best_prob = prob;
                best_cid = cid;
                best_logit = raw_logit;
            }
        }

        if has_non_finite
            || !best_prob.is_finite()
            || best_prob < score_threshold
            || best_cid >= LAYOUT_LABELS.len()
            || !best_logit.is_finite()
        {
            continue;
        }

        let bx = &pred_boxes[q * 4..(q + 1) * 4];
        let (cx, cy, bw, bh) = (bx[0], bx[1], bx[2], bx[3]);
        if !cx.is_finite() || !cy.is_finite() || !bw.is_finite() || !bh.is_finite() {
            continue;
        }

        let x1 = ((cx - bw * 0.5) * w_f).clamp(0.0, w_f);
        let y1 = ((cy - bh * 0.5) * h_f).clamp(0.0, h_f);
        let x2 = ((cx + bw * 0.5) * w_f).clamp(0.0, w_f);
        let y2 = ((cy + bh * 0.5) * h_f).clamp(0.0, h_f);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        raw_regions.push(LayoutRegion {
            label: LAYOUT_LABELS[best_cid].to_owned(),
            score: best_prob,
            x1,
            y1,
            x2,
            y2,
        });
    }

    let regions = nms_same_class(raw_regions, LAYOUT_NMS_IOU_THRESHOLD);
    let tables = regions
        .iter()
        .filter(|r| r.label == "table")
        .cloned()
        .collect();
    let pictures = regions
        .iter()
        .filter(|r| r.label == "picture")
        .cloned()
        .collect();
    let captions = regions
        .iter()
        .filter(|r| r.label == "caption")
        .cloned()
        .collect();

    Ok(PageLayoutResult {
        regions,
        tables,
        pictures,
        captions,
    })
}

/// 4-way document orientation classifier (`0/90/180/270` deg) backed by a concurrent `ort` session pool.
pub struct OrientationClassifier {
    model_path: PathBuf,
    pool: SessionPool,
}

impl OrientationClassifier {
    /// Load `PP-LCNet_x1_0_doc_ori` on CPU ONNX Runtime using a multi-session pool.
    pub fn new(model_path: impl AsRef<Path>, intra_threads: Option<usize>) -> Result<Self> {
        Self::new_with_workers(model_path, None, intra_threads, None)
    }

    /// Load `PP-LCNet_x1_0_doc_ori` with explicit `lang_dir` for ONNX Runtime discovery.
    pub fn new_with_lang_dir(
        model_path: impl AsRef<Path>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
    ) -> Result<Self> {
        Self::new_with_workers(model_path, None, intra_threads, lang_dir)
    }

    /// Load `PP-LCNet_x1_0_doc_ori` with explicit worker pool concurrency, `intra_threads`, and `lang_dir`.
    pub fn new_with_workers(
        model_path: impl AsRef<Path>,
        workers: Option<usize>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
    ) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let cpu_acc = cpu_accelerator_default();
        let (pool_size, eff_intra) = resolve_pool_thread_budget(
            &cpu_acc,
            workers,
            intra_threads,
            detect_available_cpus(),
            Some(4),
        );
        let config = SessionConfig {
            accelerator: cpu_acc,
            strict_device: false,
            intra_threads: eff_intra,
            enable_cpu_mem_arena: false,
            lang_dir: lang_dir.map(Path::to_path_buf),
        };
        let pool = SessionPool::new(model_path.clone(), config, pool_size)?;
        Ok(Self { model_path, pool })
    }

    /// Path to the loaded orientation ONNX model.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Maximum concurrent ONNX sessions permitted in this classifier's pool.
    pub fn pool_capacity(&self) -> usize {
        self.pool.max_sessions()
    }

    /// Configured ONNX Runtime intra-op thread count per pooled session.
    pub fn intra_threads(&self) -> usize {
        self.pool.intra_threads()
    }

    /// Number of ONNX sessions currently instantiated by this classifier.
    pub fn created_sessions(&self) -> usize {
        self.pool.created_sessions()
    }

    /// Predict page orientation `(angle_deg, rotate_cw_to_upright, confidence)`.
    pub fn predict(&self, rgb: &RgbImage) -> Result<OrientationPrediction> {
        let chw = preprocess_orientation_rgb(rgb)?;
        let input_tensor = Tensor::from_array(([1_usize, 3, ORI_CROP_SIZE, ORI_CROP_SIZE], chw))
            .map_err(|err| {
                PdfToCsvError::Runtime(format!("failed creating doc_ori input tensor: {err}"))
            })?;
        let input_name = self.pool.input_name_or("x");

        let mut session = self.pool.checkout()?;
        let outputs = session
            .run(ort::inputs![input_name.as_str() => input_tensor])
            .map_err(|err| PdfToCsvError::Runtime(format!("doc_ori inference failed: {err}")))?;
        if outputs.len() == 0 {
            return Err(PdfToCsvError::Runtime(
                "doc_ori model returned 0 outputs".to_owned(),
            ));
        }
        let (shape, probs) = outputs[0].try_extract_tensor::<f32>().map_err(|err| {
            PdfToCsvError::Runtime(format!("failed reading doc_ori output tensor: {err}"))
        })?;
        validate_orientation_output_shape(shape, probs.len())?;
        postprocess_orientation_probs(probs)
    }
}

fn validate_orientation_output_shape(shape: &[i64], len: usize) -> Result<()> {
    let valid_shape = matches!(shape, [1, 4] | [4]);
    if !valid_shape || len != ORI_ANGLES.len() {
        return Err(PdfToCsvError::Runtime(format!(
            "unexpected doc_ori output tensor shape {shape:?} (len {len}); expected [1, 4] or [4]"
        )));
    }
    Ok(())
}

fn parse_3d_or_2d_shape(
    shape: &[i64],
    expected_last_dim: Option<usize>,
    label: &str,
) -> Result<(usize, usize)> {
    let (rows, cols) = match shape {
        [batch, rows, cols] if *batch >= 1 && *rows >= 0 && *cols >= 0 => {
            (*rows as usize, *cols as usize)
        }
        [rows, cols] if *rows >= 0 && *cols >= 0 => (*rows as usize, *cols as usize),
        _ => {
            return Err(PdfToCsvError::Runtime(format!(
                "unexpected {label} tensor shape {shape:?}"
            )));
        }
    };
    if let Some(expected) = expected_last_dim
        && cols != expected
    {
        return Err(PdfToCsvError::Runtime(format!(
            "unexpected {label} trailing dimension {cols}; expected {expected}"
        )));
    }
    Ok((rows, cols))
}

impl fmt::Debug for OrientationClassifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrientationClassifier")
            .field("model_path", &self.model_path)
            .field("pool_capacity", &self.pool.max_sessions())
            .field("created_sessions", &self.pool.created_sessions())
            .finish()
    }
}

/// Visual page element detector backed by `docling-layout-egret-medium` ONNX Runtime.
pub struct LayoutDetector {
    model_path: PathBuf,
    pool: SessionPool,
}

impl fmt::Debug for LayoutDetector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LayoutDetector")
            .field("model_path", &self.model_path)
            .field("pool_capacity", &self.pool.max_sessions())
            .field("created_sessions", &self.pool.created_sessions())
            .finish()
    }
}

impl LayoutDetector {
    /// Load `docling-layout-egret-medium` for `accelerator` (defaults to CPU when `None`).
    pub fn new(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        intra_threads: Option<usize>,
    ) -> Result<Self> {
        Self::new_with_workers(model_path, accelerator, false, None, intra_threads, None)
    }

    /// Load `docling-layout-egret-medium` with explicit `strict_device`, `intra_threads`, and `lang_dir`.
    pub fn new_with_options(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
    ) -> Result<Self> {
        Self::new_with_workers(
            model_path,
            accelerator,
            strict_device,
            None,
            intra_threads,
            lang_dir,
        )
    }

    /// Load `docling-layout-egret-medium` with explicit `strict_device`, worker pool size, `intra_threads`, and `lang_dir`.
    pub fn new_with_workers(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
        workers: Option<usize>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
    ) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let acc = accelerator.cloned().unwrap_or_else(cpu_accelerator_default);
        let avail_cpus = detect_available_cpus();
        let (pool_size, eff_intra) =
            resolve_pool_thread_budget(&acc, workers, intra_threads, avail_cpus, None);
        let config = SessionConfig {
            accelerator: acc,
            strict_device,
            intra_threads: eff_intra,
            enable_cpu_mem_arena: false,
            lang_dir: lang_dir.map(Path::to_path_buf),
        };
        let pool = SessionPool::new(model_path.clone(), config, pool_size)?;
        Ok(Self { model_path, pool })
    }

    /// Path to the loaded layout ONNX model.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Maximum concurrent ONNX sessions permitted in this detector's pool.
    pub fn pool_capacity(&self) -> usize {
        self.pool.max_sessions()
    }

    /// Configured ONNX Runtime intra-op thread count per pooled session.
    pub fn intra_threads(&self) -> usize {
        self.pool.intra_threads()
    }

    /// Number of ONNX sessions currently instantiated by this detector.
    pub fn created_sessions(&self) -> usize {
        self.pool.created_sessions()
    }

    /// Detect visual document elements in `rgb` using the default `0.45` confidence threshold.
    pub fn detect_default(&self, rgb: &RgbImage) -> Result<PageLayoutResult> {
        self.detect(rgb, DEFAULT_LAYOUT_SCORE_THRESHOLD)
    }

    /// Detect visual document elements in `rgb` and return post-processed [`PageLayoutResult`].
    pub fn detect(&self, rgb: &RgbImage, score_threshold: f32) -> Result<PageLayoutResult> {
        if !score_threshold.is_finite() || !(0.0..=1.0).contains(&score_threshold) {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "score_threshold must be a finite float in [0.0, 1.0], got {score_threshold}"
            )));
        }

        let (width, height) = rgb.dimensions();
        let chw = preprocess_layout_rgb(rgb)?;
        let input_tensor =
            Tensor::from_array(([1_usize, 3, EGRET_INPUT_SIZE, EGRET_INPUT_SIZE], chw)).map_err(
                |err| PdfToCsvError::Runtime(format!("failed creating layout input tensor: {err}")),
            )?;
        let input_name = self.pool.input_name_or("pixel_values");
        let use_named_outputs = self.pool.output_names().iter().any(|n| n == "logits")
            && self.pool.output_names().iter().any(|n| n == "pred_boxes");

        let mut session = self.pool.checkout()?;
        let outputs = session
            .run(ort::inputs![input_name.as_str() => input_tensor])
            .map_err(|err| PdfToCsvError::Runtime(format!("layout inference failed: {err}")))?;
        if outputs.len() < 2 {
            return Err(PdfToCsvError::Runtime(format!(
                "expected >= 2 outputs (logits, pred_boxes) from layout model, got {}",
                outputs.len()
            )));
        }

        let logits_val = if use_named_outputs {
            &outputs["logits"]
        } else {
            &outputs[0]
        };
        let boxes_val = if use_named_outputs {
            &outputs["pred_boxes"]
        } else {
            &outputs[1]
        };

        let (logits_shape, logits_data) =
            logits_val.try_extract_tensor::<f32>().map_err(|err| {
                PdfToCsvError::Runtime(format!("failed reading layout logits tensor: {err}"))
            })?;
        let (boxes_shape, boxes_data) = boxes_val.try_extract_tensor::<f32>().map_err(|err| {
            PdfToCsvError::Runtime(format!("failed reading layout pred_boxes tensor: {err}"))
        })?;

        let (num_queries, num_classes) = parse_3d_or_2d_shape(logits_shape, None, "logits")?;
        let (box_queries, _) = parse_3d_or_2d_shape(boxes_shape, Some(4), "pred_boxes")?;
        if num_queries != box_queries {
            return Err(PdfToCsvError::Runtime(format!(
                "layout output query count mismatch: logits has {num_queries}, pred_boxes has {box_queries}"
            )));
        }

        postprocess_layout_outputs(
            logits_data,
            boxes_data,
            num_queries,
            num_classes,
            width,
            height,
            score_threshold,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CacheModelEntryKey {
    Ori,
    Layout(LayoutModelKey),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    model: CacheModelEntryKey,
    path_key: String,
    providers: Vec<String>,
    gpu_id: u32,
    strict_device: bool,
    pool_size: usize,
    intra_threads: usize,
}

enum CachedInstance {
    Orientation(Arc<OrientationClassifier>),
    Detector(Arc<LayoutDetector>),
}

impl Clone for CachedInstance {
    fn clone(&self) -> Self {
        match self {
            Self::Orientation(c) => Self::Orientation(Arc::clone(c)),
            Self::Detector(d) => Self::Detector(Arc::clone(d)),
        }
    }
}

#[derive(Default)]
struct CacheState {
    entries: HashMap<CacheKey, CachedInstance>,
    lru: VecDeque<CacheKey>,
    in_flight: HashSet<CacheKey>,
    epoch: u64,
}

struct SharedLayoutCache {
    state: Mutex<CacheState>,
    condvar: Condvar,
}

impl SharedLayoutCache {
    fn new() -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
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

    fn touch_lru(lru: &mut VecDeque<CacheKey>, key: &CacheKey) {
        if let Some(pos) = lru.iter().position(|k| k == key) {
            lru.remove(pos);
        }
        lru.push_back(key.clone());
    }

    fn get_or_create<F>(&self, key: CacheKey, build: F) -> Result<CachedInstance>
    where
        F: FnOnce() -> Result<CachedInstance>,
    {
        struct InFlightGuard<'a> {
            cache: &'a SharedLayoutCache,
            key: Option<CacheKey>,
        }

        impl Drop for InFlightGuard<'_> {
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
            while guard.entries.len() > MAX_CACHED_LAYOUT_MODELS {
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

static SHARED_LAYOUT_CACHE: OnceLock<SharedLayoutCache> = OnceLock::new();

fn shared_cache() -> &'static SharedLayoutCache {
    SHARED_LAYOUT_CACHE.get_or_init(SharedLayoutCache::new)
}

/// Clear all cached shared [`OrientationClassifier`] and [`LayoutDetector`] instances.
pub fn clear_shared_layout_cache() {
    shared_cache().clear();
}

fn canonicalize_existing_ancestor(abs: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(abs) {
        return canon;
    }
    let mut missing_tail: Vec<&std::ffi::OsStr> = Vec::new();
    let mut cur = abs;
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            missing_tail.push(name);
        }
        if let Ok(mut canon) = fs::canonicalize(parent) {
            for comp in missing_tail.into_iter().rev() {
                canon.push(comp);
            }
            return canon;
        }
        cur = parent;
    }
    abs.to_path_buf()
}

fn path_cache_key(path: &Path) -> String {
    let abs = crate::download::lexical_normalize_path(
        &std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
    );
    if cfg!(windows) {
        abs.to_string_lossy().to_lowercase()
    } else {
        canonicalize_existing_ancestor(&abs)
            .to_string_lossy()
            .into_owned()
    }
}

/// Return a shared, thread-safe [`OrientationClassifier`] instance.
pub fn get_shared_orientation_classifier(
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    intra_threads: Option<usize>,
) -> Result<Arc<OrientationClassifier>> {
    get_shared_orientation_classifier_for_workers(lang_dir, override_path, None, intra_threads)
}

/// Return a shared, thread-safe [`OrientationClassifier`] sized for `workers` concurrent callers.
pub fn get_shared_orientation_classifier_for_workers(
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    workers: Option<usize>,
    intra_threads: Option<usize>,
) -> Result<Arc<OrientationClassifier>> {
    let cpu_acc = cpu_accelerator_default();
    let (pool_size, eff_threads) = resolve_pool_thread_budget(
        &cpu_acc,
        workers,
        intra_threads,
        detect_available_cpus(),
        Some(4),
    );
    let (target_path, _) = resolve_target_model_path(LayoutModelKey::Ori, lang_dir, override_path);
    let cache_key = CacheKey {
        model: CacheModelEntryKey::Ori,
        path_key: path_cache_key(&target_path),
        providers: vec![CPU_EP.to_owned()],
        gpu_id: 0,
        strict_device: false,
        pool_size,
        intra_threads: eff_threads,
    };

    let entry = shared_cache().get_or_create(cache_key, || {
        let model_path = ensure_layout_model(LayoutModelKey::Ori, lang_dir, override_path)?;
        let clf = OrientationClassifier::new_with_workers(
            &model_path,
            Some(pool_size),
            Some(eff_threads),
            lang_dir,
        )?;
        Ok(CachedInstance::Orientation(Arc::new(clf)))
    })?;

    match entry {
        CachedInstance::Orientation(clf) => Ok(clf),
        CachedInstance::Detector(_) => unreachable!("orientation cache key returned detector"),
    }
}

/// Return a shared, thread-safe [`LayoutDetector`] instance for `accelerator` with CPU fallback enabled.
pub fn get_shared_layout_detector(
    accelerator: &ResolvedAccelerator,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    intra_threads: Option<usize>,
) -> Result<Arc<LayoutDetector>> {
    get_shared_layout_detector_for_workers(
        accelerator,
        false,
        lang_dir,
        override_path,
        None,
        intra_threads,
    )
}

/// Return a shared, thread-safe [`LayoutDetector`] instance for `accelerator` honoring `strict_device`.
pub fn get_shared_layout_detector_with_strict(
    accelerator: &ResolvedAccelerator,
    strict_device: bool,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    intra_threads: Option<usize>,
) -> Result<Arc<LayoutDetector>> {
    get_shared_layout_detector_for_workers(
        accelerator,
        strict_device,
        lang_dir,
        override_path,
        None,
        intra_threads,
    )
}

/// Return a shared, thread-safe [`LayoutDetector`] sized for `workers` concurrent callers.
pub fn get_shared_layout_detector_for_workers(
    accelerator: &ResolvedAccelerator,
    strict_device: bool,
    lang_dir: Option<&Path>,
    override_path: Option<&Path>,
    workers: Option<usize>,
    intra_threads: Option<usize>,
) -> Result<Arc<LayoutDetector>> {
    let (pool_size, eff_threads) = resolve_pool_thread_budget(
        accelerator,
        workers,
        intra_threads,
        detect_available_cpus(),
        None,
    );
    let model_key = resolve_layout_model_key(Some(accelerator));
    let (target_path, _) = resolve_target_model_path(model_key, lang_dir, override_path);
    let gpu_id = if accelerator.use_gpu() {
        accelerator.gpu_id
    } else {
        0
    };
    let cache_key = CacheKey {
        model: CacheModelEntryKey::Layout(model_key),
        path_key: path_cache_key(&target_path),
        providers: accelerator.onnx_providers.clone(),
        gpu_id,
        strict_device,
        pool_size,
        intra_threads: eff_threads,
    };

    let entry = shared_cache().get_or_create(cache_key, || {
        let model_path = ensure_layout_model(model_key, lang_dir, override_path)?;
        let det = LayoutDetector::new_with_workers(
            &model_path,
            Some(accelerator),
            strict_device,
            Some(pool_size),
            Some(eff_threads),
            lang_dir,
        )?;
        Ok(CachedInstance::Detector(Arc::new(det)))
    })?;

    match entry {
        CachedInstance::Detector(det) => Ok(det),
        CachedInstance::Orientation(_) => unreachable!("layout cache key returned classifier"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::DeviceMode;

    #[test]
    fn resolve_target_path_precedence_override_then_env_then_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let override_p = tmp.path().join("explicit.onnx");
        let env_p = tmp.path().join("env.onnx");

        // 1. Explicit override wins over env and cache
        let (p1, o1) = resolve_target_model_path_inner(
            LayoutModelKey::Layout,
            Some(tmp.path()),
            Some(&override_p),
            Some(env_p.clone()),
        );
        assert_eq!(p1, override_p);
        assert!(o1);

        // 2. Env override wins over cache
        let (p2, o2) = resolve_target_model_path_inner(
            LayoutModelKey::Layout,
            Some(tmp.path()),
            None,
            Some(env_p.clone()),
        );
        assert_eq!(p2, env_p);
        assert!(o2);

        // 3. Default falls back to <lang_dir>/layout/<filename>
        let (p3, o3) =
            resolve_target_model_path_inner(LayoutModelKey::Layout, Some(tmp.path()), None, None);
        assert_eq!(
            p3,
            tmp.path()
                .join("layout")
                .join("docling_layout_egret_medium.onnx")
        );
        assert!(!o3);
    }

    #[test]
    fn strict_device_missing_feature_fails_fast_without_initializing_ort_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let model_path = tmp.path().join("dummy.onnx");
        fs::write(&model_path, b"not-a-model").unwrap();
        let empty_lang_dir = tempfile::tempdir().unwrap();

        #[cfg(not(feature = "coreml"))]
        {
            let coreml_acc = ResolvedAccelerator {
                requested: DeviceMode::CoreMl,
                resolved_device: DeviceMode::CoreMl,
                gpu_id: 0,
                onnx_providers: vec!["CoreMLExecutionProvider".to_owned(), CPU_EP.to_owned()],
                onnx_primary_provider: "CoreMLExecutionProvider".to_owned(),
                warnings: Vec::new(),
            };
            let err = LayoutDetector::new_with_options(
                &model_path,
                Some(&coreml_acc),
                true,
                Some(1),
                Some(empty_lang_dir.path()),
            )
            .expect_err("strict CoreML without feature must fail fast");
            assert!(matches!(err, PdfToCsvError::Runtime(_)));
            assert!(
                err.to_string().contains("--features coreml"),
                "unexpected error: {err}"
            );
            assert!(
                !empty_lang_dir.path().join("runtime").exists(),
                "ensure_ort_environment must not run when EP feature is missing"
            );
        }

        #[cfg(not(feature = "cuda"))]
        {
            let cuda_acc = ResolvedAccelerator {
                requested: DeviceMode::Cuda,
                resolved_device: DeviceMode::Cuda,
                gpu_id: 0,
                onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
                onnx_primary_provider: CUDA_EP.to_owned(),
                warnings: Vec::new(),
            };
            let err = LayoutDetector::new_with_options(
                &model_path,
                Some(&cuda_acc),
                true,
                Some(1),
                Some(empty_lang_dir.path()),
            )
            .expect_err("strict CUDA without feature must fail fast");
            assert!(matches!(err, PdfToCsvError::Runtime(_)));
            assert!(
                err.to_string().contains("--features cuda"),
                "unexpected error: {err}"
            );
            assert!(!empty_lang_dir.path().join("runtime").exists());
        }

        #[cfg(not(feature = "rocm"))]
        {
            let rocm_acc = ResolvedAccelerator {
                requested: DeviceMode::Rocm,
                resolved_device: DeviceMode::Rocm,
                gpu_id: 0,
                onnx_providers: vec![ROCM_EP.to_owned(), CPU_EP.to_owned()],
                onnx_primary_provider: ROCM_EP.to_owned(),
                warnings: Vec::new(),
            };
            let err = LayoutDetector::new_with_options(
                &model_path,
                Some(&rocm_acc),
                true,
                Some(1),
                Some(empty_lang_dir.path()),
            )
            .expect_err("strict ROCm without feature must fail fast");
            assert!(matches!(err, PdfToCsvError::Runtime(_)));
            assert!(
                err.to_string().contains("--features rocm"),
                "unexpected error: {err}"
            );
            assert!(!empty_lang_dir.path().join("runtime").exists());
        }

        #[cfg(not(feature = "directml"))]
        {
            let dml_acc = ResolvedAccelerator {
                requested: DeviceMode::DirectMl,
                resolved_device: DeviceMode::DirectMl,
                gpu_id: 0,
                onnx_providers: vec!["DmlExecutionProvider".to_owned(), CPU_EP.to_owned()],
                onnx_primary_provider: "DmlExecutionProvider".to_owned(),
                warnings: Vec::new(),
            };
            let err = LayoutDetector::new_with_options(
                &model_path,
                Some(&dml_acc),
                true,
                Some(1),
                Some(empty_lang_dir.path()),
            )
            .expect_err("strict DirectML without feature must fail fast");
            assert!(matches!(err, PdfToCsvError::Runtime(_)));
            assert!(
                err.to_string().contains("--features directml"),
                "unexpected error: {err}"
            );
            assert!(!empty_lang_dir.path().join("runtime").exists());
        }

        #[cfg(feature = "coreml")]
        if is_offline_mode() || crate::runtime::is_ort_env_initialized() {
            let coreml_acc = ResolvedAccelerator {
                requested: DeviceMode::CoreMl,
                resolved_device: DeviceMode::CoreMl,
                gpu_id: 0,
                onnx_providers: vec!["CoreMLExecutionProvider".to_owned(), CPU_EP.to_owned()],
                onnx_primary_provider: "CoreMLExecutionProvider".to_owned(),
                warnings: Vec::new(),
            };
            let err = LayoutDetector::new_with_options(
                &model_path,
                Some(&coreml_acc),
                true,
                Some(1),
                Some(empty_lang_dir.path()),
            )
            .expect_err("strict CoreML with invalid model or unavailable EP must error");
            assert!(
                matches!(
                    err,
                    PdfToCsvError::Runtime(_) | PdfToCsvError::OfflineBlocked(_)
                ),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn thread_budget_prevents_pool_oversubscription() {
        let cpus = detect_available_cpus();
        let cpu_acc = cpu_accelerator_default();

        // Always verify pure pool/intra-thread budgeting math even on clean/offline hosts.
        let (ori_cap, ori_intra) = resolve_pool_thread_budget(&cpu_acc, None, None, cpus, Some(4));
        let (lay_cap, lay_intra) = resolve_pool_thread_budget(&cpu_acc, None, None, cpus, None);
        assert!(ori_cap * ori_intra <= cpus);
        assert!(lay_cap * lay_intra <= cpus);
        assert_eq!(
            resolve_pool_thread_budget(&cpu_acc, Some(1), None, cpus, Some(4)),
            (
                1,
                crate::hardware::compute_ort_intra_threads(1, cpus).min(4)
            )
        );
        assert_eq!(
            resolve_pool_thread_budget(&cpu_acc, Some(1), None, cpus, None),
            (1, crate::hardware::compute_ort_intra_threads(1, cpus))
        );

        let ori_path = get_layout_dir(None).join("pp_lcnet_doc_ori.onnx");
        let layout_path = get_layout_dir(None).join("docling_layout_egret_medium.onnx");
        if !ori_path.is_file()
            || !layout_path.is_file()
            || (is_offline_mode() && crate::runtime::find_existing_ort_library(None).is_none())
        {
            return;
        }

        let clf = OrientationClassifier::new(&ori_path, None).unwrap();
        let det = LayoutDetector::new(&layout_path, Some(&cpu_acc), None).unwrap();

        assert!(
            clf.pool_capacity() * clf.intra_threads() <= cpus,
            "ori pool {} * intra {} exceeded {cpus} CPUs",
            clf.pool_capacity(),
            clf.intra_threads()
        );
        assert!(
            det.pool_capacity() * det.intra_threads() <= cpus,
            "layout pool {} * intra {} exceeded {cpus} CPUs",
            det.pool_capacity(),
            det.intra_threads()
        );

        let clf_single =
            OrientationClassifier::new_with_workers(&ori_path, Some(1), None, None).unwrap();
        let det_single = LayoutDetector::new_with_workers(
            &layout_path,
            Some(&cpu_acc),
            false,
            Some(1),
            None,
            None,
        )
        .unwrap();
        assert_eq!(clf_single.pool_capacity(), 1);
        assert_eq!(
            clf_single.intra_threads(),
            crate::hardware::compute_ort_intra_threads(1, cpus).min(4)
        );
        assert_eq!(det_single.pool_capacity(), 1);
        assert_eq!(
            det_single.intra_threads(),
            crate::hardware::compute_ort_intra_threads(1, cpus)
        );
    }

    #[test]
    fn orientation_shape_validation_and_layout_non_finite_logits() {
        assert!(validate_orientation_output_shape(&[1, 4], 4).is_ok());
        assert!(validate_orientation_output_shape(&[4], 4).is_ok());
        assert!(matches!(
            validate_orientation_output_shape(&[2, 4], 8).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
        assert!(matches!(
            validate_orientation_output_shape(&[1, 3], 3).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
        assert!(matches!(
            validate_orientation_output_shape(&[1, 2, 2], 4).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));

        // Order-independent rejection when any logit in a query is +/-INF or NaN.
        for bad_idx in [0usize, 10, 16] {
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut logits = vec![-10.0_f32; 17];
                logits[8] = 5.0; // valid "table" logit
                logits[bad_idx] = bad_val;
                let boxes = [0.5_f32, 0.5, 0.4, 0.4];
                let res =
                    postprocess_layout_outputs(&logits, &boxes, 1, 17, 800, 1000, 0.45).unwrap();
                assert!(
                    res.regions.is_empty(),
                    "expected query with non-finite logit at {bad_idx}={bad_val} to be skipped"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn path_cache_key_matches_before_and_after_file_creation_with_symlink_ancestor() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().unwrap();
        let real_root = tmp.path().join("real_cache");
        fs::create_dir_all(&real_root).unwrap();
        let link_root = tmp.path().join("link_cache");
        symlink(&real_root, &link_root).unwrap();

        let model_via_link = link_root.join("layout").join("pp_lcnet_doc_ori.onnx");
        let model_via_real = real_root.join("layout").join("pp_lcnet_doc_ori.onnx");

        // Before download (neither `layout/` nor the model file exists yet):
        let key_before_link = path_cache_key(&model_via_link);
        let key_before_real = path_cache_key(&model_via_real);
        assert_eq!(key_before_link, key_before_real);

        // After download creates `layout/` and writes the model file:
        fs::create_dir_all(model_via_real.parent().unwrap()).unwrap();
        fs::write(&model_via_real, b"onnx").unwrap();
        let key_after_link = path_cache_key(&model_via_link);
        let key_after_real = path_cache_key(&model_via_real);
        assert_eq!(key_before_link, key_after_link);
        assert_eq!(key_after_link, key_after_real);
    }
}
