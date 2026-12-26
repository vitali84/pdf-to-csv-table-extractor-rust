use std::fs;
use std::path::{Path, PathBuf};

use image::RgbImage;
use rayon::prelude::*;

use crate::cv_ops::{ResizeFilter, resize_rgb};
use crate::error::{CancelCheck, PdfToCsvError, Result, check_cancelled};
use crate::hardware::{ResolvedAccelerator, detect_available_cpus};
use crate::languages::RecPadMode;
use crate::ort_session::{
    SessionConfig, SessionPool, cpu_accelerator_default, resolve_pool_thread_budget,
};

use super::bidi::reorder_rtl_visual_to_logical;

const DEFAULT_REC_SHAPE: (usize, usize, usize) = (3, 48, 160);
const THAI_REC_SHAPE: (usize, usize, usize) = (3, 48, 320);
const DEFAULT_REC_BATCH_NUM: usize = 6;
const MAX_REC_ORT_THREADS: usize = 8;
const MAX_WH_RATIO_JUMP: f32 = 1.35;
const MAX_WHITE_REC_WIDTH: usize = 2048;
const WHITE_REC_BATCH_SIZE: usize = 4;
const WHITE_REC_MAX_WIDTH_RATIO: f32 = 2.0;
const WHITE_RIGHT_MARGIN_PX: usize = 4;
const PARALLEL_CROP_THRESHOLD: usize = 8;

/// Single recognized text line with mean CTC confidence in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OcrRecLine {
    pub text: String,
    pub confidence: f32,
}

/// Build RapidOCR CTC character table (`["<blank>", ...lines, " "]`) from dictionary lines.
pub fn load_charset_from_lines<'a>(lines: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut chars = Vec::new();
    chars.push("<blank>".to_owned());
    for (idx, line) in lines.enumerate() {
        let clean = if idx == 0 {
            line.trim_start_matches('\u{FEFF}')
        } else {
            line
        };
        chars.push(clean.to_owned());
    }
    chars.push(" ".to_owned());
    chars
}

/// Read an external UTF-8 (with optional BOM) character dictionary file for CTC decoding.
pub fn load_charset_from_file(path: &Path) -> Result<Vec<String>> {
    let raw = fs::read_to_string(path)?;
    let stripped = raw.strip_prefix('\u{FEFF}').unwrap_or(&raw);
    Ok(load_charset_from_lines(stripped.lines()))
}

fn is_probability_distribution(logits: &[f32], time_steps: usize, num_classes: usize) -> bool {
    if time_steps == 0 || num_classes == 0 || logits.len() < time_steps * num_classes {
        return false;
    }
    let sample_steps = time_steps.min(8);
    for t in 0..sample_steps {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let mut sum = 0.0_f32;
        for &v in row {
            if !v.is_finite() || v < -1e-3 {
                return false;
            }
            sum += v;
        }
        if (sum - 1.0).abs() > 1e-2 {
            return false;
        }
    }
    true
}

/// Greedy CTC decoder collapsing consecutive duplicate classes and skipping blank index `0`.
///
/// Accepts either softmax probabilities or raw logits of shape `[batch, time_steps, num_classes]`.
pub fn ctc_greedy_decode(
    logits: &[f32],
    time_steps: usize,
    num_classes: usize,
    chars: &[String],
) -> Result<Vec<OcrRecLine>> {
    if time_steps == 0 || num_classes == 0 {
        return Ok(Vec::new());
    }
    let step_stride = time_steps.saturating_mul(num_classes);
    if step_stride == 0 || !logits.len().is_multiple_of(step_stride) {
        return Err(PdfToCsvError::Ocr(format!(
            "CTC output buffer len {} is not divisible by T*C ({time_steps}*{num_classes})",
            logits.len()
        )));
    }
    let batch_size = logits.len() / step_stride;
    if batch_size == 0 {
        return Ok(Vec::new());
    }

    let first_item = &logits[..step_stride];
    let already_probs = is_probability_distribution(first_item, time_steps, num_classes);

    let mut results = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let item = &logits[b * step_stride..(b + 1) * step_stride];
        let mut prev_cls: Option<usize> = None;
        let mut text = String::new();
        let mut prob_sum = 0.0_f64;
        let mut prob_cnt = 0usize;

        for t in 0..time_steps {
            let row = &item[t * num_classes..(t + 1) * num_classes];
            let mut best_cls = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &val) in row.iter().enumerate() {
                if val.is_finite() && val > best_val {
                    best_val = val;
                    best_cls = c;
                }
            }
            if !best_val.is_finite() {
                prev_cls = None;
                continue;
            }

            let is_dup = prev_cls == Some(best_cls);
            prev_cls = Some(best_cls);
            if best_cls == 0 || is_dup {
                continue;
            }

            let prob = if already_probs {
                best_val.clamp(0.0, 1.0)
            } else {
                let mut denom = 0.0_f64;
                for &val in row {
                    if val.is_finite() {
                        denom += f64::from(val - best_val).exp();
                    }
                }
                if denom > 0.0 {
                    (1.0 / denom) as f32
                } else {
                    0.0
                }
            };

            if let Some(ch) = chars.get(best_cls) {
                text.push_str(ch);
                prob_sum += f64::from(prob);
                prob_cnt += 1;
            }
        }

        let confidence = if prob_cnt > 0 {
            (prob_sum / prob_cnt as f64) as f32
        } else {
            0.0
        };
        results.push(OcrRecLine { text, confidence });
    }

    Ok(results)
}

fn resized_crop_bgr_bytes(
    rgb: &RgbImage,
    pad_mode: RecPadMode,
    img_h: usize,
    target_w: usize,
) -> (RgbImage, usize) {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 || img_h == 0 || target_w == 0 {
        return (RgbImage::new(0, 0), 0);
    }
    let ratio = w as f32 / h as f32;
    let (resized_w, filter) = match pad_mode {
        RecPadMode::Zero => (
            ((img_h as f32 * ratio).ceil() as usize).clamp(1, target_w),
            ResizeFilter::Linear,
        ),
        RecPadMode::White => {
            let new_w = ((w as f32 * (img_h as f32 / h as f32)).round() as usize)
                .clamp(16, MAX_WHITE_REC_WIDTH)
                .min(target_w);
            let interp = if h > img_h as u32 {
                ResizeFilter::Area
            } else {
                ResizeFilter::Cubic
            };
            (new_w, interp)
        }
    };
    let resized = resize_rgb(rgb, resized_w as u32, img_h as u32, filter);
    (resized, resized_w)
}

fn write_resized_crop_to_bgr_plane(
    resized: &RgbImage,
    resized_w: usize,
    img_h: usize,
    target_w: usize,
    dst_slice: &mut [f32],
) {
    if resized_w == 0 || img_h == 0 || target_w == 0 {
        return;
    }
    let plane = img_h * target_w;
    let (plane_b, rest) = dst_slice.split_at_mut(plane);
    let (plane_g, plane_r) = rest.split_at_mut(plane);
    let raw = resized.as_raw();
    let inv_half = 1.0_f32 / 127.5_f32;
    let copy_w = resized_w.min(target_w);

    for row in 0..img_h {
        let src_row = &raw[row * resized_w * 3..row * resized_w * 3 + copy_w * 3];
        let dst_row = row * target_w;
        for (col, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            let dst = dst_row + col;
            plane_b[dst] = (f32::from(px[2]) - 127.5_f32) * inv_half;
            plane_g[dst] = (f32::from(px[1]) - 127.5_f32) * inv_half;
            plane_r[dst] = (f32::from(px[0]) - 127.5_f32) * inv_half;
        }
    }
}

/// Preprocess a batch of cropped RGB text lines into `[B, 3, img_h, target_w]` BGR NCHW float32.
///
/// - [`RecPadMode::Zero`] fills right padding with `0.0` (standard RapidOCR PP-OCRv6/v5/v4).
/// - [`RecPadMode::White`] adds a `4px` right margin, aligns width to a multiple of `16`, and
///   fills right padding with `1.0` (`(255 / 255 - 0.5) / 0.5`).
pub fn preprocess_rec_batch(
    crops: &[&RgbImage],
    pad_mode: RecPadMode,
    img_h: usize,
    img_w: usize,
) -> (Vec<f32>, usize) {
    if crops.is_empty() || img_h == 0 {
        return (Vec::new(), img_w);
    }

    let target_w = match pad_mode {
        RecPadMode::Zero => {
            let mut max_wh_ratio = img_w.max(1) as f32 / img_h as f32;
            for crop in crops {
                let (w, h) = crop.dimensions();
                if w > 0 && h > 0 {
                    max_wh_ratio = max_wh_ratio.max(w as f32 / h as f32);
                }
            }
            ((img_h as f32 * max_wh_ratio) as usize).max(1)
        }
        RecPadMode::White => {
            let mut max_pad_w = 16usize;
            for crop in crops {
                let (w, h) = crop.dimensions();
                if w > 0 && h > 0 {
                    let new_w = ((w as f32 * (img_h as f32 / h as f32)).round() as usize)
                        .clamp(16, MAX_WHITE_REC_WIDTH);
                    let padded_w = new_w + WHITE_RIGHT_MARGIN_PX;
                    let pad_w = padded_w.div_ceil(16) * 16;
                    max_pad_w = max_pad_w.max(pad_w.max(16));
                }
            }
            max_pad_w
        }
    };

    let fill_val = match pad_mode {
        RecPadMode::Zero => 0.0_f32,
        RecPadMode::White => 1.0_f32,
    };
    let item_elems = 3 * img_h * target_w;
    let mut batch = vec![fill_val; crops.len() * item_elems];

    if crops.len() >= PARALLEL_CROP_THRESHOLD {
        batch
            .par_chunks_mut(item_elems)
            .enumerate()
            .for_each(|(idx, dst)| {
                let (resized, rw) = resized_crop_bgr_bytes(crops[idx], pad_mode, img_h, target_w);
                write_resized_crop_to_bgr_plane(&resized, rw, img_h, target_w, dst);
            });
    } else {
        for (idx, dst) in batch.chunks_mut(item_elems).enumerate() {
            let (resized, rw) = resized_crop_bgr_bytes(crops[idx], pad_mode, img_h, target_w);
            write_resized_crop_to_bgr_plane(&resized, rw, img_h, target_w, dst);
        }
    }

    (batch, target_w)
}

/// Resolve the default `(channels, height, width)` recognition input shape for a language configuration.
pub fn default_rec_img_shape(
    explicit: Option<(usize, usize, usize)>,
    lang_rec: &str,
) -> (usize, usize, usize) {
    if let Some(shape) = explicit {
        shape
    } else if lang_rec.eq_ignore_ascii_case("TH") {
        THAI_REC_SHAPE
    } else {
        DEFAULT_REC_SHAPE
    }
}

struct PreparedCrop<'a> {
    orig_idx: usize,
    aspect_ratio: f32,
    pad_w: usize,
    source: &'a RgbImage,
    white_resized: Option<(RgbImage, usize)>,
}

fn build_rec_batch_buffer(
    batch_slice: &[PreparedCrop<'_>],
    rec_shape: (usize, usize, usize),
    pad_mode: RecPadMode,
) -> (Vec<f32>, usize) {
    let (_, img_h, img_w) = rec_shape;
    let min_wh_ratio = img_w.max(1) as f32 / img_h.max(1) as f32;
    let fill_val = match pad_mode {
        RecPadMode::Zero => 0.0_f32,
        RecPadMode::White => 1.0_f32,
    };
    let cur_len = batch_slice.len();
    let target_w = match pad_mode {
        RecPadMode::Zero => {
            let max_r = batch_slice
                .iter()
                .map(|p| p.aspect_ratio)
                .fold(min_wh_ratio, f32::max);
            ((img_h as f32 * max_r) as usize).max(1)
        }
        RecPadMode::White => batch_slice.iter().map(|p| p.pad_w).max().unwrap_or(16),
    };

    let item_elems = 3 * img_h * target_w;
    let mut batch_buf = vec![fill_val; cur_len * item_elems];
    for (b_idx, prep) in batch_slice.iter().enumerate() {
        let dst = &mut batch_buf[b_idx * item_elems..(b_idx + 1) * item_elems];
        if let Some((ref resized, rw)) = prep.white_resized {
            write_resized_crop_to_bgr_plane(resized, rw, img_h, target_w, dst);
        } else {
            let rw = prep.pad_w.min(target_w);
            let resized = resize_rgb(prep.source, rw as u32, img_h as u32, ResizeFilter::Linear);
            write_resized_crop_to_bgr_plane(&resized, rw, img_h, target_w, dst);
        }
    }
    (batch_buf, target_w)
}

/// CTC text-line recognizer backed by a bounded `ort` session pool.
pub struct TextRecognizer {
    model_path: PathBuf,
    keys_path: Option<PathBuf>,
    lang_rec: String,
    bidi_lang_code: String,
    apply_visual_rtl_bidi: bool,
    rec_pad_mode: RecPadMode,
    rec_shape: (usize, usize, usize),
    chars: Vec<String>,
    pool: SessionPool,
}

impl std::fmt::Debug for TextRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextRecognizer")
            .field("model_path", &self.model_path)
            .field("lang_rec", &self.lang_rec)
            .field("rec_pad_mode", &self.rec_pad_mode)
            .field("charset_len", &self.chars.len())
            .field("pool_capacity", &self.pool.max_sessions())
            .field("created_sessions", &self.pool.created_sessions())
            .finish()
    }
}

impl TextRecognizer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_path: impl AsRef<Path>,
        keys_path: Option<&Path>,
        lang_rec: &str,
        bidi_lang_code: &str,
        rec_pad_mode: RecPadMode,
        rec_img_shape: Option<(usize, usize, usize)>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
    ) -> Result<Self> {
        Self::new_with_workers(
            model_path,
            keys_path,
            lang_rec,
            bidi_lang_code,
            rec_pad_mode,
            rec_img_shape,
            accelerator,
            strict_device,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_workers(
        model_path: impl AsRef<Path>,
        keys_path: Option<&Path>,
        lang_rec: &str,
        bidi_lang_code: &str,
        rec_pad_mode: RecPadMode,
        rec_img_shape: Option<(usize, usize, usize)>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
        workers: Option<usize>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
    ) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let acc = accelerator.cloned().unwrap_or_else(cpu_accelerator_default);
        let avail_cpus = detect_available_cpus();
        let (pool_size, eff_intra) = resolve_pool_thread_budget(
            &acc,
            workers,
            intra_threads,
            avail_cpus,
            Some(MAX_REC_ORT_THREADS),
        );
        let sess_cfg = SessionConfig {
            accelerator: acc,
            strict_device,
            intra_threads: eff_intra,
            enable_cpu_mem_arena: false,
            lang_dir: lang_dir.map(Path::to_path_buf),
        };
        let pool = SessionPool::new(model_path.clone(), sess_cfg, pool_size)?;

        let chars = if let Some(kp) = keys_path {
            load_charset_from_file(kp)?
        } else if let Some(meta_chars) = pool.character_metadata() {
            load_charset_from_lines(meta_chars.lines())
        } else {
            return Err(PdfToCsvError::Ocr(format!(
                "ONNX recognition model {} lacks embedded 'character' metadata and no keys_path dictionary was provided.",
                model_path.display()
            )));
        };

        let apply_visual_rtl_bidi =
            rec_pad_mode != RecPadMode::White && lang_rec.eq_ignore_ascii_case("ARABIC");

        Ok(Self {
            model_path,
            keys_path: keys_path.map(Path::to_path_buf),
            lang_rec: lang_rec.to_owned(),
            bidi_lang_code: bidi_lang_code.to_owned(),
            apply_visual_rtl_bidi,
            rec_pad_mode,
            rec_shape: default_rec_img_shape(rec_img_shape, lang_rec),
            chars,
            pool,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn keys_path(&self) -> Option<&Path> {
        self.keys_path.as_deref()
    }

    pub fn charset_len(&self) -> usize {
        self.chars.len()
    }

    pub fn rec_pad_mode(&self) -> RecPadMode {
        self.rec_pad_mode
    }

    pub fn lang_rec(&self) -> &str {
        &self.lang_rec
    }

    pub fn pool_capacity(&self) -> usize {
        self.pool.max_sessions()
    }

    pub fn intra_threads(&self) -> usize {
        self.pool.intra_threads()
    }

    pub fn created_sessions(&self) -> usize {
        self.pool.created_sessions()
    }

    fn prepare_one<'a>(&self, orig_idx: usize, crop: &'a RgbImage) -> Option<PreparedCrop<'a>> {
        let (w, h) = crop.dimensions();
        if w == 0 || h == 0 {
            return None;
        }
        let img_h = self.rec_shape.1;
        let ratio = w as f32 / h as f32;
        match self.rec_pad_mode {
            RecPadMode::Zero => {
                let ceil_w = ((img_h as f32 * ratio).ceil() as usize).max(1);
                Some(PreparedCrop {
                    orig_idx,
                    aspect_ratio: ratio,
                    pad_w: ceil_w,
                    source: crop,
                    white_resized: None,
                })
            }
            RecPadMode::White => {
                let new_w = ((w as f32 * (img_h as f32 / h as f32)).round() as usize)
                    .clamp(16, MAX_WHITE_REC_WIDTH);
                let interp = if h > img_h as u32 {
                    ResizeFilter::Area
                } else {
                    ResizeFilter::Cubic
                };
                let resized = resize_rgb(crop, new_w as u32, img_h as u32, interp);
                let padded_w = new_w + WHITE_RIGHT_MARGIN_PX;
                let pad_w = (padded_w.div_ceil(16) * 16).max(16);
                Some(PreparedCrop {
                    orig_idx,
                    aspect_ratio: ratio,
                    pad_w,
                    source: crop,
                    white_resized: Some((resized, new_w)),
                })
            }
        }
    }

    /// Recognize cropped RGB text lines while preserving input slice order deterministically.
    pub fn recognize_crops(&self, crops: &[RgbImage]) -> Result<Vec<OcrRecLine>> {
        self.recognize_crops_with_options(crops, false)
    }

    /// Recognize cropped RGB text lines, optionally isolating extreme aspect-ratio jumps for `Zero` padding.
    pub fn recognize_crops_with_options(
        &self,
        crops: &[RgbImage],
        split_wh_ratio: bool,
    ) -> Result<Vec<OcrRecLine>> {
        self.recognize_crops_with_cancel(crops, split_wh_ratio, None)
    }

    /// Recognize cropped RGB text lines, checking `cancel_check` before each recognition batch.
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

        let mut prepared: Vec<PreparedCrop<'_>> = if crops.len() >= PARALLEL_CROP_THRESHOLD {
            crops
                .par_iter()
                .enumerate()
                .filter_map(|(idx, crop)| self.prepare_one(idx, crop))
                .collect()
        } else {
            crops
                .iter()
                .enumerate()
                .filter_map(|(idx, crop)| self.prepare_one(idx, crop))
                .collect()
        };

        let mut results = vec![
            OcrRecLine {
                text: String::new(),
                confidence: 0.0,
            };
            crops.len()
        ];
        if prepared.is_empty() {
            return Ok(results);
        }

        match self.rec_pad_mode {
            RecPadMode::Zero => prepared.sort_by(|a, b| {
                a.aspect_ratio
                    .total_cmp(&b.aspect_ratio)
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            }),
            RecPadMode::White => prepared.sort_by(|a, b| {
                a.pad_w
                    .cmp(&b.pad_w)
                    .then_with(|| a.orig_idx.cmp(&b.orig_idx))
            }),
        }

        let batches = self.partition_batches(&prepared, split_wh_ratio);
        let (_, img_h, _) = self.rec_shape;

        for batch_slice in batches {
            check_cancelled(cancel_check)?;
            let cur_len = batch_slice.len();
            let (batch_buf, target_w) =
                build_rec_batch_buffer(batch_slice, self.rec_shape, self.rec_pad_mode);

            let decoded = self.pool.run_f32_first_with(
                "x",
                &[cur_len, 3, img_h, target_w],
                &batch_buf,
                "text_rec",
                |out_shape, out_data| {
                    let (time_steps, num_classes) = match out_shape {
                        [b, t, c] if *b >= 1 && *t > 0 && *c > 0 => (*t as usize, *c as usize),
                        _ => {
                            return Err(PdfToCsvError::Runtime(format!(
                                "unexpected text_rec output tensor shape {out_shape:?}"
                            )));
                        }
                    };
                    ctc_greedy_decode(out_data, time_steps, num_classes, &self.chars)
                },
            )?;

            for (prep, mut line) in batch_slice.iter().zip(decoded) {
                if self.rec_pad_mode == RecPadMode::White {
                    line.text = line.text.trim().to_owned();
                } else if self.apply_visual_rtl_bidi {
                    line.text = reorder_rtl_visual_to_logical(&line.text, &self.bidi_lang_code);
                }
                results[prep.orig_idx] = line;
            }
        }

        Ok(results)
    }

    fn partition_batches<'a>(
        &self,
        sorted: &'a [PreparedCrop<'a>],
        split_wh_ratio: bool,
    ) -> Vec<&'a [PreparedCrop<'a>]> {
        let mut batches = Vec::new();
        if sorted.is_empty() {
            return batches;
        }
        let mut start = 0usize;
        for i in 1..sorted.len() {
            let cur_count = i - start;
            let split = match self.rec_pad_mode {
                RecPadMode::Zero => {
                    cur_count >= DEFAULT_REC_BATCH_NUM
                        || (split_wh_ratio
                            && sorted[i].aspect_ratio
                                > sorted[start].aspect_ratio * MAX_WH_RATIO_JUMP)
                }
                RecPadMode::White => {
                    cur_count >= WHITE_REC_BATCH_SIZE
                        || (sorted[i].pad_w as f32)
                            > (sorted[start].pad_w as f32) * WHITE_REC_MAX_WIDTH_RATIO
                }
            };
            if split {
                batches.push(&sorted[start..i]);
                start = i;
            }
        }
        batches.push(&sorted[start..]);
        batches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn zero_pad_batch_width_preserves_right_edge_without_clipping() {
        // 160x39 => ceil(48 * 160 / 39) = 197, while floor(48 * 160 / 39) = 196.
        let mut crop = RgbImage::from_pixel(160, 39, Rgb([255, 255, 255]));
        for y in 0..39 {
            crop.put_pixel(159, y, Rgb([0, 0, 0]));
        }
        let ratio = 160.0_f32 / 39.0_f32;
        let prep = PreparedCrop {
            orig_idx: 0,
            aspect_ratio: ratio,
            pad_w: ((48.0_f32 * ratio).ceil() as usize).max(1),
            source: &crop,
            white_resized: None,
        };
        assert_eq!(prep.pad_w, 197);

        let (batch, target_w) =
            build_rec_batch_buffer(&[prep], DEFAULT_REC_SHAPE, RecPadMode::Zero);
        assert_eq!(target_w, 196);
        assert_eq!(batch.len(), 3 * 48 * 196);
        // Rightmost column in plane_b row 0 must carry the dark border (< 0.5 normalized), not white (1.0).
        let right_edge_val = batch[target_w - 1];
        assert!(
            right_edge_val < 0.2,
            "rightmost crop pixel should stay inside target_w, got {right_edge_val}"
        );
    }
}
