use std::path::{Path, PathBuf};

use image::RgbImage;
use rayon::prelude::*;

use crate::cv_ops::{ResizeFilter, resize_rgb, rotate_rgb_180};
use crate::error::{CancelCheck, PdfToCsvError, Result, check_cancelled};
use crate::hardware::{ResolvedAccelerator, detect_available_cpus};
use crate::ort_session::{
    SessionConfig, SessionPool, cpu_accelerator_default, resolve_pool_thread_budget,
};

const PARALLEL_CROP_THRESHOLD: usize = 8;

/// Configuration for the RapidOCR PP-OCRv4/v5 0°/180° text-line orientation classifier.
#[derive(Debug, Clone)]
pub struct ClsConfig {
    pub shape: (usize, usize, usize),
    pub batch_size: usize,
    pub thresh: f32,
    pub labels: [String; 2],
}

impl Default for ClsConfig {
    fn default() -> Self {
        Self {
            shape: (3, 48, 192),
            batch_size: 6,
            thresh: 0.9,
            labels: ["0".to_owned(), "180".to_owned()],
        }
    }
}

/// Predicted orientation for a single cropped text line.
#[derive(Debug, Clone, PartialEq)]
pub struct ClsPrediction {
    pub label: String,
    pub rotated_180: bool,
    pub score: f32,
}

/// Preprocess a cropped RGB text line into normalized `[3, img_h, img_w]` BGR planar tensor.
pub fn preprocess_cls_crop(rgb: &RgbImage, img_h: usize, img_w: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 3 * img_h * img_w];
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 || img_h == 0 || img_w == 0 {
        return out;
    }

    let ratio = w as f32 / h as f32;
    let resized_w = ((img_h as f32 * ratio).ceil() as usize).clamp(1, img_w);
    let resized = resize_rgb(rgb, resized_w as u32, img_h as u32, ResizeFilter::Linear);

    let plane = img_h * img_w;
    let (plane_b, rest) = out.split_at_mut(plane);
    let (plane_g, plane_r) = rest.split_at_mut(plane);
    let raw = resized.as_raw();
    let inv_half = 1.0_f32 / 127.5_f32;

    for row in 0..img_h {
        let src_row = &raw[row * resized_w * 3..(row + 1) * resized_w * 3];
        let dst_row = row * img_w;
        for (col, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            let dst = dst_row + col;
            plane_b[dst] = f32::from(px[2]) * inv_half - 1.0;
            plane_g[dst] = f32::from(px[1]) * inv_half - 1.0;
            plane_r[dst] = f32::from(px[0]) * inv_half - 1.0;
        }
    }

    out
}

/// Decode `[batch_size, num_classes]` CLS outputs into [`ClsPrediction`]s.
pub fn postprocess_cls_logits(
    logits: &[f32],
    batch_size: usize,
    num_classes: usize,
    cfg: &ClsConfig,
) -> Result<Vec<ClsPrediction>> {
    if num_classes < 2 || logits.len() < batch_size.saturating_mul(num_classes) {
        return Err(PdfToCsvError::Ocr(format!(
            "unexpected CLS output size {} for batch {batch_size} x classes {num_classes}",
            logits.len()
        )));
    }
    let mut preds = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let row = &logits[b * num_classes..(b + 1) * num_classes];
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (idx, &val) in row.iter().enumerate() {
            if val.is_finite() && val > best_score {
                best_score = val;
                best_idx = idx;
            }
        }
        if !best_score.is_finite() {
            best_score = 0.0;
        }
        let label = cfg
            .labels
            .get(best_idx)
            .cloned()
            .unwrap_or_else(|| best_idx.to_string());
        let rotated_180 = label.contains("180") && best_score > cfg.thresh;
        preds.push(ClsPrediction {
            label,
            rotated_180,
            score: best_score,
        });
    }
    Ok(preds)
}

/// Text-line 0°/180° orientation classifier backed by a bounded `ort` session pool.
pub struct TextLineClassifier {
    model_path: PathBuf,
    cfg: ClsConfig,
    pool: SessionPool,
}

impl std::fmt::Debug for TextLineClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextLineClassifier")
            .field("model_path", &self.model_path)
            .field("pool_capacity", &self.pool.max_sessions())
            .finish()
    }
}

impl TextLineClassifier {
    pub fn new(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
    ) -> Result<Self> {
        Self::new_with_workers(
            model_path,
            accelerator,
            strict_device,
            None,
            None,
            None,
            ClsConfig::default(),
        )
    }

    pub fn new_with_workers(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
        workers: Option<usize>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
        cfg: ClsConfig,
    ) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let acc = accelerator.cloned().unwrap_or_else(cpu_accelerator_default);
        let avail_cpus = detect_available_cpus();
        let (pool_size, eff_intra) =
            resolve_pool_thread_budget(&acc, workers, intra_threads, avail_cpus, Some(4));
        let sess_cfg = SessionConfig {
            accelerator: acc,
            strict_device,
            intra_threads: eff_intra,
            enable_cpu_mem_arena: false,
            lang_dir: lang_dir.map(Path::to_path_buf),
        };
        let pool = SessionPool::new(model_path.clone(), sess_cfg, pool_size)?;
        Ok(Self {
            model_path,
            cfg,
            pool,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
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

    /// Classify crop orientations and rotate crops predicted at 180° upright.
    pub fn classify_and_orient(
        &self,
        crops: &[RgbImage],
    ) -> Result<(Vec<RgbImage>, Vec<ClsPrediction>)> {
        self.classify_and_orient_with_cancel(crops, None)
    }

    /// Variant of [`Self::classify_and_orient`] checking `cancel_check` before each CLS batch.
    pub fn classify_and_orient_with_cancel(
        &self,
        crops: &[RgbImage],
        cancel_check: Option<CancelCheck<'_>>,
    ) -> Result<(Vec<RgbImage>, Vec<ClsPrediction>)> {
        if crops.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        check_cancelled(cancel_check)?;

        let (_, img_h, img_w) = self.cfg.shape;
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by(|&a, &b| {
            let ra = crops[a].width() as f32 / crops[a].height().max(1) as f32;
            let rb = crops[b].width() as f32 / crops[b].height().max(1) as f32;
            ra.total_cmp(&rb)
        });

        let prepared: Vec<Vec<f32>> = if crops.len() >= PARALLEL_CROP_THRESHOLD {
            order
                .par_iter()
                .map(|&idx| preprocess_cls_crop(&crops[idx], img_h, img_w))
                .collect()
        } else {
            order
                .iter()
                .map(|&idx| preprocess_cls_crop(&crops[idx], img_h, img_w))
                .collect()
        };

        let mut oriented = crops.to_vec();
        let mut out_preds = vec![
            ClsPrediction {
                label: "0".to_owned(),
                rotated_180: false,
                score: 0.0,
            };
            crops.len()
        ];

        let batch_size = self.cfg.batch_size.max(1);
        let plane_elems = 3 * img_h * img_w;
        for start in (0..order.len()).step_by(batch_size) {
            check_cancelled(cancel_check)?;
            let end = (start + batch_size).min(order.len());
            let cur_len = end - start;
            let mut batch_buf = Vec::with_capacity(cur_len * plane_elems);
            for item in &prepared[start..end] {
                batch_buf.extend_from_slice(item);
            }

            let preds = self.pool.run_f32_first_with(
                "x",
                &[cur_len, 3, img_h, img_w],
                &batch_buf,
                "text_cls",
                |shape, data| {
                    let num_classes = parse_cls_output_shape(shape, cur_len)?;
                    postprocess_cls_logits(data, cur_len, num_classes, &self.cfg)
                },
            )?;

            for (offset, pred) in preds.into_iter().enumerate() {
                let orig_idx = order[start + offset];
                if pred.rotated_180 {
                    oriented[orig_idx] = rotate_rgb_180(&crops[orig_idx]);
                }
                out_preds[orig_idx] = pred;
            }
        }

        Ok((oriented, out_preds))
    }
}

fn parse_cls_output_shape(shape: &[i64], expected_batch: usize) -> Result<usize> {
    match shape {
        [b, c] if *b >= 1 && (*b as usize) == expected_batch && *c >= 2 => Ok(*c as usize),
        _ => Err(PdfToCsvError::Runtime(format!(
            "unexpected text_cls output shape {shape:?} for batch {expected_batch}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cls_output_shape_rejects_unexpected_rank_and_batch() {
        assert_eq!(parse_cls_output_shape(&[1, 2], 1).unwrap(), 2);
        assert_eq!(parse_cls_output_shape(&[6, 2], 6).unwrap(), 2);
        assert!(matches!(
            parse_cls_output_shape(&[2], 1).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
        assert!(matches!(
            parse_cls_output_shape(&[1, 2, 1], 1).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
        assert!(matches!(
            parse_cls_output_shape(&[1, 1], 1).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
        assert!(matches!(
            parse_cls_output_shape(&[2, 2], 1).unwrap_err(),
            PdfToCsvError::Runtime(_)
        ));
    }
}
