use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use cavalier_contours::polyline::{PlineCreation, PlineSource, PlineSourceMut, Polyline};
use image::{GrayImage, Luma, RgbImage};

use crate::cv_ops::{
    ContourBorder, KernelShape, ResizeFilter, RotatedRect, arc_length, contour_area, dilate,
    find_contours, min_area_rect, resize_rgb,
};
use crate::error::{PdfToCsvError, Result};
use crate::hardware::{ResolvedAccelerator, detect_available_cpus};
use crate::ort_session::{
    SessionConfig, SessionPool, cpu_accelerator_default, resolve_pool_thread_budget,
};

const BOX_SORT_Y_THRESHOLD: f32 = 10.0;
const DEFAULT_MAX_SIDE_LEN: u32 = 2560;
const MIN_BOX_EDGE_PX: f32 = 3.0;
const MAX_DET_PIXELS: usize = 64_000_000;

/// Single detected text quadrilateral `[TL, TR, BR, BL]` in page/image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OcrDetQuad {
    pub points: [(f32, f32); 4],
    pub score: f32,
}

impl OcrDetQuad {
    /// Axis-aligned bounding box `(x1, y1, x2, y2)` enclosing this quadrilateral.
    pub fn bounding_box(&self) -> (f32, f32, f32, f32) {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(x, y) in &self.points {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        (min_x, min_y, max_x, max_y)
    }
}

/// DBNet side-length scaling policy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum LimitType {
    #[default]
    Min,
    Max,
}

/// DBNet polygon confidence scoring strategy.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ScoreMode {
    #[default]
    Fast,
    Slow,
}

/// Preprocessing and DBNet postprocessing configuration matching RapidOCR v3 defaults.
#[derive(Debug, Clone)]
pub struct DetConfig {
    pub thresh: f32,
    pub box_thresh: f32,
    pub max_candidates: usize,
    pub unclip_ratio: f32,
    pub use_dilation: bool,
    pub score_mode: ScoreMode,
    pub limit_side_len: u32,
    pub limit_type: LimitType,
    pub use_preprocess_img: bool,
    pub min_side_len: u32,
    pub max_side_len: u32,
    pub use_vertical_padding: bool,
    pub min_height: f32,
    pub width_height_ratio: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_size: f32,
}

impl Default for DetConfig {
    fn default() -> Self {
        Self {
            thresh: 0.3,
            box_thresh: 0.5,
            max_candidates: 5000,
            unclip_ratio: 1.6,
            use_dilation: true,
            score_mode: ScoreMode::Fast,
            limit_side_len: 736,
            limit_type: LimitType::Min,
            use_preprocess_img: true,
            min_side_len: 30,
            max_side_len: DEFAULT_MAX_SIDE_LEN,
            use_vertical_padding: true,
            min_height: 30.0,
            width_height_ratio: 8.0,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            min_size: 3.0,
        }
    }
}

/// Order 4 rectangle vertices consistently into `[TL, TR, BR, BL]` clockwise order.
pub fn order_points_clockwise(mut pts: [(f32, f32); 4]) -> [(f32, f32); 4] {
    pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let (tl, bl) = if pts[1].1 > pts[0].1 {
        (pts[0], pts[1])
    } else {
        (pts[1], pts[0])
    };
    let (tr, br) = if pts[3].1 > pts[2].1 {
        (pts[2], pts[3])
    } else {
        (pts[3], pts[2])
    };
    [tl, tr, br, bl]
}

fn rotated_rect_points(rect: RotatedRect) -> [(f32, f32); 4] {
    let rad = f64::from(rect.angle_deg).to_radians();
    let (sin_a, cos_a) = rad.sin_cos();
    let hw = 0.5 * f64::from(rect.width);
    let hh = 0.5 * f64::from(rect.height);
    let ux = cos_a * hw;
    let uy = sin_a * hw;
    let vx = -sin_a * hh;
    let vy = cos_a * hh;
    let cx = f64::from(rect.cx);
    let cy = f64::from(rect.cy);
    [
        ((cx - ux - vx) as f32, (cy - uy - vy) as f32),
        ((cx + ux - vx) as f32, (cy + uy - vy) as f32),
        ((cx + ux + vx) as f32, (cy + uy + vy) as f32),
        ((cx - ux + vx) as f32, (cy - uy + vy) as f32),
    ]
}

/// Fit the minimum-area enclosing rectangle to `points` and return `(ordered_quad, min_side)`.
pub fn get_mini_boxes(points: &[(f32, f32)]) -> Option<([(f32, f32); 4], f32)> {
    let rect = min_area_rect(points)?;
    let sside = rect.width.min(rect.height);
    let raw = rotated_rect_points(rect);
    Some((order_points_clockwise(raw), sside))
}

/// Expand a closed DBNet polygon outward by `area * unclip_ratio / perimeter` using `cavalier_contours`.
pub fn unclip_polygon(points: &[(f32, f32)], unclip_ratio: f32) -> Vec<(f32, f32)> {
    if points.len() < 3 || !unclip_ratio.is_finite() || unclip_ratio <= 0.0 {
        return points.to_vec();
    }
    let area = contour_area(points);
    let perimeter = arc_length(points, true);
    if area <= 1e-6 || perimeter <= 1e-6 {
        return points.to_vec();
    }
    let distance = area * f64::from(unclip_ratio) / perimeter;
    if !distance.is_finite() || distance <= 0.0 {
        return points.to_vec();
    }

    let mut pline = Polyline::<f64>::with_capacity(points.len(), true);
    for &(x, y) in points {
        if x.is_finite() && y.is_finite() {
            // Match pyclipper.AddPath integer path truncation on DBNet contours before round join offset.
            pline.add(f64::from(x).trunc(), f64::from(y).trunc(), 0.0);
        }
    }
    if let Some(cleaned) = pline.remove_repeat_pos(1e-5) {
        pline = cleaned;
    }
    if pline.vertex_count() < 3 {
        return points.to_vec();
    }
    // cavalier_contours offsets to the left of segment tangents when offset > 0:
    // on CCW polylines (area() > 0), negative offset always expands outward.
    if pline.area() < 0.0 {
        pline.invert_direction_mut();
    }
    let expanded_list = pline.parallel_offset(-distance);
    let Some(best) = expanded_list
        .into_iter()
        .max_by(|a, b| a.area().abs().total_cmp(&b.area().abs()))
    else {
        return points.to_vec();
    };
    let approx = best.arcs_to_approx_lines(0.25).unwrap_or(best);
    // Eliminate 1e-13 floating-point drift from offset tangents so exact .5 boundaries match pyclipper Round().
    let snap_round =
        |val: f64| -> f32 { (((val * 1_000_000.0).round() / 1_000_000.0).round()) as f32 };
    let out: Vec<(f32, f32)> = approx
        .iter_vertexes()
        .map(|v| (snap_round(v.x), snap_round(v.y)))
        .collect();
    if out.len() >= 3 { out } else { points.to_vec() }
}

fn clip_segment_to_bounds(
    (ax, ay): (f64, f64),
    (bx, by): (f64, f64),
    (min_x, min_y, max_x, max_y): (f64, f64, f64, f64),
) -> Option<(i64, i64, i64, i64)> {
    let dx = bx - ax;
    let dy = by - ay;
    // Direct clamping on axis-aligned segments avoids catastrophic cancellation in `t`
    // when finite `f32` coordinates exceed 2^53 (e.g. `-1e38 .. 1e38`).
    if dy == 0.0 {
        if ay < min_y || ay > max_y {
            return None;
        }
        let lo = ax.min(bx);
        let hi = ax.max(bx);
        if hi < min_x || lo > max_x {
            return None;
        }
        let y = ay.round().clamp(min_y, max_y) as i64;
        let x0 = ax.clamp(min_x, max_x).round().clamp(min_x, max_x) as i64;
        let x1 = bx.clamp(min_x, max_x).round().clamp(min_x, max_x) as i64;
        return Some((x0, y, x1, y));
    }
    if dx == 0.0 {
        if ax < min_x || ax > max_x {
            return None;
        }
        let lo = ay.min(by);
        let hi = ay.max(by);
        if hi < min_y || lo > max_y {
            return None;
        }
        let x = ax.round().clamp(min_x, max_x) as i64;
        let y0 = ay.clamp(min_y, max_y).round().clamp(min_y, max_y) as i64;
        let y1 = by.clamp(min_y, max_y).round().clamp(min_y, max_y) as i64;
        return Some((x, y0, x, y1));
    }
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let checks = [
        (-dx, ax - min_x),
        (dx, max_x - ax),
        (-dy, ay - min_y),
        (dy, max_y - ay),
    ];
    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    let x0 = (ax + t0 * dx).round().clamp(min_x, max_x) as i64;
    let y0 = (ay + t0 * dy).round().clamp(min_y, max_y) as i64;
    let x1 = (ax + t1 * dx).round().clamp(min_x, max_x) as i64;
    let y1 = (ay + t1 * dy).round().clamp(min_y, max_y) as i64;
    Some((x0, y0, x1, y1))
}

fn draw_line_mask(
    mask: &mut [u8],
    bw: usize,
    bh: usize,
    mut x0: i64,
    mut y0: i64,
    x1: i64,
    y1: i64,
) {
    let bwi = bw as i64;
    let bhi = bh as i64;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1_i64 } else { -1_i64 };
    let sy = if y0 < y1 { 1_i64 } else { -1_i64 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && x0 < bwi && y0 >= 0 && y0 < bhi {
            mask[(y0 as usize) * bw + (x0 as usize)] = 1;
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn polygon_score_mean(pred: &[f32], map_w: usize, map_h: usize, poly: &[(f32, f32)]) -> f32 {
    if map_w == 0
        || map_h == 0
        || poly.len() < 3
        || map_w.checked_mul(map_h).is_none_or(|n| pred.len() < n)
    {
        return 0.0;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in poly {
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() {
        return 0.0;
    }
    let max_w_f = map_w as f64;
    let max_h_f = map_h as f64;
    let raw_x0 = f64::from(min_x).floor();
    let raw_x1 = f64::from(max_x).ceil();
    let raw_y0 = f64::from(min_y).floor();
    let raw_y1 = f64::from(max_y).ceil();
    if raw_x1 < 0.0 || raw_x0 >= max_w_f || raw_y1 < 0.0 || raw_y0 >= max_h_f {
        return 0.0;
    }
    let x0 = raw_x0.clamp(0.0, max_w_f - 1.0) as usize;
    let x1 = raw_x1.clamp(0.0, max_w_f - 1.0) as usize;
    let y0 = raw_y0.clamp(0.0, max_h_f - 1.0) as usize;
    let y1 = raw_y1.clamp(0.0, max_h_f - 1.0) as usize;

    let bw = x1 - x0 + 1;
    let bh = y1 - y0 + 1;
    // Match OpenCV `DBPostProcess.box_score_fast` (`cv2.fillPoly` + `cv2.mean`): truncate polygon
    // vertices relative to `(x0, y0)` into integer coordinates and rasterize both boundary edges
    // (inclusive, clipped to mask bounds) and interior scanlines so bottom/right boundary rows
    // are included in the probability mean without integer overflow on extreme coordinates.
    let x0_f = x0 as f64;
    let y0_f = y0 as f64;
    let mut verts: Vec<(f64, f64)> = Vec::with_capacity(poly.len());
    for &(x, y) in poly {
        if x.is_finite() && y.is_finite() {
            verts.push(((f64::from(x) - x0_f).trunc(), (f64::from(y) - y0_f).trunc()));
        }
    }
    if verts.len() < 3 {
        return 0.0;
    }

    let Some(mask_len) = bw.checked_mul(bh) else {
        return 0.0;
    };
    let mut mask = vec![0u8; mask_len];
    let n = verts.len();
    let bw_f = bw as f64;
    let bh_f = bh as f64;
    for k in 0..n {
        if let Some((cx0, cy0, cx1, cy1)) =
            clip_segment_to_bounds(verts[k], verts[(k + 1) % n], (-1.0, -1.0, bw_f, bh_f))
        {
            draw_line_mask(&mut mask, bw, bh, cx0, cy0, cx1, cy1);
        }
    }

    let mut xs: Vec<f64> = Vec::with_capacity(n);
    for ry in 0..bh {
        let ryf = ry as f64;
        xs.clear();
        for k in 0..n {
            let (ax, ay) = verts[k];
            let (bx, by) = verts[(k + 1) % n];
            if (ay <= ryf && ryf < by) || (by <= ryf && ryf < ay) {
                let ix = ax + (ryf - ay) * (bx - ax) / (by - ay);
                if ix.is_finite() {
                    xs.push(ix);
                }
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        let row_off = ry * bw;
        for [xa, xb] in xs.as_chunks::<2>().0 {
            let raw_start = xa.ceil();
            let raw_end = xb.floor();
            if raw_end < 0.0 || raw_start >= bw_f || raw_end < raw_start {
                continue;
            }
            let span_start = raw_start.max(0.0) as usize;
            let span_end = raw_end.min(bw_f - 1.0) as usize;
            mask[row_off + span_start..=row_off + span_end].fill(1);
        }
    }

    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for ry in 0..bh {
        let mrow = &mask[ry * bw..(ry + 1) * bw];
        let prow = &pred[(y0 + ry) * map_w + x0..(y0 + ry) * map_w + x0 + bw];
        for (&m, &p) in mrow.iter().zip(prow) {
            if m != 0 {
                sum += f64::from(p);
                count += 1;
            }
        }
    }

    if count > 0 {
        (sum / count as f64) as f32
    } else {
        0.0
    }
}

/// Compute mean DBNet probability inside a 4-point quadrilateral (`ScoreMode::Fast`).
pub fn box_score_fast(pred: &[f32], map_w: usize, map_h: usize, box_pts: &[(f32, f32); 4]) -> f32 {
    polygon_score_mean(pred, map_w, map_h, box_pts)
}

fn pad_rgb_vertical(rgb: &RgbImage, pad_top: u32) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let new_h = h + 2 * pad_top;
    let mut out = RgbImage::new(w, new_h);
    let stride = w as usize * 3;
    let src = rgb.as_raw();
    let dst = out.as_mut();
    let start = pad_top as usize * stride;
    dst[start..start + src.len()].copy_from_slice(src);
    out
}

struct DetPreprocessResult {
    nchw: Vec<f32>,
    rw: usize,
    rh: usize,
    wp: u32,
    hp: u32,
    pre_w: u32,
    pre_h: u32,
    pad_top: u32,
    ratio_w: f64,
    ratio_h: f64,
}

fn round_mult_32(val: f64) -> u32 {
    if !val.is_finite() || val <= 0.0 {
        return 32;
    }
    ((val / 32.0).round_ties_even() as u32)
        .saturating_mul(32)
        .max(32)
}

fn validate_det_dimensions(w: u32, h: u32, stage: &str) -> Result<usize> {
    let pixels = (w as usize).checked_mul(h as usize).ok_or_else(|| {
        PdfToCsvError::Image(format!("DBNet {stage} dimensions {w}x{h} overflow usize"))
    })?;
    if pixels == 0 || pixels > MAX_DET_PIXELS || pixels.checked_mul(3).is_none() {
        return Err(PdfToCsvError::Image(format!(
            "DBNet {stage} dimensions {w}x{h} ({pixels} px) exceed maximum supported {MAX_DET_PIXELS} px"
        )));
    }
    Ok(pixels)
}

fn preprocess_det_rgb_internal(
    rgb: &RgbImage,
    cfg: &DetConfig,
    target_size: Option<(u32, u32)>,
    bypass_min_upscale: bool,
) -> Result<DetPreprocessResult> {
    let (w0, h0) = rgb.dimensions();
    if w0 == 0 || h0 == 0 {
        return Err(PdfToCsvError::Image(
            "DBNet input image must be non-empty".to_owned(),
        ));
    }

    // Mirror RapidOCR `resize_image_within_bounds` (`reduce_max_side` / `increase_min_side`)
    // when no explicit adaptive `target_size` override is supplied: track `(pre_w, pre_h)`
    // and exact `(ratio_w, ratio_h)` so `postprocess_det_map_with_ratios` unwinds boxes with
    // RapidOCR's `map_boxes_to_original` floating-point scaling instead of integer re-rounding.
    let (mut pre_w, mut pre_h) = (w0, h0);
    let mut ratio_w = 1.0_f64;
    let mut ratio_h = 1.0_f64;
    if target_size.is_none() && cfg.use_preprocess_img {
        let max_dim = pre_w.max(pre_h);
        if cfg.max_side_len > 0 && max_dim > cfg.max_side_len {
            let r = f64::from(cfg.max_side_len) / f64::from(max_dim);
            let nw = round_mult_32((f64::from(pre_w) * r).floor());
            let nh = round_mult_32((f64::from(pre_h) * r).floor());
            ratio_w *= f64::from(pre_w) / f64::from(nw);
            ratio_h *= f64::from(pre_h) / f64::from(nh);
            pre_w = nw;
            pre_h = nh;
        }
        let min_dim = pre_w.min(pre_h);
        if cfg.min_side_len > 0 && min_dim < cfg.min_side_len {
            let r = f64::from(cfg.min_side_len) / f64::from(min_dim.max(1));
            let nw = round_mult_32((f64::from(pre_w) * r).floor());
            let nh = round_mult_32((f64::from(pre_h) * r).floor());
            ratio_w *= f64::from(pre_w) / f64::from(nw);
            ratio_h *= f64::from(pre_h) / f64::from(nh);
            pre_w = nw;
            pre_h = nh;
        }
    }

    let mut pad_top = 0_u32;
    let need_vpad = cfg.use_vertical_padding
        && (pre_h as f32 <= cfg.min_height
            || (cfg.width_height_ratio > 0.0
                && (pre_w as f32 / pre_h as f32) > cfg.width_height_ratio));
    if need_vpad {
        let base_h = if cfg.width_height_ratio > 0.0 {
            ((f64::from(pre_w) / f64::from(cfg.width_height_ratio)).trunc() as i64)
                .max(f64::from(cfg.min_height).trunc() as i64)
        } else {
            f64::from(cfg.min_height).trunc() as i64
        };
        let new_h = base_h.saturating_mul(2);
        let diff = new_h.saturating_sub(i64::from(pre_h)).abs() / 2;
        pad_top = u32::try_from(diff).map_err(|_| {
            PdfToCsvError::Image(format!(
                "DBNet vertical padding for {pre_w}x{pre_h} overflows u32"
            ))
        })?;
    }

    let wp = pre_w;
    let hp = pad_top
        .checked_mul(2)
        .and_then(|p2| pre_h.checked_add(p2))
        .ok_or_else(|| {
            PdfToCsvError::Image(format!(
                "DBNet padded height for {pre_w}x{pre_h} + 2*{pad_top} overflows u32"
            ))
        })?;
    if pad_top > 0 {
        validate_det_dimensions(pre_w, pre_h, "preprocess")?;
        validate_det_dimensions(wp, hp, "vertical-padded")?;
    }

    let pre_owned: Option<RgbImage> = if pad_top > 0 && (pre_w != w0 || pre_h != h0) {
        Some(resize_rgb(rgb, pre_w, pre_h, ResizeFilter::Linear))
    } else {
        None
    };
    let work_owned: Option<RgbImage> = if pad_top > 0 {
        let base = pre_owned.as_ref().unwrap_or(rgb);
        Some(pad_rgb_vertical(base, pad_top))
    } else {
        None
    };
    let work_rgb = work_owned.as_ref().unwrap_or(rgb);

    let (mut tw, mut th) = match target_size {
        Some((t_w, t_h)) if pad_top == 0 => (t_w.max(1), t_h.max(1)),
        Some((t_w, _)) => {
            let scale_t = t_w.max(1) as f32 / (w0.max(1) as f32);
            (
                ((wp as f32 * scale_t).round() as u32).max(32),
                ((hp as f32 * scale_t).round() as u32).max(32),
            )
        }
        None => (wp, hp),
    };

    if target_size.is_some() && cfg.use_preprocess_img {
        let max_dim = tw.max(th);
        if max_dim > cfg.max_side_len && cfg.max_side_len > 0 {
            let r = cfg.max_side_len as f32 / max_dim as f32;
            tw = ((tw as f32 * r) as u32).max(1);
            th = ((th as f32 * r) as u32).max(1);
        }
        let min_dim = tw.min(th);
        if min_dim < cfg.min_side_len {
            let r = cfg.min_side_len as f32 / min_dim.max(1) as f32;
            tw = ((tw as f32 * r) as u32).max(1);
            th = ((th as f32 * r) as u32).max(1);
        }
    }

    if !bypass_min_upscale && cfg.limit_side_len > 0 {
        match cfg.limit_type {
            LimitType::Max if tw.max(th) > cfg.limit_side_len => {
                let r = cfg.limit_side_len as f32 / tw.max(th) as f32;
                tw = ((tw as f32 * r) as u32).max(1);
                th = ((th as f32 * r) as u32).max(1);
            }
            LimitType::Min if tw.min(th) < cfg.limit_side_len => {
                let r = cfg.limit_side_len as f32 / tw.min(th).max(1) as f32;
                tw = ((tw as f32 * r) as u32).max(1);
                th = ((th as f32 * r) as u32).max(1);
            }
            _ => {}
        }
    }

    let rw = ((tw as f32 / 32.0).round() as u32)
        .saturating_mul(32)
        .max(32);
    let rh = ((th as f32 / 32.0).round() as u32)
        .saturating_mul(32)
        .max(32);
    let plane = validate_det_dimensions(rw, rh, "resized")?;

    let (src_w, src_h) = work_rgb.dimensions();
    let resized_owned;
    let resized = if rw == src_w && rh == src_h {
        work_rgb
    } else {
        resized_owned = resize_rgb(work_rgb, rw, rh, ResizeFilter::Linear);
        &resized_owned
    };

    let rw_u = rw as usize;
    let rh_u = rh as usize;
    let mut nchw = vec![0.0_f32; 3 * plane];
    let (plane_b, rest) = nchw.split_at_mut(plane);
    let (plane_g, plane_r) = rest.split_at_mut(plane);

    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_std = [
        1.0_f32 / cfg.std[0],
        1.0_f32 / cfg.std[1],
        1.0_f32 / cfg.std[2],
    ];
    for (idx, px) in resized.as_raw().as_chunks::<3>().0.iter().enumerate() {
        plane_b[idx] = (f32::from(px[2]) * inv_255 - cfg.mean[0]) * inv_std[0];
        plane_g[idx] = (f32::from(px[1]) * inv_255 - cfg.mean[1]) * inv_std[1];
        plane_r[idx] = (f32::from(px[0]) * inv_255 - cfg.mean[2]) * inv_std[2];
    }

    Ok(DetPreprocessResult {
        nchw,
        rw: rw_u,
        rh: rh_u,
        wp,
        hp,
        pre_w,
        pre_h,
        pad_top,
        ratio_w,
        ratio_h,
    })
}

/// Resize, optional-vertical-pad, and normalize `rgb` to BGR NCHW `[1, 3, rh, rw]` for DBNet.
///
/// Returns `(nchw, rw, rh, wp, hp, pad_top)`.
pub fn preprocess_det_rgb(
    rgb: &RgbImage,
    cfg: &DetConfig,
    target_size: Option<(u32, u32)>,
    bypass_min_upscale: bool,
) -> Result<(Vec<f32>, usize, usize, u32, u32, u32)> {
    let pre = preprocess_det_rgb_internal(rgb, cfg, target_size, bypass_min_upscale)?;
    Ok((pre.nchw, pre.rw, pre.rh, pre.wp, pre.hp, pre.pad_top))
}

#[inline]
fn dist_pts(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Convert a DBNet probability map `[map_h, map_w]` into ordered text quadrilaterals.
///
/// `wp`, `hp`, and `pad_top` must be the preprocessed dimensions and vertical padding returned by
/// [`preprocess_det_rgb`] for the original `(orig_w, orig_h)` image so that detected polygons are
/// unwound back into original image coordinates with floating-point ratio scaling.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_det_map(
    pred: &[f32],
    map_w: usize,
    map_h: usize,
    wp: u32,
    hp: u32,
    orig_w: u32,
    orig_h: u32,
    pad_top: u32,
    cfg: &DetConfig,
) -> Vec<OcrDetQuad> {
    if wp == 0 || orig_w == 0 || orig_h == 0 {
        return Vec::new();
    }
    let Some(pre_h) = pad_top
        .checked_mul(2)
        .and_then(|p2| hp.checked_sub(p2))
        .filter(|&v| v > 0)
    else {
        return Vec::new();
    };
    let pre_w = wp;
    let ratio_w = f64::from(orig_w) / f64::from(pre_w);
    let ratio_h = f64::from(orig_h) / f64::from(pre_h);
    postprocess_det_map_with_ratios(
        pred, map_w, map_h, wp, hp, pre_w, pre_h, orig_w, orig_h, pad_top, ratio_w, ratio_h, cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn postprocess_det_map_with_ratios(
    pred: &[f32],
    map_w: usize,
    map_h: usize,
    wp: u32,
    hp: u32,
    pre_w: u32,
    pre_h: u32,
    orig_w: u32,
    orig_h: u32,
    pad_top: u32,
    ratio_w: f64,
    ratio_h: f64,
    cfg: &DetConfig,
) -> Vec<OcrDetQuad> {
    let (Ok(mw_u32), Ok(mh_u32)) = (u32::try_from(map_w), u32::try_from(map_h)) else {
        return Vec::new();
    };
    if map_w == 0
        || map_h == 0
        || wp == 0
        || hp == 0
        || orig_w == 0
        || orig_h == 0
        || map_w.checked_mul(map_h).is_none_or(|n| pred.len() < n)
    {
        return Vec::new();
    }

    let mut mask = GrayImage::from_fn(mw_u32, mh_u32, |x, y| {
        let val = pred[y as usize * map_w + x as usize];
        if val > cfg.thresh {
            Luma([255])
        } else {
            Luma([0])
        }
    });
    if cfg.use_dilation {
        mask = dilate(&mask, 2, 2, KernelShape::Rect);
    }

    let contours = find_contours(&mask);
    let map_w_f = map_w as f32;
    let map_h_f = map_h as f32;
    let wp_f = wp as f32;
    let hp_f = hp as f32;
    let max_x_clip = (wp.saturating_sub(1)) as f32;
    let max_y_clip = (hp.saturating_sub(1)) as f32;
    let scale_back = (ratio_w - 1.0).abs() > 1e-12 || (ratio_h - 1.0).abs() > 1e-12;

    let mut out = Vec::new();
    for contour in contours
        .into_iter()
        .filter(|c| c.border == ContourBorder::Outer)
        .take(cfg.max_candidates)
    {
        let Some((mini_pts, sside)) = get_mini_boxes(&contour.points) else {
            continue;
        };
        if sside < cfg.min_size {
            continue;
        }

        let score = match cfg.score_mode {
            ScoreMode::Fast => box_score_fast(pred, map_w, map_h, &mini_pts),
            ScoreMode::Slow => polygon_score_mean(pred, map_w, map_h, &contour.points),
        };
        if !score.is_finite() || score < cfg.box_thresh {
            continue;
        }

        let expanded = unclip_polygon(&mini_pts, cfg.unclip_ratio);
        let Some((mut unclipped, sside2)) = get_mini_boxes(&expanded) else {
            continue;
        };
        if sside2 < cfg.min_size + 2.0 {
            continue;
        }

        for pt in &mut unclipped {
            pt.0 = (pt.0 / map_w_f * wp_f).round_ties_even().clamp(0.0, wp_f);
            pt.1 = (pt.1 / map_h_f * hp_f).round_ties_even().clamp(0.0, hp_f);
        }

        let mut ordered = order_points_clockwise(unclipped);
        for pt in &mut ordered {
            pt.0 = pt.0.clamp(0.0, max_x_clip).trunc();
            pt.1 = pt.1.clamp(0.0, max_y_clip).trunc();
        }

        let rect_w = dist_pts(ordered[0], ordered[1]);
        let rect_h = dist_pts(ordered[0], ordered[3]);
        if rect_w <= MIN_BOX_EDGE_PX || rect_h <= MIN_BOX_EDGE_PX {
            continue;
        }

        out.push(OcrDetQuad {
            points: ordered,
            score,
        });
    }

    sort_det_boxes(&mut out);

    if pad_top > 0 || scale_back {
        let pad_f = pad_top as f32;
        let pre_w_f = pre_w as f32;
        let pre_h_f = pre_h as f32;
        let orig_w_f = orig_w as f32;
        let orig_h_f = orig_h as f32;
        out.retain_mut(|quad| {
            for pt in &mut quad.points {
                if pad_top > 0 {
                    pt.0 = pt.0.clamp(0.0, pre_w_f);
                    pt.1 = (pt.1 - pad_f).clamp(0.0, pre_h_f);
                }
                if scale_back {
                    pt.0 = ((f64::from(pt.0) * ratio_w) as f32).clamp(0.0, orig_w_f);
                    pt.1 = ((f64::from(pt.1) * ratio_h) as f32).clamp(0.0, orig_h_f);
                }
            }
            dist_pts(quad.points[0], quad.points[1]) >= 2.0
                && dist_pts(quad.points[0], quad.points[3]) >= 2.0
        });
    }

    out
}

/// Sort detected boxes top-to-bottom into text lines (`dy < 10px`), then left-to-right within each line.
pub fn sort_det_boxes(boxes: &mut [OcrDetQuad]) {
    if boxes.len() <= 1 {
        return;
    }
    boxes.sort_by(|a, b| {
        a.points[0]
            .1
            .partial_cmp(&b.points[0].1)
            .unwrap_or(Ordering::Equal)
    });

    let mut line_ids = Vec::with_capacity(boxes.len());
    let mut cur_line = 0usize;
    line_ids.push(cur_line);
    for i in 1..boxes.len() {
        if boxes[i].points[0].1 - boxes[i - 1].points[0].1 >= BOX_SORT_Y_THRESHOLD {
            cur_line += 1;
        }
        line_ids.push(cur_line);
    }

    let mut indexed: Vec<(usize, usize, OcrDetQuad)> = boxes
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, q)| (line_ids[idx], idx, q))
        .collect();
    indexed.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| {
                a.2.points[0]
                    .0
                    .partial_cmp(&b.2.points[0].0)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.1.cmp(&b.1))
    });

    for (dst, (_, _, quad)) in boxes.iter_mut().zip(indexed) {
        *dst = quad;
    }
}

/// DBNet text detector backed by a concurrent `ort` session pool.
pub struct TextDetector {
    model_path: PathBuf,
    cfg: DetConfig,
    pool: SessionPool,
}

impl std::fmt::Debug for TextDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextDetector")
            .field("model_path", &self.model_path)
            .field("pool_capacity", &self.pool.max_sessions())
            .field("created_sessions", &self.pool.created_sessions())
            .finish()
    }
}

impl TextDetector {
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
            DetConfig::default(),
        )
    }

    pub fn new_with_workers(
        model_path: impl AsRef<Path>,
        accelerator: Option<&ResolvedAccelerator>,
        strict_device: bool,
        workers: Option<usize>,
        intra_threads: Option<usize>,
        lang_dir: Option<&Path>,
        cfg: DetConfig,
    ) -> Result<Self> {
        let model_path = model_path.as_ref().to_path_buf();
        let acc = accelerator.cloned().unwrap_or_else(cpu_accelerator_default);
        let avail_cpus = detect_available_cpus();
        let (pool_size, eff_intra) =
            resolve_pool_thread_budget(&acc, workers, intra_threads, avail_cpus, None);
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

    pub fn config(&self) -> &DetConfig {
        &self.cfg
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

    /// Detect text quadrilaterals in `rgb` using the detector's default [`DetConfig`].
    pub fn detect(&self, rgb: &RgbImage) -> Result<Vec<OcrDetQuad>> {
        self.detect_with_options(rgb, None, false, None)
    }

    /// Detect text quadrilaterals with optional adaptive `target_size`, `bypass_min_upscale`, and `max_side_len`.
    pub fn detect_with_options(
        &self,
        rgb: &RgbImage,
        target_size: Option<(u32, u32)>,
        bypass_min_upscale: bool,
        max_side_len_override: Option<u32>,
    ) -> Result<Vec<OcrDetQuad>> {
        let (orig_w, orig_h) = rgb.dimensions();
        if orig_w == 0 || orig_h == 0 {
            return Err(PdfToCsvError::Image(
                "DBNet input image must be non-empty".to_owned(),
            ));
        }

        let mut eff_cfg = self.cfg.clone();
        if let Some(max_len) = max_side_len_override {
            eff_cfg.max_side_len = max_len.max(32);
        }

        let pre = preprocess_det_rgb_internal(rgb, &eff_cfg, target_size, bypass_min_upscale)?;

        self.pool.run_f32_first_with(
            "x",
            &[1, 3, pre.rh, pre.rw],
            &pre.nchw,
            "text_det",
            |out_shape, out_data| {
                let (map_h, map_w) = match out_shape {
                    [b, c, h, w] if *b >= 1 && *c >= 1 && *h > 0 && *w > 0 => {
                        (*h as usize, *w as usize)
                    }
                    [b, h, w] if *b >= 1 && *h > 0 && *w > 0 => (*h as usize, *w as usize),
                    [h, w] if *h > 0 && *w > 0 => (*h as usize, *w as usize),
                    _ => {
                        return Err(PdfToCsvError::Runtime(format!(
                            "unexpected text_det output tensor shape {out_shape:?}"
                        )));
                    }
                };
                Ok(postprocess_det_map_with_ratios(
                    out_data,
                    map_w,
                    map_h,
                    pre.wp,
                    pre.hp,
                    pre.pre_w,
                    pre.pre_h,
                    orig_w,
                    orig_h,
                    pre.pad_top,
                    pre.ratio_w,
                    pre.ratio_h,
                    &eff_cfg,
                ))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_det_reduce_max_side_preserves_subpixel_map_back_ratios() {
        let img = RgbImage::new(2136, 2591);
        let cfg = DetConfig {
            max_side_len: 2560,
            ..DetConfig::default()
        };
        let pre = preprocess_det_rgb_internal(&img, &cfg, None, false).expect("preprocess det");
        assert_eq!((pre.pre_w, pre.pre_h), (2112, 2560));
        assert_eq!((pre.rw, pre.rh), (2112, 2560));
        assert!((pre.ratio_w - (2136.0 / 2112.0)).abs() < 1e-12);
        assert!((pre.ratio_h - (2591.0 / 2560.0)).abs() < 1e-12);

        // Verify postprocess_det_map_with_ratios maps DBNet boxes back as float without integer re-rounding.
        let (mw, mh) = (128usize, 128usize);
        let mut pred = vec![0.0_f32; mw * mh];
        for y in 40..50 {
            for x in 20..80 {
                pred[y * mw + x] = 0.95;
            }
        }
        let quads = postprocess_det_map_with_ratios(
            &pred,
            mw,
            mh,
            128,
            128,
            128,
            128,
            135,
            131,
            0,
            135.0 / 128.0,
            131.0 / 128.0,
            &DetConfig::default(),
        );
        assert_eq!(quads.len(), 1);
        assert!(
            quads[0]
                .points
                .iter()
                .any(|&(x, y)| (x - x.trunc()).abs() > 1e-4 || (y - y.trunc()).abs() > 1e-4),
            "expected sub-pixel mapped coordinates, got {:?}",
            quads[0].points
        );
    }

    #[test]
    fn box_score_fast_includes_bottom_and_right_boundary_edges() {
        let (mw, mh) = (16usize, 16usize);
        let mut pred = vec![0.0_f32; mw * mh];
        for y in 4..7 {
            for x in 2..=9 {
                pred[y * mw + x] = 0.60;
            }
        }
        for x in 2..=9 {
            pred[7 * mw + x] = 0.10;
        }
        // Inclusive 4-row box [2..=9] x [4..=7] averages 3 rows of 0.60 + 1 row of 0.10 = 0.475.
        let score = box_score_fast(
            &pred,
            mw,
            mh,
            &[(2.0, 4.0), (9.0, 4.0), (9.0, 7.0), (2.0, 7.0)],
        );
        assert!(
            (score - 0.475).abs() < 1e-5,
            "expected inclusive fillPoly mean 0.475, got {score}"
        );
    }

    #[test]
    fn box_score_fast_handles_extreme_overhanging_finite_coordinates_without_overflow() {
        let (mw, mh) = (16usize, 16usize);
        let pred = vec![0.75_f32; mw * mh];
        let score_wide = box_score_fast(
            &pred,
            mw,
            mh,
            &[(-1e12, 0.0), (1e12, 0.0), (8.0, 8.0), (0.0, 8.0)],
        );
        assert!(
            (score_wide - 0.75).abs() < 1e-5,
            "expected 0.75 for wide overhanging quad, got {score_wide}"
        );

        let score_huge = box_score_fast(
            &pred,
            mw,
            mh,
            &[(-1e9, -1e9), (1e9, -1e9), (1e9, 1e9), (-1e9, 1e9)],
        );
        assert!(
            (score_huge - 0.75).abs() < 1e-5,
            "expected 0.75 for enclosing huge quad, got {score_huge}"
        );

        // Extreme f32 (> 2^53) horizontal bottom edge must keep all bottom-row pixels via direct clamping.
        let mut bottom_row_pred = vec![0.0_f32; mw * mh];
        for x in 0..mw {
            bottom_row_pred[7 * mw + x] = 1.0;
        }
        let score_extreme_axis = box_score_fast(
            &bottom_row_pred,
            mw,
            mh,
            &[(-1e38, 6.0), (1e38, 6.0), (1e38, 7.0), (-1e38, 7.0)],
        );
        assert!(
            (score_extreme_axis - 0.5).abs() < 1e-5,
            "expected exact 0.5 across rows 6..=7 for extreme overhanging horizontal edge, got {score_extreme_axis}"
        );
    }

    #[test]
    fn postprocess_det_map_handles_overflowing_and_overwide_dimensions_cleanly() {
        let cfg = DetConfig::default();
        // Overflowing map_w * map_h must return empty instead of wrapping/panicking.
        assert!(
            postprocess_det_map(
                &[0.9; 16],
                usize::MAX / 2 + 2,
                4,
                100,
                100,
                100,
                100,
                0,
                &cfg
            )
            .is_empty()
        );
        // Dimensions exceeding u32::MAX (on 64-bit) must return empty instead of truncating.
        #[cfg(target_pointer_width = "64")]
        assert!(
            postprocess_det_map(
                &[0.9; 16],
                (1usize << 32) + 4,
                1,
                100,
                100,
                100,
                100,
                0,
                &cfg
            )
            .is_empty()
        );
        // Overflowing pad_top * 2 must return empty cleanly.
        assert!(
            postprocess_det_map(&[0.9; 16], 4, 4, 100, 100, 100, 100, u32::MAX, &cfg).is_empty()
        );
    }

    #[test]
    fn public_preprocess_and_postprocess_round_trip_recovers_original_coords_across_scale_bounds() {
        // 1. Oversized image (`> max_side_len`): `postprocess_det_map` recovers original 3000x4000 coords.
        let big = RgbImage::new(3000, 4000);
        let cfg = DetConfig {
            max_side_len: 2560,
            ..DetConfig::default()
        };
        let (_chw, rw, rh, wp, hp, pad_top) =
            preprocess_det_rgb(&big, &cfg, None, false).expect("preprocess big");
        assert_eq!((wp, hp, pad_top), (1920, 2560, 0));
        assert_eq!((rw, rh), (1920, 2560));

        // Synthetic map at 1/16 resolution (120x160) with a box centered at (50%, 50%).
        let (mw, mh) = (120usize, 160usize);
        let mut pred = vec![0.0_f32; mw * mh];
        for y in 74..86 {
            for x in 45..75 {
                pred[y * mw + x] = 0.95;
            }
        }
        let quads = postprocess_det_map(&pred, mw, mh, wp, hp, 3000, 4000, pad_top, &cfg);
        assert_eq!(quads.len(), 1);
        let (x1, y1, x2, y2) = quads[0].bounding_box();
        let cx = 0.5 * (x1 + x2);
        let cy = 0.5 * (y1 + y2);
        assert!(
            (cx - 1500.0).abs() < 80.0 && (cy - 2000.0).abs() < 80.0,
            "expected box near original center (1500, 2000), got ({cx}, {cy})"
        );

        // 2. Undersized thin strip (`< min_side_len` + `pad_top > 0`): recovers original 100x10 coords.
        let small = RgbImage::new(100, 10);
        let (_chw_s, _rw_s, _rh_s, wp_s, hp_s, pad_s) =
            preprocess_det_rgb(&small, &cfg, None, false).expect("preprocess small");
        assert!(pad_s > 0 && wp_s > 100 && hp_s > 10);
        let (smw, smh) = (wp_s as usize, hp_s as usize);
        let mut pred_s = vec![0.0_f32; smw * smh];
        let y_mid = pad_s as usize + 16;
        for y in (y_mid - 6)..(y_mid + 6) {
            for x in 40..240 {
                pred_s[y * smw + x] = 0.95;
            }
        }
        let small_quads = postprocess_det_map(&pred_s, smw, smh, wp_s, hp_s, 100, 10, pad_s, &cfg);
        assert_eq!(small_quads.len(), 1);
        let (sx1, sy1, sx2, sy2) = small_quads[0].bounding_box();
        assert!(
            sx1 >= 0.0 && sx2 <= 100.0 && sy1 >= 0.0 && sy2 <= 10.0 && sx2 > 60.0,
            "expected box mapped back into 100x10 space, got ({sx1}, {sy1}, {sx2}, {sy2})"
        );
    }

    #[test]
    fn preprocess_det_rejects_extreme_aspect_strip_amplification_cleanly() {
        let strip = RgbImage::new(2000, 1);
        let err = preprocess_det_rgb(&strip, &DetConfig::default(), None, false).unwrap_err();
        assert!(
            matches!(err, PdfToCsvError::Image(_)),
            "expected Image error on extreme aspect strip, got {err:?}"
        );
    }
}
