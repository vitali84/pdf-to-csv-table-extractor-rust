use fast_image_resize::images::{Image, ImageRef};
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use geo::{Coord, MinimumRotatedRect, MultiPoint};
use image::{GrayImage, Rgb, RgbImage, imageops};
use rayon::prelude::*;

use super::PARALLEL_PIXEL_THRESHOLD;

/// Minimum-area enclosing rectangle returned by [`min_area_rect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub angle_deg: f32,
}

/// Resampling filter used by [`resize_rgb`] and [`resize_gray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeFilter {
    Area,
    Linear,
    Cubic,
}

/// Compute minimum-area enclosing rectangle via [`geo::MinimumRotatedRect`].
pub fn min_area_rect(points: &[(f32, f32)]) -> Option<RotatedRect> {
    let finite: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|&(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (f64::from(x), f64::from(y)))
        .collect();
    if finite.is_empty() {
        return None;
    }

    let first = finite[0];
    let mp: MultiPoint<f64> = finite.into_iter().map(|(x, y)| Coord { x, y }).collect();
    let Some(rect_poly) = mp.minimum_rotated_rect() else {
        return Some(RotatedRect {
            cx: first.0 as f32,
            cy: first.1 as f32,
            width: 0.0,
            height: 0.0,
            angle_deg: 0.0,
        });
    };

    let ring = &rect_poly.exterior().0;
    if ring.len() < 5 {
        return Some(RotatedRect {
            cx: first.0 as f32,
            cy: first.1 as f32,
            width: 0.0,
            height: 0.0,
            angle_deg: 0.0,
        });
    }

    let p1 = ring[0];
    let p2 = ring[1];
    let p3 = ring[2];
    let p4 = ring[3];

    let dx = p4.x - p1.x;
    let dy = p4.y - p1.y;
    let dx2 = p2.x - p1.x;
    let dy2 = p2.y - p1.y;
    let mut w = dx.hypot(dy);
    let mut h = dx2.hypot(dy2);
    let w_orig = w;
    let h_orig = h;
    if h_orig <= 1e-12 * w_orig.max(1.0) {
        h = 0.0;
    }
    if w_orig <= 1e-12 * h_orig.max(1.0) {
        w = 0.0;
    }
    let mut ang = if w > 0.0 {
        dy.atan2(dx).to_degrees()
    } else if h > 0.0 {
        std::mem::swap(&mut w, &mut h);
        dy2.atan2(dx2).to_degrees()
    } else {
        0.0
    };
    canonicalize_rect(&mut w, &mut h, &mut ang);

    Some(RotatedRect {
        cx: (0.5 * (p1.x + p3.x)) as f32,
        cy: (0.5 * (p1.y + p3.y)) as f32,
        width: w as f32,
        height: h as f32,
        angle_deg: ang as f32,
    })
}

fn canonicalize_rect(w: &mut f64, h: &mut f64, angle_deg: &mut f64) {
    while *angle_deg < 0.0 {
        *angle_deg += 90.0;
        std::mem::swap(w, h);
    }
    while *angle_deg >= 90.0 {
        *angle_deg -= 90.0;
        std::mem::swap(w, h);
    }
    if *angle_deg == 0.0 {
        *angle_deg = 0.0;
    }
}

fn compute_area_taps(ssize: usize, dsize: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = (ssize as f64) / (dsize as f64);
    let inv_scale = 1.0 / scale;
    let mut tabs = Vec::with_capacity(dsize);
    for dx in 0..dsize {
        let fsx1 = (dx as f64) * scale;
        let fsx2 = fsx1 + scale;
        let sx1 = fsx1.ceil() as usize;
        let sx2 = fsx2.floor() as usize;
        let mut entries: Vec<(usize, f64)> = Vec::new();
        if (sx1 as f64) - fsx1 > 1e-3 && sx1 > 0 {
            let left = (sx1 - 1).min(ssize - 1);
            entries.push((left, ((sx1 as f64) - fsx1) * inv_scale));
        }
        for sx in sx1..sx2.min(ssize) {
            entries.push((sx, inv_scale));
        }
        if fsx2 - (sx2 as f64) > 1e-3 && sx2 < ssize {
            entries.push((sx2, (fsx2 - (sx2 as f64)) * inv_scale));
        }
        let w_sum: f64 = entries.iter().map(|&(_, w)| w).sum();
        let norm = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
        tabs.push(
            entries
                .into_iter()
                .map(|(i, w)| (i, (w * norm) as f32))
                .collect(),
        );
    }
    tabs
}

fn resize_area_downscale(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<u8> {
    let xt = compute_area_taps(src_w, dst_w);
    let yt = compute_area_taps(src_h, dst_h);

    let mut horiz = vec![0.0_f32; src_h * dst_w * channels];
    let src_row_stride = src_w * channels;
    let h_row_stride = dst_w * channels;

    let fill_h_row = |sy: usize, dst_row: &mut [f32]| {
        let src_row = &src[sy * src_row_stride..(sy + 1) * src_row_stride];
        for (dx, taps) in xt.iter().enumerate() {
            let out_off = dx * channels;
            for ch in 0..channels {
                let mut acc = 0.0_f32;
                for &(sx, kw) in taps {
                    acc += f32::from(src_row[sx * channels + ch]) * kw;
                }
                dst_row[out_off + ch] = acc;
            }
        }
    };

    if src_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        horiz
            .par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(sy, dst_row)| fill_h_row(sy, dst_row));
    } else {
        for (sy, dst_row) in horiz.chunks_mut(h_row_stride).enumerate() {
            fill_h_row(sy, dst_row);
        }
    }

    let mut out = vec![0u8; dst_h * dst_w * channels];
    let fill_v_row = |dy: usize, dst_row: &mut [u8]| {
        let taps = &yt[dy];
        let mut acc_row = vec![0.0_f32; h_row_stride];
        for &(sy, kw) in taps {
            let h_row = &horiz[sy * h_row_stride..(sy + 1) * h_row_stride];
            for (slot, &hv) in acc_row.iter_mut().zip(h_row) {
                *slot += hv * kw;
            }
        }
        for (slot, &val) in dst_row.iter_mut().zip(&acc_row) {
            *slot = val.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    };

    if dst_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        out.par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(dy, dst_row)| fill_v_row(dy, dst_row));
    } else {
        for (dy, dst_row) in out.chunks_mut(h_row_stride).enumerate() {
            fill_v_row(dy, dst_row);
        }
    }
    out
}

fn compute_linear_taps(ssize: usize, dsize: usize) -> Vec<(usize, usize, i32, i32)> {
    const SCALE_BITS: f32 = 2048.0;
    let scale = (ssize as f64) / (dsize as f64);
    let max_idx = ssize.saturating_sub(1);
    let max_idx_f = max_idx as f32;
    let mut tabs = Vec::with_capacity(dsize);
    for dx in 0..dsize {
        // Match OpenCV 8-bit INTER_LINEAR fixed-point Q11 weights and float32 source coords.
        let sx = (((dx as f64) + 0.5) * scale - 0.5) as f32;
        if sx <= 0.0 || max_idx == 0 {
            tabs.push((0, 0, 2048, 0));
        } else if sx >= max_idx_f {
            tabs.push((max_idx, max_idx, 2048, 0));
        } else {
            let x0 = sx.floor() as usize;
            let fx = sx - (x0 as f32);
            let w0 = ((1.0_f32 - fx) * SCALE_BITS).round_ties_even() as i32;
            tabs.push((x0, x0 + 1, w0, 2048 - w0));
        }
    }
    tabs
}

fn resize_linear_cv(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return vec![0u8; dst_w * dst_h * channels];
    }
    let xt = compute_linear_taps(src_w, dst_w);
    let yt = compute_linear_taps(src_h, dst_h);
    let src_row_stride = src_w * channels;
    let h_row_stride = dst_w * channels;
    let mut horiz = vec![0_i32; src_h * h_row_stride];

    let fill_h_row = |sy: usize, dst_row: &mut [i32]| {
        let src_row = &src[sy * src_row_stride..(sy + 1) * src_row_stride];
        for (dx, &(x0, x1, w0, w1)) in xt.iter().enumerate() {
            let o = dx * channels;
            let i0 = x0 * channels;
            let i1 = x1 * channels;
            for ch in 0..channels {
                let p0 = i32::from(src_row[i0 + ch]);
                let p1 = i32::from(src_row[i1 + ch]);
                dst_row[o + ch] = (p0 * w0 + p1 * w1) >> 4;
            }
        }
    };

    if src_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        horiz
            .par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(sy, dst_row)| fill_h_row(sy, dst_row));
    } else {
        for (sy, dst_row) in horiz.chunks_mut(h_row_stride).enumerate() {
            fill_h_row(sy, dst_row);
        }
    }

    let mut out = vec![0u8; dst_h * h_row_stride];
    let fill_v_row = |dy: usize, dst_row: &mut [u8]| {
        let (y0, y1, wy0, wy1) = yt[dy];
        let r0 = &horiz[y0 * h_row_stride..(y0 + 1) * h_row_stride];
        let r1 = &horiz[y1 * h_row_stride..(y1 + 1) * h_row_stride];
        for ((slot, &v0), &v1) in dst_row.iter_mut().zip(r0).zip(r1) {
            let q = (((v0 * wy0) >> 16) + ((v1 * wy1) >> 16) + 2) >> 2;
            *slot = q.clamp(0, 255) as u8;
        }
    };

    if dst_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        out.par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(dy, dst_row)| fill_v_row(dy, dst_row));
    } else {
        for (dy, dst_row) in out.chunks_mut(h_row_stride).enumerate() {
            fill_v_row(dy, dst_row);
        }
    }
    out
}

fn compute_cubic_taps(ssize: usize, dsize: usize) -> Vec<(isize, [f64; 4])> {
    let scale = (ssize as f64) / (dsize as f64);
    let mut tabs = Vec::with_capacity(dsize);
    for dx in 0..dsize {
        let sx = ((dx as f64) + 0.5) * scale - 0.5;
        let ix = sx.floor() as isize;
        let t = sx - (ix as f64);
        tabs.push((ix - 1, keys_cubic_weights(t)));
    }
    tabs
}

fn resize_cubic_cv(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return vec![0u8; dst_w * dst_h * channels];
    }
    let xt = compute_cubic_taps(src_w, dst_w);
    let yt = compute_cubic_taps(src_h, dst_h);
    let max_x = (src_w - 1) as isize;
    let max_y = (src_h - 1) as isize;
    let src_row_stride = src_w * channels;
    let h_row_stride = dst_w * channels;
    let mut horiz = vec![0.0_f64; src_h * h_row_stride];

    let fill_h_row = |sy: usize, dst_row: &mut [f64]| {
        let src_row = &src[sy * src_row_stride..(sy + 1) * src_row_stride];
        for (dx, &(x_start, wx)) in xt.iter().enumerate() {
            let o = dx * channels;
            for ch in 0..channels {
                let mut acc = 0.0_f64;
                for (k, &kw) in wx.iter().enumerate() {
                    let sx = (x_start + k as isize).clamp(0, max_x) as usize;
                    acc += f64::from(src_row[sx * channels + ch]) * kw;
                }
                dst_row[o + ch] = acc;
            }
        }
    };

    if src_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        horiz
            .par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(sy, dst_row)| fill_h_row(sy, dst_row));
    } else {
        for (sy, dst_row) in horiz.chunks_mut(h_row_stride).enumerate() {
            fill_h_row(sy, dst_row);
        }
    }

    let mut out = vec![0u8; dst_h * h_row_stride];
    let fill_v_row = |dy: usize, dst_row: &mut [u8]| {
        let (y_start, wy) = yt[dy];
        let r0 = &horiz[(y_start.clamp(0, max_y) as usize) * h_row_stride..];
        let r1 = &horiz[((y_start + 1).clamp(0, max_y) as usize) * h_row_stride..];
        let r2 = &horiz[((y_start + 2).clamp(0, max_y) as usize) * h_row_stride..];
        let r3 = &horiz[((y_start + 3).clamp(0, max_y) as usize) * h_row_stride..];
        for (i, slot) in dst_row.iter_mut().enumerate() {
            let val = wy[0] * r0[i] + wy[1] * r1[i] + wy[2] * r2[i] + wy[3] * r3[i];
            *slot = val.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    };

    if dst_h * dst_w >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        out.par_chunks_mut(h_row_stride)
            .enumerate()
            .for_each(|(dy, dst_row)| fill_v_row(dy, dst_row));
    } else {
        for (dy, dst_row) in out.chunks_mut(h_row_stride).enumerate() {
            fill_v_row(dy, dst_row);
        }
    }
    out
}

fn resize_raw(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_type: PixelType,
    filter: ResizeFilter,
) -> Vec<u8> {
    let channels = match pixel_type {
        PixelType::U8 => 1,
        PixelType::U8x3 => 3,
        _ => unreachable!("unsupported pixel type in resize_raw"),
    };
    if filter == ResizeFilter::Area && dst_w <= src_w && dst_h <= src_h {
        return resize_area_downscale(
            src,
            src_w as usize,
            src_h as usize,
            dst_w as usize,
            dst_h as usize,
            channels,
        );
    }
    if filter == ResizeFilter::Linear {
        return resize_linear_cv(
            src,
            src_w as usize,
            src_h as usize,
            dst_w as usize,
            dst_h as usize,
            channels,
        );
    }
    if filter == ResizeFilter::Cubic {
        return resize_cubic_cv(
            src,
            src_w as usize,
            src_h as usize,
            dst_w as usize,
            dst_h as usize,
            channels,
        );
    }
    let mut dst_img = Image::new(dst_w, dst_h, pixel_type);
    if let Ok(src_img) = ImageRef::new(src_w, src_h, src, pixel_type) {
        let mut resizer = Resizer::new();
        let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Box));
        let _ = resizer.resize(&src_img, &mut dst_img, &options);
    }
    dst_img.into_vec()
}

/// Resize an RGB image using `fast_image_resize`.
pub fn resize_rgb(img: &RgbImage, dst_w: u32, dst_h: u32, filter: ResizeFilter) -> RgbImage {
    let (w, h) = img.dimensions();
    if dst_w == 0 || dst_h == 0 || w == 0 || h == 0 {
        return RgbImage::new(dst_w, dst_h);
    }
    if dst_w == w && dst_h == h {
        return img.clone();
    }
    let buf = resize_raw(img.as_raw(), w, h, dst_w, dst_h, PixelType::U8x3, filter);
    RgbImage::from_raw(dst_w, dst_h, buf).unwrap_or_else(|| RgbImage::new(dst_w, dst_h))
}

/// Resize an 8-bit grayscale image using `fast_image_resize`.
pub fn resize_gray(img: &GrayImage, dst_w: u32, dst_h: u32, filter: ResizeFilter) -> GrayImage {
    let (w, h) = img.dimensions();
    if dst_w == 0 || dst_h == 0 || w == 0 || h == 0 {
        return GrayImage::new(dst_w, dst_h);
    }
    if dst_w == w && dst_h == h {
        return img.clone();
    }
    let buf = resize_raw(img.as_raw(), w, h, dst_w, dst_h, PixelType::U8, filter);
    GrayImage::from_raw(dst_w, dst_h, buf).unwrap_or_else(|| GrayImage::new(dst_w, dst_h))
}

#[derive(Clone, Copy)]
enum WarpBorder {
    Constant([u8; 3]),
    Replicate,
}

#[inline]
fn keys_cubic_weights(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let t1 = t + 1.0;
    let w0 = ((A * t1 - 5.0 * A) * t1 + 8.0 * A) * t1 - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let om = 1.0 - t;
    let w2 = ((A + 2.0) * om - (A + 3.0)) * om * om + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

#[inline]
fn sample_rgb_keys_cubic(
    src_raw: &[u8],
    src_w: usize,
    src_h: usize,
    sx: f64,
    sy: f64,
    border: WarpBorder,
) -> [u8; 3] {
    if !sx.is_finite() || !sy.is_finite() {
        return match border {
            WarpBorder::Constant(fill) => fill,
            WarpBorder::Replicate => [src_raw[0], src_raw[1], src_raw[2]],
        };
    }

    let ix = sx.floor() as isize;
    let iy = sy.floor() as isize;
    let wi = src_w as isize;
    let hi = src_h as isize;

    if let WarpBorder::Constant(fill) = border
        && (ix < -2 || ix > wi || iy < -2 || iy > hi)
    {
        return fill;
    }

    let wx = keys_cubic_weights(sx - (ix as f64));
    let wy = keys_cubic_weights(sy - (iy as f64));
    let mut acc = [0.0_f64; 3];

    if ix >= 1 && ix + 2 < wi && iy >= 1 && iy + 2 < hi {
        let x_start = (ix - 1) as usize;
        let y_start = (iy - 1) as usize;
        for (dy, &ky) in wy.iter().enumerate() {
            let row_off = ((y_start + dy) * src_w + x_start) * 3;
            let row = &src_raw[row_off..row_off + 12];
            for ch in 0..3 {
                let row_val = wx[0] * f64::from(row[ch])
                    + wx[1] * f64::from(row[3 + ch])
                    + wx[2] * f64::from(row[6 + ch])
                    + wx[3] * f64::from(row[9 + ch]);
                acc[ch] += ky * row_val;
            }
        }
    } else {
        for (dy, &ky) in wy.iter().enumerate() {
            let py = iy - 1 + (dy as isize);
            let mut row_acc = [0.0_f64; 3];
            for (dx, &kx) in wx.iter().enumerate() {
                let px = ix - 1 + (dx as isize);
                let rgb = match border {
                    WarpBorder::Constant(fill) => {
                        if px >= 0 && px < wi && py >= 0 && py < hi {
                            let off = ((py as usize) * src_w + (px as usize)) * 3;
                            [src_raw[off], src_raw[off + 1], src_raw[off + 2]]
                        } else {
                            fill
                        }
                    }
                    WarpBorder::Replicate => {
                        let cx = px.clamp(0, wi - 1) as usize;
                        let cy = py.clamp(0, hi - 1) as usize;
                        let off = (cy * src_w + cx) * 3;
                        [src_raw[off], src_raw[off + 1], src_raw[off + 2]]
                    }
                };
                row_acc[0] += kx * f64::from(rgb[0]);
                row_acc[1] += kx * f64::from(rgb[1]);
                row_acc[2] += kx * f64::from(rgb[2]);
            }
            acc[0] += ky * row_acc[0];
            acc[1] += ky * row_acc[1];
            acc[2] += ky * row_acc[2];
        }
    }

    [
        acc[0].round_ties_even().clamp(0.0, 255.0) as u8,
        acc[1].round_ties_even().clamp(0.0, 255.0) as u8,
        acc[2].round_ties_even().clamp(0.0, 255.0) as u8,
    ]
}

fn solve_homography_dst_to_src(
    src_quad: [(f32, f32); 4],
    dst_quad: [(f32, f32); 4],
) -> Option<[f64; 8]> {
    let mut mat = [[0.0_f64; 9]; 8];
    for k in 0..4 {
        let xd = f64::from(dst_quad[k].0);
        let yd = f64::from(dst_quad[k].1);
        let xs = f64::from(src_quad[k].0);
        let ys = f64::from(src_quad[k].1);
        mat[2 * k] = [xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd, xs];
        mat[2 * k + 1] = [0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd, ys];
    }

    for col in 0..8 {
        let mut pivot = col;
        let mut max_val = mat[col][col].abs();
        for (row, r_vals) in mat.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_val {
                max_val = r_vals[col].abs();
                pivot = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if pivot != col {
            mat.swap(col, pivot);
        }
        let diag = mat[col][col];
        for entry in &mut mat[col][col..9] {
            *entry /= diag;
        }
        let pivot_row = mat[col];
        for (r_idx, row) in mat.iter_mut().enumerate() {
            if r_idx == col {
                continue;
            }
            let factor = row[col];
            if factor != 0.0 {
                for (c, slot) in row[col..9].iter_mut().enumerate() {
                    *slot -= factor * pivot_row[col + c];
                }
            }
        }
    }

    Some([
        mat[0][8], mat[1][8], mat[2][8], mat[3][8], mat[4][8], mat[5][8], mat[6][8], mat[7][8],
    ])
}

/// Apply a 2x3 row-major affine matrix `[a, b, tx, c, d, ty]` (`src -> dst`) with OpenCV bicubic sampling (`a = -0.75`) and constant border fill.
pub fn warp_affine_rgb(
    img: &RgbImage,
    matrix: [f32; 6],
    dst_w: u32,
    dst_h: u32,
    border: [u8; 3],
) -> RgbImage {
    warp_affine_rgb_f64(img, matrix.map(f64::from), dst_w, dst_h, border)
}

/// Apply a `f64`-precision 2x3 row-major affine matrix `[a, b, tx, c, d, ty]` (`src -> dst`) with OpenCV bicubic sampling.
pub(crate) fn warp_affine_rgb_f64(
    img: &RgbImage,
    matrix: [f64; 6],
    dst_w: u32,
    dst_h: u32,
    border: [u8; 3],
) -> RgbImage {
    if dst_w == 0 || dst_h == 0 {
        return RgbImage::new(dst_w, dst_h);
    }
    if img.width() == 0 || img.height() == 0 {
        return RgbImage::from_pixel(dst_w, dst_h, Rgb(border));
    }

    let [a, b, tx, c, d, ty] = matrix;
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return RgbImage::from_pixel(dst_w, dst_h, Rgb(border));
    }

    let inv_a = d / det;
    let inv_b = -b / det;
    let inv_tx = (b * ty - d * tx) / det;
    let inv_c = -c / det;
    let inv_d = a / det;
    let inv_ty = (c * tx - a * ty) / det;

    let src_raw = img.as_raw();
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;
    let dst_wu = dst_w as usize;
    let dst_hu = dst_h as usize;
    let mut out = vec![0u8; dst_wu * dst_hu * 3];
    let row_bytes = dst_wu * 3;
    let border_mode = WarpBorder::Constant(border);

    let render_row = |y: usize, row: &mut [u8]| {
        let yf = y as f64;
        let base_sx = inv_b * yf + inv_tx;
        let base_sy = inv_d * yf + inv_ty;
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let xf = x as f64;
            let sx = inv_a * xf + base_sx;
            let sy = inv_c * xf + base_sy;
            px.copy_from_slice(&sample_rgb_keys_cubic(
                src_raw,
                src_w,
                src_h,
                sx,
                sy,
                border_mode,
            ));
        }
    };

    if dst_wu * dst_hu >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| render_row(y, row));
    } else {
        for (y, row) in out.chunks_mut(row_bytes).enumerate() {
            render_row(y, row);
        }
    }

    RgbImage::from_raw(dst_w, dst_h, out).unwrap_or_else(|| RgbImage::new(dst_w, dst_h))
}

fn warp_perspective_with_bounds(
    img: &RgbImage,
    src_quad: [(f32, f32); 4],
    dst_w: u32,
    dst_h: u32,
    max_x: f32,
    max_y: f32,
) -> RgbImage {
    if dst_w == 0 || dst_h == 0 || img.width() == 0 || img.height() == 0 {
        return RgbImage::new(dst_w, dst_h);
    }
    let dst_quad = [(0.0, 0.0), (max_x, 0.0), (max_x, max_y), (0.0, max_y)];
    let Some(h) = solve_homography_dst_to_src(src_quad, dst_quad) else {
        return RgbImage::new(dst_w, dst_h);
    };

    let src_raw = img.as_raw();
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;
    let dst_wu = dst_w as usize;
    let dst_hu = dst_h as usize;
    let mut out = vec![0u8; dst_wu * dst_hu * 3];
    let row_bytes = dst_wu * 3;

    let render_row = |y: usize, row: &mut [u8]| {
        let yf = y as f64;
        let base_num_x = h[1] * yf + h[2];
        let base_num_y = h[4] * yf + h[5];
        let base_den = h[7] * yf + 1.0;
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let xf = x as f64;
            let den = h[6] * xf + base_den;
            let (sx, sy) = if den.abs() < 1e-12 {
                (f64::NAN, f64::NAN)
            } else {
                (
                    (h[0] * xf + base_num_x) / den,
                    (h[3] * xf + base_num_y) / den,
                )
            };
            px.copy_from_slice(&sample_rgb_keys_cubic(
                src_raw,
                src_w,
                src_h,
                sx,
                sy,
                WarpBorder::Replicate,
            ));
        }
    };

    if dst_wu * dst_hu >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .for_each(|(y, row)| render_row(y, row));
    } else {
        for (y, row) in out.chunks_mut(row_bytes).enumerate() {
            render_row(y, row);
        }
    }

    RgbImage::from_raw(dst_w, dst_h, out).unwrap_or_else(|| RgbImage::new(dst_w, dst_h))
}

/// Warp a quadrilateral `[TL, TR, BR, BL]` from `img` onto `(0,0)..(dst_w-1, dst_h-1)` with OpenCV bicubic sampling (`a = -0.75`).
pub fn warp_perspective_rgb(
    img: &RgbImage,
    src_quad: [(f32, f32); 4],
    dst_w: u32,
    dst_h: u32,
) -> RgbImage {
    if dst_w == 0 || dst_h == 0 || img.width() == 0 || img.height() == 0 {
        return RgbImage::new(dst_w, dst_h);
    }
    if dst_w == 1 || dst_h == 1 {
        return RgbImage::new(dst_w, dst_h);
    }
    warp_perspective_with_bounds(
        img,
        src_quad,
        dst_w,
        dst_h,
        (dst_w - 1) as f32,
        (dst_h - 1) as f32,
    )
}

/// Warp `src_quad` onto OpenCV RapidOCR crop extent `(0,0)..(dst_w, dst_h)`.
pub(crate) fn warp_perspective_rgb_open(
    img: &RgbImage,
    src_quad: [(f32, f32); 4],
    dst_w: u32,
    dst_h: u32,
) -> RgbImage {
    warp_perspective_with_bounds(img, src_quad, dst_w, dst_h, dst_w as f32, dst_h as f32)
}

/// Rotate an RGB image 90 degrees clockwise.
pub fn rotate_rgb_90_cw(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return RgbImage::new(h, w);
    }
    imageops::rotate90(img)
}

/// Rotate an RGB image 180 degrees.
pub fn rotate_rgb_180(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return RgbImage::new(w, h);
    }
    imageops::rotate180(img)
}

/// Rotate an RGB image 90 degrees counter-clockwise.
pub fn rotate_rgb_90_ccw(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return RgbImage::new(h, w);
    }
    imageops::rotate270(img)
}

/// Compute unsigned polygon area using the Shoelace formula (`0.0` if `< 3` vertices).
pub fn contour_area(points: &[(f32, f32)]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut prev = points[points.len() - 1];
    let mut sum = 0.0_f64;
    for &cur in points {
        sum += f64::from(prev.0) * f64::from(cur.1) - f64::from(prev.1) * f64::from(cur.0);
        prev = cur;
    }
    0.5 * sum.abs()
}

/// Compute polygon or open-polyline perimeter length.
pub fn arc_length(points: &[(f32, f32)], closed: bool) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut len: f64 = points
        .windows(2)
        .map(|w| f64::from(w[1].0 - w[0].0).hypot(f64::from(w[1].1 - w[0].1)))
        .sum();
    if closed {
        let first = points[0];
        let last = points[points.len() - 1];
        len += f64::from(first.0 - last.0).hypot(f64::from(first.1 - last.1));
    }
    len
}

fn point_segment_distance(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f64 {
    let dx = f64::from(b.0 - a.0);
    let dy = f64::from(b.1 - a.1);
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-18 {
        return f64::from(p.0 - a.0).hypot(f64::from(p.1 - a.1));
    }
    let num = (dy * f64::from(p.0 - a.0) - dx * f64::from(p.1 - a.1)).abs();
    num / len_sq.sqrt()
}

fn dp_open(points: &[(f32, f32)], epsilon: f64) -> Vec<(f32, f32)> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let start = points[0];
    let end = points[points.len() - 1];
    let mut max_dist = 0.0;
    let mut split_idx = 0;

    for (i, &p) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        let d = point_segment_distance(p, start, end);
        if d > max_dist {
            max_dist = d;
            split_idx = i;
        }
    }

    if max_dist > epsilon {
        let mut left = dp_open(&points[..=split_idx], epsilon);
        let right = dp_open(&points[split_idx..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![start, end]
    }
}

/// Simplify an open or closed polyline using Douglas-Peucker with distance tolerance `epsilon`.
pub fn approx_poly_dp(points: &[(f32, f32)], epsilon: f64, closed: bool) -> Vec<(f32, f32)> {
    if points.len() <= 2 || !epsilon.is_finite() || epsilon <= 0.0 {
        return points.to_vec();
    }
    if !closed {
        return dp_open(points, epsilon);
    }

    let n = points.len();
    let dist_sq = |a: (f32, f32), b: (f32, f32)| -> f64 {
        let dx = f64::from(b.0 - a.0);
        let dy = f64::from(b.1 - a.1);
        dx * dx + dy * dy
    };

    let idx1 = (1..n)
        .max_by(|&a, &b| {
            dist_sq(points[0], points[a])
                .partial_cmp(&dist_sq(points[0], points[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let idx2 = (0..n)
        .max_by(|&a, &b| {
            dist_sq(points[idx1], points[a])
                .partial_cmp(&dist_sq(points[idx1], points[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);

    if idx1 == idx2 {
        return vec![points[0]];
    }

    let mut chain_a = Vec::with_capacity(n);
    let mut i = idx2;
    loop {
        chain_a.push(points[i]);
        if i == idx1 {
            break;
        }
        i = (i + 1) % n;
    }

    let mut chain_b = Vec::with_capacity(n);
    let mut j = idx1;
    loop {
        chain_b.push(points[j]);
        if j == idx2 {
            break;
        }
        j = (j + 1) % n;
    }

    let mut out = dp_open(&chain_a, epsilon);
    let second = dp_open(&chain_b, epsilon);
    out.pop();
    out.extend(second);
    if out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Compute integer pixel bounding rectangle `(x, y, width, height)` for a non-empty point slice.
pub fn bounding_rect(points: &[(f32, f32)]) -> Option<(i32, i32, u32, u32)> {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let mut count = 0usize;

    for &(x, y) in points {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        min_x = min_x.min(x.floor() as i32);
        min_y = min_y.min(y.floor() as i32);
        max_x = max_x.max(x.ceil() as i32);
        max_y = max_y.max(y.ceil() as i32);
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let width = (i64::from(max_x) - i64::from(min_x) + 1).max(1) as u32;
    let height = (i64::from(max_y) - i64::from(min_y) + 1).max(1) as u32;
    Some((min_x, min_y, width, height))
}
