use image::{GrayImage, RgbImage};
use imageproc::filter::gaussian_blur_f32;
use rayon::prelude::*;

use super::PARALLEL_PIXEL_THRESHOLD;

const ADAPTIVE_BAND_ROWS: usize = 128;

#[inline]
fn allow_nested_parallel(pixel_count: usize) -> bool {
    pixel_count >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none()
}

#[inline]
fn luma_u8(px: &[u8; 3]) -> u8 {
    // OpenCV 4.x `cv::cvtColor(RGB2GRAY)` 15-bit fixed-point BT.601 weights (sum = 32768).
    let y = 9798 * u32::from(px[0]) + 19235 * u32::from(px[1]) + 3735 * u32::from(px[2]);
    ((y + 16384) >> 15) as u8
}

/// Convert RGB to grayscale using OpenCV BT.601 luma weights (`0.299R + 0.587G + 0.114B`).
pub fn rgb_to_gray(rgb: &RgbImage) -> GrayImage {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    let pixels = rgb.as_raw().as_chunks::<3>().0;
    let out: Vec<u8> = if allow_nested_parallel(pixels.len()) {
        pixels.par_iter().map(luma_u8).collect()
    } else {
        pixels.iter().map(luma_u8).collect()
    };
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

#[inline]
fn pixel_rgb_to_hsv(px: &[u8; 3]) -> [u8; 3] {
    let (r, g, b) = (px[0], px[1], px[2]);
    let vmax = r.max(g).max(b);
    let vmin = r.min(g).min(b);
    let diff = vmax - vmin;
    if vmax == 0 || diff == 0 {
        return [0, 0, vmax];
    }
    let s = ((u32::from(diff) * 255) / u32::from(vmax)) as u8;
    let df = f32::from(diff);
    let h_deg = if vmax == r {
        30.0 * (f32::from(g) - f32::from(b)) / df
    } else if vmax == g {
        60.0 + 30.0 * (f32::from(b) - f32::from(r)) / df
    } else {
        120.0 + 30.0 * (f32::from(r) - f32::from(g)) / df
    };
    let mut h = h_deg.round() as i32;
    if h < 0 {
        h += 180;
    } else if h >= 180 {
        h -= 180;
    }
    [h as u8, s, vmax]
}

/// Convert RGB pixels into OpenCV-range HSV triples (`H: 0..=179`, `S: 0..=255`, `V: 0..=255`).
pub fn rgb_to_hsv(rgb: &RgbImage) -> Vec<[u8; 3]> {
    let pixels = rgb.as_raw().as_chunks::<3>().0;
    if allow_nested_parallel(pixels.len()) {
        pixels.par_iter().map(pixel_rgb_to_hsv).collect()
    } else {
        pixels.iter().map(pixel_rgb_to_hsv).collect()
    }
}

fn adaptive_h_sum_row_u32(row: &[u8], dst: &mut [u32], r: usize, wu: usize) {
    if wu == 0 {
        return;
    }
    let b = 2 * r + 1;
    if wu <= b {
        let mut acc = 0u32;
        for dx in -(r as isize)..=(r as isize) {
            acc += u32::from(row[dx.clamp(0, wu as isize - 1) as usize]);
        }
        for (x, slot) in dst.iter_mut().enumerate() {
            *slot = acc;
            let out_x = (x as isize - r as isize).clamp(0, wu as isize - 1) as usize;
            let in_x = (x as isize + r as isize + 1).clamp(0, wu as isize - 1) as usize;
            acc = acc + u32::from(row[in_x]) - u32::from(row[out_x]);
        }
        return;
    }

    let first = u32::from(row[0]);
    let mut acc = first * (r as u32 + 1);
    for &v in &row[1..=r] {
        acc += u32::from(v);
    }

    // Left border (`x in 0..=r`): out_x clamps to `row[0]`.
    for x in 0..=r {
        dst[x] = acc;
        acc = acc + u32::from(row[x + r + 1]) - first;
    }

    // Interior (`x in r+1 .. wu - r - 1`): completely branchless linear scan.
    let mid_end = wu - r - 1;
    for x in (r + 1)..mid_end {
        dst[x] = acc;
        acc = acc + u32::from(row[x + r + 1]) - u32::from(row[x - r]);
    }

    // Right border (`x in mid_end .. wu`): in_x clamps to `row[wu - 1]`.
    let last = u32::from(row[wu - 1]);
    for x in mid_end..wu {
        dst[x] = acc;
        acc = acc + last - u32::from(row[x - r]);
    }
}

#[derive(Clone, Copy)]
struct AdaptiveBandParams {
    wu: usize,
    hu: usize,
    y0: usize,
    r: usize,
    b: usize,
    c: i32,
}

fn adaptive_band_rolling_u32(raw: &[u8], dst_band: &mut [u8], params: AdaptiveBandParams) {
    let AdaptiveBandParams {
        wu,
        hu,
        y0,
        r,
        b,
        c,
    } = params;
    if wu == 0 || hu == 0 || b == 0 || dst_band.is_empty() {
        return;
    }
    let band_h = dst_band.len() / wu;
    if band_h == 0 {
        return;
    }
    let hi = hu as isize - 1;
    let area = (b as i64) * (b as i64);
    let half_area = area / 2;
    let c64 = i64::from(c);

    let mut ring = vec![0u32; b * wu];
    let mut acc_row = vec![0u32; wu];

    for (k, ring_row) in ring.chunks_exact_mut(wu).enumerate() {
        let sy = (y0 as isize - r as isize + k as isize).clamp(0, hi) as usize;
        adaptive_h_sum_row_u32(&raw[sy * wu..(sy + 1) * wu], ring_row, r, wu);
        for (acc, &v) in acc_row.iter_mut().zip(ring_row.iter()) {
            *acc += v;
        }
    }

    let mut evict_slot = 0usize;
    for ry in 0..band_h {
        let y = y0 + ry;
        let raw_row = &raw[y * wu..(y + 1) * wu];
        let out_row = &mut dst_band[ry * wu..(ry + 1) * wu];
        for ((&acc, &px), dst) in acc_row.iter().zip(raw_row.iter()).zip(out_row.iter_mut()) {
            let lhs = (i64::from(px) + c64) * area;
            let rhs = i64::from(acc) + half_area;
            *dst = if lhs <= rhs { 255 } else { 0 };
        }
        if ry + 1 < band_h {
            let in_y = (y as isize + r as isize + 1).clamp(0, hi) as usize;
            let slot_row = &mut ring[evict_slot * wu..(evict_slot + 1) * wu];
            for (acc, &v_out) in acc_row.iter_mut().zip(slot_row.iter()) {
                *acc -= v_out;
            }
            adaptive_h_sum_row_u32(&raw[in_y * wu..(in_y + 1) * wu], slot_row, r, wu);
            for (acc, &v_in) in acc_row.iter_mut().zip(slot_row.iter()) {
                *acc += v_in;
            }
            evict_slot += 1;
            if evict_slot == b {
                evict_slot = 0;
            }
        }
    }
}

fn adaptive_h_sum_row_u64(row: &[u8], dst: &mut [u64], r: isize, wi: isize) {
    let mut acc = 0u64;
    for dx in -r..=r {
        acc += u64::from(row[dx.clamp(0, wi) as usize]);
    }
    for (x, slot) in dst.iter_mut().enumerate() {
        *slot = acc;
        let out_x = (x as isize - r).clamp(0, wi) as usize;
        let in_x = (x as isize + r + 1).clamp(0, wi) as usize;
        acc = acc + u64::from(row[in_x]) - u64::from(row[out_x]);
    }
}

fn adaptive_threshold_large_block(gray: &GrayImage, b: u32, c: i32) -> GrayImage {
    let (w, h) = gray.dimensions();
    let r = (b / 2) as isize;
    let wu = w as usize;
    let hu = h as usize;
    let wi = wu as isize - 1;
    let hi = hu as isize - 1;
    let raw = gray.as_raw();
    let area = u64::from(b) * u64::from(b);
    let half_area = area / 2;
    let c64 = i64::from(c);

    let mut h_sum = vec![0u64; wu * hu];
    for (dst, row) in h_sum.chunks_exact_mut(wu).zip(raw.chunks_exact(wu)) {
        adaptive_h_sum_row_u64(row, dst, r, wi);
    }
    let mut acc_row = vec![0u64; wu];
    for dy in -r..=r {
        let sy = dy.clamp(0, hi) as usize;
        for (acc, &v) in acc_row.iter_mut().zip(h_sum[sy * wu..(sy + 1) * wu].iter()) {
            *acc += v;
        }
    }
    let mut out = vec![0u8; wu * hu];
    for y in 0..hu {
        let raw_row = &raw[y * wu..(y + 1) * wu];
        let out_row = &mut out[y * wu..(y + 1) * wu];
        for ((&acc, &px), dst) in acc_row.iter().zip(raw_row.iter()).zip(out_row.iter_mut()) {
            let mean = ((acc + half_area) / area) as i64;
            *dst = if i64::from(px) <= mean - c64 { 255 } else { 0 };
        }
        let out_y = (y as isize - r).clamp(0, hi) as usize;
        let in_y = (y as isize + r + 1).clamp(0, hi) as usize;
        let h_out = &h_sum[out_y * wu..(out_y + 1) * wu];
        let h_in = &h_sum[in_y * wu..(in_y + 1) * wu];
        for ((acc, &v_in), &v_out) in acc_row.iter_mut().zip(h_in.iter()).zip(h_out.iter()) {
            *acc = *acc + v_in - v_out;
        }
    }
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

/// Write OpenCV-compatible `ADAPTIVE_THRESH_MEAN_C | THRESH_BINARY_INV` into `out`.
pub(crate) fn adaptive_threshold_mean_inv_into(
    gray: &GrayImage,
    block_size: u32,
    c: i32,
    out: &mut Vec<u8>,
) {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        out.clear();
        return;
    }

    let b = block_size.max(3) | 1;
    if b > 2047 {
        let img = adaptive_threshold_large_block(gray, b, c);
        *out = img.into_raw();
        return;
    }

    let wu = w as usize;
    let hu = h as usize;
    let bu = b as usize;
    let ru = bu / 2;
    let raw = gray.as_raw();
    out.resize(wu * hu, 0);

    if allow_nested_parallel(wu.saturating_mul(hu)) {
        out.par_chunks_mut(ADAPTIVE_BAND_ROWS * wu)
            .enumerate()
            .for_each(|(band_idx, dst_band)| {
                adaptive_band_rolling_u32(
                    raw,
                    dst_band,
                    AdaptiveBandParams {
                        wu,
                        hu,
                        y0: band_idx * ADAPTIVE_BAND_ROWS,
                        r: ru,
                        b: bu,
                        c,
                    },
                );
            });
    } else {
        adaptive_band_rolling_u32(
            raw,
            out,
            AdaptiveBandParams {
                wu,
                hu,
                y0: 0,
                r: ru,
                b: bu,
                c,
            },
        );
    }
}

/// Apply OpenCV-compatible `ADAPTIVE_THRESH_MEAN_C | THRESH_BINARY_INV` with replicated borders.
pub fn adaptive_threshold_mean_inv(gray: &GrayImage, block_size: u32, c: i32) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    let mut out = Vec::new();
    adaptive_threshold_mean_inv_into(gray, block_size, c, &mut out);
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

fn opencv_gaussian_kernel_1d(ksize: usize) -> Vec<f32> {
    // Match OpenCV's `cv::getGaussianKernel(ksize, 0)` exact tables for small odd sizes.
    match ksize {
        1 => return vec![1.0],
        3 => return vec![0.25, 0.5, 0.25],
        5 => return vec![0.0625, 0.25, 0.375, 0.25, 0.0625],
        7 => {
            return vec![
                0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
            ];
        }
        _ => {}
    }
    let r = (ksize / 2) as f64;
    let sigma = 0.3 * (r - 1.0) + 0.8;
    let inv_two_sigma_sq = -0.5 / (sigma * sigma);
    let mut kernel = Vec::with_capacity(ksize);
    let mut sum = 0.0_f64;
    for i in 0..ksize {
        let x = (i as f64) - r;
        let w = (x * x * inv_two_sigma_sq).exp();
        kernel.push(w);
        sum += w;
    }
    let inv_sum = 1.0 / sum;
    kernel.into_iter().map(|w| (w * inv_sum) as f32).collect()
}

/// Apply OpenCV-compatible `ADAPTIVE_THRESH_GAUSSIAN_C | THRESH_BINARY_INV` with replicated borders.
pub fn adaptive_threshold_gaussian_inv(gray: &GrayImage, block_size: u32, c: i32) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    let b = (block_size.max(3) | 1) as usize;
    let r = (b / 2) as isize;
    let wu = w as usize;
    let hu = h as usize;
    let wi = wu as isize - 1;
    let hi = hu as isize - 1;
    let raw = gray.as_raw();
    let kernel = opencv_gaussian_kernel_1d(b);
    let parallel = allow_nested_parallel(wu.saturating_mul(hu));

    // Horizontal separable Gaussian pass (replicated borders).
    let mut horiz = vec![0.0_f32; wu * hu];
    let horiz_row = |src_row: &[u8], dst_row: &mut [f32]| {
        let ru = r as usize;
        let interior_end = wu.saturating_sub(ru);
        for (x, slot) in dst_row.iter_mut().enumerate() {
            let mut acc = 0.0_f32;
            if x >= ru && x < interior_end {
                let base = x - ru;
                for (k, &kw) in kernel.iter().enumerate() {
                    acc += kw * f32::from(src_row[base + k]);
                }
            } else {
                let xi = x as isize;
                for (k, &kw) in kernel.iter().enumerate() {
                    let sx = (xi + k as isize - r).clamp(0, wi) as usize;
                    acc += kw * f32::from(src_row[sx]);
                }
            }
            *slot = acc;
        }
    };
    if parallel {
        horiz
            .par_chunks_exact_mut(wu)
            .zip(raw.par_chunks_exact(wu))
            .for_each(|(dst_row, src_row)| horiz_row(src_row, dst_row));
    } else {
        horiz
            .chunks_exact_mut(wu)
            .zip(raw.chunks_exact(wu))
            .for_each(|(dst_row, src_row)| horiz_row(src_row, dst_row));
    }

    // Vertical pass + THRESH_BINARY_INV (`src <= round(mean) - c`), reusing scratch per thread.
    let mut out = vec![0u8; wu * hu];
    let c_i64 = i64::from(c);
    let vert_row = |y: usize, src_row: &[u8], out_row: &mut [u8], row_acc: &mut [f32]| {
        let yi = y as isize;
        row_acc.fill(0.0);
        for (k, &kw) in kernel.iter().enumerate() {
            let sy = (yi + k as isize - r).clamp(0, hi) as usize;
            let h_row = &horiz[sy * wu..(sy + 1) * wu];
            for (acc, &hv) in row_acc.iter_mut().zip(h_row.iter()) {
                *acc += kw * hv;
            }
        }
        for ((&mean_f, &px), dst) in row_acc.iter().zip(src_row.iter()).zip(out_row.iter_mut()) {
            let mean = mean_f.round().clamp(0.0, 255.0) as i64;
            *dst = if i64::from(px) <= mean - c_i64 {
                255
            } else {
                0
            };
        }
    };
    if parallel {
        out.par_chunks_exact_mut(wu)
            .zip(raw.par_chunks_exact(wu))
            .enumerate()
            .for_each_init(
                || vec![0.0_f32; wu],
                |row_acc, (y, (out_row, src_row))| vert_row(y, src_row, out_row, row_acc),
            );
    } else {
        let mut row_acc = vec![0.0_f32; wu];
        out.chunks_exact_mut(wu)
            .zip(raw.chunks_exact(wu))
            .enumerate()
            .for_each(|(y, (out_row, src_row))| vert_row(y, src_row, out_row, &mut row_acc));
    }

    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

fn fast_otsu_level(raw: &[u8]) -> u8 {
    let mut hist = [0u32; 256];
    let (chunks, rem) = raw.as_chunks::<4>();
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut h2 = [0u32; 256];
    let mut h3 = [0u32; 256];
    for ch in chunks {
        h0[usize::from(ch[0])] += 1;
        h1[usize::from(ch[1])] += 1;
        h2[usize::from(ch[2])] += 1;
        h3[usize::from(ch[3])] += 1;
    }
    for i in 0..256 {
        hist[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }
    for &b in rem {
        hist[usize::from(b)] += 1;
    }

    let total = raw.len() as f64;
    if total == 0.0 {
        return 0;
    }
    let mut sum_all = 0.0_f64;
    for (t, &cnt) in hist.iter().enumerate() {
        sum_all += (t as f64) * f64::from(cnt);
    }

    let mut sum_b = 0.0_f64;
    let mut w_b = 0.0_f64;
    let mut max_var = -1.0_f64;
    let mut best = 0u8;
    for (t, &cnt) in hist.iter().enumerate() {
        let c = f64::from(cnt);
        w_b += c;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }
        sum_b += (t as f64) * c;
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let var_between = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if var_between > max_var {
            max_var = var_between;
            best = t as u8;
        }
    }
    best
}

/// Compute Otsu threshold and write binary image into `out`.
pub(crate) fn otsu_threshold_into(gray: &GrayImage, invert: bool, out: &mut Vec<u8>) -> u8 {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        out.clear();
        return 0;
    }
    let raw_in = gray.as_raw();
    let thresh = fast_otsu_level(raw_in);
    out.resize(raw_in.len(), 0);
    if allow_nested_parallel(raw_in.len()) {
        out.par_chunks_mut(65_536)
            .zip(raw_in.par_chunks(65_536))
            .for_each(|(dst, src)| {
                if invert {
                    for (d, &p) in dst.iter_mut().zip(src.iter()) {
                        *d = if p <= thresh { 255 } else { 0 };
                    }
                } else {
                    for (d, &p) in dst.iter_mut().zip(src.iter()) {
                        *d = if p > thresh { 255 } else { 0 };
                    }
                }
            });
    } else if invert {
        for (d, &p) in out.iter_mut().zip(raw_in.iter()) {
            *d = if p <= thresh { 255 } else { 0 };
        }
    } else {
        for (d, &p) in out.iter_mut().zip(raw_in.iter()) {
            *d = if p > thresh { 255 } else { 0 };
        }
    }
    thresh
}

/// Compute Otsu threshold and return `(threshold, binary_image)`.
pub fn otsu_threshold(gray: &GrayImage, invert: bool) -> (u8, GrayImage) {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return (0, GrayImage::new(w, h));
    }
    let mut raw = Vec::new();
    let thresh = otsu_threshold_into(gray, invert, &mut raw);
    let img = GrayImage::from_raw(w, h, raw).unwrap_or_else(|| GrayImage::new(w, h));
    (thresh, img)
}

fn bilateral_radius(w: u32, h: u32, d: u32, sigma_color: f32, sigma_space: f32) -> Option<u8> {
    if w == 0
        || h == 0
        || !sigma_color.is_finite()
        || !sigma_space.is_finite()
        || sigma_color <= 0.0
        || sigma_space <= 0.0
        || d == 1
    {
        return None;
    }
    let radius = if d == 0 {
        (sigma_space * 1.5).round().clamp(1.0, f32::from(u8::MAX)) as u8
    } else {
        (d / 2).min(u32::from(u8::MAX)) as u8
    };
    (radius > 0).then_some(radius)
}

struct BilateralKernel {
    radius: usize,
    spatial: Vec<f32>,
    inv_two_sigma_color_sq: f32,
    color_lut_1ch: Option<[f32; 256]>,
}

impl BilateralKernel {
    fn new(radius: u8, sigma_color: f32, sigma_space: f32, single_channel: bool) -> Self {
        let r = usize::from(radius);
        let ri = isize::from(radius);
        let side = 2 * r + 1;
        let inv_two_sigma_space_sq = -0.5 / (sigma_space * sigma_space);
        let mut spatial = Vec::with_capacity(side * side);
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let d2 = (dx * dx + dy * dy) as f32;
                spatial.push((d2 * inv_two_sigma_space_sq).exp());
            }
        }
        let inv_two_sigma_color_sq = -0.5 / (sigma_color * sigma_color);
        let color_lut_1ch = single_channel.then(|| {
            let mut lut = [0.0_f32; 256];
            for (diff, slot) in lut.iter_mut().enumerate() {
                let df = diff as f32;
                *slot = (df * df * inv_two_sigma_color_sq).exp();
            }
            lut
        });
        Self {
            radius: r,
            spatial,
            inv_two_sigma_color_sq,
            color_lut_1ch,
        }
    }
}

fn bilateral_row<const CH: usize>(
    y: usize,
    wu: usize,
    hu: usize,
    raw: &[u8],
    row_out: &mut [u8],
    kernel: &BilateralKernel,
) {
    let r = kernel.radius;
    let ri = r as isize;
    let wi = wu as isize - 1;
    let hi = hu as isize - 1;
    let row_stride = wu * CH;
    let side = 2 * r + 1;

    let src_rows: Vec<&[u8]> = (-ri..=ri)
        .map(|dy| {
            let sy = (y as isize + dy).clamp(0, hi) as usize;
            &raw[sy * row_stride..(sy + 1) * row_stride]
        })
        .collect();
    let center_row = &raw[y * row_stride..(y + 1) * row_stride];

    for x in 0..wu {
        let c_off = x * CH;
        let center = &center_row[c_off..c_off + CH];
        let mut sums = [0.0_f32; CH];
        let mut weight_sum = 0.0_f32;
        let interior = x >= r && x + r < wu;

        for (ky, src_row) in src_rows.iter().enumerate() {
            let sp_row = &kernel.spatial[ky * side..(ky + 1) * side];
            for (kx, &spatial_w) in sp_row.iter().enumerate() {
                let dx = kx as isize - ri;
                let sx = if interior {
                    (x as isize + dx) as usize
                } else {
                    (x as isize + dx).clamp(0, wi) as usize
                };
                let n_off = sx * CH;
                let color_w = if let Some(lut) = &kernel.color_lut_1ch {
                    lut[usize::from(center[0].abs_diff(src_row[n_off]))]
                } else {
                    let mut dist_sq = 0.0_f32;
                    for ch in 0..CH {
                        let d = f32::from(center[ch]) - f32::from(src_row[n_off + ch]);
                        dist_sq += d * d;
                    }
                    (dist_sq * kernel.inv_two_sigma_color_sq).exp()
                };
                let weight = spatial_w * color_w;
                weight_sum += weight;
                for ch in 0..CH {
                    sums[ch] += weight * f32::from(src_row[n_off + ch]);
                }
            }
        }

        let dst = &mut row_out[c_off..c_off + CH];
        for ch in 0..CH {
            dst[ch] = (sums[ch] / weight_sum).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn bilateral_filter_impl<const CH: usize>(
    raw: &[u8],
    w: u32,
    h: u32,
    radius: u8,
    sigma_color: f32,
    sigma_space: f32,
) -> Vec<u8> {
    let wu = w as usize;
    let hu = h as usize;
    let row_stride = wu * CH;
    let kernel = BilateralKernel::new(radius, sigma_color, sigma_space, CH == 1);
    let mut out = vec![0u8; hu * row_stride];

    if allow_nested_parallel(wu.saturating_mul(hu)) {
        out.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row_out)| {
                bilateral_row::<CH>(y, wu, hu, raw, row_out, &kernel);
            });
    } else {
        out.chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, row_out)| {
                bilateral_row::<CH>(y, wu, hu, raw, row_out, &kernel);
            });
    }
    out
}

/// Edge-preserving bilateral filter on an 8-bit grayscale image.
pub fn bilateral_filter(src: &GrayImage, d: u32, sigma_color: f32, sigma_space: f32) -> GrayImage {
    let (w, h) = src.dimensions();
    let Some(radius) = bilateral_radius(w, h, d, sigma_color, sigma_space) else {
        return src.clone();
    };
    let out = bilateral_filter_impl::<1>(src.as_raw(), w, h, radius, sigma_color, sigma_space);
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

/// Edge-preserving bilateral filter on an RGB image.
pub fn bilateral_filter_rgb(
    src: &RgbImage,
    d: u32,
    sigma_color: f32,
    sigma_space: f32,
) -> RgbImage {
    let (w, h) = src.dimensions();
    let Some(radius) = bilateral_radius(w, h, d, sigma_color, sigma_space) else {
        return src.clone();
    };
    let out = bilateral_filter_impl::<3>(src.as_raw(), w, h, radius, sigma_color, sigma_space);
    RgbImage::from_raw(w, h, out).unwrap_or_else(|| RgbImage::new(w, h))
}

/// Apply Gaussian blur to an 8-bit grayscale image.
pub fn gaussian_blur(gray: &GrayImage, sigma: f32) -> GrayImage {
    if gray.width() == 0 || gray.height() == 0 || !sigma.is_finite() || sigma <= 0.0 {
        return gray.clone();
    }
    gaussian_blur_f32(gray, sigma)
}

/// Apply OpenCV's 3x3 Gaussian smoothing (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`, reflect-101 border).
pub(crate) fn gaussian_blur_3x3(gray: &GrayImage) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w < 2 || h < 2 {
        return gray.clone();
    }
    let wu = w as usize;
    let hu = h as usize;
    let raw = gray.as_raw();
    let reflect101 = |i: isize, len: usize| -> usize {
        if i < 0 {
            (-i).min(len as isize - 1) as usize
        } else if i >= len as isize {
            (2 * len as isize - 2 - i).max(0) as usize
        } else {
            i as usize
        }
    };

    let mut horiz = vec![0u16; wu * hu];
    for y in 0..hu {
        let src_row = &raw[y * wu..(y + 1) * wu];
        let dst_row = &mut horiz[y * wu..(y + 1) * wu];
        if wu > 2 {
            dst_row[0] = u16::from(src_row[1]) * 2 + u16::from(src_row[0]) * 2;
            for x in 1..(wu - 1) {
                dst_row[x] = u16::from(src_row[x - 1])
                    + u16::from(src_row[x]) * 2
                    + u16::from(src_row[x + 1]);
            }
            dst_row[wu - 1] = u16::from(src_row[wu - 2]) * 2 + u16::from(src_row[wu - 1]) * 2;
        } else {
            for x in 0..wu {
                let xm = reflect101(x as isize - 1, wu);
                let xp = reflect101(x as isize + 1, wu);
                dst_row[x] =
                    u16::from(src_row[xm]) + u16::from(src_row[x]) * 2 + u16::from(src_row[xp]);
            }
        }
    }

    let mut out = vec![0u8; wu * hu];
    for y in 0..hu {
        let ym = reflect101(y as isize - 1, hu);
        let yp = reflect101(y as isize + 1, hu);
        let r0 = &horiz[ym * wu..(ym + 1) * wu];
        let r1 = &horiz[y * wu..(y + 1) * wu];
        let r2 = &horiz[yp * wu..(yp + 1) * wu];
        let dst_row = &mut out[y * wu..(y + 1) * wu];
        for x in 0..wu {
            let sum = u32::from(r0[x]) + u32::from(r1[x]) * 2 + u32::from(r2[x]);
            dst_row[x] = ((sum + 8) >> 4).min(255) as u8;
        }
    }
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| gray.clone())
}

/// Run OpenCV-compatible L1 3x3 Sobel Canny edge detection without implicit extra blur.
pub fn canny(gray: &GrayImage, low_threshold: f32, high_threshold: f32) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    let low_f = if low_threshold.is_finite() {
        low_threshold.max(1e-5)
    } else {
        1e-5
    };
    let high_f = if high_threshold.is_finite() {
        high_threshold.max(low_f)
    } else {
        low_f
    };
    let low = low_f.floor() as i32;
    let high = high_f.floor() as i32;

    let wu = w as usize;
    let hu = h as usize;
    let raw = gray.as_raw();
    let wi = wu as isize - 1;
    let hi = hu as isize - 1;
    let pad_w = wu + 2;
    let pad_h = hu + 2;

    let mut gx = vec![0i32; wu * hu];
    let mut gy = vec![0i32; wu * hu];
    // 1-pixel zero-padded magnitude ring matches OpenCV `cv::Canny` border NMS semantics.
    let mut mag = vec![0i32; pad_w * pad_h];

    let sample = |x: isize, y: isize| -> i32 {
        i32::from(raw[y.clamp(0, hi) as usize * wu + x.clamp(0, wi) as usize])
    };
    for y in 0..hu {
        let yi = y as isize;
        let mag_row = (y + 1) * pad_w + 1;
        for x in 0..wu {
            let xi = x as isize;
            let idx = y * wu + x;
            let dx = if x > 0 && x + 1 < wu && y > 0 && y + 1 < hu {
                let r0 = &raw[(y - 1) * wu..];
                let r1 = &raw[y * wu..];
                let r2 = &raw[(y + 1) * wu..];
                (i32::from(r0[x + 1]) - i32::from(r0[x - 1]))
                    + 2 * (i32::from(r1[x + 1]) - i32::from(r1[x - 1]))
                    + (i32::from(r2[x + 1]) - i32::from(r2[x - 1]))
            } else {
                (sample(xi + 1, yi - 1) - sample(xi - 1, yi - 1))
                    + 2 * (sample(xi + 1, yi) - sample(xi - 1, yi))
                    + (sample(xi + 1, yi + 1) - sample(xi - 1, yi + 1))
            };
            let dy = if x > 0 && x + 1 < wu && y > 0 && y + 1 < hu {
                let r0 = &raw[(y - 1) * wu..];
                let r2 = &raw[(y + 1) * wu..];
                (i32::from(r2[x - 1]) + 2 * i32::from(r2[x]) + i32::from(r2[x + 1]))
                    - (i32::from(r0[x - 1]) + 2 * i32::from(r0[x]) + i32::from(r0[x + 1]))
            } else {
                (sample(xi - 1, yi + 1) + 2 * sample(xi, yi + 1) + sample(xi + 1, yi + 1))
                    - (sample(xi - 1, yi - 1) + 2 * sample(xi, yi - 1) + sample(xi + 1, yi - 1))
            };
            gx[idx] = dx;
            gy[idx] = dy;
            mag[mag_row + x] = dx.abs() + dy.abs();
        }
    }

    // State map matches OpenCV convention: 0 = weak candidate, 1 = suppressed (incl. outer 1px sentinel), 2 = strong edge.
    let mut state = vec![1u8; pad_w * pad_h];
    let mut stack: Vec<usize> = Vec::with_capacity((wu * hu) / 16);
    const CANNY_SHIFT: i32 = 15;
    const TG22: i64 = 13_573; // round(tan(22.5 deg) * (1 << 15))
    const TG67: i64 = 79_109; // TG22 + (2 << 15) = tan(67.5 deg) * (1 << 15)

    for y in 0..hu {
        let pad_row = (y + 1) * pad_w + 1;
        for x in 0..wu {
            let idx = y * wu + x;
            let pidx = pad_row + x;
            let m = mag[pidx];
            if m <= low {
                continue;
            }
            let xs = gx[idx];
            let ys = gy[idx];
            let tg22x = i64::from(xs.abs()) * TG22;
            let tg67x = i64::from(xs.abs()) * TG67;
            let ay = i64::from(ys.abs()) << CANNY_SHIFT;

            let is_peak = if ay < tg22x {
                m > mag[pidx - 1] && m >= mag[pidx + 1]
            } else if ay > tg67x {
                m > mag[pidx - pad_w] && m >= mag[pidx + pad_w]
            } else if (xs ^ ys) < 0 {
                m > mag[pidx - pad_w + 1] && m > mag[pidx + pad_w - 1]
            } else {
                m > mag[pidx - pad_w - 1] && m > mag[pidx + pad_w + 1]
            };

            if is_peak {
                if m > high {
                    state[pidx] = 2;
                    stack.push(pidx);
                } else {
                    state[pidx] = 0;
                }
            }
        }
    }

    while let Some(pidx) = stack.pop() {
        let neighbors = [
            pidx - pad_w - 1,
            pidx - pad_w,
            pidx - pad_w + 1,
            pidx - 1,
            pidx + 1,
            pidx + pad_w - 1,
            pidx + pad_w,
            pidx + pad_w + 1,
        ];
        for nidx in neighbors {
            if state[nidx] == 0 {
                state[nidx] = 2;
                stack.push(nidx);
            }
        }
    }

    let mut out = vec![0u8; wu * hu];
    for y in 0..hu {
        let src_row = &state[(y + 1) * pad_w + 1..(y + 1) * pad_w + 1 + wu];
        let dst_row = &mut out[y * wu..(y + 1) * wu];
        for (dst, &s) in dst_row.iter_mut().zip(src_row) {
            if s == 2 {
                *dst = 255;
            }
        }
    }
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn brute_adaptive_mean_inv(gray: &GrayImage, block_size: u32, c: i32) -> GrayImage {
        let (w, h) = gray.dimensions();
        let b = (block_size.max(3) | 1) as isize;
        let r = b / 2;
        let area = (b * b) as i64;
        let half = area / 2;
        let wi = w as isize - 1;
        let hi = h as isize - 1;
        GrayImage::from_fn(w, h, |x, y| {
            let mut sum = 0i64;
            for dy in -r..=r {
                let sy = (y as isize + dy).clamp(0, hi) as u32;
                for dx in -r..=r {
                    let sx = (x as isize + dx).clamp(0, wi) as u32;
                    sum += i64::from(gray.get_pixel(sx, sy)[0]);
                }
            }
            let mean = (sum + half) / area;
            let px = i64::from(gray.get_pixel(x, y)[0]);
            Luma([if px <= mean - i64::from(c) { 255 } else { 0 }])
        })
    }

    #[test]
    fn adaptive_threshold_and_otsu_match_reference_across_edge_sizes() {
        for (w, h) in [(1, 1), (4, 5), (17, 13), (45, 33)] {
            let gray = GrayImage::from_fn(w, h, |x, y| {
                Luma([((x * 41 + y * 29 + (x ^ y) * 13) % 256) as u8])
            });
            for (b, c) in [(3, 0), (5, 4), (15, 10), (15, -5)] {
                assert_eq!(
                    adaptive_threshold_mean_inv(&gray, b, c),
                    brute_adaptive_mean_inv(&gray, b, c),
                    "adaptive mismatch {w}x{h} b={b} c={c}"
                );
            }
            let large_got = adaptive_threshold_large_block(&gray, 5, 4);
            assert_eq!(large_got, brute_adaptive_mean_inv(&gray, 5, 4));

            let (th, inv_img) = otsu_threshold(&gray, true);
            let mut sum_check = 0usize;
            for (&p, &out) in gray.as_raw().iter().zip(inv_img.as_raw().iter()) {
                assert_eq!(out, if p <= th { 255 } else { 0 });
                sum_check += usize::from(out > 0);
            }
            assert!(sum_check <= gray.as_raw().len());
        }

        let uniform = GrayImage::from_pixel(11, 7, Luma([128]));
        let (th, img) = otsu_threshold(&uniform, false);
        assert_eq!(th, 0);
        assert!(img.as_raw().iter().all(|&p| p == 255));
    }

    #[test]
    fn adaptive_threshold_handles_large_c_extrema_and_overflow_bounds() {
        let gray = GrayImage::from_fn(29, 19, |x, y| {
            Luma([((x * 31 + y * 47 + (x ^ y) * 11) % 256) as u8])
        });
        for (b, c) in [
            (15, i32::MIN),
            (15, i32::MAX),
            (201, 60_000),
            (201, -60_000),
            (2047, 1000),
            (2047, i32::MAX),
            (2047, i32::MIN),
            (2049, 10),
        ] {
            let expected = adaptive_threshold_large_block(&gray, b, c);
            let actual = adaptive_threshold_mean_inv(&gray, b, c);
            assert_eq!(actual, expected, "mismatch for block_size={b} c={c}");
        }
    }

    #[test]
    fn adaptive_band_rolling_u32_ignores_zero_dimensions_without_panicking() {
        let mut dst = Vec::new();
        adaptive_band_rolling_u32(
            &[],
            &mut dst,
            AdaptiveBandParams {
                wu: 0,
                hu: 4,
                y0: 0,
                r: 1,
                b: 3,
                c: 0,
            },
        );
        adaptive_band_rolling_u32(
            &[],
            &mut dst,
            AdaptiveBandParams {
                wu: 4,
                hu: 0,
                y0: 0,
                r: 1,
                b: 3,
                c: 0,
            },
        );
    }

    #[test]
    fn rgb_to_gray_matches_opencv_15bit_fixed_point_weights() {
        let mut rgb = RgbImage::new(4, 1);
        rgb.put_pixel(0, 0, image::Rgb([124, 136, 128]));
        rgb.put_pixel(1, 0, image::Rgb([0, 12, 4]));
        rgb.put_pixel(2, 0, image::Rgb([223, 235, 227]));
        rgb.put_pixel(3, 0, image::Rgb([181, 193, 185]));
        let gray = rgb_to_gray(&rgb);
        assert_eq!(gray.as_raw(), &[132, 8, 231, 189]);

        let ramp = RgbImage::from_fn(256, 1, |x, _| {
            let v = x as u8;
            image::Rgb([v, v, v])
        });
        let gray_ramp = rgb_to_gray(&ramp);
        for v in 0..=255u8 {
            assert_eq!(gray_ramp.get_pixel(u32::from(v), 0)[0], v);
        }
    }

    #[test]
    fn canny_preserves_strong_edges_on_outer_image_border() {
        let mut gray = GrayImage::new(10, 10);
        for y in 0..10 {
            gray.put_pixel(0, y, Luma([100]));
            gray.put_pixel(1, y, Luma([200]));
            gray.put_pixel(2, y, Luma([100]));
        }
        let edges = canny(&gray, 50.0, 150.0);
        for y in 0..10 {
            assert_eq!(edges.get_pixel(0, y)[0], 255, "left border y={y}");
            assert_eq!(edges.get_pixel(1, y)[0], 0, "ridge center y={y}");
            assert_eq!(edges.get_pixel(2, y)[0], 255, "inner slope y={y}");
        }

        // Tiny strips (2x3, 3x1, 1x1) also run cleanly matching OpenCV cv::Canny.
        let mut strip = GrayImage::new(2, 3);
        for y in 0..3 {
            strip.put_pixel(0, y, Luma([0]));
            strip.put_pixel(1, y, Luma([255]));
        }
        let strip_edges = canny(&strip, 50.0, 150.0);
        assert_eq!(strip_edges.dimensions(), (2, 3));
        assert!(strip_edges.as_raw().contains(&255));
        assert_eq!(canny(&GrayImage::new(1, 1), 50.0, 150.0).as_raw(), &[0]);
    }

    #[test]
    fn adaptive_threshold_gaussian_inv_detects_dark_ink_and_handles_empty() {
        assert_eq!(
            adaptive_threshold_gaussian_inv(&GrayImage::new(0, 0), 25, 18).dimensions(),
            (0, 0)
        );
        // Flat image: pixel == mean > mean - 18 -> all 0.
        let flat = GrayImage::from_pixel(64, 64, Luma([220]));
        let flat_out = adaptive_threshold_gaussian_inv(&flat, 25, 18);
        assert!(flat_out.as_raw().iter().all(|&v| v == 0));

        // Extreme c values must never overflow i32 (`mean - c` evaluated in i64).
        let max_c = adaptive_threshold_gaussian_inv(&flat, 5, i32::MAX);
        assert!(max_c.as_raw().iter().all(|&v| v == 0));
        let min_c = adaptive_threshold_gaussian_inv(&flat, 5, i32::MIN);
        assert!(min_c.as_raw().iter().all(|&v| v == 255));

        // Dark 4px bar on light paper -> bar pixels become 255, distant background stays 0.
        let mut page = GrayImage::from_pixel(80, 80, Luma([240]));
        for y in 36..40 {
            for x in 20..60 {
                page.put_pixel(x, y, Luma([30]));
            }
        }
        let bin = adaptive_threshold_gaussian_inv(&page, 25, 18);
        assert_eq!(bin.get_pixel(40, 38)[0], 255);
        assert_eq!(bin.get_pixel(5, 5)[0], 0);

        // Brute-force 2D separable Gaussian reference parity for small (3, 7) and larger (11) kernels.
        let mut pattern = GrayImage::new(29, 23);
        for y in 0..23u32 {
            for x in 0..29u32 {
                let v = ((x * 37 + y * 53 + (x ^ y) * 19) % 256) as u8;
                pattern.put_pixel(x, y, Luma([v]));
            }
        }
        for &b in &[3u32, 7, 11] {
            let k = opencv_gaussian_kernel_1d(b as usize);
            let r = (b / 2) as isize;
            let got = adaptive_threshold_gaussian_inv(&pattern, b, 10);
            for y in 0..23usize {
                for x in 0..29usize {
                    let mut sum = 0.0_f64;
                    for (ky, &wy) in k.iter().enumerate() {
                        let sy = (y as isize + ky as isize - r).clamp(0, 22) as u32;
                        let mut hsum = 0.0_f64;
                        for (kx, &wx) in k.iter().enumerate() {
                            let sx = (x as isize + kx as isize - r).clamp(0, 28) as u32;
                            hsum += f64::from(wx) * f64::from(pattern.get_pixel(sx, sy)[0]);
                        }
                        sum += f64::from(wy) * hsum;
                    }
                    let expected = if i64::from(pattern.get_pixel(x as u32, y as u32)[0])
                        <= sum.round().clamp(0.0, 255.0) as i64 - 10
                    {
                        255
                    } else {
                        0
                    };
                    assert_eq!(
                        got.get_pixel(x as u32, y as u32)[0],
                        expected,
                        "mismatch at ({x},{y}) for block_size={b}"
                    );
                }
            }
        }
    }
}
