use image::GrayImage;
use rayon::prelude::*;

use super::PARALLEL_PIXEL_THRESHOLD;

struct DtScratch {
    line_in: Vec<f64>,
    line_out: Vec<f64>,
    v: Vec<usize>,
    z: Vec<f64>,
}

impl DtScratch {
    fn new(line_len: usize, out_len: usize) -> Self {
        Self {
            line_in: vec![0.0_f64; line_len],
            line_out: vec![0.0_f64; out_len],
            v: vec![0usize; line_len],
            z: vec![0.0_f64; line_len + 1],
        }
    }
}

fn distance_transform_1d(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let Some(first) = f.iter().position(|val| val.is_finite()) else {
        out.fill(f64::INFINITY);
        return;
    };

    let mut k = 0usize;
    v[0] = first;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for (q, &fq) in f.iter().enumerate().skip(first + 1) {
        if !fq.is_finite() {
            continue;
        }
        loop {
            let p = v[k];
            let s = ((fq + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * (q - p) as f64);
            if s <= z[k] {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut k = 0usize;
    for (q, dst) in out.iter_mut().enumerate().take(n) {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        *dst = d * d + f[v[k]];
    }
}

fn dt_column(x: usize, col_out: &mut [f64], raw: &[u8], wu: usize, scratch: &mut DtScratch) {
    for (y, dst) in scratch.line_in.iter_mut().enumerate() {
        *dst = if raw[y * wu + x] == 0 {
            0.0
        } else {
            f64::INFINITY
        };
    }
    distance_transform_1d(&scratch.line_in, col_out, &mut scratch.v, &mut scratch.z);
}

fn dt_row(y: usize, row_out: &mut [f32], col_sq: &[f64], hu: usize, scratch: &mut DtScratch) {
    for (x, dst) in scratch.line_in.iter_mut().enumerate() {
        *dst = col_sq[x * hu + y];
    }
    distance_transform_1d(
        &scratch.line_in,
        &mut scratch.line_out,
        &mut scratch.v,
        &mut scratch.z,
    );
    for (dst, &d2) in row_out.iter_mut().zip(scratch.line_out.iter()) {
        *dst = d2.sqrt() as f32;
    }
}

/// Compute exact L2 Euclidean distance transform (`O(W*H)`) from nonzero pixels to nearest zero pixel.
pub fn distance_transform_l2(binary: &GrayImage) -> Vec<f32> {
    let (w, h) = binary.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    let wu = w as usize;
    let hu = h as usize;
    let raw = binary.as_raw();
    let parallel = wu.saturating_mul(hu) >= PARALLEL_PIXEL_THRESHOLD;
    let has_bg = if parallel {
        raw.par_iter().any(|&px| px == 0)
    } else {
        raw.contains(&0)
    };

    if !has_bg {
        let mut out = vec![0.0_f32; wu * hu];
        let fill_row = |(y, row): (usize, &mut [f32])| {
            let dy = (y + 1).min(hu - y);
            for (x, val) in row.iter_mut().enumerate() {
                let dx = (x + 1).min(wu - x);
                *val = dx.min(dy) as f32;
            }
        };
        if parallel {
            out.par_chunks_exact_mut(wu).enumerate().for_each(fill_row);
        } else {
            out.chunks_exact_mut(wu).enumerate().for_each(fill_row);
        }
        return out;
    }

    // Store column pass output transposed (`col_sq[x * hu + y]`) so both passes write contiguous slices.
    let mut col_sq = vec![0.0_f64; wu * hu];
    let mut out = vec![0.0_f32; wu * hu];

    if parallel {
        col_sq.par_chunks_exact_mut(hu).enumerate().for_each_init(
            || DtScratch::new(hu, 0),
            |scratch, (x, col_out)| dt_column(x, col_out, raw, wu, scratch),
        );
        out.par_chunks_exact_mut(wu).enumerate().for_each_init(
            || DtScratch::new(wu, wu),
            |scratch, (y, row_out)| dt_row(y, row_out, &col_sq, hu, scratch),
        );
    } else {
        let mut col_scratch = DtScratch::new(hu, 0);
        for (x, col_out) in col_sq.chunks_exact_mut(hu).enumerate() {
            dt_column(x, col_out, raw, wu, &mut col_scratch);
        }
        let mut row_scratch = DtScratch::new(wu, wu);
        for (y, row_out) in out.chunks_exact_mut(wu).enumerate() {
            dt_row(y, row_out, &col_sq, hu, &mut row_scratch);
        }
    }

    out
}
