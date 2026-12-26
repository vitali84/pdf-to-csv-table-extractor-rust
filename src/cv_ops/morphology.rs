use image::GrayImage;
use rayon::prelude::*;

use super::PARALLEL_PIXEL_THRESHOLD;

const VERTICAL_BAND_ROWS: usize = 64;

/// Morphological structuring element geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelShape {
    Rect,
    Ellipse,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MorphOp {
    Erode,
    Dilate,
}

#[inline]
fn allow_nested_parallel(pixel_count: usize) -> bool {
    pixel_count >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none()
}

#[inline]
fn combine_byte(a: u8, b: u8, is_dilate: bool) -> u8 {
    if is_dilate { a.max(b) } else { a.min(b) }
}

#[inline]
fn combine_row(a: &[u8], b: &[u8], dst: &mut [u8], is_dilate: bool) {
    if is_dilate {
        for ((&av, &bv), out) in a.iter().zip(b.iter()).zip(dst.iter_mut()) {
            *out = av.max(bv);
        }
    } else {
        for ((&av, &bv), out) in a.iter().zip(b.iter()).zip(dst.iter_mut()) {
            *out = av.min(bv);
        }
    }
}

#[inline]
fn combine_row_3(a: &[u8], b: &[u8], c: &[u8], dst: &mut [u8], is_dilate: bool) {
    if is_dilate {
        for (((&av, &bv), &cv), out) in a.iter().zip(b.iter()).zip(c.iter()).zip(dst.iter_mut()) {
            *out = av.max(bv).max(cv);
        }
    } else {
        for (((&av, &bv), &cv), out) in a.iter().zip(b.iter()).zip(c.iter()).zip(dst.iter_mut()) {
            *out = av.min(bv).min(cv);
        }
    }
}

#[inline]
fn combine_row_inplace(acc: &mut [u8], src: &[u8], is_dilate: bool) {
    if is_dilate {
        for (a, &b) in acc.iter_mut().zip(src.iter()) {
            *a = (*a).max(b);
        }
    } else {
        for (a, &b) in acc.iter_mut().zip(src.iter()) {
            *a = (*a).min(b);
        }
    }
}

struct HorizScratch {
    padded: Vec<u8>,
    prefix: Vec<u8>,
    suffix: Vec<u8>,
}

impl HorizScratch {
    fn new(wu: usize, kw: usize) -> Self {
        let padded_len = if kw >= 4 {
            (wu + kw - 1).div_ceil(kw) * kw
        } else {
            0
        };
        Self {
            padded: vec![0; padded_len],
            prefix: vec![0; padded_len],
            suffix: vec![0; padded_len],
        }
    }
}

#[inline]
fn row_is_uniform_byte(row: &[u8], val: u8) -> bool {
    let word_target = u64::from_ne_bytes([val; 8]);
    let (chunks, rem) = row.as_chunks::<8>();
    chunks
        .iter()
        .all(|&ch| u64::from_ne_bytes(ch) == word_target)
        && rem.iter().all(|&b| b == val)
}

/// Apply 1-D horizontal box erosion/dilation using OpenCV anchor (`kw / 2`) and identity border.
fn morph_horiz_row(
    src: &[u8],
    dst: &mut [u8],
    kw: usize,
    is_dilate: bool,
    scratch: &mut HorizScratch,
) {
    let wu = src.len();
    if wu == 0 || kw <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    if row_is_uniform_byte(src, 0) {
        dst.fill(0);
        return;
    }
    if row_is_uniform_byte(src, 255) {
        dst.fill(255);
        return;
    }
    if kw == 2 {
        dst[0] = src[0];
        for x in 1..wu {
            dst[x] = combine_byte(src[x - 1], src[x], is_dilate);
        }
        return;
    }
    if kw == 3 {
        if wu == 1 {
            dst[0] = src[0];
            return;
        }
        dst[0] = combine_byte(src[0], src[1], is_dilate);
        if is_dilate {
            for x in 1..wu - 1 {
                dst[x] = src[x - 1].max(src[x]).max(src[x + 1]);
            }
        } else {
            for x in 1..wu - 1 {
                dst[x] = src[x - 1].min(src[x]).min(src[x + 1]);
            }
        }
        dst[wu - 1] = combine_byte(src[wu - 2], src[wu - 1], is_dilate);
        return;
    }

    // Padded van Herk / Gil-Werman: 3 branchless linear scans per row regardless of `kw`.
    let anchor = kw / 2;
    let id = if is_dilate { 0u8 } else { 255u8 };
    let padded_len = (wu + kw - 1).div_ceil(kw) * kw;
    if scratch.padded.len() < padded_len {
        scratch.padded.resize(padded_len, id);
        scratch.prefix.resize(padded_len, id);
        scratch.suffix.resize(padded_len, id);
    }

    let padded = &mut scratch.padded[..padded_len];
    padded[..anchor].fill(id);
    padded[anchor..anchor + wu].copy_from_slice(src);
    padded[anchor + wu..].fill(id);

    let prefix = &mut scratch.prefix[..padded_len];
    let suffix = &mut scratch.suffix[..padded_len];
    for ((p_blk, s_blk), in_blk) in prefix
        .chunks_exact_mut(kw)
        .zip(suffix.chunks_exact_mut(kw))
        .zip(padded.chunks_exact(kw))
    {
        let mut p_acc = in_blk[0];
        p_blk[0] = p_acc;
        for i in 1..kw {
            p_acc = combine_byte(p_acc, in_blk[i], is_dilate);
            p_blk[i] = p_acc;
        }
        let mut s_acc = in_blk[kw - 1];
        s_blk[kw - 1] = s_acc;
        for i in (0..kw - 1).rev() {
            s_acc = combine_byte(s_acc, in_blk[i], is_dilate);
            s_blk[i] = s_acc;
        }
    }

    combine_row(&suffix[..wu], &prefix[kw - 1..kw - 1 + wu], dst, is_dilate);
}

/// Apply vertical box morphology over band rows `[y0 .. y0 + band_h)` into `dst_band`.
fn morph_vert_band(
    src: &[u8],
    dst_band: &mut [u8],
    wu: usize,
    hu: usize,
    kh: usize,
    is_dilate: bool,
    y0: usize,
) {
    if wu == 0 || dst_band.is_empty() {
        return;
    }
    let band_h = dst_band.len() / wu;
    let y1 = y0 + band_h;
    if kh <= 1 {
        dst_band.copy_from_slice(&src[y0 * wu..y1 * wu]);
        return;
    }
    if kh == 2 {
        for ry in 0..band_h {
            let y = y0 + ry;
            let out_row = &mut dst_band[ry * wu..(ry + 1) * wu];
            if y == 0 {
                out_row.copy_from_slice(&src[..wu]);
            } else {
                combine_row(
                    &src[(y - 1) * wu..y * wu],
                    &src[y * wu..(y + 1) * wu],
                    out_row,
                    is_dilate,
                );
            }
        }
        return;
    }
    if kh == 3 {
        if hu == 1 {
            dst_band.copy_from_slice(&src[..wu]);
            return;
        }
        for ry in 0..band_h {
            let y = y0 + ry;
            let out_row = &mut dst_band[ry * wu..(ry + 1) * wu];
            if y == 0 {
                combine_row(&src[..wu], &src[wu..2 * wu], out_row, is_dilate);
            } else if y + 1 == hu {
                combine_row(
                    &src[(hu - 2) * wu..(hu - 1) * wu],
                    &src[(hu - 1) * wu..hu * wu],
                    out_row,
                    is_dilate,
                );
            } else {
                combine_row_3(
                    &src[(y - 1) * wu..y * wu],
                    &src[y * wu..(y + 1) * wu],
                    &src[(y + 1) * wu..(y + 2) * wu],
                    out_row,
                    is_dilate,
                );
            }
        }
        return;
    }

    // Row-major tiled vertical van Herk over logical rows padded with identity (`0` / `255`).
    let anchor = kh / 2;
    let id = if is_dilate { 0u8 } else { 255u8 };
    let logical_row = |ly: usize| -> Option<&[u8]> {
        (ly >= anchor && ly < anchor + hu).then(|| {
            let sy = ly - anchor;
            &src[sy * wu..(sy + 1) * wu]
        })
    };

    let mut suffix_block = vec![id; kh * wu];
    let mut prefix_row = vec![id; wu];
    let first_block = y0 / kh;
    let last_block = (y1 - 1) / kh;

    for b in first_block..=last_block {
        let base = b * kh;
        let last_r = kh - 1;
        if let Some(sr) = logical_row(base + last_r) {
            suffix_block[last_r * wu..(last_r + 1) * wu].copy_from_slice(sr);
        } else {
            suffix_block[last_r * wu..(last_r + 1) * wu].fill(id);
        }
        for r in (0..last_r).rev() {
            let (curr_slot, next_slot) = suffix_block.split_at_mut((r + 1) * wu);
            let dst_slot = &mut curr_slot[r * wu..(r + 1) * wu];
            let next_row = &next_slot[..wu];
            if let Some(sr) = logical_row(base + r) {
                combine_row(sr, next_row, dst_slot, is_dilate);
            } else {
                dst_slot.copy_from_slice(next_row);
            }
        }

        if base >= y0 && base < y1 {
            let loc = (base - y0) * wu;
            dst_band[loc..loc + wu].copy_from_slice(&suffix_block[..wu]);
        }

        let next_base = (b + 1) * kh;
        let max_r = (y1.saturating_sub(base + 1)).min(kh - 1);
        for r in 0..max_r {
            let y = base + 1 + r;
            let ly = next_base + r;
            if r == 0 {
                if let Some(sr) = logical_row(ly) {
                    prefix_row.copy_from_slice(sr);
                } else {
                    prefix_row.fill(id);
                }
            } else if let Some(sr) = logical_row(ly) {
                combine_row_inplace(&mut prefix_row, sr, is_dilate);
            }
            if y >= y0 {
                let loc = (y - y0) * wu;
                combine_row(
                    &suffix_block[(r + 1) * wu..(r + 2) * wu],
                    &prefix_row,
                    &mut dst_band[loc..loc + wu],
                    is_dilate,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn morph_rect_into(
    src: &[u8],
    w: u32,
    h: u32,
    kw: usize,
    kh: usize,
    is_dilate: bool,
    out: &mut Vec<u8>,
    tmp: &mut Vec<u8>,
) {
    let wu = w as usize;
    let hu = h as usize;
    let len = wu * hu;
    if len == 0 {
        out.clear();
        return;
    }
    if kw == 0 || kh == 0 || (kw == 1 && kh == 1) {
        out.resize(len, 0);
        out.copy_from_slice(&src[..len]);
        return;
    }

    let parallel = allow_nested_parallel(len);
    let vert_src: &[u8] = if kw > 1 {
        let h_dst = if kh <= 1 {
            out.resize(len, 0);
            &mut out[..len]
        } else {
            tmp.resize(len, 0);
            &mut tmp[..len]
        };
        if parallel {
            h_dst
                .par_chunks_exact_mut(wu)
                .zip(src[..len].par_chunks_exact(wu))
                .for_each_init(
                    || HorizScratch::new(wu, kw),
                    |scratch, (dst_row, src_row)| {
                        morph_horiz_row(src_row, dst_row, kw, is_dilate, scratch);
                    },
                );
        } else {
            let mut scratch = HorizScratch::new(wu, kw);
            for (dst_row, src_row) in h_dst.chunks_exact_mut(wu).zip(src[..len].chunks_exact(wu)) {
                morph_horiz_row(src_row, dst_row, kw, is_dilate, &mut scratch);
            }
        }
        if kh <= 1 {
            return;
        }
        &tmp[..len]
    } else {
        &src[..len]
    };

    out.resize(len, 0);
    if parallel {
        // Align parallel bands to block multiples of `kh` when `kh >= 4`.
        let band_rows = if kh <= 3 {
            VERTICAL_BAND_ROWS
        } else {
            (VERTICAL_BAND_ROWS.div_ceil(kh).max(1)) * kh
        };
        out.par_chunks_mut(band_rows * wu)
            .enumerate()
            .for_each(|(band_idx, dst_band)| {
                morph_vert_band(
                    vert_src,
                    dst_band,
                    wu,
                    hu,
                    kh,
                    is_dilate,
                    band_idx * band_rows,
                );
            });
    } else {
        morph_vert_band(vert_src, &mut out[..len], wu, hu, kh, is_dilate, 0);
    }
}

fn morph_rect(img: &GrayImage, kw: usize, kh: usize, op: MorphOp) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut out = Vec::new();
    let mut tmp = Vec::new();
    morph_rect_into(
        img.as_raw(),
        w,
        h,
        kw,
        kh,
        op == MorphOp::Dilate,
        &mut out,
        &mut tmp,
    );
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

fn ellipse_row_spans(kw: usize, kh: usize) -> Vec<(isize, isize, isize)> {
    let rx = (kw / 2) as isize;
    let ry = (kh / 2) as isize;
    let mut spans = Vec::with_capacity(kh);
    for ky in 0..kh as isize {
        let dy = ky - ry;
        let dx = if ry == 0 {
            rx
        } else {
            let ratio = ((ry * ry - dy * dy) as f64) / ((ry * ry) as f64);
            ((rx as f64) * ratio.max(0.0).sqrt()).round() as isize
        };
        let x_start = (rx - dx).max(0) - rx;
        let x_end = (rx + dx).min(kw as isize - 1) - rx;
        if x_start <= x_end {
            spans.push((dy, x_start, x_end));
        }
    }
    spans
}

fn morph_ellipse_row(
    y: usize,
    wu: usize,
    hu: usize,
    is_dilate: bool,
    spans: &[(isize, isize, isize)],
    src: &[u8],
    row_out: &mut [u8],
) {
    let wi = wu as isize;
    let hi = hu as isize;
    let yi = y as isize;
    for (x, dst_px) in row_out.iter_mut().enumerate() {
        let xi = x as isize;
        let mut best = if is_dilate { 0u8 } else { 255u8 };
        for &(dy, dx_start, dx_end) in spans {
            let sy = yi + dy;
            if sy < 0 || sy >= hi {
                continue;
            }
            let x0 = (xi + dx_start).max(0) as usize;
            let x1 = (xi + dx_end).min(wi - 1) as usize;
            if x0 > x1 {
                continue;
            }
            let row_in = &src[(sy as usize) * wu..];
            for &v in &row_in[x0..=x1] {
                best = if is_dilate { best.max(v) } else { best.min(v) };
            }
        }
        *dst_px = best;
    }
}

fn morph_ellipse(img: &GrayImage, kw: usize, kh: usize, op: MorphOp) -> GrayImage {
    let (w, h) = img.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let is_dilate = op == MorphOp::Dilate;
    let spans = ellipse_row_spans(kw, kh);
    let src = img.as_raw();
    let mut out = vec![0u8; wu * hu];

    if allow_nested_parallel(wu.saturating_mul(hu)) {
        out.par_chunks_exact_mut(wu)
            .enumerate()
            .for_each(|(y, row_out)| {
                morph_ellipse_row(y, wu, hu, is_dilate, &spans, src, row_out);
            });
    } else {
        out.chunks_exact_mut(wu)
            .enumerate()
            .for_each(|(y, row_out)| {
                morph_ellipse_row(y, wu, hu, is_dilate, &spans, src, row_out);
            });
    }
    GrayImage::from_raw(w, h, out).unwrap_or_else(|| GrayImage::new(w, h))
}

fn apply_morph(img: &GrayImage, kw: u32, kh: u32, shape: KernelShape, op: MorphOp) -> GrayImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return GrayImage::new(w, h);
    }
    if kw == 0 || kh == 0 || (kw == 1 && kh == 1) {
        return img.clone();
    }
    match shape {
        KernelShape::Rect => morph_rect(img, kw as usize, kh as usize, op),
        KernelShape::Ellipse if kw == 1 || kh == 1 => morph_rect(img, kw as usize, kh as usize, op),
        KernelShape::Ellipse => morph_ellipse(img, kw as usize, kh as usize, op),
    }
}

/// Apply morphological erosion with OpenCV-compatible anchor and border semantics.
pub fn erode(img: &GrayImage, kw: u32, kh: u32, shape: KernelShape) -> GrayImage {
    apply_morph(img, kw, kh, shape, MorphOp::Erode)
}

/// Apply morphological dilation with OpenCV-compatible anchor and border semantics.
pub fn dilate(img: &GrayImage, kw: u32, kh: u32, shape: KernelShape) -> GrayImage {
    apply_morph(img, kw, kh, shape, MorphOp::Dilate)
}

/// Apply morphological opening (`dilate(erode(img))`).
pub fn morph_open(img: &GrayImage, kw: u32, kh: u32, shape: KernelShape) -> GrayImage {
    let eroded = erode(img, kw, kh, shape);
    dilate(&eroded, kw, kh, shape)
}

/// Single-pass horizontal `morph_open` on a binary `{0, 255}` image into `out`.
pub(crate) fn morph_open_binary_horiz_into(src: &[u8], w: u32, h: u32, kw: u32, out: &mut Vec<u8>) {
    let wu = w as usize;
    let hu = h as usize;
    let len = wu * hu;
    if len == 0 {
        out.clear();
        return;
    }
    out.resize(len, 0);
    if kw <= 1 {
        out.copy_from_slice(&src[..len]);
        return;
    }
    out.fill(0);
    let k = kw as usize;
    let anchor = k / 2;
    let right_off = k - 1 - anchor;

    let process_row = |s_row: &[u8], d_row: &mut [u8]| {
        let mut x = 0usize;
        while x < wu {
            while x + 8 <= wu && u64::from_ne_bytes(s_row[x..x + 8].try_into().unwrap()) == 0 {
                x += 8;
            }
            while x < wu && s_row[x] == 0 {
                x += 1;
            }
            if x >= wu {
                break;
            }
            let a = x;
            while x + 8 <= wu && u64::from_ne_bytes(s_row[x..x + 8].try_into().unwrap()) == u64::MAX
            {
                x += 8;
            }
            while x < wu && s_row[x] != 0 {
                x += 1;
            }
            let b = x;

            let a_erode = if a == 0 { 0 } else { a + anchor };
            let b_erode = if b == wu {
                wu
            } else {
                b.saturating_sub(right_off)
            };
            if b_erode > a_erode {
                let a_dil = a_erode.saturating_sub(right_off);
                let b_dil = (b_erode + anchor).min(wu);
                d_row[a_dil..b_dil].fill(255);
            }
        }
    };

    if allow_nested_parallel(len) {
        out.par_chunks_exact_mut(wu)
            .zip(src[..len].par_chunks_exact(wu))
            .for_each(|(d_row, s_row)| process_row(s_row, d_row));
    } else {
        for (d_row, s_row) in out.chunks_exact_mut(wu).zip(src[..len].chunks_exact(wu)) {
            process_row(s_row, d_row);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn morph_open_rect_into(
    src: &[u8],
    w: u32,
    h: u32,
    kw: u32,
    kh: u32,
    out: &mut Vec<u8>,
    tmp1: &mut Vec<u8>,
    tmp2: &mut Vec<u8>,
) {
    morph_rect_into(src, w, h, kw as usize, kh as usize, false, tmp1, tmp2);
    morph_rect_into(tmp1, w, h, kw as usize, kh as usize, true, out, tmp2);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn morph_close_rect_into(
    src: &[u8],
    w: u32,
    h: u32,
    kw: u32,
    kh: u32,
    out: &mut Vec<u8>,
    tmp1: &mut Vec<u8>,
    tmp2: &mut Vec<u8>,
) {
    morph_rect_into(src, w, h, kw as usize, kh as usize, true, tmp1, tmp2);
    morph_rect_into(tmp1, w, h, kw as usize, kh as usize, false, out, tmp2);
}

/// Apply morphological closing (`erode(dilate(img))`).
pub fn morph_close(img: &GrayImage, kw: u32, kh: u32, shape: KernelShape) -> GrayImage {
    let dilated = dilate(img, kw, kh, shape);
    erode(&dilated, kw, kh, shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn brute_morph_rect(img: &GrayImage, kw: usize, kh: usize, is_dilate: bool) -> GrayImage {
        let (w, h) = img.dimensions();
        let wu = w as isize;
        let hu = h as isize;
        let ax = (kw / 2) as isize;
        let rx = kw as isize - 1 - ax;
        let ay = (kh / 2) as isize;
        let ry = kh as isize - 1 - ay;
        let mut out = GrayImage::new(w, h);
        for y in 0..hu {
            for x in 0..wu {
                let mut best = if is_dilate { 0u8 } else { 255u8 };
                for dy in -ay..=ry {
                    let sy = y + dy;
                    if sy < 0 || sy >= hu {
                        continue;
                    }
                    for dx in -ax..=rx {
                        let sx = x + dx;
                        if sx < 0 || sx >= wu {
                            continue;
                        }
                        let v = img.get_pixel(sx as u32, sy as u32)[0];
                        best = if is_dilate { best.max(v) } else { best.min(v) };
                    }
                }
                out.put_pixel(x as u32, y as u32, Luma([best]));
            }
        }
        out
    }

    #[test]
    fn fast_rect_morph_and_binary_open_match_brute_force_exactly() {
        for (w, h) in [(1, 1), (5, 3), (17, 13), (43, 29)] {
            let gray = GrayImage::from_fn(w, h, |x, y| {
                Luma([((x * 37 + y * 53 + (x ^ y) * 19) % 256) as u8])
            });
            let bin = GrayImage::from_fn(w, h, |x, y| {
                if x == 0 || x == w - 1 || (x + y) % 5 < 3 {
                    Luma([255])
                } else {
                    Luma([0])
                }
            });
            for (kw, kh) in [
                (2, 1),
                (3, 1),
                (4, 1),
                (1, 2),
                (1, 3),
                (1, 7),
                (6, 5),
                (15, 11),
            ] {
                assert_eq!(
                    erode(&gray, kw, kh, KernelShape::Rect),
                    brute_morph_rect(&gray, kw as usize, kh as usize, false),
                    "erode mismatch {w}x{h} k=({kw},{kh})"
                );
                assert_eq!(
                    dilate(&gray, kw, kh, KernelShape::Rect),
                    brute_morph_rect(&gray, kw as usize, kh as usize, true),
                    "dilate mismatch {w}x{h} k=({kw},{kh})"
                );
            }
            for kw in [2, 3, 4, 8, 9, 25, 40] {
                let mut got = Vec::new();
                morph_open_binary_horiz_into(bin.as_raw(), w, h, kw, &mut got);
                let expected = morph_open(&bin, kw, 1, KernelShape::Rect).into_raw();
                assert_eq!(got, expected, "binary_open_horiz mismatch {w}x{h} kw={kw}");
            }
        }
    }
}
