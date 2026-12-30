use std::cmp::Reverse;

use image::GrayImage;
use rayon::prelude::*;

use crate::cv_ops::components::{
    connected_components_with_stats_slice_into, count_connected_components_strided,
};
use crate::cv_ops::filters::{adaptive_threshold_mean_inv_into, otsu_threshold_into};
use crate::cv_ops::morphology::{
    morph_close_rect_into, morph_open_binary_horiz_into, morph_open_rect_into,
};
use crate::cv_ops::{ComponentStats, KernelShape, dilate};
use crate::cv_tables::DetectedGrid;
use crate::cv_tables::borderless::median_f64;

/// Pixel threshold matching `crate::cv_ops::PARALLEL_PIXEL_THRESHOLD` for row/band `rayon` loops.
const PARALLEL_PIXEL_THRESHOLD: usize = 131_072;
const PIXEL_BAND_SIZE: usize = 16_384;

/// Reusable per-ROI scratch buffers for [`extract_grid_in_roi`].
#[derive(Default)]
struct RoiScratch {
    joints: Vec<u8>,
    h: Vec<u8>,
    v: Vec<u8>,
    h_row_nonzero: Vec<bool>,
    row_or: Vec<u8>,
    col_proj: Vec<usize>,
}

/// Reusable per-page scratch buffers for [`detect_bordered_tables_with_scratch`].
#[derive(Default)]
pub(crate) struct BorderedScratch {
    adaptive: Vec<u8>,
    otsu: Vec<u8>,
    solid: Vec<u8>,
    h_mask: Vec<u8>,
    v_mask: Vec<u8>,
    tmp1: Vec<u8>,
    tmp2: Vec<u8>,
    labels: Vec<u32>,
    roi: RoiScratch,
}

/// Cluster sorted 1-D foreground coordinates within `tolerance` into rounded centroids.
///
/// Groups contiguous peak pixel runs (`delta <= 2`) into run centroids first, then merges run
/// centroids within `tolerance` of the active cluster's mean position so edge-to-edge
/// single-linkage chaining cannot collapse dense multi-row or multi-column tables.
fn cluster_1d_positions(indices: &[i32], tolerance: i32) -> Vec<i32> {
    if indices.is_empty() {
        return Vec::new();
    }
    let mut runs: Vec<(i64, usize, i32)> = vec![(i64::from(indices[0]), 1, indices[0])];
    for &val in &indices[1..] {
        let last = runs.last_mut().expect("non-empty runs");
        if val - last.2 <= 2 {
            last.0 += i64::from(val);
            last.1 += 1;
            last.2 = val;
        } else {
            runs.push((i64::from(val), 1, val));
        }
    }

    let mut clusters: Vec<(i64, usize)> = Vec::with_capacity(runs.len());
    clusters.push((runs[0].0, runs[0].1));
    let tol = f64::from(tolerance);
    for &(run_sum, run_len, _) in &runs[1..] {
        let run_center = (run_sum as f64) / (run_len as f64);
        let last = clusters.last_mut().expect("non-empty clusters");
        let cluster_center = (last.0 as f64) / (last.1 as f64);
        if run_center - cluster_center <= tol {
            last.0 += run_sum;
            last.1 += run_len;
        } else {
            clusters.push((run_sum, run_len));
        }
    }

    clusters
        .into_iter()
        .map(|(sum, len)| ((sum as f64) / (len as f64)).round_ties_even() as i32)
        .collect()
}

/// Ensure outer edges `[start, end]` of a table ROI are represented in sorted boundary coords.
fn ensure_bounds(mut lines: Vec<u32>, start: u32, end: u32, tolerance: u32) -> Vec<u32> {
    lines.sort_unstable();
    if lines.is_empty() || lines[0].saturating_sub(start) > tolerance {
        lines.insert(0, start);
    }
    if end.saturating_sub(*lines.last().expect("non-empty lines")) > tolerance {
        lines.push(end);
    }
    lines
}

/// Drop razor-thin spurious edge cells (`< min_gap` px) while preserving the outer table edge.
pub(crate) fn filter_close_coords(coords: &[u32], min_gap: u32) -> Vec<u32> {
    if coords.len() <= 1 {
        return coords.to_vec();
    }
    let mut kept = Vec::with_capacity(coords.len());
    kept.push(coords[0]);
    for (idx, &val) in coords.iter().enumerate().skip(1) {
        let is_last = idx == coords.len() - 1;
        let last = *kept.last().expect("non-empty kept");
        if val.saturating_sub(last) >= min_gap {
            kept.push(val);
        } else if is_last && kept.len() >= 2 {
            *kept.last_mut().expect("len >= 2") = val;
        }
    }
    kept
}

/// Extract horizontal/vertical ruled line masks and filled solid-block mask into `scratch`.
fn extract_line_masks_with_solid_into(gray: &GrayImage, scratch: &mut BorderedScratch) {
    let (w, h) = gray.dimensions();
    let px_count = (w as usize) * (h as usize);

    adaptive_threshold_mean_inv_into(gray, 15, 10, &mut scratch.adaptive);
    otsu_threshold_into(gray, true, &mut scratch.otsu);
    // Strip thick solid dark interiors (status columns, shaded banners, embedded photos) from Otsu
    // so solid fills cannot shift column dividers or masquerade as intersecting table rules.
    morph_open_rect_into(
        &scratch.otsu,
        w,
        h,
        15,
        15,
        &mut scratch.solid,
        &mut scratch.tmp1,
        &mut scratch.tmp2,
    );

    let g_raw = gray.as_raw();
    let o_raw = &scratch.otsu[..px_count];
    let s_raw = &scratch.solid[..px_count];
    let bin_raw = &mut scratch.adaptive[..px_count];

    let combine_inplace = |a_out: &mut [u8], g: &[u8], o: &[u8], s: &[u8]| {
        for i in 0..a_out.len() {
            // <= 237 (< 238) keeps light-gray borders (#D9D9D9/#E0E0E0) while rejecting white paper.
            let is_dark = g[i] <= 237;
            let otsu_thin = o[i] > 0 && s[i] == 0;
            a_out[i] = if is_dark && (a_out[i] > 0 || otsu_thin) {
                255
            } else {
                0
            };
        }
    };

    if px_count >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        bin_raw
            .par_chunks_mut(PIXEL_BAND_SIZE)
            .enumerate()
            .for_each(|(chunk_idx, a_out)| {
                let start = chunk_idx * PIXEL_BAND_SIZE;
                let end = start + a_out.len();
                combine_inplace(
                    a_out,
                    &g_raw[start..end],
                    &o_raw[start..end],
                    &s_raw[start..end],
                );
            });
    } else {
        combine_inplace(bin_raw, g_raw, o_raw, s_raw);
    }

    let min_h_len = ((f64::from(w) * 0.04) as u32).max(25);
    let min_v_len = ((f64::from(h) * 0.02) as u32).max(20);

    morph_open_binary_horiz_into(&scratch.adaptive, w, h, min_h_len, &mut scratch.otsu);
    morph_close_rect_into(
        &scratch.otsu,
        w,
        h,
        9,
        1,
        &mut scratch.h_mask,
        &mut scratch.tmp1,
        &mut scratch.tmp2,
    );

    morph_open_rect_into(
        &scratch.adaptive,
        w,
        h,
        1,
        min_v_len,
        &mut scratch.otsu,
        &mut scratch.tmp1,
        &mut scratch.tmp2,
    );
    morph_close_rect_into(
        &scratch.otsu,
        w,
        h,
        1,
        9,
        &mut scratch.v_mask,
        &mut scratch.tmp1,
        &mut scratch.tmp2,
    );
}

#[derive(Clone, Copy)]
struct RoiPlaneView<'a> {
    data: &'a [u8],
    stride: usize,
    x_off: usize,
    y_off: usize,
}

impl RoiPlaneView<'_> {
    #[inline]
    fn row(&self, ry: usize, twu: usize) -> &[u8] {
        let start = (self.y_off + ry) * self.stride + self.x_off;
        &self.data[start..start + twu]
    }
}

#[inline]
fn dilate_h3_row(src: &[u8], dst: &mut [u8]) {
    let wu = src.len();
    if wu <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    dst[0] = src[0] | src[1];
    for x in 1..wu - 1 {
        dst[x] = src[x - 1] | src[x] | src[x + 1];
    }
    dst[wu - 1] = src[wu - 2] | src[wu - 1];
}

#[allow(clippy::too_many_arguments)]
fn build_3x3_band(
    h_mask: &[u8],
    v_mask: &[u8],
    wu: usize,
    hu: usize,
    y0: usize,
    j_band: &mut [u8],
    g_band: &mut [u8],
) {
    if wu == 0 || hu == 0 || j_band.is_empty() {
        return;
    }
    let band_h = j_band.len() / wu;
    if band_h == 0 {
        return;
    }
    let mut h_ring = [vec![0u8; wu], vec![0u8; wu], vec![0u8; wu]];
    let mut v_ring = [vec![0u8; wu], vec![0u8; wu], vec![0u8; wu]];

    if y0 > 0 {
        let prev = y0 - 1;
        dilate_h3_row(&h_mask[prev * wu..(prev + 1) * wu], &mut h_ring[prev % 3]);
        dilate_h3_row(&v_mask[prev * wu..(prev + 1) * wu], &mut v_ring[prev % 3]);
    }
    dilate_h3_row(&h_mask[y0 * wu..(y0 + 1) * wu], &mut h_ring[y0 % 3]);
    dilate_h3_row(&v_mask[y0 * wu..(y0 + 1) * wu], &mut v_ring[y0 % 3]);

    for ry in 0..band_h {
        let y = y0 + ry;
        if y + 1 < hu {
            let next = y + 1;
            dilate_h3_row(&h_mask[next * wu..(next + 1) * wu], &mut h_ring[next % 3]);
            dilate_h3_row(&v_mask[next * wu..(next + 1) * wu], &mut v_ring[next % 3]);
        }
        let c = y % 3;
        let p = if y == 0 { c } else { (y - 1) % 3 };
        let n = if y + 1 >= hu { c } else { (y + 1) % 3 };
        let hp = &h_ring[p];
        let hc = &h_ring[c];
        let hn = &h_ring[n];
        let vp = &v_ring[p];
        let vc = &v_ring[c];
        let vn = &v_ring[n];
        let j_row = &mut j_band[ry * wu..(ry + 1) * wu];
        let g_row = &mut g_band[ry * wu..(ry + 1) * wu];
        for x in 0..wu {
            let h_nz = u8::from((hp[x] | hc[x] | hn[x]) != 0).wrapping_neg();
            let v_nz = u8::from((vp[x] | vc[x] | vn[x]) != 0).wrapping_neg();
            j_row[x] = h_nz & v_nz;
            g_row[x] = h_nz | v_nz;
        }
    }
}

/// Fused 1-pass `3x3` dilation of `h_mask` and `v_mask` directly into `(joints, grid_mask)`.
fn build_dilated_joints_and_grid_3x3(
    h_mask: &[u8],
    v_mask: &[u8],
    w: u32,
    h: u32,
    joints: &mut Vec<u8>,
    grid: &mut Vec<u8>,
) {
    let wu = w as usize;
    let hu = h as usize;
    let px_count = wu * hu;
    joints.resize(px_count, 0);
    grid.resize(px_count, 0);
    if px_count == 0 {
        return;
    }

    if px_count >= PARALLEL_PIXEL_THRESHOLD && rayon::current_thread_index().is_none() {
        const BAND_ROWS: usize = 64;
        let chunk_bytes = BAND_ROWS * wu;
        joints[..px_count]
            .par_chunks_mut(chunk_bytes)
            .zip(grid[..px_count].par_chunks_mut(chunk_bytes))
            .enumerate()
            .for_each(|(band_idx, (j_band, g_band))| {
                build_3x3_band(h_mask, v_mask, wu, hu, band_idx * BAND_ROWS, j_band, g_band);
            });
    } else {
        build_3x3_band(
            h_mask,
            v_mask,
            wu,
            hu,
            0,
            &mut joints[..px_count],
            &mut grid[..px_count],
        );
    }
}

/// Detect horizontally merged cell spans `(row, col_start, col_end_exclusive)` from missing v-lines.
#[allow(clippy::too_many_arguments)]
fn detect_horizontal_merges(
    v_view: RoiPlaneView<'_>,
    roi_w: u32,
    roi_h: u32,
    y_rel: &[u32],
    x_rel: &[u32],
) -> Vec<(usize, usize, usize)> {
    let num_rows = y_rel.len().saturating_sub(1);
    let num_cols = x_rel.len().saturating_sub(1);
    if num_rows == 0 || num_cols < 2 {
        return Vec::new();
    }

    let twu = roi_w as usize;
    // Scale horizontal probe half-width moderately with ROI height so slightly tilted
    // (~0.35-0.40 deg) tall vertical dividers remain inside the strip at top/bottom rows,
    // while bounding by adjacent column widths so narrow columns never bleed into neighbors.
    let base_half_w = ((f64::from(roi_h) * 0.004) as u32).clamp(4, 10);
    let mut merges = Vec::new();

    for r in 0..num_rows {
        let y1 = y_rel[r];
        let y2 = y_rel[r + 1];
        let row_h = y2.saturating_sub(y1);
        if row_h < 10 {
            continue;
        }
        let pad_y = (row_h / 6).clamp(1, 4);
        let sy1 = (y1 + pad_y).min(roi_h);
        let sy2 = y2.saturating_sub(pad_y).min(roi_h);
        if sy2 <= sy1 {
            continue;
        }
        let inner_h = (sy2 - sy1) as f64;

        let mut c_start = 0usize;
        for (c, &x_div) in x_rel.iter().enumerate().take(num_cols).skip(1) {
            let adj_min_w = x_div
                .saturating_sub(x_rel[c - 1])
                .min(x_rel[c + 1].saturating_sub(x_div));
            let half_w = base_half_w.min((adj_min_w / 3).max(1));
            let sx1 = x_div.saturating_sub(half_w) as usize;
            let sx2 = (x_div + half_w + 1).min(roi_w) as usize;
            let mut rows_with_v = 0usize;
            if sx1 < sx2 {
                for y in sy1..sy2 {
                    let row = v_view.row(y as usize, twu);
                    if row[sx1..sx2].iter().any(|&p| p > 0) {
                        rows_with_v += 1;
                    }
                }
            }
            let has_divider = (rows_with_v as f64 / inner_h) >= 0.35;
            if has_divider {
                if c - c_start >= 2 {
                    merges.push((r, c_start, c));
                }
                c_start = c;
            }
        }
        if num_cols - c_start >= 2 {
            merges.push((r, c_start, num_cols));
        }
    }

    merges
}

/// Return `true` when a high-solid-fill ROI is a genuine regular shaded/zebra bordered table.
#[allow(clippy::too_many_arguments)]
fn is_regular_shaded_table_grid(
    j_view: RoiPlaneView<'_>,
    solid_full: &[u8],
    page_w: usize,
    tx: usize,
    ty: usize,
    tw: u32,
    th: u32,
    solid_ratio: f64,
    y_rel: &[u32],
    x_rel: &[u32],
) -> bool {
    let num_rows = y_rel.len().saturating_sub(1);
    let num_cols = x_rel.len().saturating_sub(1);
    if num_rows < 3 || num_cols < 2 {
        return false;
    }

    let mut min_rh = u32::MAX;
    let mut max_rh = 0u32;
    for pair in y_rel.windows(2) {
        let rh = pair[1].saturating_sub(pair[0]);
        min_rh = min_rh.min(rh);
        max_rh = max_rh.max(rh);
    }
    if min_rh < 16 || (f64::from(max_rh) / f64::from(min_rh)) > 2.75 {
        return false;
    }

    let twu = tw as usize;
    let expected_joints = (num_rows + 1) * (num_cols + 1);
    let mut grid_hits = 0usize;
    for &y in y_rel {
        let y0 = y.saturating_sub(6) as usize;
        let y1 = (y + 7).min(th) as usize;
        for &x in x_rel {
            let x0 = x.saturating_sub(6) as usize;
            let x1 = (x + 7).min(tw) as usize;
            let mut hit = false;
            if x0 < x1 {
                for ry in y0..y1 {
                    if j_view.row(ry, twu)[x0..x1].iter().any(|&p| p > 0) {
                        hit = true;
                        break;
                    }
                }
            }
            if hit {
                grid_hits += 1;
            }
        }
    }
    let joint_completeness = (grid_hits as f64) / (expected_joints as f64);
    if joint_completeness < 0.85 {
        return false;
    }

    if solid_ratio < 0.80 {
        // Zebra-striped or dark header/subtotal table: confirm at least one light/unshaded row.
        for r in 0..num_rows {
            let iy1 = (y_rel[r] + 4).min(y_rel[r + 1]) as usize;
            let iy2 = y_rel[r + 1].saturating_sub(4).max(y_rel[r]) as usize;
            if iy2 > iy1 {
                let mut nz = 0usize;
                for ry in iy1..iy2 {
                    let src_row = (ty + ry) * page_w + tx;
                    nz += solid_full[src_row..src_row + twu]
                        .iter()
                        .filter(|&&v| v > 0)
                        .count();
                }
                let row_solid = (nz as f64) / (((iy2 - iy1) * twu) as f64);
                if row_solid <= 0.20 {
                    return true;
                }
            }
        }
        return false;
    }

    // Fully dark-themed bordered table (light rules on dark cells): require stronger grid proof.
    num_rows >= 4 && num_cols >= 3 && joint_completeness >= 0.90
}

#[allow(clippy::too_many_arguments)]
fn extract_grid_in_roi(
    h_full: &[u8],
    v_full: &[u8],
    j_full: &[u8],
    solid_full: &[u8],
    page_dims: (u32, u32),
    labels: &[u32],
    all_stats: &[ComponentStats],
    label_id: u32,
    stat: ComponentStats,
    min_rows: usize,
    min_cols: usize,
    roi_scratch: &mut RoiScratch,
) -> Option<DetectedGrid> {
    let tx = stat.left;
    let ty = stat.top;
    let tw = stat.width;
    let th = stat.height;
    if tw < 60 || th < 30 {
        return None;
    }

    let (page_w, page_h) = page_dims;
    let pw = page_w as usize;
    let twu = tw as usize;
    let thu = th as usize;
    let roi_len = twu * thu;

    let overlaps_other = all_stats.iter().enumerate().any(|(i, other)| {
        (i as u32 + 1) != label_id
            && other.left < tx + tw
            && other.left + other.width > tx
            && other.top < ty + th
            && other.top + other.height > ty
    });

    roi_scratch.h_row_nonzero.resize(thu, false);
    let h_row_nz = &mut roi_scratch.h_row_nonzero[..thu];

    let (j_view, h_view, v_view) = if overlaps_other {
        roi_scratch.joints.resize(roi_len, 0);
        roi_scratch.h.resize(roi_len, 0);
        roi_scratch.v.resize(roi_len, 0);
        let joints_buf = &mut roi_scratch.joints[..roi_len];
        let h_buf = &mut roi_scratch.h[..roi_len];
        let v_buf = &mut roi_scratch.v[..roi_len];

        for (ry, nz_slot) in h_row_nz.iter_mut().enumerate().take(thu) {
            let src_row = ((ty as usize) + ry) * pw + (tx as usize);
            let dst_row = ry * twu;
            let mut nz = 0u8;
            for rx in 0..twu {
                let s_idx = src_row + rx;
                let d_idx = dst_row + rx;
                if labels[s_idx] == label_id {
                    let hv = h_full[s_idx];
                    nz |= hv;
                    joints_buf[d_idx] = j_full[s_idx];
                    h_buf[d_idx] = hv;
                    v_buf[d_idx] = v_full[s_idx];
                } else {
                    joints_buf[d_idx] = 0;
                    h_buf[d_idx] = 0;
                    v_buf[d_idx] = 0;
                }
            }
            *nz_slot = nz != 0;
        }
        (
            RoiPlaneView {
                data: joints_buf,
                stride: twu,
                x_off: 0,
                y_off: 0,
            },
            RoiPlaneView {
                data: h_buf,
                stride: twu,
                x_off: 0,
                y_off: 0,
            },
            RoiPlaneView {
                data: v_buf,
                stride: twu,
                x_off: 0,
                y_off: 0,
            },
        )
    } else {
        for (ry, slot) in h_row_nz.iter_mut().enumerate() {
            let start = ((ty as usize) + ry) * pw + (tx as usize);
            let row = &h_full[start..start + twu];
            let (chunks, rem) = row.as_chunks::<8>();
            let has_nz =
                chunks.iter().any(|&w| u64::from_ne_bytes(w) != 0) || rem.iter().any(|&b| b != 0);
            *slot = has_nz;
        }
        (
            RoiPlaneView {
                data: j_full,
                stride: pw,
                x_off: tx as usize,
                y_off: ty as usize,
            },
            RoiPlaneView {
                data: h_full,
                stride: pw,
                x_off: tx as usize,
                y_off: ty as usize,
            },
            RoiPlaneView {
                data: v_full,
                stride: pw,
                x_off: tx as usize,
                y_off: ty as usize,
            },
        )
    };

    if count_connected_components_strided(
        j_view.data,
        j_view.stride,
        j_view.x_off,
        j_view.y_off,
        tw,
        th,
    ) < 6
    {
        return None;
    }

    // Projection coverage >= 35% detects dividers even across merged cells.
    // Symmetric +/-2px projection bands keep slightly skewed (~0.35-0.40 deg) horizontal and
    // vertical rules cleanly above the 35% threshold without shifting rule centroids.
    // Zero-pad `v_roi` horizontally by `v_pad = 2` during 1x5 horizontal dilation so outer
    // left/right borders near x=0 or x=tw-1 expand symmetrically without inward centroid shift.
    const V_PAD: usize = 2;
    roi_scratch.row_or.resize(twu, 0);
    roi_scratch.col_proj.resize(twu + 2 * V_PAD, 0);
    let row_or = &mut roi_scratch.row_or[..twu];
    let col_proj = &mut roi_scratch.col_proj[..twu + 2 * V_PAD];
    col_proj.fill(0);

    let row_thr = ((f64::from(tw) * 0.35) as usize).max(20);
    let col_thr = ((f64::from(th) * 0.35) as usize).max(16);

    let mut row_peaks: Vec<i32> = Vec::new();
    for ry in 0..thu {
        let y_lo = ry.saturating_sub(2);
        let y_hi = (ry + 2).min(thu - 1);
        if h_row_nz[y_lo..=y_hi].iter().any(|&nz| nz) {
            row_or.copy_from_slice(h_view.row(y_lo, twu));
            for (sy, &nz) in h_row_nz.iter().enumerate().take(y_hi + 1).skip(y_lo + 1) {
                if !nz {
                    continue;
                }
                let srow = h_view.row(sy, twu);
                for (acc, &v) in row_or.iter_mut().zip(srow.iter()) {
                    *acc |= v;
                }
            }
            let h_count = row_or.iter().filter(|&&v| v > 0).count();
            if h_count >= row_thr {
                row_peaks.push(ry as i32);
            }
        }

        let vr_row = v_view.row(ry, twu);
        let mut win: u8 = 0;
        for (p, col_cnt) in col_proj.iter_mut().enumerate() {
            let incoming = u8::from(p < twu && vr_row[p] > 0);
            win = ((win << 1) | incoming) & 0x1F;
            *col_cnt += usize::from(win != 0);
        }
    }
    let col_peaks: Vec<i32> = col_proj
        .iter()
        .enumerate()
        .filter_map(|(p, &cnt)| (cnt >= col_thr).then_some(p as i32 - V_PAD as i32))
        .collect();

    // Cap clustering tolerance to physical rule-thickness bounds so dense 60+ row/col tables
    // never collapse into merged super-rows or super-columns. Allow a slightly wider outer-edge
    // tolerance proportional to the orthogonal span so slightly tilted (~0.40 deg) outer borders
    // do not spawn phantom ~10px edge slivers via `ensure_bounds`.
    let row_tol = ((f64::from(th) * 0.005) as u32).clamp(6, 12);
    let col_tol = ((f64::from(tw) * 0.005) as u32).clamp(6, 12);
    let row_edge_tol = row_tol.max((((f64::from(tw) * 0.006) as u32) + 4).min(18));
    let col_edge_tol = col_tol.max((((f64::from(th) * 0.006) as u32) + 4).min(18));

    let y_clustered: Vec<u32> = cluster_1d_positions(&row_peaks, row_tol as i32)
        .into_iter()
        .map(|y| y.clamp(0, (th - 1) as i32) as u32)
        .collect();
    let x_clustered: Vec<u32> = cluster_1d_positions(&col_peaks, col_tol as i32)
        .into_iter()
        .map(|x| x.clamp(0, (tw - 1) as i32) as u32)
        .collect();

    let y_rel = filter_close_coords(&ensure_bounds(y_clustered, 0, th - 1, row_edge_tol), 10);
    let x_rel = filter_close_coords(&ensure_bounds(x_clustered, 0, tw - 1, col_edge_tol), 10);

    let num_rows = y_rel.len().saturating_sub(1);
    let num_cols = x_rel.len().saturating_sub(1);
    if num_rows < min_rows.max(1) || num_cols < min_cols.max(1) {
        return None;
    }

    // Reject high-contrast embedded photographs/graphics whose "grid lines" are merely adaptive
    // edges wrapping thick solid dark blocks, while preserving crisp dark-shaded or zebra-striped
    // bordered tables with regular multi-row/multi-column grid structure.
    if tw >= 120 && th >= 100 {
        let mut solid_count = 0usize;
        for ry in 0..thu {
            let src_row = ((ty as usize) + ry) * pw + (tx as usize);
            for &val in &solid_full[src_row..src_row + twu] {
                if val > 0 {
                    solid_count += 1;
                }
            }
        }
        let solid_ratio = solid_count as f64 / roi_len as f64;
        if solid_ratio >= 0.35 {
            let mut solid_buf = vec![0u8; roi_len];
            for ry in 0..thu {
                let src_row = ((ty as usize) + ry) * pw + (tx as usize);
                let dst_row = ry * twu;
                solid_buf[dst_row..dst_row + twu]
                    .copy_from_slice(&solid_full[src_row..src_row + twu]);
            }
            let solid_roi = GrayImage::from_raw(tw, th, solid_buf)?;
            let solid_dil = dilate(&solid_roi, 7, 7, KernelShape::Rect);
            let sd_raw = solid_dil.as_raw();
            let mut line_px = 0usize;
            let mut on_solid_px = 0usize;
            for ry in 0..thu {
                let hr = h_view.row(ry, twu);
                let vr = v_view.row(ry, twu);
                let sdr = &sd_raw[ry * twu..(ry + 1) * twu];
                for rx in 0..twu {
                    if hr[rx] > 0 || vr[rx] > 0 {
                        line_px += 1;
                        if sdr[rx] > 0 {
                            on_solid_px += 1;
                        }
                    }
                }
            }
            if line_px > 0
                && (on_solid_px as f64 / line_px as f64) >= 0.70
                && !is_regular_shaded_table_grid(
                    j_view,
                    solid_full,
                    pw,
                    tx as usize,
                    ty as usize,
                    tw,
                    th,
                    solid_ratio,
                    &y_rel,
                    &x_rel,
                )
            {
                return None;
            }
        }
    }

    // Reject dense graph-paper / engineering plot grids whose cells are far too small for text.
    if num_rows >= 8 && num_cols >= 15 {
        let rhs: Vec<f64> = y_rel.windows(2).map(|w| f64::from(w[1] - w[0])).collect();
        let cws: Vec<f64> = x_rel.windows(2).map(|w| f64::from(w[1] - w[0])).collect();
        let med_rh = median_f64(&rhs);
        let med_cw = median_f64(&cws);
        if med_rh <= (f64::from(page_h) * 0.011).max(18.0)
            && med_cw <= (f64::from(page_w) * 0.020).max(28.0)
        {
            return None;
        }
    }

    let cell_merges = detect_horizontal_merges(v_view, tw, th, &y_rel, &x_rel);
    let row_bounds: Vec<u32> = y_rel.iter().map(|&y| ty + y).collect();
    let col_bounds: Vec<u32> = x_rel.iter().map(|&x| tx + x).collect();

    Some(DetectedGrid {
        x1: col_bounds[0],
        y1: row_bounds[0],
        x2: *col_bounds.last().expect("non-empty col_bounds"),
        y2: *row_bounds.last().expect("non-empty row_bounds"),
        row_bounds,
        col_bounds,
        has_borders: true,
        cell_merges,
    })
}

/// Detect bordered tables using caller-provided `scratch` buffers to eliminate per-page allocations.
pub(crate) fn detect_bordered_tables_with_scratch(
    gray: &GrayImage,
    min_rows: usize,
    min_cols: usize,
    scratch: &mut BorderedScratch,
) -> Vec<DetectedGrid> {
    let (w, h) = gray.dimensions();
    if w < 60 || h < 60 {
        return Vec::new();
    }

    extract_line_masks_with_solid_into(gray, scratch);
    let px_count = (w as usize) * (h as usize);
    build_dilated_joints_and_grid_3x3(
        &scratch.h_mask[..px_count],
        &scratch.v_mask[..px_count],
        w,
        h,
        &mut scratch.tmp1,
        &mut scratch.tmp2,
    );

    let stats =
        connected_components_with_stats_slice_into(&scratch.tmp2, w, h, &mut scratch.labels);

    let candidates: Vec<(u32, ComponentStats)> = stats
        .iter()
        .enumerate()
        .filter_map(|(idx, &stat)| {
            (stat.width >= 60 && stat.height >= 30).then_some((idx as u32 + 1, stat))
        })
        .collect();

    let h_slice = &scratch.h_mask[..px_count];
    let v_slice = &scratch.v_mask[..px_count];
    let j_slice = &scratch.tmp1[..px_count];
    let s_slice = &scratch.solid[..px_count];
    let labels_slice = &scratch.labels[..px_count];

    let grids: Vec<DetectedGrid> =
        if candidates.len() > 1 && rayon::current_thread_index().is_none() {
            candidates
                .par_iter()
                .map_init(RoiScratch::default, |roi_scratch, &(label_id, stat)| {
                    extract_grid_in_roi(
                        h_slice,
                        v_slice,
                        j_slice,
                        s_slice,
                        (w, h),
                        labels_slice,
                        &stats,
                        label_id,
                        stat,
                        min_rows,
                        min_cols,
                        roi_scratch,
                    )
                })
                .flatten()
                .collect()
        } else {
            let roi_scratch = &mut scratch.roi;
            candidates
                .into_iter()
                .filter_map(|(label_id, stat)| {
                    extract_grid_in_roi(
                        h_slice,
                        v_slice,
                        j_slice,
                        s_slice,
                        (w, h),
                        labels_slice,
                        &stats,
                        label_id,
                        stat,
                        min_rows,
                        min_cols,
                        roi_scratch,
                    )
                })
                .collect()
        };

    // Drop coarse outer border frames (e.g. 1-row page/form borders or single-cell containers)
    // that enclose genuine finer nested bordered tables, then deduplicate remaining contained grids.
    let mut superseded_outer = vec![false; grids.len()];
    for (i, outer) in grids.iter().enumerate() {
        let outer_area = u64::from(outer.x2.saturating_sub(outer.x1))
            * u64::from(outer.y2.saturating_sub(outer.y1));
        for (j, inner) in grids.iter().enumerate() {
            if i == j {
                continue;
            }
            let inner_area = u64::from(inner.x2.saturating_sub(inner.x1))
                * u64::from(inner.y2.saturating_sub(inner.y1));
            if inner_area >= outer_area {
                continue;
            }
            if grid_contains(outer, inner, 5) && is_coarse_outer_frame(outer, inner) {
                superseded_outer[i] = true;
                break;
            }
        }
    }

    let mut remaining_grids: Vec<DetectedGrid> = grids
        .into_iter()
        .enumerate()
        .filter_map(|(idx, g)| (!superseded_outer[idx]).then_some(g))
        .collect();

    remaining_grids.sort_by_key(|g| {
        let area = u64::from(g.x2.saturating_sub(g.x1)) * u64::from(g.y2.saturating_sub(g.y1));
        (Reverse(area), g.y1, g.x1, g.x2, g.y2)
    });

    let mut filtered: Vec<DetectedGrid> = Vec::with_capacity(remaining_grids.len());
    for cand in remaining_grids {
        if filtered
            .iter()
            .any(|existing| grid_contains(existing, &cand, 5))
        {
            continue;
        }
        filtered.push(cand);
    }

    filtered.sort_by_key(|g| (g.y1, g.x1, g.y2, g.x2));
    filtered
}

fn grid_contains(outer: &DetectedGrid, inner: &DetectedGrid, margin: u32) -> bool {
    inner.x1 >= outer.x1.saturating_sub(margin)
        && inner.y1 >= outer.y1.saturating_sub(margin)
        && inner.x2 <= outer.x2.saturating_add(margin)
        && inner.y2 <= outer.y2.saturating_add(margin)
}

fn grid_inside_single_cell(outer: &DetectedGrid, inner: &DetectedGrid, margin: u32) -> bool {
    for r in 0..outer.num_rows() {
        let (ry1, ry2) = (outer.row_bounds[r], outer.row_bounds[r + 1]);
        if inner.y1 >= ry1.saturating_sub(margin) && inner.y2 <= ry2.saturating_add(margin) {
            for c in 0..outer.num_cols() {
                let (cx1, cx2) = (outer.col_bounds[c], outer.col_bounds[c + 1]);
                if inner.x1 >= cx1.saturating_sub(margin) && inner.x2 <= cx2.saturating_add(margin)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn is_coarse_outer_frame(outer: &DetectedGrid, inner: &DetectedGrid) -> bool {
    if inner.num_rows() < 2 {
        return false;
    }
    let outer_cells = outer.num_rows() * outer.num_cols();
    let inner_cells = inner.num_rows() * inner.num_cols();
    if outer.num_rows() == 1 && inner_cells > outer_cells {
        return true;
    }
    grid_inside_single_cell(outer, inner, 5) && inner_cells >= 6.max(outer_cells * 2)
}

/// Detect all bordered tables and their cell grids on a grayscale page image.
pub fn detect_bordered_tables(
    gray: &GrayImage,
    min_rows: usize,
    min_cols: usize,
) -> Vec<DetectedGrid> {
    let mut scratch = BorderedScratch::default();
    detect_bordered_tables_with_scratch(gray, min_rows, min_cols, &mut scratch)
}

fn grid_region_coverage(grid: &DetectedGrid, region: (f32, f32, f32, f32)) -> f64 {
    let gw = f64::from(grid.x2.saturating_sub(grid.x1));
    let gh = f64::from(grid.y2.saturating_sub(grid.y1));
    let grid_area = gw * gh;
    if grid_area <= 0.0 {
        return 0.0;
    }
    let ix1 = f64::from(grid.x1).max(f64::from(region.0));
    let iy1 = f64::from(grid.y1).max(f64::from(region.1));
    let ix2 = f64::from(grid.x2).min(f64::from(region.2));
    let iy2 = f64::from(grid.y2).min(f64::from(region.3));
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    inter / grid_area
}

/// Veto bordered grids overlapped by high-confidence pictures unless backed by a table region.
pub fn filter_bordered_grids_by_layout(
    grids: Vec<DetectedGrid>,
    layout_tables: &[(f32, f32, f32, f32)],
    layout_pictures: &[(f32, f32, f32, f32)],
) -> Vec<DetectedGrid> {
    const PICTURE_OVERLAP_THR: f64 = 0.55;
    const TABLE_OVERLAP_THR: f64 = 0.25;

    grids
        .into_iter()
        .filter(|grid| {
            let pic_cov = layout_pictures
                .iter()
                .map(|&reg| grid_region_coverage(grid, reg))
                .fold(0.0_f64, f64::max);
            let tbl_cov = layout_tables
                .iter()
                .map(|&reg| grid_region_coverage(grid, reg))
                .fold(0.0_f64, f64::max);
            !(pic_cov >= PICTURE_OVERLAP_THR && tbl_cov < TABLE_OVERLAP_THR)
        })
        .collect()
}

/// Return `true` if a bordered grid inside a table ROI is multi-row and covers enough ROI height.
pub fn is_valid_roi_bordered_grid(grid: &DetectedGrid, roi: (u32, u32, u32, u32)) -> bool {
    const MIN_HEIGHT_RATIO: f64 = 0.40;
    if roi.3 <= roi.1 {
        return false;
    }
    let roi_height = (roi.3 - roi.1).max(1);
    grid.num_rows() >= 2
        && f64::from(grid.y2.saturating_sub(grid.y1)) >= MIN_HEIGHT_RATIO * f64::from(roi_height)
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Luma};

    use super::{
        BorderedScratch, build_dilated_joints_and_grid_3x3, detect_bordered_tables,
        detect_bordered_tables_with_scratch, filter_close_coords,
    };
    use crate::cv_ops::{ComponentStats, KernelShape, dilate};

    #[test]
    fn filter_close_coords_deduplicates_adjacent_lines() {
        assert_eq!(
            filter_close_coords(&[0, 5, 10, 15, 20, 100], 10),
            vec![0, 10, 20, 100]
        );
        assert_eq!(filter_close_coords(&[0, 50, 96, 100], 10), vec![0, 50, 100]);
    }

    #[test]
    fn dilated_joints_and_grid_3x3_match_reference_dilate() {
        for (w, h) in [(1, 1), (1, 15), (15, 1), (17, 19), (512, 300)] {
            let h_img = GrayImage::from_fn(w, h, |x, y| {
                if (y == 0 || y == h - 1 || y % 7 == 0) && x % 3 != 0 {
                    Luma([255])
                } else {
                    Luma([0])
                }
            });
            let v_img = GrayImage::from_fn(w, h, |x, y| {
                if (x == 0 || x == w - 1 || x % 11 == 0) && y % 4 != 0 {
                    Luma([255])
                } else {
                    Luma([0])
                }
            });
            let h_ref = dilate(&h_img, 3, 3, KernelShape::Rect);
            let v_ref = dilate(&v_img, 3, 3, KernelShape::Rect);
            let exp_joints: Vec<u8> = h_ref
                .as_raw()
                .iter()
                .zip(v_ref.as_raw().iter())
                .map(|(&hv, &vv)| if hv > 0 && vv > 0 { 255 } else { 0 })
                .collect();
            let exp_grid: Vec<u8> = h_ref
                .as_raw()
                .iter()
                .zip(v_ref.as_raw().iter())
                .map(|(&hv, &vv)| if hv > 0 || vv > 0 { 255 } else { 0 })
                .collect();

            let mut got_joints = Vec::new();
            let mut got_grid = Vec::new();
            build_dilated_joints_and_grid_3x3(
                h_img.as_raw(),
                v_img.as_raw(),
                w,
                h,
                &mut got_joints,
                &mut got_grid,
            );
            assert_eq!(got_joints, exp_joints, "joints mismatch for {w}x{h}");
            assert_eq!(got_grid, exp_grid, "grid mismatch for {w}x{h}");
        }
    }

    fn make_table_image(w: u32, h: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> GrayImage {
        let mut img = GrayImage::from_pixel(w, h, Luma([255]));
        for row_y in [y0, (y0 + y1) / 2, y1] {
            for x in x0..=x1 {
                img.put_pixel(x, row_y, Luma([0]));
                img.put_pixel(x, (row_y + 1).min(h - 1), Luma([0]));
            }
        }
        for col_x in [x0, (x0 + x1) / 2, x1] {
            for y in y0..=y1 {
                img.put_pixel(col_x, y, Luma([0]));
                img.put_pixel((col_x + 1).min(w - 1), y, Luma([0]));
            }
        }
        img
    }

    #[test]
    fn detect_bordered_tables_with_scratch_matches_fresh_across_varying_sizes() {
        let large = make_table_image(900, 700, 60, 50, 820, 620);
        let tiny = GrayImage::from_pixel(80, 65, Luma([255]));
        let medium = make_table_image(420, 320, 30, 30, 380, 280);
        let mut two = make_table_image(800, 600, 40, 40, 360, 260);
        for y in 310..=550 {
            for x in 420..=760 {
                if y == 310 || y == 430 || y == 550 || x == 420 || x == 590 || x == 760 {
                    two.put_pixel(x, y, Luma([0]));
                    two.put_pixel((x + 1).min(799), y, Luma([0]));
                    two.put_pixel(x, (y + 1).min(599), Luma([0]));
                }
            }
        }

        let mut scratch = BorderedScratch::default();
        for img in [&large, &tiny, &medium, &two, &large] {
            let expected = detect_bordered_tables(img, 1, 2);
            let actual = detect_bordered_tables_with_scratch(img, 1, 2, &mut scratch);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn build_3x3_band_ignores_zero_width_without_panicking() {
        let mut j = Vec::new();
        let mut g = Vec::new();
        super::build_3x3_band(&[], &[], 0, 10, 0, &mut j, &mut g);
        super::build_3x3_band(&[], &[], 10, 0, 0, &mut j, &mut g);
    }

    #[test]
    fn cluster_1d_positions_preserves_periodic_dense_bands_and_unbiased_outer_borders() {
        // Periodic 7px-wide peak bands spaced 18px apart stay separate even with tolerance=12
        // (edge gap 11px <= 12, centroid gap 18px > 12).
        let mut peaks: Vec<i32> = Vec::new();
        for k in 0..20i32 {
            for dx in 0..7i32 {
                peaks.push(k * 18 + dx);
            }
        }
        let clustered = super::cluster_1d_positions(&peaks, 12);
        assert_eq!(clustered.len(), 20);

        // Horizontal zero-padding around 1x5 col_proj dilation keeps outer vertical border
        // centroids unbiased right at x=0 and x=tw-1 (no +1px / -1px inward shift).
        let (th, tw) = (200u32, 401u32);
        let (tx, ty) = (100u32, 50u32);
        let (w, h) = (tx + tw + 20, ty + th + 20);
        let len = (w as usize) * (h as usize);
        let mut h_mask = vec![0u8; len];
        let mut v_mask = vec![0u8; len];
        let mut joints = vec![0u8; len];
        let solid = vec![0u8; len];
        let mut labels = vec![0u32; len];

        for y in [1u32, 100, 198] {
            for dy in 0..2 {
                for x in 0..tw {
                    h_mask[((ty + y + dy) * w + (tx + x)) as usize] = 255;
                }
            }
        }
        for (x1, x2) in [(0u32, 3u32), (199, 202), (398, 401)] {
            for y in 1..199 {
                for x in x1..x2 {
                    v_mask[((ty + y) * w + (tx + x)) as usize] = 255;
                }
            }
        }
        for i in 0..len {
            if h_mask[i] != 0 && v_mask[i] != 0 {
                joints[i] = 255;
            }
        }
        for y in ty..ty + th {
            for x in tx..tx + tw {
                labels[(y * w + x) as usize] = 1;
            }
        }
        let stat = ComponentStats {
            left: tx,
            top: ty,
            width: tw,
            height: th,
            area: tw * th,
        };
        let mut roi_scratch = super::RoiScratch::default();
        let grid = super::extract_grid_in_roi(
            &h_mask,
            &v_mask,
            &joints,
            &solid,
            (w, h),
            &labels,
            &[stat],
            1,
            stat,
            1,
            2,
            &mut roi_scratch,
        )
        .expect("grid should be extracted");
        // 3px bars at rel x=[0..3] (center 1), [199..202] (center 200), [398..401] (center 399):
        // zero-padded 1x5 dilation preserves exact unbiased centers right on the ROI boundary.
        assert_eq!(
            grid.col_bounds,
            vec![tx + 1, tx + 200, tx + 399],
            "outer vertical borders must stay exact and unbiased"
        );
    }
}
