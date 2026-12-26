use std::f64::consts::PI;

use image::GrayImage;

/// Line segment detected by [`hough_lines_p`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineSegment {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
}

const SHIFT: i32 = 16;
const ONE: i32 = 1 << SHIFT;
// OpenCV `cv::RNG(-1)` initial state and MWC multiplier for bit-compatible point sampling.
const OPENCV_RNG_INIT: u64 = u64::MAX;
const OPENCV_RNG_MUL: u64 = 4_164_903_690;

fn unvote_pixel(
    x: i32,
    y: i32,
    trig_tab: &[(f64, f64)],
    rho_offset: isize,
    num_rho: usize,
    accum: &mut [i32],
) {
    let xf = f64::from(x);
    let yf = f64::from(y);
    for (n, &(cos_irho, sin_irho)) in trig_tab.iter().enumerate() {
        let r = (xf * cos_irho + yf * sin_irho).round_ties_even() as isize + rho_offset;
        if r >= 0 && (r as usize) < num_rho {
            accum[n * num_rho + r as usize] -= 1;
        }
    }
}

/// Detect line segments using a deterministic Matas-Galambos-Kittler Probabilistic Hough Transform.
pub fn hough_lines_p(
    edges: &GrayImage,
    rho: f64,
    theta: f64,
    threshold: u32,
    min_line_len: f64,
    max_line_gap: f64,
) -> Vec<LineSegment> {
    let (w, h) = edges.dimensions();
    if w == 0
        || h == 0
        || !rho.is_finite()
        || !theta.is_finite()
        || rho <= 0.0
        || theta <= 0.0
        || threshold == 0
    {
        return Vec::new();
    }

    let wu = w as usize;
    let wi = w as i32;
    let hi = h as i32;
    let raw = edges.as_raw();
    let mut mask = vec![0u8; raw.len()];
    let mut nz_points = Vec::new();

    for (idx, &px) in raw.iter().enumerate() {
        if px != 0 {
            mask[idx] = 1;
            nz_points.push(((idx % wu) as i32, (idx / wu) as i32));
        }
    }
    if nz_points.is_empty() {
        return Vec::new();
    }

    let num_angle = (PI / theta).round_ties_even().max(1.0) as usize;
    let irho = 1.0 / rho;
    let max_rho = f64::from(w) + f64::from(h);
    let num_rho = ((max_rho * 2.0 + 1.0) * irho).round_ties_even().max(1.0) as usize;
    let rho_offset = ((num_rho - 1) / 2) as isize;

    let trig_tab: Vec<(f64, f64)> = (0..num_angle)
        .map(|n| {
            let ang = (n as f64) * theta;
            (ang.cos() * irho, ang.sin() * irho)
        })
        .collect();
    let mut accum = vec![0i32; num_angle * num_rho];

    let max_gap_i = if max_line_gap.is_finite() && max_line_gap > 0.0 {
        max_line_gap.floor() as i32
    } else {
        0
    };
    let min_len = if min_line_len.is_finite() && min_line_len > 0.0 {
        min_line_len
    } else {
        0.0
    };

    let mut segments = Vec::new();
    let mut rng_state = OPENCV_RNG_INIT;
    let mut count = nz_points.len();

    while count > 0 {
        rng_state = (rng_state & 0xFFFF_FFFF)
            .wrapping_mul(OPENCV_RNG_MUL)
            .wrapping_add(rng_state >> 32);
        let pick = ((rng_state & 0xFFFF_FFFF) as usize) % count;
        let (x0, y0) = nz_points[pick];
        count -= 1;
        nz_points[pick] = nz_points[count];

        let idx0 = (y0 as usize) * wu + (x0 as usize);
        if mask[idx0] == 0 {
            continue;
        }

        let mut max_val = threshold.min(i32::MAX as u32) as i32 - 1;
        let mut max_n = 0usize;
        let mut found = false;
        let xf = f64::from(x0);
        let yf = f64::from(y0);
        for (n, &(cos_irho, sin_irho)) in trig_tab.iter().enumerate() {
            let r = (xf * cos_irho + yf * sin_irho).round_ties_even() as isize + rho_offset;
            if r >= 0 && (r as usize) < num_rho {
                let slot = &mut accum[n * num_rho + r as usize];
                *slot += 1;
                if *slot > max_val {
                    max_val = *slot;
                    max_n = n;
                    found = true;
                }
            }
        }
        if !found {
            continue;
        }

        let (cos_irho, sin_irho) = trig_tab[max_n];
        let a = -sin_irho;
        let b = cos_irho;
        let (dx0, dy0) = if a.abs() > b.abs() {
            let sx = if a > 0.0 { ONE } else { -ONE };
            let sy = (b * f64::from(ONE) / a.abs()).round_ties_even() as i32;
            (sx, sy)
        } else {
            let sx = (a * f64::from(ONE) / b.abs()).round_ties_even() as i32;
            let sy = if b > 0.0 { ONE } else { -ONE };
            (sx, sy)
        };

        let mut line_end = [(x0, y0); 2];
        for (k, &dir) in [1_i32, -1_i32].iter().enumerate() {
            let mut x_fp = (x0 << SHIFT) + (ONE >> 1);
            let mut y_fp = (y0 << SHIFT) + (ONE >> 1);
            let dx = dir * dx0;
            let dy = dir * dy0;
            let mut gap = 0i32;
            loop {
                let x = x_fp >> SHIFT;
                let y = y_fp >> SHIFT;
                if x < 0 || x >= wi || y < 0 || y >= hi {
                    break;
                }
                if mask[(y as usize) * wu + (x as usize)] != 0 {
                    gap = 0;
                    line_end[k] = (x, y);
                } else {
                    gap += 1;
                    if gap > max_gap_i {
                        break;
                    }
                }
                x_fp += dx;
                y_fp += dy;
            }
        }

        let dx_abs = f64::from((line_end[1].0 - line_end[0].0).abs());
        let dy_abs = f64::from((line_end[1].1 - line_end[0].1).abs());
        let good_line = dx_abs >= min_len || dy_abs >= min_len;

        for (k, &dir) in [1_i32, -1_i32].iter().enumerate() {
            let mut x_fp = (x0 << SHIFT) + (ONE >> 1);
            let mut y_fp = (y0 << SHIFT) + (ONE >> 1);
            let dx = dir * dx0;
            let dy = dir * dy0;
            loop {
                let x = x_fp >> SHIFT;
                let y = y_fp >> SHIFT;
                if x < 0 || x >= wi || y < 0 || y >= hi {
                    break;
                }
                let idx = (y as usize) * wu + (x as usize);
                if mask[idx] != 0 {
                    if good_line {
                        unvote_pixel(x, y, &trig_tab, rho_offset, num_rho, &mut accum);
                    }
                    mask[idx] = 0;
                }
                if (x, y) == line_end[k] {
                    break;
                }
                x_fp += dx;
                y_fp += dy;
            }
        }

        if !good_line {
            continue;
        }

        let (p0, p1) = if line_end[0].0 < line_end[1].0
            || (line_end[0].0 == line_end[1].0 && line_end[0].1 <= line_end[1].1)
        {
            (line_end[0], line_end[1])
        } else {
            (line_end[1], line_end[0])
        };
        segments.push(LineSegment {
            x1: p0.0,
            y1: p0.1,
            x2: p1.0,
            y2: p1.1,
        });
    }

    segments
}
