use image::{GrayImage, Luma};
use imageproc::contours::{BorderType, find_contours_with_threshold};

/// Bounding box and pixel area of an 8-connected foreground component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentStats {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
    pub area: u32,
}

/// Topological classification of a binary image contour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourBorder {
    Outer,
    Hole,
}

/// Closed boundary contour extracted from a binary image.
#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    pub points: Vec<(f32, f32)>,
    pub border: ContourBorder,
    pub parent: Option<usize>,
}

fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

fn union_roots(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else if rb < ra {
        parent[ra as usize] = rb;
        rb
    } else {
        ra
    }
}

#[derive(Clone, Copy)]
struct BinaryRun {
    y: u32,
    x0: u32,
    x1: u32,
    label: u32,
}

/// Extract maximal 8-connected horizontal foreground runs in `[x_off..x_off+wu, y_off..y_off+hu]`
/// from a buffer of row stride `stride` and union overlapping vertical neighbors.
fn extract_binary_runs_strided(
    raw: &[u8],
    stride: usize,
    x_off: usize,
    y_off: usize,
    wu: usize,
    hu: usize,
) -> (Vec<BinaryRun>, Vec<u32>) {
    let mut runs: Vec<BinaryRun> = Vec::with_capacity(hu * 2);
    let mut parent = vec![0u32];
    let mut prev_range = (0usize, 0usize);

    for y in 0..hu {
        let start = (y_off + y) * stride + x_off;
        let row_raw = &raw[start..start + wu];
        let row_start = runs.len();
        let mut x = 0usize;
        while x < wu {
            while x + 8 <= wu && u64::from_ne_bytes(row_raw[x..x + 8].try_into().unwrap()) == 0 {
                x += 8;
            }
            while x < wu && row_raw[x] == 0 {
                x += 1;
            }
            if x >= wu {
                break;
            }
            let x0 = x as u32;
            while x + 8 <= wu && !row_raw[x..x + 8].contains(&0) {
                x += 8;
            }
            while x < wu && row_raw[x] != 0 {
                x += 1;
            }
            runs.push(BinaryRun {
                y: y as u32,
                x0,
                x1: x as u32,
                label: 0,
            });
        }
        let row_end = runs.len();

        let (mut p_idx, p_end) = prev_range;
        for cur_idx in row_start..row_end {
            let cx0 = runs[cur_idx].x0;
            let cx1 = runs[cur_idx].x1;
            while p_idx < p_end && runs[p_idx].x1 < cx0 {
                p_idx += 1;
            }
            let mut best = 0u32;
            let mut scan = p_idx;
            while scan < p_end && runs[scan].x0 <= cx1 {
                let nl = runs[scan].label;
                best = if best == 0 {
                    nl
                } else {
                    union_roots(&mut parent, best, nl)
                };
                scan += 1;
            }
            if scan > p_idx {
                p_idx = scan - 1;
            }
            if best == 0 {
                let next = parent.len() as u32;
                parent.push(next);
                runs[cur_idx].label = next;
            } else {
                runs[cur_idx].label = best;
            }
        }
        prev_range = (row_start, row_end);
    }

    (runs, parent)
}

/// Label 8-connected nonzero components from a raw `w * h` byte slice into `labels`.
pub(crate) fn connected_components_with_stats_slice_into(
    raw: &[u8],
    w: u32,
    h: u32,
    labels: &mut Vec<u32>,
) -> Vec<ComponentStats> {
    let wu = w as usize;
    let hu = h as usize;
    let total = wu.saturating_mul(hu);
    if total == 0 || raw.len() < total {
        labels.clear();
        return Vec::new();
    }

    let (runs, mut parent) = extract_binary_runs_strided(&raw[..total], wu, 0, 0, wu, hu);
    labels.clear();
    labels.resize(total, 0);

    let mut remap = vec![0u32; parent.len()];
    let mut bounds: Vec<(u32, u32, u32, u32, u32)> = Vec::new();

    for r in &runs {
        let root = find_root(&mut parent, r.label) as usize;
        let cid = if remap[root] == 0 {
            let id = bounds.len() as u32 + 1;
            remap[root] = id;
            bounds.push((r.x0, r.y, r.x1 - 1, r.y, 0));
            id
        } else {
            remap[root]
        };
        let b = &mut bounds[(cid - 1) as usize];
        b.0 = b.0.min(r.x0);
        b.1 = b.1.min(r.y);
        b.2 = b.2.max(r.x1 - 1);
        b.3 = b.3.max(r.y);
        b.4 += r.x1 - r.x0;
        let off = (r.y as usize) * wu;
        labels[off + r.x0 as usize..off + r.x1 as usize].fill(cid);
    }

    bounds
        .into_iter()
        .map(|(min_x, min_y, max_x, max_y, area)| ComponentStats {
            left: min_x,
            top: min_y,
            width: max_x - min_x + 1,
            height: max_y - min_y + 1,
            area,
        })
        .collect()
}

/// Count 8-connected foreground components in a strided sub-rectangle `[x_off..x_off+w, y_off..y_off+h)`.
pub(crate) fn count_connected_components_strided(
    raw: &[u8],
    stride: usize,
    x_off: usize,
    y_off: usize,
    w: u32,
    h: u32,
) -> usize {
    let wu = w as usize;
    let hu = h as usize;
    if wu == 0
        || hu == 0
        || stride < x_off + wu
        || raw.len() < (y_off + hu - 1) * stride + x_off + wu
    {
        return 0;
    }
    let (_, parent) = extract_binary_runs_strided(raw, stride, x_off, y_off, wu, hu);
    (1..parent.len())
        .filter(|&i| parent[i] as usize == i)
        .count()
}

/// Label 8-connected nonzero components into `labels` (`len == w * h`) and return component stats.
pub fn connected_components_with_stats_into(
    binary: &GrayImage,
    labels: &mut Vec<u32>,
) -> Vec<ComponentStats> {
    let (w, h) = binary.dimensions();
    connected_components_with_stats_slice_into(binary.as_raw(), w, h, labels)
}

/// Label 8-connected nonzero components and return `(labels, stats)` excluding background label `0`.
///
/// `labels` has length `width * height` with `0` for background and `1..=stats.len()` for foreground
/// components in raster discovery order; `stats[label as usize - 1]` gives the component's stats.
pub fn connected_components_with_stats(binary: &GrayImage) -> (Vec<u32>, Vec<ComponentStats>) {
    let mut labels = Vec::new();
    let stats = connected_components_with_stats_into(binary, &mut labels);
    (labels, stats)
}

/// Extract outer and hole contours from all nonzero regions of `binary`.
pub fn find_contours(binary: &GrayImage) -> Vec<Contour> {
    let (w, h) = binary.dimensions();
    if w == 0 || h == 0 {
        return Vec::new();
    }

    // Pad with a 1px zero border so foreground blobs touching image edges still yield outer contours.
    let wu = w as usize;
    let hu = h as usize;
    let pw = wu + 2;
    let mut padded = GrayImage::from_pixel(w + 2, h + 2, Luma([0]));
    let src = binary.as_raw();
    let dst = padded.as_mut();
    for y in 0..hu {
        let s = y * wu;
        let d = (y + 1) * pw + 1;
        dst[d..d + wu].copy_from_slice(&src[s..s + wu]);
    }

    find_contours_with_threshold::<i32>(&padded, 0)
        .into_iter()
        .map(|c| Contour {
            points: c
                .points
                .into_iter()
                .map(|p| ((p.x - 1) as f32, (p.y - 1) as f32))
                .collect(),
            border: match c.border_type {
                BorderType::Outer => ContourBorder::Outer,
                BorderType::Hole => ContourBorder::Hole,
            },
            parent: c.parent,
        })
        .collect()
}
