//! Pure-Rust computer vision primitives (filtering, morphology, connected components, geometry, and Hough lines).

pub mod components;
pub mod distance;
pub mod filters;
pub mod geometry;
pub mod hough;
pub mod morphology;

/// Pixel count threshold above which per-row/column `cv_ops` loops fan out via `rayon`.
pub(crate) const PARALLEL_PIXEL_THRESHOLD: usize = 131_072;

pub use components::{
    ComponentStats, Contour, ContourBorder, connected_components_with_stats, find_contours,
};
pub use distance::distance_transform_l2;
pub(crate) use filters::gaussian_blur_3x3;
pub use filters::{
    adaptive_threshold_gaussian_inv, adaptive_threshold_mean_inv, bilateral_filter,
    bilateral_filter_rgb, canny, gaussian_blur, otsu_threshold, rgb_to_gray, rgb_to_hsv,
};
pub use geometry::{
    ResizeFilter, RotatedRect, approx_poly_dp, arc_length, bounding_rect, contour_area,
    min_area_rect, resize_gray, resize_rgb, rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180,
    warp_affine_rgb, warp_perspective_rgb,
};
pub(crate) use geometry::{warp_affine_rgb_f64, warp_perspective_rgb_open};
pub use hough::{LineSegment, hough_lines_p};
pub use morphology::{KernelShape, dilate, erode, morph_close, morph_open};
