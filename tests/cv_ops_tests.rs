use image::{GrayImage, Luma, Rgb, RgbImage};
use pdf_table_extractor::cv_ops::{
    ComponentStats, ContourBorder, KernelShape, LineSegment, ResizeFilter, RotatedRect,
    adaptive_threshold_mean_inv, approx_poly_dp, arc_length, bilateral_filter,
    bilateral_filter_rgb, bounding_rect, canny, connected_components_with_stats, contour_area,
    dilate, distance_transform_l2, erode, find_contours, gaussian_blur, hough_lines_p,
    min_area_rect, morph_close, morph_open, otsu_threshold, resize_gray, resize_rgb, rgb_to_gray,
    rgb_to_hsv, rotate_rgb_90_ccw, rotate_rgb_90_cw, rotate_rgb_180, warp_affine_rgb,
    warp_perspective_rgb,
};

fn draw_rect(img: &mut GrayImage, x: u32, y: u32, w: u32, h: u32, val: u8) {
    for py in y..(y + h).min(img.height()) {
        for px in x..(x + w).min(img.width()) {
            img.put_pixel(px, py, Luma([val]));
        }
    }
}

fn draw_line(img: &mut GrayImage, x0: i32, y0: i32, x1: i32, y1: i32, val: u8) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut x = x0;
    let mut y = y0;
    loop {
        if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
            img.put_pixel(x as u32, y as u32, Luma([val]));
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

#[test]
fn connected_components_returns_exact_stats_excluding_background() {
    let mut img = GrayImage::new(60, 40);
    // First disjoint rectangle: (5, 8), size 10x6, area 60
    draw_rect(&mut img, 5, 8, 10, 6, 255);
    // Second disjoint rectangle with mixed nonzero intensities to verify binary > 0 grouping: (30, 20), size 12x8, area 96
    draw_rect(&mut img, 30, 20, 12, 8, 255);
    img.put_pixel(35, 24, Luma([1]));

    let (labels, stats) = connected_components_with_stats(&img);
    assert_eq!(labels.len(), 60 * 40);
    assert_eq!(
        stats,
        vec![
            ComponentStats {
                left: 5,
                top: 8,
                width: 10,
                height: 6,
                area: 60,
            },
            ComponentStats {
                left: 30,
                top: 20,
                width: 12,
                height: 8,
                area: 96,
            },
        ]
    );
    assert_eq!(labels[0], 0);
    assert_eq!(labels[8 * 60 + 5], 1);
    assert_eq!(labels[24 * 60 + 35], 2);

    // 8-connectivity across diagonal pixels
    let mut diag = GrayImage::new(4, 4);
    diag.put_pixel(0, 0, Luma([255]));
    diag.put_pixel(1, 1, Luma([42]));
    let (_, diag_stats) = connected_components_with_stats(&diag);
    assert_eq!(diag_stats.len(), 1);
    assert_eq!(
        diag_stats[0],
        ComponentStats {
            left: 0,
            top: 0,
            width: 2,
            height: 2,
            area: 2,
        }
    );

    // U-shape merges separate top arms via bottom bridge
    let mut u_shape = GrayImage::new(10, 10);
    draw_rect(&mut u_shape, 1, 1, 2, 6, 255);
    draw_rect(&mut u_shape, 7, 1, 2, 6, 255);
    draw_rect(&mut u_shape, 1, 6, 8, 2, 255);
    let (u_labels, u_stats) = connected_components_with_stats(&u_shape);
    assert_eq!(u_stats.len(), 1);
    assert_eq!(u_labels[11], 1);
    assert_eq!(u_labels[18], 1);
    assert_eq!(
        u_stats[0],
        ComponentStats {
            left: 1,
            top: 1,
            width: 8,
            height: 7,
            area: 36,
        }
    );

    // Empty and all-zero inputs
    let (empty_l, empty_s) = connected_components_with_stats(&GrayImage::new(0, 0));
    assert!(empty_l.is_empty() && empty_s.is_empty());
    let (zero_l, zero_s) = connected_components_with_stats(&GrayImage::new(8, 8));
    assert_eq!(zero_l, vec![0; 64]);
    assert!(zero_s.is_empty());
}

#[test]
fn morph_open_rect_preserves_horizontal_line_and_eliminates_dot() {
    let mut img = GrayImage::new(100, 100);
    // 60px horizontal line at y=20, x=15..75
    draw_rect(&mut img, 15, 20, 60, 1, 255);
    // 5x5 dot at (40, 60)
    draw_rect(&mut img, 40, 60, 5, 5, 255);

    let opened = morph_open(&img, 40, 1, KernelShape::Rect);
    // OpenCV anchor=kw/2=20 shifts even-kernel open by +1px (`15..75` -> `16..=75`, length 60).
    let line_count = (0..100)
        .filter(|&x| opened.get_pixel(x, 20)[0] == 255)
        .count();
    assert_eq!(line_count, 60);
    for x in 16..76 {
        assert_eq!(opened.get_pixel(x, 20)[0], 255, "line pixel {x} lost");
    }
    for y in 55..70 {
        for x in 35..50 {
            assert_eq!(opened.get_pixel(x, y)[0], 0, "dot leaked at ({x},{y})");
        }
    }

    // Odd kernel preserves exact span `15..75`
    let opened_odd = morph_open(&img, 39, 1, KernelShape::Rect);
    for x in 15..75 {
        assert_eq!(opened_odd.get_pixel(x, 20)[0], 255);
    }

    // Vertical line preservation
    let mut vimg = GrayImage::new(80, 100);
    draw_rect(&mut vimg, 30, 10, 1, 60, 255);
    draw_rect(&mut vimg, 60, 60, 4, 4, 255);
    let vopened = morph_open(&vimg, 1, 40, KernelShape::Rect);
    for y in 11..71 {
        assert_eq!(vopened.get_pixel(30, y)[0], 255);
    }
    assert_eq!(vopened.get_pixel(61, 61)[0], 0);
}

#[test]
fn morphology_ellipse_and_edge_cases() {
    // Single center pixel dilated by 5x5 ellipse should exclude corners of 5x5 box
    let mut dot = GrayImage::new(9, 9);
    dot.put_pixel(4, 4, Luma([255]));
    let dil_e = dilate(&dot, 5, 5, KernelShape::Ellipse);
    assert_eq!(dil_e.get_pixel(4, 2)[0], 255);
    assert_eq!(dil_e.get_pixel(2, 4)[0], 255);
    assert_eq!(dil_e.get_pixel(2, 2)[0], 0);
    assert_eq!(dil_e.get_pixel(6, 6)[0], 0);

    // morph_close bridges 2px gap
    let mut gap = GrayImage::new(15, 5);
    draw_rect(&mut gap, 2, 2, 4, 1, 255);
    draw_rect(&mut gap, 8, 2, 4, 1, 255);
    let closed = morph_close(&gap, 5, 1, KernelShape::Rect);
    assert_eq!(closed.get_pixel(6, 2)[0], 255);
    assert_eq!(closed.get_pixel(7, 2)[0], 255);

    // erode preserves border-touching full span (OpenCV BORDER_CONSTANT semantics)
    let full = GrayImage::from_pixel(10, 5, Luma([255]));
    let eroded = erode(&full, 4, 1, KernelShape::Rect);
    assert!(eroded.pixels().all(|p| p[0] == 255));

    // Degenerate dimensions and 1x1 / 0x0 kernels
    assert_eq!(
        erode(&GrayImage::new(0, 0), 3, 3, KernelShape::Rect).dimensions(),
        (0, 0)
    );
    assert_eq!(dilate(&dot, 1, 1, KernelShape::Ellipse), dot);
    assert_eq!(erode(&dot, 0, 3, KernelShape::Rect), dot);
}

#[test]
fn hough_lines_p_detects_tilted_line_deterministically() {
    let mut edges = GrayImage::new(200, 100);
    let angle_rad = 4.0_f64.to_radians();
    let x0 = 20;
    let y0 = 40;
    let x1 = x0 + (150.0 * angle_rad.cos()).round() as i32;
    let y1 = y0 + (150.0 * angle_rad.sin()).round() as i32;
    draw_line(&mut edges, x0, y0, x1, y1, 255);

    let segs1 = hough_lines_p(&edges, 1.0, std::f64::consts::PI / 360.0, 40, 60.0, 5.0);
    let segs2 = hough_lines_p(&edges, 1.0, std::f64::consts::PI / 360.0, 40, 60.0, 5.0);
    assert_eq!(segs1, segs2, "PPHT must be deterministic across runs");
    assert!(!segs1.is_empty(), "expected at least one detected segment");

    let best: LineSegment = *segs1
        .iter()
        .max_by_key(|s| ((s.x2 - s.x1) as i64).pow(2) + ((s.y2 - s.y1) as i64).pow(2))
        .unwrap();
    let deg = ((best.y2 - best.y1) as f64)
        .atan2((best.x2 - best.x1) as f64)
        .to_degrees();
    assert!(
        (deg - 4.0).abs() <= 0.5,
        "expected angle near +4.0 deg, got {deg}"
    );

    // Tilted line through gaussian_blur -> canny -> hough_lines_p pipeline
    let mut scan = GrayImage::from_pixel(240, 120, Luma([255]));
    let tilt = (-3.0_f64).to_radians();
    let sx0 = 20;
    let sy0 = 60;
    let sx1 = sx0 + (180.0 * tilt.cos()).round() as i32;
    let sy1 = sy0 + (180.0 * tilt.sin()).round() as i32;
    draw_line(&mut scan, sx0, sy0, sx1, sy1, 20);
    draw_line(&mut scan, sx0, sy0 + 1, sx1, sy1 + 1, 20);
    let scan_edges = canny(&gaussian_blur(&scan, 1.0), 50.0, 150.0);
    let scan_segs = hough_lines_p(
        &scan_edges,
        1.0,
        std::f64::consts::PI / 360.0,
        50,
        70.0,
        10.0,
    );
    assert!(!scan_segs.is_empty());
    let main_seg = scan_segs
        .iter()
        .max_by_key(|s| ((s.x2 - s.x1) as i64).pow(2) + ((s.y2 - s.y1) as i64).pow(2))
        .unwrap();
    let scan_deg = ((main_seg.y2 - main_seg.y1) as f64)
        .atan2((main_seg.x2 - main_seg.x1) as f64)
        .to_degrees();
    assert!(
        (scan_deg - (-3.0)).abs() <= 0.5,
        "expected angle near -3.0 deg, got {scan_deg}"
    );

    // Degenerate inputs
    assert!(hough_lines_p(&GrayImage::new(0, 0), 1.0, 0.01, 10, 10.0, 2.0).is_empty());
    assert!(hough_lines_p(&GrayImage::new(50, 50), 1.0, 0.01, 10, 10.0, 2.0).is_empty());
    assert!(hough_lines_p(&edges, 0.0, 0.01, 10, 10.0, 2.0).is_empty());
    assert!(hough_lines_p(&edges, 1.0, 0.01, 0, 10.0, 2.0).is_empty());
}

#[test]
fn distance_transform_l2_matches_exact_euclidean_distance() {
    // 21x21 solid square (radius 10) centered inside 25x25 black background
    let mut padded = GrayImage::new(25, 25);
    draw_rect(&mut padded, 2, 2, 21, 21, 255);
    let dt = distance_transform_l2(&padded);
    assert_eq!(dt.len(), 25 * 25);
    assert_eq!(dt[0], 0.0);
    let center = dt[12 * 25 + 12];
    assert!((center - 11.0).abs() <= 0.05, "center distance={center}");
    // Inner square corner (2, 2) is adjacent to background (1, 2) and (2, 1) -> dist 1.0
    assert!((dt[2 * 25 + 2] - 1.0).abs() <= 1e-4);

    // Solid 21x21 all-foreground square also measures exact distance 11.0 to exterior
    let solid = GrayImage::from_pixel(21, 21, Luma([255]));
    let dt_solid = distance_transform_l2(&solid);
    assert!((dt_solid[10 * 21 + 10] - 11.0).abs() <= 0.05);

    assert!(distance_transform_l2(&GrayImage::new(0, 0)).is_empty());
    assert_eq!(distance_transform_l2(&GrayImage::new(5, 4)), vec![0.0; 20]);
}

#[test]
fn min_area_rect_recovers_rotated_dimensions_and_angle() {
    let theta = 30.0_f32.to_radians();
    let (s, c) = theta.sin_cos();
    let corners = [
        (-20.0_f32, -5.0_f32),
        (20.0, -5.0),
        (20.0, 5.0),
        (-20.0, 5.0),
    ];
    let rotated: Vec<(f32, f32)> = corners
        .iter()
        .map(|&(x, y)| (100.0 + x * c - y * s, 50.0 + x * s + y * c))
        .collect();

    let rect: RotatedRect = min_area_rect(&rotated).expect("valid rect");
    assert!((rect.cx - 100.0).abs() <= 0.5);
    assert!((rect.cy - 50.0).abs() <= 0.5);
    let (short, long) = if rect.width < rect.height {
        (rect.width, rect.height)
    } else {
        (rect.height, rect.width)
    };
    assert!((long - 40.0).abs() <= 0.5, "long={long}");
    assert!((short - 10.0).abs() <= 0.5, "short={short}");

    // Match 30 deg mod 90 deg depending on which axis was normalized
    let tilt = rect.angle_deg.rem_euclid(90.0);
    assert!(
        (tilt - 30.0).abs() <= 0.5 || (tilt - 60.0).abs() <= 0.5,
        "unexpected angle_deg={}",
        rect.angle_deg
    );

    // Degenerate point sets
    assert!(min_area_rect(&[]).is_none());
    assert!(min_area_rect(&[(f32::NAN, 1.0)]).is_none());
    let one = min_area_rect(&[(5.0, 7.0)]).unwrap();
    assert_eq!(
        (one.cx, one.cy, one.width, one.height),
        (5.0, 7.0, 0.0, 0.0)
    );
    let dup = min_area_rect(&[(3.0, 4.0), (3.0, 4.0), (3.0, 4.0)]).unwrap();
    assert_eq!(
        (dup.cx, dup.cy, dup.width, dup.height),
        (3.0, 4.0, 0.0, 0.0)
    );
    let collinear = min_area_rect(&[(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]).unwrap();
    assert!((collinear.cx - 5.0).abs() <= 1e-4 && (collinear.cy - 5.0).abs() <= 1e-4);
    assert!(collinear.width.min(collinear.height) <= 1e-4);
    let two = min_area_rect(&[(0.0, 0.0), (3.0, 4.0)]).unwrap();
    assert!((two.width - 5.0).abs() <= 1e-4 && two.height == 0.0);

    // Nearly-collinear points along a 60 deg line stay clean without NaN/non-zero noise angle.
    let eps = min_area_rect(&[(0.0, 0.0), (10.0, 17.320508), (5.0, 8.660254 + 1e-13)]).unwrap();
    assert!(eps.angle_deg.is_finite());
    assert!((eps.angle_deg - 60.0).abs() <= 0.5, "got {}", eps.angle_deg);
    assert_eq!(eps.width.min(eps.height), 0.0);
}

#[test]
fn rgb_to_hsv_and_rgb_to_gray_match_opencv_ranges() {
    let mut rgb = RgbImage::new(6, 1);
    let inputs = [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [0, 0, 0],
        [255, 255, 255],
        [200, 100, 150],
    ];
    for (x, &px) in inputs.iter().enumerate() {
        rgb.put_pixel(x as u32, 0, Rgb(px));
    }

    let hsv = rgb_to_hsv(&rgb);
    assert_eq!(
        hsv,
        vec![
            [0, 255, 255],
            [60, 255, 255],
            [120, 255, 255],
            [0, 0, 0],
            [0, 0, 255],
            [165, 127, 200],
        ]
    );

    let gray = rgb_to_gray(&rgb);
    assert_eq!(gray.dimensions(), (6, 1));
    assert_eq!(gray.get_pixel(0, 0)[0], 76); // round(0.299 * 255)
    assert_eq!(gray.get_pixel(1, 0)[0], 150); // round(0.587 * 255)
    assert_eq!(gray.get_pixel(2, 0)[0], 29); // round(0.114 * 255)
    assert_eq!(gray.get_pixel(3, 0)[0], 0);
    assert_eq!(gray.get_pixel(4, 0)[0], 255);

    assert!(rgb_to_hsv(&RgbImage::new(0, 0)).is_empty());
    assert_eq!(rgb_to_gray(&RgbImage::new(0, 0)).dimensions(), (0, 0));
}

#[test]
fn filters_threshold_blur_canny_and_bilateral_handle_normal_and_edge_cases() {
    // Adaptive threshold matches OpenCV on 5x5 ramp with C=0
    let ramp = GrayImage::from_raw(
        5,
        5,
        vec![
            10, 20, 30, 40, 50, //
            15, 25, 35, 45, 55, //
            20, 30, 40, 50, 60, //
            25, 35, 45, 55, 65, //
            30, 40, 50, 60, 70,
        ],
    )
    .unwrap();
    let adapt = adaptive_threshold_mean_inv(&ramp, 3, 0);
    assert_eq!(
        adapt.as_raw().as_slice(),
        &[
            255, 255, 255, 255, 0, //
            255, 255, 255, 255, 0, //
            255, 255, 255, 255, 0, //
            255, 255, 255, 255, 0, //
            255, 0, 0, 0, 0,
        ]
    );

    // Otsu bimodal separation (both non-inverted and inverted)
    let mut bimodal = GrayImage::from_pixel(20, 20, Luma([220]));
    draw_rect(&mut bimodal, 5, 5, 10, 10, 30);
    let (thresh, bin) = otsu_threshold(&bimodal, false);
    let (thresh_inv, bin_inv) = otsu_threshold(&bimodal, true);
    assert_eq!(thresh, thresh_inv);
    assert!((30..220).contains(&thresh));
    assert_eq!(bin.get_pixel(0, 0)[0], 255);
    assert_eq!(bin.get_pixel(10, 10)[0], 0);
    assert_eq!(bin_inv.get_pixel(0, 0)[0], 0);
    assert_eq!(bin_inv.get_pixel(10, 10)[0], 255);

    // Bilateral smooths noise inside uniform region while keeping sharp step edge
    let mut step = GrayImage::from_pixel(16, 16, Luma([20]));
    draw_rect(&mut step, 8, 0, 8, 16, 220);
    step.put_pixel(3, 8, Luma([40]));
    let bil = bilateral_filter(&step, 5, 35.0, 35.0);
    assert!(bil.get_pixel(3, 8)[0] < 35);
    assert!(bil.get_pixel(7, 8)[0] < 50 && bil.get_pixel(8, 8)[0] > 190);

    let step_rgb = RgbImage::from_fn(8, 8, |x, _| {
        if x < 4 {
            Rgb([10, 20, 30])
        } else {
            Rgb([200, 210, 220])
        }
    });
    assert_eq!(
        bilateral_filter_rgb(&step_rgb, 0, 25.0, 2.0).dimensions(),
        (8, 8)
    );

    // Gaussian blur & Canny detect box outline
    let blurred = gaussian_blur(&bimodal, 1.0);
    assert_eq!(blurred.dimensions(), (20, 20));
    let edges = canny(&bimodal, 50.0, 150.0);
    assert!(edges.pixels().any(|p| p[0] == 255));

    // Empty and degenerate guards must not panic
    assert_eq!(
        adaptive_threshold_mean_inv(&GrayImage::new(0, 0), 15, 10).dimensions(),
        (0, 0)
    );
    assert_eq!(otsu_threshold(&GrayImage::new(0, 0), false).0, 0);
    assert_eq!(
        bilateral_filter(&GrayImage::new(0, 0), 5, 35.0, 35.0).dimensions(),
        (0, 0)
    );
    assert_eq!(bilateral_filter(&step, 5, 0.0, 35.0), step);
    assert_eq!(gaussian_blur(&step, 0.0), step);
    assert_eq!(
        canny(&GrayImage::new(2, 2), 50.0, 150.0).dimensions(),
        (2, 2)
    );
    assert_eq!(canny(&bimodal, 200.0, 50.0).dimensions(), (20, 20));
}

#[test]
fn geometry_resize_warp_rotate_and_contours_work_accurately() {
    // Resize RGB & Gray with Area/Linear/Cubic
    let solid = RgbImage::from_pixel(40, 20, Rgb([12, 34, 56]));
    for filter in [
        ResizeFilter::Area,
        ResizeFilter::Linear,
        ResizeFilter::Cubic,
    ] {
        let out = resize_rgb(&solid, 10, 5, filter);
        assert_eq!(out.dimensions(), (10, 5));
        assert_eq!(out.get_pixel(5, 2).0, [12, 34, 56]);
    }
    assert_eq!(
        resize_gray(
            &GrayImage::from_pixel(20, 20, Luma([77])),
            5,
            5,
            ResizeFilter::Area
        )
        .get_pixel(2, 2)[0],
        77
    );
    assert_eq!(
        resize_rgb(&solid, 0, 5, ResizeFilter::Linear).dimensions(),
        (0, 5)
    );

    // Rotations
    let mut asym = RgbImage::new(3, 2);
    asym.put_pixel(0, 0, Rgb([1, 0, 0]));
    asym.put_pixel(2, 1, Rgb([2, 0, 0]));
    let r90 = rotate_rgb_90_cw(&asym);
    assert_eq!(r90.dimensions(), (2, 3));
    assert_eq!(r90.get_pixel(1, 0).0, [1, 0, 0]);
    assert_eq!(rotate_rgb_90_ccw(&r90), asym);
    assert_eq!(rotate_rgb_180(&rotate_rgb_180(&asym)), asym);
    assert_eq!(rotate_rgb_90_cw(&RgbImage::new(0, 0)).dimensions(), (0, 0));

    // Warp affine translation
    let mut patch = RgbImage::from_pixel(20, 20, Rgb([0, 0, 0]));
    patch.put_pixel(3, 4, Rgb([200, 100, 50]));
    let shifted = warp_affine_rgb(&patch, [1.0, 0.0, 5.0, 0.0, 1.0, 3.0], 20, 20, [9, 9, 9]);
    assert_eq!(shifted.get_pixel(8, 7).0, [200, 100, 50]);
    assert_eq!(shifted.get_pixel(0, 0).0, [9, 9, 9]);

    // Warp perspective maps src_quad [TL, TR, BR, BL] -> destination corners
    let mut src = RgbImage::new(40, 40);
    for y in 0..40 {
        for x in 0..40 {
            let r = if x < 20 { 200 } else { 40 };
            let g = if y < 20 { 220 } else { 30 };
            src.put_pixel(x, y, Rgb([r, g, 100]));
        }
    }
    // Crop quadrant (5..35, 5..35) with 180-deg flip via quad order [BR, BL, TL, TR]
    let warped = warp_perspective_rgb(
        &src,
        [(34.0, 34.0), (5.0, 34.0), (5.0, 5.0), (34.0, 5.0)],
        20,
        12,
    );
    assert_eq!(warped.dimensions(), (20, 12));
    // TL of warped corresponds to (34, 34) in src -> [40, 30, 100]
    assert_eq!(warped.get_pixel(0, 0).0, [40, 30, 100]);
    // BR of warped corresponds to (5, 5) in src -> [200, 220, 100]
    assert_eq!(warped.get_pixel(19, 11).0, [200, 220, 100]);

    // Tilted quadrilateral perspective warp straightens rotated patch
    let mut tilted_src = RgbImage::from_pixel(100, 100, Rgb([0, 0, 0]));
    let ang = 25.0_f32.to_radians();
    let (sa, ca) = ang.sin_cos();
    for y in 0..100 {
        for x in 0..100 {
            let dx = x as f32 - 50.0;
            let dy = y as f32 - 50.0;
            let u = dx * ca + dy * sa;
            let v = -dx * sa + dy * ca;
            if u.abs() <= 20.0 && v.abs() <= 10.0 {
                let color = if u < 0.0 {
                    Rgb([240, 20, 20])
                } else {
                    Rgb([20, 240, 20])
                };
                tilted_src.put_pixel(x, y, color);
            }
        }
    }
    let pt = |u: f32, v: f32| (50.0 + u * ca - v * sa, 50.0 + u * sa + v * ca);
    let straight = warp_perspective_rgb(
        &tilted_src,
        [
            pt(-18.0, -8.0),
            pt(18.0, -8.0),
            pt(18.0, 8.0),
            pt(-18.0, 8.0),
        ],
        36,
        16,
    );
    assert!(straight.get_pixel(6, 8).0[0] > 180);
    assert!(straight.get_pixel(30, 8).0[1] > 180);

    // Degenerate perspective must not panic
    assert_eq!(
        warp_perspective_rgb(&src, [(0.0, 0.0); 4], 10, 10).dimensions(),
        (10, 10)
    );

    // Contours: hollow frame (outer + inner hole) plus edge-touching square
    let mut canvas = GrayImage::new(25, 25);
    draw_rect(&mut canvas, 5, 5, 10, 10, 255);
    let contours = find_contours(&canvas);
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].border, ContourBorder::Outer);
    assert!((contour_area(&contours[0].points) - 81.0).abs() <= 1e-3);
    assert!((arc_length(&contours[0].points, true) - 36.0).abs() <= 1e-3);
    assert_eq!(bounding_rect(&contours[0].points), Some((5, 5, 10, 10)));
    let poly = approx_poly_dp(&contours[0].points, 0.04 * 36.0, true);
    assert_eq!(poly.len(), 4);

    // Edge-touching box at x=0, y=0 must still yield outer contour
    let mut edge_box = GrayImage::new(12, 12);
    draw_rect(&mut edge_box, 0, 0, 6, 6, 255);
    let edge_contours = find_contours(&edge_box);
    assert_eq!(edge_contours.len(), 1);
    assert_eq!(bounding_rect(&edge_contours[0].points), Some((0, 0, 6, 6)));

    // Hollow frame yields Outer contour plus inner Hole contour
    let mut frame = GrayImage::new(24, 24);
    draw_rect(&mut frame, 4, 4, 16, 16, 255);
    draw_rect(&mut frame, 8, 8, 8, 8, 0);
    let frame_contours = find_contours(&frame);
    assert_eq!(frame_contours.len(), 2);
    assert_eq!(frame_contours[0].border, ContourBorder::Outer);
    assert_eq!(frame_contours[1].border, ContourBorder::Hole);
    assert_eq!(frame_contours[1].parent, Some(0));

    // Degenerate polygon helpers
    assert_eq!(contour_area(&[(0.0, 0.0), (1.0, 1.0)]), 0.0);
    assert_eq!(arc_length(&[], true), 0.0);
    assert_eq!(arc_length(&[(0.0, 0.0), (3.0, 4.0)], true), 10.0);
    assert!(approx_poly_dp(&[], 1.0, true).is_empty());
    assert!(bounding_rect(&[]).is_none());
}

#[test]
fn large_image_parallel_cv_ops_match_sequential_and_are_deterministic() {
    // 512x256 (= 131_072 px) triggers rayon parallelism across 4 64-row bands;
    // 512x255 (= 130_560 px) stays strictly sequential.
    let w = 512u32;
    let h_par = 256u32;
    let h_seq = 255u32;
    let safe_rows = 224usize;
    let safe_px = safe_rows * (w as usize);

    let pattern_gray = |x: u32, y: u32| -> Luma<u8> {
        let v = ((x.wrapping_mul(37) ^ y.wrapping_mul(53)).wrapping_add(x / 3 + y * 5)) % 256;
        Luma([v as u8])
    };
    let pattern_rgb = |x: u32, y: u32| -> Rgb<u8> {
        Rgb([
            ((x * 7 + y * 13) % 256) as u8,
            ((x * 19 + y * 3) % 256) as u8,
            ((x * 5 + y * 29) % 256) as u8,
        ])
    };
    let pattern_bin = |x: u32, y: u32| -> Luma<u8> {
        // Regular grid of zeros every 32px so nearest zero in rows 0..224 is unaffected by y=255.
        if (x % 32 == 16 && y % 32 == 16) || (x + y).is_multiple_of(11) {
            Luma([0])
        } else {
            Luma([255])
        }
    };

    let gray_par = GrayImage::from_fn(w, h_par, pattern_gray);
    let gray_seq = GrayImage::from_fn(w, h_seq, pattern_gray);
    let rgb_par = RgbImage::from_fn(w, h_par, pattern_rgb);
    let rgb_seq = RgbImage::from_fn(w, h_seq, pattern_rgb);
    let bin_par = GrayImage::from_fn(w, h_par, pattern_bin);
    let bin_seq = GrayImage::from_fn(w, h_seq, pattern_bin);

    // 1. Morphology (Rect horizontal, vertical, 2D rect, and Ellipse)
    for (kw, kh, shape) in [
        (25, 1, KernelShape::Rect),
        (1, 15, KernelShape::Rect),
        (9, 11, KernelShape::Rect),
        (7, 7, KernelShape::Ellipse),
    ] {
        let op1 = morph_open(&bin_par, kw, kh, shape);
        let op2 = morph_open(&bin_par, kw, kh, shape);
        assert_eq!(op1, op2, "morph_open must be deterministic");
        let op_seq = morph_open(&bin_seq, kw, kh, shape);
        assert_eq!(&op1.as_raw()[..safe_px], &op_seq.as_raw()[..safe_px]);

        let cl1 = morph_close(&bin_par, kw, kh, shape);
        let cl_seq = morph_close(&bin_seq, kw, kh, shape);
        assert_eq!(&cl1.as_raw()[..safe_px], &cl_seq.as_raw()[..safe_px]);
    }

    // 2. Felzenszwalb-Huttenlocher L2 distance transform (with background and all-foreground)
    let dt1 = distance_transform_l2(&bin_par);
    let dt2 = distance_transform_l2(&bin_par);
    assert_eq!(dt1, dt2);
    let dt_seq = distance_transform_l2(&bin_seq);
    assert_eq!(&dt1[..safe_px], &dt_seq[..safe_px]);

    let all_fg = GrayImage::from_pixel(w, h_par, Luma([255]));
    let dt_fg = distance_transform_l2(&all_fg);
    assert_eq!(dt_fg.len(), (w * h_par) as usize);
    assert_eq!(dt_fg[0], 1.0);
    assert_eq!(dt_fg[127 * (w as usize) + 255], 128.0);

    // 3. Color conversions, adaptive threshold, Otsu, and bilateral filters
    let g_par = rgb_to_gray(&rgb_par);
    let g_seq = rgb_to_gray(&rgb_seq);
    assert_eq!(
        &g_par.as_raw()[..(w * h_seq) as usize],
        g_seq.as_raw().as_slice()
    );

    let hsv_par = rgb_to_hsv(&rgb_par);
    let hsv_seq = rgb_to_hsv(&rgb_seq);
    assert_eq!(&hsv_par[..(w * h_seq) as usize], hsv_seq.as_slice());

    let ad_par1 = adaptive_threshold_mean_inv(&gray_par, 15, 5);
    let ad_par2 = adaptive_threshold_mean_inv(&gray_par, 15, 5);
    assert_eq!(ad_par1, ad_par2);
    let ad_seq = adaptive_threshold_mean_inv(&gray_seq, 15, 5);
    assert_eq!(&ad_par1.as_raw()[..safe_px], &ad_seq.as_raw()[..safe_px]);

    let (ot1, oimg1) = otsu_threshold(&gray_par, true);
    let (ot2, oimg2) = otsu_threshold(&gray_par, true);
    assert_eq!(ot1, ot2);
    assert_eq!(oimg1, oimg2);

    let bf_g1 = bilateral_filter(&gray_par, 5, 35.0, 35.0);
    let bf_g2 = bilateral_filter(&gray_par, 5, 35.0, 35.0);
    assert_eq!(bf_g1, bf_g2);
    let bf_g_seq = bilateral_filter(&gray_seq, 5, 35.0, 35.0);
    assert_eq!(&bf_g1.as_raw()[..safe_px], &bf_g_seq.as_raw()[..safe_px]);

    let bf_rgb1 = bilateral_filter_rgb(&rgb_par, 5, 35.0, 35.0);
    let bf_rgb2 = bilateral_filter_rgb(&rgb_par, 5, 35.0, 35.0);
    assert_eq!(bf_rgb1, bf_rgb2);
    let bf_rgb_seq = bilateral_filter_rgb(&rgb_seq, 5, 35.0, 35.0);
    assert_eq!(
        &bf_rgb1.as_raw()[..safe_px * 3],
        &bf_rgb_seq.as_raw()[..safe_px * 3]
    );
}
