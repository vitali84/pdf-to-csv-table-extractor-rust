//! Page deskewing, denoising, cell text cleaning, and mixed-script OCR homoglyph normalization.

use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::Arc;

use image::{GrayImage, RgbImage};

use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_script::{Script, UnicodeScript};

use crate::cv_ops::{
    ResizeFilter, bilateral_filter_rgb, canny, gaussian_blur_3x3, hough_lines_p, resize_gray,
    rgb_to_gray, warp_affine_rgb_f64,
};
use crate::models::{ExtractionConfig, FullRgbLoader, PageImage, PageSourceMode};
use crate::pdf_loader::{DEFAULT_MAX_PAGE_PIXELS, gray_to_rgb_image};

const DEFAULT_MAX_SKEW_ANGLE: f32 = 15.0;
const MIN_SKEW_IMAGE_DIM: u32 = 50;
const MAX_SKEW_ANALYSIS_DIM: u32 = 1000;
const MIN_SKEW_DEADBAND_DEG: f64 = 0.25;
const MIN_QUALIFYING_HOUGH_LINES: usize = 3;

fn estimate_skew_angle_with_max(gray: &GrayImage, max_angle: f32) -> f32 {
    let (w, h) = gray.dimensions();
    if w < MIN_SKEW_IMAGE_DIM
        || h < MIN_SKEW_IMAGE_DIM
        || !max_angle.is_finite()
        || max_angle <= 0.0
    {
        return 0.0;
    }

    // Downscale large scans for fast and stable Hough line estimation.
    let max_dim = w.max(h);
    let work: Cow<'_, GrayImage> = if max_dim > MAX_SKEW_ANALYSIS_DIM {
        let scale = f64::from(MAX_SKEW_ANALYSIS_DIM) / f64::from(max_dim);
        let dst_w = ((f64::from(w) * scale).floor() as u32).max(1);
        let dst_h = ((f64::from(h) * scale).floor() as u32).max(1);
        Cow::Owned(resize_gray(gray, dst_w, dst_h, ResizeFilter::Area))
    } else {
        Cow::Borrowed(gray)
    };

    let blurred = gaussian_blur_3x3(work.as_ref());
    let edges = canny(&blurred, 50.0, 150.0);
    let min_line_len = ((f64::from(work.width()) * 0.12).floor() as usize).max(40) as f64;
    let lines = hough_lines_p(&edges, 1.0, PI / 360.0, 70, min_line_len, 10.0);
    if lines.is_empty() {
        return 0.0;
    }

    let max_abs_angle = f64::from(max_angle);
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for seg in lines {
        let dx = f64::from(seg.x2 - seg.x1);
        let dy = f64::from(seg.y2 - seg.y1);
        let len = dx.hypot(dy);
        if len < min_line_len {
            continue;
        }
        let mut angle = dy.atan2(dx).to_degrees();
        if angle < -90.0 {
            angle += 180.0;
        } else if angle > 90.0 {
            angle -= 180.0;
        }
        if angle.abs() <= max_abs_angle {
            samples.push((angle, len));
        }
    }

    if samples.len() < MIN_QUALIFYING_HOUGH_LINES {
        return 0.0;
    }

    // Weighted median resists stray diagonal strokes and graphics.
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_weight: f64 = samples.iter().map(|&(_, w)| w).sum();
    if total_weight <= 0.0 {
        return 0.0;
    }

    let half = 0.5 * total_weight;
    let mut cum = 0.0_f64;
    let mut estimated = samples.last().map_or(0.0, |&(a, _)| a);
    for &(angle, weight) in &samples {
        cum += weight;
        if cum >= half {
            estimated = angle;
            break;
        }
    }

    if estimated.abs() < MIN_SKEW_DEADBAND_DEG {
        0.0
    } else {
        estimated as f32
    }
}

/// Estimate scan tilt angle in degrees within `[-15.0, 15.0]`, returning `0.0` when straight.
pub fn estimate_skew_angle(gray: &GrayImage) -> f32 {
    estimate_skew_angle_with_max(gray, DEFAULT_MAX_SKEW_ANGLE)
}

fn rotate_deskew_rgb(img: &RgbImage, angle_deg: f32, pixel_budget: u64) -> RgbImage {
    let (w, h) = (f64::from(img.width()), f64::from(img.height()));
    let cx = w / 2.0;
    let cy = h / 2.0;
    let rad = f64::from(angle_deg).to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();

    // Positive `angle_deg` from atan2(dy, dx) means lines slope downward left-to-right,
    // so OpenCV getRotationMatrix2D(+angle) rotates counter-clockwise to level them.
    let exp_w = (h * sin_a.abs() + w * cos_a.abs()).round().max(1.0) as u64;
    let exp_h = (h * cos_a.abs() + w * sin_a.abs()).round().max(1.0) as u64;
    let (new_w, new_h) = if pixel_budget > 0 && exp_w.saturating_mul(exp_h) > pixel_budget {
        // Cap canvas expansion to original (w, h) so high-aspect-ratio scans cannot OOM.
        (img.width(), img.height())
    } else {
        (
            u32::try_from(exp_w).unwrap_or(img.width()),
            u32::try_from(exp_h).unwrap_or(img.height()),
        )
    };
    let tx = (f64::from(new_w) / 2.0) - (cos_a * cx + sin_a * cy);
    let ty = (f64::from(new_h) / 2.0) - (-sin_a * cx + cos_a * cy);

    warp_affine_rgb_f64(
        img,
        [cos_a, sin_a, tx, -sin_a, cos_a, ty],
        new_w,
        new_h,
        [255, 255, 255],
    )
}

/// Rotate a slightly skewed scan back to horizontal with white border fill, returning `(image, angle)`.
pub fn deskew_image(img: &RgbImage, max_angle: f32) -> (RgbImage, f32) {
    deskew_image_with_budget(img, max_angle, Some(DEFAULT_MAX_PAGE_PIXELS))
}

/// Rotate a slightly skewed scan back to horizontal while respecting an optional `max_pixels` cap.
///
/// Passing `None` or `Some(0)` disables the pixel cap (allowing unbounded canvas expansion).
pub fn deskew_image_with_budget(
    img: &RgbImage,
    max_angle: f32,
    max_pixels: Option<u64>,
) -> (RgbImage, f32) {
    let (w, h) = img.dimensions();
    if w < MIN_SKEW_IMAGE_DIM
        || h < MIN_SKEW_IMAGE_DIM
        || !max_angle.is_finite()
        || max_angle <= 0.0
    {
        return (img.clone(), 0.0);
    }

    let pixel_budget = max_pixels.unwrap_or(0);
    if pixel_budget > 0 && u64::from(w).saturating_mul(u64::from(h)) > pixel_budget {
        return (img.clone(), 0.0);
    }

    let gray = rgb_to_gray(img);
    let angle = estimate_skew_angle_with_max(&gray, max_angle);
    if angle == 0.0 {
        return (img.clone(), 0.0);
    }
    (rotate_deskew_rgb(img, angle, pixel_budget), angle)
}

/// Apply edge-preserving bilateral denoising suitable for noisy scans.
pub fn denoise_image(img: &RgbImage) -> RgbImage {
    if img.width() == 0 || img.height() == 0 {
        return img.clone();
    }
    bilateral_filter_rgb(img, 5, 35.0, 35.0)
}

/// Apply configured deskew and denoising preprocessing to a [`PageImage`].
pub fn preprocess_page(page: PageImage, config: &ExtractionConfig) -> PageImage {
    // Pure-vector rendered PDF pages with native text are mathematically straight;
    // skipping Hough deskew preserves exact native token coordinates unless a raster scan is present.
    let should_deskew = config.deskew
        && !(page.has_native_text
            && page.source_mode == PageSourceMode::Render
            && !page.has_raster_scan);

    let mut img = page.image;
    let mut skew_angle = page.skew_angle;
    let mut rotated_now = false;
    let mut cached_gray = page.gray;

    if (should_deskew || config.denoise)
        && (img.width() == 0 || img.height() == 0)
        && let Some(ref g) = cached_gray
    {
        img = gray_to_rgb_image(g);
    }

    if should_deskew {
        let pixel_budget = config.max_page_pixels.unwrap_or(0);
        let within_budget = pixel_budget == 0
            || u64::from(img.width()).saturating_mul(u64::from(img.height())) <= pixel_budget;
        if within_budget {
            let gray_for_skew = match cached_gray {
                Some(g) if g.dimensions() == img.dimensions() => g,
                _ => rgb_to_gray(&img),
            };
            let estimated = estimate_skew_angle_with_max(&gray_for_skew, DEFAULT_MAX_SKEW_ANGLE);
            if estimated != 0.0 {
                img = rotate_deskew_rgb(&img, estimated, pixel_budget);
                skew_angle = estimated;
                rotated_now = true;
                cached_gray = None;
            } else {
                cached_gray = Some(gray_for_skew);
            }
        }
    }

    if config.denoise {
        img = denoise_image(&img);
        cached_gray = None;
    }

    let keep_native = page.has_native_text && !rotated_now;
    let (width, height) = if img.width() > 0 && img.height() > 0 {
        img.dimensions()
    } else if let Some(ref g) = cached_gray {
        g.dimensions()
    } else {
        (page.width, page.height)
    };
    let ensure_full_rgb: Option<FullRgbLoader> = if rotated_now {
        None
    } else if config.denoise {
        page.ensure_full_rgb
            .map(|orig| -> FullRgbLoader { Arc::new(move || Ok(denoise_image(&orig()?))) })
    } else {
        page.ensure_full_rgb
    };

    PageImage {
        page_number: page.page_number,
        image_index: page.image_index,
        image: img,
        width,
        height,
        source_mode: page.source_mode,
        skew_angle,
        rotation_angle: page.rotation_angle,
        native_tokens: if keep_native {
            page.native_tokens
        } else {
            None
        },
        has_native_text: keep_native,
        has_raster_scan: page.has_raster_scan,
        gray: cached_gray,
        render_dpi: page.render_dpi,
        ensure_full_rgb,
    }
}

fn is_stripped_control(c: char) -> bool {
    matches!(c, '\x00'..='\x08' | '\x0b' | '\x0c' | '\x0e'..='\x1f' | '\x7f')
}

fn is_box_drawing_edge(c: char, strip_pipes: bool) -> bool {
    matches!(
        c,
        '│' | '┃'
            | '┆'
            | '┇'
            | '┊'
            | '┋'
            | '─'
            | '━'
            | '┌'
            | '┐'
            | '└'
            | '┘'
            | '├'
            | '┤'
            | '┬'
            | '┴'
            | '┼'
    ) || (strip_pipes && c == '|')
}

/// Normalize OCR or native cell text while controlling whether ASCII `|` edges are stripped.
pub fn clean_cell_text_with_options(text: &str, strip_pipes: bool) -> String {
    if text.is_empty() {
        return String::new();
    }

    // Strip control bytes before collapsing whitespace so embedded controls do not split tokens.
    let mut normalized = String::with_capacity(text.len());
    let mut in_space = true;
    for c in text.chars() {
        if is_stripped_control(c) {
            continue;
        }
        if c.is_whitespace() {
            if !in_space {
                normalized.push(' ');
                in_space = true;
            }
        } else {
            normalized.push(c);
            in_space = false;
        }
    }
    if normalized.ends_with(' ') {
        normalized.pop();
    }

    normalized
        .trim_matches(|c: char| c.is_whitespace() || is_box_drawing_edge(c, strip_pipes))
        .to_owned()
}

/// Normalize OCR cell text by stripping control chars, collapsing whitespace, and trimming border glyphs.
pub fn clean_cell_text(text: &str) -> String {
    clean_cell_text_with_options(text, true)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HomoglyphScript {
    Latin = 0,
    Cyrillic = 1,
    Greek = 2,
    Fullwidth = 3,
    Mark = 4,
}

#[inline]
fn is_unicode_alpha(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::LowercaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::UppercaseLetter
    )
}

#[inline]
fn is_word_letter_char(ch: char) -> bool {
    is_unicode_alpha(ch)
        || matches!(
            get_general_category(ch),
            GeneralCategory::LetterNumber | GeneralCategory::OtherNumber
        )
}

#[inline]
fn is_combining_mark(ch: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&ch)
}

#[inline]
fn is_fullwidth_latin(ch: char) -> bool {
    ('\u{FF21}'..='\u{FF3A}').contains(&ch) || ('\u{FF41}'..='\u{FF5A}').contains(&ch)
}

#[inline]
fn is_latin_letter(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || (ch as u32 >= 0x00C0
            && !is_fullwidth_latin(ch)
            && is_unicode_alpha(ch)
            && ch.script() == Script::Latin)
}

#[inline]
fn is_cyrillic_letter(ch: char) -> bool {
    ('\u{0400}'..='\u{052F}').contains(&ch) && is_unicode_alpha(ch)
}

#[inline]
fn is_greek_letter(ch: char) -> bool {
    (('\u{0370}'..='\u{03FF}').contains(&ch) || ('\u{1F00}'..='\u{1FFF}').contains(&ch))
        && is_unicode_alpha(ch)
}

#[inline]
fn is_uk_be_marker(ch: char) -> bool {
    matches!(
        ch,
        '\u{0404}'
            | '\u{0454}'
            | '\u{0406}'
            | '\u{0456}'
            | '\u{0407}'
            | '\u{0457}'
            | '\u{0490}'
            | '\u{0491}'
            | '\u{040E}'
            | '\u{045E}'
    )
}

#[inline]
fn is_homoglyph_trigger_char(ch: char) -> bool {
    ('\u{0370}'..='\u{052F}').contains(&ch)
        || ('\u{1F00}'..='\u{1FFF}').contains(&ch)
        || is_fullwidth_latin(ch)
}

fn map_to_cyrillic(ch: char, include_uk_be_i: bool) -> Option<char> {
    match ch {
        'A' | '\u{0391}' => Some('\u{0410}'),
        'B' | '\u{0392}' => Some('\u{0412}'),
        'C' => Some('\u{0421}'),
        'E' | '\u{0395}' => Some('\u{0415}'),
        'H' | '\u{0397}' => Some('\u{041D}'),
        'K' | '\u{039A}' => Some('\u{041A}'),
        'M' | '\u{039C}' => Some('\u{041C}'),
        'O' | '\u{039F}' => Some('\u{041E}'),
        'P' | '\u{03A1}' => Some('\u{0420}'),
        'T' | '\u{03A4}' => Some('\u{0422}'),
        'X' | '\u{03A7}' => Some('\u{0425}'),
        'a' => Some('\u{0430}'),
        'c' => Some('\u{0441}'),
        'e' => Some('\u{0435}'),
        'o' | '\u{03BF}' => Some('\u{043E}'),
        'p' => Some('\u{0440}'),
        'x' => Some('\u{0445}'),
        'y' => Some('\u{0443}'),
        'I' | '\u{0399}' if include_uk_be_i => Some('\u{0406}'),
        'i' if include_uk_be_i => Some('\u{0456}'),
        _ => None,
    }
}

fn map_to_latin(ch: char, include_uk_be_i: bool) -> Option<char> {
    match ch {
        '\u{0410}' | '\u{0391}' => Some('A'),
        '\u{0412}' | '\u{0392}' => Some('B'),
        '\u{0421}' => Some('C'),
        '\u{0415}' | '\u{0395}' => Some('E'),
        '\u{041D}' | '\u{0397}' => Some('H'),
        '\u{041A}' | '\u{039A}' => Some('K'),
        '\u{041C}' | '\u{039C}' => Some('M'),
        '\u{039D}' => Some('N'),
        '\u{041E}' | '\u{039F}' => Some('O'),
        '\u{0420}' | '\u{03A1}' => Some('P'),
        '\u{0422}' | '\u{03A4}' => Some('T'),
        '\u{0425}' | '\u{03A7}' => Some('X'),
        '\u{03A5}' => Some('Y'),
        '\u{0396}' => Some('Z'),
        '\u{0399}' => Some('I'),
        '\u{0430}' => Some('a'),
        '\u{0441}' => Some('c'),
        '\u{0435}' => Some('e'),
        '\u{043E}' | '\u{03BF}' => Some('o'),
        '\u{0440}' => Some('p'),
        '\u{0445}' => Some('x'),
        '\u{0443}' => Some('y'),
        '\u{0406}' if include_uk_be_i => Some('I'),
        '\u{0456}' if include_uk_be_i => Some('i'),
        _ => None,
    }
}

fn map_to_greek(ch: char, include_uk_be_i: bool) -> Option<char> {
    match ch {
        'A' | '\u{0410}' => Some('\u{0391}'),
        'B' | '\u{0412}' => Some('\u{0392}'),
        'E' | '\u{0415}' => Some('\u{0395}'),
        'H' | '\u{041D}' => Some('\u{0397}'),
        'I' => Some('\u{0399}'),
        'K' | '\u{041A}' => Some('\u{039A}'),
        'M' | '\u{041C}' => Some('\u{039C}'),
        'N' => Some('\u{039D}'),
        'O' | '\u{041E}' => Some('\u{039F}'),
        'P' | '\u{0420}' => Some('\u{03A1}'),
        'T' | '\u{0422}' => Some('\u{03A4}'),
        'X' | '\u{0425}' => Some('\u{03A7}'),
        'Y' => Some('\u{03A5}'),
        'Z' => Some('\u{0396}'),
        'o' | '\u{043E}' => Some('\u{03BF}'),
        '\u{0406}' if include_uk_be_i => Some('\u{0399}'),
        _ => None,
    }
}

fn map_char_to_script(ch: char, target: HomoglyphScript, include_uk_be_i: bool) -> Option<char> {
    match target {
        HomoglyphScript::Cyrillic => map_to_cyrillic(ch, include_uk_be_i),
        HomoglyphScript::Latin => map_to_latin(ch, include_uk_be_i),
        HomoglyphScript::Greek => map_to_greek(ch, include_uk_be_i),
        HomoglyphScript::Fullwidth | HomoglyphScript::Mark => None,
    }
}

fn latin_small_cap_to_cyrillic_lower(ch: char) -> Option<char> {
    match ch {
        'B' => Some('\u{0432}'),
        'H' => Some('\u{043D}'),
        'K' => Some('\u{043A}'),
        'M' => Some('\u{043C}'),
        'T' => Some('\u{0442}'),
        _ => None,
    }
}

fn is_greek_si_or_math_symbol(base_chars: &[char]) -> bool {
    if base_chars.len() < 3 {
        return true;
    }
    for pair in base_chars.windows(2) {
        if is_greek_letter(pair[0])
            && pair[0].is_lowercase()
            && map_to_latin(pair[0], false).is_none()
            && pair[1].is_ascii_uppercase()
        {
            return true;
        }
    }
    if is_greek_letter(base_chars[0])
        && base_chars[0].is_uppercase()
        && base_chars[1].is_ascii_uppercase()
        && base_chars[2..].iter().any(|c| c.is_lowercase())
    {
        return true;
    }
    *base_chars.last().unwrap_or(&'\0') == '\u{03A9}'
        && base_chars[..base_chars.len() - 1]
            .iter()
            .all(|c| c.is_ascii_alphabetic())
}

fn normalize_mixed_word(word: &str, include_uk_be_i: bool) -> String {
    let mut word_chars = Vec::with_capacity(word.len());
    let mut tags = Vec::with_capacity(word.len());
    let mut base_chars = Vec::with_capacity(word.len());
    let mut present = [false; 4];

    for ch in word.chars() {
        word_chars.push(ch);
        if is_combining_mark(ch) {
            tags.push(HomoglyphScript::Mark);
            continue;
        }
        let tag = if is_latin_letter(ch) {
            HomoglyphScript::Latin
        } else if is_cyrillic_letter(ch) {
            HomoglyphScript::Cyrillic
        } else if is_greek_letter(ch) {
            HomoglyphScript::Greek
        } else if is_fullwidth_latin(ch) {
            HomoglyphScript::Fullwidth
        } else {
            return word.to_owned();
        };
        tags.push(tag);
        present[tag as usize] = true;
        base_chars.push(ch);
    }

    // Mixed fullwidth + ASCII Latin inside the same word (e.g., "Ｔotal" -> "Total").
    if present
        == [
            true,  // Latin
            false, // Cyrillic
            false, // Greek
            true,  // Fullwidth
        ]
    {
        return word_chars
            .iter()
            .zip(&tags)
            .map(|(&ch, &tag)| {
                if tag == HomoglyphScript::Fullwidth {
                    char::from_u32((ch as u32).saturating_sub(0xFEE0)).unwrap_or(ch)
                } else {
                    ch
                }
            })
            .collect();
    }

    let script_count = present.iter().filter(|&&p| p).count();
    if present[HomoglyphScript::Fullwidth as usize] || script_count < 2 {
        return word.to_owned();
    }
    if present[HomoglyphScript::Greek as usize] && is_greek_si_or_math_symbol(&base_chars) {
        return word.to_owned();
    }

    let use_uk_be_i = include_uk_be_i || base_chars.iter().any(|&ch| is_uk_be_marker(ch));
    let candidates = [
        HomoglyphScript::Latin,
        HomoglyphScript::Cyrillic,
        HomoglyphScript::Greek,
    ];
    let mut winners = [HomoglyphScript::Latin; 3];
    let mut winner_count = 0usize;

    for target in candidates {
        if !present[target as usize] {
            continue;
        }
        let mut all_foreign_mappable = true;
        let mut has_native_anchor = false;
        for (&ch, &tag) in word_chars.iter().zip(&tags) {
            if tag == HomoglyphScript::Mark {
                continue;
            }
            if tag == target {
                let unique_to_target = candidates
                    .iter()
                    .filter(|&&other| other != target && present[other as usize])
                    .all(|&other| map_char_to_script(ch, other, use_uk_be_i).is_none());
                if unique_to_target {
                    has_native_anchor = true;
                }
            } else if map_char_to_script(ch, target, use_uk_be_i).is_none() {
                all_foreign_mappable = false;
                break;
            }
        }
        if all_foreign_mappable && has_native_anchor {
            winners[winner_count] = target;
            winner_count += 1;
        }
    }

    if winner_count != 1 {
        return word.to_owned();
    }
    let winner = winners[0];

    if winner == HomoglyphScript::Cyrillic {
        let has_lower = base_chars.iter().any(|c| c.is_lowercase());
        let has_internal_cyr_upper = word_chars
            .iter()
            .zip(&tags)
            .skip(1)
            .any(|(&ch, &tag)| tag == HomoglyphScript::Cyrillic && ch.is_uppercase());
        let lowercase_mid_small_caps = has_lower && !has_internal_cyr_upper;

        return word_chars
            .iter()
            .zip(&tags)
            .enumerate()
            .map(|(idx, (&ch, &tag))| {
                if tag == HomoglyphScript::Cyrillic || tag == HomoglyphScript::Mark {
                    ch
                } else if idx > 0
                    && lowercase_mid_small_caps
                    && let Some(lower) = latin_small_cap_to_cyrillic_lower(ch)
                {
                    lower
                } else {
                    map_char_to_script(ch, HomoglyphScript::Cyrillic, use_uk_be_i).unwrap_or(ch)
                }
            })
            .collect();
    }

    word_chars
        .iter()
        .zip(&tags)
        .map(|(&ch, &tag)| {
            if tag == winner || tag == HomoglyphScript::Mark {
                ch
            } else {
                map_char_to_script(ch, winner, use_uk_be_i).unwrap_or(ch)
            }
        })
        .collect()
}

/// Clean per-word mixed Cyrillic/Greek/Latin (and fullwidth Latin) OCR homoglyphs using default context (`include_uk_be_i = false`).
pub fn normalize_ocr_homoglyphs(text: &str) -> String {
    normalize_ocr_homoglyphs_with_options(text, false)
}

/// Clean per-word mixed Cyrillic/Greek/Latin (and fullwidth Latin) OCR homoglyphs.
///
/// Only rewrites a Unicode letter run when exactly one script provides unambiguous anchor letters
/// and every foreign character in the word is a visual lookalike. Leaves pure single-script words,
/// alphanumeric codes without a script-exclusive anchor, ambiguous all-lookalike tokens, short
/// Greek/Latin SI & math symbols (`μA`, `MΩ`, `ΔT`), and mixed-anchor words untouched.
pub fn normalize_ocr_homoglyphs_with_options(text: &str, include_uk_be_i: bool) -> String {
    if text.is_empty() || text.is_ascii() || !text.chars().any(is_homoglyph_trigger_char) {
        return text.to_owned();
    }

    let mut out = String::with_capacity(text.len());
    let mut last_copy = 0usize;
    let mut run_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        if let Some(start) = run_start {
            if !(is_word_letter_char(ch) || is_combining_mark(ch)) {
                out.push_str(&text[last_copy..start]);
                out.push_str(&normalize_mixed_word(&text[start..idx], include_uk_be_i));
                last_copy = idx;
                run_start = None;
            }
        } else if is_word_letter_char(ch) {
            run_start = Some(idx);
        }
    }
    if let Some(start) = run_start {
        out.push_str(&text[last_copy..start]);
        out.push_str(&normalize_mixed_word(&text[start..], include_uk_be_i));
    } else {
        out.push_str(&text[last_copy..]);
    }

    out
}
