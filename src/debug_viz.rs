//! Diagnostic page overlay rendering highlighting detected table groups and cell grids.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{Rgb, RgbImage};
use imageproc::drawing::{draw_filled_rect_mut, draw_hollow_rect_mut};
use imageproc::rect::Rect;
use rayon::prelude::*;

use crate::cv_ops::{ResizeFilter, resize_rgb};
use crate::error::{PdfToCsvError, Result};
use crate::exporter::{ensure_within_directory, safe_export_stem};
use crate::models::{
    DebugImageFormat, ExtractedTable, ExtractionResult, MatchReason, TableGroup, write_bytes_atomic,
};
use crate::schema::TableKey;

/// High-contrast RGB palette per logical table group ID (1-based, cycling modulo 8).
const GROUP_PALETTE_RGB: [[u8; 3]; 8] = [
    [37, 99, 235],  // blue
    [22, 163, 74],  // green
    [220, 38, 38],  // red
    [147, 51, 234], // purple
    [234, 88, 12],  // orange
    [8, 145, 178],  // cyan
    [219, 39, 119], // magenta
    [161, 98, 7],   // amber-brown
];

const UNMATCHED_COLOR: Rgb<u8> = Rgb([120, 120, 120]);
const HEADER_HIGHLIGHT_COLOR: Rgb<u8> = Rgb([255, 215, 0]);
const BANNER_BG_COLOR: Rgb<u8> = Rgb([30, 30, 30]);
const WHITE_COLOR: Rgb<u8> = Rgb([255, 255, 255]);
const JPEG_QUALITY: u8 = 82;
const PARALLEL_BLEND_PIXELS: usize = 65_536;

/// Embedded 5x7 ASCII bitmap font for printable characters `0x20..=0x7E`.
/// Each character is 7 rows; bits 4..0 encode left-to-right columns.
#[rustfmt::skip]
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x04, 0x04, 0x04, 0x04, 0x00, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x0C, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C], // '.'
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00], // ':'
    [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x01, 0x0D, 0x15, 0x15, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // '\\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // 'm'
    [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00], // '~'
];

fn group_color_rgb(group_id: usize) -> Rgb<u8> {
    if group_id == 0 {
        UNMATCHED_COLOR
    } else {
        Rgb(GROUP_PALETTE_RGB[(group_id - 1) % GROUP_PALETTE_RGB.len()])
    }
}

fn glyph_bitmap(ch: char) -> &'static [u8; 7] {
    let idx = if (' '..='~').contains(&ch) {
        (ch as usize) - 0x20
    } else {
        ('?' as usize) - 0x20
    };
    &FONT_5X7[idx]
}

fn measure_text(text: &str, scale: u32) -> (u32, u32) {
    let count = text.chars().count() as u32;
    if count == 0 || scale == 0 {
        return (0, 0);
    }
    ((count * 6 - 1) * scale, 7 * scale)
}

fn draw_text_mut(img: &mut RgbImage, text: &str, x: u32, y: u32, scale: u32, color: Rgb<u8>) {
    if scale == 0 {
        return;
    }
    let (img_w, img_h) = img.dimensions();
    let mut cursor_x = x;
    for ch in text.chars() {
        let rows = glyph_bitmap(ch);
        for (row_idx, &row_bits) in rows.iter().enumerate() {
            let py_base = y.saturating_add(row_idx as u32 * scale);
            if py_base >= img_h {
                break;
            }
            for col_idx in 0..5u32 {
                if (row_bits >> (4 - col_idx)) & 1 == 0 {
                    continue;
                }
                let px_base = cursor_x.saturating_add(col_idx * scale);
                if px_base >= img_w {
                    continue;
                }
                for dy in 0..scale {
                    let py = py_base + dy;
                    if py >= img_h {
                        break;
                    }
                    for dx in 0..scale {
                        let px = px_base + dx;
                        if px >= img_w {
                            break;
                        }
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
        cursor_x = cursor_x.saturating_add(6 * scale);
        if cursor_x >= img_w {
            break;
        }
    }
}

fn fill_rect_clamped(img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let cx1 = x1.min(w);
    let cy1 = y1.min(h);
    let cx2 = x2.min(w);
    let cy2 = y2.min(h);
    if cx1 >= cx2 || cy1 >= cy2 {
        return;
    }
    let rect = Rect::at(cx1 as i32, cy1 as i32).of_size(cx2 - cx1, cy2 - cy1);
    draw_filled_rect_mut(img, rect, color);
}

fn stroke_rect_clamped(
    img: &mut RgbImage,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    thickness: u32,
    color: Rgb<u8>,
) {
    let (w, h) = img.dimensions();
    let cx1 = x1.min(w);
    let cy1 = y1.min(h);
    let cx2 = x2.min(w);
    let cy2 = y2.min(h);
    if cx1 >= cx2 || cy1 >= cy2 || thickness == 0 {
        return;
    }
    let half = thickness / 2;
    for step in 0..thickness {
        let sx1 = (cx1 + step).saturating_sub(half).min(w.saturating_sub(1));
        let sy1 = (cy1 + step).saturating_sub(half).min(h.saturating_sub(1));
        let sx2 = (cx2 + half).saturating_sub(step).min(w);
        let sy2 = (cy2 + half).saturating_sub(step).min(h);
        if sx1 >= sx2 || sy1 >= sy2 {
            continue;
        }
        let rect = Rect::at(sx1 as i32, sy1 as i32).of_size(sx2 - sx1, sy2 - sy1);
        draw_hollow_rect_mut(img, rect, color);
    }
}

fn blend_overlay_onto_canvas(overlay: &RgbImage, canvas: &RgbImage) -> RgbImage {
    let (w, h) = canvas.dimensions();
    let src_overlay = overlay.as_raw();
    let src_canvas = canvas.as_raw();
    let mut out = vec![0u8; src_canvas.len()];

    let blend_byte =
        |o: u8, c: u8| -> u8 { ((14u16 * u16::from(o) + 86u16 * u16::from(c) + 50) / 100) as u8 };

    if (w as usize) * (h as usize) >= PARALLEL_BLEND_PIXELS {
        out.par_chunks_mut(3)
            .zip(src_overlay.par_chunks_exact(3))
            .zip(src_canvas.par_chunks_exact(3))
            .for_each(|((dst, ov), cv)| {
                dst[0] = blend_byte(ov[0], cv[0]);
                dst[1] = blend_byte(ov[1], cv[1]);
                dst[2] = blend_byte(ov[2], cv[2]);
            });
    } else {
        for ((dst, ov), cv) in out
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(src_overlay.as_chunks::<3>().0)
            .zip(src_canvas.as_chunks::<3>().0)
        {
            dst[0] = blend_byte(ov[0], cv[0]);
            dst[1] = blend_byte(ov[1], cv[1]);
            dst[2] = blend_byte(ov[2], cv[2]);
        }
    }

    RgbImage::from_raw(w, h, out).unwrap_or_else(|| canvas.clone())
}

fn downscale_if_needed(img: RgbImage, max_width: Option<u32>) -> RgbImage {
    let Some(limit) = max_width else {
        return img;
    };
    let (w, h) = img.dimensions();
    if limit == 0 || w <= limit || w == 0 || h == 0 {
        return img;
    }
    let scale = f64::from(limit) / f64::from(w);
    let new_h = ((f64::from(h) * scale).round() as u32).max(1);
    resize_rgb(&img, limit, new_h, ResizeFilter::Area)
}

#[derive(Clone, Copy)]
struct TableAnnotation {
    group_id: usize,
    highlight_header: bool,
    matched_as: Option<MatchReason>,
}

fn render_overlay_core(
    page: &RgbImage,
    page_number: usize,
    tables: &[&ExtractedTable],
    resolve: impl Fn(&ExtractedTable) -> TableAnnotation,
    max_width: Option<u32>,
) -> RgbImage {
    let (w, h) = page.dimensions();
    if w == 0 || h == 0 {
        return page.clone();
    }

    let mut overlay = page.clone();
    let mut canvas = page.clone();
    let annotations: Vec<TableAnnotation> = tables.iter().map(|t| resolve(t)).collect();

    for (table, ann) in tables.iter().zip(&annotations) {
        let Some(bbox) = table.bbox else {
            continue;
        };
        let color = group_color_rgb(ann.group_id);
        let (x1, y1, x2, y2) = bbox.to_pixels(w, h);
        fill_rect_clamped(&mut overlay, x1, y1, x2, y2, color);

        if let Some(cell_rows) = &table.cell_bboxes {
            for (row_idx, row_boxes) in cell_rows.iter().enumerate() {
                for cell_box in row_boxes.iter().flatten() {
                    let (cx1, cy1, cx2, cy2) = cell_box.to_pixels(w, h);
                    if row_idx == 0 && ann.highlight_header {
                        fill_rect_clamped(&mut overlay, cx1, cy1, cx2, cy2, HEADER_HIGHLIGHT_COLOR);
                    }
                    stroke_rect_clamped(&mut canvas, cx1, cy1, cx2, cy2, 1, color);
                }
            }
        }
    }

    let mut blended = blend_overlay_onto_canvas(&overlay, &canvas);

    let badge_scale = if w >= 1200 { 2 } else { 1 };
    let banner_scale = if w >= 1600 { 2 } else { 1 };

    for (table, ann) in tables.iter().zip(&annotations) {
        let Some(bbox) = table.bbox else {
            continue;
        };
        let color = group_color_rgb(ann.group_id);
        let (x1, y1, x2, y2) = bbox.to_pixels(w, h);
        stroke_rect_clamped(&mut blended, x1, y1, x2, y2, 3, color);

        let label = if ann.group_id > 0 {
            let mut text = format!(
                "G{} | p{}#{} | {}x{}",
                ann.group_id,
                table.page_number,
                table.table_index_on_page,
                table.num_rows(),
                table.num_columns()
            );
            if let Some(reason) = ann.matched_as
                && reason != MatchReason::Initial
            {
                text.push_str(&format!(" ({reason})"));
            }
            text
        } else {
            format!(
                "unmatched | p{}#{}",
                table.page_number, table.table_index_on_page
            )
        };

        let (tw, th) = measure_text(&label, badge_scale);
        let pad_x = 6 * badge_scale;
        let pad_y = 4 * badge_scale;
        let badge_h = th + 2 * pad_y;
        let bx1 = x1.min(w.saturating_sub(1));
        let by1 = if y1 >= badge_h + 2 {
            y1 - badge_h - 2
        } else {
            y1.min(h.saturating_sub(badge_h))
        };
        let bx2 = (bx1 + tw + 2 * pad_x).min(w);
        let by2 = (by1 + badge_h).min(h);
        fill_rect_clamped(&mut blended, bx1, by1, bx2, by2, color);
        draw_text_mut(
            &mut blended,
            &label,
            bx1 + pad_x,
            by1 + pad_y,
            badge_scale,
            WHITE_COLOR,
        );
    }

    if w > 16 && h > 16 {
        let banner = format!("Page {page_number} ({w}x{h}px, tables: {})", tables.len());
        let (bw, bh) = measure_text(&banner, banner_scale);
        let pad_x = 8 * banner_scale;
        let pad_y = 5 * banner_scale;
        let bx1 = 8u32;
        let by1 = 8u32;
        let bx2 = (bx1 + bw + 2 * pad_x).min(w - 8);
        let by2 = (by1 + bh + 2 * pad_y).min(h - 8);
        if bx2 > bx1 && by2 > by1 {
            fill_rect_clamped(&mut blended, bx1, by1, bx2, by2, BANNER_BG_COLOR);
            draw_text_mut(
                &mut blended,
                &banner,
                bx1 + pad_x,
                by1 + pad_y,
                banner_scale,
                WHITE_COLOR,
            );
        }
    }

    downscale_if_needed(blended, max_width)
}

/// Render an annotated RGB image showing table boxes, cell grids, amber header tint, and group badges.
///
/// `group_map` maps `(page_number, table_index_on_page)` to a 1-based logical group ID.
pub fn render_debug_overlay(
    page: &RgbImage,
    tables: &[ExtractedTable],
    group_map: &HashMap<(usize, usize), usize>,
    max_width: Option<u32>,
) -> RgbImage {
    let page_number = tables.first().map_or(1, |t| t.page_number);
    let refs: Vec<&ExtractedTable> = tables.iter().collect();
    render_overlay_core(
        page,
        page_number,
        &refs,
        |table| {
            let group_id = group_map
                .get(&(table.page_number, table.table_index_on_page))
                .copied()
                .unwrap_or(0);
            TableAnnotation {
                group_id,
                highlight_header: group_id > 0,
                matched_as: None,
            }
        },
        max_width,
    )
}

/// Render a debug overlay using full 3-tuple `(page_number, image_index, table_index_on_page)` keys
/// and [`TableGroup`] header/continuation metadata.
pub fn render_debug_overlay_with_groups(
    page: &RgbImage,
    page_number: usize,
    tables: &[ExtractedTable],
    group_map: &HashMap<TableKey, usize>,
    groups: &[TableGroup],
    max_width: Option<u32>,
) -> RgbImage {
    let refs: Vec<&ExtractedTable> = tables.iter().collect();
    let lookup = GroupLookup::from_groups_and_map(groups, Some(group_map));
    render_overlay_core(
        page,
        page_number,
        &refs,
        |table| lookup.resolve(table, true),
        max_width,
    )
}

struct GroupLookup<'a> {
    groups_by_id: HashMap<usize, &'a TableGroup>,
    by_key: HashMap<TableKey, (usize, Option<MatchReason>)>,
    by_page_table: HashMap<(usize, usize), (usize, Option<MatchReason>)>,
}

impl<'a> GroupLookup<'a> {
    fn from_groups_and_map(
        groups: &'a [TableGroup],
        explicit_map: Option<&HashMap<TableKey, usize>>,
    ) -> Self {
        let groups_by_id: HashMap<usize, &'a TableGroup> =
            groups.iter().map(|g| (g.group_id, g)).collect();
        let mut by_key = HashMap::new();
        let mut by_page_table = HashMap::new();

        for group in groups {
            for src in &group.sources {
                let key = (src.page_number, src.image_index, src.table_index_on_page);
                by_key.insert(key, (group.group_id, Some(src.matched_as)));
                by_page_table
                    .entry((src.page_number, src.table_index_on_page))
                    .or_insert((group.group_id, Some(src.matched_as)));
            }
        }
        if let Some(map) = explicit_map {
            for (&key, &group_id) in map {
                by_key.entry(key).or_insert((group_id, None));
                by_page_table
                    .entry((key.0, key.2))
                    .or_insert((group_id, None));
            }
        }

        Self {
            groups_by_id,
            by_key,
            by_page_table,
        }
    }

    fn resolve(&self, table: &ExtractedTable, strict_image_index: bool) -> TableAnnotation {
        let key = (
            table.page_number,
            table.image_index,
            table.table_index_on_page,
        );
        let found = self.by_key.get(&key).copied().or_else(|| {
            if strict_image_index {
                None
            } else {
                self.by_page_table
                    .get(&(table.page_number, table.table_index_on_page))
                    .copied()
            }
        });
        let Some((group_id, matched_as)) = found else {
            return TableAnnotation {
                group_id: 0,
                highlight_header: false,
                matched_as: None,
            };
        };
        let highlight_header = if let Some(group) = self.groups_by_id.get(&group_id) {
            group.schema.has_header
                && matches!(
                    matched_as,
                    Some(MatchReason::Initial | MatchReason::HeaderMatch) | None
                )
        } else {
            group_id > 0
        };
        TableAnnotation {
            group_id,
            highlight_header,
            matched_as,
        }
    }
}

fn encode_overlay_image(img: &RgbImage, fmt: DebugImageFormat) -> Result<Vec<u8>> {
    let (w, h) = img.dimensions();
    let mut buf = Vec::new();
    match fmt {
        DebugImageFormat::Png => {
            let encoder = PngEncoder::new(&mut buf);
            img.write_with_encoder(encoder)
                .map_err(|err| PdfToCsvError::Image(err.to_string()))?;
        }
        DebugImageFormat::Jpeg => {
            let encoder = JpegEncoder::new_with_quality(&mut buf, JPEG_QUALITY);
            img.write_with_encoder(encoder)
                .map_err(|err| PdfToCsvError::Image(err.to_string()))?;
        }
    }
    if buf.is_empty() && w > 0 && h > 0 {
        return Err(PdfToCsvError::Image(format!(
            "encoded {fmt} debug overlay was unexpectedly empty"
        )));
    }
    Ok(buf)
}

/// Render, optionally downscale, encode, and atomically write one page's debug overlay.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_debug_overlay_page(
    page: &RgbImage,
    page_number: usize,
    image_index: usize,
    page_tables: &[ExtractedTable],
    groups: &[TableGroup],
    debug_dir: &Path,
    stem: &str,
    fmt: DebugImageFormat,
    max_width: Option<u32>,
) -> Result<PathBuf> {
    fs::create_dir_all(debug_dir)?;
    let ext = match fmt {
        DebugImageFormat::Png => "png",
        DebugImageFormat::Jpeg => "jpg",
    };
    let safe_stem = safe_export_stem(Some(stem), Path::new("output"));
    let out_path = ensure_within_directory(
        &debug_dir.join(format!(
            "{safe_stem}_page_{page_number:03}_img_{image_index}.{ext}"
        )),
        debug_dir,
    )?;
    let refs: Vec<&ExtractedTable> = page_tables.iter().collect();
    let lookup = GroupLookup::from_groups_and_map(groups, None);
    let rendered = render_overlay_core(
        page,
        page_number,
        &refs,
        |table| lookup.resolve(table, true),
        max_width,
    );
    let bytes = encode_overlay_image(&rendered, fmt)?;
    write_bytes_atomic(&out_path, &bytes)
}

/// Render and atomically write per-page debug overlay images to `debug_dir`.
///
/// Pages are capped at `max_pages` (when set), parallelized with `rayon` when multiple pages are
/// rendered, and returned in exact input page order.
pub fn save_debug_overlays(
    pages: &[(usize, RgbImage)],
    result: &ExtractionResult,
    debug_dir: &Path,
    fmt: DebugImageFormat,
    max_pages: Option<usize>,
    max_width: Option<u32>,
) -> Result<Vec<PathBuf>> {
    let selected = match max_pages {
        Some(limit) => &pages[..pages.len().min(limit)],
        None => pages,
    };
    if selected.is_empty() {
        return Ok(Vec::new());
    }

    fs::create_dir_all(debug_dir)?;

    let stem = safe_export_stem(None, &result.source_pdf);
    let ext = match fmt {
        DebugImageFormat::Png => "png",
        DebugImageFormat::Jpeg => "jpg",
    };

    let mut page_counts: HashMap<usize, usize> = HashMap::new();
    for (page_number, _) in pages {
        *page_counts.entry(*page_number).or_insert(0) += 1;
    }

    let mut tables_by_page_img: HashMap<(usize, usize), Vec<&ExtractedTable>> = HashMap::new();
    let mut tables_by_page: HashMap<usize, Vec<&ExtractedTable>> = HashMap::new();
    for tbl in &result.raw_tables {
        tables_by_page_img
            .entry((tbl.page_number, tbl.image_index))
            .or_default()
            .push(tbl);
        tables_by_page.entry(tbl.page_number).or_default().push(tbl);
    }

    let lookup = GroupLookup::from_groups_and_map(&result.groups, None);

    let mut seen_per_page: HashMap<usize, usize> = HashMap::new();
    struct RenderJob<'a> {
        page_number: usize,
        has_multiple_images: bool,
        page_img: &'a RgbImage,
        tables: &'a [&'a ExtractedTable],
        out_path: PathBuf,
    }

    let mut jobs = Vec::with_capacity(selected.len());
    for (page_number, page_img) in selected {
        let image_index = {
            let count = seen_per_page.entry(*page_number).or_insert(0);
            let idx = *count;
            *count += 1;
            idx
        };
        let has_multiple_images = page_counts.get(page_number).copied().unwrap_or(1) > 1;
        let tables: &[&ExtractedTable] = if has_multiple_images {
            tables_by_page_img
                .get(&(*page_number, image_index))
                .map(Vec::as_slice)
                .unwrap_or(&[])
        } else {
            tables_by_page
                .get(page_number)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        };
        let out_path = ensure_within_directory(
            &debug_dir.join(format!(
                "{stem}_page_{page_number:03}_img_{image_index}.{ext}"
            )),
            debug_dir,
        )?;
        jobs.push(RenderJob {
            page_number: *page_number,
            has_multiple_images,
            page_img,
            tables,
            out_path,
        });
    }

    let render_one = |job: RenderJob<'_>| -> Result<PathBuf> {
        let rendered = render_overlay_core(
            job.page_img,
            job.page_number,
            job.tables,
            |table| lookup.resolve(table, job.has_multiple_images),
            max_width,
        );
        let bytes = encode_overlay_image(&rendered, fmt)?;
        write_bytes_atomic(&job.out_path, &bytes)
    };

    if jobs.len() > 1 {
        jobs.into_par_iter().map(render_one).collect()
    } else {
        jobs.into_iter().map(render_one).collect()
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;

    use image::{Rgb, RgbImage};

    use super::write_debug_overlay_page;
    use crate::error::PdfToCsvError;
    use crate::models::DebugImageFormat;

    #[test]
    fn write_debug_overlay_page_refuses_symlink_target() {
        let dir = tempfile::tempdir().unwrap();
        let victim = dir.path().join("victim.txt");
        fs::write(&victim, "DO_NOT_OVERWRITE").unwrap();
        let dbg_dir = dir.path().join("debug");
        fs::create_dir_all(&dbg_dir).unwrap();
        symlink(&victim, dbg_dir.join("doc_page_001_img_0.png")).unwrap();

        let img = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        let err = write_debug_overlay_page(
            &img,
            1,
            0,
            &[],
            &[],
            &dbg_dir,
            "doc",
            DebugImageFormat::Png,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, PdfToCsvError::Security(_)), "err={err}");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "DO_NOT_OVERWRITE");
    }
}
