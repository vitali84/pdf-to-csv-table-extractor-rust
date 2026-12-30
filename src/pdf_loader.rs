//! Streaming PDF and multi-format raster image loader backed by dynamically loaded PDFium.

use std::collections::{BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use image::metadata::Orientation;
use image::{DynamicImage, GrayImage, ImageDecoder, ImageError, ImageReader, Limits, RgbImage};
pub use pdfium_render;
use pdfium_render::prelude::{
    PdfBitmap, PdfBitmapFormat, PdfColor, PdfDocument, PdfPage, PdfPageImageObject, PdfPageIndex,
    PdfPageObjectCommon, PdfPageObjectType, PdfPageObjectsCommon, PdfPoints, PdfRenderConfig,
    PdfSecurityHandlerRevision, Pdfium, PdfiumError, PdfiumInternalError, Pixels,
};
use tiff::ColorType as TiffColorType;
use tiff::decoder::{
    Decoder as TiffDecoder, DecodingResult as TiffDecodingResult, Limits as TiffLimits,
};
use tiff::tags::Tag as TiffTag;
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::cv_ops::{ResizeFilter, resize_rgb, rgb_to_gray};
use crate::error::{PdfToCsvError, Result};
use crate::models::{
    ExtractionConfig, FullRgbLoader, OcrToken, PageImage, PageSourceMode, PdfMode, TextSourceMode,
};
use crate::preprocess::clean_cell_text_with_options;
use crate::runtime::ensure_pdfium_library;

/// Supported raster image file extensions (lowercase, without leading dot).
pub const SUPPORTED_IMAGE_EXTENSIONS: &[&str] =
    &["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"];

/// Default per-page pixel budget enforced before allocating large bitmaps or image buffers.
pub const DEFAULT_MAX_PAGE_PIXELS: u64 = 85_000_000;

/// Render DPI used by the pure-digital grayscale fast path when `dpi == 250`.
pub const DIGITAL_FAST_PATH_DPI: u32 = 200;

const MIN_EMBEDDED_IMAGE_PX: u32 = 64;
const MIN_EMBEDDED_PAGE_COVERAGE: f64 = 0.08;
const TALL_IMAGE_MIN_ASPECT: f64 = 3.0;
const TALL_IMAGE_MIN_WIDTH: u32 = 400;
const MAX_VERTICAL_STRIPS_PER_PAGE: usize = 25;
const MIN_DPI: u32 = 72;
const MAX_DPI: u32 = 600;
const MIN_NATIVE_NON_WS_CHARS: usize = 3;
const MAX_GARBLED_CHAR_RATIO: f64 = 0.15;
const SNIFF_HEAD_LEN: usize = 1024;
const DEFAULT_IMAGE_ALLOC_LIMIT: u64 = 512 * 1024 * 1024;

static PDFIUM_INSTANCE: OnceLock<Pdfium> = OnceLock::new();
static PDFIUM_LOCK: Mutex<()> = Mutex::new(());

fn is_unicode_combining_mark(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// Supported document/image input source accepted by [`open_input_pages`] and [`load_input_pages`].
#[derive(Debug, Clone)]
pub enum InputSource<'a> {
    Path(PathBuf),
    Paths(Vec<PathBuf>),
    Bytes {
        data: &'a [u8],
        filename_hint: Option<String>,
    },
    Images(Vec<RgbImage>),
}

/// Process-wide mutual-exclusion guard serializing calls into the underlying PDFium C library.
pub struct PdfiumGuard {
    _lock: MutexGuard<'static, ()>,
    pdfium: &'static Pdfium,
}

impl PdfiumGuard {
    /// Borrow the bound [`Pdfium`] instance while holding the process-wide PDFium lock.
    pub fn pdfium(&self) -> &Pdfium {
        self.pdfium
    }

    fn pdfium_static(&self) -> &'static Pdfium {
        self.pdfium
    }
}

fn lock_pdfium_mutex() -> Result<MutexGuard<'static, ()>> {
    PDFIUM_LOCK
        .lock()
        .map_err(|_| PdfToCsvError::Runtime("PDFium synchronization lock poisoned".to_owned()))
}

fn lock_bound_pdfium() -> Result<PdfiumGuard> {
    let lock = lock_pdfium_mutex()?;
    let pdfium = PDFIUM_INSTANCE.get().ok_or_else(|| {
        PdfToCsvError::Runtime("PDFium library has not been bound yet".to_owned())
    })?;
    Ok(PdfiumGuard {
        _lock: lock,
        pdfium,
    })
}

/// Ensure `libpdfium` is available locally (honoring `PDFIUM_LIB_PATH` and offline mode), bind it
/// once per process, and acquire [`PdfiumGuard`] to serialize PDFium C calls across threads.
pub fn bind_pdfium(lang_dir: Option<&Path>) -> Result<PdfiumGuard> {
    bind_pdfium_with_offline(lang_dir, None)
}

fn bind_pdfium_with_offline(lang_dir: Option<&Path>, offline: Option<bool>) -> Result<PdfiumGuard> {
    // Run offline/override/integrity checks before loading or returning a cached binding.
    let lib_path = ensure_pdfium_library(lang_dir, offline)?;
    let lock = lock_pdfium_mutex()?;
    if let Some(pdfium) = PDFIUM_INSTANCE.get() {
        return Ok(PdfiumGuard {
            _lock: lock,
            pdfium,
        });
    }

    let bindings = Pdfium::bind_to_library(&lib_path).map_err(|err| {
        PdfToCsvError::Runtime(format!(
            "failed to bind PDFium shared library at {}: {err}",
            lib_path.display()
        ))
    })?;
    let pdfium = PDFIUM_INSTANCE.get_or_init(|| Pdfium::new(bindings));
    Ok(PdfiumGuard {
        _lock: lock,
        pdfium,
    })
}

fn map_pdf_open_error(err: PdfiumError) -> PdfToCsvError {
    match err {
        PdfiumError::IoError(io_err) => PdfToCsvError::Io(io_err),
        PdfiumError::PdfiumLibraryInternalError(
            PdfiumInternalError::PasswordError | PdfiumInternalError::SecurityError,
        ) => PdfToCsvError::Pdf(
            "Could not open PDF document: encrypted PDF requires a valid password".to_owned(),
        ),
        other => PdfToCsvError::Pdf(format!("Could not open PDF document: {other}")),
    }
}

/// Preflight classification summary returned by [`inspect_pdf_preflight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfPreflightInfo {
    pub total_pages: usize,
    pub pure_digital_pages: usize,
    pub has_encrypted_protection: bool,
}

/// Inspect page count, pure-digital page count, and encryption status for a PDF file path.
pub fn inspect_pdf_preflight(
    path: &Path,
    password: Option<&str>,
    lang_dir: Option<&Path>,
) -> Result<PdfPreflightInfo> {
    if !path.exists() {
        return Err(PdfToCsvError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("PDF file not found: {}", path.display()),
        )));
    }
    let guard = bind_pdfium(lang_dir)?;
    let doc = guard
        .pdfium()
        .load_pdf_from_file(path, password)
        .map_err(map_pdf_open_error)?;
    inspect_open_pdf_preflight(&doc)
}

/// Inspect page count, pure-digital page count, and encryption status for in-memory PDF bytes.
pub fn inspect_pdf_bytes_preflight(
    data: &[u8],
    password: Option<&str>,
    lang_dir: Option<&Path>,
) -> Result<PdfPreflightInfo> {
    let guard = bind_pdfium(lang_dir)?;
    let doc = guard
        .pdfium()
        .load_pdf_from_byte_slice(data, password)
        .map_err(map_pdf_open_error)?;
    inspect_open_pdf_preflight(&doc)
}

fn inspect_open_pdf_preflight(doc: &PdfDocument<'_>) -> Result<PdfPreflightInfo> {
    let has_encrypted_protection = match doc.permissions().security_handler_revision() {
        Ok(PdfSecurityHandlerRevision::Unprotected) => false,
        Ok(_) => true,
        Err(_) => false,
    };
    let total_pages = doc.pages().len() as usize;
    let mut pure_digital_pages = 0usize;
    for page in doc.pages().iter() {
        if is_pdf_page_pure_digital(&page) {
            pure_digital_pages += 1;
        }
    }
    Ok(PdfPreflightInfo {
        total_pages,
        pure_digital_pages,
        has_encrypted_protection,
    })
}

/// Return `true` if `path` ends with a supported raster image extension (case-insensitive).
pub fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| SUPPORTED_IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// List supported raster image files in `dir`, ordered naturally by filename (`page_2.png` < `page_10.png`).
pub fn list_images_in_dir(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.exists() {
        return Err(PdfToCsvError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Directory not found: {}", dir.display()),
        )));
    }
    if !dir.is_dir() {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Not a directory: {}",
            dir.display()
        )));
    }

    let mut files = Vec::new();
    for entry_res in fs::read_dir(dir)? {
        let entry = entry_res?;
        let path = entry.path();
        if path.is_file() && is_image_file(&path) {
            files.push(path);
        }
    }

    files.sort_by(|a, b| {
        let a_name = a.file_name().unwrap_or_default().to_string_lossy();
        let b_name = b.file_name().unwrap_or_default().to_string_lossy();
        alphanumeric_sort::compare_str(a_name.to_ascii_lowercase(), b_name.to_ascii_lowercase())
            .then_with(|| a_name.cmp(&b_name))
    });

    Ok(files)
}

/// Parse a 1-indexed page selection like `"1,3-5"` or `"-2,4-"` into sorted page numbers.
pub fn parse_page_ranges(spec: &str, total_pages: usize) -> Result<Vec<usize>> {
    if total_pages == 0 {
        return Ok(Vec::new());
    }
    if spec.trim().is_empty() {
        return Ok((1..=total_pages).collect());
    }

    let mut selected = BTreeSet::new();
    for raw_part in spec.split(',') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((raw_start, raw_end)) = part.split_once('-') {
            let start_str = raw_start.trim();
            let end_str = raw_end.trim();
            if start_str.is_empty() && end_str.is_empty() {
                return Err(PdfToCsvError::InvalidConfig(format!(
                    "Invalid page range {part:?} in {spec:?}"
                )));
            }
            let start = if start_str.is_empty() {
                1usize
            } else {
                start_str.parse::<usize>().map_err(|_| {
                    PdfToCsvError::InvalidConfig(format!("Invalid page range {part:?} in {spec:?}"))
                })?
            };
            if start < 1 {
                return Err(PdfToCsvError::InvalidConfig(format!(
                    "Invalid page range {part:?}: start must be >= 1 and <= end"
                )));
            }
            let end = if end_str.is_empty() {
                total_pages
            } else {
                end_str.parse::<usize>().map_err(|_| {
                    PdfToCsvError::InvalidConfig(format!("Invalid page range {part:?} in {spec:?}"))
                })?
            };
            if end_str.is_empty() && start > total_pages {
                continue;
            }
            if end < start || end < 1 {
                return Err(PdfToCsvError::InvalidConfig(format!(
                    "Invalid page range {part:?}: start must be >= 1 and <= end"
                )));
            }
            for page_num in start..=end.min(total_pages) {
                selected.insert(page_num);
            }
        } else {
            let page_num = part.parse::<usize>().map_err(|_| {
                PdfToCsvError::InvalidConfig(format!("Invalid page number {part:?} in {spec:?}"))
            })?;
            if page_num < 1 {
                return Err(PdfToCsvError::InvalidConfig(format!(
                    "Page numbers must be >= 1, got {page_num}"
                )));
            }
            if page_num <= total_pages {
                selected.insert(page_num);
            }
        }
    }

    Ok(selected.into_iter().collect())
}

fn empty_selection_warning(spec: Option<&str>, total_pages: usize) -> Option<String> {
    let raw = spec?;
    let trimmed = raw.trim();
    if !trimmed.is_empty() && total_pages > 0 {
        Some(format!(
            "Page selection {raw:?} matched 0 pages (document has {total_pages} page(s))."
        ))
    } else {
        None
    }
}

fn check_pixel_budget(
    width: u32,
    height: u32,
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
) -> Result<u64> {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    if let Some(cap) = max_page_pixels
        && pixels > cap
    {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Page {page_number} dimensions ({width}x{height} = {pixels} px) exceed max_page_pixels ({cap} px)."
        )));
    }
    let new_total = accumulated_pixels.saturating_add(pixels);
    if let Some(cap) = max_total_pixels
        && new_total > cap
    {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Cumulative rendered pixel count ({new_total} px) exceeds max_total_pixels ({cap} px)."
        )));
    }
    Ok(new_total)
}

fn is_pdf_bytes(data: &[u8]) -> bool {
    let head = &data[..data.len().min(SNIFF_HEAD_LEN)];
    let trimmed = head
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c))
        .map_or(&[][..], |idx| &head[idx..]);
    if trimmed.starts_with(b"%PDF-") {
        return true;
    }
    if looks_like_image_bytes(head) {
        return false;
    }
    head.windows(5).any(|window| window == b"%PDF-")
}

fn is_tiff_bytes(data: &[u8]) -> bool {
    data.starts_with(b"II*\x00")
        || data.starts_with(b"MM\x00*")
        || data.starts_with(b"II+\x00")
        || data.starts_with(b"MM\x00+")
}

fn looks_like_image_bytes(head: &[u8]) -> bool {
    const IMAGE_PREFIXES: &[&[u8]] = &[b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"BM"];
    if IMAGE_PREFIXES.iter().any(|p| head.starts_with(p)) || is_tiff_bytes(head) {
        return true;
    }
    head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP"
}

fn read_head_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; SNIFF_HEAD_LEN];
    let n = file.read(&mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

fn has_pdf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
}

fn path_looks_like_pdf(path: &Path) -> Result<bool> {
    let head = read_head_bytes(path)?;
    if is_pdf_bytes(&head) {
        return Ok(true);
    }
    if looks_like_image_bytes(&head) {
        return Ok(false);
    }
    Ok(has_pdf_extension(path))
}

fn composite_rgba_onto_white(rgba: image::RgbaImage) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let raw = rgba.into_raw();
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for px in raw.as_chunks::<4>().0 {
        let alpha = u32::from(px[3]);
        match alpha {
            255 => out.extend_from_slice(&px[..3]),
            0 => out.extend_from_slice(&[255, 255, 255]),
            a => {
                let inv = 255 - a;
                let blend = |c: u8| -> u8 { ((u32::from(c) * a + 255 * inv + 127) / 255) as u8 };
                out.push(blend(px[0]));
                out.push(blend(px[1]));
                out.push(blend(px[2]));
            }
        }
    }
    RgbImage::from_raw(w, h, out).expect("composited RGB buffer size matches dimensions")
}

fn dynamic_to_opaque_rgb(img: DynamicImage) -> RgbImage {
    match img {
        DynamicImage::ImageRgb8(rgb) => rgb,
        other if other.color().has_alpha() => composite_rgba_onto_white(other.to_rgba8()),
        other => other.to_rgb8(),
    }
}

fn is_tall_scrolling_shape(width: u32, height: u32, max_dim: u32) -> bool {
    max_dim > 0
        && width >= TALL_IMAGE_MIN_WIDTH
        && height > max_dim
        && (f64::from(height) / f64::from(width)) >= TALL_IMAGE_MIN_ASPECT
}

fn downscale_if_oversized(img: RgbImage, max_image_dimension: Option<u32>) -> Result<RgbImage> {
    let Some(max_dim) = max_image_dimension.filter(|&d| d > 0) else {
        return Ok(img);
    };
    let (w, h) = img.dimensions();
    let longest = w.max(h);
    if longest <= max_dim {
        return Ok(img);
    }
    let scale = f64::from(max_dim) / f64::from(longest);
    let new_w = ((f64::from(w) * scale).round() as u32).max(1);
    let new_h = ((f64::from(h) * scale).round() as u32).max(1);
    Ok(resize_rgb(&img, new_w, new_h, ResizeFilter::Area))
}

fn crop_rgb_rows(img: &RgbImage, y_start: u32, y_end: u32) -> RgbImage {
    let w = img.width();
    let crop_h = y_end.saturating_sub(y_start);
    let row_bytes = (w as usize) * 3;
    let src = img.as_raw();
    let start_off = (y_start as usize) * row_bytes;
    let end_off = (y_end as usize) * row_bytes;
    RgbImage::from_raw(w, crop_h, src[start_off..end_off].to_vec())
        .expect("cropped strip buffer matches row stride")
}

fn find_vertical_cut_y(img: &RgbImage, y_lo: u32, y_hi: u32, y_target: u32) -> u32 {
    let w = img.width();
    if y_hi <= y_lo + 1 || w <= 1 {
        return y_target.clamp(y_lo, y_hi.saturating_sub(1).max(y_lo));
    }

    let band = crop_rgb_rows(img, y_lo, y_hi);
    let gray = rgb_to_gray(&band);
    let raw = gray.as_raw();
    let band_h = gray.height() as usize;
    let band_w = gray.width() as usize;

    let mut row_energy = vec![0i64; band_h];
    for (y, energy) in row_energy.iter_mut().enumerate() {
        let row = &raw[y * band_w..(y + 1) * band_w];
        let mut sum = 0i64;
        for pair in row.windows(2) {
            sum += i64::from((i16::from(pair[1]) - i16::from(pair[0])).abs());
        }
        *energy = sum;
    }

    let smooth: Vec<i64> = if band_h >= 5 {
        let mut out = vec![0i64; band_h];
        for (i, val) in out.iter_mut().enumerate() {
            let lo = i.saturating_sub(2);
            let hi = (i + 3).min(band_h);
            let sum: i64 = row_energy[lo..hi].iter().sum();
            *val = if i == 0 || i + 1 == band_h {
                let end_sum: i64 = if i == 0 {
                    row_energy[..3].iter().sum()
                } else {
                    row_energy[band_h - 3..].iter().sum()
                };
                (end_sum * 5) / 3
            } else if i == 1 || i + 2 == band_h {
                (sum * 5) / ((hi - lo) as i64)
            } else {
                sum
            };
        }
        out
    } else {
        row_energy
    };

    let (min_idx, &min_e) = smooth
        .iter()
        .enumerate()
        .min_by_key(|(_, e)| *e)
        .unwrap_or((0, &0));
    let tol = min_e + (256i64).max(i64::from(w) * 2);
    let target_rel = y_target.saturating_sub(y_lo) as usize;

    let mut best_mid = min_idx;
    let mut best_dist = best_mid.abs_diff(target_rel);
    let mut best_len = 0usize;
    let mut idx = 0usize;
    while idx < smooth.len() {
        if smooth[idx] > tol {
            idx += 1;
            continue;
        }
        let start = idx;
        while idx < smooth.len() && smooth[idx] <= tol {
            idx += 1;
        }
        let end = idx - 1;
        let mid = (start + end) / 2;
        let run_len = end - start + 1;
        let dist = mid.abs_diff(target_rel);
        if (run_len >= 3 && best_len < 3)
            || ((run_len >= 3) == (best_len >= 3)
                && (dist < best_dist || (dist == best_dist && run_len > best_len)))
        {
            best_mid = mid;
            best_dist = dist;
            best_len = run_len;
        }
    }

    y_lo + best_mid as u32
}

fn split_tall_rgb_image(
    mut rgb: RgbImage,
    max_dim: u32,
    max_strips: Option<usize>,
) -> Result<Vec<RgbImage>> {
    if rgb.width() > max_dim {
        let scale = f64::from(max_dim) / f64::from(rgb.width());
        let new_h = ((f64::from(rgb.height()) * scale).round() as u32).max(1);
        rgb = resize_rgb(&rgb, max_dim, new_h, ResizeFilter::Area);
    }

    let (w, h) = rgb.dimensions();
    let strip_cap = max_strips.map_or(MAX_VERTICAL_STRIPS_PER_PAGE, |m| {
        MAX_VERTICAL_STRIPS_PER_PAGE.min(m)
    });
    let min_possible = h.div_ceil(max_dim) as usize;
    if strip_cap == 0 || min_possible > strip_cap {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Tall image ({w}x{h} px) requires at least {min_possible} vertical strips, exceeding limit ({strip_cap} strips / max_pages)."
        )));
    }

    let mut target_h = ((f64::from(w) * 1.45).round() as u32).clamp(1600.min(max_dim), max_dim);
    if (h.div_ceil(target_h) as usize) > strip_cap {
        target_h = max_dim.min(h.div_ceil(strip_cap as u32));
    }

    let mut strips = Vec::new();
    let mut y = 0u32;
    while y < h {
        let remaining = h - y;
        let limit_tail = ((f64::from(target_h) * 1.25) as u32).max(target_h);
        if remaining <= max_dim && (remaining <= limit_tail || strips.len() + 1 >= strip_cap) {
            strips.push(crop_rgb_rows(&rgb, y, h));
            break;
        }
        if strips.len() + 1 >= strip_cap {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "Tall image ({w}x{h} px) exceeds vertical strip limit ({strip_cap} strips / max_pages)."
            )));
        }

        let remaining_slots_after = strip_cap.saturating_sub(strips.len() + 1) as u32;
        let min_cut_for_cap = h.saturating_sub(remaining_slots_after.saturating_mul(max_dim));
        let y_target = (y + target_h).max(min_cut_for_cap).min(h);
        let margin = (target_h / 5).clamp(80, 320);
        let y_lo = (y + 400)
            .max(y_target.saturating_sub(margin))
            .max(min_cut_for_cap);
        let y_hi = h
            .saturating_sub(200)
            .min(y + max_dim)
            .min(y_target.saturating_add(margin));
        let y_cut = if y_hi > y_lo + 4 {
            find_vertical_cut_y(&rgb, y_lo, y_hi, y_target)
        } else {
            (y + max_dim).min(h)
        };
        strips.push(crop_rgb_rows(&rgb, y, y_cut));
        y = y_cut;
    }

    Ok(strips)
}

fn finalize_raster_pages(
    rgb: RgbImage,
    max_image_dimension: Option<u32>,
    max_strips: Option<usize>,
) -> Result<Vec<RgbImage>> {
    if max_strips == Some(0) {
        return Err(PdfToCsvError::InvalidConfig(
            "Image exceeds vertical strip limit (0 strips remaining / max_pages).".to_owned(),
        ));
    }
    if let Some(max_dim) = max_image_dimension.filter(|&d| d > 0)
        && is_tall_scrolling_shape(rgb.width(), rgb.height(), max_dim)
    {
        return split_tall_rgb_image(rgb, max_dim, max_strips);
    }
    Ok(vec![downscale_if_oversized(rgb, max_image_dimension)?])
}

trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

struct TiffStream {
    decoder: TiffDecoder<Box<dyn ReadSeek + Send>>,
    total_frames: usize,
}

impl TiffStream {
    fn from_reader<R: Read + Seek + Send + 'static>(reader: R, label: &str) -> Result<Self> {
        let mut limits = TiffLimits::default();
        limits.decoding_buffer_size = 512 * 1024 * 1024;
        limits.intermediate_buffer_size = 256 * 1024 * 1024;
        let mut decoder = TiffDecoder::new(Box::new(reader) as Box<dyn ReadSeek + Send>)
            .map_err(|err| PdfToCsvError::Image(format!("Could not decode TIFF {label}: {err}")))?
            .with_limits(limits);

        let mut total_frames = 1usize;
        while decoder.more_images() {
            decoder.next_image().map_err(|err| {
                PdfToCsvError::Image(format!("Could not enumerate TIFF frames in {label}: {err}"))
            })?;
            total_frames += 1;
        }
        Ok(Self {
            decoder,
            total_frames,
        })
    }

    fn decode_frame(
        &mut self,
        frame_index: usize,
        page_number: usize,
        max_page_pixels: Option<u64>,
        accumulated_pixels: u64,
        max_total_pixels: Option<u64>,
        label: &str,
    ) -> Result<(RgbImage, u64)> {
        self.decoder.seek_to_image(frame_index).map_err(|err| {
            PdfToCsvError::Image(format!(
                "Could not seek to TIFF frame {} in {label}: {err}",
                frame_index + 1
            ))
        })?;
        let (width, height) = self.decoder.dimensions().map_err(|err| {
            PdfToCsvError::Image(format!("Could not read TIFF dimensions in {label}: {err}"))
        })?;
        if width == 0 || height == 0 {
            return Err(PdfToCsvError::Image(format!(
                "Invalid zero TIFF frame dimensions in {label}"
            )));
        }

        let new_total = check_pixel_budget(
            width,
            height,
            page_number,
            max_page_pixels,
            accumulated_pixels,
            max_total_pixels,
        )?;

        let orient = self
            .decoder
            .find_tag_unsigned::<u16>(TiffTag::Orientation)
            .ok()
            .flatten()
            .and_then(|val| Orientation::from_exif(val.min(255) as u8))
            .unwrap_or(Orientation::NoTransforms);

        let color_type = self.decoder.colortype().map_err(|err| {
            PdfToCsvError::Image(format!("Unsupported TIFF color type in {label}: {err}"))
        })?;

        let mut buffer = TiffDecodingResult::U8(Vec::new());
        let layout = self
            .decoder
            .read_image_to_buffer(&mut buffer)
            .map_err(|err| {
                PdfToCsvError::Image(format!("Could not decode TIFF frame in {label}: {err}"))
            })?;

        let rgb = tiff_buffer_to_rgb(
            width,
            height,
            color_type,
            layout,
            &buffer,
            &mut self.decoder,
            label,
        )?;
        let oriented = if orient == Orientation::NoTransforms {
            rgb
        } else {
            let mut dyn_img = DynamicImage::ImageRgb8(rgb);
            dyn_img.apply_orientation(orient);
            dyn_img.into_rgb8()
        };
        Ok((oriented, new_total))
    }
}

fn tiff_buffer_to_rgb(
    width: u32,
    height: u32,
    color_type: TiffColorType,
    layout: tiff::decoder::BufferLayoutPreference,
    buffer: &TiffDecodingResult,
    decoder: &mut TiffDecoder<Box<dyn ReadSeek + Send>>,
    label: &str,
) -> Result<RgbImage> {
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| PdfToCsvError::Image(format!("TIFF dimensions overflow in {label}")))?;
    let planar = layout.planes > 1;
    let plane_stride = layout.plane_stride.map_or(0, |n| n.get());

    match (color_type, buffer) {
        (TiffColorType::RGB(8), TiffDecodingResult::U8(bytes)) => {
            if !planar && px_count.checked_mul(3).is_some_and(|n| bytes.len() >= n) {
                RgbImage::from_raw(width, height, bytes[..px_count * 3].to_vec()).ok_or_else(|| {
                    PdfToCsvError::Image(format!("TIFF RGB8 buffer size mismatch in {label}"))
                })
            } else if planar && layout.planes >= 3 {
                interleave_3_u8(width, height, bytes, plane_stride, label)
            } else {
                Err(PdfToCsvError::Image(format!(
                    "Truncated TIFF RGB8 frame buffer in {label}"
                )))
            }
        }
        (TiffColorType::RGB(16), TiffDecodingResult::U16(words)) => {
            if !planar && px_count.checked_mul(3).is_some_and(|n| words.len() >= n) {
                let mut out = Vec::with_capacity(px_count * 3);
                for &w in &words[..px_count * 3] {
                    out.push((w >> 8) as u8);
                }
                RgbImage::from_raw(width, height, out).ok_or_else(|| {
                    PdfToCsvError::Image(format!("TIFF RGB16 size mismatch in {label}"))
                })
            } else if planar && layout.planes >= 3 {
                interleave_3_u16(width, height, words, plane_stride, label)
            } else {
                Err(PdfToCsvError::Image(format!(
                    "Truncated TIFF RGB16 frame buffer in {label}"
                )))
            }
        }
        (TiffColorType::RGBA(8), TiffDecodingResult::U8(bytes)) => {
            let rgba_bytes = if !planar && bytes.len() >= px_count * 4 {
                bytes[..px_count * 4].to_vec()
            } else if planar && layout.planes >= 4 {
                interleave_4_u8(bytes, px_count, plane_stride, label)?
            } else {
                return Err(PdfToCsvError::Image(format!(
                    "Truncated TIFF RGBA8 frame buffer in {label}"
                )));
            };
            let rgba = image::RgbaImage::from_raw(width, height, rgba_bytes).ok_or_else(|| {
                PdfToCsvError::Image(format!("TIFF RGBA8 size mismatch in {label}"))
            })?;
            Ok(composite_rgba_onto_white(rgba))
        }
        (TiffColorType::RGBA(16), TiffDecodingResult::U16(words))
            if !planar && words.len() >= px_count * 4 =>
        {
            let mut rgba_bytes = Vec::with_capacity(px_count * 4);
            for &w in &words[..px_count * 4] {
                rgba_bytes.push((w >> 8) as u8);
            }
            let rgba = image::RgbaImage::from_raw(width, height, rgba_bytes).ok_or_else(|| {
                PdfToCsvError::Image(format!("TIFF RGBA16 size mismatch in {label}"))
            })?;
            Ok(composite_rgba_onto_white(rgba))
        }
        (TiffColorType::Gray(8), TiffDecodingResult::U8(bytes)) if bytes.len() >= px_count => {
            let mut out = Vec::with_capacity(px_count * 3);
            for &g in &bytes[..px_count] {
                out.extend_from_slice(&[g, g, g]);
            }
            RgbImage::from_raw(width, height, out)
                .ok_or_else(|| PdfToCsvError::Image(format!("TIFF Gray8 size mismatch in {label}")))
        }
        (TiffColorType::Gray(1), TiffDecodingResult::U8(bytes)) => {
            let row_bytes = width.div_ceil(8) as usize;
            if bytes.len() < row_bytes * (height as usize) {
                return Err(PdfToCsvError::Image(format!(
                    "Truncated 1-bit TIFF frame buffer in {label}"
                )));
            }
            let mut out = Vec::with_capacity(px_count * 3);
            for row in bytes[..row_bytes * (height as usize)].chunks_exact(row_bytes) {
                for x in 0..width as usize {
                    let bit = (row[x / 8] >> (7 - (x % 8))) & 1;
                    let v = if bit != 0 { 255 } else { 0 };
                    out.extend_from_slice(&[v, v, v]);
                }
            }
            RgbImage::from_raw(width, height, out)
                .ok_or_else(|| PdfToCsvError::Image(format!("TIFF Gray1 size mismatch in {label}")))
        }
        (TiffColorType::Gray(16), TiffDecodingResult::U16(words)) if words.len() >= px_count => {
            let mut out = Vec::with_capacity(px_count * 3);
            for &w in &words[..px_count] {
                let g = (w >> 8) as u8;
                out.extend_from_slice(&[g, g, g]);
            }
            RgbImage::from_raw(width, height, out).ok_or_else(|| {
                PdfToCsvError::Image(format!("TIFF Gray16 size mismatch in {label}"))
            })
        }
        (TiffColorType::GrayA(8), TiffDecodingResult::U8(bytes))
            if !planar && bytes.len() >= px_count * 2 =>
        {
            let mut rgba_bytes = Vec::with_capacity(px_count * 4);
            for ga in bytes[..px_count * 2].as_chunks::<2>().0 {
                rgba_bytes.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            let rgba = image::RgbaImage::from_raw(width, height, rgba_bytes).ok_or_else(|| {
                PdfToCsvError::Image(format!("TIFF GrayA8 size mismatch in {label}"))
            })?;
            Ok(composite_rgba_onto_white(rgba))
        }
        (TiffColorType::CMYK(8), TiffDecodingResult::U8(bytes))
            if !planar && bytes.len() >= px_count * 4 =>
        {
            let mut out = Vec::with_capacity(px_count * 3);
            for cmyk in bytes[..px_count * 4].as_chunks::<4>().0 {
                let kf = 1.0 - f32::from(cmyk[3]) / 255.0;
                out.push(((255.0 - f32::from(cmyk[0])) * kf).round() as u8);
                out.push(((255.0 - f32::from(cmyk[1])) * kf).round() as u8);
                out.push(((255.0 - f32::from(cmyk[2])) * kf).round() as u8);
            }
            RgbImage::from_raw(width, height, out)
                .ok_or_else(|| PdfToCsvError::Image(format!("TIFF CMYK8 size mismatch in {label}")))
        }
        (TiffColorType::Palette(8), TiffDecodingResult::U8(indices))
            if indices.len() >= px_count =>
        {
            let map = decoder
                .find_tag_unsigned_vec::<u16>(TiffTag::ColorMap)
                .map_err(|err| {
                    PdfToCsvError::Image(format!("Missing TIFF ColorMap tag in {label}: {err}"))
                })?
                .ok_or_else(|| {
                    PdfToCsvError::Image(format!("Missing TIFF ColorMap tag in {label}"))
                })?;
            let entries = map.len() / 3;
            if entries == 0 {
                return Err(PdfToCsvError::Image(format!(
                    "Empty TIFF ColorMap tag in {label}"
                )));
            }
            let mut out = Vec::with_capacity(px_count * 3);
            for &idx in &indices[..px_count] {
                let i = usize::from(idx).min(entries - 1);
                out.push((map[i] >> 8) as u8);
                out.push((map[entries + i] >> 8) as u8);
                out.push((map[entries * 2 + i] >> 8) as u8);
            }
            RgbImage::from_raw(width, height, out).ok_or_else(|| {
                PdfToCsvError::Image(format!("TIFF Palette8 size mismatch in {label}"))
            })
        }
        _ => Err(PdfToCsvError::Image(format!(
            "Unsupported TIFF pixel format {color_type:?} in {label}"
        ))),
    }
}

fn validate_planar_buffer(
    px_count: usize,
    stride_elems: usize,
    planes: usize,
    elem_len: usize,
    label: &str,
) -> Result<usize> {
    let required = stride_elems
        .checked_mul(planes.saturating_sub(1))
        .and_then(|v| v.checked_add(px_count))
        .ok_or_else(|| PdfToCsvError::Image(format!("Planar TIFF stride overflow in {label}")))?;
    if stride_elems < px_count || elem_len < required {
        return Err(PdfToCsvError::Image(format!(
            "Truncated planar TIFF frame in {label}"
        )));
    }
    px_count
        .checked_mul(planes)
        .ok_or_else(|| PdfToCsvError::Image(format!("Planar TIFF buffer overflow in {label}")))
}

fn interleave_3_u8(
    width: u32,
    height: u32,
    bytes: &[u8],
    plane_stride: usize,
    label: &str,
) -> Result<RgbImage> {
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| PdfToCsvError::Image(format!("Planar RGB TIFF overflow in {label}")))?;
    let out_bytes = validate_planar_buffer(px_count, plane_stride, 3, bytes.len(), label)?;
    let mut out = Vec::with_capacity(out_bytes);
    for i in 0..px_count {
        out.push(bytes[i]);
        out.push(bytes[plane_stride + i]);
        out.push(bytes[plane_stride * 2 + i]);
    }
    RgbImage::from_raw(width, height, out)
        .ok_or_else(|| PdfToCsvError::Image(format!("Planar RGB TIFF size mismatch in {label}")))
}

fn interleave_3_u16(
    width: u32,
    height: u32,
    words: &[u16],
    plane_stride: usize,
    label: &str,
) -> Result<RgbImage> {
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| PdfToCsvError::Image(format!("Planar RGB16 TIFF overflow in {label}")))?;
    if !plane_stride.is_multiple_of(2) {
        return Err(PdfToCsvError::Image(format!(
            "Unaligned planar RGB16 TIFF stride ({plane_stride} bytes) in {label}"
        )));
    }
    let stride_words = plane_stride / 2;
    let out_bytes = validate_planar_buffer(px_count, stride_words, 3, words.len(), label)?;
    let mut out = Vec::with_capacity(out_bytes);
    for i in 0..px_count {
        out.push((words[i] >> 8) as u8);
        out.push((words[stride_words + i] >> 8) as u8);
        out.push((words[stride_words * 2 + i] >> 8) as u8);
    }
    RgbImage::from_raw(width, height, out)
        .ok_or_else(|| PdfToCsvError::Image(format!("TIFF RGB16 size mismatch in {label}")))
}

fn interleave_4_u8(
    bytes: &[u8],
    px_count: usize,
    plane_stride: usize,
    label: &str,
) -> Result<Vec<u8>> {
    let out_bytes = validate_planar_buffer(px_count, plane_stride, 4, bytes.len(), label)?;
    let mut out = Vec::with_capacity(out_bytes);
    for i in 0..px_count {
        out.push(bytes[i]);
        out.push(bytes[plane_stride + i]);
        out.push(bytes[plane_stride * 2 + i]);
        out.push(bytes[plane_stride * 3 + i]);
    }
    Ok(out)
}

fn decode_non_tiff_raster_bytes(
    bytes: &[u8],
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
    label: &str,
) -> Result<(RgbImage, u64)> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|err| PdfToCsvError::Image(format!("Unreadable image {label}: {err}")))?;
    decode_with_image_reader(
        reader,
        page_number,
        max_page_pixels,
        accumulated_pixels,
        max_total_pixels,
        label,
    )
}

fn decode_non_tiff_raster_path(
    path: &Path,
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
) -> Result<(RgbImage, u64)> {
    let label = path.display().to_string();
    let reader = ImageReader::open(path)
        .map_err(PdfToCsvError::Io)?
        .with_guessed_format()
        .map_err(|err| PdfToCsvError::Image(format!("Unreadable image {label}: {err}")))?;
    decode_with_image_reader(
        reader,
        page_number,
        max_page_pixels,
        accumulated_pixels,
        max_total_pixels,
        &label,
    )
}

fn decode_with_image_reader<R: BufRead + Seek>(
    reader: ImageReader<R>,
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
    label: &str,
) -> Result<(RgbImage, u64)> {
    let mut decoder = reader.into_decoder().map_err(|err| {
        PdfToCsvError::Image(format!(
            "Unsupported or unreadable image input: {label} ({err})"
        ))
    })?;
    let (width, height) = decoder.dimensions();
    if width == 0 || height == 0 {
        return Err(PdfToCsvError::Image(format!(
            "Invalid zero image dimensions in {label}"
        )));
    }

    let new_total = check_pixel_budget(
        width,
        height,
        page_number,
        max_page_pixels,
        accumulated_pixels,
        max_total_pixels,
    )?;

    let mut limits = Limits::default();
    let max_bytes = max_page_pixels
        .map(|px| px.saturating_mul(16).max(DEFAULT_IMAGE_ALLOC_LIMIT))
        .unwrap_or(DEFAULT_IMAGE_ALLOC_LIMIT);
    limits.max_alloc = Some(max_bytes);
    let _ = decoder.set_limits(limits);

    let orient = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder).map_err(|err| match err {
        ImageError::Limits(_) => PdfToCsvError::InvalidConfig(format!(
            "Image exceeds decompression safety limit: {label} ({err})"
        )),
        other => PdfToCsvError::Image(format!("Could not decode image input: {label} ({other})")),
    })?;
    if orient != Orientation::NoTransforms {
        dyn_img.apply_orientation(orient);
    }
    Ok((dynamic_to_opaque_rgb(dyn_img), new_total))
}

fn count_image_frames_at_path(path: &Path) -> Result<usize> {
    let head = read_head_bytes(path)?;
    if is_tiff_bytes(&head) || is_tiff_extension(path) {
        let file = File::open(path)?;
        let tiff = TiffStream::from_reader(BufReader::new(file), &path.display().to_string())?;
        return Ok(tiff.total_frames);
    }
    // Probe non-TIFF headers cleanly so corrupt text/non-image files reject early.
    let reader = ImageReader::new(BufReader::new(File::open(path)?))
        .with_guessed_format()
        .map_err(|err| {
            PdfToCsvError::Image(format!("Unreadable image {}: {err}", path.display()))
        })?;
    let decoder = reader.into_decoder().map_err(|err| {
        PdfToCsvError::Image(format!(
            "Unsupported or unreadable image input: {} ({err})",
            path.display()
        ))
    })?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Image(format!(
            "Invalid zero image dimensions in {}",
            path.display()
        )));
    }
    Ok(1)
}

fn is_tiff_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
}

const MIN_UNMAPPED_CMAP_CHARS: usize = 3;

#[inline]
fn is_unmapped_cmap_cp(cp: u32) -> bool {
    cp == 0 || cp > 0x10_FFFF || (cp < 32 && !matches!(cp, 9 | 10 | 12 | 13))
}

#[inline]
fn is_garbled_cmap_cp(cp: u32) -> bool {
    cp == 0xFFFD || (0xE000..=0xF8FF).contains(&cp)
}

fn is_usable_cmap_counts(non_ws_count: usize, garbled: usize, unmapped: usize) -> bool {
    if non_ws_count < MIN_NATIVE_NON_WS_CHARS {
        return false;
    }
    if unmapped >= MIN_UNMAPPED_CMAP_CHARS {
        return ((garbled + unmapped) as f64 / (non_ws_count + unmapped) as f64)
            <= MAX_GARBLED_CHAR_RATIO;
    }
    (garbled as f64 / non_ws_count as f64) <= MAX_GARBLED_CHAR_RATIO
}

#[derive(Debug, Default, Clone, Copy)]
struct CmapScanCounts {
    non_ws: usize,
    garbled: usize,
    unmapped: usize,
}

fn scan_textpage_unicodes<F>(page: &PdfPage<'_>, mut f: F) -> Option<CmapScanCounts>
where
    F: FnMut(&pdfium_render::prelude::PdfPageTextChar<'_>, char),
{
    let Ok(text_page) = page.text() else {
        return None;
    };
    let n_chars = text_page.len();
    if n_chars < MIN_NATIVE_NON_WS_CHARS as i32 {
        return None;
    }

    let chars = text_page.chars();
    let total = chars.len();
    let mut counts = CmapScanCounts::default();
    let mut raw_idx = 0usize;

    while raw_idx < total {
        let Ok(c) = chars.get(raw_idx) else {
            break;
        };
        let cp = c.unicode_value();
        if is_unmapped_cmap_cp(cp) {
            f(&c, '\0');
            counts.unmapped += 1;
            raw_idx += 1;
            continue;
        }
        if (0xD800..=0xDBFF).contains(&cp)
            && raw_idx + 1 < total
            && let Ok(c2) = chars.get(raw_idx + 1)
        {
            let cp2 = c2.unicode_value();
            if (0xDC00..=0xDFFF).contains(&cp2) {
                let combined = 0x10000 + ((cp - 0xD800) << 10) + (cp2 - 0xDC00);
                if let Some(ch) = char::from_u32(combined) {
                    f(&c, ch);
                    if !ch.is_whitespace() {
                        counts.non_ws += 1;
                    }
                }
                raw_idx += 2;
                continue;
            }
        }
        if (0xD800..=0xDFFF).contains(&cp) {
            raw_idx += 1;
            continue;
        }
        if let Some(ch) = char::from_u32(cp) {
            f(&c, ch);
            if !ch.is_whitespace() {
                counts.non_ws += 1;
                if is_garbled_cmap_cp(cp) {
                    counts.garbled += 1;
                }
            }
        }
        raw_idx += 1;
    }
    Some(counts)
}

fn page_has_usable_native_text(page: &PdfPage<'_>) -> bool {
    let Some(counts) = scan_textpage_unicodes(page, |_, _| {}) else {
        return false;
    };
    is_usable_cmap_counts(counts.non_ws, counts.garbled, counts.unmapped)
}

fn page_has_large_raster_image(page: &PdfPage<'_>) -> bool {
    let page_area = (f64::from(page.width().value) * f64::from(page.height().value)).max(1.0);
    for obj in page.objects().iter() {
        if obj.object_type() != PdfPageObjectType::Image {
            continue;
        }
        if let Ok(rect) = obj.bounds() {
            let obj_area =
                f64::from(rect.width().value.max(0.0)) * f64::from(rect.height().value.max(0.0));
            if (obj_area / page_area) >= MIN_EMBEDDED_PAGE_COVERAGE {
                return true;
            }
        }
    }
    false
}

/// Return `true` when `page` contains usable native text and no large embedded raster scan (`>= 8%` area).
///
/// Caller must hold [`PdfiumGuard`] while borrowing `page`.
pub fn is_pdf_page_pure_digital(page: &PdfPage<'_>) -> bool {
    page_has_usable_native_text(page) && !page_has_large_raster_image(page)
}

#[derive(Default)]
struct WordAccumulator {
    chars: Vec<char>,
    bbox: Option<[f32; 4]>,
    prev_raw_box: Option<[f64; 4]>,
    dir: i8, // 0 = undecided, 1 = LTR, -1 = RTL
}

impl WordAccumulator {
    fn flush(&mut self, img_w: f32, img_h: f32, out: &mut Vec<OcrToken>) {
        if let (false, Some([x1, y1, x2, y2])) = (self.chars.is_empty(), self.bbox) {
            let raw: String = self.chars.drain(..).collect();
            let txt = if raw.bytes().all(|b| matches!(b, 0x21..=0x7e)) {
                raw
            } else {
                clean_cell_text_with_options(&raw, false)
            };
            if !txt.is_empty() && x2 > 0.0 && y2 > 0.0 && x1 < img_w && y1 < img_h {
                out.push(OcrToken::new(
                    txt,
                    x1.max(0.0),
                    y1.max(0.0),
                    x2.min(img_w),
                    y2.min(img_h),
                ));
            }
        } else {
            self.chars.clear();
        }
        self.bbox = None;
        self.prev_raw_box = None;
        self.dir = 0;
    }

    fn push(&mut self, ch: char, box_coords: [f32; 4], raw_box: [f64; 4]) {
        match &mut self.bbox {
            None => {
                self.chars.clear();
                self.chars.push(ch);
                self.bbox = Some(box_coords);
                self.dir = 0;
            }
            Some(b) => {
                self.chars.push(ch);
                b[0] = b[0].min(box_coords[0]);
                b[1] = b[1].min(box_coords[1]);
                b[2] = b[2].max(box_coords[2]);
                b[3] = b[3].max(box_coords[3]);
            }
        }
        self.prev_raw_box = Some(raw_box);
    }
}

struct DecodedPdfChar {
    ch: char,
    bounds: Option<[f64; 4]>,
}

/// Extract word-level [`OcrToken`]s in pixel coordinates matching an `(img_w, img_h)` page render.
///
/// Caller must hold [`PdfiumGuard`] while borrowing `page`. Returns an empty `Vec` on scanned
/// pages or pages with garbled `/ToUnicode` mappings (`> 15%` replacement / PUA / control chars).
pub fn extract_native_pdf_tokens(page: &PdfPage<'_>, img_w: u32, img_h: u32) -> Vec<OcrToken> {
    if img_w == 0 || img_h == 0 {
        return Vec::new();
    }
    let mut decoded: Vec<DecodedPdfChar> = Vec::new();
    let Some(counts) = scan_textpage_unicodes(page, |text_char, ch| {
        if ch == '\0' || ch.is_whitespace() {
            decoded.push(DecodedPdfChar { ch, bounds: None });
            return;
        }
        let bounds = text_char
            .loose_bounds()
            .or_else(|_| text_char.tight_bounds())
            .ok()
            .and_then(|rect| {
                let left = f64::from(rect.left().value);
                let bottom = f64::from(rect.bottom().value);
                let right = f64::from(rect.right().value);
                let top = f64::from(rect.top().value);
                (!(right <= left && top <= bottom)).then_some([left, bottom, right, top])
            });
        decoded.push(DecodedPdfChar { ch, bounds });
    }) else {
        return Vec::new();
    };
    if !is_usable_cmap_counts(counts.non_ws, counts.garbled, counts.unmapped) {
        return Vec::new();
    }

    let Ok((pw, ph)) = checked_pixels_size(img_w, img_h) else {
        return Vec::new();
    };
    let fixed_cfg = PdfRenderConfig::new().set_fixed_size(pw, ph);
    let span: f32 = 100_000.0;
    let Ok((ix0, iy0)) = page.points_to_pixels(PdfPoints::ZERO, PdfPoints::ZERO, &fixed_cfg) else {
        return Vec::new();
    };
    let Ok((ix1, iy1)) = page.points_to_pixels(PdfPoints::new(span), PdfPoints::ZERO, &fixed_cfg)
    else {
        return Vec::new();
    };
    let Ok((ix2, iy2)) = page.points_to_pixels(PdfPoints::ZERO, PdfPoints::new(span), &fixed_cfg)
    else {
        return Vec::new();
    };

    let x0 = f64::from(ix0);
    let y0 = f64::from(iy0);
    let span64 = f64::from(span);
    let ax = (f64::from(ix1) - x0) / span64;
    let ay = (f64::from(iy1) - y0) / span64;
    let bx = (f64::from(ix2) - x0) / span64;
    let by = (f64::from(iy2) - y0) / span64;

    assemble_native_pdf_tokens(&decoded, img_w, img_h, x0, y0, ax, ay, bx, by)
}

#[allow(clippy::too_many_arguments)]
fn assemble_native_pdf_tokens(
    decoded: &[DecodedPdfChar],
    img_w: u32,
    img_h: u32,
    x0: f64,
    y0: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> Vec<OcrToken> {
    let f_img_w = img_w as f32;
    let f_img_h = img_h as f32;
    let mut words = Vec::new();
    let mut acc = WordAccumulator::default();

    for &DecodedPdfChar { ch, bounds } in decoded {
        if ch == '\0' || ch.is_whitespace() {
            acc.flush(f_img_w, f_img_h, &mut words);
            continue;
        }
        let Some([left, bottom, right, top]) = bounds else {
            continue;
        };

        let raw_box = [left, bottom, right, top];
        let dx1 = (x0 + ax * left + bx * top).round() as f32;
        let dy1 = (y0 + ay * left + by * top).round() as f32;
        let dx2 = (x0 + ax * right + bx * bottom).round() as f32;
        let dy2 = (y0 + ay * right + by * bottom).round() as f32;
        let (x1, x2) = if dx1 <= dx2 { (dx1, dx2) } else { (dx2, dx1) };
        let (y1, y2) = if dy1 <= dy2 { (dy1, dy2) } else { (dy2, dy1) };
        let ch_h = (y2 - y1).max(2.0);

        if let Some(cur_box) = acc.bbox {
            if acc.prev_raw_box == Some(raw_box) {
                // Multi-character PDF ligature expansion (e.g. fi, fl, ffi, Arabic لا):
                // PDFium emits the identical glyph box for each expanded code point; append
                // directly without horizontal-gap flushing or altering `dir`.
                acc.chars.push(ch);
                continue;
            }
            let prev_h = (cur_box[3] - cur_box[1]).max(2.0);
            let max_h = prev_h.max(ch_h);
            let same_line =
                (0.5 * (y1 + y2) - 0.5 * (cur_box[1] + cur_box[3])).abs() <= 0.5 * max_h;
            if !same_line {
                acc.flush(f_img_w, f_img_h, &mut words);
            } else if is_unicode_combining_mark(ch)
                && x1 >= cur_box[0] - 0.35 * max_h
                && x2 <= cur_box[2] + 0.35 * max_h
            {
                // Combining mark attaches to current cluster without changing direction state.
            } else {
                let ltr_gap = x1 - cur_box[2];
                let rtl_gap = cur_box[0] - x2;
                match acc.dir {
                    1 => {
                        if ltr_gap > 0.35 * max_h || ltr_gap < -0.5 * max_h {
                            acc.flush(f_img_w, f_img_h, &mut words);
                        }
                    }
                    -1 => {
                        if rtl_gap > 0.35 * max_h
                            || rtl_gap < -0.25 * max_h
                            || x2 > cur_box[2] + 0.25 * max_h
                        {
                            acc.flush(f_img_w, f_img_h, &mut words);
                        }
                    }
                    _ => {
                        let ltr_ok = (-0.5 * max_h..=0.35 * max_h).contains(&ltr_gap)
                            && x1 >= cur_box[0] - 0.15 * max_h
                            && x2 >= cur_box[2] - 0.15 * max_h;
                        let rtl_ok = (-0.25 * max_h..=0.35 * max_h).contains(&rtl_gap)
                            && x1 <= cur_box[0] + 0.15 * max_h
                            && x2 <= cur_box[2] + 0.15 * max_h;
                        if ltr_ok && rtl_ok {
                            acc.dir = if ltr_gap.abs() <= rtl_gap.abs() {
                                1
                            } else {
                                -1
                            };
                        } else if ltr_ok {
                            acc.dir = 1;
                        } else if rtl_ok {
                            acc.dir = -1;
                        } else {
                            acc.flush(f_img_w, f_img_h, &mut words);
                        }
                    }
                }
            }
        }

        acc.push(ch, [x1, y1, x2, y2], raw_box);
    }

    acc.flush(f_img_w, f_img_h, &mut words);
    words
}

fn bitmap_to_opaque_rgb(bitmap: &PdfBitmap<'_>, is_rgbx_fast: bool) -> Result<RgbImage> {
    let w = u32::try_from(bitmap.width())
        .map_err(|_| PdfToCsvError::Pdf("Negative rendered bitmap width".to_owned()))?;
    let h = u32::try_from(bitmap.height())
        .map_err(|_| PdfToCsvError::Pdf("Negative rendered bitmap height".to_owned()))?;
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Pdf(
            "Zero-sized rendered PDF bitmap".to_owned(),
        ));
    }

    if is_rgbx_fast {
        let raw = bitmap.as_raw_bytes();
        let expected = (w as usize) * (h as usize) * 4;
        if raw.len() < expected {
            return Err(PdfToCsvError::Pdf(
                "Truncated PDFium RGBx bitmap buffer".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for px in raw[..expected].as_chunks::<4>().0 {
            out.extend_from_slice(&px[..3]);
        }
        return RgbImage::from_raw(w, h, out)
            .ok_or_else(|| PdfToCsvError::Pdf("Invalid RGB bitmap dimensions".to_owned()));
    }

    match bitmap.format() {
        Ok(PdfBitmapFormat::Gray) => {
            let gray = bitmap_to_gray_image(bitmap, w, h)?;
            Ok(DynamicImage::ImageLuma8(gray).to_rgb8())
        }
        _ => {
            let dyn_img = bitmap
                .as_image()
                .map_err(|err| PdfToCsvError::Pdf(format!("Bitmap conversion failed: {err}")))?;
            Ok(dynamic_to_opaque_rgb(dyn_img))
        }
    }
}

fn checked_pixels_size(w: u32, h: u32) -> Result<(Pixels, Pixels)> {
    let pw = Pixels::try_from(w).map_err(|_| {
        PdfToCsvError::InvalidConfig(format!("Page width {w} exceeds PDFium limit"))
    })?;
    let ph = Pixels::try_from(h).map_err(|_| {
        PdfToCsvError::InvalidConfig(format!("Page height {h} exceeds PDFium limit"))
    })?;
    Ok((pw, ph))
}

fn render_page_bgrx(
    page: &PdfPage<'_>,
    dpi: u32,
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
) -> Result<(RgbImage, u64)> {
    let clamped_dpi = dpi.clamp(MIN_DPI, MAX_DPI);
    let scale = f64::from(clamped_dpi) / 72.0;
    let est_w = ((f64::from(page.width().value) * scale).ceil() as u32).max(1);
    let est_h = ((f64::from(page.height().value) * scale).ceil() as u32).max(1);
    let new_total = check_pixel_budget(
        est_w,
        est_h,
        page_number,
        max_page_pixels,
        accumulated_pixels,
        max_total_pixels,
    )?;
    let (pw, ph) = checked_pixels_size(est_w, est_h)?;
    let render_cfg = PdfRenderConfig::new()
        .set_fixed_size(pw, ph)
        .set_format(PdfBitmapFormat::BGRx)
        .set_reverse_byte_order(true)
        .set_clear_color(PdfColor::WHITE);
    let bitmap = page
        .render_with_config(&render_cfg)
        .map_err(|err| PdfToCsvError::Pdf(format!("Failed rendering PDF page: {err}")))?;
    let rgb = bitmap_to_opaque_rgb(&bitmap, true)?;
    Ok((rgb, new_total))
}

fn bitmap_to_gray_image(bitmap: &PdfBitmap<'_>, w: u32, h: u32) -> Result<GrayImage> {
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Pdf(
            "Zero-sized rendered PDF grayscale bitmap".to_owned(),
        ));
    }
    let raw = bitmap.as_raw_bytes();
    let stride = raw.len() / (h as usize);
    if stride < w as usize {
        return Err(PdfToCsvError::Pdf(
            "Truncated PDFium grayscale bitmap buffer".to_owned(),
        ));
    }
    let mut pixels = Vec::with_capacity((w as usize) * (h as usize));
    for row in 0..h as usize {
        let start = row * stride;
        pixels.extend_from_slice(&raw[start..start + w as usize]);
    }
    GrayImage::from_raw(w, h, pixels)
        .ok_or_else(|| PdfToCsvError::Pdf("Invalid grayscale bitmap dimensions".to_owned()))
}

#[derive(Clone)]
enum PdfBackupSource {
    Path(PathBuf),
    Bytes(Arc<Vec<u8>>),
}

struct FullRgbParams {
    backup: PdfBackupSource,
    password: Option<String>,
    lang_dir: Option<PathBuf>,
    page_number: usize,
    full_dpi: u32,
    max_page_pixels: Option<u64>,
}

fn build_ensure_full_rgb(params: FullRgbParams) -> FullRgbLoader {
    let cached: Arc<Mutex<Option<RgbImage>>> = Arc::new(Mutex::new(None));
    Arc::new(move || {
        {
            let guard_cache = cached
                .lock()
                .map_err(|_| PdfToCsvError::Runtime("Full-RGB cache lock poisoned".to_owned()))?;
            if let Some(img) = guard_cache.as_ref() {
                return Ok(img.clone());
            }
        }

        let pdfium_guard = bind_pdfium(params.lang_dir.as_deref())?;
        let doc = match &params.backup {
            PdfBackupSource::Path(p) => pdfium_guard
                .pdfium()
                .load_pdf_from_file(p, params.password.as_deref())
                .map_err(map_pdf_open_error)?,
            PdfBackupSource::Bytes(bytes) => pdfium_guard
                .pdfium()
                .load_pdf_from_byte_slice(bytes.as_slice(), params.password.as_deref())
                .map_err(map_pdf_open_error)?,
        };
        let page_idx = PdfPageIndex::try_from(params.page_number - 1).map_err(|_| {
            PdfToCsvError::Pdf(format!(
                "PDF page index out of range: {}",
                params.page_number
            ))
        })?;
        let page = doc
            .pages()
            .get(page_idx)
            .map_err(|err| PdfToCsvError::Pdf(format!("Could not load PDF page: {err}")))?;
        let (rgb, _) = render_page_bgrx(
            &page,
            params.full_dpi,
            params.page_number,
            params.max_page_pixels,
            0,
            None,
        )?;
        let mut guard_cache = cached
            .lock()
            .map_err(|_| PdfToCsvError::Runtime("Full-RGB cache lock poisoned".to_owned()))?;
        *guard_cache = Some(rgb.clone());
        Ok(rgb)
    })
}

struct PdfRenderOpts<'a> {
    page_number: usize,
    dpi: u32,
    extract_native_text: bool,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
    digital_fast_path: bool,
    lazy_rgb: bool,
    preflight_flags: Option<(bool, bool)>,
    backup: &'a PdfBackupSource,
    password: &'a Option<String>,
    lang_dir: &'a Option<PathBuf>,
}

pub(crate) fn gray_to_rgb_image(gray: &GrayImage) -> RgbImage {
    let (w, h) = gray.dimensions();
    let src = gray.as_raw();
    let mut rgb = Vec::with_capacity(src.len() * 3);
    for &v in src {
        rgb.extend_from_slice(&[v, v, v]);
    }
    RgbImage::from_raw(w, h, rgb).unwrap_or_else(|| RgbImage::new(w, h))
}

fn render_pdf_page(page: &PdfPage<'_>, opts: PdfRenderOpts<'_>) -> Result<(PageImage, u64)> {
    let clamped_dpi = opts.dpi.clamp(MIN_DPI, MAX_DPI);
    let page_w_pt = f64::from(page.width().value);
    let page_h_pt = f64::from(page.height().value);

    let (has_usable_text, has_raster_scan) = match opts.preflight_flags {
        Some(flags) => flags,
        None => {
            let raster = page_has_large_raster_image(page);
            let text = if opts.digital_fast_path
                && opts.extract_native_text
                && clamped_dpi == 250
                && !raster
            {
                page_has_usable_native_text(page)
            } else {
                false
            };
            (text, raster)
        }
    };

    let use_fast = opts.digital_fast_path
        && opts.extract_native_text
        && clamped_dpi == 250
        && has_usable_text
        && !has_raster_scan;

    if use_fast {
        let fast_scale = f64::from(DIGITAL_FAST_PATH_DPI) / 72.0;
        let est_w = ((page_w_pt * fast_scale).round() as u32).max(1);
        let est_h = ((page_h_pt * fast_scale).round() as u32).max(1);
        let new_total = check_pixel_budget(
            est_w,
            est_h,
            opts.page_number,
            opts.max_page_pixels,
            opts.accumulated_pixels,
            opts.max_total_pixels,
        )?;
        let (pw, ph) = checked_pixels_size(est_w, est_h)?;
        let render_cfg = PdfRenderConfig::new()
            .set_fixed_size(pw, ph)
            .set_format(PdfBitmapFormat::Gray)
            .set_reverse_byte_order(false)
            .use_grayscale_rendering(true)
            .set_path_smoothing(false)
            .set_clear_color(PdfColor::WHITE);
        let bitmap = page
            .render_with_config(&render_cfg)
            .map_err(|err| PdfToCsvError::Pdf(format!("Failed rendering PDF page: {err}")))?;
        let gray = bitmap_to_gray_image(&bitmap, est_w, est_h)?;
        let native_tokens = extract_native_pdf_tokens(page, gray.width(), gray.height());
        if !native_tokens.is_empty() {
            let width = gray.width();
            let height = gray.height();
            let rgb = if opts.lazy_rgb {
                RgbImage::new(0, 0)
            } else {
                gray_to_rgb_image(&gray)
            };
            let full_loader = build_ensure_full_rgb(FullRgbParams {
                backup: opts.backup.clone(),
                password: opts.password.clone(),
                lang_dir: opts.lang_dir.clone(),
                page_number: opts.page_number,
                full_dpi: clamped_dpi,
                max_page_pixels: opts.max_page_pixels,
            });
            return Ok((
                PageImage {
                    page_number: opts.page_number,
                    image_index: 0,
                    image: rgb,
                    width,
                    height,
                    source_mode: PageSourceMode::Render,
                    native_tokens: Some(native_tokens),
                    has_native_text: true,
                    has_raster_scan: false,
                    gray: Some(gray),
                    render_dpi: Some(DIGITAL_FAST_PATH_DPI),
                    ensure_full_rgb: Some(full_loader),
                    ..Default::default()
                },
                new_total,
            ));
        }
    }

    let (rgb, new_total) = render_page_bgrx(
        page,
        clamped_dpi,
        opts.page_number,
        opts.max_page_pixels,
        opts.accumulated_pixels,
        opts.max_total_pixels,
    )?;
    let native_tokens = if opts.extract_native_text {
        extract_native_pdf_tokens(page, rgb.width(), rgb.height())
    } else {
        Vec::new()
    };
    let has_native = !native_tokens.is_empty();
    let width = rgb.width();
    let height = rgb.height();

    Ok((
        PageImage {
            page_number: opts.page_number,
            image_index: 0,
            image: rgb,
            width,
            height,
            source_mode: PageSourceMode::Render,
            native_tokens: has_native.then_some(native_tokens),
            has_native_text: has_native,
            has_raster_scan,
            render_dpi: Some(clamped_dpi),
            ..Default::default()
        },
        new_total,
    ))
}

fn extract_embedded_bitmap(
    doc: &PdfDocument<'_>,
    img_obj: &PdfPageImageObject<'_>,
) -> Result<RgbImage> {
    let bitmap = img_obj
        .get_processed_bitmap(doc)
        .or_else(|_| img_obj.get_raw_bitmap())
        .map_err(|err| PdfToCsvError::Pdf(format!("Failed reading embedded image: {err}")))?;
    bitmap_to_opaque_rgb(&bitmap, false)
}

fn extract_embedded_images(
    doc: &PdfDocument<'_>,
    page: &PdfPage<'_>,
    page_number: usize,
    max_page_pixels: Option<u64>,
    accumulated_pixels: u64,
    max_total_pixels: Option<u64>,
    max_image_dimension: Option<u32>,
) -> Result<(Vec<PageImage>, u64)> {
    let page_area = (f64::from(page.width().value) * f64::from(page.height().value)).max(1.0);
    let mut extracted = Vec::new();
    let mut small_fallback = Vec::new();
    let mut img_idx = 0usize;
    let mut acc_pixels = accumulated_pixels;

    for obj in page.objects().iter() {
        if obj.object_type() != PdfPageObjectType::Image {
            continue;
        }
        let Some(img_obj) = obj.as_image_object() else {
            continue;
        };
        if let (Ok(pw), Ok(ph)) = (img_obj.width(), img_obj.height())
            && pw > 0
            && ph > 0
        {
            acc_pixels = check_pixel_budget(
                pw as u32,
                ph as u32,
                page_number,
                max_page_pixels,
                acc_pixels,
                max_total_pixels,
            )?;
        }

        let Ok(raw_rgb) = extract_embedded_bitmap(doc, img_obj) else {
            continue;
        };
        let Ok(rgb) = downscale_if_oversized(raw_rgb, max_image_dimension) else {
            continue;
        };
        let coverage = obj
            .bounds()
            .map(|r| {
                let area =
                    f64::from(r.width().value.max(0.0)) * f64::from(r.height().value.max(0.0));
                area / page_area
            })
            .unwrap_or(1.0);

        let w = rgb.width();
        let h = rgb.height();
        let item = PageImage::new(page_number, img_idx, rgb, PageSourceMode::Embedded);
        img_idx += 1;

        if w >= MIN_EMBEDDED_IMAGE_PX
            && h >= MIN_EMBEDDED_IMAGE_PX
            && coverage >= MIN_EMBEDDED_PAGE_COVERAGE
        {
            extracted.push(item);
        } else {
            small_fallback.push(item);
        }
    }

    if !extracted.is_empty() {
        return Ok((extracted, acc_pixels));
    }
    if !small_fallback.is_empty() {
        let text_non_empty = page
            .text()
            .map(|tp| !tp.all().trim().is_empty())
            .unwrap_or(false);
        if !text_non_empty {
            return Ok((small_fallback, acc_pixels));
        }
    }
    Ok((Vec::new(), acc_pixels))
}

struct PdfStream {
    doc: Option<PdfDocument<'static>>,
    backup: PdfBackupSource,
    password: Option<String>,
    lang_dir: Option<PathBuf>,
    target_pages: Vec<usize>,
    next_pos: usize,
    preflight_flags: Vec<(bool, bool)>,
    mode: PdfMode,
    dpi: u32,
    fallback_render: bool,
    extract_native_text: bool,
    max_page_pixels: Option<u64>,
    max_total_pixels: Option<u64>,
    max_image_dimension: Option<u32>,
    digital_fast_path: bool,
    lazy_rgb: bool,
    accumulated_pixels: u64,
}

impl PdfStream {
    #[allow(clippy::too_many_arguments)]
    fn open(
        backup: PdfBackupSource,
        config: &ExtractionConfig,
        extract_native_text: bool,
        digital_fast_path: bool,
        lazy_rgb: bool,
        skip_ocr_estimate: bool,
        initial_accumulated_pixels: u64,
        warnings: &mut Vec<String>,
    ) -> Result<(Self, usize, usize)> {
        let guard = bind_pdfium(config.lang_dir.as_deref())?;
        let pdfium = guard.pdfium_static();
        let doc = match &backup {
            PdfBackupSource::Path(p) => pdfium
                .load_pdf_from_file(p.as_path(), config.password.as_deref())
                .map_err(map_pdf_open_error)?,
            PdfBackupSource::Bytes(bytes) => pdfium
                .load_pdf_from_byte_vec(bytes.as_ref().clone(), config.password.as_deref())
                .map_err(map_pdf_open_error)?,
        };

        let total_pages = doc.pages().len() as usize;
        let target_pages = parse_page_ranges(config.pages.as_deref().unwrap_or(""), total_pages)?;
        if let Some(cap) = config.max_pages
            && target_pages.len() > cap
        {
            return Err(PdfToCsvError::InvalidConfig(format!(
                "Selected {} page(s), exceeding max_pages ({cap}).",
                target_pages.len()
            )));
        }
        if target_pages.is_empty()
            && let Some(warn) = empty_selection_warning(config.pages.as_deref(), total_pages)
        {
            warnings.push(warn);
        }

        let mut preflight_flags = Vec::new();
        let mut estimated_ocr_pages = 0usize;
        if !skip_ocr_estimate && !target_pages.is_empty() {
            if !extract_native_text || config.pdf_mode != PdfMode::Render {
                estimated_ocr_pages = target_pages.len();
            } else {
                preflight_flags.reserve(target_pages.len());
                for &page_num in &target_pages {
                    let flags = PdfPageIndex::try_from(page_num - 1)
                        .ok()
                        .and_then(|idx| doc.pages().get(idx).ok())
                        .map_or((false, true), |pg| {
                            (
                                page_has_usable_native_text(&pg),
                                page_has_large_raster_image(&pg),
                            )
                        });
                    if !flags.0 || flags.1 {
                        estimated_ocr_pages += 1;
                    }
                    preflight_flags.push(flags);
                }
            }
        }

        let stream = Self {
            doc: Some(doc),
            backup,
            password: config.password.clone(),
            lang_dir: config.lang_dir.clone(),
            target_pages,
            next_pos: 0,
            preflight_flags,
            mode: config.pdf_mode,
            dpi: config.dpi,
            fallback_render: config.fallback_render,
            extract_native_text,
            max_page_pixels: config.max_page_pixels,
            max_total_pixels: config.max_total_pixels,
            max_image_dimension: config.max_image_dimension,
            digital_fast_path,
            lazy_rgb,
            accumulated_pixels: initial_accumulated_pixels,
        };
        Ok((stream, total_pages, estimated_ocr_pages))
    }

    fn close_under_lock(&mut self) {
        if self.doc.is_some() {
            let _lock = PDFIUM_LOCK.lock();
            self.doc = None;
        }
    }

    fn produce_next(
        &mut self,
        warnings: &mut Vec<String>,
        pending: &mut VecDeque<PageImage>,
    ) -> Result<bool> {
        while self.next_pos < self.target_pages.len() {
            let pos = self.next_pos;
            self.next_pos += 1;
            let page_num = self.target_pages[pos];
            let flags = self.preflight_flags.get(pos).copied();

            let _guard = lock_bound_pdfium()?;
            let doc = self
                .doc
                .as_ref()
                .ok_or_else(|| PdfToCsvError::Pdf("PDF document was already closed".to_owned()))?;
            let page_idx = PdfPageIndex::try_from(page_num - 1).map_err(|_| {
                PdfToCsvError::Pdf(format!("PDF page index out of range: {page_num}"))
            })?;
            let page = doc.pages().get(page_idx).map_err(|err| {
                PdfToCsvError::Pdf(format!("Could not load PDF page {page_num}: {err}"))
            })?;

            match self.mode {
                PdfMode::Render => {
                    let (page_img, new_total) = render_pdf_page(
                        &page,
                        PdfRenderOpts {
                            page_number: page_num,
                            dpi: self.dpi,
                            extract_native_text: self.extract_native_text,
                            max_page_pixels: self.max_page_pixels,
                            accumulated_pixels: self.accumulated_pixels,
                            max_total_pixels: self.max_total_pixels,
                            digital_fast_path: self.digital_fast_path,
                            lazy_rgb: self.lazy_rgb,
                            preflight_flags: flags,
                            backup: &self.backup,
                            password: &self.password,
                            lang_dir: &self.lang_dir,
                        },
                    )?;
                    self.accumulated_pixels = new_total;
                    pending.push_back(page_img);
                    return Ok(true);
                }
                PdfMode::Embedded => {
                    let (embedded, acc) = extract_embedded_images(
                        doc,
                        &page,
                        page_num,
                        self.max_page_pixels,
                        self.accumulated_pixels,
                        self.max_total_pixels,
                        self.max_image_dimension,
                    )?;
                    self.accumulated_pixels = acc;
                    if !embedded.is_empty() {
                        pending.extend(embedded);
                        return Ok(true);
                    }
                    if self.fallback_render {
                        warnings.push(format!(
                            "Page {page_num}: no embedded raster images found; falling back to full-page rendering."
                        ));
                        let (fallback_img, new_total) = render_pdf_page(
                            &page,
                            PdfRenderOpts {
                                page_number: page_num,
                                dpi: self.dpi,
                                extract_native_text: self.extract_native_text,
                                max_page_pixels: self.max_page_pixels,
                                accumulated_pixels: self.accumulated_pixels,
                                max_total_pixels: self.max_total_pixels,
                                digital_fast_path: self.digital_fast_path,
                                lazy_rgb: self.lazy_rgb,
                                preflight_flags: flags,
                                backup: &self.backup,
                                password: &self.password,
                                lang_dir: &self.lang_dir,
                            },
                        )?;
                        self.accumulated_pixels = new_total;
                        pending.push_back(fallback_img);
                        return Ok(true);
                    }
                    warnings.push(format!("Page {page_num}: no embedded raster images found."));
                }
            }
        }
        self.close_under_lock();
        Ok(false)
    }
}

impl Drop for PdfStream {
    fn drop(&mut self) {
        self.close_under_lock();
    }
}

enum RasterUnit {
    Bytes(Vec<u8>),
    Path { path: PathBuf, total_frames: usize },
    RawImage(RgbImage),
}

enum ActiveSubStream {
    None,
    Tiff {
        tiff: Box<TiffStream>,
        label: String,
        global_offset: usize,
        wanted_local_zero: Vec<usize>,
        next_pos: usize,
    },
    Pdf {
        pdf: Box<PdfStream>,
        global_offset: usize,
    },
}

struct CompositeStream {
    units: Vec<(RasterUnit, usize, Vec<usize>)>, // (unit, global_start_1based, wanted_local_1based)
    unit_idx: usize,
    active: ActiveSubStream,
    config: ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
    accumulated_pixels: u64,
    emitted_strips: usize,
    remaining_logical_pages: usize,
}

impl CompositeStream {
    fn strip_budget(&self) -> Option<usize> {
        self.config
            .max_pages
            .map(|cap| cap.saturating_sub(self.emitted_strips + self.remaining_logical_pages))
    }

    fn emit_strips(
        &mut self,
        global_page: usize,
        rgb: RgbImage,
        pending: &mut VecDeque<PageImage>,
    ) -> Result<()> {
        let strips =
            finalize_raster_pages(rgb, self.config.max_image_dimension, self.strip_budget())?;
        self.emitted_strips += strips.len();
        for (strip_idx, strip) in strips.into_iter().enumerate() {
            pending.push_back(PageImage::new(
                global_page,
                strip_idx,
                strip,
                PageSourceMode::Image,
            ));
        }
        Ok(())
    }

    fn produce_next(
        &mut self,
        warnings: &mut Vec<String>,
        pending: &mut VecDeque<PageImage>,
    ) -> Result<bool> {
        loop {
            match &mut self.active {
                ActiveSubStream::Tiff {
                    tiff,
                    label,
                    global_offset,
                    wanted_local_zero,
                    next_pos,
                } => {
                    if *next_pos < wanted_local_zero.len() {
                        let local_idx = wanted_local_zero[*next_pos];
                        *next_pos += 1;
                        self.remaining_logical_pages =
                            self.remaining_logical_pages.saturating_sub(1);
                        let global_page = *global_offset + local_idx;
                        let (rgb, new_total) = tiff.decode_frame(
                            local_idx,
                            global_page,
                            self.config.max_page_pixels,
                            self.accumulated_pixels,
                            self.config.max_total_pixels,
                            label,
                        )?;
                        self.accumulated_pixels = new_total;
                        self.emit_strips(global_page, rgb, pending)?;
                        return Ok(true);
                    }
                    self.active = ActiveSubStream::None;
                }
                ActiveSubStream::Pdf { pdf, global_offset } => {
                    let mut local_pending = VecDeque::new();
                    if pdf.produce_next(warnings, &mut local_pending)? {
                        let global_offset = *global_offset;
                        self.accumulated_pixels = pdf.accumulated_pixels;
                        self.remaining_logical_pages =
                            self.remaining_logical_pages.saturating_sub(1);
                        let added_units = local_pending
                            .iter()
                            .filter(|pg| {
                                pg.source_mode == PageSourceMode::Image || pg.image_index == 0
                            })
                            .count();
                        self.emitted_strips += added_units;
                        if let Some(cap) = self.config.max_pages
                            && self.emitted_strips > cap
                        {
                            return Err(PdfToCsvError::InvalidConfig(format!(
                                "Input sequence exceeds page/strip limit ({cap} max_pages)."
                            )));
                        }
                        for mut pg in local_pending {
                            pg.page_number += global_offset - 1;
                            pending.push_back(pg);
                        }
                        return Ok(true);
                    }
                    self.active = ActiveSubStream::None;
                }
                ActiveSubStream::None => {}
            }

            if self.unit_idx >= self.units.len() {
                return Ok(false);
            }
            let (unit, global_start, wanted_local) = std::mem::replace(
                &mut self.units[self.unit_idx],
                (RasterUnit::Bytes(Vec::new()), 0, Vec::new()),
            );
            self.unit_idx += 1;

            if wanted_local.is_empty() {
                continue;
            }

            match unit {
                RasterUnit::RawImage(rgb) => {
                    self.remaining_logical_pages = self.remaining_logical_pages.saturating_sub(1);
                    self.accumulated_pixels = check_pixel_budget(
                        rgb.width(),
                        rgb.height(),
                        global_start,
                        self.config.max_page_pixels,
                        self.accumulated_pixels,
                        self.config.max_total_pixels,
                    )?;
                    self.emit_strips(global_start, rgb, pending)?;
                    return Ok(true);
                }
                RasterUnit::Bytes(bytes) => {
                    if is_tiff_bytes(&bytes) {
                        let tiff = TiffStream::from_reader(Cursor::new(bytes), "<bytes>")?;
                        self.active = ActiveSubStream::Tiff {
                            tiff: Box::new(tiff),
                            label: "<bytes>".to_owned(),
                            global_offset: global_start,
                            wanted_local_zero: wanted_local.into_iter().map(|p| p - 1).collect(),
                            next_pos: 0,
                        };
                        continue;
                    }
                    self.remaining_logical_pages = self.remaining_logical_pages.saturating_sub(1);
                    let (rgb, new_total) = decode_non_tiff_raster_bytes(
                        &bytes,
                        global_start,
                        self.config.max_page_pixels,
                        self.accumulated_pixels,
                        self.config.max_total_pixels,
                        "<bytes>",
                    )?;
                    self.accumulated_pixels = new_total;
                    self.emit_strips(global_start, rgb, pending)?;
                    return Ok(true);
                }
                RasterUnit::Path { path, total_frames } => {
                    if path_looks_like_pdf(&path)? {
                        let mut sub_cfg = self.config.clone();
                        sub_cfg.pages = Some(
                            wanted_local
                                .iter()
                                .map(usize::to_string)
                                .collect::<Vec<_>>()
                                .join(","),
                        );
                        let (pdf, _, _) = PdfStream::open(
                            PdfBackupSource::Path(path),
                            &sub_cfg,
                            self.extract_native_text,
                            self.digital_fast_path,
                            self.lazy_rgb,
                            true,
                            self.accumulated_pixels,
                            warnings,
                        )?;
                        self.active = ActiveSubStream::Pdf {
                            pdf: Box::new(pdf),
                            global_offset: global_start,
                        };
                        continue;
                    }
                    let head = read_head_bytes(&path)?;
                    if total_frames > 1 || is_tiff_bytes(&head) || is_tiff_extension(&path) {
                        let file = File::open(&path)?;
                        let label = path.display().to_string();
                        let tiff = TiffStream::from_reader(BufReader::new(file), &label)?;
                        self.active = ActiveSubStream::Tiff {
                            tiff: Box::new(tiff),
                            label,
                            global_offset: global_start,
                            wanted_local_zero: wanted_local.into_iter().map(|p| p - 1).collect(),
                            next_pos: 0,
                        };
                        continue;
                    }
                    self.remaining_logical_pages = self.remaining_logical_pages.saturating_sub(1);
                    let (rgb, new_total) = decode_non_tiff_raster_path(
                        &path,
                        global_start,
                        self.config.max_page_pixels,
                        self.accumulated_pixels,
                        self.config.max_total_pixels,
                    )?;
                    self.accumulated_pixels = new_total;
                    self.emit_strips(global_start, rgb, pending)?;
                    return Ok(true);
                }
            }
        }
    }
}

enum StreamInner {
    Empty,
    Pdf(Box<PdfStream>),
    Composite(Box<CompositeStream>),
}

/// Streaming page iterator yielding one [`PageImage`] (or one page's tall strips) at a time.
pub struct OpenedInputPages {
    total_pages: usize,
    selected_count: usize,
    estimated_ocr_pages: usize,
    source_path: PathBuf,
    warnings: Vec<String>,
    pending: VecDeque<PageImage>,
    inner: StreamInner,
    finished: bool,
}

impl std::fmt::Debug for OpenedInputPages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenedInputPages")
            .field("total_pages", &self.total_pages)
            .field("selected_count", &self.selected_count)
            .field("estimated_ocr_pages", &self.estimated_ocr_pages)
            .field("source_path", &self.source_path)
            .field("warnings", &self.warnings)
            .field("finished", &self.finished)
            .finish()
    }
}

impl OpenedInputPages {
    /// Total logical pages present in the opened document or image collection.
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    /// Number of logical pages selected after applying `--pages` filtering.
    pub fn selected_count(&self) -> usize {
        self.selected_count
    }

    /// Estimated number of selected pages that will require OCR.
    pub fn estimated_ocr_pages(&self) -> usize {
        self.estimated_ocr_pages
    }

    /// Canonical display path or virtual label (`memory.pdf`, `image.png`, etc.) for this input.
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Warnings emitted during opening or streaming (e.g., empty selection or embedded fallback).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Drain accumulated warnings out of the stream.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }
}

impl Iterator for OpenedInputPages {
    type Item = Result<PageImage>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(page) = self.pending.pop_front() {
                return Some(Ok(page));
            }
            if self.finished {
                return None;
            }

            let advanced = match &mut self.inner {
                StreamInner::Empty => Ok(false),
                StreamInner::Pdf(pdf) => pdf.produce_next(&mut self.warnings, &mut self.pending),
                StreamInner::Composite(comp) => {
                    comp.produce_next(&mut self.warnings, &mut self.pending)
                }
            };

            match advanced {
                Ok(true) => {}
                Ok(false) => {
                    self.finished = true;
                    return None;
                }
                Err(err) => {
                    self.finished = true;
                    return Some(Err(err));
                }
            }
        }
    }
}

fn build_composite_stream(
    units_with_counts: Vec<(RasterUnit, usize, Option<Vec<bool>>)>,
    source_path: PathBuf,
    config: &ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    let total_pages: usize = units_with_counts.iter().map(|(_, cnt, _)| *cnt).sum();
    let selected = parse_page_ranges(config.pages.as_deref().unwrap_or(""), total_pages)?;
    if let Some(cap) = config.max_pages
        && selected.len() > cap
    {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "Selected {} page(s), exceeding max_pages ({cap}).",
            selected.len()
        )));
    }
    let mut warnings = Vec::new();
    if selected.is_empty()
        && let Some(warn) = empty_selection_warning(config.pages.as_deref(), total_pages)
    {
        warnings.push(warn);
    }

    let selected_set: BTreeSet<usize> = selected.iter().copied().collect();
    let mut units = Vec::with_capacity(units_with_counts.len());
    let mut cursor = 1usize;
    let mut estimated_ocr_pages = 0usize;

    for (unit, count, ocr_flags) in units_with_counts {
        let mut wanted_local = Vec::new();
        for local_p in 1..=count {
            if selected_set.contains(&(cursor + local_p - 1)) {
                wanted_local.push(local_p);
                if let Some(ref flags) = ocr_flags {
                    if *flags.get(local_p - 1).unwrap_or(&true) {
                        estimated_ocr_pages += 1;
                    }
                } else {
                    estimated_ocr_pages += 1;
                }
            }
        }
        units.push((unit, cursor, wanted_local));
        cursor += count;
    }

    let selected_count = selected.len();
    let stream = CompositeStream {
        units,
        unit_idx: 0,
        active: ActiveSubStream::None,
        config: config.clone(),
        extract_native_text,
        digital_fast_path,
        lazy_rgb,
        accumulated_pixels: 0,
        emitted_strips: 0,
        remaining_logical_pages: selected_count,
    };

    Ok(OpenedInputPages {
        total_pages,
        selected_count,
        estimated_ocr_pages,
        source_path,
        warnings,
        pending: VecDeque::new(),
        inner: if selected_count == 0 {
            StreamInner::Empty
        } else {
            StreamInner::Composite(Box::new(stream))
        },
        finished: selected_count == 0,
    })
}

fn inspect_pdf_path_for_sequence(
    path: &Path,
    config: &ExtractionConfig,
    inspect_ocr: bool,
) -> Result<(usize, Option<Vec<bool>>)> {
    let guard = bind_pdfium(config.lang_dir.as_deref())?;
    let doc = guard
        .pdfium()
        .load_pdf_from_file(path, config.password.as_deref())
        .map_err(map_pdf_open_error)?;
    let n = doc.pages().len() as usize;
    let ocr_flags = if inspect_ocr {
        let mut flags = Vec::with_capacity(n);
        for page in doc.pages().iter() {
            flags.push(!is_pdf_page_pure_digital(&page));
        }
        Some(flags)
    } else {
        None
    };
    Ok((n, ocr_flags))
}

type StreamUnitSpec = (RasterUnit, usize, Option<Vec<bool>>);

fn open_pdf_opened_pages(
    backup: PdfBackupSource,
    source_path: PathBuf,
    config: &ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    let mut warnings = Vec::new();
    let (pdf, total_pages, estimated_ocr_pages) = PdfStream::open(
        backup,
        config,
        extract_native_text,
        digital_fast_path,
        lazy_rgb,
        false,
        0,
        &mut warnings,
    )?;
    let selected_count = pdf.target_pages.len();
    Ok(OpenedInputPages {
        total_pages,
        selected_count,
        estimated_ocr_pages,
        source_path,
        warnings,
        pending: VecDeque::new(),
        inner: if selected_count == 0 {
            StreamInner::Empty
        } else {
            StreamInner::Pdf(Box::new(pdf))
        },
        finished: selected_count == 0,
    })
}

fn collect_directory_units(dir: &Path) -> Result<Vec<StreamUnitSpec>> {
    let img_files = list_images_in_dir(dir)?;
    if img_files.is_empty() {
        return Err(PdfToCsvError::InvalidConfig(format!(
            "No supported image files ({}) found in directory: {}",
            SUPPORTED_IMAGE_EXTENSIONS.join(", "),
            dir.display()
        )));
    }
    let mut items = Vec::with_capacity(img_files.len());
    for img_path in img_files {
        let frames = count_image_frames_at_path(&img_path)?;
        items.push((
            RasterUnit::Path {
                path: img_path,
                total_frames: frames,
            },
            frames,
            None,
        ));
    }
    Ok(items)
}

fn open_directory_source(dir: &Path, config: &ExtractionConfig) -> Result<OpenedInputPages> {
    let items = collect_directory_units(dir)?;
    build_composite_stream(items, dir.to_path_buf(), config, false, false, false)
}

fn open_bytes_source(
    data: &[u8],
    filename_hint: Option<String>,
    config: &ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    let label = filename_hint
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(if is_pdf_bytes(data) {
                "memory.pdf"
            } else {
                "memory_image.png"
            })
        });
    let hinted_pdf = filename_hint
        .as_deref()
        .is_some_and(|n| n.to_ascii_lowercase().ends_with(".pdf"));
    if is_pdf_bytes(data) || (hinted_pdf && !looks_like_image_bytes(data)) {
        return open_pdf_opened_pages(
            PdfBackupSource::Bytes(Arc::new(data.to_vec())),
            label,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        );
    }
    if is_tiff_bytes(data) {
        let tiff = TiffStream::from_reader(Cursor::new(data.to_vec()), "<bytes>")?;
        return build_composite_stream(
            vec![(RasterUnit::Bytes(data.to_vec()), tiff.total_frames, None)],
            label,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        );
    }
    if data.is_empty() {
        return Err(PdfToCsvError::Image(
            "Unsupported or unreadable image input: <bytes> (empty input)".to_owned(),
        ));
    }
    // Validate raster header before yielding so unsupported bytes fail eagerly on open.
    let reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|err| PdfToCsvError::Image(format!("Unreadable image <bytes>: {err}")))?;
    let decoder = reader.into_decoder().map_err(|err| {
        PdfToCsvError::Image(format!(
            "Unsupported or unreadable image input: <bytes> ({err})"
        ))
    })?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 {
        return Err(PdfToCsvError::Image(
            "Invalid zero image dimensions in <bytes>".to_owned(),
        ));
    }
    build_composite_stream(
        vec![(RasterUnit::Bytes(data.to_vec()), 1usize, None)],
        label,
        config,
        extract_native_text,
        digital_fast_path,
        lazy_rgb,
    )
}

fn open_path_source(
    path: PathBuf,
    config: &ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    if !path.exists() {
        return Err(PdfToCsvError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Input path not found: {}", path.display()),
        )));
    }
    if path.is_dir() {
        return open_directory_source(&path, config);
    }
    if path_looks_like_pdf(&path)? {
        return open_pdf_opened_pages(
            PdfBackupSource::Path(path.clone()),
            path,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        );
    }
    let frames = count_image_frames_at_path(&path)?;
    build_composite_stream(
        vec![(
            RasterUnit::Path {
                path: path.clone(),
                total_frames: frames,
            },
            frames,
            None,
        )],
        path,
        config,
        extract_native_text,
        digital_fast_path,
        lazy_rgb,
    )
}

fn open_paths_source(
    paths: Vec<PathBuf>,
    config: &ExtractionConfig,
    extract_native_text: bool,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    if paths.is_empty() {
        return Err(PdfToCsvError::InvalidConfig(
            "Input sequence cannot be empty.".to_owned(),
        ));
    }
    let first_label = paths[0].clone();
    let inspect_ocr = extract_native_text && config.pdf_mode == PdfMode::Render;
    let mut items = Vec::new();

    for path in paths {
        if !path.exists() {
            return Err(PdfToCsvError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Input path not found: {}", path.display()),
            )));
        }
        if path.is_dir() {
            items.extend(collect_directory_units(&path)?);
        } else if path_looks_like_pdf(&path)? {
            let (count, ocr_flags) = inspect_pdf_path_for_sequence(&path, config, inspect_ocr)?;
            items.push((
                RasterUnit::Path {
                    path,
                    total_frames: count,
                },
                count,
                ocr_flags,
            ));
        } else {
            let frames = count_image_frames_at_path(&path)?;
            items.push((
                RasterUnit::Path {
                    path,
                    total_frames: frames,
                },
                frames,
                None,
            ));
        }
    }

    build_composite_stream(
        items,
        first_label,
        config,
        extract_native_text,
        digital_fast_path,
        lazy_rgb,
    )
}

/// Open any supported PDF, raster image, directory, or sequence input for bounded-RAM streaming.
pub fn open_input_pages<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
) -> Result<OpenedInputPages> {
    open_input_pages_with_fast_path(source, config, false)
}

/// Variant of [`open_input_pages`] allowing callers to opt into the 200-DPI grayscale fast path.
pub fn open_input_pages_with_fast_path<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    digital_fast_path: bool,
) -> Result<OpenedInputPages> {
    open_input_pages_for_pipeline(source, config, digital_fast_path, false)
}

pub(crate) fn open_input_pages_for_pipeline<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
    digital_fast_path: bool,
    lazy_rgb: bool,
) -> Result<OpenedInputPages> {
    config.validate()?;
    let extract_native_text = config.text_source != TextSourceMode::Ocr;

    match source {
        InputSource::Images(images) => {
            if images.is_empty() {
                return Err(PdfToCsvError::InvalidConfig(
                    "Input image list cannot be empty.".to_owned(),
                ));
            }
            let units = images
                .into_iter()
                .map(|img| (RasterUnit::RawImage(img), 1usize, None))
                .collect();
            build_composite_stream(
                units,
                PathBuf::from("image.png"),
                config,
                extract_native_text,
                digital_fast_path,
                lazy_rgb,
            )
        }
        InputSource::Bytes {
            data,
            filename_hint,
        } => open_bytes_source(
            data,
            filename_hint,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        ),
        InputSource::Path(path) => open_path_source(
            path,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        ),
        InputSource::Paths(paths) => open_paths_source(
            paths,
            config,
            extract_native_text,
            digital_fast_path,
            lazy_rgb,
        ),
    }
}

/// Eagerly collect all selected [`PageImage`] items together with the logical `total_pages` count.
pub fn load_input_pages<'a>(
    source: InputSource<'a>,
    config: &ExtractionConfig,
) -> Result<(Vec<PageImage>, usize)> {
    let opened = open_input_pages(source, config)?;
    let total_pages = opened.total_pages();
    let pages = opened.collect::<Result<Vec<_>>>()?;
    Ok((pages, total_pages))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_pdfium_offline_mode_rejects_uncached_dir() {
        let empty = tempfile::tempdir().unwrap();
        let err = match bind_pdfium_with_offline(Some(empty.path()), Some(true)) {
            Ok(_) => panic!("expected OfflineBlocked error"),
            Err(err) => err,
        };
        assert!(matches!(err, PdfToCsvError::OfflineBlocked(_)));
    }

    #[test]
    fn combining_mark_lookup_covers_common_diacritics_and_ascii() {
        assert!(!is_unicode_combining_mark('A'));
        assert!(!is_unicode_combining_mark(' '));
        assert!(is_unicode_combining_mark('\u{0301}')); // combining acute
        assert!(is_unicode_combining_mark('\u{05B8}')); // Hebrew qamats
        assert!(is_unicode_combining_mark('\u{064E}')); // Arabic fatha
        assert!(is_unicode_combining_mark('\u{3099}')); // Kana voiced mark
    }

    fn build_planar_rgb16_tiff_2x2(r: &[u16; 4], g: &[u16; 4], b: &[u16; 4]) -> Vec<u8> {
        let mut out = Vec::with_capacity(188);
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&10u16.to_le_bytes());
        let mut push_entry = |tag: u16, ty: u16, count: u32, val_or_off: u32| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&val_or_off.to_le_bytes());
        };
        push_entry(256, 4, 1, 2); // ImageWidth
        push_entry(257, 4, 1, 2); // ImageLength
        push_entry(258, 3, 3, 134); // BitsPerSample
        push_entry(259, 3, 1, 1); // Compression = None
        push_entry(262, 3, 1, 2); // PhotometricInterpretation = RGB
        push_entry(273, 4, 3, 140); // StripOffsets
        push_entry(277, 3, 1, 3); // SamplesPerPixel
        push_entry(278, 4, 1, 2); // RowsPerStrip
        push_entry(279, 4, 3, 152); // StripByteCounts
        push_entry(284, 3, 1, 2); // PlanarConfiguration = Planar
        out.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(out.len(), 134);
        for bps in [16u16, 16, 16] {
            out.extend_from_slice(&bps.to_le_bytes());
        }
        for off in [164u32, 172, 180] {
            out.extend_from_slice(&off.to_le_bytes());
        }
        for cnt in [8u32, 8, 8] {
            out.extend_from_slice(&cnt.to_le_bytes());
        }
        assert_eq!(out.len(), 164);
        for plane in [r, g, b] {
            for &word in plane {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn split_tall_rgb_image_handles_max_dim_below_1600() {
        for max_dim in [1024u32, 600, 400, 200] {
            let img = RgbImage::from_pixel(500, 3200, image::Rgb([255, 255, 255]));
            let strips = split_tall_rgb_image(img, max_dim, None)
                .expect("splitting tall image below 1600 max_dim must not fail");
            assert!(strips.len() >= 2);
            for strip in strips {
                assert!(strip.width() <= max_dim);
                assert!(strip.height() <= max_dim);
                assert!(strip.width() > 0 && strip.height() > 0);
            }
        }
    }

    #[test]
    fn tiff_buffer_to_rgb_rejects_single_plane_truncated_planar_rgb16() {
        // Trigger tiff::Decoder's single-plane fallback (total_bytes=24 > decoding_buffer_size=16)
        // so layout reports planes=3 while U16 buffer contains only plane 0 (4 words).
        let tiff_bytes = build_planar_rgb16_tiff_2x2(
            &[0x1200, 0x3400, 0x5600, 0x7800],
            &[0x9A00, 0xBC00, 0xDE00, 0xF000],
            &[0x1100, 0x2200, 0x3300, 0x4400],
        );
        let mut limits = TiffLimits::default();
        limits.decoding_buffer_size = 16;
        let reader = Box::new(Cursor::new(tiff_bytes)) as Box<dyn ReadSeek + Send>;
        let mut decoder = TiffDecoder::new(reader).unwrap().with_limits(limits);
        let (width, height) = decoder.dimensions().unwrap();
        let color_type = decoder.colortype().unwrap();
        let mut buffer = TiffDecodingResult::U8(Vec::new());
        let layout = decoder.read_image_to_buffer(&mut buffer).unwrap();

        let err = tiff_buffer_to_rgb(
            width,
            height,
            color_type,
            layout,
            &buffer,
            &mut decoder,
            "truncated-planar-rgb16",
        )
        .expect_err("truncated planar RGB16 buffer must return Image error without panicking");
        assert!(matches!(err, PdfToCsvError::Image(_)), "got {err:?}");
    }

    #[test]
    fn interleave_3_u16_validates_alignment_stride_and_length() {
        let valid_words = vec![
            0x1100, 0x2200, 0x3300, 0x4400, // R
            0x5500, 0x6600, 0x7700, 0x8800, // G
            0x9900, 0xAA00, 0xBB00, 0xCC00, // B
        ];
        let img = interleave_3_u16(2, 2, &valid_words, 8, "valid").unwrap();
        assert_eq!(*img.get_pixel(0, 0), image::Rgb([0x11, 0x55, 0x99]));
        assert_eq!(*img.get_pixel(1, 1), image::Rgb([0x44, 0x88, 0xCC]));

        // Odd byte stride must be rejected.
        assert!(matches!(
            interleave_3_u16(2, 2, &valid_words, 9, "odd-stride"),
            Err(PdfToCsvError::Image(_))
        ));
        // Word stride smaller than px_count must be rejected.
        assert!(matches!(
            interleave_3_u16(2, 2, &valid_words, 6, "short-stride"),
            Err(PdfToCsvError::Image(_))
        ));
        // Truncated third plane must be rejected.
        assert!(matches!(
            interleave_3_u16(2, 2, &valid_words[..11], 8, "short-buf"),
            Err(PdfToCsvError::Image(_))
        ));
    }

    #[test]
    fn cmap_counts_threshold_boundaries() {
        // 1. 10 unmapped cp==0 with 9 clean chars -> 10/19 = 52.6% > 15% -> reject.
        assert!(!is_usable_cmap_counts(9, 0, 10));
        // 2. 5 control chars with 10 clean chars -> 5/15 = 33.3% > 15% -> reject.
        assert!(!is_usable_cmap_counts(10, 0, 5));
        // 3. unmapped == 2 (>15% of chars, but <3) stays usable.
        assert!(is_usable_cmap_counts(3, 0, 2));
        // 4. unmapped == 3 (3/23 = 13.0% <= 15%) stays usable.
        assert!(is_usable_cmap_counts(20, 0, 3));
        // 5. Combined garbled (2) + unmapped (3) = 5/25 = 20% > 15% -> reject.
        assert!(!is_usable_cmap_counts(22, 2, 3));
        // 6. Standard whitespace (\t, \n, \r, \f) is never classified as unmapped; cp==0 and 1..8 are.
        assert!(is_unmapped_cmap_cp(0));
        assert!(is_unmapped_cmap_cp(1));
        assert!(is_unmapped_cmap_cp(8));
        assert!(is_unmapped_cmap_cp(0x11_0000));
        assert!(!is_unmapped_cmap_cp(9));
        assert!(!is_unmapped_cmap_cp(10));
        assert!(!is_unmapped_cmap_cp(12));
        assert!(!is_unmapped_cmap_cp(13));
        assert!(!is_unmapped_cmap_cp(b'A' as u32));
        // 7. < 3 non-whitespace chars always rejected.
        assert!(!is_usable_cmap_counts(2, 0, 0));
    }

    #[test]
    fn native_pdf_ligatures_preserve_whole_words_ltr_and_rtl() {
        let mk_decoded = |text: &str, boxes: &[(usize, [f64; 4])]| -> Vec<DecodedPdfChar> {
            let map: std::collections::HashMap<usize, [f64; 4]> = boxes.iter().copied().collect();
            text.chars()
                .enumerate()
                .map(|(idx, ch)| DecodedPdfChar {
                    ch,
                    bounds: map.get(&idx).copied(),
                })
                .collect()
        };

        // 1. LTR mid-word `ffi` ("office") and start-of-word `fi` ("file") with wide ligature boxes.
        let ltr = mk_decoded(
            "office file",
            &[
                (0, [200.0, 100.0, 216.0, 116.0]),
                (1, [216.0, 100.0, 242.0, 116.0]),
                (2, [216.0, 100.0, 242.0, 116.0]),
                (3, [216.0, 100.0, 242.0, 116.0]),
                (4, [242.0, 100.0, 256.0, 116.0]),
                (5, [256.0, 100.0, 272.0, 116.0]),
                (7, [300.0, 100.0, 323.0, 116.0]),
                (8, [300.0, 100.0, 323.0, 116.0]),
                (9, [323.0, 100.0, 333.0, 116.0]),
                (10, [333.0, 100.0, 345.0, 116.0]),
            ],
        );
        let ltr_toks = assemble_native_pdf_tokens(&ltr, 600, 600, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
        let ltr_got: Vec<(&str, f32, f32)> = ltr_toks
            .iter()
            .map(|t| (t.text.as_str(), t.x1, t.x2))
            .collect();
        assert_eq!(
            ltr_got,
            vec![("office", 200.0, 272.0), ("file", 300.0, 345.0)]
        );

        // 2. RTL mid-word ("سلام") and start-of-word ("لازم") Arabic `لا` ligature.
        let rtl = mk_decoded(
            "سلام لازم",
            &[
                (0, [318.0, 100.0, 339.0, 116.0]),
                (1, [292.0, 100.0, 318.0, 116.0]),
                (2, [292.0, 100.0, 318.0, 116.0]),
                (3, [272.0, 100.0, 292.0, 116.0]),
                (5, [210.0, 100.0, 236.0, 116.0]),
                (6, [210.0, 100.0, 236.0, 116.0]),
                (7, [192.0, 100.0, 210.0, 116.0]),
                (8, [172.0, 100.0, 192.0, 116.0]),
            ],
        );
        let rtl_toks = assemble_native_pdf_tokens(&rtl, 600, 600, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
        let rtl_got: Vec<(&str, f32, f32)> = rtl_toks
            .iter()
            .map(|t| (t.text.as_str(), t.x1, t.x2))
            .collect();
        assert_eq!(rtl_got, vec![("سلام", 272.0, 339.0), ("لازم", 172.0, 236.0)]);
    }

    #[test]
    fn raster_image_with_pdf_marker_in_metadata_not_misclassified() {
        let mut png_bytes = Vec::new();
        {
            let img = RgbImage::from_pixel(120, 80, image::Rgb([245, 245, 245]));
            let mut cur = Cursor::new(&mut png_bytes);
            DynamicImage::ImageRgb8(img)
                .write_to(&mut cur, image::ImageFormat::Png)
                .unwrap();
        }
        // Inject a valid PNG tEXt chunk containing `%PDF-1.7` right after IHDR (inside first 1 KiB).
        let text_data = b"Comment\0Exported from %PDF-1.7 report";
        let mut crc_input = Vec::with_capacity(4 + text_data.len());
        crc_input.extend_from_slice(b"tEXt");
        crc_input.extend_from_slice(text_data);
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in &crc_input {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        crc ^= 0xFFFF_FFFF;
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(text_data.len() as u32).to_be_bytes());
        chunk.extend_from_slice(&crc_input);
        chunk.extend_from_slice(&crc.to_be_bytes());
        // PNG signature (8) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25) = offset 33.
        let mut png_with_pdf_comment = Vec::with_capacity(png_bytes.len() + chunk.len());
        png_with_pdf_comment.extend_from_slice(&png_bytes[..33]);
        png_with_pdf_comment.extend_from_slice(&chunk);
        png_with_pdf_comment.extend_from_slice(&png_bytes[33..]);

        assert!(
            png_with_pdf_comment[..png_with_pdf_comment.len().min(1024)]
                .windows(5)
                .any(|w| w == b"%PDF-")
        );
        assert!(!is_pdf_bytes(&png_with_pdf_comment));
        assert!(is_pdf_bytes(b" \r\n%PDF-1.4\n..."));

        let tmp = tempfile::tempdir().unwrap();
        let png_path = tmp.path().join("from_pdf.png");
        fs::write(&png_path, &png_with_pdf_comment).unwrap();
        assert!(!path_looks_like_pdf(&png_path).unwrap());

        let cfg = ExtractionConfig::default();
        for src in [
            InputSource::Path(png_path.clone()),
            InputSource::Bytes {
                data: &png_with_pdf_comment,
                filename_hint: None,
            },
            InputSource::Paths(vec![png_path]),
        ] {
            let (loaded, total) = load_input_pages(src, &cfg).unwrap();
            assert_eq!(total, 1);
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[0].source_mode, PageSourceMode::Image);
            assert_eq!((loaded[0].width, loaded[0].height), (120, 80));
        }
    }

    #[test]
    fn split_tall_rgb_image_tight_cap_fits_in_two_strips_and_zero_cap_rejected() {
        let mut tight = RgbImage::from_pixel(1000, 3900, image::Rgb([255, 255, 255]));
        for y_row in (1850..2050).step_by(6) {
            for gx in (50..950).step_by(12) {
                for dy in 0..4 {
                    for dx in 0..6 {
                        tight.put_pixel(gx + dx, y_row + dy, image::Rgb([20, 20, 20]));
                    }
                }
            }
        }
        let strips = split_tall_rgb_image(tight.clone(), 2000, Some(2))
            .expect("1000x3900 image should fit in max_strips=2 under max_dim=2000");
        assert_eq!(strips.len(), 2);
        assert!(strips.iter().all(|s| s.height() <= 2000));
        assert_eq!(strips.iter().map(RgbImage::height).sum::<u32>(), 3900);

        let zero_err = split_tall_rgb_image(tight, 2000, Some(0)).unwrap_err();
        assert!(matches!(zero_err, PdfToCsvError::InvalidConfig(_)));
    }
}
