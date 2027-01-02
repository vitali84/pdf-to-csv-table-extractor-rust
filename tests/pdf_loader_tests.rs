use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::thread;

use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use pdf_table_extractor::download::is_offline_mode;
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::models::{
    ExtractionConfig, PageImage, PageSourceMode, PdfMode, TextSourceMode,
};
use pdf_table_extractor::pdf_loader::{
    InputSource, OpenedInputPages, PdfPreflightInfo, PdfiumGuard, SUPPORTED_IMAGE_EXTENSIONS,
    bind_pdfium, extract_native_pdf_tokens, inspect_pdf_preflight, is_image_file,
    is_pdf_page_pure_digital, list_images_in_dir, load_input_pages, open_input_pages,
    open_input_pages_with_fast_path, parse_page_ranges, pdfium_render,
};
use pdf_table_extractor::runtime::{RuntimeKind, get_runtime_status};

fn pdfium_ready() -> bool {
    !is_offline_mode()
        || get_runtime_status(None)
            .into_iter()
            .any(|s| s.kind == RuntimeKind::Pdfium && s.installed)
}
use pdfium_render::prelude::{
    PdfBitmapFormat, PdfPageImageObject, PdfPageIndex, PdfPageObjectsCommon, PdfPageRenderRotation,
    PdfPoints,
};
use tiff::encoder::TiffEncoder;
use tiff::encoder::colortype::{Gray8 as TiffGray8, RGB8 as TiffRgb8};
use tiff::tags::Tag;

fn sample_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(name)
}

fn encode_png_rgb(img: &RgbImage) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut out, ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn encode_png_rgba(img: &RgbaImage) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.clone())
        .write_to(&mut out, ImageFormat::Png)
        .unwrap();
    out.into_inner()
}

fn encode_jpeg_rgb(img: &RgbImage) -> Vec<u8> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut out, ImageFormat::Jpeg)
        .unwrap();
    out.into_inner()
}

fn inject_exif_orientation_6(jpeg_bytes: &[u8]) -> Vec<u8> {
    assert!(jpeg_bytes.starts_with(&[0xFF, 0xD8]));
    let app1: [u8; 36] = [
        0xFF, 0xE1, 0x00, 0x22, // APP1, length 34 (2 len + 6 Exif\0\0 + 26 TIFF)
        b'E', b'x', b'i', b'f', 0x00, 0x00, // Exif header
        b'I', b'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, // Little-endian TIFF header
        0x01, 0x00, // 1 IFD0 entry
        0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00,
        0x00, // Orientation=6
        0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
    ];
    let mut out = Vec::with_capacity(jpeg_bytes.len() + app1.len());
    out.extend_from_slice(&jpeg_bytes[..2]);
    out.extend_from_slice(&app1);
    out.extend_from_slice(&jpeg_bytes[2..]);
    out
}

fn encode_multiframe_tiff(frames: &[(&RgbImage, Option<u16>)]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    let mut encoder = TiffEncoder::new(&mut buf).unwrap();
    for (img, orient) in frames {
        let mut img_enc = encoder
            .new_image::<TiffRgb8>(img.width(), img.height())
            .unwrap();
        if let Some(tag_val) = orient {
            img_enc
                .encoder()
                .write_tag(Tag::Orientation, *tag_val)
                .unwrap();
        }
        img_enc.write_data(img.as_raw()).unwrap();
    }
    buf.into_inner()
}

fn build_stamped_scanned_pdf(guard: &PdfiumGuard, raster: &RgbImage, stamp: &str) -> Vec<u8> {
    let mut doc = guard.pdfium().create_new_pdf().unwrap();
    let mut page = doc
        .pages_mut()
        .create_page_at_end(pdfium_render::prelude::PdfPagePaperSize::a4())
        .unwrap();
    let dyn_img = DynamicImage::ImageRgb8(raster.clone());
    let mut img_obj = PdfPageImageObject::new(&doc, &dyn_img).unwrap();
    let pw = page.width().value;
    let ph = page.height().value;
    img_obj.scale(pw, ph).unwrap();
    page.objects_mut().add_image_object(img_obj).unwrap();

    let font = doc.fonts_mut().helvetica();
    let mut text_obj =
        pdfium_render::prelude::PdfPageTextObject::new(&doc, stamp, font, PdfPoints::new(11.0))
            .unwrap();
    text_obj
        .translate(PdfPoints::new(36.0), PdfPoints::new(24.0))
        .unwrap();
    page.objects_mut().add_text_object(text_obj).unwrap();
    drop(page);
    doc.save_to_bytes().unwrap()
}

fn build_font_tounicode_pdf(
    font_objs: &[Vec<u8>],
    content_obj_num: usize,
    cmap_obj_num: usize,
    cmap: &str,
    content: &str,
) -> Vec<u8> {
    let mut objs = vec![
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".to_vec(),
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n".to_vec(),
        format!(
            "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents {content_obj_num} 0 R >> endobj\n"
        )
        .into_bytes(),
    ];
    objs.extend(font_objs.iter().cloned());
    objs.push(
        format!(
            "{content_obj_num} 0 obj << /Length {} >> stream\n{}\nendstream endobj\n",
            content.len(),
            content
        )
        .into_bytes(),
    );
    objs.push(
        format!(
            "{cmap_obj_num} 0 obj << /Length {} >> stream\n{}\nendstream endobj\n",
            cmap.len(),
            cmap
        )
        .into_bytes(),
    );
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::with_capacity(objs.len());
    for obj in &objs {
        offsets.push(pdf.len());
        pdf.extend_from_slice(obj);
    }
    let xref_pos = pdf.len();
    writeln!(pdf, "xref\n0 {}", objs.len() + 1).unwrap();
    writeln!(pdf, "0000000000 65535 f ").unwrap();
    for off in offsets {
        writeln!(pdf, "{off:010} 00000 n ").unwrap();
    }
    writeln!(
        pdf,
        "trailer << /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF",
        objs.len() + 1
    )
    .unwrap();
    pdf
}

/// Build a valid 1-page PDF using a Type0 Identity-H /ToUnicode CMap that maps glyph codes
/// `<0001>`, `<0002>`, `<0003>`, `<0004>`, `<0005>` to U+FFFD / U+E001 / U+E002 / 'h' / 'i'.
fn build_garbled_tounicode_pdf() -> Vec<u8> {
    let cmap = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
        "/CMapName /Adobe-Identity-UCS def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n",
        "5 beginbfchar\n",
        "<0001> <FFFD>\n",
        "<0002> <E001>\n",
        "<0003> <E002>\n",
        "<0004> <0068>\n",
        "<0005> <0069>\n",
        "endbfchar\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    );
    let content = "BT /F1 14 Tf 72 700 Td <00010002000300040005> Tj ET";
    let font_objs = [
        b"4 0 obj << /Type /Font /Subtype /Type0 /BaseFont /Helvetica /Encoding /Identity-H /DescendantFonts [5 0 R] /ToUnicode 7 0 R >> endobj\n".to_vec(),
        b"5 0 obj << /Type /Font /Subtype /CIDFontType2 /BaseFont /Helvetica /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 600 >> endobj\n".to_vec(),
    ];
    build_font_tounicode_pdf(&font_objs, 6, 7, cmap, content)
}

fn encrypted_pdf_bytes() -> &'static [u8] {
    b"%PDF-1.4\n\
1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
3 0 obj\n<< /Filter /Standard /V 1 /R 2 /O (12345678901234567890123456789012) /U (12345678901234567890123456789012) /P -4 >>\nendobj\n\
xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000107 00000 n \n\
trailer\n<< /Size 4 /Root 1 0 R /Encrypt 3 0 R /ID [(abc)(abc)] >>\nstartxref\n245\n%%EOF\n"
}

#[test]
fn parse_page_ranges_valid_and_error_cases() {
    assert_eq!(parse_page_ranges("", 5).unwrap(), vec![1, 2, 3, 4, 5]);
    assert_eq!(parse_page_ranges("   ", 5).unwrap(), vec![1, 2, 3, 4, 5]);
    assert_eq!(parse_page_ranges("", 0).unwrap(), Vec::<usize>::new());
    assert_eq!(parse_page_ranges("1,3-5", 10).unwrap(), vec![1, 3, 4, 5]);
    assert_eq!(parse_page_ranges("2,4-5,1", 5).unwrap(), vec![1, 2, 4, 5]);
    assert_eq!(parse_page_ranges("-2,4-", 5).unwrap(), vec![1, 2, 4, 5]);
    assert_eq!(parse_page_ranges("-3", 5).unwrap(), vec![1, 2, 3]);
    assert_eq!(parse_page_ranges("2-", 5).unwrap(), vec![2, 3, 4, 5]);
    assert_eq!(parse_page_ranges("1-99", 3).unwrap(), vec![1, 2, 3]);
    assert_eq!(parse_page_ranges("5-", 3).unwrap(), Vec::<usize>::new());
    assert_eq!(parse_page_ranges("1,5-", 3).unwrap(), vec![1]);

    for bad in ["0", "0-3", "-0", "3-1", "-", "abc", "1-abc", "1-2-3"] {
        let err = parse_page_ranges(bad, 5).unwrap_err();
        assert!(
            matches!(err, PdfToCsvError::InvalidConfig(_)),
            "expected InvalidConfig for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn supported_extensions_and_natural_folder_sorting() {
    assert_eq!(
        SUPPORTED_IMAGE_EXTENSIONS,
        &["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp"]
    );
    assert!(is_image_file(Path::new("scan.PNG")));
    assert!(is_image_file(Path::new("scan.tiff")));
    assert!(is_image_file(Path::new("scan.webp")));
    assert!(is_image_file(Path::new("scan.bmp")));
    assert!(!is_image_file(Path::new("doc.pdf")));
    assert!(!is_image_file(Path::new("notes.txt")));

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("scans");
    fs::create_dir(&dir).unwrap();
    for (num, w) in [(10, 500), (2, 400), (1, 300)] {
        let img = RgbImage::from_pixel(w, 200, Rgb([255, 255, 255]));
        img.save(dir.join(format!("page_{num}.png"))).unwrap();
    }
    fs::write(dir.join("notes.txt"), b"ignore me").unwrap();

    let listed = list_images_in_dir(&dir).unwrap();
    let names: Vec<String> = listed
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["page_1.png", "page_2.png", "page_10.png"]);

    let err = list_images_in_dir(&dir.join("notes.txt")).unwrap_err();
    assert!(matches!(
        err,
        PdfToCsvError::Io(_) | PdfToCsvError::InvalidConfig(_)
    ));

    let cfg = ExtractionConfig::default();
    let (pages, total) = load_input_pages(InputSource::Path(dir.clone()), &cfg).unwrap();
    assert_eq!(total, 3);
    assert_eq!(
        pages
            .iter()
            .map(|p| (p.page_number, p.width, p.source_mode))
            .collect::<Vec<_>>(),
        vec![
            (1, 300, PageSourceMode::Image),
            (2, 400, PageSourceMode::Image),
            (3, 500, PageSourceMode::Image),
        ]
    );

    let sliced_cfg = ExtractionConfig {
        pages: Some("1,3".to_owned()),
        ..Default::default()
    };
    let (sliced, sliced_total) = load_input_pages(InputSource::Path(dir), &sliced_cfg).unwrap();
    assert_eq!(sliced_total, 3);
    assert_eq!(
        sliced
            .iter()
            .map(|p| (p.page_number, p.width))
            .collect::<Vec<_>>(),
        vec![(1, 300), (3, 500)]
    );
}

#[test]
fn image_inputs_exif_alpha_and_multiframe_tiff() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ExtractionConfig::default();

    // 1. In-memory Images
    let im1 = RgbImage::from_pixel(300, 200, Rgb([255, 255, 255]));
    let im2 = RgbImage::from_pixel(400, 250, Rgb([240, 240, 240]));
    let (pages_vec, total_vec) =
        load_input_pages(InputSource::Images(vec![im1.clone(), im2.clone()]), &cfg).unwrap();
    assert_eq!(total_vec, 2);
    assert_eq!(pages_vec.len(), 2);
    assert_eq!(pages_vec[0].source_mode, PageSourceMode::Image);
    assert_eq!((pages_vec[0].width, pages_vec[0].height), (300, 200));

    // 2. Raw PNG bytes
    let png_bytes = encode_png_rgb(&im1);
    let (pages_b, total_b) = load_input_pages(
        InputSource::Bytes {
            data: &png_bytes,
            filename_hint: Some("scan.png".to_owned()),
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(total_b, 1);
    assert_eq!((pages_b[0].width, pages_b[0].height), (300, 200));

    // 3. RGBA PNG transparent pixels composite onto white
    let mut rgba = RgbaImage::from_pixel(80, 80, Rgba([0, 0, 0, 0]));
    rgba.put_pixel(40, 40, Rgba([10, 20, 30, 255]));
    let rgba_bytes = encode_png_rgba(&rgba);
    let (rgba_pages, _) = load_input_pages(
        InputSource::Bytes {
            data: &rgba_bytes,
            filename_hint: None,
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(*rgba_pages[0].image.get_pixel(0, 0), Rgb([255, 255, 255]));
    assert_eq!(*rgba_pages[0].image.get_pixel(40, 40), Rgb([10, 20, 30]));

    // 4. EXIF Orientation=6 JPEG transposes 400x200 -> 200x400
    let jpg_base = encode_jpeg_rgb(&RgbImage::from_pixel(400, 200, Rgb([250, 250, 250])));
    let jpg_exif = inject_exif_orientation_6(&jpg_base);
    let jpg_path = tmp.path().join("rotated.jpg");
    fs::write(&jpg_path, &jpg_exif).unwrap();
    let (jpg_pages, _) = load_input_pages(InputSource::Path(jpg_path), &cfg).unwrap();
    assert_eq!((jpg_pages[0].width, jpg_pages[0].height), (200, 400));

    // 5. Multi-frame TIFF with per-IFD Orientation and `--pages` slice
    let tiff_bytes = encode_multiframe_tiff(&[(&im1, None), (&im2, Some(6))]);
    let tiff_path = tmp.path().join("multi.tiff");
    fs::write(&tiff_path, &tiff_bytes).unwrap();
    let (tiff_pages, tiff_total) =
        load_input_pages(InputSource::Path(tiff_path.clone()), &cfg).unwrap();
    assert_eq!(tiff_total, 2);
    assert_eq!(
        tiff_pages
            .iter()
            .map(|p| (p.page_number, p.width, p.height))
            .collect::<Vec<_>>(),
        vec![(1, 300, 200), (2, 250, 400)]
    );

    let tiff_slice = ExtractionConfig {
        pages: Some("2".to_owned()),
        ..Default::default()
    };
    let (tiff_p2, tiff_p2_total) = load_input_pages(
        InputSource::Bytes {
            data: &tiff_bytes,
            filename_hint: Some("multi.tiff".to_owned()),
        },
        &tiff_slice,
    )
    .unwrap();
    assert_eq!(tiff_p2_total, 2);
    assert_eq!(tiff_p2.len(), 1);
    assert_eq!(tiff_p2[0].page_number, 2);
    assert_eq!((tiff_p2[0].width, tiff_p2[0].height), (250, 400));

    // 6. Grayscale 8-bit TIFF frame also loads cleanly as RGB
    let mut gray_tiff_buf = Cursor::new(Vec::new());
    {
        let mut enc = TiffEncoder::new(&mut gray_tiff_buf).unwrap();
        let gray_data = vec![200u8; 32 * 24];
        enc.write_image::<TiffGray8>(32, 24, &gray_data).unwrap();
    }
    let (gray_tiff_pages, _) = load_input_pages(
        InputSource::Bytes {
            data: gray_tiff_buf.get_ref(),
            filename_hint: None,
        },
        &cfg,
    )
    .unwrap();
    assert_eq!(
        (gray_tiff_pages[0].width, gray_tiff_pages[0].height),
        (32, 24)
    );
    assert_eq!(
        *gray_tiff_pages[0].image.get_pixel(0, 0),
        Rgb([200, 200, 200])
    );
}

#[test]
fn resource_guards_downscale_and_tall_scrolling_strips() {
    // 1. max_page_pixels rejects oversized image with InvalidConfig before decode
    let cap_cfg = ExtractionConfig {
        max_page_pixels: Some(100),
        ..Default::default()
    };
    let oversized_png = encode_png_rgb(&RgbImage::from_pixel(20, 20, Rgb([255, 255, 255])));
    let err = load_input_pages(
        InputSource::Bytes {
            data: &oversized_png,
            filename_hint: None,
        },
        &cap_cfg,
    )
    .unwrap_err();
    assert!(matches!(err, PdfToCsvError::InvalidConfig(_)));

    // 2. max_total_pixels exact boundary across multi-frame TIFF
    let f1 = RgbImage::from_pixel(10, 10, Rgb([255, 255, 255]));
    let f2 = RgbImage::from_pixel(1, 1, Rgb([255, 255, 255]));
    let tiff_budget = encode_multiframe_tiff(&[(&f1, None), (&f2, None)]);
    let total_cfg = ExtractionConfig {
        max_total_pixels: Some(100),
        ..Default::default()
    };
    let total_err = open_input_pages(
        InputSource::Bytes {
            data: &tiff_budget,
            filename_hint: None,
        },
        &total_cfg,
    )
    .unwrap()
    .collect::<Result<Vec<PageImage>, _>>()
    .unwrap_err();
    assert!(matches!(total_err, PdfToCsvError::InvalidConfig(_)));
    assert!(total_err.to_string().contains("max_total_pixels"));

    // 3. max_pages rejects excess selection
    let max_p_cfg = ExtractionConfig {
        max_pages: Some(1),
        ..Default::default()
    };
    let max_p_err = open_input_pages(
        InputSource::Bytes {
            data: &tiff_budget,
            filename_hint: None,
        },
        &max_p_cfg,
    )
    .unwrap_err();
    assert!(matches!(max_p_err, PdfToCsvError::InvalidConfig(_)));

    // 4. Oversized landscape image > max_image_dimension = 3200 downscales proportionally
    let wide = RgbImage::from_pixel(4000, 2000, Rgb([245, 245, 245]));
    let default_cfg = ExtractionConfig::default();
    let (wide_pages, _) = load_input_pages(InputSource::Images(vec![wide]), &default_cfg).unwrap();
    assert_eq!(wide_pages.len(), 1);
    assert_eq!((wide_pages[0].width, wide_pages[0].height), (3200, 1600));

    // 5. Tall scrolling screenshot (h/w >= 3.0) slices cleanly at inter-row gaps without cutting glyphs
    let w = 1200u32;
    let h = 7200u32;
    let mut tall = RgbImage::from_pixel(w, h, Rgb([255, 255, 255]));
    for y in 0..h {
        for x in [40u32, 400, 800, 1160] {
            tall.put_pixel(x, y, Rgb([180, 180, 180]));
        }
    }
    let mut text_y = vec![false; h as usize];
    for row_idx in 0..60u32 {
        let y0 = row_idx * 120 + 40;
        let y1 = y0 + 36;
        for y in y0..=y1 {
            text_y[y as usize] = true;
            for col_x in [60u32, 420, 820] {
                for gx in (col_x..col_x + 260).step_by(12) {
                    for dx in 0..6 {
                        tall.put_pixel(gx + dx, y, Rgb([20, 20, 20]));
                    }
                }
            }
        }
    }
    let (strips, _) = load_input_pages(InputSource::Images(vec![tall]), &default_cfg).unwrap();
    assert!(strips.len() >= 3);
    assert!(
        strips
            .iter()
            .all(|s| s.page_number == 1 && s.width == w && s.height <= 3200)
    );
    let sum_h: u32 = strips.iter().map(|s| s.height).sum();
    assert_eq!(sum_h, h);
    let mut cursor = 0usize;
    for s in &strips[..strips.len() - 1] {
        cursor += s.height as usize;
        assert!(!text_y[cursor], "cut split a text row at y={cursor}");
        assert!(!text_y[cursor - 1], "cut grazed a text row at y={cursor}");
    }
}

#[test]
fn ingest_error_cases_and_encrypted_pdf_never_leaks_password() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ExtractionConfig::default();

    // Missing file -> Io
    let missing =
        load_input_pages(InputSource::Path(tmp.path().join("nope.pdf")), &cfg).unwrap_err();
    assert!(matches!(missing, PdfToCsvError::Io(_)));

    // Empty dir & empty Paths & empty Images -> InvalidConfig
    let empty_dir = tmp.path().join("empty");
    fs::create_dir(&empty_dir).unwrap();
    assert!(matches!(
        load_input_pages(InputSource::Path(empty_dir), &cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));
    assert!(matches!(
        load_input_pages(InputSource::Paths(vec![]), &cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));
    assert!(matches!(
        load_input_pages(InputSource::Images(vec![]), &cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));

    // Unsupported text file / empty bytes -> Image
    let txt_path = tmp.path().join("bad.txt");
    fs::write(&txt_path, b"not an image").unwrap();
    assert!(matches!(
        load_input_pages(InputSource::Path(txt_path), &cfg).unwrap_err(),
        PdfToCsvError::Image(_)
    ));
    assert!(matches!(
        load_input_pages(
            InputSource::Bytes {
                data: b"",
                filename_hint: None
            },
            &cfg
        )
        .unwrap_err(),
        PdfToCsvError::Image(_)
    ));

    if pdfium_ready() {
        // Fake file with .pdf extension -> Pdf
        let fake_pdf = tmp.path().join("fake.pdf");
        fs::write(&fake_pdf, b"definitely not a pdf file").unwrap();
        assert!(matches!(
            load_input_pages(InputSource::Path(fake_pdf), &cfg).unwrap_err(),
            PdfToCsvError::Pdf(_)
        ));

        // Encrypted PDF with missing password and wrong password -> Pdf(_) without leaking password
        let secret = "super-secret-wrong-pw-9911";
        let err_none = load_input_pages(
            InputSource::Bytes {
                data: encrypted_pdf_bytes(),
                filename_hint: Some("locked.pdf".to_owned()),
            },
            &cfg,
        )
        .unwrap_err();
        assert!(matches!(err_none, PdfToCsvError::Pdf(_)));

        let wrong_cfg = ExtractionConfig {
            password: Some(secret.to_owned()),
            ..Default::default()
        };
        let err_wrong = load_input_pages(
            InputSource::Bytes {
                data: encrypted_pdf_bytes(),
                filename_hint: Some("locked.pdf".to_owned()),
            },
            &wrong_cfg,
        )
        .unwrap_err();
        assert!(matches!(err_wrong, PdfToCsvError::Pdf(_)));
        assert!(!err_wrong.to_string().contains(secret));
        assert!(!format!("{err_wrong:?}").contains(secret));
    }

    // Out-of-range page selection warns cleanly instead of erroring
    let range_cfg = ExtractionConfig {
        pages: Some("99".to_owned()),
        ..Default::default()
    };
    let png = encode_png_rgb(&RgbImage::from_pixel(32, 32, Rgb([255, 255, 255])));
    let mut opened = open_input_pages(
        InputSource::Bytes {
            data: &png,
            filename_hint: None,
        },
        &range_cfg,
    )
    .unwrap();
    assert_eq!(opened.total_pages(), 1);
    assert!(
        opened
            .warnings()
            .iter()
            .any(|w| w.contains("matched 0 pages"))
    );
    assert!(opened.next().is_none());
}

#[test]
fn real_sample_pdfs_streaming_preflight_modes_and_native_tokens() {
    if !pdfium_ready() || !sample_path("warn_report.pdf").is_file() {
        return;
    }
    let warn_pdf = sample_path("warn_report.pdf");
    let foo_pdf = sample_path("foo.pdf");
    let scanned_pdf = sample_path("foo_scanned.pdf");
    assert!(warn_pdf.is_file() && foo_pdf.is_file() && scanned_pdf.is_file());

    // 1. inspect_pdf_preflight on pure digital vs scanned
    let warn_pf: PdfPreflightInfo = inspect_pdf_preflight(&warn_pdf, None, None).unwrap();
    assert_eq!(warn_pf.total_pages, 16);
    assert_eq!(warn_pf.pure_digital_pages, 16);
    assert!(!warn_pf.has_encrypted_protection);

    let scan_pf = inspect_pdf_preflight(&scanned_pdf, None, None).unwrap();
    assert_eq!(scan_pf.total_pages, 1);
    assert_eq!(scan_pf.pure_digital_pages, 0);
    assert!(!scan_pf.has_encrypted_protection);

    // 2. open_input_pages streams page 1 of warn_report.pdf lazily
    let first_only_cfg = ExtractionConfig {
        dpi: 150,
        ..Default::default()
    };
    let mut opened_warn: OpenedInputPages =
        open_input_pages(InputSource::Path(warn_pdf.clone()), &first_only_cfg).unwrap();
    assert_eq!(opened_warn.total_pages(), 16);
    let p1 = opened_warn.next().unwrap().unwrap();
    assert_eq!(p1.page_number, 1);
    assert_eq!(p1.source_mode, PageSourceMode::Render);
    assert!(p1.has_native_text);
    assert!(!p1.has_raster_scan);
    assert!(p1.native_tokens.as_ref().is_some_and(|t| !t.is_empty()));
    drop(opened_warn);

    // 3. foo_scanned.pdf streams page 1 with has_raster_scan = true, has_native_text = false
    let (scan_pages, scan_total) =
        load_input_pages(InputSource::Path(scanned_pdf.clone()), &first_only_cfg).unwrap();
    assert_eq!(scan_total, 1);
    assert!(!scan_pages[0].has_native_text);
    assert!(scan_pages[0].has_raster_scan);
    assert!(scan_pages[0].native_tokens.is_none());

    // 4. foo.pdf native token values & TextSourceMode::Ocr skip
    let (foo_pages, _) =
        load_input_pages(InputSource::Path(foo_pdf.clone()), &first_only_cfg).unwrap();
    let foo_toks = foo_pages[0].native_tokens.as_ref().unwrap();
    let token_texts: Vec<&str> = foo_toks.iter().map(|t| t.text.as_str()).collect();
    assert!(token_texts.contains(&"2012_2"));
    assert!(token_texts.contains(&"5.9%"));

    let mut ocr_cfg = first_only_cfg.clone();
    ocr_cfg.text_source = TextSourceMode::Ocr;
    let (foo_ocr, _) = load_input_pages(InputSource::Path(foo_pdf.clone()), &ocr_cfg).unwrap();
    assert!(!foo_ocr[0].has_native_text);
    assert!(foo_ocr[0].native_tokens.is_none());

    // 5. PdfMode::Embedded on scanned PDF vs vector-only fallback_render
    let emb_cfg = ExtractionConfig {
        pdf_mode: PdfMode::Embedded,
        ..Default::default()
    };
    let (emb_scan, _) = load_input_pages(InputSource::Path(scanned_pdf.clone()), &emb_cfg).unwrap();
    assert_eq!(emb_scan.len(), 1);
    assert_eq!(emb_scan[0].source_mode, PageSourceMode::Embedded);
    assert!(emb_scan[0].width > 500 && emb_scan[0].height > 500);

    let opened_fb = open_input_pages(InputSource::Path(foo_pdf.clone()), &emb_cfg).unwrap();
    let warns_before = opened_fb.warnings().to_vec();
    let mut fb_stream = opened_fb;
    let fb_pages: Vec<PageImage> = fb_stream.by_ref().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(fb_pages.len(), 1);
    assert_eq!(fb_pages[0].source_mode, PageSourceMode::Render);
    assert!(
        warns_before
            .iter()
            .chain(fb_stream.warnings())
            .any(|w| w.to_ascii_lowercase().contains("falling back"))
    );

    let mut emb_no_fb = emb_cfg.clone();
    emb_no_fb.fallback_render = false;
    let mut no_fb_stream =
        open_input_pages(InputSource::Path(foo_pdf.clone()), &emb_no_fb).unwrap();
    let no_fb_pages: Vec<PageImage> = no_fb_stream
        .by_ref()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(no_fb_pages.is_empty());
    assert!(
        no_fb_stream
            .warnings()
            .iter()
            .any(|w| w.to_ascii_lowercase().contains("no embedded"))
    );

    // 6. Extensionless PDF sniffed by `%PDF-` magic bytes
    let tmp = tempfile::tempdir().unwrap();
    let no_ext_pdf = tmp.path().join("uploaded_document");
    fs::write(&no_ext_pdf, fs::read(&scanned_pdf).unwrap()).unwrap();
    let (no_ext_pages, no_ext_total) =
        load_input_pages(InputSource::Path(no_ext_pdf), &first_only_cfg).unwrap();
    assert_eq!(no_ext_total, 1);
    assert_eq!(no_ext_pages[0].source_mode, PageSourceMode::Render);

    // 7. Garbled /ToUnicode CMap PDF falls back to no native text
    let garbled_pdf = build_garbled_tounicode_pdf();
    let (garbled_pages, _) = load_input_pages(
        InputSource::Bytes {
            data: &garbled_pdf,
            filename_hint: Some("garbled.pdf".to_owned()),
        },
        &first_only_cfg,
    )
    .unwrap();
    assert!(!garbled_pages[0].has_native_text);
    assert!(garbled_pages[0].native_tokens.is_none());

    // 8. Hybrid stamped PDF (raster scan + vector stamp text) is NOT pure digital
    let guard = bind_pdfium(None).unwrap();
    let stamped_bytes = build_stamped_scanned_pdf(
        &guard,
        &RgbImage::from_pixel(400, 500, Rgb([255, 255, 255])),
        "Page 1 of 1",
    );
    drop(guard);
    let stamped_path = tmp.path().join("stamped.pdf");
    fs::write(&stamped_path, &stamped_bytes).unwrap();
    let stamped_pf = inspect_pdf_preflight(&stamped_path, None, None).unwrap();
    assert_eq!(stamped_pf.total_pages, 1);
    assert_eq!(stamped_pf.pure_digital_pages, 0);

    // 9. Digital fast path (200 DPI grayscale + lazy ensure_full_rgb respecting max_page_pixels)
    let fast_cfg = ExtractionConfig {
        dpi: 250,
        ..Default::default()
    };
    let fast_pages: Vec<PageImage> =
        open_input_pages_with_fast_path(InputSource::Path(foo_pdf.clone()), &fast_cfg, true)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
    assert_eq!(fast_pages.len(), 1);
    assert_eq!(fast_pages[0].render_dpi, Some(200));
    assert!(fast_pages[0].gray.is_some());
    let loader = fast_pages[0].ensure_full_rgb.as_ref().unwrap();
    let full_rgb = loader().unwrap();
    assert!(full_rgb.width() > fast_pages[0].width);
    assert!(full_rgb.height() > fast_pages[0].height);

    let mut budget_fast_cfg = fast_cfg.clone();
    budget_fast_cfg.max_page_pixels = Some(4_500_000);
    let budget_fast_pages: Vec<PageImage> =
        open_input_pages_with_fast_path(InputSource::Path(foo_pdf), &budget_fast_cfg, true)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
    assert_eq!(budget_fast_pages[0].render_dpi, Some(200));
    let budget_err = (budget_fast_pages[0].ensure_full_rgb.as_ref().unwrap())().unwrap_err();
    assert!(matches!(budget_err, PdfToCsvError::InvalidConfig(_)));
}

#[test]
fn native_pdf_coordinates_match_across_rotations_and_concurrent_pdfium_safety() {
    if !pdfium_ready() || !sample_path("foo.pdf").is_file() {
        return;
    }
    let foo_pdf = sample_path("foo.pdf");
    let warn_pdf = sample_path("warn_report.pdf");
    let scanned_pdf = sample_path("foo_scanned.pdf");

    // 1. All 4 PDF rotations (0, 90, 180, 270 deg) match direct points_to_pixels
    let rot_bytes = {
        let guard: PdfiumGuard = bind_pdfium(None).unwrap();
        let src = guard.pdfium().load_pdf_from_file(&foo_pdf, None).unwrap();
        let mut rot_doc = guard.pdfium().create_new_pdf().unwrap();
        for (idx, rot) in [
            PdfPageRenderRotation::None,
            PdfPageRenderRotation::Degrees90,
            PdfPageRenderRotation::Degrees180,
            PdfPageRenderRotation::Degrees270,
        ]
        .into_iter()
        .enumerate()
        {
            rot_doc
                .pages_mut()
                .copy_page_from_document(&src, 0, idx as PdfPageIndex)
                .unwrap();
            let mut pg = rot_doc.pages_mut().get(idx as PdfPageIndex).unwrap();
            pg.set_rotation(rot);
        }
        rot_doc.save_to_bytes().unwrap()
    };

    {
        let guard = bind_pdfium(None).unwrap();
        let doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&rot_bytes, None)
            .unwrap();
        assert!(is_pdf_page_pure_digital(&doc.pages().get(0).unwrap()));

        let mut base_chars: Option<Vec<char>> = None;
        let scale = 200.0_f32 / 72.0_f32;
        for idx in 0..4 as PdfPageIndex {
            let pg = doc.pages().get(idx).unwrap();
            let img_w = (pg.width().value * scale).round().max(1.0) as i32;
            let img_h = (pg.height().value * scale).round().max(1.0) as i32;
            let bmp = pg
                .render_with_config(
                    &pdfium_render::prelude::PdfRenderConfig::new()
                        .set_fixed_size(img_w, img_h)
                        .set_format(PdfBitmapFormat::Gray)
                        .set_reverse_byte_order(false)
                        .use_grayscale_rendering(true),
                )
                .unwrap();
            assert_eq!(bmp.width(), img_w);
            assert_eq!(bmp.height(), img_h);

            let tokens = extract_native_pdf_tokens(&pg, img_w as u32, img_h as u32);
            assert!(tokens.len() > 20);
            let mut chars: Vec<char> = tokens.iter().flat_map(|t| t.text.chars()).collect();
            chars.sort_unstable();
            match &base_chars {
                None => base_chars = Some(chars),
                Some(expected) => assert_eq!(&chars, expected),
            }

            let fixed_cfg =
                pdfium_render::prelude::PdfRenderConfig::new().set_fixed_size(img_w, img_h);
            let tp = pg.text().unwrap();
            let mut ref_x1 = img_w as f32;
            let mut ref_y1 = img_h as f32;
            let mut ref_x2 = 0.0_f32;
            let mut ref_y2 = 0.0_f32;
            for ch in tp.chars().iter() {
                let code = ch.unicode_value();
                if code == 0 || char::from_u32(code).is_some_and(char::is_whitespace) {
                    continue;
                }
                let rect = match ch.loose_bounds().or_else(|_| ch.tight_bounds()) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                let (dx1, dy1) = pg
                    .points_to_pixels(rect.left(), rect.top(), &fixed_cfg)
                    .unwrap();
                let (dx2, dy2) = pg
                    .points_to_pixels(rect.right(), rect.bottom(), &fixed_cfg)
                    .unwrap();
                ref_x1 = ref_x1.min(dx1.min(dx2) as f32);
                ref_y1 = ref_y1.min(dy1.min(dy2) as f32);
                ref_x2 = ref_x2.max(dx1.max(dx2) as f32);
                ref_y2 = ref_y2.max(dy1.max(dy2) as f32);
            }
            let tok_x1 = tokens.iter().map(|t| t.x1).fold(f32::INFINITY, f32::min);
            let tok_y1 = tokens.iter().map(|t| t.y1).fold(f32::INFINITY, f32::min);
            let tok_x2 = tokens.iter().map(|t| t.x2).fold(0.0_f32, f32::max);
            let tok_y2 = tokens.iter().map(|t| t.y2).fold(0.0_f32, f32::max);
            assert!((tok_x1 - ref_x1).abs() <= 1.5, "rot {idx} x1");
            assert!((tok_y1 - ref_y1).abs() <= 1.5, "rot {idx} y1");
            assert!((tok_x2 - ref_x2).abs() <= 1.5, "rot {idx} x2");
            assert!((tok_y2 - ref_y2).abs() <= 1.5, "rot {idx} y2");
        }
    }

    // 2. Mixed PDF + image Paths sequence
    let seq_cfg = ExtractionConfig {
        dpi: 120,
        ..Default::default()
    };
    let tmp = tempfile::tempdir().unwrap();
    let img_path = tmp.path().join("extra.png");
    RgbImage::from_pixel(320, 200, Rgb([255, 255, 255]))
        .save(&img_path)
        .unwrap();
    let (seq_pages, seq_total) = load_input_pages(
        InputSource::Paths(vec![foo_pdf.clone(), img_path]),
        &seq_cfg,
    )
    .unwrap();
    assert_eq!(seq_total, 2);
    assert_eq!(seq_pages.len(), 2);
    assert_eq!(seq_pages[0].page_number, 1);
    assert_eq!(seq_pages[0].source_mode, PageSourceMode::Render);
    assert_eq!(seq_pages[1].page_number, 2);
    assert_eq!(seq_pages[1].source_mode, PageSourceMode::Image);

    // 3. Multi-thread concurrent PDFium access via bind_pdfium / OpenedInputPages
    thread::scope(|s| {
        let mut handles = Vec::new();
        for idx in 0..8 {
            let warn_ref = &warn_pdf;
            let foo_ref = &foo_pdf;
            let scan_ref = &scanned_pdf;
            handles.push(s.spawn(move || match idx % 3 {
                0 => {
                    let pf = inspect_pdf_preflight(warn_ref, None, None).unwrap();
                    assert_eq!(pf.total_pages, 16);
                    let cfg = ExtractionConfig {
                        pages: Some("1-2".to_owned()),
                        dpi: 150,
                        ..Default::default()
                    };
                    let pages = open_input_pages(InputSource::Path(warn_ref.clone()), &cfg)
                        .unwrap()
                        .collect::<Result<Vec<_>, _>>()
                        .unwrap();
                    assert_eq!(pages.len(), 2);
                    assert!(pages[0].has_native_text);
                }
                1 => {
                    let pf = inspect_pdf_preflight(foo_ref, None, None).unwrap();
                    assert_eq!(pf.pure_digital_pages, 1);
                    let pages = open_input_pages_with_fast_path(
                        InputSource::Path(foo_ref.clone()),
                        &ExtractionConfig::default(),
                        true,
                    )
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                    assert_eq!(pages.len(), 1);
                    let _ = (pages[0].ensure_full_rgb.as_ref().unwrap())().unwrap();
                }
                _ => {
                    let pf = inspect_pdf_preflight(scan_ref, None, None).unwrap();
                    assert_eq!(pf.pure_digital_pages, 0);
                    let pages = open_input_pages(
                        InputSource::Path(scan_ref.clone()),
                        &ExtractionConfig::default(),
                    )
                    .unwrap()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                    assert!(pages[0].has_raster_scan);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn pdf_color_channels_odd_grayscale_stride_lock_release_and_rtl_words() {
    if !pdfium_ready() {
        return;
    }
    // 1. Asymmetric RGB [220, 40, 20] preserves channel order (not BGR-swapped) in Render & Embedded.
    let color_pdf = {
        let guard = bind_pdfium(None).unwrap();
        let mut doc = guard.pdfium().create_new_pdf().unwrap();
        let mut page = doc
            .pages_mut()
            .create_page_at_end(pdfium_render::prelude::PdfPagePaperSize::Custom(
                PdfPoints::new(200.0),
                PdfPoints::new(200.0),
            ))
            .unwrap();
        let raster = RgbImage::from_pixel(120, 120, Rgb([220, 40, 20]));
        let dyn_img = DynamicImage::ImageRgb8(raster);
        let mut img_obj = PdfPageImageObject::new(&doc, &dyn_img).unwrap();
        img_obj.scale(200.0, 200.0).unwrap();
        page.objects_mut().add_image_object(img_obj).unwrap();
        drop(page);
        doc.save_to_bytes().unwrap()
    };

    let cfg = ExtractionConfig {
        dpi: 72,
        ..Default::default()
    };
    let (rendered, _) = load_input_pages(
        InputSource::Bytes {
            data: &color_pdf,
            filename_hint: None,
        },
        &cfg,
    )
    .unwrap();
    let px_r = *rendered[0].image.get_pixel(100, 100);
    assert!(
        px_r[0] > 200 && px_r[1] < 60 && px_r[2] < 40,
        "expected red pixel, got {px_r:?}"
    );

    let mut emb_cfg = cfg.clone();
    emb_cfg.pdf_mode = PdfMode::Embedded;
    let (embedded, _) = load_input_pages(
        InputSource::Bytes {
            data: &color_pdf,
            filename_hint: None,
        },
        &emb_cfg,
    )
    .unwrap();
    assert_eq!(embedded.len(), 1);
    let px_e = *embedded[0].image.get_pixel(60, 60);
    assert!(
        px_e[0] > 200 && px_e[1] < 60 && px_e[2] < 40,
        "expected embedded red pixel, got {px_e:?}"
    );

    // 2. Non-multiple-of-4 page width under 200-DPI grayscale fast path does not fail stride check.
    let odd_pdf = {
        let guard = bind_pdfium(None).unwrap();
        let mut doc = guard.pdfium().create_new_pdf().unwrap();
        // 36.36 pt * (200 / 72) = 101 px (101 % 4 == 1)
        let mut page = doc
            .pages_mut()
            .create_page_at_end(pdfium_render::prelude::PdfPagePaperSize::Custom(
                PdfPoints::new(36.36),
                PdfPoints::new(100.0),
            ))
            .unwrap();
        let font = doc.fonts_mut().helvetica();
        let mut text_obj = pdfium_render::prelude::PdfPageTextObject::new(
            &doc,
            "ID  VAL",
            font,
            PdfPoints::new(8.0),
        )
        .unwrap();
        text_obj
            .translate(PdfPoints::new(2.0), PdfPoints::new(50.0))
            .unwrap();
        page.objects_mut().add_text_object(text_obj).unwrap();
        drop(page);
        doc.save_to_bytes().unwrap()
    };
    let fast_odd = open_input_pages_with_fast_path(
        InputSource::Bytes {
            data: &odd_pdf,
            filename_hint: None,
        },
        &ExtractionConfig::default(),
        true,
    )
    .unwrap()
    .collect::<Result<Vec<_>, _>>()
    .unwrap();
    assert_eq!(fast_odd.len(), 1);
    assert_eq!(fast_odd[0].width % 4, 1);
    assert!(fast_odd[0].gray.is_some());

    // 3. OpenedInputPages releases PdfiumGuard between .next() calls (zero deadlock if re-bound).
    let warn_pdf = sample_path("warn_report.pdf");
    if warn_pdf.is_file() && sample_path("foo.pdf").is_file() {
        let mid_cfg = ExtractionConfig {
            dpi: 100,
            ..Default::default()
        };
        let mut stream = open_input_pages(InputSource::Path(warn_pdf), &mid_cfg).unwrap();
        let _page1 = stream.next().unwrap().unwrap();
        let probe_while_open = inspect_pdf_preflight(&sample_path("foo.pdf"), None, None).unwrap();
        assert_eq!(probe_while_open.pure_digital_pages, 1);
        let _guard_while_open = bind_pdfium(None).unwrap();
        drop(_guard_while_open);
        let page2 = stream.next().unwrap().unwrap();
        assert_eq!(page2.page_number, 2);
    }

    // 4. RTL glyph sequence groups into coherent words via real PDFium Helvetica + ToUnicode.
    let cmap = concat!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n",
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n",
        "8 beginbfchar\n",
        "<41> <05E9>\n<42> <05DC>\n<43> <05D5>\n<44> <05DD>\n",
        "<45> <05E2>\n<46> <05D5>\n<47> <05DC>\n<48> <05DD>\n",
        "endbfchar\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n",
    );
    let content = concat!(
        "BT /F1 12 Tf ",
        "1 0 0 1 200 700 Tm (A) Tj ",
        "1 0 0 1 192 700 Tm (B) Tj ",
        "1 0 0 1 184 700 Tm (C) Tj ",
        "1 0 0 1 176 700 Tm (D) Tj ",
        "1 0 0 1 110 700 Tm (E) Tj ",
        "1 0 0 1 102 700 Tm (F) Tj ",
        "1 0 0 1 94 700 Tm (G) Tj ",
        "1 0 0 1 86 700 Tm (H) Tj ET",
    );
    let rtl_font = [
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >> endobj\n"
            .to_vec(),
    ];
    let rtl_pdf = build_font_tounicode_pdf(&rtl_font, 5, 6, cmap, content);

    let (rtl_pages, _) = load_input_pages(
        InputSource::Bytes {
            data: &rtl_pdf,
            filename_hint: Some("rtl.pdf".to_owned()),
        },
        &ExtractionConfig::default(),
    )
    .unwrap();
    let rtl_toks = rtl_pages[0].native_tokens.as_ref().unwrap();
    let rtl_texts: Vec<&str> = rtl_toks.iter().map(|t| t.text.as_str()).collect();
    assert_eq!(rtl_texts, vec!["שלום", "עולם"]);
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
    for bps in [16u16, 16, 16] {
        out.extend_from_slice(&bps.to_le_bytes());
    }
    for off in [164u32, 172, 180] {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for cnt in [8u32, 8, 8] {
        out.extend_from_slice(&cnt.to_le_bytes());
    }
    for plane in [r, g, b] {
        for &word in plane {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

#[test]
fn tall_scrolling_image_splits_when_max_image_dimension_below_1600() {
    let mut img = RgbImage::from_pixel(500, 3200, Rgb([255, 255, 255]));
    for y in (120..3100).step_by(240) {
        if (920..=1040).contains(&y) || (1920..=2040).contains(&y) {
            continue;
        }
        for row in y..(y + 10) {
            for x in 40..460 {
                img.put_pixel(x, row, Rgb([25, 25, 25]));
            }
        }
    }
    let png = encode_png_rgb(&img);
    let cfg = ExtractionConfig {
        max_image_dimension: Some(1024),
        ..Default::default()
    };
    let (pages, total) = load_input_pages(
        InputSource::Bytes {
            data: &png,
            filename_hint: Some("tall_1024.png".to_owned()),
        },
        &cfg,
    )
    .expect("tall image with max_image_dimension=1024 must not panic");
    assert_eq!(total, 1);
    assert!(pages.len() >= 3);
    let sum_height: u32 = pages.iter().map(|p| p.height).sum();
    assert_eq!(sum_height, 3200);
    for page in &pages {
        assert_eq!(page.width, 500);
        assert!(page.height <= 1024);
    }

    let wide_tall = RgbImage::from_pixel(1200, 4800, Rgb([255, 255, 255]));
    let wide_png = encode_png_rgb(&wide_tall);
    let (wide_pages, _) = load_input_pages(
        InputSource::Bytes {
            data: &wide_png,
            filename_hint: Some("wide_tall_600.png".to_owned()),
        },
        &ExtractionConfig {
            max_image_dimension: Some(600),
            ..Default::default()
        },
    )
    .expect("wide tall image with max_image_dimension=600 must not panic");
    assert!(!wide_pages.is_empty());
    for page in &wide_pages {
        assert!(page.width <= 600);
        assert!(page.height <= 600);
    }
}

#[test]
fn planar_rgb16_tiff_decodes_and_rejects_truncated_stream() {
    let valid_tiff = build_planar_rgb16_tiff_2x2(
        &[0x1234, 0xAB00, 0x00FF, 0xFF00],
        &[0x5678, 0xCD00, 0x1000, 0x7F00],
        &[0x9ABC, 0xEF00, 0x2000, 0x0100],
    );
    let (pages, total) = load_input_pages(
        InputSource::Bytes {
            data: &valid_tiff,
            filename_hint: Some("planar16.tiff".to_owned()),
        },
        &ExtractionConfig::default(),
    )
    .expect("valid planar RGB16 TIFF should decode");
    assert_eq!(total, 1);
    assert_eq!(pages.len(), 1);
    assert_eq!(*pages[0].image.get_pixel(0, 0), Rgb([0x12, 0x56, 0x9A]));
    assert_eq!(*pages[0].image.get_pixel(1, 0), Rgb([0xAB, 0xCD, 0xEF]));
    assert_eq!(*pages[0].image.get_pixel(0, 1), Rgb([0x00, 0x10, 0x20]));
    assert_eq!(*pages[0].image.get_pixel(1, 1), Rgb([0xFF, 0x7F, 0x01]));

    let truncated = &valid_tiff[..valid_tiff.len() - 6];
    let err = load_input_pages(
        InputSource::Bytes {
            data: truncated,
            filename_hint: Some("truncated_planar16.tiff".to_owned()),
        },
        &ExtractionConfig::default(),
    )
    .unwrap_err();
    assert!(matches!(err, PdfToCsvError::Image(_)), "got {err:?}");
}

#[test]
fn composite_stream_accounts_for_prior_pdf_pages_in_strip_budget() {
    if !pdfium_ready() || !sample_path("foo.pdf").is_file() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let tall_path = tmp.path().join("tall.png");
    let tall = RgbImage::from_pixel(400, 2000, Rgb([255, 255, 255]));
    tall.save(&tall_path).unwrap();

    // 1 PDF page + 1 tall image splitting into 2 strips = 3 total pages > max_pages=2.
    let cfg = ExtractionConfig {
        max_image_dimension: Some(1000),
        max_pages: Some(2),
        ..Default::default()
    };
    let err = load_input_pages(
        InputSource::Paths(vec![sample_path("foo.pdf"), tall_path]),
        &cfg,
    )
    .unwrap_err();
    assert!(
        matches!(err, PdfToCsvError::InvalidConfig(_)),
        "expected InvalidConfig for exceeded strip budget, got {err:?}"
    );
}

#[test]
fn real_pdfium_broken_tounicode_cmap_rejected_by_preflight_and_extraction() {
    use pdf_table_extractor::pdf_loader::{
        bind_pdfium, extract_native_pdf_tokens, inspect_pdf_bytes_preflight,
        is_pdf_page_pure_digital,
    };

    if !pdfium_ready() {
        return;
    }

    fn build_cmap_pdf(content_stream: &[u8], cmap_mappings: &str) -> Vec<u8> {
        let cmap = format!(
            "/CIDInit /ProcSet findresource begin\n\
             12 dict begin\n\
             begincmap\n\
             /CIDSystemInfo << /Registry (Test) /Ordering (UCS) /Supplement 0 >> def\n\
             /CMapName /TestCMap def\n\
             /CMapType 2 def\n\
             1 begincodespacerange\n\
             <00> <FF>\n\
             endcodespacerange\n\
             {cmap_mappings}\n\
             endcmap\n\
             CMapName currentdict /CMap defineresource pop\n\
             end\n\
             end\n"
        );
        let obj1 = b"<< /Type /Catalog /Pages 2 0 R >>".to_vec();
        let obj2 = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec();
        let obj3 = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_vec();
        let obj4 = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>".to_vec();
        let mut obj5 = format!("<< /Length {} >>\nstream\n", content_stream.len()).into_bytes();
        obj5.extend_from_slice(content_stream);
        obj5.extend_from_slice(b"\nendstream");
        let mut obj6 = format!("<< /Length {} >>\nstream\n", cmap.len()).into_bytes();
        obj6.extend_from_slice(cmap.as_bytes());
        obj6.extend_from_slice(b"\nendstream");

        let objs = [obj1, obj2, obj3, obj4, obj5, obj6];
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::with_capacity(objs.len());
        for (idx, body) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", idx + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref_pos = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes(),
        );
        for off in offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
                objs.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    // 1. Map ASCII uppercase/digits/space normally, and map 'a'..'j' (<61>..<6a>) to <0000>.
    let null_pdf = build_cmap_pdf(
        b"BT /F1 12 Tf 72 720 Td (INVOICE 01) Tj 0 -24 Td (abcdefghij) Tj ET",
        "1 beginbfrange\n<20> <5A> <0020>\nendbfrange\n\
         10 beginbfchar\n\
         <61> <0000>\n<62> <0000>\n<63> <0000>\n<64> <0000>\n<65> <0000>\n\
         <66> <0000>\n<67> <0000>\n<68> <0000>\n<69> <0000>\n<6A> <0000>\n\
         endbfchar",
    );
    let pre_null = inspect_pdf_bytes_preflight(&null_pdf, None, None).unwrap();
    assert_eq!((pre_null.total_pages, pre_null.pure_digital_pages), (1, 0));
    {
        let guard = bind_pdfium(None).unwrap();
        let doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&null_pdf, None)
            .unwrap();
        let pg = doc.pages().get(0).unwrap();
        assert!(!is_pdf_page_pure_digital(&pg));
        assert!(extract_native_pdf_tokens(&pg, 1000, 1200).is_empty());
    }

    // 2. Map 'a'..'e' (<61>..<65>) to non-whitespace control chars <0001>..<0005>.
    let ctrl_pdf = build_cmap_pdf(
        b"BT /F1 12 Tf 72 720 Td (REPORT 2026) Tj 0 -24 Td (abcde) Tj ET",
        "1 beginbfrange\n<20> <5A> <0020>\nendbfrange\n\
         5 beginbfchar\n\
         <61> <0001>\n<62> <0002>\n<63> <0003>\n<64> <0004>\n<65> <0005>\n\
         endbfchar",
    );
    let pre_ctrl = inspect_pdf_bytes_preflight(&ctrl_pdf, None, None).unwrap();
    assert_eq!((pre_ctrl.total_pages, pre_ctrl.pure_digital_pages), (1, 0));
    {
        let guard = bind_pdfium(None).unwrap();
        let doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&ctrl_pdf, None)
            .unwrap();
        let pg = doc.pages().get(0).unwrap();
        assert!(!is_pdf_page_pure_digital(&pg));
        assert!(extract_native_pdf_tokens(&pg, 1000, 1200).is_empty());
    }

    // 3. Guardrail: isolated <3 unmapped cp==0 markers stay usable in both preflight and extraction.
    let ok_pdf = build_cmap_pdf(
        b"BT /F1 12 Tf 72 720 Td (INVOICE TOTAL 123) Tj 0 -24 Td (ab) Tj ET",
        "1 beginbfrange\n<20> <5A> <0020>\nendbfrange\n\
         2 beginbfchar\n\
         <61> <0000>\n<62> <0000>\n\
         endbfchar",
    );
    let pre_ok = inspect_pdf_bytes_preflight(&ok_pdf, None, None).unwrap();
    assert_eq!((pre_ok.total_pages, pre_ok.pure_digital_pages), (1, 1));
    {
        let guard = bind_pdfium(None).unwrap();
        let doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&ok_pdf, None)
            .unwrap();
        let pg = doc.pages().get(0).unwrap();
        assert!(is_pdf_page_pure_digital(&pg));
        let toks = extract_native_pdf_tokens(&pg, 1000, 1200);
        assert!(toks.len() >= 3, "expected >=3 tokens, got {toks:?}");
    }
}

#[test]
fn dir_and_sequence_enforce_strip_cap_and_pre_downscale_pixel_budget() {
    let tmp = tempfile::tempdir().unwrap();

    // 1. Directory & sequence of two tall 600x5000 PNGs must enforce max_pages=2 across strips.
    let tall_dir = tmp.path().join("tall_dir");
    fs::create_dir_all(&tall_dir).unwrap();
    let tall_img = RgbImage::from_pixel(600, 5000, Rgb([255, 255, 255]));
    let p1 = tall_dir.join("page_1.png");
    let p2 = tall_dir.join("page_2.png");
    tall_img.save(&p1).unwrap();
    tall_img.save(&p2).unwrap();

    let strip_cfg = ExtractionConfig {
        max_pages: Some(2),
        max_image_dimension: Some(1000),
        ..Default::default()
    };
    let dir_err = load_input_pages(InputSource::Path(tall_dir), &strip_cfg).unwrap_err();
    assert!(
        matches!(dir_err, PdfToCsvError::InvalidConfig(_)),
        "got {dir_err:?}"
    );
    let seq_err = load_input_pages(InputSource::Paths(vec![p1, p2]), &strip_cfg).unwrap_err();
    assert!(
        matches!(seq_err, PdfToCsvError::InvalidConfig(_)),
        "got {seq_err:?}"
    );

    // 2. Directory & sequence of two 4000x3000 PNGs (24 MP raw) must reject max_total_pixels=15M
    //    even when max_image_dimension=1000 would downscale each output to 0.75 MP.
    let big_dir = tmp.path().join("big_dir");
    fs::create_dir_all(&big_dir).unwrap();
    let big_img = RgbImage::from_pixel(4000, 3000, Rgb([250, 250, 250]));
    let b1 = big_dir.join("big_1.png");
    let b2 = big_dir.join("big_2.png");
    big_img.save(&b1).unwrap();
    big_img.save(&b2).unwrap();

    let px_cfg = ExtractionConfig {
        max_image_dimension: Some(1000),
        max_total_pixels: Some(15_000_000),
        ..Default::default()
    };
    let big_dir_err = load_input_pages(InputSource::Path(big_dir), &px_cfg).unwrap_err();
    assert!(
        matches!(big_dir_err, PdfToCsvError::InvalidConfig(_))
            && big_dir_err.to_string().contains("max_total_pixels"),
        "got {big_dir_err:?}"
    );
    let big_seq_err = load_input_pages(InputSource::Paths(vec![b1, b2]), &px_cfg).unwrap_err();
    assert!(
        matches!(big_seq_err, PdfToCsvError::InvalidConfig(_))
            && big_seq_err.to_string().contains("max_total_pixels"),
        "got {big_seq_err:?}"
    );
}

#[test]
fn corrupt_truncated_images_max_pages_16bit_png_and_embedded_xobject_pixel_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = ExtractionConfig::default();

    // 1. Real truncated PNG & JPEG fail cleanly with PdfToCsvError::Image.
    let mut grad = RgbImage::new(200, 200);
    for y in 0..200u32 {
        for x in 0..200u32 {
            grad.put_pixel(
                x,
                y,
                Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]),
            );
        }
    }
    let raw_png = encode_png_rgb(&grad);
    let truncated_png = &raw_png[..raw_png.len().min(64).max(raw_png.len() / 2)];
    let png_err = load_input_pages(
        InputSource::Bytes {
            data: truncated_png,
            filename_hint: Some("trunc.png".to_owned()),
        },
        &cfg,
    )
    .unwrap_err();
    assert!(
        matches!(png_err, PdfToCsvError::Image(_)),
        "got {png_err:?}"
    );

    let raw_jpg = encode_jpeg_rgb(&grad);
    // Keep SOI + initial JPEG header markers so format sniffing identifies JPEG, then truncate
    // before the scan header so decoding fails cleanly with PdfToCsvError::Image.
    let truncated_jpg = &raw_jpg[..raw_jpg.len().min(64)];
    let jpg_err = load_input_pages(
        InputSource::Bytes {
            data: truncated_jpg,
            filename_hint: Some("trunc.jpg".to_owned()),
        },
        &cfg,
    )
    .unwrap_err();
    assert!(
        matches!(jpg_err, PdfToCsvError::Image(_)),
        "got {jpg_err:?}"
    );

    // 2. 16-bit unsigned grayscale PNG preserves mid-gray tones (not blown out to white).
    let mut gray16 = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::new(4, 1);
    gray16.put_pixel(0, 0, image::Luma([0]));
    gray16.put_pixel(1, 0, image::Luma([16384]));
    gray16.put_pixel(2, 0, image::Luma([32768]));
    gray16.put_pixel(3, 0, image::Luma([65535]));
    let png16_path = tmp.path().join("scan_16bit.png");
    DynamicImage::ImageLuma16(gray16).save(&png16_path).unwrap();
    let (p16, _) = load_input_pages(InputSource::Path(png16_path), &cfg).unwrap();
    assert_eq!(*p16[0].image.get_pixel(0, 0), Rgb([0, 0, 0]));
    assert_eq!(*p16[0].image.get_pixel(1, 0), Rgb([64, 64, 64]));
    assert_eq!(*p16[0].image.get_pixel(2, 0), Rgb([128, 128, 128]));
    assert_eq!(*p16[0].image.get_pixel(3, 0), Rgb([255, 255, 255]));

    // 3. Multi-frame TIFF, directory, and sequence reject selected pages > max_pages cleanly.
    let f1 = RgbImage::from_pixel(100, 100, Rgb([255, 255, 255]));
    let f2 = RgbImage::from_pixel(100, 100, Rgb([240, 240, 240]));
    let f3 = RgbImage::from_pixel(100, 100, Rgb([220, 220, 220]));
    let tiff_bytes = encode_multiframe_tiff(&[(&f1, None), (&f2, None), (&f3, None)]);
    let tiff_path = tmp.path().join("three_frames.tiff");
    fs::write(&tiff_path, &tiff_bytes).unwrap();
    let max2_cfg = ExtractionConfig {
        max_pages: Some(2),
        ..Default::default()
    };
    assert!(matches!(
        load_input_pages(InputSource::Path(tiff_path), &max2_cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));

    let img_dir = tmp.path().join("three_imgs");
    fs::create_dir_all(&img_dir).unwrap();
    f1.save(img_dir.join("p1.png")).unwrap();
    f2.save(img_dir.join("p2.png")).unwrap();
    f3.save(img_dir.join("p3.png")).unwrap();
    assert!(matches!(
        load_input_pages(InputSource::Path(img_dir), &max2_cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));
    assert!(matches!(
        load_input_pages(InputSource::Images(vec![f1, f2, f3]), &max2_cfg).unwrap_err(),
        PdfToCsvError::InvalidConfig(_)
    ));

    // 4. Embedded PDF XObject pixel-cap rejection on foo_scanned.pdf (>500x500 embedded image).
    if pdfium_ready() && sample_path("foo_scanned.pdf").is_file() {
        let xobj_cfg = ExtractionConfig {
            pdf_mode: PdfMode::Embedded,
            max_page_pixels: Some(100_000),
            ..Default::default()
        };
        let xobj_err =
            load_input_pages(InputSource::Path(sample_path("foo_scanned.pdf")), &xobj_cfg)
                .unwrap_err();
        assert!(
            matches!(xobj_err, PdfToCsvError::InvalidConfig(_))
                && xobj_err.to_string().contains("max_page_pixels"),
            "got {xobj_err:?}"
        );
    }
}

#[test]
fn native_pdf_complex_script_actualtext_ghost_and_continuation_cluster() {
    if !pdfium_ready() {
        return;
    }

    let font_objs = [
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >> endobj\n"
            .to_vec(),
    ];

    let thai_cmap = concat!(
        "/CIDInit /ProcSet findresource begin\n",
        "12 dict begin\n",
        "begincmap\n",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n",
        "/CMapName /Adobe-Identity-UCS def\n",
        "/CMapType 2 def\n",
        "1 begincodespacerange\n<00> <FF>\nendcodespacerange\n",
        "5 beginbfchar\n",
        "<43> <0E32>\n", // C -> า
        "<44> <0E19>\n", // D -> น
        "<45> <0E02>\n", // E -> ข
        "<47> <0E2D>\n", // G -> อ
        "<48> <0E21>\n", // H -> ม
        "endbfchar\n",
        "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    );

    // 1. Stacked Thai /ActualText ghost mark: tall base glyph 'H' and short mark glyph '-'
    //    above it both carry /ActualText "กี่" (<FEFF0E010E350E48>). Ghost suppression must
    //    drop the duplicate mark object so "กี่" is emitted once, not duplicated.
    // 2. Invisible text (3 Tr) carrying a taller box with the same /ActualText must be ignored
    //    by hint collection so it never steals anchor status from visible text.
    // 3. Multi-glyph complex-script cluster: /ActualText "กำ" (<FEFF0E010E33>) on 'H' followed
    //    by an empty-/ActualText continuation glyph 'H' and immediately by "าน" ('CD').
    //    Cluster extent + generated-space suppression must keep "กำาน" joined as one token.
    let thai_content = concat!(
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 72 700 Td (H) Tj ET EMC\n",
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 73 707 Td (-) Tj ET EMC\n",
        "/Span << /ActualText <FEFF0E010E33> >> BDC BT /F1 14 Tf 72 670 Td (H) Tj ET BT /F1 14 Tf 82 670 Td (H) Tj ET EMC\n",
        "BT /F1 14 Tf 92 670 Td (CD) Tj ET\n",
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 28 Tf 3 Tr 200 700 Td (H) Tj ET EMC\n",
        "/Span << /ActualText <FEFF0E010E350E48> >> BDC BT /F1 14 Tf 202 700 Td (H) Tj ET EMC\n",
        "BT /F1 14 Tf 72 640 Td (EGHCDGEGHCD) Tj ET"
    );
    let thai_pdf = build_font_tounicode_pdf(&font_objs, 5, 6, thai_cmap, thai_content);

    let toks = {
        let guard = bind_pdfium(None).unwrap();
        let doc = guard
            .pdfium()
            .load_pdf_from_byte_slice(&thai_pdf, None)
            .unwrap();
        let page = doc.pages().get(0).unwrap();
        extract_native_pdf_tokens(&page, 1224, 1584)
    };
    let texts: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
    // Visible stacked pair at x=72 yields one "กี่" (ghost suppressed), while at x=200 the
    // taller invisible (3 Tr) text object is ignored by hint collection and must NOT suppress
    // the overlapping visible 14pt "กี่" object (both emit and join as "กี่กี่").
    let left_kii_count = toks
        .iter()
        .filter(|t| t.text == "กี่" && t.x1 < 300.0)
        .count();
    assert_eq!(
        left_kii_count, 1,
        "expected stacked /ActualText Thai mark ghost to be suppressed to one visible 'กี่', got {toks:?}"
    );
    assert!(
        !toks.iter().any(|t| t.x1 < 300.0 && t.text.contains("กี่กี่")),
        "visible stacked Thai /ActualText mark must not duplicate 'กี่', got {toks:?}"
    );
    assert!(
        toks.iter().any(|t| t.x1 >= 300.0 && t.text == "กี่กี่"),
        "invisible 3 Tr text object must not steal anchor status or suppress visible 'กี่', got {toks:?}"
    );
    assert!(
        texts.contains(&"กำาน"),
        "expected continuation glyph cluster + suppressed generated space to join 'กำาน', got {texts:?}"
    );
}
