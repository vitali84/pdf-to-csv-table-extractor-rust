use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use image::{Rgb, RgbImage};
use pdf_table_extractor::languages::get_languages_dir;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pdf2csv-tables")
}

fn sample_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(name)
}

fn models_and_runtime_ready() -> bool {
    if !sample_path("warn_report.pdf").is_file() {
        return false;
    }
    let lang_dir = get_languages_dir(None);
    let rapid = lang_dir.join("rapidocr");
    let layout = lang_dir.join("layout");
    let runtime = lang_dir.join("runtime");
    let has_pdfium = runtime.join("pdfium").is_dir()
        && fs::read_dir(runtime.join("pdfium"))
            .map(|mut d| d.next().is_some())
            .unwrap_or(false);
    let has_ort = runtime.join("onnxruntime").is_dir()
        && fs::read_dir(runtime.join("onnxruntime"))
            .map(|mut d| d.next().is_some())
            .unwrap_or(false);
    has_pdfium
        && has_ort
        && rapid.join("PP-OCRv6_det_small.onnx").is_file()
        && rapid.join("PP-OCRv6_rec_small.onnx").is_file()
        && layout.join("pp_lcnet_doc_ori.onnx").is_file()
        && layout.join("docling_layout_egret_medium.onnx").is_file()
}

fn run_cli(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(cli_bin());
    cmd.args(args);
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn pdf2csv-tables binary")
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn ascii_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

fn draw_ascii_bitmap(img: &mut RgbImage, text: &str, x0: u32, y0: u32, scale: u32) {
    let mut cx = x0;
    for ch in text.chars() {
        let bits = ascii_5x7(ch);
        for (ry, &row_bits) in bits.iter().enumerate() {
            for rx in 0..5u32 {
                if (row_bits >> (4 - rx)) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = cx + rx * scale + dx;
                            let py = y0 + (ry as u32) * scale + dy;
                            if px < img.width() && py < img.height() {
                                img.put_pixel(px, py, Rgb([15, 15, 15]));
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn render_bordered_table_image(cols: &[u32], rows: &[&[&str]], row_h: u32) -> RgbImage {
    let margin_x = 120u32;
    let margin_y = 120u32;
    let total_w: u32 = cols.iter().sum();
    let total_h = row_h * (rows.len() as u32);
    let img_w = total_w + margin_x * 2;
    let img_h = total_h + margin_y * 2;
    let mut img = RgbImage::from_pixel(img_w, img_h, Rgb([255, 255, 255]));

    for r in 0..=rows.len() {
        let y = margin_y + (r as u32) * row_h;
        for x in margin_x..=(margin_x + total_w) {
            for dy in 0..3u32 {
                if y + dy < img_h && x < img_w {
                    img.put_pixel(x, y + dy, Rgb([20, 20, 20]));
                }
            }
        }
    }
    let mut cx = margin_x;
    let draw_vline = |canvas: &mut RgbImage, vx: u32| {
        for y in margin_y..=(margin_y + total_h) {
            for dx in 0..3u32 {
                if vx + dx < img_w && y < img_h {
                    canvas.put_pixel(vx + dx, y, Rgb([20, 20, 20]));
                }
            }
        }
    };
    draw_vline(&mut img, cx);
    for &cw in cols {
        cx += cw;
        draw_vline(&mut img, cx);
    }

    for (r_idx, row) in rows.iter().enumerate() {
        let mut cell_x = margin_x;
        let cell_y = margin_y + (r_idx as u32) * row_h;
        for (c_idx, &cell) in row.iter().enumerate() {
            draw_ascii_bitmap(&mut img, cell, cell_x + 18, cell_y + 22, 3);
            cell_x += cols[c_idx];
        }
    }
    img
}

fn render_prose_only_image() -> RgbImage {
    let mut img = RgbImage::from_pixel(1200, 700, Rgb([255, 255, 255]));
    let lines = [
        "THIS MEMORANDUM SUMMARIZES THE QUARTERLY",
        "OPERATIONAL REVIEW WITHOUT TABULAR DATA",
        "ALL TEAMS COMPLETED SCHEDULED MILESTONES ON TIME",
        "PLEASE CONTACT THE OPERATIONS OFFICE FOR COPIES",
    ];
    for (idx, line) in lines.iter().enumerate() {
        draw_ascii_bitmap(&mut img, line, 80, 100 + (idx as u32) * 60, 3);
    }
    img
}

fn glob_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(ext) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn read_csv_rows(path: &Path, delimiter: u8) -> Vec<Vec<String>> {
    let mut raw = fs::read(path).expect("read csv bytes");
    if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
        raw.drain(..3);
    }
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .delimiter(delimiter)
        .from_reader(raw.as_slice());
    rdr.records()
        .map(|rec| {
            rec.expect("csv record")
                .iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn cli_version_and_doctor() {
    let ver = run_cli(&["--version"], &[]);
    assert_eq!(ver.status.code(), Some(0));
    assert!(stdout_str(&ver).contains(env!("CARGO_PKG_VERSION")));

    let doc = run_cli(&["doctor"], &[]);
    assert_eq!(doc.status.code(), Some(0), "{}", stderr_str(&doc));
    let doc_out = stdout_str(&doc);
    assert!(doc_out.contains("ONNX Runtime"), "{doc_out}");
    assert!(
        doc_out.to_ascii_lowercase().contains("rapidocr"),
        "{doc_out}"
    );
    assert!(doc_out.to_ascii_lowercase().contains("cuda"), "{doc_out}");
    assert!(doc_out.contains("Layout Models"), "{doc_out}");
    assert!(doc_out.contains("pp_lcnet_doc_ori.onnx"), "{doc_out}");
    assert!(
        doc_out.contains("docling_layout_egret_medium.onnx"),
        "{doc_out}"
    );
    assert!(doc_out.contains("ExecutionProvider"), "{doc_out}");

    // Literal square brackets in PDF2CSV_LANG_DIR must be preserved verbatim.
    let tmp = tempfile::tempdir().unwrap();
    let bracket_dir = tmp.path().join("packs[dev]");
    let doc_brackets = run_cli(
        &["doctor"],
        &[("PDF2CSV_LANG_DIR", bracket_dir.to_str().unwrap())],
    );
    assert_eq!(doc_brackets.status.code(), Some(0));
    assert!(collapse_ws(&stdout_str(&doc_brackets)).contains("packs[dev]"));

    let doc_json = run_cli(&["doctor", "--json"], &[]);
    assert_eq!(doc_json.status.code(), Some(0));
    let parsed: serde_json::Value =
        serde_json::from_str(&stdout_str(&doc_json)).expect("doctor --json must emit valid JSON");
    assert!(parsed.get("hardware").is_some());
    assert!(parsed.get("runtimes").is_some());
    assert!(parsed.get("layout_models").is_some());

    // Empty PDF2CSV_LANG_DIR="" must fall through instead of resolving to CWD ("").
    let doc_empty_env = run_cli(&["doctor", "--json"], &[("PDF2CSV_LANG_DIR", "")]);
    assert_eq!(doc_empty_env.status.code(), Some(0));
    let parsed_empty: serde_json::Value =
        serde_json::from_str(&stdout_str(&doc_empty_env)).unwrap();
    let empty_env_dir = parsed_empty["languages_dir"].as_str().unwrap();
    assert!(!empty_env_dir.trim().is_empty());
    assert_ne!(empty_env_dir, ".");
}

#[test]
fn cli_runtime_layout_and_languages_management() {
    let tmp = tempfile::tempdir().unwrap();
    let empty_dir = tmp.path().join("empty_langs");
    fs::create_dir_all(&empty_dir).unwrap();
    let empty_str = empty_dir.to_str().unwrap();

    // Runtime status & remove on empty dir
    let rt_root = run_cli(&["runtime", "--lang-dir", empty_str], &[]);
    assert_eq!(rt_root.status.code(), Some(0), "{}", stderr_str(&rt_root));
    assert!(stdout_str(&rt_root).to_ascii_lowercase().contains("pdfium"));
    assert!(
        stdout_str(&rt_root)
            .to_ascii_lowercase()
            .contains("onnxruntime")
    );

    let rt_status = run_cli(&["runtime", "status", "--lang-dir", empty_str], &[]);
    assert_eq!(rt_status.status.code(), Some(0));
    let rt_rm = run_cli(&["runtime", "remove", "--lang-dir", empty_str], &[]);
    assert_eq!(rt_rm.status.code(), Some(0));
    assert!(stdout_str(&rt_rm).contains("No cached runtime"));

    let rt_off = run_cli(
        &["runtime", "install", "--lang-dir", empty_str],
        &[("PDF2CSV_OFFLINE", "1")],
    );
    assert_eq!(rt_off.status.code(), Some(1));

    // Layout status, forwarding precedence, offline error, remove
    let lay_root = run_cli(&["layout", "--lang-dir", empty_str], &[]);
    assert_eq!(lay_root.status.code(), Some(0));
    assert!(stdout_str(&lay_root).contains("pp_lcnet_doc_ori.onnx"));
    assert!(stdout_str(&lay_root).contains("docling_layout_egret_medium.onnx"));

    let parent_dir = tmp.path().join("parent_langs");
    let sub_dir = tmp.path().join("sub_langs");
    let env_dir = tmp.path().join("env_langs");
    let lay_parent = run_cli(
        &[
            "layout",
            "--lang-dir",
            parent_dir.to_str().unwrap(),
            "status",
        ],
        &[("PDF2CSV_LANG_DIR", env_dir.to_str().unwrap())],
    );
    assert_eq!(lay_parent.status.code(), Some(0));
    assert!(stdout_str(&lay_parent).contains("parent_langs"));

    let lay_sub = run_cli(
        &[
            "layout",
            "--lang-dir",
            parent_dir.to_str().unwrap(),
            "status",
            "--lang-dir",
            sub_dir.to_str().unwrap(),
        ],
        &[("PDF2CSV_LANG_DIR", env_dir.to_str().unwrap())],
    );
    assert_eq!(lay_sub.status.code(), Some(0));
    assert!(stdout_str(&lay_sub).contains("sub_langs"));

    let lay_off = run_cli(
        &["layout", "install", "--lang-dir", empty_str],
        &[("PDF2CSV_OFFLINE", "1")],
    );
    assert_eq!(lay_off.status.code(), Some(1));
    assert!(
        stderr_str(&lay_off)
            .to_ascii_lowercase()
            .contains("layout install")
    );

    let lay_rm = run_cli(&["layout", "remove", "--lang-dir", empty_str], &[]);
    assert_eq!(lay_rm.status.code(), Some(0));
    assert!(stdout_str(&lay_rm).contains("No cached layout models"));

    // Languages list, install local pack, add, remove, and error cases
    let langs_list = run_cli(&["languages", "list", "--lang-dir", empty_str], &[]);
    assert_eq!(langs_list.status.code(), Some(0));
    let list_out = stdout_str(&langs_list);
    assert!(list_out.contains("English"));
    assert!(list_out.contains("Hebrew"));

    let pack_src = tmp.path().join("local_pack");
    fs::create_dir_all(&pack_src).unwrap();
    fs::write(pack_src.join("m.onnx"), b"fake").unwrap();
    fs::write(
        pack_src.join("language.json"),
        r#"{"code":"ka_cli","name":"Georgian CLI","model_path":"m.onnx"}"#,
    )
    .unwrap();
    let inst_res = run_cli(
        &[
            "languages",
            "install",
            pack_src.to_str().unwrap(),
            "--lang-dir",
            empty_str,
        ],
        &[],
    );
    assert_eq!(inst_res.status.code(), Some(0), "{}", stderr_str(&inst_res));
    assert!(stdout_str(&inst_res).contains("Installed"));

    let custom_model = tmp.path().join("hy.onnx");
    let custom_dict = tmp.path().join("hy_keys.txt");
    fs::write(&custom_model, b"hy-onnx").unwrap();
    fs::write(&custom_dict, "a\nb\n").unwrap();
    let add_ok = run_cli(
        &[
            "languages",
            "add",
            "hy_cli",
            "--model",
            custom_model.to_str().unwrap(),
            "--dict",
            custom_dict.to_str().unwrap(),
            "--name",
            "Armenian CLI",
            "--rtl",
            "--lang-dir",
            empty_str,
        ],
        &[],
    );
    assert_eq!(add_ok.status.code(), Some(0), "{}", stderr_str(&add_ok));
    assert!(stdout_str(&add_ok).contains("Added"));

    let rm_ok = run_cli(
        &["languages", "remove", "hy_cli", "--lang-dir", empty_str],
        &[],
    );
    assert_eq!(rm_ok.status.code(), Some(0), "{}", stderr_str(&rm_ok));
    assert!(stdout_str(&rm_ok).contains("Removed"));

    let bad_add = run_cli(
        &["languages", "add", "bad_pack", "--lang-dir", empty_str],
        &[],
    );
    assert_eq!(bad_add.status.code(), Some(1));

    let bad_rm = run_cli(
        &["languages", "remove", "no_such", "--lang-dir", empty_str],
        &[],
    );
    assert_eq!(bad_rm.status.code(), Some(1));

    let trav_rm = run_cli(
        &[
            "languages",
            "remove",
            "../../victim",
            "--lang-dir",
            empty_str,
        ],
        &[],
    );
    assert_eq!(trav_rm.status.code(), Some(1));

    let offline_lang = run_cli(
        &["languages", "install", "ru", "--lang-dir", empty_str],
        &[("PDF2CSV_OFFLINE", "1")],
    );
    assert_eq!(offline_lang.status.code(), Some(1));

    // Parent --lang-dir beats PDF2CSV_LANG_DIR on languages & runtime subcommands too,
    // while subcommand --lang-dir beats parent.
    let lang_parent_dir = tmp.path().join("lang_parent_prec");
    let lang_sub_dir = tmp.path().join("lang_sub_prec");
    let lang_env_dir = tmp.path().join("lang_env_prec");
    for (dir, code) in [
        (&lang_parent_dir, "parent_pack_only"),
        (&lang_sub_dir, "sub_pack_only"),
        (&lang_env_dir, "env_pack_only"),
    ] {
        let p = dir.join("packs").join(code);
        fs::create_dir_all(&p).unwrap();
        fs::write(p.join("m.onnx"), b"fake").unwrap();
        fs::write(
            p.join("language.json"),
            format!(r#"{{"code":"{code}","name":"{code}","model_path":"m.onnx"}}"#),
        )
        .unwrap();
    }
    let langs_parent = run_cli(
        &[
            "languages",
            "--lang-dir",
            lang_parent_dir.to_str().unwrap(),
            "list",
        ],
        &[("PDF2CSV_LANG_DIR", lang_env_dir.to_str().unwrap())],
    );
    assert_eq!(langs_parent.status.code(), Some(0));
    assert!(stdout_str(&langs_parent).contains("parent_pack_only"));
    assert!(!stdout_str(&langs_parent).contains("env_pack_only"));

    let langs_sub = run_cli(
        &[
            "languages",
            "--lang-dir",
            lang_parent_dir.to_str().unwrap(),
            "list",
            "--lang-dir",
            lang_sub_dir.to_str().unwrap(),
        ],
        &[("PDF2CSV_LANG_DIR", lang_env_dir.to_str().unwrap())],
    );
    assert_eq!(langs_sub.status.code(), Some(0));
    assert!(stdout_str(&langs_sub).contains("sub_pack_only"));
    assert!(!stdout_str(&langs_sub).contains("parent_pack_only"));

    let rt_parent = run_cli(
        &[
            "runtime",
            "--lang-dir",
            parent_dir.to_str().unwrap(),
            "status",
        ],
        &[("PDF2CSV_LANG_DIR", env_dir.to_str().unwrap())],
    );
    assert_eq!(rt_parent.status.code(), Some(0));
    assert!(stdout_str(&rt_parent).contains("parent_langs"));
}

#[test]
fn cli_invalid_arguments_exit_2_and_runtime_errors_exit_1() {
    let tmp = tempfile::tempdir().unwrap();
    let sample_pdf = sample_path("foo.pdf");
    let pdf_str = sample_pdf.to_str().unwrap();

    // Exit code 2: invalid CLI arguments / flags / env / delimiter
    assert_eq!(run_cli(&[], &[]).status.code(), Some(2));
    assert_eq!(run_cli(&["--unknown-flag"], &[]).status.code(), Some(2));
    assert_eq!(
        run_cli(
            &[
                "extract",
                pdf_str,
                "-o",
                tmp.path().to_str().unwrap(),
                "--layout",
                "off"
            ],
            &[],
        )
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(
            &["extract", pdf_str, "-o", tmp.path().to_str().unwrap()],
            &[("PDF2CSV_LAYOUT", "off")],
        )
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(
            &[
                "extract",
                pdf_str,
                "-o",
                tmp.path().to_str().unwrap(),
                "--delimiter",
                "bogus"
            ],
            &[],
        )
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(
            &[
                "extract",
                pdf_str,
                "-o",
                tmp.path().to_str().unwrap(),
                "--max-image-dim",
                "100"
            ],
            &[],
        )
        .status
        .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(&["layout", "install", "--variant", "tpu"], &[])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(&["runtime", "install", "--variant", "tpu"], &[])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        run_cli(
            &[
                "extract",
                pdf_str,
                "-o",
                tmp.path().to_str().unwrap(),
                "--password",
                "abc",
                "--password-file",
                tmp.path().join("pw.txt").to_str().unwrap(),
            ],
            &[],
        )
        .status
        .code(),
        Some(2)
    );
    for bad_sim in ["nan", "inf", "-inf"] {
        assert_eq!(
            run_cli(
                &[
                    "extract",
                    pdf_str,
                    "-o",
                    tmp.path().to_str().unwrap(),
                    "--header-similarity",
                    bad_sim,
                ],
                &[],
            )
            .status
            .code(),
            Some(2),
            "bad --header-similarity={bad_sim} must exit 2"
        );
    }

    // Corrupt PDF exits cleanly with code 1.
    let corrupt_pdf = tmp.path().join("corrupt.pdf");
    fs::write(&corrupt_pdf, b"%PDF-1.4\nnot-valid").unwrap();
    let corrupt_res = run_cli(
        &[
            "extract",
            corrupt_pdf.to_str().unwrap(),
            "-o",
            tmp.path().join("corrupt_out").to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(corrupt_res.status.code(), Some(1));

    // Exit code 1: empty image dir, missing password file, strict unavailable device
    let empty_dir = tmp.path().join("empty_imgs");
    fs::create_dir_all(&empty_dir).unwrap();
    let bad_dir = run_cli(
        &[
            "extract",
            empty_dir.to_str().unwrap(),
            "-o",
            tmp.path().join("bad_out").to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(bad_dir.status.code(), Some(1));
    assert!(collapse_ws(&stderr_str(&bad_dir)).contains("No supported image files"));

    let missing_pw = run_cli(
        &[
            "extract",
            pdf_str,
            "-o",
            tmp.path().join("pw_out").to_str().unwrap(),
            "--password-file",
            tmp.path().join("missing_pw.txt").to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(missing_pw.status.code(), Some(1));

    let strict_png = tmp.path().join("strict_cuda.png");
    RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
        .save(&strict_png)
        .unwrap();
    let empty_langs = tmp.path().join("no_cuda_langs");
    fs::create_dir_all(&empty_langs).unwrap();
    let strict_cuda = run_cli(
        &[
            "extract",
            strict_png.to_str().unwrap(),
            "-o",
            tmp.path().join("cuda_fail").to_str().unwrap(),
            "--device",
            "cuda",
            "--strict-device",
        ],
        &[
            ("PDF2CSV_LANG_DIR", empty_langs.to_str().unwrap()),
            ("PDF2CSV_OFFLINE", "1"),
        ],
    );
    assert_eq!(strict_cuda.status.code(), Some(1));
    assert!(stderr_str(&strict_cuda).contains("CUDA"));

    // Encrypted PDF with --password-file exits 1 and never leaks the password
    let locked_pdf = tmp.path().join("locked.pdf");
    fs::write(
        &locked_pdf,
        b"%PDF-1.4\n\
1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
3 0 obj\n<< /Filter /Standard /V 1 /R 2 /O (12345678901234567890123456789012) /U (12345678901234567890123456789012) /P -4 >>\nendobj\n\
xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000107 00000 n \n\
trailer\n<< /Size 4 /Root 1 0 R /Encrypt 3 0 R /ID [(abc)(abc)] >>\nstartxref\n245\n%%EOF\n",
    )
    .unwrap();
    let pw_file = tmp.path().join("secret_pw.txt");
    let secret_pw = "super-secret-cli-password-999";
    fs::write(&pw_file, format!("{secret_pw}\n")).unwrap();
    let locked_res = run_cli(
        &[
            "extract",
            locked_pdf.to_str().unwrap(),
            "-o",
            tmp.path().join("locked_out").to_str().unwrap(),
            "--password-file",
            pw_file.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(locked_res.status.code(), Some(1));
    assert!(!stdout_str(&locked_res).contains(secret_pw));
    assert!(!stderr_str(&locked_res).contains(secret_pw));
}

#[test]
fn cli_extract_warn_report_zip_and_european_csv_options() {
    if !models_and_runtime_ready() {
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let warn_out = tmp.path().join("warn_out");
    let warn_dbg = tmp.path().join("warn_dbg");
    let res = run_cli(
        &[
            "extract",
            sample_path("warn_report.pdf").to_str().unwrap(),
            "--pages",
            "1",
            "-o",
            warn_out.to_str().unwrap(),
            "--device",
            "cpu",
            "--no-borderless",
            "--zip",
            "--debug-dir",
            warn_dbg.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(res.status.code(), Some(0), "{}", stderr_str(&res));
    let csvs = glob_ext(&warn_out, "csv");
    assert!(!csvs.is_empty());
    assert!(warn_out.join("warn_report_manifest.json").is_file());
    assert!(warn_out.join("warn_report_tables.zip").is_file());
    assert!(!glob_ext(&warn_dbg, "png").is_empty());

    // Delimiter `;`, European number normalization, UTF-8 BOM, and CWE-1236 formula guard
    let fmt_out = tmp.path().join("fmt_out");
    let fmt_res = run_cli(
        &[
            "extract",
            sample_path("foo.pdf").to_str().unwrap(),
            "-o",
            fmt_out.to_str().unwrap(),
            "--delimiter",
            ";",
            "--normalize-numbers",
            "european",
            "--utf8-bom",
            "--sanitize-formulas",
            "non_numeric",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(fmt_res.status.code(), Some(0), "{}", stderr_str(&fmt_res));
    let fmt_csvs = glob_ext(&fmt_out, "csv");
    assert_eq!(fmt_csvs.len(), 1);
    let raw = fs::read(&fmt_csvs[0]).unwrap();
    assert!(raw.starts_with(&[0xEF, 0xBB, 0xBF]));
    let text = String::from_utf8_lossy(&raw[3..]);
    assert!(text.lines().next().unwrap().contains(';'));
    let rows = read_csv_rows(&fmt_csvs[0], b';');
    assert_eq!(rows.len(), 6);

    // Synthetic table image verifying European number normalization + formula guard via CLI
    let eu_img = render_bordered_table_image(
        &[240, 260, 260],
        &[
            &["ITEM", "AMOUNT", "FORMULA"],
            &["A1", "1.234,56", "=1+2"],
            &["B2", "-45,00", "OK"],
        ],
        78,
    );
    let eu_path = tmp.path().join("eu_invoice.png");
    eu_img.save(&eu_path).unwrap();
    let eu_out = tmp.path().join("eu_out");
    let eu_res = run_cli(
        &[
            "extract",
            eu_path.to_str().unwrap(),
            "-o",
            eu_out.to_str().unwrap(),
            "--delimiter",
            ";",
            "--normalize-numbers",
            "european",
            "--utf8-bom",
            "--sanitize-formulas",
            "non_numeric",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(eu_res.status.code(), Some(0), "{}", stderr_str(&eu_res));
    let eu_csvs = glob_ext(&eu_out, "csv");
    assert_eq!(eu_csvs.len(), 1);
    let eu_raw = fs::read(&eu_csvs[0]).unwrap();
    assert!(eu_raw.starts_with(&[0xEF, 0xBB, 0xBF]));
    let eu_rows = read_csv_rows(&eu_csvs[0], b';');
    assert_eq!(eu_rows[1][1], "1234.56");
    assert_eq!(eu_rows[1][2], "'=1+2");
    assert_eq!(eu_rows[2][1], "-45.00");
}

#[test]
fn cli_extract_images_folders_separate_and_duplicate_stems() {
    if !models_and_runtime_ready() {
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let cols = [240, 260, 220];
    let img1 = render_bordered_table_image(
        &cols,
        &[&["DATE", "ITEM", "TOTAL"], &["2026-03-01", "BOOK", "$4.50"]],
        78,
    );
    let img2 = render_bordered_table_image(
        &cols,
        &[
            &["DATE", "ITEM", "TOTAL"],
            &["2026-03-02", "LAMP", "$14.00"],
        ],
        78,
    );

    let folder = tmp.path().join("receipts");
    fs::create_dir_all(&folder).unwrap();
    let p1 = folder.join("scan_1.png");
    let p2 = folder.join("scan_2.png");
    img1.save(&p1).unwrap();
    img2.save(&p2).unwrap();

    // 1. Folder of images -> merged into 1 CSV with repeated header deduplicated
    let out_folder = tmp.path().join("out_folder");
    let res_dir = run_cli(
        &[
            "extract",
            folder.to_str().unwrap(),
            "-o",
            out_folder.to_str().unwrap(),
            "--device",
            "cpu",
            "--zip",
        ],
        &[],
    );
    assert_eq!(res_dir.status.code(), Some(0), "{}", stderr_str(&res_dir));
    let folder_csvs = glob_ext(&out_folder, "csv");
    assert_eq!(folder_csvs.len(), 1);
    assert_eq!(read_csv_rows(&folder_csvs[0], b',').len(), 3);
    assert!(out_folder.join("receipts_tables.zip").is_file());

    // 2. Multiple loose images -> grouped as 1 document, `--keep-repeated-headers` preserves header
    let out_multi = tmp.path().join("out_multi");
    let res_multi = run_cli(
        &[
            "extract",
            p1.to_str().unwrap(),
            p2.to_str().unwrap(),
            "-o",
            out_multi.to_str().unwrap(),
            "--device",
            "cpu",
            "--keep-repeated-headers",
        ],
        &[],
    );
    assert_eq!(
        res_multi.status.code(),
        Some(0),
        "{}",
        stderr_str(&res_multi)
    );
    let multi_csvs = glob_ext(&out_multi, "csv");
    assert_eq!(multi_csvs.len(), 1);
    assert_eq!(read_csv_rows(&multi_csvs[0], b',').len(), 4);

    // 3. `--separate-images` produces one CSV per image
    let out_sep = tmp.path().join("out_sep");
    let res_sep = run_cli(
        &[
            "extract",
            p1.to_str().unwrap(),
            p2.to_str().unwrap(),
            "-o",
            out_sep.to_str().unwrap(),
            "--device",
            "cpu",
            "--separate-images",
        ],
        &[],
    );
    assert_eq!(res_sep.status.code(), Some(0), "{}", stderr_str(&res_sep));
    assert_eq!(glob_ext(&out_sep, "csv").len(), 2);

    // 4. Duplicate input stems across directories must not overwrite CSVs or debug overlays
    let d1 = tmp.path().join("batch1");
    let d2 = tmp.path().join("batch2");
    fs::create_dir_all(&d1).unwrap();
    fs::create_dir_all(&d2).unwrap();
    let f1 = d1.join("invoice.png");
    let f2 = d2.join("invoice.png");
    img1.save(&f1).unwrap();
    img2.save(&f2).unwrap();

    let out_dup = tmp.path().join("out_dup");
    let dbg_dup = tmp.path().join("dbg_dup");
    let res_dup = run_cli(
        &[
            "extract",
            f1.to_str().unwrap(),
            f2.to_str().unwrap(),
            "--separate-images",
            "-o",
            out_dup.to_str().unwrap(),
            "--debug-dir",
            dbg_dup.to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_dup.status.code(), Some(0), "{}", stderr_str(&res_dup));
    assert!(out_dup.join("invoice_manifest.json").is_file());
    assert!(out_dup.join("invoice_2_manifest.json").is_file());
    assert_eq!(glob_ext(&out_dup, "csv").len(), 2);
    assert!(dbg_dup.join("invoice_page_001_img_0.png").is_file());
    assert!(dbg_dup.join("invoice_2_page_001_img_0.png").is_file());
}

#[test]
fn cli_flags_env_json_quiet_and_strict_exit_code_3() {
    if !models_and_runtime_ready() {
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let foo_pdf = sample_path("foo.pdf");
    let foo_str = foo_pdf.to_str().unwrap();

    // 1. Flags combo: merge all, BOM, no-manifest, no-borderless, no-deskew, etc.
    let flags_out = tmp.path().join("flags_out");
    let res_flags = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            flags_out.to_str().unwrap(),
            "--merge",
            "all",
            "--utf8-bom",
            "--no-manifest",
            "--no-borderless",
            "--no-deskew",
            "--min-confidence",
            "35",
            "--no-implicit-rows",
            "--fallback-render",
            "--pages",
            "1",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(
        res_flags.status.code(),
        Some(0),
        "{}",
        stderr_str(&res_flags)
    );
    let csvs = glob_ext(&flags_out, "csv");
    assert_eq!(csvs.len(), 1);
    assert!(fs::read(&csvs[0]).unwrap().starts_with(&[0xEF, 0xBB, 0xBF]));
    assert!(!flags_out.join("foo_manifest.json").exists());

    // 2. Native text vs OCR + badge rendering with brackets in filename
    let bracket_pdf = tmp.path().join("report[2026].pdf");
    fs::copy(&foo_pdf, &bracket_pdf).unwrap();
    let bracket_out = tmp.path().join("cli_bracket");
    let res_nat = run_cli(
        &[
            "extract",
            bracket_pdf.to_str().unwrap(),
            "-o",
            bracket_out.to_str().unwrap(),
            "--text-source",
            "native",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_nat.status.code(), Some(0), "{}", stderr_str(&res_nat));
    let nat_out_ws = collapse_ws(&stdout_str(&res_nat));
    assert!(nat_out_ws.contains("report[2026].pdf"), "{nat_out_ws}");
    assert!(
        nat_out_ws.contains("[opencv | cpu | CPUExecutionProvider]"),
        "{nat_out_ws}"
    );
    let nat_man: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(bracket_out.join("report_2026_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(nat_man["native_text_pages"], 1);
    assert_eq!(nat_man["ocr_pages"], 0);

    // 3. Normalized stem collision + dotted folder preservation
    let p_br = tmp.path().join("report[1].pdf");
    let p_pa = tmp.path().join("report(1).pdf");
    fs::copy(&foo_pdf, &p_br).unwrap();
    fs::copy(&foo_pdf, &p_pa).unwrap();
    let coll_out = tmp.path().join("coll_out");
    let res_coll = run_cli(
        &[
            "extract",
            p_br.to_str().unwrap(),
            p_pa.to_str().unwrap(),
            "-o",
            coll_out.to_str().unwrap(),
            "--text-source",
            "native",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_coll.status.code(), Some(0), "{}", stderr_str(&res_coll));
    assert!(coll_out.join("report_1_manifest.json").is_file());
    assert!(coll_out.join("report_1_2_manifest.json").is_file());

    let dotted_dir = tmp.path().join("scans_v1.2");
    fs::create_dir_all(&dotted_dir).unwrap();
    render_bordered_table_image(
        &[240, 260, 220],
        &[
            &["DATE", "ITEM", "TOTAL"],
            &["2026-03-01", "ALPHA", "$10.00"],
            &["2026-03-02", "BETA", "$20.00"],
        ],
        78,
    )
    .save(dotted_dir.join("page_1.png"))
    .unwrap();
    let dotted_out = tmp.path().join("dotted_out");
    let res_dot = run_cli(
        &[
            "extract",
            dotted_dir.to_str().unwrap(),
            "-o",
            dotted_out.to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_dot.status.code(), Some(0), "{}", stderr_str(&res_dot));
    assert!(dotted_out.join("scans_v1.2_manifest.json").is_file());
    let dotted_csvs = glob_ext(&dotted_out, "csv");
    assert!(
        dotted_csvs.iter().any(|p| p
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("scans_v1.2_")),
        "stdout={}, stderr={}, manifest={}",
        stdout_str(&res_dot),
        stderr_str(&res_dot),
        fs::read_to_string(dotted_out.join("scans_v1.2_manifest.json")).unwrap()
    );

    // 3b. Forced OCR + -j 2 + --lang-hint
    let ocr_out = tmp.path().join("cli_ocr");
    let res_ocr = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            ocr_out.to_str().unwrap(),
            "--text-source",
            "ocr",
            "-j",
            "2",
            "--lang",
            "en",
            "--lang-hint",
            "en",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_ocr.status.code(), Some(0), "{}", stderr_str(&res_ocr));
    let ocr_man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(ocr_out.join("foo_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(ocr_man["native_text_pages"], 0);
    assert_eq!(ocr_man["ocr_pages"], 1);

    // 4. PDF2CSV_WORKERS and PDF2CSV_LAYOUT env vars + debug format/width/max-pages
    let env_w_out = tmp.path().join("env_w_out");
    let dbg_jpg = tmp.path().join("dbg_jpg");
    let res_env_w = run_cli(
        &[
            "extract",
            sample_path("warn_report.pdf").to_str().unwrap(),
            "--pages",
            "1-3",
            "--no-borderless",
            "-o",
            env_w_out.to_str().unwrap(),
            "--device",
            "cpu",
            "--debug-dir",
            dbg_jpg.to_str().unwrap(),
            "--debug-format",
            "jpeg",
            "--debug-max-width",
            "600",
            "--max-debug-pages",
            "1",
        ],
        &[("PDF2CSV_WORKERS", "2")],
    );
    assert_eq!(
        res_env_w.status.code(),
        Some(0),
        "{}",
        stderr_str(&res_env_w)
    );
    let env_man: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(env_w_out.join("warn_report_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(env_man["native_text_pages"], 3);
    assert_eq!(env_man["tables"][0]["data_row_count"], 122);
    let jpgs = glob_ext(&dbg_jpg, "jpg");
    assert_eq!(jpgs.len(), 1);
    let im = image::ImageReader::open(&jpgs[0])
        .unwrap()
        .decode()
        .unwrap();
    assert!(im.width() <= 600);

    let lay_env_out = tmp.path().join("lay_env_out");
    let res_lay_env = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            lay_env_out.to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[("PDF2CSV_LAYOUT", "always")],
    );
    assert_eq!(
        res_lay_env.status.code(),
        Some(0),
        "{}",
        stderr_str(&res_lay_env)
    );
    let lay_man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(lay_env_out.join("foo_manifest.json")).unwrap())
            .unwrap();
    assert_eq!(lay_man["layout_pages"], 1);

    // 5. `--quiet` and `--json`
    let quiet_out = tmp.path().join("quiet_out");
    let res_quiet = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            quiet_out.to_str().unwrap(),
            "--device",
            "cpu",
            "--quiet",
        ],
        &[],
    );
    assert_eq!(
        res_quiet.status.code(),
        Some(0),
        "{}",
        stderr_str(&res_quiet)
    );
    assert!(stdout_str(&res_quiet).trim().is_empty());
    assert_eq!(glob_ext(&quiet_out, "csv").len(), 1);

    let json_out = tmp.path().join("json_out");
    let res_json = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            json_out.to_str().unwrap(),
            "--device",
            "cpu",
            "--json",
        ],
        &[],
    );
    assert_eq!(res_json.status.code(), Some(0), "{}", stderr_str(&res_json));
    let parsed_json: serde_json::Value =
        serde_json::from_str(&stdout_str(&res_json)).expect("extract --json output");
    assert_eq!(parsed_json["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(
        parsed_json["jobs"][0]["result"]["tables"][0]["data_row_count"],
        5
    );

    // 6. Blank image -> exit 0, "No tables detected"
    let blank_img = tmp.path().join("blank.png");
    RgbImage::from_pixel(400, 400, Rgb([255, 255, 255]))
        .save(&blank_img)
        .unwrap();
    let res_blank = run_cli(
        &[
            "extract",
            blank_img.to_str().unwrap(),
            "-o",
            tmp.path().join("blank_out").to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_blank.status.code(), Some(0));
    assert!(stdout_str(&res_blank).contains("No tables detected"));

    // 7. `--strict` on prose-only image exits with code 3!
    let prose_img = tmp.path().join("prose_only.png");
    render_prose_only_image().save(&prose_img).unwrap();
    let res_strict_prose = run_cli(
        &[
            "extract",
            prose_img.to_str().unwrap(),
            "-o",
            tmp.path().join("strict_prose_out").to_str().unwrap(),
            "--device",
            "cpu",
            "--strict",
        ],
        &[],
    );
    assert_eq!(
        res_strict_prose.status.code(),
        Some(3),
        "stdout={}, stderr={}",
        stdout_str(&res_strict_prose),
        stderr_str(&res_strict_prose)
    );

    // 8. Tightened CSV/manifest/ZIP/PNG content check on foo.pdf + case-insensitive batch stems.
    let foo_out = tmp.path().join("foo_tight_out");
    let foo_dbg = tmp.path().join("foo_tight_dbg");
    let res_foo = run_cli(
        &[
            "extract",
            foo_str,
            "-o",
            foo_out.to_str().unwrap(),
            "--zip",
            "--debug-dir",
            foo_dbg.to_str().unwrap(),
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_foo.status.code(), Some(0), "{}", stderr_str(&res_foo));
    let foo_csvs = glob_ext(&foo_out, "csv");
    assert_eq!(foo_csvs.len(), 1);
    let foo_rows = read_csv_rows(&foo_csvs[0], b',');
    assert_eq!(foo_rows.len(), 6);
    assert_eq!(foo_rows[0].len(), 7);
    assert_eq!(foo_rows[0][0], "Cycle Name");
    assert_eq!(
        foo_rows[1..]
            .iter()
            .map(|r| r[0].as_str())
            .collect::<Vec<_>>(),
        vec!["2012_2", "2145_1", "4234_1", "2032_2", "4171_1"]
    );
    assert_eq!(foo_rows[5][2], "173.9");
    let foo_man_path = foo_out.join("foo_manifest.json");
    let foo_man: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&foo_man_path).unwrap()).unwrap();
    assert_eq!(foo_man["total_pages"], 1);
    assert_eq!(foo_man["logical_table_count"], 1);
    assert_eq!(foo_man["tables"][0]["data_row_count"], 5);
    let csv_name = foo_csvs[0].file_name().unwrap().to_str().unwrap();
    assert_eq!(foo_man["tables"][0]["csv_file"], csv_name);
    let zip_bytes = fs::read(foo_out.join("foo_tables.zip")).unwrap();
    let mut zf = zip::ZipArchive::new(std::io::Cursor::new(zip_bytes)).unwrap();
    let mut z_csv = Vec::new();
    std::io::Read::read_to_end(&mut zf.by_name(csv_name).unwrap(), &mut z_csv).unwrap();
    assert_eq!(z_csv, fs::read(&foo_csvs[0]).unwrap());
    assert!(zf.by_name("foo_manifest.json").is_ok());
    let dbg_pngs = glob_ext(&foo_dbg, "png");
    assert_eq!(dbg_pngs.len(), 1);
    let dbg_im = image::ImageReader::open(&dbg_pngs[0])
        .unwrap()
        .decode()
        .unwrap();
    assert!(dbg_im.width() > 100 && dbg_im.height() > 100);

    // Case-insensitive batch stem deduplication (`Report.pdf` + `report.pdf`).
    let dir_a = tmp.path().join("case_a");
    let dir_b = tmp.path().join("case_b");
    fs::create_dir_all(&dir_a).unwrap();
    fs::create_dir_all(&dir_b).unwrap();
    let pdf_upper = dir_a.join("Report.pdf");
    let pdf_lower = dir_b.join("report.pdf");
    fs::copy(&foo_pdf, &pdf_upper).unwrap();
    fs::copy(&foo_pdf, &pdf_lower).unwrap();
    let case_out = tmp.path().join("case_out");
    let res_case = run_cli(
        &[
            "extract",
            pdf_upper.to_str().unwrap(),
            pdf_lower.to_str().unwrap(),
            "-o",
            case_out.to_str().unwrap(),
            "--text-source",
            "native",
            "--max-image-dim",
            "0",
            "--device",
            "cpu",
        ],
        &[],
    );
    assert_eq!(res_case.status.code(), Some(0), "{}", stderr_str(&res_case));
    let mut manifests: Vec<String> = glob_ext(&case_out, "json")
        .into_iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    manifests.sort();
    assert_eq!(
        manifests,
        vec!["Report_manifest.json", "report_2_manifest.json"]
    );
    assert_eq!(glob_ext(&case_out, "csv").len(), 2);
}
