use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use pdf_table_extractor::download::{
    download_verified_https_file, is_offline_mode, sha256_file, verify_and_persist_stream,
};
use pdf_table_extractor::error::PdfToCsvError;
use pdf_table_extractor::hardware::{
    COREML_EP, CPU_EP, CUDA_EP, DIRECTML_EP, HardwareReport, MIGRAPHX_EP, ROCM_EP,
    compute_ort_intra_threads, detect_available_cpus, gpu_install_hints, probe_hardware,
    resolve_accelerator, resolve_accelerator_with_offline, resolve_accelerator_with_report,
};
use pdf_table_extractor::models::DeviceMode;
use pdf_table_extractor::runtime::{
    OrtRuntimeVariant, RuntimeKind, active_ort_dylib_path, ensure_ort_library,
    ensure_pdfium_library, extract_runtime_members_from_archive, get_runtime_status, init_ort_once,
    remove_runtimes, resolve_languages_dir,
};
use sha2::{Digest, Sha256};

fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn make_report(providers: &[&str], features: &[&str], gpu_names: &[&str]) -> HardwareReport {
    HardwareReport {
        platform: "linux (x86_64)".to_owned(),
        os: "linux".to_owned(),
        arch: "x86_64".to_owned(),
        available_cpus: 8,
        onnxruntime_installed: true,
        onnxruntime_version: Some("1.31.1".to_owned()),
        onnxruntime_providers: providers.iter().map(|s| (*s).to_owned()).collect(),
        compiled_ep_features: features.iter().map(|s| (*s).to_owned()).collect(),
        gpu_vendor: if providers.contains(&CUDA_EP) {
            "nvidia".to_owned()
        } else if providers.contains(&MIGRAPHX_EP) || providers.contains(&ROCM_EP) {
            "amd".to_owned()
        } else {
            "none".to_owned()
        },
        gpu_names: gpu_names.iter().map(|s| (*s).to_owned()).collect(),
        cuda_available: providers.contains(&CUDA_EP)
            || gpu_names
                .iter()
                .any(|n| n.to_ascii_uppercase().contains("NVIDIA")),
        rocm_available: providers.contains(&MIGRAPHX_EP)
            || providers.contains(&ROCM_EP)
            || gpu_names
                .iter()
                .any(|n| n.to_ascii_uppercase().contains("AMD")),
        recommended_device: DeviceMode::Cpu,
    }
}

fn build_tgz(path: &Path, entries: &[(&str, &[u8], bool)]) {
    let file = File::create(path).unwrap();
    let enc = GzEncoder::new(file, Compression::default());
    let mut builder = tar::Builder::new(enc);
    for &(name, data, is_symlink) in entries {
        let mut header = tar::Header::new_gnu();
        if is_symlink {
            header.set_entry_type(tar::EntryType::Symlink);
            header.set_size(0);
            header.set_mode(0o777);
            builder
                .append_link(&mut header, name, "/etc/passwd")
                .unwrap();
        } else {
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(data.len() as u64);
            header.set_mode(0o755);
            let raw = header.as_mut_bytes();
            let name_bytes = name.as_bytes();
            assert!(name_bytes.len() < 100);
            raw[..name_bytes.len()].copy_from_slice(name_bytes);
            raw[name_bytes.len()] = 0;
            header.set_cksum();
            builder.append(&header, data).unwrap();
        }
    }
    let enc = builder.into_inner().unwrap();
    enc.finish().unwrap();
}

fn build_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let file = File::create(path).unwrap();
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default();
    for &(name, data) in entries {
        writer.start_file(name, options).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn offline_mode_blocks_runtime_download_without_network() {
    let tmp = tempfile::tempdir().unwrap();

    let ort_err =
        ensure_ort_library(Some(tmp.path()), OrtRuntimeVariant::Cpu, Some(true)).unwrap_err();
    assert!(matches!(ort_err, PdfToCsvError::OfflineBlocked(_)));
    assert!(ort_err.to_string().contains("runtime install"));

    let pdfium_err = ensure_pdfium_library(Some(tmp.path()), Some(true)).unwrap_err();
    assert!(matches!(pdfium_err, PdfToCsvError::OfflineBlocked(_)));
    assert!(pdfium_err.to_string().contains("runtime install"));

    let runtime_dir = tmp.path().join("runtime");
    assert!(!runtime_dir.exists());
    let _ = is_offline_mode();
}

#[test]
fn download_rejects_non_https_and_sha256_mismatch_leaving_no_partial_file() {
    let tmp = tempfile::tempdir().unwrap();
    let dest = tmp.path().join("model.onnx");
    let zeros = "00".repeat(32);

    let err =
        download_verified_https_file("http://example.com/a.onnx", &dest, &zeros, 1024).unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)));
    assert!(!dest.exists());

    let ftp_err =
        download_verified_https_file("ftp://example.com/a.onnx", &dest, &zeros, 1024).unwrap_err();
    assert!(matches!(ftp_err, PdfToCsvError::Security(_)));
    assert!(!dest.exists());

    let bad_hex_err =
        download_verified_https_file("https://example.com/a.onnx", &dest, "not-a-sha256", 1024)
            .unwrap_err();
    assert!(matches!(bad_hex_err, PdfToCsvError::InvalidConfig(_)));
    assert!(!dest.exists());

    let payload = b"tampered-runtime-bytes";
    let mismatch_err = verify_and_persist_stream(
        &payload[..],
        &dest,
        &zeros,
        4096,
        "https://example.com/model.onnx",
    )
    .unwrap_err();
    assert!(matches!(mismatch_err, PdfToCsvError::ChecksumMismatch(_)));
    assert!(!dest.exists());
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 0);
}

#[test]
fn download_stream_enforces_max_bytes_and_valid_persist() {
    let tmp = tempfile::tempdir().unwrap();
    let dest = tmp.path().join("nested").join("payload.bin");
    let big = vec![b'A'; 2048];
    let big_sha = sha256_hex(&big);

    let err = verify_and_persist_stream(
        &big[..],
        &dest,
        &big_sha,
        1024,
        "https://example.com/big.bin",
    )
    .unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)));
    assert!(!dest.exists());
    if dest.parent().unwrap().exists() {
        assert_eq!(fs::read_dir(dest.parent().unwrap()).unwrap().count(), 0);
    }

    let ok_data = b"verified-onnx-payload";
    let ok_sha = sha256_hex(ok_data);
    let saved = verify_and_persist_stream(
        &ok_data[..],
        &dest,
        &ok_sha,
        1024,
        "https://example.com/ok.bin",
    )
    .unwrap();
    assert_eq!(saved, dest);
    assert_eq!(fs::read(&dest).unwrap(), ok_data);
    assert_eq!(sha256_file(&dest).unwrap(), ok_sha);
}

#[test]
fn archive_extraction_rejects_path_traversal_symlinks_and_oversized_entries() {
    let tmp = tempfile::tempdir().unwrap();
    let out_dir = tmp.path().join("out");

    // 1. Tar path traversal
    let bad_tgz = tmp.path().join("traversal.tgz");
    build_tgz(
        &bad_tgz,
        &[
            ("../evil.so", b"evil", false),
            ("lib/good.so", b"good", false),
        ],
    );
    let err = extract_runtime_members_from_archive(
        &bad_tgz,
        &out_dir,
        &[("lib/good.so", "good.so")],
        1024 * 1024,
    )
    .unwrap_err();
    assert!(matches!(err, PdfToCsvError::Security(_)));
    assert!(!tmp.path().join("evil.so").exists());
    assert!(!out_dir.join("good.so").exists());

    // 2. Zip path traversal
    let bad_zip = tmp.path().join("traversal.zip");
    build_zip(
        &bad_zip,
        &[("pkg/../../evil.dll", b"evil"), ("pkg/good.dll", b"good")],
    );
    let zip_err = extract_runtime_members_from_archive(
        &bad_zip,
        &out_dir,
        &[("pkg/good.dll", "good.dll")],
        1024 * 1024,
    )
    .unwrap_err();
    assert!(matches!(zip_err, PdfToCsvError::Security(_)));
    assert!(!out_dir.join("good.dll").exists());

    // 3. Symlink at target member path
    let symlink_tgz = tmp.path().join("symlink.tgz");
    build_tgz(&symlink_tgz, &[("lib/good.so", b"", true)]);
    let sym_err = extract_runtime_members_from_archive(
        &symlink_tgz,
        &out_dir,
        &[("lib/good.so", "good.so")],
        1024 * 1024,
    )
    .unwrap_err();
    assert!(matches!(sym_err, PdfToCsvError::Security(_)));
    assert!(!out_dir.join("good.so").exists());

    // 4. Uncompressed byte cap enforcement
    let large_tgz = tmp.path().join("large.tgz");
    build_tgz(&large_tgz, &[("lib/good.so", &[b'X'; 4096], false)]);
    let size_err = extract_runtime_members_from_archive(
        &large_tgz,
        &out_dir,
        &[("lib/good.so", "good.so")],
        1024,
    )
    .unwrap_err();
    assert!(matches!(size_err, PdfToCsvError::Security(_)));
    assert!(!out_dir.join("good.so").exists());

    // 5. Zip uncompressed size cap enforcement
    let large_zip = tmp.path().join("large.zip");
    build_zip(&large_zip, &[("pkg/good.dll", &[b'Z'; 4096])]);
    let zip_size_err = extract_runtime_members_from_archive(
        &large_zip,
        &out_dir,
        &[("pkg/good.dll", "good.dll")],
        1024,
    )
    .unwrap_err();
    assert!(matches!(zip_size_err, PdfToCsvError::Security(_)));
    assert!(!out_dir.join("good.dll").exists());

    // 6. Valid tar and zip archive extraction
    let good_tgz = tmp.path().join("good.tgz");
    build_tgz(&good_tgz, &[("lib/good.so", b"clean-lib", false)]);
    let extracted = extract_runtime_members_from_archive(
        &good_tgz,
        &out_dir,
        &[("lib/good.so", "good.so")],
        1024 * 1024,
    )
    .unwrap();
    assert_eq!(extracted, vec![out_dir.join("good.so")]);
    assert_eq!(fs::read(out_dir.join("good.so")).unwrap(), b"clean-lib");

    let good_zip = tmp.path().join("good.zip");
    build_zip(&good_zip, &[("pkg/good.dll", b"clean-dll")]);
    let extracted_zip = extract_runtime_members_from_archive(
        &good_zip,
        &out_dir,
        &[("pkg/good.dll", "good.dll")],
        1024 * 1024,
    )
    .unwrap();
    assert_eq!(extracted_zip, vec![out_dir.join("good.dll")]);
    assert_eq!(fs::read(out_dir.join("good.dll")).unwrap(), b"clean-dll");
}

#[test]
fn runtime_status_detects_corruption_and_remove_cleans_cache() {
    let tmp = tempfile::tempdir().unwrap();
    assert_eq!(resolve_languages_dir(Some(tmp.path())), tmp.path());

    // Empty or whitespace-only explicit lang_dir must never resolve to CWD ("").
    let from_empty = resolve_languages_dir(Some(Path::new("")));
    let from_ws = resolve_languages_dir(Some(Path::new("   ")));
    assert!(!from_empty.as_os_str().is_empty());
    assert_eq!(from_empty, resolve_languages_dir(None));
    assert_eq!(from_ws, resolve_languages_dir(None));

    if std::env::var_os("PDF2CSV_LANG_DIR")
        .and_then(|v| v.into_string().ok())
        .is_none_or(|s| s.trim().is_empty())
        && std::env::var_os("DOCRECAST_LANG_DIR")
            .and_then(|v| v.into_string().ok())
            .is_none_or(|s| s.trim().is_empty())
    {
        let default_dir = resolve_languages_dir(None);
        assert!(
            default_dir.ends_with(Path::new("pdf-to-csv-table-extractor-rust").join("languages"))
        );
    }

    let initial = get_runtime_status(Some(tmp.path()));
    assert_eq!(initial.len(), 2);
    assert!(
        initial
            .iter()
            .all(|s| !s.installed && s.sha256_ok.is_none())
    );

    let pdfium_entry = initial
        .iter()
        .find(|s| s.kind == RuntimeKind::Pdfium)
        .unwrap();
    let ort_entry = initial
        .iter()
        .find(|s| s.kind == RuntimeKind::OnnxRuntime)
        .unwrap();

    fs::create_dir_all(pdfium_entry.path.parent().unwrap()).unwrap();
    fs::create_dir_all(ort_entry.path.parent().unwrap()).unwrap();
    fs::write(&pdfium_entry.path, b"corrupt-pdfium").unwrap();
    fs::write(&ort_entry.path, b"corrupt-ort").unwrap();

    let after_write = get_runtime_status(Some(tmp.path()));
    for st in &after_write {
        if !st.override_active {
            assert!(st.installed);
            assert_eq!(st.sha256_ok, Some(false));
            assert!(st.size_bytes.unwrap() > 0);
        }
    }

    let err = ensure_ort_library(Some(tmp.path()), OrtRuntimeVariant::Cpu, Some(true)).unwrap_err();
    assert!(matches!(err, PdfToCsvError::OfflineBlocked(_)));

    let removed = remove_runtimes(Some(tmp.path())).unwrap();
    assert_eq!(removed.len(), 2);
    assert!(!pdfium_entry.path.exists());
    assert!(!ort_entry.path.exists());
    assert!(remove_runtimes(Some(tmp.path())).unwrap().is_empty());
}

#[test]
fn hardware_auto_stays_conservative_and_threads_scale_with_workers() {
    assert!(detect_available_cpus() >= 1);
    assert!(compute_ort_intra_threads(1, 8) >= 4);
    assert!(compute_ort_intra_threads(4, 8) <= 2);
    assert_eq!(compute_ort_intra_threads(1, 16), 8);
    assert_eq!(compute_ort_intra_threads(1, 2), 2);
    assert_eq!(compute_ort_intra_threads(0, 8), 4);
    assert_eq!(compute_ort_intra_threads(1, 0), 1);

    let acc = resolve_accelerator(DeviceMode::Cpu, 0, true, None).unwrap();
    assert_eq!(acc.resolved_device, DeviceMode::Cpu);
    assert_eq!(acc.onnx_primary_provider, CPU_EP);
    assert!(!acc.use_gpu());

    let empty = tempfile::tempdir().unwrap();
    let report = probe_hardware(Some(empty.path()));
    assert!(report.available_cpus >= 1);
    if !report.cuda_available && !report.rocm_available {
        assert_eq!(report.recommended_device, DeviceMode::Cpu);
    } else if report.cuda_available {
        assert_eq!(report.gpu_vendor, "nvidia");
        assert!(!report.gpu_names.is_empty());
    } else {
        assert_eq!(report.gpu_vendor, "amd");
        assert!(!report.gpu_names.is_empty());
    }

    let auto_acc = resolve_accelerator_with_offline(
        DeviceMode::Auto,
        0,
        false,
        Some(empty.path()),
        Some(true),
    )
    .unwrap();
    assert_eq!(auto_acc.resolved_device, DeviceMode::Cpu);

    // Offline cold-host explicit GPU request fails strictly without creating runtime/ or downloading.
    let strict_offline_cuda =
        resolve_accelerator_with_offline(DeviceMode::Cuda, 0, true, Some(empty.path()), Some(true))
            .unwrap_err();
    assert!(matches!(strict_offline_cuda, PdfToCsvError::Runtime(_)));
    assert!(strict_offline_cuda.to_string().contains("CUDA"));
    assert!(!empty.path().join("runtime").exists());

    if let Some(active) = active_ort_dylib_path() {
        assert!(active.is_file());
    }
}

#[test]
fn hardware_routing_covers_cuda_rocm_coreml_directml_and_strict_bounds() {
    let cpu_only = make_report(&[CPU_EP], &[], &[]);
    let auto_cpu = resolve_accelerator_with_report(DeviceMode::Auto, 0, false, &cpu_only).unwrap();
    assert_eq!(auto_cpu.resolved_device, DeviceMode::Cpu);
    assert_eq!(auto_cpu.onnx_providers, vec![CPU_EP]);
    assert!(auto_cpu.warnings.is_empty());

    // CUDA auto + explicit gpu_id
    let cuda_rep = make_report(
        &[CUDA_EP, CPU_EP],
        &["cuda"],
        &["NVIDIA RTX 4090", "NVIDIA RTX 4080"],
    );
    let auto_cuda = resolve_accelerator_with_report(DeviceMode::Auto, 1, false, &cuda_rep).unwrap();
    assert_eq!(auto_cuda.resolved_device, DeviceMode::Cuda);
    assert_eq!(auto_cuda.gpu_id, 1);
    assert_eq!(auto_cuda.onnx_primary_provider, CUDA_EP);
    assert!(auto_cuda.use_gpu());

    // gpu_id out of range
    let single_gpu = make_report(&[CUDA_EP, CPU_EP], &["cuda"], &["NVIDIA RTX 4090"]);
    let bad_gpu_strict =
        resolve_accelerator_with_report(DeviceMode::Cuda, 2, true, &single_gpu).unwrap_err();
    assert!(matches!(bad_gpu_strict, PdfToCsvError::InvalidConfig(_)));
    let bad_gpu_fallback =
        resolve_accelerator_with_report(DeviceMode::Cuda, 2, false, &single_gpu).unwrap();
    assert_eq!(bad_gpu_fallback.resolved_device, DeviceMode::Cuda);
    assert_eq!(bad_gpu_fallback.gpu_id, 0);
    assert!(
        bad_gpu_fallback
            .warnings
            .iter()
            .any(|w| w.contains("out of range"))
    );

    // ROCm via MIGraphX and legacy ROCMExecutionProvider
    let migraphx_rep = make_report(
        &[MIGRAPHX_EP, CPU_EP],
        &["migraphx"],
        &["AMD Radeon RX 7900 XTX"],
    );
    let auto_rocm =
        resolve_accelerator_with_report(DeviceMode::Auto, 0, false, &migraphx_rep).unwrap();
    assert_eq!(auto_rocm.resolved_device, DeviceMode::Rocm);
    assert_eq!(auto_rocm.onnx_primary_provider, MIGRAPHX_EP);

    let legacy_rocm_rep = make_report(&[ROCM_EP, CPU_EP], &["rocm"], &[]);
    let explicit_rocm =
        resolve_accelerator_with_report(DeviceMode::Rocm, 0, true, &legacy_rocm_rep).unwrap();
    assert_eq!(explicit_rocm.resolved_device, DeviceMode::Rocm);
    assert_eq!(explicit_rocm.onnx_primary_provider, ROCM_EP);

    // CoreML & DirectML stay off under Auto, activate only when explicitly requested
    let coreml_rep = make_report(&[COREML_EP, CPU_EP], &["coreml"], &[]);
    let auto_coreml =
        resolve_accelerator_with_report(DeviceMode::Auto, 0, false, &coreml_rep).unwrap();
    assert_eq!(auto_coreml.resolved_device, DeviceMode::Cpu);
    let exp_coreml =
        resolve_accelerator_with_report(DeviceMode::CoreMl, 0, true, &coreml_rep).unwrap();
    assert_eq!(exp_coreml.resolved_device, DeviceMode::CoreMl);
    assert_eq!(exp_coreml.onnx_primary_provider, COREML_EP);

    let dml_rep = make_report(&[DIRECTML_EP, CPU_EP], &["directml"], &[]);
    let auto_dml = resolve_accelerator_with_report(DeviceMode::Auto, 0, false, &dml_rep).unwrap();
    assert_eq!(auto_dml.resolved_device, DeviceMode::Cpu);
    let exp_dml = resolve_accelerator_with_report(DeviceMode::DirectMl, 0, true, &dml_rep).unwrap();
    assert_eq!(exp_dml.resolved_device, DeviceMode::DirectMl);
    assert_eq!(exp_dml.onnx_primary_provider, DIRECTML_EP);

    // Unavailable EP: fallback vs strict error
    let fb_cuda = resolve_accelerator_with_report(DeviceMode::Cuda, 0, false, &cpu_only).unwrap();
    assert_eq!(fb_cuda.resolved_device, DeviceMode::Cpu);
    assert!(!fb_cuda.warnings.is_empty());
    let strict_cuda =
        resolve_accelerator_with_report(DeviceMode::Cuda, 0, true, &cpu_only).unwrap_err();
    assert!(matches!(strict_cuda, PdfToCsvError::Runtime(_)));

    let strict_rocm =
        resolve_accelerator_with_report(DeviceMode::Rocm, 0, true, &cpu_only).unwrap_err();
    assert!(matches!(strict_rocm, PdfToCsvError::Runtime(_)));

    // EP compiled feature missing despite ORT provider present
    let uncompiled_cuda = make_report(&[CUDA_EP, CPU_EP], &[], &[]);
    let missing_feat_err =
        resolve_accelerator_with_report(DeviceMode::Cuda, 0, true, &uncompiled_cuda).unwrap_err();
    assert!(matches!(missing_feat_err, PdfToCsvError::Runtime(_)));
    assert!(missing_feat_err.to_string().contains("--features cuda"));

    let hints = gpu_install_hints();
    assert!(hints["cuda"].contains("cuda"));
    assert!(hints["rocm"].contains("migraphx"));
    assert!(hints["coreml"].contains("coreml"));
    assert!(hints["directml"].contains("directml"));

    // CoreML & DirectML unavailable errors include actionable hints and fail strictly.
    let strict_coreml =
        resolve_accelerator_with_report(DeviceMode::CoreMl, 0, true, &cpu_only).unwrap_err();
    assert!(matches!(strict_coreml, PdfToCsvError::Runtime(_)));
    assert!(strict_coreml.to_string().contains("--features coreml"));

    let strict_dml =
        resolve_accelerator_with_report(DeviceMode::DirectMl, 0, true, &cpu_only).unwrap_err();
    assert!(matches!(strict_dml, PdfToCsvError::Runtime(_)));
    assert!(strict_dml.to_string().contains("--features directml"));
}

#[test]
#[ignore = "hits live GitHub release URLs to verify pinned Linux x64 PDFium & ORT SHA-256 and dlopen"]
fn live_runtime_download_verify_and_ort_init_smoke() {
    let tmp = tempfile::tempdir().unwrap();

    let pdfium_path = ensure_pdfium_library(Some(tmp.path()), Some(false)).unwrap();
    assert!(pdfium_path.is_file());

    let ort_path =
        ensure_ort_library(Some(tmp.path()), OrtRuntimeVariant::Cpu, Some(false)).unwrap();
    assert!(ort_path.is_file());

    let statuses = get_runtime_status(Some(tmp.path()));
    assert!(
        statuses
            .iter()
            .all(|s| s.installed && s.sha256_ok == Some(true))
    );

    // Cached libraries succeed even with offline mode enforced.
    assert_eq!(
        ensure_pdfium_library(Some(tmp.path()), Some(true)).unwrap(),
        pdfium_path
    );
    assert_eq!(
        ensure_ort_library(Some(tmp.path()), OrtRuntimeVariant::Cpu, Some(true)).unwrap(),
        ort_path
    );

    init_ort_once(Some(tmp.path()), OrtRuntimeVariant::Cpu).unwrap();
    // Second call is an idempotent no-op.
    init_ort_once(Some(tmp.path()), OrtRuntimeVariant::Cpu).unwrap();
    assert!(active_ort_dylib_path().is_some_and(|p| p.is_file()));

    let hw = probe_hardware(Some(tmp.path()));
    eprintln!(
        "Live ORT probe: version={:?}, providers={:?}",
        hw.onnxruntime_version, hw.onnxruntime_providers
    );
    assert!(hw.onnxruntime_installed);
    assert!(hw.onnxruntime_providers.iter().any(|p| p == CPU_EP));
}

#[cfg(feature = "ort-bridge")]
#[test]
fn ort_bridge_returns_same_static_environment_or_offline_blocked() {
    let tmp = tempfile::tempdir().unwrap();
    let assert_consistent = |lang_dir: Option<&Path>| {
        let first = pdf_table_extractor::runtime::__ensure_ort_environment(
            lang_dir,
            OrtRuntimeVariant::Cpu,
            Some(true),
        );
        let second = pdf_table_extractor::runtime::__ensure_ort_environment(
            lang_dir,
            OrtRuntimeVariant::Cpu,
            Some(true),
        );
        match (first, second) {
            (Ok(env1), Ok(env2)) => {
                assert!(std::ptr::eq(env1, env2));
            }
            (Err(err1), Err(err2)) => {
                assert!(matches!(err1, PdfToCsvError::OfflineBlocked(_)));
                assert!(matches!(err2, PdfToCsvError::OfflineBlocked(_)));
            }
            (first, second) => {
                panic!(
                    "inconsistent __ensure_ort_environment results under offline mode: first_ok={}, second_ok={}",
                    first.is_ok(),
                    second.is_ok()
                );
            }
        }
    };

    assert_consistent(Some(tmp.path()));
    assert_consistent(None);
}
