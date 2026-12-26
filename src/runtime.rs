//! Dynamic native runtime (`libpdfium` and `libonnxruntime`) download, SHA-256 verification, caching, and initialization.

use std::collections::HashMap;
use std::ffi::CStr;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::str::FromStr;
use std::sync::{Mutex, OnceLock};

use etcetera::BaseStrategy;
use flate2::read::GzDecoder;
use tempfile::NamedTempFile;

use crate::download::{
    acquire_path_lock, download_verified_https_with_options_unlocked, is_offline_mode, sha256_file,
};
use crate::error::{PdfToCsvError, Result};

const MAX_ARCHIVE_ENTRIES: usize = 4096;
const EXTRACT_CHUNK_BYTES: usize = 64 * 1024;
const MAX_PDFIUM_ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PDFIUM_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ORT_CPU_ARCHIVE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ORT_CPU_UNCOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
const MAX_ORT_GPU_ARCHIVE_BYTES: u64 = 600 * 1024 * 1024;
const MAX_ORT_GPU_UNCOMPRESSED_BYTES: u64 = 1024 * 1024 * 1024;

/// Native runtime shared library category managed under `<lang_dir>/runtime/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    Pdfium,
    OnnxRuntime,
}

impl RuntimeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pdfium => "pdfium",
            Self::OnnxRuntime => "onnxruntime",
        }
    }
}

impl fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// ONNX Runtime binary build variant cached by [`ensure_ort_library`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrtRuntimeVariant {
    #[default]
    Cpu,
    Cuda,
    Migraphx,
}

impl OrtRuntimeVariant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Migraphx => "migraphx",
        }
    }
}

impl fmt::Display for OrtRuntimeVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OrtRuntimeVariant {
    type Err = PdfToCsvError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "migraphx" | "rocm" => Ok(Self::Migraphx),
            other => Err(PdfToCsvError::InvalidConfig(format!(
                "unsupported ORT runtime variant {other:?}; expected 'cpu', 'cuda', or 'migraphx'"
            ))),
        }
    }
}

/// Cache, size, integrity, and env-override status for one native runtime library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeStatus {
    pub kind: RuntimeKind,
    pub path: PathBuf,
    pub installed: bool,
    pub size_bytes: Option<u64>,
    pub sha256_ok: Option<bool>,
    pub override_active: bool,
}

#[derive(Clone, Copy)]
struct PdfiumSpec {
    url: &'static str,
    archive_sha256: &'static str,
    member_path: &'static str,
    lib_name: &'static str,
    lib_sha256: &'static str,
}

#[derive(Clone, Copy)]
struct OrtSpec {
    variant: OrtRuntimeVariant,
    url: &'static str,
    archive_sha256: &'static str,
    member_path: &'static str,
    /// `(archive_member_path, destination_filename, pinned_sha256)`.
    companions: &'static [(&'static str, &'static str, &'static str)],
    lib_name: &'static str,
    lib_sha256: &'static str,
    max_archive_bytes: u64,
    max_uncompressed_bytes: u64,
}

const PDFIUM_LINUX_X64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-linux-x64.tgz",
    archive_sha256: "0b43f405477cf2cfc4dbff06905093c3309756c6bca1fb9da99234a2ca97fed2",
    member_path: "lib/libpdfium.so",
    lib_name: "libpdfium.so",
    lib_sha256: "7670b3c597b02dfa3f98b23b49c3bb52536312f1ea686b739321731b6011f5a9",
};

const PDFIUM_LINUX_ARM64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-linux-arm64.tgz",
    archive_sha256: "0e6f90dccbc6b81fd5d7106abaf164c4222178f024c204d00d526b60fd2ad535",
    member_path: "lib/libpdfium.so",
    lib_name: "libpdfium.so",
    lib_sha256: "9d00f11a0b27d6860aadd6301c4d18c03d455a2d149f0fbef9dccdb9fb2f19f5",
};

const PDFIUM_MAC_ARM64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-mac-arm64.tgz",
    archive_sha256: "336219e80580b93c6523f44db7dc1de59cc497b13a7390ddac84223f68ca162b",
    member_path: "lib/libpdfium.dylib",
    lib_name: "libpdfium.dylib",
    lib_sha256: "1c5326c2ebf250026715c696ca7a391955028cf34312170ed9cf4d904382e59b",
};

const PDFIUM_MAC_X64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-mac-x64.tgz",
    archive_sha256: "841ecac278cdd46288dd065873522cf72f3996560d8978f473d336f01d59942c",
    member_path: "lib/libpdfium.dylib",
    lib_name: "libpdfium.dylib",
    lib_sha256: "3653e54d1348cd6024e6d8031f31c0fb33885ad80d4ae9fdf3447a4b366f5a1e",
};

const PDFIUM_WIN_X64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-win-x64.tgz",
    archive_sha256: "739a57d597d864297909cc40a2411eba728490c76a0fa25e3ea299c7f6b07020",
    member_path: "bin/pdfium.dll",
    lib_name: "pdfium.dll",
    lib_sha256: "d42c452a4cf8ca19a87e9c659d4e05035be742c21696ac13431cf73ac1bbf14b",
};

const PDFIUM_WIN_ARM64: PdfiumSpec = PdfiumSpec {
    url: "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8066/pdfium-win-arm64.tgz",
    archive_sha256: "5d04b6d0281e78613ef836dea2e0fefe6831f3ae92b3573e8fdf55330de67d3d",
    member_path: "bin/pdfium.dll",
    lib_name: "pdfium.dll",
    lib_sha256: "6742bf441a0333fa5a796abe9f8ce0b23e51400a826255947f279038dfabe7d2",
};

const ORT_SPECS: &[(&str, &str, OrtSpec)] = &[
    (
        "linux",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cpu,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-linux-x64-1.31.1.tgz",
            archive_sha256: "c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9",
            member_path: "onnxruntime-linux-x64-1.31.1/lib/libonnxruntime.so.1.31.1",
            companions: &[(
                "onnxruntime-linux-x64-1.31.1/lib/libonnxruntime_providers_shared.so",
                "libonnxruntime_providers_shared.so",
                "086ec1d5388f64153d9c63470d126693db9a182c8ce236d3a1119068471b8a0d",
            )],
            lib_name: "libonnxruntime.so",
            lib_sha256: "a96f132e5eb5ca04e23a7d2fc1078fb95aa591e8d71d0f237702ece3a1e0f4ea",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "linux",
        "aarch64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cpu,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-linux-aarch64-1.31.1.tgz",
            archive_sha256: "5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78",
            member_path: "onnxruntime-linux-aarch64-1.31.1/lib/libonnxruntime.so.1.31.1",
            companions: &[(
                "onnxruntime-linux-aarch64-1.31.1/lib/libonnxruntime_providers_shared.so",
                "libonnxruntime_providers_shared.so",
                "3b6be288fbfb7dff8770d08a23defdde18e8f7e0f5a2b344a0e5e238c999ea88",
            )],
            lib_name: "libonnxruntime.so",
            lib_sha256: "7e17c55d675be73f67a218dbecb55522395f61dafb3da03ebc7ade56a4c2f813",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "macos",
        "aarch64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cpu,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-osx-arm64-1.31.1.tgz",
            archive_sha256: "2e1344a1926ee50eb25b38153cb6992c3567515aef0e677a1a520a1798896d6f",
            member_path: "onnxruntime-osx-arm64-1.31.1/lib/libonnxruntime.1.31.1.dylib",
            companions: &[],
            lib_name: "libonnxruntime.dylib",
            lib_sha256: "17500d6b1e37e70f43a2c57d94233a1bc29fbcb297be0a5f8c7c13184f3307ba",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "macos",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cpu,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-osx-x86_64-1.23.2.tgz",
            archive_sha256: "d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6",
            member_path: "onnxruntime-osx-x86_64-1.23.2/lib/libonnxruntime.1.23.2.dylib",
            companions: &[],
            lib_name: "libonnxruntime.dylib",
            lib_sha256: "8c9c78de65ea3786f987c0d980e9c1b13a3a5fbc6b3e2965ba05b450e6e4c054",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "windows",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cpu,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-win-x64-1.31.1.zip",
            archive_sha256: "5869e26bb25314375f2d5ef1877e3ea06b1543d6c710e6e4a1ec2f7177ab4b2c",
            member_path: "onnxruntime-win-x64-1.31.1/lib/onnxruntime.dll",
            companions: &[(
                "onnxruntime-win-x64-1.31.1/lib/onnxruntime_providers_shared.dll",
                "onnxruntime_providers_shared.dll",
                "8cea20be64259950cda8643af0ed42c2a424400fc3bb9bb29f9a35cee6b3419f",
            )],
            lib_name: "onnxruntime.dll",
            lib_sha256: "cb2fa518b18356617f6f9f460c012501da2819ec7e5c1d80bd8f5de20492db0c",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "linux",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cuda,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-linux-x64-gpu_cuda12-1.31.1.tgz",
            archive_sha256: "57cd51f677eca19a269cdba31b0c16c15d73a8feea41f170aa8b750447ab1f70",
            member_path: "onnxruntime-linux-x64-gpu_cuda12-1.31.1/lib/libonnxruntime.so.1.31.1",
            companions: &[
                (
                    "onnxruntime-linux-x64-gpu_cuda12-1.31.1/lib/libonnxruntime_providers_shared.so",
                    "libonnxruntime_providers_shared.so",
                    "c6a12593396095f5670160e284c35d1700b7708cf3037b7042e2a5200ccae772",
                ),
                (
                    "onnxruntime-linux-x64-gpu_cuda12-1.31.1/lib/libonnxruntime_providers_cuda.so",
                    "libonnxruntime_providers_cuda.so",
                    "426458115e95ca3e8f0d3a954d068582db5b12858cb8be4ba8e555a43a8a41d2",
                ),
                (
                    "onnxruntime-linux-x64-gpu_cuda12-1.31.1/lib/libonnxruntime_providers_tensorrt.so",
                    "libonnxruntime_providers_tensorrt.so",
                    "b7f14ea4952f6e793831f65d98884f62cdd8f97d7ab18bf2ed4a69d79e6b9779",
                ),
            ],
            lib_name: "libonnxruntime.so",
            lib_sha256: "2725f9a3eaa5bf53fa4a88bcd4826930c79bda1819f2b9c66c094b27d49518ec",
            max_archive_bytes: MAX_ORT_GPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_GPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "windows",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Cuda,
            url: "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-win-x64-gpu_cuda12-1.31.1.zip",
            archive_sha256: "5cbf65edc93dc7bb3296249b1b6e1b2228e575902af64d6163d0da2103cef9d5",
            member_path: "onnxruntime-win-x64-gpu_cuda12-1.31.1/lib/onnxruntime.dll",
            companions: &[
                (
                    "onnxruntime-win-x64-gpu_cuda12-1.31.1/lib/onnxruntime_providers_shared.dll",
                    "onnxruntime_providers_shared.dll",
                    "05c836c1f75858ffa034823cf227335014f02a7297fd273dbd5d487f5262c87b",
                ),
                (
                    "onnxruntime-win-x64-gpu_cuda12-1.31.1/lib/onnxruntime_providers_cuda.dll",
                    "onnxruntime_providers_cuda.dll",
                    "8629b290bc1a2c8877f0ae794baef861c0f7b964a982cdfd5e90ee1bc01a33ee",
                ),
                (
                    "onnxruntime-win-x64-gpu_cuda12-1.31.1/lib/onnxruntime_providers_tensorrt.dll",
                    "onnxruntime_providers_tensorrt.dll",
                    "9f59d0bca38879490389f0d74087ffe1a5eb055a36c7a77bea1c3b2512bb8062",
                ),
            ],
            lib_name: "onnxruntime.dll",
            lib_sha256: "51c002601f22ecb7089931565b8908cd7c155d7bf8f8cffe21336835da861d07",
            max_archive_bytes: MAX_ORT_GPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_GPU_UNCOMPRESSED_BYTES,
        },
    ),
    (
        "linux",
        "x86_64",
        OrtSpec {
            variant: OrtRuntimeVariant::Migraphx,
            url: "https://files.pythonhosted.org/packages/9c/b7/7946bd996b95c859162ccd76c7e1e3f01e3627e5bf06a3ae1bf288fe89bd/onnxruntime_migraphx-1.27.1-cp312-cp312-manylinux_2_34_x86_64.whl",
            archive_sha256: "089c992442b6bff9f7786173ce6a31db111b104ae66be34d5467593951d905a4",
            member_path: "onnxruntime/capi/libonnxruntime.so.1.27.1",
            companions: &[
                (
                    "onnxruntime/capi/libonnxruntime_providers_shared.so",
                    "libonnxruntime_providers_shared.so",
                    "98cc35d20a8701b425d3b51ebbbd9186744c9abcec5d2270879f6c165a735228",
                ),
                (
                    "onnxruntime/capi/libonnxruntime_providers_migraphx.so",
                    "libonnxruntime_providers_migraphx.so",
                    "f3675ea398cf58f4926e25b42871682e0b0fc4948c046047bbd362842de15c4e",
                ),
            ],
            lib_name: "libonnxruntime.so",
            lib_sha256: "9364e82a085a7ade66ebe46dd5d21700cdafa0da856ff23744dc4049bf157d59",
            max_archive_bytes: MAX_ORT_CPU_ARCHIVE_BYTES,
            max_uncompressed_bytes: MAX_ORT_CPU_UNCOMPRESSED_BYTES,
        },
    ),
];

fn pdfium_spec_for(os: &str, arch: &str) -> Option<PdfiumSpec> {
    match (os, arch) {
        ("linux", "x86_64") => Some(PDFIUM_LINUX_X64),
        ("linux", "aarch64") => Some(PDFIUM_LINUX_ARM64),
        ("macos", "aarch64") => Some(PDFIUM_MAC_ARM64),
        ("macos", "x86_64") => Some(PDFIUM_MAC_X64),
        ("windows", "x86_64") => Some(PDFIUM_WIN_X64),
        ("windows", "aarch64") => Some(PDFIUM_WIN_ARM64),
        _ => None,
    }
}

fn ort_spec_for(os: &str, arch: &str, variant: OrtRuntimeVariant) -> Option<OrtSpec> {
    ORT_SPECS
        .iter()
        .find(|&&(o, a, s)| o == os && a == arch && s.variant == variant)
        .map(|&(_, _, s)| s)
}

pub(crate) fn expand_user_path(raw: &Path) -> PathBuf {
    let raw_str = raw.to_string_lossy();
    if raw_str == "~"
        && let Ok(home) = etcetera::home_dir()
    {
        return home;
    }
    if let Some(rest) = raw_str
        .strip_prefix("~/")
        .or_else(|| raw_str.strip_prefix("~\\"))
        && let Ok(home) = etcetera::home_dir()
    {
        return home.join(rest);
    }
    raw.to_path_buf()
}

/// Resolve the root cache directory for language packs, models, and downloaded runtimes.
///
/// Precedence: explicit non-empty `lang_dir` > `PDF2CSV_LANG_DIR` > `DOCRECAST_LANG_DIR` >
/// XDG data directory (`$XDG_DATA_HOME` or platform data dir) +
/// `pdf-to-csv-table-extractor-rust/languages`.
pub fn resolve_languages_dir(lang_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = lang_dir
        && !dir.to_string_lossy().trim().is_empty()
    {
        return expand_user_path(dir);
    }
    for env_var in ["PDF2CSV_LANG_DIR", "DOCRECAST_LANG_DIR"] {
        if let Ok(env_dir) = std::env::var(env_var) {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return expand_user_path(Path::new(trimmed));
            }
        }
    }
    let data_base = if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        expand_user_path(Path::new(xdg.trim()))
    } else if let Ok(strategy) = etcetera::choose_base_strategy() {
        strategy.data_dir()
    } else if let Ok(home) = etcetera::home_dir() {
        home.join(".local").join("share")
    } else {
        std::env::temp_dir()
    };
    data_base
        .join("pdf-to-csv-table-extractor-rust")
        .join("languages")
}

/// Return `<lang_dir>/runtime`, where cached PDFium and ONNX Runtime binaries live.
pub fn get_runtime_dir(lang_dir: Option<&Path>) -> PathBuf {
    resolve_languages_dir(lang_dir).join("runtime")
}

fn default_lib_name(kind: RuntimeKind) -> &'static str {
    match (kind, std::env::consts::OS) {
        (RuntimeKind::Pdfium, "windows") => "pdfium.dll",
        (RuntimeKind::Pdfium, "macos") => "libpdfium.dylib",
        (RuntimeKind::Pdfium, _) => "libpdfium.so",
        (RuntimeKind::OnnxRuntime, "windows") => "onnxruntime.dll",
        (RuntimeKind::OnnxRuntime, "macos") => "libonnxruntime.dylib",
        (RuntimeKind::OnnxRuntime, _) => "libonnxruntime.so",
    }
}

pub(crate) fn env_override_path(var_name: &str) -> Option<PathBuf> {
    std::env::var(var_name)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(|s| expand_user_path(Path::new(&s)))
}

fn normalize_archive_rel_path(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(PdfToCsvError::Security(format!(
            "unsafe empty or NUL archive entry path: {raw:?}"
        )));
    }
    if raw.starts_with('/')
        || raw.starts_with('\\')
        || (raw.len() >= 2 && raw.as_bytes()[1] == b':')
    {
        return Err(PdfToCsvError::Security(format!(
            "unsafe absolute archive entry path: {raw:?}"
        )));
    }
    let mut parts = Vec::new();
    for seg in raw.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                return Err(PdfToCsvError::Security(format!(
                    "archive entry path escapes extraction root: {raw:?}"
                )));
            }
            clean => parts.push(clean),
        }
    }
    if parts.is_empty() {
        return Err(PdfToCsvError::Security(format!(
            "archive entry resolves to empty relative path: {raw:?}"
        )));
    }
    Ok(parts.join("/"))
}

fn validate_dest_filename(dest_name: &str) -> Result<&Path> {
    let p = Path::new(dest_name);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(p),
        _ => Err(PdfToCsvError::Security(format!(
            "unsafe destination filename for extracted runtime member: {dest_name:?}"
        ))),
    }
}

enum ArchiveFormat {
    Tgz,
    Zip,
}

fn detect_archive_format(archive_path: &Path) -> Result<ArchiveFormat> {
    let mut file = File::open(archive_path)?;
    let mut magic = [0u8; 4];
    let n = file.read(&mut magic)?;
    if n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        return Ok(ArchiveFormat::Tgz);
    }
    if n >= 4 && magic[0] == b'P' && magic[1] == b'K' && (magic[2] == 3 || magic[2] == 5) {
        return Ok(ArchiveFormat::Zip);
    }
    let lower = archive_path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".tgz") || lower.ends_with(".tar.gz") {
        Ok(ArchiveFormat::Tgz)
    } else if lower.ends_with(".zip") || lower.ends_with(".whl") {
        Ok(ArchiveFormat::Zip)
    } else {
        Err(PdfToCsvError::Runtime(format!(
            "unrecognized runtime archive format: {}",
            archive_path.display()
        )))
    }
}

fn set_executable_if_unix(file: &File) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o755))?;
    }
    #[cfg(not(unix))]
    let _ = file;
    Ok(())
}

fn stage_reader_to_temp(
    reader: &mut impl Read,
    dest_dir: &Path,
    cumulative_bytes: &mut u64,
    max_uncompressed_bytes: u64,
    label: &str,
) -> Result<NamedTempFile> {
    let mut tmp = NamedTempFile::new_in(dest_dir)?;
    let mut buf = [0u8; EXTRACT_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        *cumulative_bytes = cumulative_bytes.saturating_add(n as u64);
        if *cumulative_bytes > max_uncompressed_bytes {
            return Err(PdfToCsvError::Security(format!(
                "archive member {label:?} exceeded uncompressed limit ({max_uncompressed_bytes} bytes)"
            )));
        }
        tmp.write_all(&buf[..n])?;
    }
    tmp.as_file().sync_all()?;
    set_executable_if_unix(tmp.as_file())?;
    Ok(tmp)
}

/// Safely extract specific regular-file members (`(archive_member_path, dest_filename)`)
/// from a `.tgz` or `.zip`/`.whl` archive into `dest_dir`, rejecting path traversal,
/// symlinks at target paths, excessive entries, and uncompressed size bombs.
pub fn extract_runtime_members_from_archive(
    archive_path: &Path,
    dest_dir: &Path,
    expected_members: &[(&str, &str)],
    max_uncompressed_bytes: u64,
) -> Result<Vec<PathBuf>> {
    if expected_members.is_empty() {
        return Ok(Vec::new());
    }
    let mut target_map = HashMap::with_capacity(expected_members.len());
    for &(member, dest_name) in expected_members {
        let norm_member = normalize_archive_rel_path(member)?;
        let clean_dest = validate_dest_filename(dest_name)?;
        target_map.insert(norm_member, dest_dir.join(clean_dest));
    }

    let created_dest_dir = !dest_dir.exists();
    fs::create_dir_all(dest_dir)?;

    let res = extract_members_inner(
        archive_path,
        dest_dir,
        &target_map,
        expected_members,
        max_uncompressed_bytes,
    );
    if res.is_err() && created_dest_dir {
        let _ = fs::remove_dir(dest_dir);
    }
    res
}

fn extract_members_inner(
    archive_path: &Path,
    dest_dir: &Path,
    target_map: &HashMap<String, PathBuf>,
    expected_order: &[(&str, &str)],
    max_uncompressed_bytes: u64,
) -> Result<Vec<PathBuf>> {
    let mut staged: HashMap<String, (NamedTempFile, PathBuf)> =
        HashMap::with_capacity(target_map.len());
    let mut cumulative_bytes: u64 = 0;

    match detect_archive_format(archive_path)? {
        ArchiveFormat::Tgz => {
            let file = File::open(archive_path)?;
            let gz = GzDecoder::new(BufReader::new(file));
            let mut archive = tar::Archive::new(gz);
            let mut count = 0usize;
            for entry_res in archive.entries()? {
                count += 1;
                if count > MAX_ARCHIVE_ENTRIES {
                    return Err(PdfToCsvError::Security(format!(
                        "runtime archive exceeded maximum entry count ({MAX_ARCHIVE_ENTRIES})"
                    )));
                }
                let mut entry = entry_res?;
                let raw_name = entry.path()?.to_string_lossy().into_owned();
                if entry.header().entry_type().is_dir() && (raw_name == "./" || raw_name == ".") {
                    continue;
                }
                let norm = normalize_archive_rel_path(&raw_name)?;
                if let Some(final_path) = target_map.get(&norm) {
                    if !entry.header().entry_type().is_file() {
                        return Err(PdfToCsvError::Security(format!(
                            "expected regular file for runtime member {norm:?}, found non-regular entry"
                        )));
                    }
                    let tmp = stage_reader_to_temp(
                        &mut entry,
                        dest_dir,
                        &mut cumulative_bytes,
                        max_uncompressed_bytes,
                        &norm,
                    )?;
                    staged.insert(norm, (tmp, final_path.clone()));
                }
            }
        }
        ArchiveFormat::Zip => {
            let file = File::open(archive_path)?;
            let mut zip = zip::ZipArchive::new(BufReader::new(file))
                .map_err(|err| PdfToCsvError::Runtime(format!("invalid zip archive: {err}")))?;
            if zip.len() > MAX_ARCHIVE_ENTRIES {
                return Err(PdfToCsvError::Security(format!(
                    "runtime zip archive exceeded maximum entry count ({MAX_ARCHIVE_ENTRIES})"
                )));
            }
            let mut total_declared: u64 = 0;
            let mut matched_indices: Vec<(usize, String, PathBuf)> = Vec::new();
            for idx in 0..zip.len() {
                let entry = zip.by_index(idx).map_err(|err| {
                    PdfToCsvError::Runtime(format!("failed reading zip entry {idx}: {err}"))
                })?;
                let raw_name = entry
                    .name()
                    .map_err(|err| {
                        PdfToCsvError::Security(format!("invalid archive entry name in zip: {err}"))
                    })?
                    .into_owned();
                let norm = normalize_archive_rel_path(&raw_name)?;
                if let Some(final_path) = target_map.get(&norm) {
                    if entry.is_dir() || entry.is_symlink() {
                        return Err(PdfToCsvError::Security(format!(
                            "expected regular file for runtime member {norm:?}, found directory or symlink"
                        )));
                    }
                    total_declared = total_declared.saturating_add(entry.size());
                    if total_declared > max_uncompressed_bytes {
                        return Err(PdfToCsvError::Security(format!(
                            "runtime zip archive declared size exceeds limit ({max_uncompressed_bytes} bytes)"
                        )));
                    }
                    matched_indices.push((idx, norm, final_path.clone()));
                }
            }
            for (idx, norm, final_path) in matched_indices {
                let mut entry = zip.by_index(idx).map_err(|err| {
                    PdfToCsvError::Runtime(format!("failed opening zip entry {norm:?}: {err}"))
                })?;
                let tmp = stage_reader_to_temp(
                    &mut entry,
                    dest_dir,
                    &mut cumulative_bytes,
                    max_uncompressed_bytes,
                    &norm,
                )?;
                staged.insert(norm, (tmp, final_path));
            }
        }
    }

    let mut ordered_keys = Vec::with_capacity(expected_order.len());
    for &(member, _) in expected_order {
        let norm = normalize_archive_rel_path(member)?;
        if !staged.contains_key(&norm) {
            return Err(PdfToCsvError::Runtime(format!(
                "runtime archive {} missing expected member {norm:?}",
                archive_path.display()
            )));
        }
        ordered_keys.push(norm);
    }

    let mut persisted = Vec::with_capacity(ordered_keys.len());
    for key in ordered_keys {
        if let Some((tmp, final_path)) = staged.remove(&key) {
            crate::download::persist_file_with_retry(tmp, &final_path)?;
            persisted.push(final_path);
        }
    }
    Ok(persisted)
}

fn offline_runtime_error(kind: RuntimeKind, target: &Path, reason: &str) -> PdfToCsvError {
    let (env_var, variant_hint) = match kind {
        RuntimeKind::Pdfium => ("PDFIUM_LIB_PATH", ""),
        RuntimeKind::OnnxRuntime => ("ORT_DYLIB_PATH", " [--variant cpu|cuda|migraphx]"),
    };
    PdfToCsvError::OfflineBlocked(format!(
        "{kind} runtime {reason} at {} and offline mode is enabled. Run `pdf2csv-tables runtime install{variant_hint}` to cache runtimes locally or set {env_var}.",
        target.display()
    ))
}

/// Ensure the `libpdfium` shared library is available locally, honoring `PDFIUM_LIB_PATH`,
/// verifying cached SHA-256 digests, and enforcing `offline` before any network download.
pub fn ensure_pdfium_library(lang_dir: Option<&Path>, offline: Option<bool>) -> Result<PathBuf> {
    if let Some(override_path) = env_override_path("PDFIUM_LIB_PATH") {
        if override_path.is_file() {
            return Ok(override_path);
        }
        return Err(PdfToCsvError::Runtime(format!(
            "configured PDFIUM_LIB_PATH file not found: {}",
            override_path.display()
        )));
    }

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let spec = pdfium_spec_for(os, arch).ok_or_else(|| {
        PdfToCsvError::Runtime(format!(
            "no prebuilt PDFium runtime binary pinned for {os}/{arch}; set PDFIUM_LIB_PATH"
        ))
    })?;

    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    let pdfium_dir = get_runtime_dir(lang_dir).join("pdfium");
    let lib_path = pdfium_dir.join(spec.lib_name);
    if lib_path.is_file() && sha256_file(&lib_path)? == spec.lib_sha256 {
        return Ok(lib_path);
    }
    if effective_offline {
        let reason = if lib_path.is_file() {
            "failed SHA-256 verification"
        } else {
            "is not cached"
        };
        return Err(offline_runtime_error(
            RuntimeKind::Pdfium,
            &lib_path,
            reason,
        ));
    }

    let _lock = acquire_path_lock(&lib_path)?;
    if lib_path.is_file() && sha256_file(&lib_path)? == spec.lib_sha256 {
        return Ok(lib_path);
    }

    fs::create_dir_all(&pdfium_dir)?;
    let tmp_dir = tempfile::tempdir_in(&pdfium_dir)?;
    let archive_path = tmp_dir.path().join("pdfium-runtime.tgz");
    download_verified_https_with_options_unlocked(
        spec.url,
        &archive_path,
        spec.archive_sha256,
        MAX_PDFIUM_ARCHIVE_BYTES,
        Some(effective_offline),
    )?;
    extract_runtime_members_from_archive(
        &archive_path,
        &pdfium_dir,
        &[(spec.member_path, spec.lib_name)],
        MAX_PDFIUM_UNCOMPRESSED_BYTES,
    )?;

    let actual_sha = sha256_file(&lib_path)?;
    if actual_sha != spec.lib_sha256 {
        let _ = crate::download::remove_file_with_retry(&lib_path);
        return Err(PdfToCsvError::ChecksumMismatch(format!(
            "extracted PDFium SHA-256 mismatch: expected {}, got {actual_sha}",
            spec.lib_sha256
        )));
    }
    Ok(lib_path)
}

fn is_shared_lib_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".so")
        || lower.contains(".so.")
        || lower.ends_with(".dll")
        || lower.ends_with(".dylib")
}

fn clean_stale_ort_libs(ort_dir: &Path, keep_names: &[&str]) -> Result<()> {
    let Ok(entries) = fs::read_dir(ort_dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !(ft.is_file() || ft.is_symlink()) {
            continue;
        }
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if keep_names.contains(&name) {
            continue;
        }
        if is_shared_lib_filename(name) || name == ".companions.sha256" {
            crate::download::remove_file_with_retry(&path)?;
        }
    }
    Ok(())
}

fn verify_ort_companions(ort_dir: &Path, companions: &[(&str, &str, &str)]) -> Result<bool> {
    for &(_, fname, expected_sha) in companions {
        let path = ort_dir.join(fname);
        if !path.is_file() {
            return Ok(false);
        }
        if sha256_file(&path)? != expected_sha {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Ensure `libonnxruntime` (plus any companion EP shared libraries) is cached and verified,
/// honoring `ORT_DYLIB_PATH` and enforcing `offline` before any network download.
pub fn ensure_ort_library(
    lang_dir: Option<&Path>,
    variant: OrtRuntimeVariant,
    offline: Option<bool>,
) -> Result<PathBuf> {
    if let Some(override_path) = env_override_path("ORT_DYLIB_PATH") {
        if override_path.is_file() {
            return Ok(override_path);
        }
        return Err(PdfToCsvError::Runtime(format!(
            "configured ORT_DYLIB_PATH file not found: {}",
            override_path.display()
        )));
    }

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let spec = ort_spec_for(os, arch, variant).ok_or_else(|| {
        PdfToCsvError::Runtime(format!(
            "no prebuilt ONNX Runtime ({variant}) binary pinned for {os}/{arch}; set ORT_DYLIB_PATH"
        ))
    })?;

    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    let ort_dir = get_runtime_dir(lang_dir).join("onnxruntime");
    let lib_path = ort_dir.join(spec.lib_name);

    if lib_path.is_file()
        && verify_ort_companions(&ort_dir, spec.companions)?
        && sha256_file(&lib_path)? == spec.lib_sha256
    {
        return Ok(lib_path);
    }
    if effective_offline {
        let reason = if lib_path.is_file() {
            "failed verification or is incomplete"
        } else {
            "is not cached"
        };
        return Err(offline_runtime_error(
            RuntimeKind::OnnxRuntime,
            &lib_path,
            reason,
        ));
    }

    let _lock = acquire_path_lock(&lib_path)?;
    if lib_path.is_file()
        && verify_ort_companions(&ort_dir, spec.companions)?
        && sha256_file(&lib_path)? == spec.lib_sha256
    {
        return Ok(lib_path);
    }

    fs::create_dir_all(&ort_dir)?;
    let tmp_dir = tempfile::tempdir_in(&ort_dir)?;
    let archive_path = tmp_dir.path().join("ort-runtime.archive");
    download_verified_https_with_options_unlocked(
        spec.url,
        &archive_path,
        spec.archive_sha256,
        spec.max_archive_bytes,
        Some(effective_offline),
    )?;

    let mut members: Vec<(&str, &str)> = Vec::with_capacity(1 + spec.companions.len());
    for &(member, fname, _) in spec.companions {
        members.push((member, fname));
    }
    members.push((spec.member_path, spec.lib_name));

    extract_runtime_members_from_archive(
        &archive_path,
        &ort_dir,
        &members,
        spec.max_uncompressed_bytes,
    )?;

    let actual_sha = sha256_file(&lib_path)?;
    if actual_sha != spec.lib_sha256 {
        let _ = crate::download::remove_file_with_retry(&lib_path);
        return Err(PdfToCsvError::ChecksumMismatch(format!(
            "extracted ONNX Runtime SHA-256 mismatch: expected {}, got {actual_sha}",
            spec.lib_sha256
        )));
    }
    for &(_, fname, expected_sha) in spec.companions {
        let comp_path = ort_dir.join(fname);
        let comp_sha = sha256_file(&comp_path)?;
        if comp_sha != expected_sha {
            let _ = crate::download::remove_file_with_retry(&comp_path);
            return Err(PdfToCsvError::ChecksumMismatch(format!(
                "extracted ONNX Runtime companion {fname} SHA-256 mismatch: expected {expected_sha}, got {comp_sha}"
            )));
        }
    }

    // Remove stale shared libraries from any previously installed variant after extraction succeeds.
    let mut keep_names: Vec<&str> = Vec::with_capacity(1 + spec.companions.len());
    keep_names.push(spec.lib_name);
    for &(_, fname, _) in spec.companions {
        keep_names.push(fname);
    }
    clean_stale_ort_libs(&ort_dir, &keep_names)?;

    Ok(lib_path)
}

static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
static ACTIVE_ORT_DYLIB_PATH: OnceLock<PathBuf> = OnceLock::new();
static ORT_INIT_MUTEX: Mutex<()> = Mutex::new(());

/// Return the filesystem path of the active dynamically loaded ONNX Runtime library, if initialized.
pub fn active_ort_dylib_path() -> Option<PathBuf> {
    ACTIVE_ORT_DYLIB_PATH.get().cloned()
}

pub(crate) fn is_ort_env_initialized() -> bool {
    ORT_ENV.get().is_some()
}

fn init_ort_from_existing_path(lib_path: &Path) -> Result<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let _guard = ORT_INIT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let resolved_path = std::path::absolute(lib_path).unwrap_or_else(|_| lib_path.to_path_buf());
    let builder = ort::init_from(&resolved_path).map_err(|err| {
        PdfToCsvError::Runtime(format!(
            "failed loading ONNX Runtime from {}: {err}",
            resolved_path.display()
        ))
    })?;
    let env = builder
        .with_name("pdf-to-csv-table-extractor-rust")
        .build()
        .map_err(|err| {
            PdfToCsvError::Runtime(format!("failed initializing ONNX Runtime: {err}"))
        })?;
    let _ = ACTIVE_ORT_DYLIB_PATH.set(resolved_path);
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV
        .get()
        .expect("ORT_ENV must be populated immediately after set"))
}

pub(crate) fn ensure_ort_environment_with_offline(
    lang_dir: Option<&Path>,
    variant: OrtRuntimeVariant,
    offline: Option<bool>,
) -> Result<&'static ort::environment::Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let lib_path = ensure_ort_library(lang_dir, variant, offline)?;
    init_ort_from_existing_path(&lib_path)
}

pub(crate) fn ensure_ort_environment(
    lang_dir: Option<&Path>,
    variant: OrtRuntimeVariant,
) -> Result<&'static ort::environment::Environment> {
    ensure_ort_environment_with_offline(lang_dir, variant, None)
}

/// Initialize the process-global ONNX Runtime dynamic library and environment once.
///
/// ONNX Runtime is initialized once per process; once loaded, subsequent calls (even with a
/// different [`OrtRuntimeVariant`] or `lang_dir`) are idempotent no-ops and return `Ok(())`.
pub fn init_ort_once(lang_dir: Option<&Path>, variant: OrtRuntimeVariant) -> Result<()> {
    ensure_ort_environment(lang_dir, variant)?;
    Ok(())
}

#[cfg(feature = "ort-bridge")]
#[doc(hidden)]
pub fn __ensure_ort_environment(
    lang_dir: Option<&Path>,
    variant: OrtRuntimeVariant,
    offline: Option<bool>,
) -> Result<&'static ort::environment::Environment> {
    ensure_ort_environment_with_offline(lang_dir, variant, offline)
}

pub(crate) fn cached_ort_variant(lang_dir: Option<&Path>) -> Option<OrtRuntimeVariant> {
    if env_override_path("ORT_DYLIB_PATH").is_some() {
        return None;
    }
    let ort_dir = get_runtime_dir(lang_dir).join("onnxruntime");
    let candidate = ort_dir.join(default_lib_name(RuntimeKind::OnnxRuntime));
    if !candidate.is_file() {
        return None;
    }
    let digest = sha256_file(&candidate).ok()?;
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    ORT_SPECS
        .iter()
        .find(|&&(o, a, s)| {
            o == os
                && a == arch
                && s.lib_sha256 == digest
                && verify_ort_companions(&ort_dir, s.companions).unwrap_or(false)
        })
        .map(|&(_, _, s)| s.variant)
}

pub(crate) fn find_existing_ort_library(lang_dir: Option<&Path>) -> Option<PathBuf> {
    if let Some(override_path) = env_override_path("ORT_DYLIB_PATH") {
        return override_path.is_file().then_some(override_path);
    }
    let ort_dir = get_runtime_dir(lang_dir).join("onnxruntime");
    let candidate = ort_dir.join(default_lib_name(RuntimeKind::OnnxRuntime));
    if !candidate.is_file() {
        return None;
    }
    let digest = sha256_file(&candidate).ok()?;
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let known = ORT_SPECS.iter().any(|&(o, a, s)| {
        o == os
            && a == arch
            && s.lib_sha256 == digest
            && verify_ort_companions(&ort_dir, s.companions).unwrap_or(false)
    });
    known.then_some(candidate)
}

fn query_loaded_ort_providers() -> Vec<String> {
    let api = ort::api();
    let mut providers: *mut *mut std::ffi::c_char = ptr::null_mut();
    let mut count: std::ffi::c_int = 0;
    let status = unsafe { (api.GetAvailableProviders)(&mut providers, &mut count) };
    if !status.0.is_null() {
        unsafe { (api.ReleaseStatus)(status.0) };
        return Vec::new();
    }
    if providers.is_null() {
        return Vec::new();
    }
    if count <= 0 {
        let release_status = unsafe { (api.ReleaseAvailableProviders)(providers, count) };
        if !release_status.0.is_null() {
            unsafe { (api.ReleaseStatus)(release_status.0) };
        }
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let ptr = unsafe { *providers.offset(idx as isize) };
        if !ptr.is_null()
            && let Ok(name) = unsafe { CStr::from_ptr(ptr) }.to_str()
        {
            out.push(name.to_owned());
        }
    }
    let release_status = unsafe { (api.ReleaseAvailableProviders)(providers, count) };
    if !release_status.0.is_null() {
        unsafe { (api.ReleaseStatus)(release_status.0) };
    }
    out
}

fn extract_ort_version(build_info: &str) -> Option<String> {
    if let Some(after) = build_info.split("git-branch=rel-").nth(1) {
        let ver = after.split([',', ' ']).next().unwrap_or("").trim();
        if !ver.is_empty() {
            return Some(ver.to_owned());
        }
    }
    let trimmed = build_info.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub(crate) fn probe_ort_providers_if_ready(
    lang_dir: Option<&Path>,
) -> (bool, Option<String>, Vec<String>) {
    if ORT_ENV.get().is_none()
        && let Some(existing) = find_existing_ort_library(lang_dir)
    {
        let _ = init_ort_from_existing_path(&existing);
    }
    if ORT_ENV.get().is_none() {
        return (false, None, Vec::new());
    }
    let providers = query_loaded_ort_providers();
    let version = extract_ort_version(ort::info());
    (true, version, providers)
}

/// Inspect cache, size, SHA-256 verification, and override status for PDFium and ONNX Runtime.
pub fn get_runtime_status(lang_dir: Option<&Path>) -> Vec<RuntimeStatus> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    let pdfium_status = if let Some(override_path) = env_override_path("PDFIUM_LIB_PATH") {
        let installed = override_path.is_file();
        let size_bytes = installed
            .then(|| fs::metadata(&override_path).ok().map(|m| m.len()))
            .flatten();
        RuntimeStatus {
            kind: RuntimeKind::Pdfium,
            path: override_path,
            installed,
            size_bytes,
            sha256_ok: None,
            override_active: true,
        }
    } else {
        let spec = pdfium_spec_for(os, arch);
        let lib_name = spec.map_or_else(|| default_lib_name(RuntimeKind::Pdfium), |s| s.lib_name);
        let path = get_runtime_dir(lang_dir).join("pdfium").join(lib_name);
        let installed = path.is_file();
        let size_bytes = installed
            .then(|| fs::metadata(&path).ok().map(|m| m.len()))
            .flatten();
        let sha256_ok = if installed {
            spec.and_then(|s| sha256_file(&path).ok().map(|h| h == s.lib_sha256))
        } else {
            None
        };
        RuntimeStatus {
            kind: RuntimeKind::Pdfium,
            path,
            installed,
            size_bytes,
            sha256_ok,
            override_active: false,
        }
    };

    let ort_status = if let Some(override_path) = env_override_path("ORT_DYLIB_PATH") {
        let installed = override_path.is_file();
        let size_bytes = installed
            .then(|| fs::metadata(&override_path).ok().map(|m| m.len()))
            .flatten();
        RuntimeStatus {
            kind: RuntimeKind::OnnxRuntime,
            path: override_path,
            installed,
            size_bytes,
            sha256_ok: None,
            override_active: true,
        }
    } else {
        let ort_dir = get_runtime_dir(lang_dir).join("onnxruntime");
        let lib_name = default_lib_name(RuntimeKind::OnnxRuntime);
        let path = ort_dir.join(lib_name);
        let installed = path.is_file();
        let size_bytes = installed
            .then(|| fs::metadata(&path).ok().map(|m| m.len()))
            .flatten();
        let sha256_ok = if installed {
            let matching_specs: Vec<OrtSpec> = ORT_SPECS
                .iter()
                .filter(|&&(o, a, _)| o == os && a == arch)
                .map(|&(_, _, s)| s)
                .collect();
            if matching_specs.is_empty() {
                None
            } else {
                sha256_file(&path).ok().map(|h| {
                    matching_specs.iter().any(|s| {
                        s.lib_sha256 == h
                            && verify_ort_companions(&ort_dir, s.companions).unwrap_or(false)
                    })
                })
            }
        } else {
            None
        };
        RuntimeStatus {
            kind: RuntimeKind::OnnxRuntime,
            path,
            installed,
            size_bytes,
            sha256_ok,
            override_active: false,
        }
    };

    vec![pdfium_status, ort_status]
}

/// Download and verify both PDFium and ONNX Runtime into `<lang_dir>/runtime/`.
pub fn install_runtimes(
    lang_dir: Option<&Path>,
    variant: OrtRuntimeVariant,
) -> Result<Vec<PathBuf>> {
    let pdfium = ensure_pdfium_library(lang_dir, None)?;
    let ort = ensure_ort_library(lang_dir, variant, None)?;
    Ok(vec![pdfium, ort])
}

/// Remove cached PDFium and ONNX Runtime files from `<lang_dir>/runtime/`.
pub fn remove_runtimes(lang_dir: Option<&Path>) -> Result<Vec<PathBuf>> {
    let runtime_dir = get_runtime_dir(lang_dir);
    if !runtime_dir.exists() {
        return Ok(Vec::new());
    }

    let mut removed = Vec::new();
    for sub in ["pdfium", "onnxruntime"] {
        let sub_dir = runtime_dir.join(sub);
        if !sub_dir.exists() {
            continue;
        }
        for entry in fs::read_dir(&sub_dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                fs::remove_dir_all(&path)?;
            } else {
                if crate::download::remove_file_with_retry(&path)? {
                    removed.push(path);
                }
            }
        }
        let _ = fs::remove_dir(&sub_dir);
    }
    let _ = fs::remove_dir(&runtime_dir);
    removed.sort();
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ort_companion_verification_and_stale_lib_cleanup() {
        let tmp = tempfile::tempdir().unwrap();
        let ort_dir = tmp.path().join("onnxruntime");
        fs::create_dir_all(&ort_dir).unwrap();

        let main_lib = ort_dir.join("libonnxruntime.so");
        let shared = ort_dir.join("libonnxruntime_providers_shared.so");
        let stale_cuda = ort_dir.join("libonnxruntime_providers_cuda.so");
        let keep_note = ort_dir.join("README.txt");
        fs::write(&main_lib, b"main-bytes").unwrap();
        fs::write(&shared, b"shared-bytes").unwrap();
        fs::write(&stale_cuda, b"old-cuda-bytes").unwrap();
        fs::write(&keep_note, b"keep").unwrap();

        let shared_sha = sha256_file(&shared).unwrap();
        let companions = [(
            "pkg/libonnxruntime_providers_shared.so",
            "libonnxruntime_providers_shared.so",
            shared_sha.as_str(),
        )];
        assert!(verify_ort_companions(&ort_dir, &companions).unwrap());

        // Tampering with a companion fails pinned SHA-256 verification directly.
        fs::write(&shared, b"tampered-bytes").unwrap();
        assert!(!verify_ort_companions(&ort_dir, &companions).unwrap());

        // Restore valid companion, then clean stale libs keeping only the new variant's files.
        fs::write(&shared, b"shared-bytes").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            ort_dir.join("nonexistent_target.so"),
            ort_dir.join("dangling.so"),
        )
        .unwrap();

        clean_stale_ort_libs(
            &ort_dir,
            &["libonnxruntime.so", "libonnxruntime_providers_shared.so"],
        )
        .unwrap();
        assert!(main_lib.is_file());
        assert!(shared.is_file());
        assert!(!stale_cuda.exists());
        #[cfg(unix)]
        assert!(fs::symlink_metadata(ort_dir.join("dangling.so")).is_err());
        assert!(keep_note.is_file());
    }
}
