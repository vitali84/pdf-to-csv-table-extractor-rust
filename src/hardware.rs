//! Host CPU/cgroup quota detection, GPU discovery, and ONNX Runtime accelerator routing.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::Path;
#[cfg(any(target_os = "linux", test))]
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::download::is_offline_mode;
use crate::error::{PdfToCsvError, Result};
use crate::models::DeviceMode;
use crate::runtime::{
    OrtRuntimeVariant, cached_ort_variant, ensure_ort_environment_with_offline, env_override_path,
    is_ort_env_initialized, probe_ort_providers_if_ready,
};

pub const CPU_EP: &str = "CPUExecutionProvider";
pub const CUDA_EP: &str = "CUDAExecutionProvider";
pub const MIGRAPHX_EP: &str = "MIGraphXExecutionProvider";
pub const ROCM_EP: &str = "ROCMExecutionProvider";
pub const COREML_EP: &str = "CoreMLExecutionProvider";
pub const DIRECTML_EP: &str = "DmlExecutionProvider";

/// Snapshot of host CPU budget, compiled EP features, and ONNX Runtime provider availability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareReport {
    pub platform: String,
    pub os: String,
    pub arch: String,
    pub available_cpus: usize,
    pub onnxruntime_installed: bool,
    pub onnxruntime_version: Option<String>,
    pub onnxruntime_providers: Vec<String>,
    pub compiled_ep_features: Vec<String>,
    pub gpu_vendor: String,
    pub gpu_names: Vec<String>,
    pub cuda_available: bool,
    pub rocm_available: bool,
    pub recommended_device: DeviceMode,
}

/// Resolved execution provider order and device settings for ONNX Runtime sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAccelerator {
    pub requested: DeviceMode,
    pub resolved_device: DeviceMode,
    pub gpu_id: u32,
    pub onnx_providers: Vec<String>,
    pub onnx_primary_provider: String,
    pub warnings: Vec<String>,
}

impl ResolvedAccelerator {
    /// Return `true` when inference is routed to a GPU/NPU execution provider rather than CPU.
    pub fn use_gpu(&self) -> bool {
        self.resolved_device != DeviceMode::Cpu
    }
}

fn compiled_ep_features() -> Vec<String> {
    let mut feats = Vec::new();
    if cfg!(feature = "cuda") {
        feats.push("cuda".to_owned());
    }
    if cfg!(feature = "migraphx") {
        feats.push("migraphx".to_owned());
    }
    if cfg!(feature = "rocm") {
        feats.push("rocm".to_owned());
    }
    if cfg!(feature = "coreml") {
        feats.push("coreml".to_owned());
    }
    if cfg!(feature = "directml") {
        feats.push("directml".to_owned());
    }
    feats
}

#[cfg(any(target_os = "linux", test))]
fn walk_cgroup_dirs(root: &Path, rel_path: Option<&str>) -> Vec<PathBuf> {
    let resolved_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut dirs = Vec::new();
    if let Some(rel) = rel_path {
        let trimmed = rel.trim().trim_start_matches('/');
        if !trimmed.is_empty() {
            let candidate = resolved_root.join(trimmed);
            if let Ok(leaf) = candidate.canonicalize()
                && leaf.starts_with(&resolved_root)
            {
                let mut cur = leaf;
                loop {
                    let at_root = cur == resolved_root;
                    let parent = cur.parent().map(Path::to_path_buf);
                    dirs.push(cur);
                    if at_root {
                        break;
                    }
                    match parent {
                        Some(p) => cur = p,
                        None => break,
                    }
                }
            }
        }
    }
    if !dirs.contains(&resolved_root) {
        dirs.push(resolved_root);
    }
    dirs
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn read_cgroup_cpu_limit_from(
    cgroup_v2_root: &Path,
    cgroup_v1_cpu_root: &Path,
    proc_cgroup_path: &Path,
) -> Option<usize> {
    let mut v2_rel: Option<String> = None;
    let mut v1_rel: Option<String> = None;
    if let Ok(content) = std::fs::read_to_string(proc_cgroup_path) {
        for line in content.lines() {
            let mut parts = line.splitn(3, ':');
            let (Some(hier_id), Some(controllers), Some(rel)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if hier_id == "0" && controllers.is_empty() {
                v2_rel = Some(rel.to_owned());
            } else if controllers.split(',').any(|c| c == "cpu") {
                v1_rel = Some(rel.to_owned());
            }
        }
    }

    let mut v2_limits = Vec::new();
    for dir in walk_cgroup_dirs(cgroup_v2_root, v2_rel.as_deref()) {
        let Ok(raw) = std::fs::read_to_string(dir.join("cpu.max")) else {
            continue;
        };
        let mut fields = raw.split_whitespace();
        let (Some(quota_str), Some(period_str)) = (fields.next(), fields.next()) else {
            continue;
        };
        if quota_str == "max" {
            continue;
        }
        if let (Ok(quota), Ok(period)) = (quota_str.parse::<u64>(), period_str.parse::<u64>())
            && quota > 0
            && period > 0
        {
            v2_limits.push((quota / period).max(1) as usize);
        }
    }
    if let Some(&min_v2) = v2_limits.iter().min() {
        return Some(min_v2);
    }

    let mut v1_limits = Vec::new();
    for dir in walk_cgroup_dirs(cgroup_v1_cpu_root, v1_rel.as_deref()) {
        let (Ok(q_raw), Ok(p_raw)) = (
            std::fs::read_to_string(dir.join("cpu.cfs_quota_us")),
            std::fs::read_to_string(dir.join("cpu.cfs_period_us")),
        ) else {
            continue;
        };
        if let (Ok(quota), Ok(period)) = (q_raw.trim().parse::<i64>(), p_raw.trim().parse::<i64>())
            && quota > 0
            && period > 0
        {
            v1_limits.push(((quota / period).max(1)) as usize);
        }
    }
    v1_limits.into_iter().min()
}

/// Detect effective CPU budget from OS/affinity parallelism and Linux container cgroup quotas.
pub fn detect_available_cpus() -> usize {
    let mut limits = Vec::new();
    if let Ok(par) = std::thread::available_parallelism() {
        limits.push(NonZeroUsize::get(par));
    }
    #[cfg(target_os = "linux")]
    if let Some(cgroup_limit) = read_cgroup_cpu_limit_from(
        Path::new("/sys/fs/cgroup"),
        Path::new("/sys/fs/cgroup/cpu"),
        Path::new("/proc/self/cgroup"),
    ) && cgroup_limit > 0
    {
        limits.push(cgroup_limit);
    }
    limits.into_iter().min().unwrap_or(1).max(1)
}

/// Choose an ONNX Runtime intra-op thread count that avoids container or SMT oversubscription.
pub fn compute_ort_intra_threads(workers: usize, total_cpus: usize) -> usize {
    let available = total_cpus.max(1);
    if workers <= 1 {
        if available <= 4 {
            return available;
        }
        return (available / 2).clamp(4, 12);
    }
    let budget = if available <= 4 {
        available
    } else {
        (((available as f64) * 2.0) / 3.0).round().max(4.0) as usize
    };
    (budget / workers).clamp(1, 8)
}

/// Actionable build & runtime installation instructions for supported GPU execution providers.
pub fn gpu_install_hints() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([
        (
            "cuda",
            "NVIDIA CUDA:\n  \
             1. Build/install with `--features cuda`\n  \
             2. Cache CUDA ONNX Runtime with `pdf2csv-tables runtime install --variant cuda` \
             (or set `ORT_DYLIB_PATH`)",
        ),
        (
            "rocm",
            "AMD ROCm (Linux):\n  \
             1. Build/install with `--features migraphx` (recommended) or `--features rocm`\n  \
             2. Cache MIGraphX ONNX Runtime with `pdf2csv-tables runtime install --variant migraphx` \
             (or set `ORT_DYLIB_PATH`)",
        ),
        (
            "coreml",
            "Apple CoreML (macOS):\n  \
             1. Build/install with `--no-default-features --features coreml`\n  \
             2. Cache the macOS ONNX Runtime with `pdf2csv-tables runtime install --variant cpu` \
             (bundles `CoreMLExecutionProvider`, or set `ORT_DYLIB_PATH`)",
        ),
        (
            "directml",
            "Windows DirectML:\n  \
             1. Build/install with `--no-default-features --features directml`\n  \
             2. Point `ORT_DYLIB_PATH` to an ONNX Runtime shared library built with `DmlExecutionProvider`",
        ),
    ])
}

fn parse_nvidia_smi_output(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

fn detect_nvidia_gpus() -> Vec<String> {
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_nvidia_smi_output(&String::from_utf8_lossy(&out.stdout))
}

fn parse_rocminfo_gpu_names(stdout: &str) -> Vec<String> {
    let mut gpus = Vec::new();
    let mut in_agent = false;
    let mut is_gpu = false;
    let mut marketing_name: Option<String> = None;
    let mut short_name: Option<String> = None;

    let flush = |is_gpu: &mut bool,
                 marketing: &mut Option<String>,
                 short: &mut Option<String>,
                 out: &mut Vec<String>| {
        if *is_gpu {
            if let Some(m) = marketing
                .take()
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("N/A"))
            {
                out.push(m);
            } else if let Some(n) = short.take().filter(|s| !s.is_empty()) {
                out.push(n);
            }
        }
        *is_gpu = false;
        *marketing = None;
        *short = None;
    };

    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if line.starts_with("Agent ") {
            flush(&mut is_gpu, &mut marketing_name, &mut short_name, &mut gpus);
            in_agent = true;
            continue;
        }
        if !in_agent {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Device Type:") {
            is_gpu = rest.trim().eq_ignore_ascii_case("GPU");
        } else if let Some(rest) = line.strip_prefix("Marketing Name:") {
            let val = rest.trim();
            if !val.is_empty() {
                marketing_name = Some(val.to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("Name:") {
            let val = rest.trim();
            if !val.is_empty() {
                short_name = Some(val.to_owned());
            }
        }
    }
    flush(&mut is_gpu, &mut marketing_name, &mut short_name, &mut gpus);
    gpus
}

#[cfg(any(target_os = "linux", test))]
fn detect_kfd_sysfs_gpu_count(nodes_dir: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(nodes_dir) else {
        return 0;
    };
    let mut count = 0usize;
    for entry in entries.flatten() {
        let props_path = entry.path().join("properties");
        let Ok(props) = std::fs::read_to_string(props_path) else {
            continue;
        };
        let has_simds = props.lines().any(|line| {
            let mut parts = line.split_whitespace();
            matches!(
                (parts.next(), parts.next()),
                (Some("simd_count"), Some(val)) if val.parse::<u64>().is_ok_and(|n| n > 0)
            )
        });
        if has_simds {
            count += 1;
        }
    }
    count
}

fn detect_amd_rocm_gpus() -> (bool, Vec<String>) {
    if let Ok(out) = Command::new("rocminfo").stdin(Stdio::null()).output()
        && out.status.success()
    {
        let names = parse_rocminfo_gpu_names(&String::from_utf8_lossy(&out.stdout));
        if !names.is_empty() {
            return (true, names);
        }
    }

    #[cfg(target_os = "linux")]
    if Path::new("/dev/kfd").exists() {
        let kfd_nodes = detect_kfd_sysfs_gpu_count(Path::new("/sys/class/kfd/kfd/topology/nodes"));
        let count = kfd_nodes.max(1);
        return (true, vec!["AMD ROCm GPU".to_owned(); count]);
    }

    (false, Vec::new())
}

fn probe_hardware_with_host(
    lang_dir: Option<&Path>,
    nvidia_gpus: Vec<String>,
    amd_rocm_hw: bool,
    amd_gpus: Vec<String>,
) -> HardwareReport {
    let os = std::env::consts::OS.to_owned();
    let arch = std::env::consts::ARCH.to_owned();
    let platform = format!("{os} ({arch})");
    let available_cpus = detect_available_cpus();
    let compiled_features = compiled_ep_features();
    let (ort_installed, ort_version, ort_providers) = probe_ort_providers_if_ready(lang_dir);

    let has_feature = |feat: &str| compiled_features.iter().any(|f| f == feat);
    let has_ort_cuda = ort_providers.iter().any(|p| p == CUDA_EP) && has_feature("cuda");
    let has_ort_rocm = (ort_providers.iter().any(|p| p == MIGRAPHX_EP) && has_feature("migraphx"))
        || (ort_providers.iter().any(|p| p == ROCM_EP) && has_feature("rocm"));

    let cuda_available = !nvidia_gpus.is_empty() || has_ort_cuda;
    let rocm_available = amd_rocm_hw || has_ort_rocm;

    let mut gpu_names = nvidia_gpus;
    gpu_names.extend(amd_gpus);

    let (gpu_vendor, recommended_device) = if cuda_available {
        (
            "nvidia".to_owned(),
            if has_feature("cuda") {
                DeviceMode::Cuda
            } else {
                DeviceMode::Cpu
            },
        )
    } else if rocm_available {
        (
            "amd".to_owned(),
            if has_feature("migraphx") || has_feature("rocm") {
                DeviceMode::Rocm
            } else {
                DeviceMode::Cpu
            },
        )
    } else {
        ("none".to_owned(), DeviceMode::Cpu)
    };

    HardwareReport {
        platform,
        os,
        arch,
        available_cpus,
        onnxruntime_installed: ort_installed,
        onnxruntime_version: ort_version,
        onnxruntime_providers: ort_providers,
        compiled_ep_features: compiled_features,
        gpu_vendor,
        gpu_names,
        cuda_available,
        rocm_available,
        recommended_device,
    }
}

/// Probe host CPUs, GPUs (`nvidia-smi`, `/dev/kfd`/`rocminfo`), compiled EP features, and
/// already-cached/loaded ONNX Runtime providers. Never triggers network downloads.
pub fn probe_hardware(lang_dir: Option<&Path>) -> HardwareReport {
    let nvidia_gpus = detect_nvidia_gpus();
    let (amd_rocm_hw, amd_gpus) = detect_amd_rocm_gpus();
    probe_hardware_with_host(lang_dir, nvidia_gpus, amd_rocm_hw, amd_gpus)
}

fn validate_gpu_id(
    report: &HardwareReport,
    gpu_id: u32,
    strict: bool,
    warnings: &mut Vec<String>,
) -> Result<u32> {
    if !report.gpu_names.is_empty() && (gpu_id as usize) >= report.gpu_names.len() {
        let msg = format!(
            "requested gpu_id={gpu_id} is out of range; detected {} GPU(s): {}",
            report.gpu_names.len(),
            report.gpu_names.join(", ")
        );
        if strict {
            return Err(PdfToCsvError::InvalidConfig(msg));
        }
        warnings.push(format!("{msg}. Falling back to gpu_id=0."));
        return Ok(0);
    }
    Ok(gpu_id)
}

fn cpu_accelerator(
    requested: DeviceMode,
    gpu_id: u32,
    warnings: Vec<String>,
) -> ResolvedAccelerator {
    ResolvedAccelerator {
        requested,
        resolved_device: DeviceMode::Cpu,
        gpu_id,
        onnx_providers: vec![CPU_EP.to_owned()],
        onnx_primary_provider: CPU_EP.to_owned(),
        warnings,
    }
}

fn unavailable_ep_fallback(
    requested: DeviceMode,
    gpu_id: u32,
    strict: bool,
    message: String,
) -> Result<ResolvedAccelerator> {
    if strict {
        return Err(PdfToCsvError::Runtime(message));
    }
    Ok(cpu_accelerator(
        requested,
        gpu_id,
        vec![format!("{message}\nFalling back to CPU.")],
    ))
}

fn resolve_single_ep(
    requested: DeviceMode,
    ep_name: &str,
    feature_name: &str,
    unavailable_msg: String,
    gpu_id: u32,
    strict: bool,
    report: &HardwareReport,
) -> Result<ResolvedAccelerator> {
    let has_provider = report.onnxruntime_providers.iter().any(|p| p == ep_name);
    let has_feature = report
        .compiled_ep_features
        .iter()
        .any(|f| f == feature_name);
    if has_provider && has_feature {
        let mut warnings = Vec::new();
        let eff_gpu = validate_gpu_id(report, gpu_id, strict, &mut warnings)?;
        return Ok(ResolvedAccelerator {
            requested,
            resolved_device: requested,
            gpu_id: eff_gpu,
            onnx_providers: vec![ep_name.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: ep_name.to_owned(),
            warnings,
        });
    }
    let msg = if has_provider && !has_feature {
        format!(
            "{ep_name} is present in ONNX Runtime, but this binary was compiled without `--features {feature_name}`."
        )
    } else if !has_feature {
        format!(
            "{unavailable_msg}\nThis binary was also compiled without `--features {feature_name}`."
        )
    } else {
        unavailable_msg
    };
    unavailable_ep_fallback(requested, gpu_id, strict, msg)
}

/// Resolve accelerator routing against an explicit [`HardwareReport`] snapshot.
pub fn resolve_accelerator_with_report(
    device: DeviceMode,
    gpu_id: u32,
    strict: bool,
    report: &HardwareReport,
) -> Result<ResolvedAccelerator> {
    if device == DeviceMode::Cpu {
        return Ok(cpu_accelerator(DeviceMode::Cpu, gpu_id, Vec::new()));
    }

    let has_provider = |ep: &str| report.onnxruntime_providers.iter().any(|p| p == ep);
    let has_feature = |feat: &str| report.compiled_ep_features.iter().any(|f| f == feat);

    let cuda_ready = has_provider(CUDA_EP) && has_feature("cuda");
    let migraphx_ready = has_provider(MIGRAPHX_EP) && has_feature("migraphx");
    let rocm_legacy_ready = has_provider(ROCM_EP) && has_feature("rocm");

    let mut warnings = Vec::new();
    match device {
        DeviceMode::Cpu => unreachable!(),
        DeviceMode::Auto => {
            if cuda_ready {
                let eff_gpu = validate_gpu_id(report, gpu_id, strict, &mut warnings)?;
                return Ok(ResolvedAccelerator {
                    requested: DeviceMode::Auto,
                    resolved_device: DeviceMode::Cuda,
                    gpu_id: eff_gpu,
                    onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
                    onnx_primary_provider: CUDA_EP.to_owned(),
                    warnings,
                });
            }
            if migraphx_ready || rocm_legacy_ready {
                let eff_gpu = validate_gpu_id(report, gpu_id, strict, &mut warnings)?;
                let primary = if migraphx_ready { MIGRAPHX_EP } else { ROCM_EP };
                return Ok(ResolvedAccelerator {
                    requested: DeviceMode::Auto,
                    resolved_device: DeviceMode::Rocm,
                    gpu_id: eff_gpu,
                    onnx_providers: vec![primary.to_owned(), CPU_EP.to_owned()],
                    onnx_primary_provider: primary.to_owned(),
                    warnings,
                });
            }
            Ok(cpu_accelerator(DeviceMode::Auto, gpu_id, warnings))
        }
        DeviceMode::Cuda => resolve_single_ep(
            DeviceMode::Cuda,
            CUDA_EP,
            "cuda",
            format!(
                "NVIDIA CUDA was requested, but ONNX Runtime CUDAExecutionProvider is unavailable.\n{}",
                gpu_install_hints()["cuda"]
            ),
            gpu_id,
            strict,
            report,
        ),
        DeviceMode::Rocm => {
            if migraphx_ready || rocm_legacy_ready {
                let eff_gpu = validate_gpu_id(report, gpu_id, strict, &mut warnings)?;
                let primary = if migraphx_ready { MIGRAPHX_EP } else { ROCM_EP };
                return Ok(ResolvedAccelerator {
                    requested: DeviceMode::Rocm,
                    resolved_device: DeviceMode::Rocm,
                    gpu_id: eff_gpu,
                    onnx_providers: vec![primary.to_owned(), CPU_EP.to_owned()],
                    onnx_primary_provider: primary.to_owned(),
                    warnings,
                });
            }
            let msg = if has_provider(MIGRAPHX_EP) && !has_feature("migraphx") {
                "AMD MIGraphX provider is present in ONNX Runtime, but this binary was compiled without `--features migraphx`.".to_owned()
            } else if has_provider(ROCM_EP) && !has_feature("rocm") {
                "AMD ROCm provider is present in ONNX Runtime, but this binary was compiled without `--features rocm`.".to_owned()
            } else {
                format!(
                    "AMD ROCm was requested, but neither ONNX Runtime MIGraphXExecutionProvider nor ROCMExecutionProvider is available.\n{}",
                    gpu_install_hints()["rocm"]
                )
            };
            unavailable_ep_fallback(DeviceMode::Rocm, gpu_id, strict, msg)
        }
        DeviceMode::CoreMl => resolve_single_ep(
            DeviceMode::CoreMl,
            COREML_EP,
            "coreml",
            format!(
                "Apple CoreML was requested, but ONNX Runtime CoreMLExecutionProvider is unavailable.\n{}",
                gpu_install_hints()["coreml"]
            ),
            gpu_id,
            strict,
            report,
        ),
        DeviceMode::DirectMl => resolve_single_ep(
            DeviceMode::DirectMl,
            DIRECTML_EP,
            "directml",
            format!(
                "Windows DirectML was requested, but ONNX Runtime DmlExecutionProvider is unavailable.\n{}",
                gpu_install_hints()["directml"]
            ),
            gpu_id,
            strict,
            report,
        ),
    }
}

/// Resolve user-requested device mode into concrete ONNX Runtime execution provider settings.
pub fn resolve_accelerator(
    device: DeviceMode,
    gpu_id: u32,
    strict: bool,
    lang_dir: Option<&Path>,
) -> Result<ResolvedAccelerator> {
    resolve_accelerator_with_offline(device, gpu_id, strict, lang_dir, None)
}

/// Deterministic variant of [`resolve_accelerator`] accepting an explicit `offline` override
/// so callers and parallel tests never mutate process-wide environment variables.
pub fn resolve_accelerator_with_offline(
    device: DeviceMode,
    gpu_id: u32,
    strict: bool,
    lang_dir: Option<&Path>,
    offline: Option<bool>,
) -> Result<ResolvedAccelerator> {
    if device == DeviceMode::Cpu {
        return Ok(cpu_accelerator(DeviceMode::Cpu, gpu_id, Vec::new()));
    }

    let nvidia_gpus = detect_nvidia_gpus();
    let (amd_rocm_hw, amd_gpus) = detect_amd_rocm_gpus();
    let effective_offline = offline.unwrap_or_else(is_offline_mode);
    let has_ort_override = env_override_path("ORT_DYLIB_PATH").is_some();
    let ort_initialized = is_ort_env_initialized();
    let cached_variant = cached_ort_variant(lang_dir);
    let mut pre_warnings = Vec::new();

    if !ort_initialized && !has_ort_override && !effective_offline {
        let fetch_target = match device {
            DeviceMode::Cuda
                if !nvidia_gpus.is_empty()
                    && cfg!(feature = "cuda")
                    && cached_variant != Some(OrtRuntimeVariant::Cuda) =>
            {
                Some(("NVIDIA CUDA", "cuda", OrtRuntimeVariant::Cuda))
            }
            DeviceMode::Rocm
                if amd_rocm_hw
                    && cfg!(feature = "migraphx")
                    && cached_variant != Some(OrtRuntimeVariant::Migraphx) =>
            {
                Some(("AMD ROCm", "rocm", OrtRuntimeVariant::Migraphx))
            }
            DeviceMode::CoreMl
                if cfg!(all(target_os = "macos", feature = "coreml"))
                    && cached_variant.is_none() =>
            {
                // The pinned macOS CPU ONNX Runtime archive bundles `CoreMLExecutionProvider`.
                Some(("Apple CoreML", "coreml", OrtRuntimeVariant::Cpu))
            }
            DeviceMode::Auto if cached_variant.is_none() => {
                if !nvidia_gpus.is_empty() && cfg!(feature = "cuda") {
                    Some(("NVIDIA CUDA", "cuda", OrtRuntimeVariant::Cuda))
                } else if amd_rocm_hw && cfg!(feature = "migraphx") {
                    Some(("AMD ROCm", "rocm", OrtRuntimeVariant::Migraphx))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((label, hint_key, variant)) = fetch_target
            && let Err(err) = ensure_ort_environment_with_offline(lang_dir, variant, Some(false))
        {
            if strict {
                let hint_suffix = gpu_install_hints()
                    .get(hint_key)
                    .map(|hint| format!("\n{hint}"))
                    .unwrap_or_default();
                return Err(PdfToCsvError::Runtime(format!(
                    "{label} was requested, but auto-fetching {variant} ONNX Runtime failed: {err}{hint_suffix}"
                )));
            }
            pre_warnings.push(format!(
                "{label} auto-fetch for {variant} ONNX Runtime failed ({err}); falling back cleanly."
            ));
        }
    }

    let hw = probe_hardware_with_host(lang_dir, nvidia_gpus, amd_rocm_hw, amd_gpus);
    let mut resolved = resolve_accelerator_with_report(device, gpu_id, strict, &hw)?;
    if !pre_warnings.is_empty() {
        pre_warnings.extend(resolved.warnings);
        resolved.warnings = pre_warnings;
    }
    Ok(resolved)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cgroup_v2_and_v1_quotas_respect_tightest_ancestor_and_block_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        let v2_root = tmp.path().join("cg2");
        let v1_root = tmp.path().join("cg1");
        let leaf = v2_root.join("kubepods").join("pod1");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::create_dir_all(&v1_root).unwrap();

        std::fs::write(v2_root.join("cpu.max"), "400000 100000\n").unwrap();
        std::fs::write(leaf.join("cpu.max"), "250000 100000\n").unwrap();
        let proc_cg = tmp.path().join("proc_cgroup");
        std::fs::write(&proc_cg, "0::/kubepods/pod1\n").unwrap();

        assert_eq!(
            read_cgroup_cpu_limit_from(&v2_root, &v1_root, &proc_cg),
            Some(2)
        );

        // Unlimited v2 falls through to v1 quota
        std::fs::write(v2_root.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(leaf.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v1_root.join("cpu.cfs_quota_us"), "300000\n").unwrap();
        std::fs::write(v1_root.join("cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(
            read_cgroup_cpu_limit_from(&v2_root, &v1_root, &proc_cg),
            Some(3)
        );

        // Escaping rel_path is ignored safely
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("cpu.max"), "100000 100000\n").unwrap();
        std::fs::write(&proc_cg, "0::/../../outside\n").unwrap();
        std::fs::remove_file(v1_root.join("cpu.cfs_quota_us")).unwrap();
        assert_eq!(
            read_cgroup_cpu_limit_from(&v2_root, &v1_root, &proc_cg),
            None
        );
    }

    #[test]
    fn gpu_probe_parsers_extract_cuda_and_rocm_devices() {
        let smi_out = "NVIDIA GeForce RTX 4090\n  \nNVIDIA RTX A5000 \n";
        assert_eq!(
            parse_nvidia_smi_output(smi_out),
            vec![
                "NVIDIA GeForce RTX 4090".to_owned(),
                "NVIDIA RTX A5000".to_owned(),
            ]
        );
        assert!(parse_nvidia_smi_output("  \n").is_empty());

        let rocminfo_out = "\
*******
Agent 1
*******
  Name:                    AMD Ryzen 9 7950X
  Marketing Name:          AMD Ryzen 9 7950X
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1201
  Marketing Name:          AMD Radeon RX 9070 XT
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1100
  Marketing Name:          N/A
  Device Type:             GPU
";
        assert_eq!(
            parse_rocminfo_gpu_names(rocminfo_out),
            vec!["AMD Radeon RX 9070 XT".to_owned(), "gfx1100".to_owned()]
        );

        let kfd_tmp = tempfile::tempdir().unwrap();
        let cpu_node = kfd_tmp.path().join("0");
        let gpu_node = kfd_tmp.path().join("1");
        std::fs::create_dir_all(&cpu_node).unwrap();
        std::fs::create_dir_all(&gpu_node).unwrap();
        std::fs::write(cpu_node.join("properties"), "simd_count 0\nvendor_id 0\n").unwrap();
        std::fs::write(
            gpu_node.join("properties"),
            "simd_count 128\nvendor_id 4098\n",
        )
        .unwrap();
        assert_eq!(detect_kfd_sysfs_gpu_count(kfd_tmp.path()), 1);
    }
}
