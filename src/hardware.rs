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

#[cfg(any(target_os = "linux", test))]
fn detect_nvidia_devfs_gpu_count(dev_dir: &Path) -> usize {
    if !dev_dir.join("nvidiactl").exists() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(dev_dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|s| s.strip_prefix("nvidia"))
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .count()
}

fn detect_nvidia_gpus() -> Vec<String> {
    let run_smi = |program: &std::ffi::OsStr| -> Option<Vec<String>> {
        let out = Command::new(program)
            .args(["--query-gpu=name", "--format=csv,noheader"])
            .stdin(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let names = parse_nvidia_smi_output(&String::from_utf8_lossy(&out.stdout));
        (!names.is_empty()).then_some(names)
    };

    if let Some(names) = run_smi(std::ffi::OsStr::new("nvidia-smi")) {
        return names;
    }

    #[cfg(target_os = "windows")]
    if let Some(prog_files) = std::env::var_os("ProgramFiles") {
        let nvsmi = std::path::PathBuf::from(prog_files)
            .join("NVIDIA Corporation")
            .join("NVSMI")
            .join("nvidia-smi.exe");
        if nvsmi.is_file()
            && let Some(names) = run_smi(nvsmi.as_os_str())
        {
            return names;
        }
    }

    #[cfg(target_os = "linux")]
    {
        let dev_count = detect_nvidia_devfs_gpu_count(Path::new("/dev"));
        if dev_count > 0 {
            return vec!["NVIDIA CUDA GPU".to_owned(); dev_count];
        }
    }

    Vec::new()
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

/// Parse `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, or `ROCR_VISIBLE_DEVICES`.
///
/// Returns `None` if unset, `Some(0)` when GPUs are explicitly masked (`""`, `"-1"`, `"none"`,
/// `"NoDevFiles"`), or `Some(count)` of visible device tokens otherwise.
pub(crate) fn parse_visible_devices_limit(raw: Option<&str>) -> Option<usize> {
    let raw = raw?;
    let stripped = raw.trim();
    if stripped.is_empty() {
        return Some(0);
    }
    let mut count = 0usize;
    for part in stripped.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if tok.eq_ignore_ascii_case("none") || tok.eq_ignore_ascii_case("nodevfiles") {
            break;
        }
        if let Ok(idx) = tok.parse::<i64>()
            && idx < 0
        {
            break;
        }
        count += 1;
    }
    Some(count)
}

fn rocm_visible_devices_limit_from(hip: Option<&str>, rocr: Option<&str>) -> Option<usize> {
    let hip_limit = parse_visible_devices_limit(hip);
    let rocr_limit = parse_visible_devices_limit(rocr);
    if hip_limit == Some(0) || rocr_limit == Some(0) {
        return Some(0);
    }
    match (hip_limit, rocr_limit) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn current_visible_device_limits() -> (Option<usize>, Option<usize>) {
    let cuda_raw = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let hip_raw = std::env::var("HIP_VISIBLE_DEVICES").ok();
    let rocr_raw = std::env::var("ROCR_VISIBLE_DEVICES").ok();
    (
        parse_visible_devices_limit(cuda_raw.as_deref()),
        rocm_visible_devices_limit_from(hip_raw.as_deref(), rocr_raw.as_deref()),
    )
}

fn probe_hardware_with_host(
    lang_dir: Option<&Path>,
    nvidia_gpus: Vec<String>,
    amd_rocm_hw: bool,
    amd_gpus: Vec<String>,
) -> HardwareReport {
    let (cuda_env_limit, rocm_env_limit) = current_visible_device_limits();
    probe_hardware_with_host_and_limits(
        lang_dir,
        nvidia_gpus,
        amd_rocm_hw,
        amd_gpus,
        cuda_env_limit,
        rocm_env_limit,
    )
}

fn probe_hardware_with_host_and_limits(
    lang_dir: Option<&Path>,
    mut nvidia_gpus: Vec<String>,
    mut amd_rocm_hw: bool,
    mut amd_gpus: Vec<String>,
    cuda_env_limit: Option<usize>,
    rocm_env_limit: Option<usize>,
) -> HardwareReport {
    if let Some(limit) = cuda_env_limit {
        nvidia_gpus.truncate(limit);
    }
    if let Some(limit) = rocm_env_limit {
        if limit == 0 {
            amd_rocm_hw = false;
            amd_gpus.clear();
        } else {
            amd_gpus.truncate(limit);
        }
    }

    let os = std::env::consts::OS.to_owned();
    let arch = std::env::consts::ARCH.to_owned();
    let platform = format!("{os} ({arch})");
    let available_cpus = detect_available_cpus();
    let compiled_features = compiled_ep_features();
    let (ort_installed, ort_version, ort_providers) = probe_ort_providers_if_ready(lang_dir);

    let has_feature = |feat: &str| compiled_features.iter().any(|f| f == feat);
    // Gate CUDA/ROCm availability on live host GPU detection rather than ORT EP metadata alone:
    // a CPU-only container with a CUDA/MIGraphX-enabled `libonnxruntime` still advertises GPU EPs
    // even when 0 hardware GPUs are attached.
    let cuda_available = !nvidia_gpus.is_empty() && cuda_env_limit != Some(0);
    let rocm_available = amd_rocm_hw && rocm_env_limit != Some(0);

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
    let (cuda_env_limit, rocm_env_limit) = current_visible_device_limits();
    let nvidia_gpus = if cuda_env_limit == Some(0) {
        Vec::new()
    } else {
        detect_nvidia_gpus()
    };
    let (amd_rocm_hw, amd_gpus) = if rocm_env_limit == Some(0) {
        (false, Vec::new())
    } else {
        detect_amd_rocm_gpus()
    };
    probe_hardware_with_host(lang_dir, nvidia_gpus, amd_rocm_hw, amd_gpus)
}

fn validate_gpu_id(
    report: &HardwareReport,
    target_device: DeviceMode,
    gpu_id: u32,
    strict: bool,
    cuda_env_limit: Option<usize>,
    rocm_env_limit: Option<usize>,
    warnings: &mut Vec<String>,
) -> Result<u32> {
    let mut detected_count = (!report.gpu_names.is_empty()).then_some(report.gpu_names.len());
    let env_limit = match target_device {
        DeviceMode::Cuda => cuda_env_limit,
        DeviceMode::Rocm => rocm_env_limit,
        _ => None,
    };
    if let Some(limit) = env_limit
        && limit > 0
    {
        detected_count = Some(detected_count.map_or(limit, |c| c.min(limit)));
    }
    if let Some(count) = detected_count
        && (gpu_id as usize) >= count
    {
        let names_suffix = if report.gpu_names.is_empty() {
            String::new()
        } else {
            format!(": {}", report.gpu_names.join(", "))
        };
        let msg = format!(
            "requested gpu_id={gpu_id} is out of range; detected {count} GPU(s){names_suffix}"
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

#[allow(clippy::too_many_arguments)]
fn resolve_single_ep(
    requested: DeviceMode,
    ep_name: &str,
    feature_name: &str,
    unavailable_msg: String,
    gpu_id: u32,
    strict: bool,
    report: &HardwareReport,
    cuda_env_limit: Option<usize>,
    rocm_env_limit: Option<usize>,
) -> Result<ResolvedAccelerator> {
    let has_provider = report.onnxruntime_providers.iter().any(|p| p == ep_name);
    let has_feature = report
        .compiled_ep_features
        .iter()
        .any(|f| f == feature_name);
    let masked_by_env = (requested == DeviceMode::Cuda && cuda_env_limit == Some(0))
        || (requested == DeviceMode::Rocm && rocm_env_limit == Some(0));
    let hw_available = match requested {
        DeviceMode::Cuda => report.cuda_available,
        DeviceMode::Rocm => report.rocm_available,
        _ => true,
    };
    if hw_available && has_provider && has_feature && !masked_by_env {
        let mut warnings = Vec::new();
        let eff_gpu = validate_gpu_id(
            report,
            requested,
            gpu_id,
            strict,
            cuda_env_limit,
            rocm_env_limit,
            &mut warnings,
        )?;
        return Ok(ResolvedAccelerator {
            requested,
            resolved_device: requested,
            gpu_id: eff_gpu,
            onnx_providers: vec![ep_name.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: ep_name.to_owned(),
            warnings,
        });
    }
    let device_label = match requested {
        DeviceMode::Cuda => "NVIDIA CUDA",
        DeviceMode::Rocm => "AMD ROCm",
        DeviceMode::CoreMl => "Apple CoreML",
        DeviceMode::DirectMl => "Windows DirectML",
        DeviceMode::Auto | DeviceMode::Cpu => "GPU",
    };
    let msg = if masked_by_env {
        format!(
            "{device_label} was requested, but all GPUs are masked by visible-devices environment variables."
        )
    } else if has_provider && !has_feature {
        format!(
            "{ep_name} is present in ONNX Runtime, but this binary was compiled without `--features {feature_name}`."
        )
    } else if !hw_available && has_provider && has_feature {
        format!(
            "{device_label} was requested, but no live {device_label} GPU hardware was detected on this host."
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
    let (cuda_env_limit, rocm_env_limit) = current_visible_device_limits();
    resolve_accelerator_with_report_and_limits(
        device,
        gpu_id,
        strict,
        report,
        cuda_env_limit,
        rocm_env_limit,
    )
}

fn resolve_accelerator_with_report_and_limits(
    device: DeviceMode,
    gpu_id: u32,
    strict: bool,
    report: &HardwareReport,
    cuda_env_limit: Option<usize>,
    rocm_env_limit: Option<usize>,
) -> Result<ResolvedAccelerator> {
    if device == DeviceMode::Cpu {
        return Ok(cpu_accelerator(DeviceMode::Cpu, gpu_id, Vec::new()));
    }

    let has_provider = |ep: &str| report.onnxruntime_providers.iter().any(|p| p == ep);
    let has_feature = |feat: &str| report.compiled_ep_features.iter().any(|f| f == feat);

    let cuda_ready = report.cuda_available
        && has_provider(CUDA_EP)
        && has_feature("cuda")
        && cuda_env_limit != Some(0);
    let migraphx_ready = report.rocm_available
        && has_provider(MIGRAPHX_EP)
        && has_feature("migraphx")
        && rocm_env_limit != Some(0);
    let rocm_legacy_ready = report.rocm_available
        && has_provider(ROCM_EP)
        && has_feature("rocm")
        && rocm_env_limit != Some(0);

    let mut warnings = Vec::new();
    match device {
        DeviceMode::Cpu => unreachable!(),
        DeviceMode::Auto => {
            if cuda_ready {
                let eff_gpu = validate_gpu_id(
                    report,
                    DeviceMode::Cuda,
                    gpu_id,
                    strict,
                    cuda_env_limit,
                    rocm_env_limit,
                    &mut warnings,
                )?;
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
                let eff_gpu = validate_gpu_id(
                    report,
                    DeviceMode::Rocm,
                    gpu_id,
                    strict,
                    cuda_env_limit,
                    rocm_env_limit,
                    &mut warnings,
                )?;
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
            cuda_env_limit,
            rocm_env_limit,
        ),
        DeviceMode::Rocm => {
            if migraphx_ready || rocm_legacy_ready {
                let eff_gpu = validate_gpu_id(
                    report,
                    DeviceMode::Rocm,
                    gpu_id,
                    strict,
                    cuda_env_limit,
                    rocm_env_limit,
                    &mut warnings,
                )?;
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
            let msg = if rocm_env_limit == Some(0) {
                "AMD ROCm was requested, but all ROCm GPUs are masked by HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES.".to_owned()
            } else if has_provider(MIGRAPHX_EP) && !has_feature("migraphx") {
                "AMD MIGraphX provider is present in ONNX Runtime, but this binary was compiled without `--features migraphx`.".to_owned()
            } else if has_provider(ROCM_EP) && !has_feature("rocm") {
                "AMD ROCm provider is present in ONNX Runtime, but this binary was compiled without `--features rocm`.".to_owned()
            } else if !report.rocm_available
                && ((has_provider(MIGRAPHX_EP) && has_feature("migraphx"))
                    || (has_provider(ROCM_EP) && has_feature("rocm")))
            {
                "AMD ROCm was requested, but no live AMD ROCm GPU hardware was detected on this host."
                    .to_owned()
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
            cuda_env_limit,
            rocm_env_limit,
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
            cuda_env_limit,
            rocm_env_limit,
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

    let (cuda_env_limit, rocm_env_limit) = current_visible_device_limits();
    let nvidia_gpus = if cuda_env_limit == Some(0) {
        Vec::new()
    } else {
        detect_nvidia_gpus()
    };
    let (amd_rocm_hw, amd_gpus) = if rocm_env_limit == Some(0) {
        (false, Vec::new())
    } else {
        detect_amd_rocm_gpus()
    };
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

    #[test]
    fn visible_devices_masking_and_gpu_id_bounds() {
        assert_eq!(parse_visible_devices_limit(None), None);
        for masked in ["", "   ", "-1", "NoDevFiles", "none", "NONE"] {
            assert_eq!(
                parse_visible_devices_limit(Some(masked)),
                Some(0),
                "raw={masked:?}"
            );
        }
        assert_eq!(parse_visible_devices_limit(Some("0")), Some(1));
        assert_eq!(
            parse_visible_devices_limit(Some("GPU-uuid1,GPU-uuid2")),
            Some(2)
        );
        assert_eq!(parse_visible_devices_limit(Some("0,1,-1,2")), Some(2));
        assert_eq!(parse_visible_devices_limit(Some("0,none,1")), Some(1));

        assert_eq!(rocm_visible_devices_limit_from(None, None), None);
        assert_eq!(rocm_visible_devices_limit_from(Some(""), None), Some(0));
        assert_eq!(rocm_visible_devices_limit_from(None, Some("")), Some(0));
        assert_eq!(
            rocm_visible_devices_limit_from(Some("0,1"), Some("0")),
            Some(1)
        );
        assert_eq!(
            rocm_visible_devices_limit_from(Some("0,1"), Some("-1")),
            Some(0)
        );

        let empty_dir = tempfile::tempdir().unwrap();
        // CUDA masked -> probe_hardware reports CPU & 0 GPUs even if host has 2 GPUs.
        let rep_cuda_masked = probe_hardware_with_host_and_limits(
            Some(empty_dir.path()),
            vec!["NVIDIA GPU 0".to_owned(), "NVIDIA GPU 1".to_owned()],
            false,
            Vec::new(),
            Some(0),
            None,
        );
        assert!(!rep_cuda_masked.cuda_available);
        assert_eq!(rep_cuda_masked.gpu_vendor, "none");
        assert_eq!(rep_cuda_masked.recommended_device, DeviceMode::Cpu);
        assert!(rep_cuda_masked.gpu_names.is_empty());

        // ROCm masked -> probe_hardware reports CPU & 0 GPUs even if host has AMD GPU.
        let rep_rocm_masked = probe_hardware_with_host_and_limits(
            Some(empty_dir.path()),
            Vec::new(),
            true,
            vec!["AMD RX 7900".to_owned()],
            None,
            Some(0),
        );
        assert!(!rep_rocm_masked.rocm_available);
        assert_eq!(rep_rocm_masked.gpu_vendor, "none");
        assert_eq!(rep_rocm_masked.recommended_device, DeviceMode::Cpu);
        assert!(rep_rocm_masked.gpu_names.is_empty());

        // Resolver masking & narrowed gpu_id bounds.
        let two_cuda_rep = HardwareReport {
            platform: "linux (x86_64)".to_owned(),
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            available_cpus: 8,
            onnxruntime_installed: true,
            onnxruntime_version: Some("1.31.1".to_owned()),
            onnxruntime_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
            compiled_ep_features: vec!["cuda".to_owned()],
            gpu_vendor: "nvidia".to_owned(),
            gpu_names: vec!["NVIDIA GPU 0".to_owned(), "NVIDIA GPU 1".to_owned()],
            cuda_available: true,
            rocm_available: false,
            recommended_device: DeviceMode::Cuda,
        };
        let masked_auto = resolve_accelerator_with_report_and_limits(
            DeviceMode::Auto,
            0,
            false,
            &two_cuda_rep,
            Some(0),
            None,
        )
        .unwrap();
        assert_eq!(masked_auto.resolved_device, DeviceMode::Cpu);
        let masked_strict = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            0,
            true,
            &two_cuda_rep,
            Some(0),
            None,
        )
        .unwrap_err();
        assert!(matches!(masked_strict, PdfToCsvError::Runtime(_)));

        // Narrowed visible count=1 on 2-GPU host: gpu_id=0 ok, gpu_id=1 rejected strictly / falls back else.
        let narrow_ok = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            0,
            true,
            &two_cuda_rep,
            Some(1),
            None,
        )
        .unwrap();
        assert_eq!(narrow_ok.resolved_device, DeviceMode::Cuda);
        assert_eq!(narrow_ok.gpu_id, 0);

        let narrow_err = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            1,
            true,
            &two_cuda_rep,
            Some(1),
            None,
        )
        .unwrap_err();
        assert!(matches!(narrow_err, PdfToCsvError::InvalidConfig(_)));
        assert!(narrow_err.to_string().contains("detected 1 GPU"));

        let narrow_fb = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            1,
            false,
            &two_cuda_rep,
            Some(1),
            None,
        )
        .unwrap();
        assert_eq!(narrow_fb.resolved_device, DeviceMode::Cuda);
        assert_eq!(narrow_fb.gpu_id, 0);
        assert!(
            narrow_fb
                .warnings
                .iter()
                .any(|w| w.contains("out of range"))
        );

        // ROCm masking & narrowed bounds.
        let two_rocm_rep = HardwareReport {
            platform: "linux (x86_64)".to_owned(),
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            available_cpus: 8,
            onnxruntime_installed: true,
            onnxruntime_version: Some("1.31.1".to_owned()),
            onnxruntime_providers: vec![MIGRAPHX_EP.to_owned(), CPU_EP.to_owned()],
            compiled_ep_features: vec!["migraphx".to_owned()],
            gpu_vendor: "amd".to_owned(),
            gpu_names: vec!["AMD GPU 0".to_owned(), "AMD GPU 1".to_owned()],
            cuda_available: false,
            rocm_available: true,
            recommended_device: DeviceMode::Rocm,
        };
        let rocm_masked = resolve_accelerator_with_report_and_limits(
            DeviceMode::Auto,
            0,
            false,
            &two_rocm_rep,
            None,
            Some(0),
        )
        .unwrap();
        assert_eq!(rocm_masked.resolved_device, DeviceMode::Cpu);
        let rocm_err = resolve_accelerator_with_report_and_limits(
            DeviceMode::Rocm,
            1,
            true,
            &two_rocm_rep,
            None,
            Some(1),
        )
        .unwrap_err();
        assert!(matches!(rocm_err, PdfToCsvError::InvalidConfig(_)));
        assert!(rocm_err.to_string().contains("detected 1 GPU"));
    }

    #[cfg(unix)]
    #[test]
    fn cgroup_leaf_permission_error_falls_back_to_root() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().unwrap();
        let cg_root = tmp.path().join("cgroup");
        let restricted = cg_root.join("restricted");
        let pod = restricted.join("pod");
        std::fs::create_dir_all(&pod).unwrap();
        std::fs::write(cg_root.join("cpu.max"), "200000 100000\n").unwrap();
        std::fs::write(pod.join("cpu.max"), "100000 100000\n").unwrap();
        let proc_cg = tmp.path().join("proc_cgroup");
        std::fs::write(&proc_cg, "0::/restricted/pod\n").unwrap();

        struct RestoreDirMode(std::path::PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let _restore = RestoreDirMode(restricted.clone());
        std::fs::set_permissions(&restricted, std::fs::Permissions::from_mode(0o000)).unwrap();
        let limit = read_cgroup_cpu_limit_from(&cg_root, &tmp.path().join("cg1"), &proc_cg);
        drop(_restore);

        // Non-root receives PermissionDenied on leaf canonicalize and falls back cleanly to root=2.
        assert!(limit == Some(2) || limit == Some(1));
    }

    #[test]
    fn cpu_only_host_with_gpu_ort_ep_stays_on_cpu_and_devfs_probe_counts_nvidia_nodes() {
        // Simulated CPU-only container with CUDA & MIGraphX EPs compiled/present in ORT but 0 live GPUs.
        let cpu_host_with_gpu_ort = HardwareReport {
            platform: "linux (x86_64)".to_owned(),
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            available_cpus: 8,
            onnxruntime_installed: true,
            onnxruntime_version: Some("1.31.1".to_owned()),
            onnxruntime_providers: vec![
                CUDA_EP.to_owned(),
                MIGRAPHX_EP.to_owned(),
                CPU_EP.to_owned(),
            ],
            compiled_ep_features: vec!["cuda".to_owned(), "migraphx".to_owned()],
            gpu_vendor: "none".to_owned(),
            gpu_names: Vec::new(),
            cuda_available: false,
            rocm_available: false,
            recommended_device: DeviceMode::Cpu,
        };

        let auto_acc = resolve_accelerator_with_report_and_limits(
            DeviceMode::Auto,
            0,
            false,
            &cpu_host_with_gpu_ort,
            None,
            None,
        )
        .unwrap();
        assert_eq!(auto_acc.resolved_device, DeviceMode::Cpu);
        assert_eq!(auto_acc.onnx_primary_provider, CPU_EP);
        assert!(auto_acc.warnings.is_empty());

        let cuda_fb = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            0,
            false,
            &cpu_host_with_gpu_ort,
            None,
            None,
        )
        .unwrap();
        assert_eq!(cuda_fb.resolved_device, DeviceMode::Cpu);
        assert!(
            cuda_fb
                .warnings
                .iter()
                .any(|w| w.contains("no live NVIDIA CUDA GPU hardware"))
        );
        assert!(
            !cuda_fb
                .warnings
                .iter()
                .any(|w| w.contains("CUDAExecutionProvider is unavailable"))
        );

        let cuda_strict = resolve_accelerator_with_report_and_limits(
            DeviceMode::Cuda,
            0,
            true,
            &cpu_host_with_gpu_ort,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(cuda_strict, PdfToCsvError::Runtime(_)));

        let rocm_strict = resolve_accelerator_with_report_and_limits(
            DeviceMode::Rocm,
            0,
            true,
            &cpu_host_with_gpu_ort,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(rocm_strict, PdfToCsvError::Runtime(_)));

        // probe_hardware_with_host_and_limits with 0 host GPUs never reports cuda/rocm available.
        let empty = tempfile::tempdir().unwrap();
        let probed = probe_hardware_with_host_and_limits(
            Some(empty.path()),
            Vec::new(),
            false,
            Vec::new(),
            None,
            None,
        );
        assert!(!probed.cuda_available);
        assert!(!probed.rocm_available);
        assert_eq!(probed.recommended_device, DeviceMode::Cpu);

        // Linux `/dev/nvidia*` devfs fallback counts only numeric `nvidia<N>` nodes when `nvidiactl` exists.
        let fake_dev = empty.path().join("dev");
        std::fs::create_dir_all(&fake_dev).unwrap();
        std::fs::write(fake_dev.join("nvidia0"), b"").unwrap();
        assert_eq!(detect_nvidia_devfs_gpu_count(&fake_dev), 0);
        std::fs::write(fake_dev.join("nvidiactl"), b"").unwrap();
        std::fs::write(fake_dev.join("nvidia1"), b"").unwrap();
        std::fs::write(fake_dev.join("nvidia-uvm"), b"").unwrap();
        assert_eq!(detect_nvidia_devfs_gpu_count(&fake_dev), 2);
    }
}
