use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::TensorRef;

use crate::error::{PdfToCsvError, Result};
use crate::hardware::{CPU_EP, ROCM_EP, ResolvedAccelerator, compute_ort_intra_threads};
use crate::models::DeviceMode;
use crate::runtime::{OrtRuntimeVariant, ensure_ort_environment};

#[derive(Debug, Clone)]
pub(crate) struct SessionConfig {
    pub accelerator: ResolvedAccelerator,
    pub strict_device: bool,
    pub intra_threads: usize,
    pub enable_cpu_mem_arena: bool,
    pub lang_dir: Option<PathBuf>,
}

pub(crate) fn cpu_accelerator_default() -> ResolvedAccelerator {
    ResolvedAccelerator {
        requested: DeviceMode::Cpu,
        resolved_device: DeviceMode::Cpu,
        gpu_id: 0,
        onnx_providers: vec![CPU_EP.to_owned()],
        onnx_primary_provider: CPU_EP.to_owned(),
        warnings: Vec::new(),
    }
}

pub(crate) fn ort_runtime_variant_for(acc: &ResolvedAccelerator) -> OrtRuntimeVariant {
    match acc.resolved_device {
        DeviceMode::Cuda => {
            if cfg!(feature = "cuda") {
                OrtRuntimeVariant::Cuda
            } else {
                OrtRuntimeVariant::Cpu
            }
        }
        DeviceMode::Rocm => {
            let has_rocm = cfg!(feature = "rocm")
                && (acc.onnx_primary_provider == ROCM_EP
                    || acc.onnx_providers.iter().any(|p| p == ROCM_EP));
            let has_migraphx = cfg!(feature = "migraphx") && acc.onnx_primary_provider != ROCM_EP;
            if has_rocm || has_migraphx {
                OrtRuntimeVariant::Migraphx
            } else {
                OrtRuntimeVariant::Cpu
            }
        }
        DeviceMode::Cpu | DeviceMode::Auto | DeviceMode::CoreMl | DeviceMode::DirectMl => {
            OrtRuntimeVariant::Cpu
        }
    }
}

pub(crate) fn resolve_pool_thread_budget(
    acc: &ResolvedAccelerator,
    workers: Option<usize>,
    intra_threads: Option<usize>,
    total_cpus: usize,
    max_default_intra: Option<usize>,
) -> (usize, usize) {
    let avail = total_cpus.max(1);
    let cpu_cap = avail.clamp(1, 8);
    let pool_size = if acc.use_gpu() {
        1
    } else {
        let requested = workers.map_or(cpu_cap, |w| w.max(1).min(cpu_cap));
        match intra_threads {
            Some(t) => requested.min((avail / t.max(1)).max(1)),
            None => requested,
        }
    };
    let eff_intra = match intra_threads {
        Some(t) => t.max(1),
        None => {
            let raw = compute_ort_intra_threads(pool_size, avail);
            match max_default_intra {
                Some(cap) => raw.min(cap.max(1)),
                None => raw,
            }
        }
    };
    (pool_size, eff_intra)
}

#[cfg(any(
    feature = "cuda",
    feature = "migraphx",
    feature = "rocm",
    feature = "coreml",
    feature = "directml"
))]
fn with_strict_mode(
    ep: ExecutionProviderDispatch,
    strict_device: bool,
) -> ExecutionProviderDispatch {
    if strict_device {
        ep.error_on_failure()
    } else {
        ep.fail_silently()
    }
}

#[cfg(any(
    feature = "cuda",
    feature = "migraphx",
    feature = "rocm",
    feature = "directml"
))]
fn gpu_device_id(acc: &ResolvedAccelerator) -> Result<i32> {
    i32::try_from(acc.gpu_id).map_err(|_| {
        PdfToCsvError::InvalidConfig(format!("gpu_id {} exceeds i32::MAX", acc.gpu_id))
    })
}

#[cfg(not(all(
    feature = "cuda",
    feature = "migraphx",
    feature = "rocm",
    feature = "coreml",
    feature = "directml"
)))]
fn missing_ep_feature_error(label: &str, feature: &str) -> PdfToCsvError {
    PdfToCsvError::Runtime(format!(
        "{label} execution provider was requested with strict_device=true, \
         but this binary was compiled without `--features {feature}`."
    ))
}

fn ep_dispatches_for(
    acc: &ResolvedAccelerator,
    strict_device: bool,
    enable_cpu_mem_arena: bool,
) -> Result<Vec<ExecutionProviderDispatch>> {
    let mut eps = Vec::new();
    match acc.resolved_device {
        DeviceMode::Cpu | DeviceMode::Auto => {}
        DeviceMode::Cuda => {
            #[cfg(feature = "cuda")]
            {
                let dev_id = gpu_device_id(acc)?;
                eps.push(with_strict_mode(
                    ort::ep::CUDA::default().with_device_id(dev_id).build(),
                    strict_device,
                ));
            }
            #[cfg(not(feature = "cuda"))]
            if strict_device {
                return Err(missing_ep_feature_error("NVIDIA CUDA", "cuda"));
            }
        }
        DeviceMode::Rocm => {
            if acc.onnx_primary_provider == ROCM_EP {
                #[cfg(feature = "rocm")]
                {
                    let dev_id = gpu_device_id(acc)?;
                    eps.push(with_strict_mode(
                        ort::ep::ROCm::default().with_device_id(dev_id).build(),
                        strict_device,
                    ));
                }
                #[cfg(not(feature = "rocm"))]
                if strict_device {
                    return Err(missing_ep_feature_error("AMD ROCm", "rocm"));
                }
            } else {
                #[cfg(feature = "migraphx")]
                {
                    let dev_id = gpu_device_id(acc)?;
                    eps.push(with_strict_mode(
                        ort::ep::MIGraphX::default().with_device_id(dev_id).build(),
                        strict_device,
                    ));
                }
                #[cfg(not(feature = "migraphx"))]
                {
                    #[cfg(feature = "rocm")]
                    if acc.onnx_providers.iter().any(|p| p == ROCM_EP) {
                        let dev_id = gpu_device_id(acc)?;
                        eps.push(with_strict_mode(
                            ort::ep::ROCm::default().with_device_id(dev_id).build(),
                            strict_device,
                        ));
                    } else if strict_device {
                        return Err(missing_ep_feature_error("AMD MIGraphX", "migraphx"));
                    }
                    #[cfg(not(feature = "rocm"))]
                    if strict_device {
                        return Err(missing_ep_feature_error("AMD MIGraphX", "migraphx"));
                    }
                }
            }
        }
        DeviceMode::CoreMl => {
            #[cfg(feature = "coreml")]
            {
                let _ = acc.gpu_id;
                eps.push(with_strict_mode(
                    ort::ep::CoreML::default().build(),
                    strict_device,
                ));
            }
            #[cfg(not(feature = "coreml"))]
            if strict_device {
                return Err(missing_ep_feature_error("Apple CoreML", "coreml"));
            }
        }
        DeviceMode::DirectMl => {
            #[cfg(feature = "directml")]
            {
                let dev_id = gpu_device_id(acc)?;
                eps.push(with_strict_mode(
                    ort::ep::DirectML::default().with_device_id(dev_id).build(),
                    strict_device,
                ));
            }
            #[cfg(not(feature = "directml"))]
            if strict_device {
                return Err(missing_ep_feature_error("Windows DirectML", "directml"));
            }
        }
    }

    if !strict_device || !acc.use_gpu() {
        eps.push(
            ort::ep::CPU::default()
                .with_arena_allocator(enable_cpu_mem_arena)
                .build(),
        );
    }

    Ok(eps)
}

pub(crate) fn build_ort_session(model_path: &Path, config: &SessionConfig) -> Result<Session> {
    if !model_path.is_file() {
        return Err(PdfToCsvError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("ONNX model file not found: {}", model_path.display()),
        )));
    }
    // Validate EP feature availability before initializing/downloading any ORT runtime binary.
    let eps = ep_dispatches_for(
        &config.accelerator,
        config.strict_device,
        config.enable_cpu_mem_arena,
    )?;
    let variant = ort_runtime_variant_for(&config.accelerator);
    let env = ensure_ort_environment(config.lang_dir.as_deref(), variant)?;

    let map_builder_err = |err: ort::Error<SessionBuilder>| {
        PdfToCsvError::Runtime(format!(
            "failed configuring ONNX Runtime session for {}: {err}",
            model_path.display()
        ))
    };

    let mut builder = Session::builder(env)
        .map_err(|err| {
            PdfToCsvError::Runtime(format!("failed creating ORT session builder: {err}"))
        })?
        .with_no_environment_execution_providers()
        .map_err(map_builder_err)?
        .with_intra_threads(config.intra_threads.max(1))
        .map_err(map_builder_err)?
        .with_inter_threads(1)
        .map_err(map_builder_err)?
        .with_log_level(ort::logging::LogLevel::Error)
        .map_err(map_builder_err)?
        .with_execution_providers(eps)
        .map_err(map_builder_err)?;

    builder.commit_from_file(model_path).map_err(|err| {
        PdfToCsvError::Runtime(format!(
            "failed loading ONNX model {}: {err}",
            model_path.display()
        ))
    })
}

struct PoolState {
    idle: Vec<Session>,
    created: usize,
}

struct SlotReservation<'a> {
    pool: &'a SessionPool,
    armed: bool,
}

impl Drop for SlotReservation<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.created = guard.created.saturating_sub(1);
            self.pool.available.notify_one();
        }
    }
}

/// Thread-safe bounded pool of `ort::session::Session` instances.
///
/// Lazily scales up to `max_sessions` when parallel worker threads contend so concurrent pages do
/// not serialize behind a single session mutex, while keeping `max_sessions = 1` on GPU to protect VRAM.
pub(crate) struct SessionPool {
    model_path: PathBuf,
    config: SessionConfig,
    max_sessions: usize,
    input_names: Vec<String>,
    output_names: Vec<String>,
    character_metadata: Option<String>,
    state: Mutex<PoolState>,
    available: Condvar,
}

impl SessionPool {
    pub(crate) fn new(
        model_path: PathBuf,
        config: SessionConfig,
        max_sessions: usize,
    ) -> Result<Self> {
        let cap = max_sessions.max(1);
        let first = build_ort_session(&model_path, &config)?;
        let input_names = first.inputs().iter().map(|i| i.name().to_owned()).collect();
        let output_names = first
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();
        let character_metadata = first
            .metadata()
            .ok()
            .and_then(|meta| meta.custom("character"));
        Ok(Self {
            model_path,
            config,
            max_sessions: cap,
            input_names,
            output_names,
            character_metadata,
            state: Mutex::new(PoolState {
                idle: vec![first],
                created: 1,
            }),
            available: Condvar::new(),
        })
    }

    pub(crate) fn input_name_or(&self, fallback: &str) -> String {
        self.input_names
            .first()
            .cloned()
            .unwrap_or_else(|| fallback.to_owned())
    }

    pub(crate) fn output_names(&self) -> &[String] {
        &self.output_names
    }

    pub(crate) fn character_metadata(&self) -> Option<&str> {
        self.character_metadata.as_deref()
    }

    pub(crate) fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    pub(crate) fn intra_threads(&self) -> usize {
        self.config.intra_threads
    }

    pub(crate) fn created_sessions(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).created
    }

    pub(crate) fn run_f32_first_with<F, T>(
        &self,
        fallback_input_name: &str,
        shape: &[usize],
        data: &[f32],
        label: &str,
        f: F,
    ) -> Result<T>
    where
        F: FnOnce(&[i64], &[f32]) -> Result<T>,
    {
        let input_name = self.input_name_or(fallback_input_name);
        let input_tensor = TensorRef::from_array_view((shape, data)).map_err(|err| {
            PdfToCsvError::Runtime(format!("failed creating {label} input tensor: {err}"))
        })?;
        let mut session = self.checkout()?;
        let outputs = session
            .run(ort::inputs![input_name.as_str() => input_tensor])
            .map_err(|err| PdfToCsvError::Runtime(format!("{label} inference failed: {err}")))?;
        if outputs.len() == 0 {
            return Err(PdfToCsvError::Runtime(format!(
                "{label} model returned 0 outputs"
            )));
        }
        let (out_shape, out_data) = outputs[0].try_extract_tensor::<f32>().map_err(|err| {
            PdfToCsvError::Runtime(format!("failed reading {label} output tensor: {err}"))
        })?;
        f(out_shape, out_data)
    }

    pub(crate) fn checkout(&self) -> Result<SessionLease<'_>> {
        enum Action {
            Reuse(Session),
            Spawn,
        }

        let action = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(session) = guard.idle.pop() {
                    break Action::Reuse(session);
                }
                if guard.created < self.max_sessions {
                    guard.created += 1;
                    break Action::Spawn;
                }
                guard = self
                    .available
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
        };

        let session = match action {
            Action::Reuse(s) => s,
            Action::Spawn => {
                let mut reservation = SlotReservation {
                    pool: self,
                    armed: true,
                };
                let created = build_ort_session(&self.model_path, &self.config)?;
                reservation.armed = false;
                created
            }
        };

        Ok(SessionLease {
            pool: self,
            session: Some(session),
        })
    }
}

pub(crate) struct SessionLease<'a> {
    pool: &'a SessionPool,
    session: Option<Session>,
}

impl Deref for SessionLease<'_> {
    type Target = Session;

    fn deref(&self) -> &Self::Target {
        self.session
            .as_ref()
            .expect("SessionLease always holds a Session until dropped")
    }
}

impl DerefMut for SessionLease<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.session
            .as_mut()
            .expect("SessionLease always holds a Session until dropped")
    }
}

impl Drop for SessionLease<'_> {
    fn drop(&mut self) {
        let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(session) = self.session.take() {
            guard.idle.push(session);
        } else {
            guard.created = guard.created.saturating_sub(1);
        }
        self.pool.available.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{CUDA_EP, MIGRAPHX_EP};

    #[test]
    fn ort_runtime_variant_matches_compiled_features_and_device_mode() {
        let cpu_acc = cpu_accelerator_default();
        assert_eq!(ort_runtime_variant_for(&cpu_acc), OrtRuntimeVariant::Cpu);

        let cuda_acc = ResolvedAccelerator {
            requested: DeviceMode::Cuda,
            resolved_device: DeviceMode::Cuda,
            gpu_id: 0,
            onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: CUDA_EP.to_owned(),
            warnings: Vec::new(),
        };
        assert_eq!(
            ort_runtime_variant_for(&cuda_acc),
            if cfg!(feature = "cuda") {
                OrtRuntimeVariant::Cuda
            } else {
                OrtRuntimeVariant::Cpu
            }
        );

        let migraphx_acc = ResolvedAccelerator {
            requested: DeviceMode::Rocm,
            resolved_device: DeviceMode::Rocm,
            gpu_id: 0,
            onnx_providers: vec![MIGRAPHX_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: MIGRAPHX_EP.to_owned(),
            warnings: Vec::new(),
        };
        assert_eq!(
            ort_runtime_variant_for(&migraphx_acc),
            if cfg!(feature = "migraphx") {
                OrtRuntimeVariant::Migraphx
            } else {
                OrtRuntimeVariant::Cpu
            }
        );

        let rocm_acc = ResolvedAccelerator {
            requested: DeviceMode::Rocm,
            resolved_device: DeviceMode::Rocm,
            gpu_id: 0,
            onnx_providers: vec![ROCM_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: ROCM_EP.to_owned(),
            warnings: Vec::new(),
        };
        assert_eq!(
            ort_runtime_variant_for(&rocm_acc),
            if cfg!(feature = "rocm") {
                OrtRuntimeVariant::Migraphx
            } else {
                OrtRuntimeVariant::Cpu
            }
        );
    }

    #[test]
    fn resolve_pool_thread_budget_prevents_oversubscription_across_core_counts() {
        let cpu_acc = cpu_accelerator_default();
        let cuda_acc = ResolvedAccelerator {
            requested: DeviceMode::Cuda,
            resolved_device: DeviceMode::Cuda,
            gpu_id: 0,
            onnx_providers: vec![CUDA_EP.to_owned(), CPU_EP.to_owned()],
            onnx_primary_provider: CUDA_EP.to_owned(),
            warnings: Vec::new(),
        };

        for cpus in [1usize, 2, 4, 5, 6, 7, 8, 16, 24] {
            let (layout_pool, layout_intra) =
                resolve_pool_thread_budget(&cpu_acc, None, None, cpus, None);
            assert_eq!(layout_pool, cpus.clamp(1, 8));
            assert_eq!(layout_intra, compute_ort_intra_threads(layout_pool, cpus));
            assert!(layout_pool * layout_intra <= cpus);

            let (ori_pool, ori_intra) =
                resolve_pool_thread_budget(&cpu_acc, None, None, cpus, Some(4));
            assert_eq!(ori_pool, cpus.clamp(1, 8));
            assert_eq!(ori_intra, compute_ort_intra_threads(ori_pool, cpus).min(4));
            assert!(ori_pool * ori_intra <= cpus);

            let (single_pool, single_intra) =
                resolve_pool_thread_budget(&cpu_acc, Some(1), None, cpus, None);
            assert_eq!(single_pool, 1);
            assert_eq!(single_intra, compute_ort_intra_threads(1, cpus));
            assert!(single_intra <= cpus);

            let (single_ori_pool, single_ori_intra) =
                resolve_pool_thread_budget(&cpu_acc, Some(1), None, cpus, Some(4));
            assert_eq!(single_ori_pool, 1);
            assert_eq!(single_ori_intra, compute_ort_intra_threads(1, cpus).min(4));

            let (gpu_pool, gpu_intra) =
                resolve_pool_thread_budget(&cuda_acc, None, None, cpus, None);
            assert_eq!(gpu_pool, 1);
            assert_eq!(gpu_intra, compute_ort_intra_threads(1, cpus));
        }

        // Explicit intra_threads caps pool size to avoid oversubscription.
        assert_eq!(
            resolve_pool_thread_budget(&cpu_acc, None, Some(4), 8, None),
            (2, 4)
        );
        assert_eq!(
            resolve_pool_thread_budget(&cpu_acc, Some(4), None, 24, None),
            (4, 4)
        );
    }
}
