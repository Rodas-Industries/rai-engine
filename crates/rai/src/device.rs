//! Device selection: CPU, GPU (CUDA) or hybrid (some layers on each).

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeviceMode {
    /// GPU when the engine was built with CUDA and a device is present, else CPU.
    #[default]
    Auto,
    Cpu,
    Gpu,
    /// `gpu_layers` transformer layers on the GPU, the rest on the CPU.
    Hybrid,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceConfig {
    pub mode: DeviceMode,
    /// CUDA device index.
    pub gpu: usize,
    /// Hybrid mode: how many layers (counted from the first) go to the GPU.
    /// `None` = as many as `gpu_memory_fraction` allows.
    pub gpu_layers: Option<usize>,
    /// Fraction of free VRAM the engine may use when sizing `gpu_layers`.
    pub gpu_memory_fraction: f32,
    /// Put modality encoders (vision/audio/3D) on the GPU too.
    pub encoders_on_gpu: bool,
    /// Fall back to the CPU instead of failing when the GPU is unavailable.
    pub fallback_to_cpu: bool,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        DeviceConfig {
            mode: DeviceMode::Auto,
            gpu: 0,
            gpu_layers: None,
            gpu_memory_fraction: 0.9,
            encoders_on_gpu: true,
            fallback_to_cpu: true,
        }
    }
}

/// What the current build/machine offers.
pub fn devices() -> serde_json::Value {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cores = physical_cores();
    serde_json::json!({
        "cpu": { "threads": threads, "cores": cores, "arch": std::env::consts::ARCH, "simd": crate::simd::active() },
        "cuda": cuda_devices(),
        "cuda_compiled": cfg!(feature = "cuda"),
    })
}

#[cfg(feature = "cuda")]
fn cuda_devices() -> serde_json::Value {
    serde_json::Value::Array(crate::nn::cuda::list_devices())
}

#[cfg(not(feature = "cuda"))]
fn cuda_devices() -> serde_json::Value {
    serde_json::Value::Array(vec![])
}

/// Is at least one CUDA device usable?
pub fn cuda_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        !crate::nn::cuda::list_devices().is_empty()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Physical cores (Linux: distinct package/core pairs in sysfs), else the logical CPU count.
pub fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    #[cfg(target_os = "linux")]
    {
        let mut cores = std::collections::BTreeSet::new();
        if let Ok(dir) = std::fs::read_dir("/sys/devices/system/cpu") {
            for e in dir.flatten() {
                let name = e.file_name();
                let name = name.to_string_lossy();
                if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) || name.len() == 3 {
                    continue;
                }
                let read = |f: &str| std::fs::read_to_string(e.path().join("topology").join(f)).ok();
                if let (Some(pkg), Some(core)) = (read("physical_package_id"), read("core_id")) {
                    cores.insert((pkg.trim().to_string(), core.trim().to_string()));
                }
            }
        }
        if !cores.is_empty() {
            return cores.len().min(logical);
        }
    }
    logical
}
