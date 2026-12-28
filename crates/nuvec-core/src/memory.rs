//! Memory statistics and limits (MLX's `mx.get_active_memory`, `mx.set_memory_limit`, …),
//! in bytes, of the GPU's allocator: Metal's, or CUDA's once CUDA is the default device or
//! has run something. Without a GPU the statistics are zero and setting a limit returns 0
//! and changes nothing, as MLX's CPU build.

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
use nuvec_gpu::Device;
#[cfg(all(feature = "cuda", target_os = "linux"))]
use nuvec_gpu::cuda::Device;

pub use nuvec_gpu::MemoryStats;

use crate::{Error, Result};

/// Static CUDA facts for device zero. Separate from managed allocator counters.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CudaDeviceInfo {
    /// Driver-reported device name.
    pub name: String,
    /// Compute capability as (major, minor).
    pub compute_capability: (u32, u32),
    /// The device's UUID, as `nvidia-smi` prints it (`GPU-…`).
    pub uuid: String,
    /// Total device memory in bytes. This is neither free space nor an admission budget.
    pub total_bytes: u64,
    /// Whether the GPU shares the system's memory (DGX Spark, Jetson). `total_bytes` is then the
    /// whole machine's, and other programs need their part.
    pub integrated: bool,
    /// Bytes no process uses at the time of the call.
    pub free_bytes: u64,
    /// CUDA version supported by the driver, e.g. 13020 for 13.2.
    pub driver_version: u32,
    /// Installed NVIDIA driver release, e.g. 595.112.07. Absent if it is unknown.
    pub driver_release: Option<String>,
}

/// Probe CUDA device zero without selecting it or evaluating pending work.
/// May initialize the shared runtime. Returns an error on unsupported builds
/// or if the driver or device is unavailable.
pub fn cuda_device_info() -> Result<CudaDeviceInfo> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let backend = |e: &nuvec_gpu::cuda::CudaError| Error::Backend(e.to_string());
        let device = Device::shared().map_err(backend)?;
        let info = device.info();
        let mut uuid = String::from("GPU");
        for (i, byte) in device.uuid().map_err(|e| backend(&e))?.iter().enumerate() {
            let dash = if matches!(i, 0 | 4 | 6 | 8 | 10) {
                "-"
            } else {
                ""
            };
            uuid += &format!("{dash}{byte:02x}");
        }
        Ok(CudaDeviceInfo {
            name: info.name.clone(),
            compute_capability: info.compute_capability,
            uuid,
            total_bytes: info.total_memory,
            integrated: info.integrated,
            free_bytes: device.free_memory().map_err(|e| backend(&e))? as u64,
            driver_version: info.driver_version,
            driver_release: nuvec_gpu::cuda::driver_release(),
        })
    }
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    Err(Error::Backend(
        "CUDA arrays require Linux and the cuda feature".into(),
    ))
}

/// Process-wide counters for nuvec on CUDA device zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CudaStats {
    /// Rounded bytes in live managed allocations.
    pub active_bytes: usize,
    /// High water mark of active bytes since allocator creation or reset.
    pub peak_bytes: usize,
    /// Bytes in free blocks retained for reuse.
    pub cached_bytes: usize,
    /// Successful requests for new driver allocations.
    pub system_allocations: u64,
    /// Kernel launches including packing kernels, excluding driver memory transfers.
    pub kernel_launches: u64,
}

/// Read counters without evaluating graphs or synchronizing. Returns `None`
/// outside a CUDA scope. Concurrent activity can occur between counter reads.
/// Managed bytes do not measure physical GPU residency.
pub fn cuda_stats() -> Option<CudaStats> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    if crate::default_stream().device.kind == crate::DeviceKind::Cuda {
        let device = Device::shared().ok()?;
        let stats = device.memory();
        return Some(CudaStats {
            active_bytes: stats.active,
            peak_bytes: stats.peak,
            cached_bytes: stats.cache,
            system_allocations: stats.system_allocations,
            kernel_launches: device.kernel_launches(),
        });
    }
    None
}

#[cfg(not(all(feature = "cuda", target_os = "linux")))]
fn device() -> Option<&'static Device> {
    Device::shared()
}

/// Never starts CUDA for a program that stays on the CPU.
#[cfg(all(feature = "cuda", target_os = "linux"))]
fn device() -> Option<&'static Device> {
    match crate::default_stream().device.kind {
        crate::DeviceKind::Cuda => Device::shared().ok(),
        _ => Device::started(),
    }
}

/// How many more bytes of arrays the GPU can hold without paging, the allocator's cache
/// included: what is left of Metal's recommended working set, or of the CUDA memory limit
/// and the memory other processes leave. `None` without a GPU.
pub fn available_memory() -> Option<usize> {
    let device = device()?;
    let stats = device.memory();
    #[cfg(not(all(feature = "cuda", target_os = "linux")))]
    let bytes =
        (device.info().recommended_working_set as usize).saturating_sub(stats.active_with_mapped);
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    let bytes = {
        let left = stats.memory_limit.saturating_sub(stats.active);
        device
            .free_memory()
            .map_or(left, |free| left.min(free + stats.cache))
    };
    Some(bytes)
}

/// The machine's physical memory in bytes, with or without a GPU (0 where the OS does
/// not say): budgets work the same in CPU-only builds and tests.
pub fn physical_memory() -> u64 {
    nuvec_gpu::physical_memory()
}

/// Every statistic and limit at once.
pub fn stats() -> MemoryStats {
    device().map(Device::memory).unwrap_or_default()
}

/// Memory held by live arrays, memory-mapped checkpoints included (MLX's
/// `get_active_memory`, which counts the weights MLX copies).
pub fn active_memory() -> usize {
    stats().active_with_mapped
}

/// The highest [`active_memory`] since the start or the last [`reset_peak_memory`] (MLX's
/// `get_peak_memory`).
pub fn peak_memory() -> usize {
    stats().peak_with_mapped
}

/// Memory held in the allocator's cache for reuse (MLX's `get_cache_memory`).
pub fn cache_memory() -> usize {
    stats().cache
}

/// Resets the peak to the current use (MLX's `reset_peak_memory`).
pub fn reset_peak_memory() {
    if let Some(d) = device() {
        d.reset_peak();
    }
}

/// Sets the memory limit and returns the previous one (MLX's `set_memory_limit`).
/// Allocations and mappings that would pass it fail with an out-of-memory error
/// ([`Error::is_oom`]); MLX treats its limit as a guideline.
pub fn set_memory_limit(bytes: usize) -> usize {
    device().map_or(0, |d| d.set_memory_limit(bytes))
}

/// Sets the cache limit, trimming the cache to it, and returns the previous one (MLX's
/// `set_cache_limit`).
pub fn set_cache_limit(bytes: usize) -> usize {
    device().map_or(0, |d| d.set_cache_limit(bytes))
}

/// Sets the wired limit and returns the previous one (MLX's `set_wired_limit`): memory
/// kept resident while Metal work runs. Above the device's recommended working set it is
/// an error. Without Metal it is 0 and stays 0.
pub fn set_wired_limit(bytes: usize) -> Result<usize> {
    let Some(d) = nuvec_gpu::Device::shared() else {
        return Ok(0);
    };
    d.set_wired_limit(bytes).map_err(|e| match e {
        nuvec_gpu::GpuError::InvalidArgument(msg) => Error::InvalidArgument(msg),
        e => Error::Backend(e.to_string()),
    })
}

/// Whether memory can be wired on this system (residency sets: a Metal 3 GPU).
pub fn can_wire() -> bool {
    nuvec_gpu::Device::shared().is_some_and(nuvec_gpu::Device::can_wire)
}

/// Releases every cached buffer (MLX's `clear_cache`).
pub fn clear_cache() {
    if let Some(d) = device() {
        d.clear_cache();
    }
}
