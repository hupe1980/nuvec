//! Memory statistics and limits (MLX's `mx.get_active_memory`, `mx.set_memory_limit`, …),
//! in bytes, of the shared Metal device's allocator. Without a Metal device the
//! statistics are zero and setting a limit returns 0 and changes nothing, as MLX's CPU
//! build. For CUDA, use [`cuda_stats`] in a CUDA scope.

use nuvec_gpu::Device;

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
    /// Total device memory in bytes. This is neither free space nor an admission budget.
    pub total_bytes: u64,
    /// CUDA version supported by the driver, e.g. 13020 for 13.2.
    pub driver_version: u32,
    /// Installed NVIDIA driver release, e.g. 595.112.07. Absent if NVML is unavailable.
    pub driver_release: Option<String>,
}

/// Probe CUDA device zero without selecting it or evaluating pending work.
/// May initialize the shared runtime. Returns an error on unsupported builds
/// or if the driver or device is unavailable.
pub fn cuda_device_info() -> Result<CudaDeviceInfo> {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        let info = nuvec_gpu::cuda::Device::shared()
            .map_err(|e| Error::Backend(e.to_string()))?
            .info();
        Ok(CudaDeviceInfo {
            name: info.name.clone(),
            compute_capability: info.compute_capability,
            total_bytes: info.total_memory,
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
        let device = nuvec_gpu::cuda::Device::shared().ok()?;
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

fn device() -> Option<&'static Device> {
    Device::shared()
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
/// kept resident while GPU work runs. Above the device's recommended working set it is
/// an error.
pub fn set_wired_limit(bytes: usize) -> Result<usize> {
    let Some(d) = device() else {
        return Ok(0);
    };
    d.set_wired_limit(bytes).map_err(|e| match e {
        nuvec_gpu::GpuError::InvalidArgument(msg) => Error::InvalidArgument(msg),
        e => Error::Backend(e.to_string()),
    })
}

/// Whether memory can be wired on this system (residency sets: a Metal 3 GPU).
pub fn can_wire() -> bool {
    device().is_some_and(Device::can_wire)
}

/// Releases every cached buffer (MLX's `clear_cache`).
pub fn clear_cache() {
    if let Some(d) = device() {
        d.clear_cache();
    }
}
