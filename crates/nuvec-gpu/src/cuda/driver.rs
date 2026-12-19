//! Optional management query, separate from the CUDA compute path.

/// Installed NVIDIA driver release, if NVML can report it. No GPU enumeration,
/// external commands or fallback to the driver's CUDA API version.
pub fn driver_release() -> Option<String> {
    use nvml_wrapper::{Nvml, bitmasks::InitFlags};
    let nvml = Nvml::init_with_flags(InitFlags::NO_ATTACH).ok()?;
    nvml.sys_driver_version().ok().filter(|v| !v.is_empty())
}
