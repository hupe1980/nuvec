/// The installed NVIDIA driver release (`595.112.07`), as the kernel module reports it.
pub fn driver_release() -> Option<String> {
    let release = std::fs::read_to_string("/sys/module/nvidia/version").ok()?;
    Some(release.trim().to_string()).filter(|v| !v.is_empty())
}
