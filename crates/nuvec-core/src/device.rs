//! Devices and streams.

use std::cell::Cell;
use std::fmt;

/// The kind of processor a device is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// The CPU.
    Cpu,
    /// The Metal GPU.
    Gpu,
    /// An explicitly selected Linux CUDA array device.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Cuda,
}

/// A processor that executes array operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Device {
    /// The kind of processor.
    pub kind: DeviceKind,
    /// Index among devices of the same kind.
    pub index: u32,
}

impl Device {
    /// Backend identifier shared with [`device_report`] and Python, without an ordinal.
    pub const fn backend(self) -> &'static str {
        match self.kind {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Gpu => "metal",
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            DeviceKind::Cuda => "cuda",
        }
    }

    /// Resolve a backend name from [`device_report`] without changing the current stream.
    /// Checks availability only for the requested backend at index zero. A ready
    /// device may still reject an unsupported operation during graph validation.
    ///
    /// ```
    /// let cpu = nuvec_core::Device::from_backend("cpu")?;
    /// assert_eq!(cpu.backend(), "cpu");
    /// # Ok::<(), nuvec_core::Error>(())
    /// ```
    pub fn from_backend(name: &str) -> crate::Result<Self> {
        let (report, label) = match name {
            "cpu" => return Ok(Self::cpu()),
            "metal" => (DeviceReport::metal(), "Metal"),
            "cuda" => (DeviceReport::cuda(), "CUDA"),
            "gpu" => {
                return Err(crate::Error::InvalidArgument(
                    "use 'metal' for the Apple GPU instead of 'gpu'".into(),
                ));
            }
            _ => {
                return Err(crate::Error::InvalidArgument(
                    "device must be 'cpu', 'metal' or 'cuda'".into(),
                ));
            }
        };
        if let Some(action) = report.action() {
            return Err(crate::Error::Backend(format!(
                "{label} is unavailable ({}). Still using '{}'. {action}",
                report.status.code(),
                default_stream().device.backend()
            )));
        }
        if name == "metal" {
            Ok(Self::gpu(0))
        } else {
            Self::cuda(0)
        }
    }

    /// The CPU.
    pub const fn cpu() -> Self {
        Self {
            kind: DeviceKind::Cpu,
            index: 0,
        }
    }

    /// Select the Linux CUDA backend. Only ordinal zero is supported.
    /// Requires the `cuda` feature, a compatible driver and an Ampere or newer GPU.
    /// Selection never changes the default stream or falls back to CPU.
    pub fn cuda(index: u32) -> crate::Result<Self> {
        if index != 0 {
            return Err(crate::Error::InvalidArgument(
                "CUDA supports only ordinal 0".into(),
            ));
        }
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        {
            crate::cuda::runtime()?;
            Ok(Self {
                kind: DeviceKind::Cuda,
                index,
            })
        }
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        Err(crate::Error::Backend(
            "CUDA arrays require Linux and the cuda feature".into(),
        ))
    }

    /// The GPU with the given index.
    pub const fn gpu(index: u32) -> Self {
        Self {
            kind: DeviceKind::Gpu,
            index,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DeviceKind::Cpu => write!(f, "cpu:{}", self.index),
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            DeviceKind::Cuda => write!(f, "cuda:{}", self.index),
            DeviceKind::Gpu => write!(f, "gpu:{}", self.index),
        }
    }
}

/// Availability of an array backend in this build and process.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BackendStatus {
    /// Array execution is available for supported operations.
    Ready,
    /// The backend is absent from this build.
    NotBuilt,
    /// Low-level kernels are compiled without array dispatch.
    KernelOnly,
    /// No device is visible.
    NoDevice,
    /// The device lacks a required capability.
    Unsupported,
    /// The runtime could not initialize the device.
    DriverError,
}

impl BackendStatus {
    /// Stable code shared with the Python package.
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::NotBuilt => "not_built",
            Self::KernelOnly => "kernel_only",
            Self::NoDevice => "no_device",
            Self::Unsupported => "unsupported",
            Self::DriverError => "driver_error",
        }
    }
}

/// One snapshot of backend availability and thread-local selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct DeviceReport {
    /// Backend identifier: cpu, metal or cuda.
    pub backend: &'static str,
    /// Whether the current stream targets this backend.
    pub selected: bool,
    /// Build and runtime status.
    pub status: BackendStatus,
}

impl DeviceReport {
    /// Whether this backend can currently run its supported operations.
    pub const fn is_ready(self) -> bool {
        matches!(self.status, BackendStatus::Ready)
    }

    /// Whether this build includes the backend, even if only kernels.
    pub const fn compiled(self) -> bool {
        !matches!(self.status, BackendStatus::NotBuilt)
    }

    /// Whether this build includes array dispatch, independent of hardware.
    pub const fn array_support(self) -> bool {
        self.compiled() && !matches!(self.status, BackendStatus::KernelOnly)
    }

    /// A suggested next step for unavailable backends.
    pub fn action(self) -> Option<&'static str> {
        Some(match self.status {
            BackendStatus::Ready => return None,
            BackendStatus::NotBuilt if self.backend == "metal" && cfg!(target_os = "macos") => {
                "Use CPU or rebuild with the 'metal' feature."
            }
            BackendStatus::NotBuilt if self.backend == "metal" => {
                "Use CPU or a macOS build on Apple Silicon."
            }
            BackendStatus::NotBuilt if cfg!(all(feature = "metal", target_os = "macos")) => {
                "This build lacks CUDA. Use Metal if ready or CPU."
            }
            BackendStatus::NotBuilt => "This build lacks CUDA. Use CPU or a CUDA build.",
            BackendStatus::KernelOnly => "Use CPU for arrays. CUDA is limited to kernel tests.",
            BackendStatus::NoDevice => "Check device visibility or use CPU.",
            BackendStatus::Unsupported => "Select a supported GPU or use CPU.",
            BackendStatus::DriverError => {
                "Check the GPU driver and available resources or use CPU."
            }
        })
    }
}

/// Reports CPU, Metal and CUDA in that order. May initialize the shared Metal
/// device or a compiled CUDA array backend. Never creates arrays or changes the stream.
///
/// ```
/// let [cpu, _, cuda] = nuvec_core::device_report();
/// assert_eq!(cpu.status.code(), "ready");
/// assert!(!cuda.selected);
/// ```
pub fn device_report() -> [DeviceReport; 3] {
    [
        DeviceReport::cpu(),
        DeviceReport::metal(),
        DeviceReport::cuda(),
    ]
}

impl DeviceReport {
    fn new(backend: &'static str, status: BackendStatus) -> Self {
        Self {
            backend,
            status,
            selected: backend == default_stream().device.backend(),
        }
    }

    /// Report CPU selection without probing CUDA.
    pub fn cpu() -> Self {
        Self::new("cpu", BackendStatus::Ready)
    }

    /// Report Metal availability without probing CUDA.
    pub fn metal() -> Self {
        #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
        let metal = match nuvec_gpu::Device::try_shared() {
            Ok(Some(_)) => BackendStatus::Ready,
            Ok(None) => BackendStatus::NoDevice,
            Err(_) => BackendStatus::DriverError,
        };
        #[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
        let metal = BackendStatus::NotBuilt;
        Self::new("metal", metal)
    }

    /// Report CUDA availability. This may initialize the compiled CUDA runtime.
    pub fn cuda() -> Self {
        #[cfg(all(feature = "cuda", target_os = "linux"))]
        let cuda = crate::cuda::status();
        #[cfg(not(all(feature = "cuda", target_os = "linux")))]
        let cuda = if nuvec_gpu::CUDA_COMPILED {
            BackendStatus::KernelOnly
        } else {
            BackendStatus::NotBuilt
        };
        Self::new("cuda", cuda)
    }
}

/// An ordered queue of operations on a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stream {
    /// Index among the device's streams.
    pub index: u32,
    /// The device the stream executes on.
    pub device: Device,
}

impl Stream {
    /// The first stream of `device`.
    pub const fn default_for(device: Device) -> Self {
        Self { index: 0, device }
    }
}

thread_local! {
    static DEFAULT_STREAM: Cell<Option<Stream>> = const { Cell::new(None) };
}

/// The initial device, Metal when available and CPU otherwise.
/// Inside [`with_stream`], use [`default_stream`]`().device` for current placement.
pub fn default_device() -> Device {
    if crate::gpu::available() {
        Device::gpu(0)
    } else {
        Device::cpu()
    }
}

/// The stream new operations on this thread are recorded on: the default device's first
/// stream until [`set_default_stream`] is called on this thread.
pub fn default_stream() -> Stream {
    DEFAULT_STREAM.get().unwrap_or_else(|| {
        let stream = Stream::default_for(default_device());
        DEFAULT_STREAM.set(Some(stream));
        stream
    })
}

/// Sets the stream new operations on this thread are recorded on.
pub fn set_default_stream(stream: Stream) {
    DEFAULT_STREAM.set(Some(stream));
}

/// Runs `f` with `stream` as this thread's default stream, and restores the previous
/// default afterwards, also when `f` panics. A device stands for its first stream.
///
/// This replaces per-operation stream arguments: every operation `f` records goes on
/// `stream`.
///
/// ```
/// use nuvec_core::{Device, array, default_stream, with_stream};
///
/// let x = array![1.0, 2.0];
/// let y = with_stream(Device::cpu(), || x.exp().sum(..));
/// assert_eq!(y.device(), Device::cpu());
/// assert_eq!(default_stream(), nuvec_core::default_stream()); // restored
/// ```
pub fn with_stream<R>(stream: impl Into<Stream>, f: impl FnOnce() -> R) -> R {
    let _guard = StreamGuard::set(stream.into());
    f()
}

/// Restores the thread's default stream when dropped, also when unwinding.
pub(crate) struct StreamGuard(Option<Stream>);

impl StreamGuard {
    /// Makes `stream` the default until the guard is dropped.
    pub(crate) fn set(stream: Stream) -> Self {
        let guard = Self(DEFAULT_STREAM.get());
        DEFAULT_STREAM.set(Some(stream));
        guard
    }
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        DEFAULT_STREAM.set(self.0);
    }
}

/// A device's first stream.
impl From<Device> for Stream {
    fn from(device: Device) -> Self {
        Self::default_for(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_backend_names() {
        assert_eq!(Device::cpu().backend(), "cpu");
        assert_eq!(Device::gpu(0).backend(), "metal");
        for device in [Device::cpu(), Device::gpu(0)] {
            with_stream(device, || {
                let reports = [
                    DeviceReport::cpu(),
                    DeviceReport::new("metal", BackendStatus::Ready),
                ];
                let selected = reports.iter().find(|r| r.selected).unwrap();
                assert_eq!(selected.backend, device.backend());
                assert!(selected.is_ready());
            });
        }
    }

    #[test]
    fn report_preserves_stream_on_failure() {
        let stream = Stream {
            index: 7,
            device: Device::cpu(),
        };
        with_stream(stream, || {
            for (status, code) in [
                (BackendStatus::Ready, "ready"),
                (BackendStatus::NotBuilt, "not_built"),
                (BackendStatus::KernelOnly, "kernel_only"),
                (BackendStatus::NoDevice, "no_device"),
                (BackendStatus::Unsupported, "unsupported"),
                (BackendStatus::DriverError, "driver_error"),
            ] {
                let report = [DeviceReport::cpu(), DeviceReport::new("metal", status)];
                assert_eq!(report[1].status.code(), code);
                assert_eq!(report[1].is_ready(), status == BackendStatus::Ready);
                assert_eq!(report[1].action().is_none(), status == BackendStatus::Ready);
                assert_eq!(default_stream(), stream);
                assert!(report[0].selected);
                assert_eq!(report.iter().filter(|r| r.selected).count(), 1);
            }
        });
    }

    #[test]
    fn report_matches_active_device() {
        let [cpu, metal, cuda] = device_report();
        assert_eq!(cpu.status, BackendStatus::Ready);
        assert_eq!(
            cpu.selected,
            default_stream().device.kind == DeviceKind::Cpu
        );
        assert_eq!(metal.selected, !cpu.selected);
        assert_eq!(
            metal.status == BackendStatus::Ready,
            crate::gpu::available()
        );
        assert!(!cuda.selected);
        assert_eq!(
            cuda.array_support(),
            cfg!(all(feature = "cuda", target_os = "linux"))
        );
        assert_eq!(cuda.compiled(), nuvec_gpu::CUDA_COMPILED);
    }

    #[test]
    fn default_is_the_default_device_and_settable_per_thread() {
        assert_eq!(default_stream().device, default_device());
        let expected = if cfg!(all(feature = "metal", target_os = "macos", not(miri)))
            && crate::gpu::available()
        {
            Device::gpu(0)
        } else {
            Device::cpu()
        };
        assert_eq!(default_device(), expected);
        set_default_stream(Stream::default_for(Device::cpu()));
        assert_eq!(default_stream().device, Device::cpu());
        std::thread::spawn(|| assert_eq!(default_stream().device, default_device()))
            .join()
            .unwrap();
    }

    #[test]
    fn display() {
        assert_eq!(Device::gpu(1).to_string(), "gpu:1");
    }
}
