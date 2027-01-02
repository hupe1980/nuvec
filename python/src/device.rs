//! Devices, streams and memory: MLX's names over the Rust runtime's controls.

use std::sync::atomic::{AtomicU32, Ordering};

use nuvec::{Device, DeviceKind, Stream};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
// The macro recurses by its bare name.
use pyo3::type_hint_union;
use pyo3::types::PyDict;

use crate::convert::Arrays;
use crate::error;

/// A device kind: ``nuvec.cpu`` or ``nuvec.gpu``.
#[pyclass(
    frozen,
    eq,
    eq_int,
    hash,
    from_py_object,
    name = "DeviceType",
    module = "nuvec"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub(crate) enum DeviceType {
    cpu,
    gpu,
}

fn gpu() -> Device {
    #[cfg(target_os = "linux")]
    if !nuvec::metal::is_available() {
        return Device {
            kind: DeviceKind::Cuda,
            index: 0,
        };
    }
    Device {
        kind: DeviceKind::Gpu,
        index: 0,
    }
}

impl DeviceType {
    fn device(self, index: u32) -> Device {
        match self {
            Self::cpu => Device::cpu(),
            Self::gpu => Device { index, ..gpu() },
        }
    }
}

fn kind(d: Device) -> DeviceType {
    if d.kind == DeviceKind::Cpu {
        DeviceType::cpu
    } else {
        DeviceType::gpu
    }
}

/// A device: a type and an index.
/// Equal to another device with the same type and index, or to a `DeviceType` (index 0),
/// as in MLX, so `default_device() == gpu` holds.
#[pyclass(frozen, name = "Device", module = "nuvec")]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyDevice(pub(crate) Device);

#[pymethods]
impl PyDevice {
    #[new]
    #[pyo3(signature = (r#type, index = 0))]
    fn new(r#type: DeviceType, index: u32) -> Self {
        Self(r#type.device(index))
    }
    #[getter]
    fn r#type(&self) -> DeviceType {
        kind(self.0)
    }
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        if let Ok(d) = other.cast::<PyDevice>() {
            return d.get().0 == self.0;
        }
        other
            .extract::<DeviceType>()
            .is_ok_and(|t| t.device(0) == self.0)
    }
    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.0.hash(&mut h);
        h.finish()
    }
    fn __repr__(&self) -> String {
        let name = match kind(self.0) {
            DeviceType::cpu => "cpu",
            DeviceType::gpu => "gpu",
        };
        format!("Device({name}, {})", self.0.index)
    }
}

/// An ordered queue of operations on a device.
#[pyclass(frozen, eq, hash, name = "Stream", module = "nuvec")]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PyStream(pub(crate) Stream);

#[pymethods]
impl PyStream {
    #[getter]
    fn device(&self) -> PyDevice {
        PyDevice(self.0.device)
    }
    fn __repr__(&self) -> String {
        format!(
            "Stream({}, {})",
            PyDevice(self.0.device).__repr__(),
            self.0.index
        )
    }
}

/// A `stream=` argument: a `Stream`, a `Device` or a `DeviceType`.
pub(crate) struct StreamArg(pub Stream);

impl<'a, 'py> FromPyObject<'a, 'py> for StreamArg {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = type_hint_union!(
        pyo3::type_hint_identifier!("nuvec._native", "Stream"),
        pyo3::type_hint_identifier!("nuvec._native", "Device"),
        pyo3::type_hint_identifier!("nuvec._native", "DeviceType")
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = obj.cast::<PyStream>() {
            return Ok(Self(s.get().0));
        }
        if let Ok(d) = obj.cast::<PyDevice>() {
            return Ok(Self(Stream::default_for(d.get().0)));
        }
        if let Ok(t) = obj.extract::<DeviceType>() {
            return Ok(Self(Stream::default_for(t.device(0))));
        }
        Err(PyTypeError::new_err(
            "stream must be a Stream, Device or DeviceType.",
        ))
    }
}

/// A `Device` or a `DeviceType`.
pub(crate) struct DeviceArg(pub Device);

impl<'a, 'py> FromPyObject<'a, 'py> for DeviceArg {
    type Error = PyErr;
    const INPUT_TYPE: pyo3::inspect::PyStaticExpr = type_hint_union!(
        pyo3::type_hint_identifier!("nuvec._native", "Device"),
        pyo3::type_hint_identifier!("nuvec._native", "DeviceType")
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(d) = obj.cast::<PyDevice>() {
            return Ok(Self(d.get().0));
        }
        if let Ok(t) = obj.extract::<DeviceType>() {
            return Ok(Self(t.device(0)));
        }
        Err(PyTypeError::new_err("Expected a Device or DeviceType."))
    }
}

/// Runs `f` on `stream`, or on the default stream.
#[inline]
pub(crate) fn on<T>(stream: Option<StreamArg>, f: impl FnOnce() -> T) -> T {
    match stream {
        None => f(),
        Some(s) => nuvec::with_stream(s.0, f),
    }
}

fn check_available(d: Device) -> PyResult<Device> {
    if d.kind == DeviceKind::Gpu && !nuvec::metal::is_available() {
        return Err(PyValueError::new_err(
            "[set_default_device] The GPU is not available.",
        ));
    }
    Ok(d)
}

/// The default device of this thread.
#[pyfunction]
pub(crate) fn default_device() -> PyDevice {
    PyDevice(nuvec::default_stream().device)
}

/// Sets the default device of this thread.
#[pyfunction]
pub(crate) fn set_default_device(device: DeviceArg) -> PyResult<()> {
    let d = check_available(device.0)?;
    nuvec::set_default_stream(Stream::default_for(d));
    Ok(())
}

/// The default stream of ``device`` (the current stream for the default device).
#[pyfunction]
pub(crate) fn default_stream(device: DeviceArg) -> PyStream {
    let current = nuvec::default_stream();
    PyStream(if current.device == device.0 {
        current
    } else {
        Stream::default_for(device.0)
    })
}

/// Sets the default stream of this thread.
#[pyfunction]
pub(crate) fn set_default_stream(stream: &PyStream) -> PyResult<()> {
    check_available(stream.0.device)?;
    nuvec::set_default_stream(stream.0);
    Ok(())
}

static STREAMS: AtomicU32 = AtomicU32::new(1);

/// A new stream on ``device``.
#[pyfunction]
pub(crate) fn new_stream(device: DeviceArg) -> PyStream {
    PyStream(Stream {
        index: STREAMS.fetch_add(1, Ordering::Relaxed),
        device: device.0,
    })
}

/// A new stream on ``device`` (streams are thread-local already).
#[pyfunction]
pub(crate) fn new_thread_local_stream(device: DeviceArg) -> PyStream {
    new_stream(device)
}

/// A new stream on ``device``.
#[pyfunction]
pub(crate) fn new_thread_unsafe_stream(device: DeviceArg) -> PyStream {
    new_stream(device)
}

/// Makes ``s`` the default stream inside a ``with`` block.
#[pyclass(name = "StreamContext", module = "nuvec")]
pub struct StreamContext {
    stream: Stream,
    previous: Option<Stream>,
}

#[pymethods]
impl StreamContext {
    #[new]
    fn new(s: StreamArg) -> Self {
        Self {
            stream: s.0,
            previous: None,
        }
    }
    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.previous = Some(nuvec::default_stream());
        nuvec::set_default_stream(slf.stream);
        slf
    }
    #[pyo3(signature = (*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, pyo3::types::PyTuple>) {
        if let Some(p) = self.previous.take() {
            nuvec::set_default_stream(p);
        }
    }
}

/// A context manager that makes ``s`` the default stream and device.
#[pyfunction]
pub(crate) fn stream(s: StreamArg) -> StreamContext {
    StreamContext::new(s)
}

/// Waits for the work submitted to ``stream`` (every stream by default).
#[pyfunction]
#[pyo3(signature = (stream = None))]
pub(crate) fn synchronize(py: Python<'_>, stream: Option<StreamArg>) -> PyResult<()> {
    let _ = stream;
    // Evaluation is synchronous unless `async_eval` was used; an empty schedule drains it.
    py.detach(|| nuvec::eval(&Vec::<nuvec::Array>::new()))
        .map_err(error)
}

/// Whether ``device`` is available.
#[pyfunction]
pub(crate) fn is_available(device: DeviceArg) -> bool {
    match device.0.kind {
        DeviceKind::Cpu => true,
        DeviceKind::Gpu => nuvec::metal::is_available(),
        #[cfg(target_os = "linux")]
        DeviceKind::Cuda => nuvec::device_report()[2].status == nuvec::BackendStatus::Ready,
    }
}

/// The number of devices of ``device_type``.
#[pyfunction]
pub(crate) fn device_count(device_type: DeviceType) -> usize {
    match device_type {
        DeviceType::cpu => 1,
        DeviceType::gpu => usize::from(is_available(DeviceArg(gpu()))),
    }
}

/// The processor's name: the chip's on a Mac, where CPU and GPU are one.
fn processor() -> String {
    let listed = || {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("model name"))?;
        Some(line.split_once(':')?.1.trim().to_owned())
    };
    nuvec::metal::device_info()
        .map(|chip| chip.name.clone())
        .or_else(listed)
        .unwrap_or_else(|| "cpu".into())
}

/// Facts about ``d`` (the default device by default).
#[pyfunction]
#[pyo3(signature = (d = None))]
pub(crate) fn device_info<'py>(
    py: Python<'py>,
    d: Option<DeviceArg>,
) -> PyResult<Bound<'py, PyDict>> {
    let device = d.map_or_else(|| nuvec::default_stream().device, |d| d.0);
    let info = PyDict::new(py);
    info.set_item("memory_size", nuvec::memory::physical_memory())?;
    if device.kind == DeviceKind::Gpu
        && let Some(gpu) = nuvec::metal::device_info()
    {
        info.set_item("device_name", gpu.name.clone())?;
        info.set_item("architecture", gpu.architecture.clone())?;
        info.set_item(
            "max_recommended_working_set_size",
            gpu.recommended_working_set,
        )?;
        info.set_item("max_buffer_length", gpu.max_buffer_length)?;
        return Ok(info);
    }
    #[cfg(target_os = "linux")]
    if device.kind == DeviceKind::Cuda {
        let gpu = nuvec::memory::cuda_device_info().map_err(error)?;
        let (major, minor) = gpu.compute_capability;
        info.set_item("device_name", gpu.name)?;
        info.set_item("uuid", gpu.uuid)?;
        info.set_item("architecture", format!("sm_{major}{minor}"))?;
        info.set_item("compute_capability_major", major)?;
        info.set_item("compute_capability_minor", minor)?;
        info.set_item("total_memory", gpu.total_bytes)?;
        info.set_item("free_memory", gpu.free_bytes)?;
        info.set_item("integrated", gpu.integrated)?;
        return Ok(info);
    }
    info.set_item("device_name", processor())?;
    let architecture = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    };
    info.set_item("architecture", architecture)?;
    Ok(info)
}

/// Starts capturing GPU work into ``path``, a ``.gputrace`` document that does not exist
/// yet. Metal allows it only with ``MTL_CAPTURE_ENABLED=1`` in the environment, or under
/// Xcode.
#[pyfunction]
pub(crate) fn start_capture(path: std::path::PathBuf) -> PyResult<()> {
    nuvec::metal::start_capture(path).map_err(error)
}

/// Stops the running capture and writes its document; nothing if none runs.
#[pyfunction]
pub(crate) fn stop_capture() {
    nuvec::metal::stop_capture();
}

/// Whether matrix products run on the GPU's Neural Accelerator kernels.
#[pyfunction]
pub(crate) fn is_nax_available() -> bool {
    matches!(nuvec::metal::nax(), nuvec::metal::NaxStatus::Active { .. })
}

/// Per-kernel GPU time collected while `NUVEC_PROFILE` is set: `(kernel, dispatches,
/// seconds)`, the most expensive first. Each dispatch then runs alone, so compare shares, not
/// totals. `reset` clears the totals after reading them.
#[pyfunction]
#[pyo3(signature = (reset = false))]
pub(crate) fn profile_report(reset: bool) -> Vec<(String, u64, f64)> {
    let rows = nuvec::metal::profile::report();
    if reset {
        nuvec::metal::profile::reset();
    }
    rows
}

/// Releases streams created by `new_stream`. Streams hold no resources here.
#[pyfunction]
pub(crate) fn clear_streams() {}

// ── Memory ──────────────────────────────────────────────────────────────────

/// Memory held by live arrays, in bytes.
#[pyfunction]
pub(crate) fn get_active_memory() -> usize {
    nuvec::memory::active_memory()
}

/// The highest active memory since start or the last `reset_peak_memory`.
#[pyfunction]
pub(crate) fn get_peak_memory() -> usize {
    nuvec::memory::peak_memory()
}

/// Memory held in the allocator's cache.
#[pyfunction]
pub(crate) fn get_cache_memory() -> usize {
    nuvec::memory::cache_memory()
}

/// The memory limit in bytes.
#[pyfunction]
pub(crate) fn get_memory_limit() -> usize {
    nuvec::memory::stats().memory_limit
}

/// Resets the peak memory to the current use.
#[pyfunction]
pub(crate) fn reset_peak_memory() {
    nuvec::memory::reset_peak_memory();
}

/// Sets the memory limit and returns the previous one.
#[pyfunction]
pub(crate) fn set_memory_limit(limit: usize) -> usize {
    nuvec::memory::set_memory_limit(limit)
}

/// Sets the cache limit and returns the previous one.
#[pyfunction]
pub(crate) fn set_cache_limit(limit: usize) -> usize {
    nuvec::memory::set_cache_limit(limit)
}

/// Lets float32 products and attention round their factors to TF32 (ten mantissa bits) where a
/// GPU multiplies it faster, for the whole process. Returns the setting before. Off by default.
#[pyfunction]
pub(crate) fn set_tf32(enabled: bool) -> bool {
    nuvec::set_tf32(enabled)
}

/// Sets the wired limit and returns the previous one.
#[pyfunction]
pub(crate) fn set_wired_limit(limit: usize) -> PyResult<usize> {
    nuvec::memory::set_wired_limit(limit).map_err(error)
}

/// Releases the allocator's cache.
#[pyfunction]
pub(crate) fn clear_cache() {
    nuvec::memory::clear_cache();
}

/// The bytes of the buffers of the given arrays.
#[pyfunction]
#[pyo3(signature = (*args))]
pub(crate) fn get_array_buffer_size(args: Arrays) -> usize {
    args.0.iter().map(nuvec::Array::nbytes).sum()
}
