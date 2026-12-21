//! The process-wide CUDA device: ordinal 0, its context, one stream, its facts and the
//! kernel function cache.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use cuda_core::sys;
use nuvec_kernels::cuda::ptx::{self, DType, Op};

use super::error::{CudaError, Result, check, driver};
use super::memory::Pool;

/// All code-generation inputs. Runtime extents, strides and pointers are launch arguments.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Program {
    Static(&'static str, &'static str),
    Elementwise(Op, DType, Option<usize>),
    CopyRows(usize),
    RowSum(DType),
    Softmax(u32),
    RmsNorm,
}

/// What the GPU is.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceInfo {
    /// Its name (`NVIDIA A40`).
    pub name: String,
    /// Its compute capability (major, minor): (8, 6) for sm_86.
    pub compute_capability: (u32, u32),
    /// Its memory, in bytes.
    pub total_memory: u64,
    /// Its streaming multiprocessors.
    pub multiprocessors: u32,
    /// The driver's CUDA version (13020 for 13.2).
    pub driver_version: u32,
}

impl DeviceInfo {
    /// The architecture name, `sm_86`.
    pub fn arch(&self) -> String {
        format!(
            "sm_{}{}",
            self.compute_capability.0, self.compute_capability.1
        )
    }
}

/// A CUDA device with one stream (see the module documentation).
pub struct Device {
    pub(crate) device: Arc<cuda_core::Device>,
    pub(crate) stream: Arc<cuda_core::Stream>,
    info: DeviceInfo,
    launches: AtomicU64,
    pub(crate) pool: Pool,
    // Each cuda-core function owns its module.
    functions: Mutex<HashMap<Program, Arc<cuda_core::Function>>>,
}

// SAFETY: the context, stream and module handles are thread-safe driver objects (cuda-core
// marks them Send + Sync); the caches are behind mutexes.
unsafe impl Send for Device {}
// SAFETY: as above.
unsafe impl Sync for Device {}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn attribute(device: sys::CUdevice, attr: sys::CUdevice_attribute) -> Result<i32> {
    let mut v = 0;
    // SAFETY: a valid device ordinal from the driver, and an out-parameter.
    check("cuDeviceGetAttribute", unsafe {
        sys::cuDeviceGetAttribute(&mut v, attr, device)
    })?;
    Ok(v)
}

impl Device {
    /// The device at ordinal 0, created on first use; `Err` says why there is none.
    pub fn shared() -> std::result::Result<&'static Device, &'static CudaError> {
        static SHARED: OnceLock<Result<Device>> = OnceLock::new();
        SHARED.get_or_init(Device::create).as_ref()
    }

    fn create() -> Result<Self> {
        if !sys::is_cuda_driver_available() {
            let why = sys::cuda_driver_load_error().map_or_else(
                || "the driver library could not be loaded".into(),
                |e| e.to_string(),
            );
            return Err(CudaError::Driver {
                call: "load CUDA driver",
                message: why,
            });
        }
        let count = cuda_core::Device::device_count().map_err(|e| {
            if e.0 == sys::cudaError_enum_CUDA_ERROR_NO_DEVICE {
                CudaError::NoDevice("no visible GPU at ordinal zero".into())
            } else {
                driver("device_count")(e)
            }
        })?;
        if count < 1 {
            return Err(CudaError::NoDevice("the driver reports no GPU".into()));
        }
        let device = cuda_core::Device::new(0).map_err(|e| CudaError::Driver {
            call: "device initialization",
            message: e.to_string(),
        })?;
        let cu = device.cu_device();
        let major = attribute(
            cu,
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )?;
        let minor = attribute(
            cu,
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )?;
        if major < 8 {
            return Err(CudaError::Unsupported(format!(
                "compute capability {major}.{minor}; nuvec needs 8.0 (Ampere) or newer"
            )));
        }
        let managed = attribute(
            cu,
            sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        )?;
        if managed == 0 {
            return Err(CudaError::Unsupported(
                "the GPU has no concurrent managed memory access (Windows, WSL or Tegra)".into(),
            ));
        }
        let mut total = 0usize;
        // SAFETY: a valid device and an out-parameter.
        check("cuDeviceTotalMem", unsafe {
            sys::cuDeviceTotalMem_v2(&mut total, cu)
        })?;
        let mut version = 0;
        // SAFETY: an out-parameter.
        check("cuDriverGetVersion", unsafe {
            sys::cuDriverGetVersion(&mut version)
        })?;
        let info = DeviceInfo {
            name: device.name().map_err(driver("cuDeviceGetName"))?,
            compute_capability: (major as u32, minor as u32),
            total_memory: total as u64,
            multiprocessors: attribute(
                cu,
                sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )? as u32,
            driver_version: version as u32,
        };
        let stream = device.new_stream().map_err(driver("cuStreamCreate"))?;
        Ok(Self {
            pool: Pool::new(info.total_memory as usize, device.cu_ctx()),
            device,
            stream,
            info,
            launches: AtomicU64::new(0),
            functions: Mutex::default(),
        })
    }

    /// What the GPU is.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The UUID of the selected CUDA device. Query only when correlating
    /// devices across processes. Ordinals can change with device visibility.
    pub fn uuid(&self) -> Result<[u8; 16]> {
        let mut id = sys::CUuuid { bytes: [0; 16] };
        // SAFETY: the live device owns this ordinal and id is writable for the call.
        check("cuDeviceGetUuid_v2", unsafe {
            sys::cuDeviceGetUuid_v2(&mut id, self.device.cu_device())
        })?;
        let bytes = id.bytes.map(|b| b as u8);
        if bytes == [0; 16] {
            return Err(CudaError::Unsupported("missing CUDA device UUID".into()));
        }
        Ok(bytes)
    }

    /// Waits for every operation submitted to the stream.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream is live; waiting has no other precondition.
        unsafe { self.stream.synchronize() }.map_err(driver("cuStreamSynchronize"))
    }

    /// Look up the function before generating PTX. Compile outside the cache lock.
    pub(crate) fn function(&self, key: Program) -> Result<Arc<cuda_core::Function>> {
        if let Some(f) = lock(&self.functions).get(&key) {
            return Ok(f.clone());
        }
        let load = |ptx: &str, name: &str| {
            self.device
                .load_module_from_ptx_src(ptx)
                .map_err(|e| CudaError::Driver {
                    call: "cuModuleLoadData",
                    message: format!("{e} (PTX of {name})"),
                })?
                .load_function(name)
                .map_err(driver("cuModuleGetFunction"))
        };
        let generated = |kernel: ptx::Kernel| load(&kernel.ptx, &kernel.name);
        let function = match key {
            Program::Static(code, name) => load(code, name),
            Program::Elementwise(op, dtype, dims) => generated(ptx::elementwise(op, dtype, dims)),
            Program::CopyRows(dims) => generated(ptx::copy_rows(dims)),
            Program::RowSum(dtype) => generated(ptx::row_sum(dtype)),
            Program::Softmax(items) => generated(ptx::softmax(items)),
            Program::RmsNorm => generated(ptx::rms_norm()),
        }?;
        let f = Arc::new(function);
        let cached = lock(&self.functions)
            .entry(key)
            .or_insert_with(|| f.clone())
            .clone();
        Ok(cached)
    }

    /// Launches `f` on the stream with an (X, Y) grid and these arguments (each a pointer to
    /// the argument's value).
    pub(crate) fn launch(
        &self,
        f: &cuda_core::Function,
        grid: (u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        self.device
            .bind_to_thread()
            .map_err(driver("cuCtxSetCurrent"))?;
        // SAFETY: the borrowed function keeps its CUDA module loaded through launch.
        let function = unsafe { f.cu_function() };
        // SAFETY: `function` was loaded in this context; `args` point at values of the
        // kernel's parameter types, alive for the call (the driver copies them); device
        // pointers in them are managed allocations that outlive the stream's use (callers
        // synchronise or keep the buffers alive until they do).
        unsafe {
            cuda_core::launch_kernel(
                function,
                (grid.0.max(1), grid.1, 1),
                (block, 1, 1),
                0,
                self.stream.cu_stream(),
                args,
            )
        }
        .map_err(driver("cuLaunchKernel"))?;
        self.record_launch();
        Ok(())
    }

    pub(crate) fn record_launch(&self) {
        self.launches.fetch_add(1, Ordering::Relaxed);
    }

    /// Successful nuvec kernel launches on this device across all threads.
    pub fn kernel_launches(&self) -> u64 {
        self.launches.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn function_identity() {
        let d = match Device::shared() {
            Ok(d) => d,
            Err(e) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() == Ok("1") => panic!("{e}"),
            Err(_) => return,
        };
        let base = Program::Elementwise(Op::Copy, DType::F32, Some(0));
        let f = d.function(base).unwrap();
        for other in [
            Program::Elementwise(Op::Copy, DType::F32, None),
            Program::Elementwise(Op::Copy, DType::F32, Some(1)),
            Program::Elementwise(Op::Copy, DType::F16, Some(0)),
            Program::Elementwise(Op::Add, DType::F32, Some(0)),
            Program::CopyRows(0),
        ] {
            assert!(!Arc::ptr_eq(&f, &d.function(other).unwrap()));
        }
        let invalid = Program::Static(&nuvec_kernels::cuda::sgemm::GUARDED.ptx, "missing");
        for _ in 0..2 {
            assert!(d.function(invalid).is_err());
            assert!(!lock(&d.functions).contains_key(&invalid));
        }
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert!(Arc::ptr_eq(&f, &d.function(base).unwrap())));
            }
        });
    }
}
