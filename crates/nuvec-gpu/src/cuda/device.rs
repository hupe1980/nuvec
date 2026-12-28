//! The process-wide CUDA device: ordinal 0, its context, one stream, its facts and the
//! kernel function cache.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use nuvec_kernels::cuda::ptx::{self, DType};
use nuvec_kernels::cuda::{
    gemm,
    packed::{self, Format, Reads},
    sgemm,
};

use super::error::{CudaError, Result};
use super::memory::Pool;
use super::queue::Queue;
use super::sys::{self, Driver};
use crate::cuda_bounds::Use;

/// PTX text compared and hashed by address: a lookup runs on every launch, and the text is long.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Code(pub(crate) &'static str);

impl PartialEq for Code {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for Code {}

impl std::hash::Hash for Code {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.as_ptr().hash(state);
    }
}

/// All code-generation inputs. Runtime extents, strides and pointers are launch arguments.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Program {
    Static(Code, &'static str),
    /// Element type and elements per lane.
    Softmax(DType, u32),
    /// Element type and whether a residual is added first.
    RmsNorm(DType, bool),
    /// Element type and elements per lane.
    WarpNorm(DType, usize),
    /// Element type, features per head and whether they are normalized.
    NormRope(DType, usize, bool),
    /// The hash of what the generator took.
    Generated(u64),
    /// Storage type and entry of `decode.ptx`.
    Decode(DType, &'static str),
    /// Element type, format, rows and steps in flight per warp, whether operands load in vectors,
    /// and which rows.
    Packed(DType, Format, [usize; 2], bool, Reads),
    /// Type, width and whether the keys are shared out in parts.
    DecodeAttention(DType, usize, bool),
    StepAttention(DType, usize, bool),
    MergeAttention(DType, usize),
    StepWrite,
    /// The bytes it carries.
    Constant(usize),
    /// Type, width, whether f32 factors are split and whether the keys are shared out in parts.
    PrefillAttention(DType, usize, bool, bool),
    /// Half type or TF32, tile and right operand.
    Gemm(DType, gemm::Tile, gemm::Right),
    /// Shape of a full-precision product and whether operands move in vectors of four.
    Sgemm(gemm::Tile, gemm::Right),
    /// Element type; bits per code; rows, output columns and depth parts of a tile; whether f32
    /// activations are split to keep their precision.
    AffineTensor(DType, u32, [usize; 3], bool),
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
    /// Whether it shares the system's memory, as in DGX Spark and Jetson.
    pub integrated: bool,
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
    pub(crate) driver: &'static Driver,
    ordinal: sys::CUdevice,
    context: sys::CUcontext,
    stream: sys::CUstream,
    /// Copies to the host, which go past the work on `stream`.
    reads: sys::CUstream,
    info: DeviceInfo,
    launches: AtomicU64,
    /// Submissions that a wait has covered.
    completed: AtomicU64,
    waits: AtomicU64,
    queue: Arc<Queue>,
    pub(crate) pool: Pool,
    functions: Mutex<HashMap<Program, Arc<Function>>>,
}

/// An entry point and the module it keeps loaded.
pub(crate) struct Function {
    driver: &'static Driver,
    module: sys::CUmodule,
    entry: sys::CUfunction,
    /// The bytes of each parameter, and what it is for.
    parameters: Vec<(usize, Use)>,
}

// SAFETY: driver handles that any thread may use once the context is current.
unsafe impl Send for Function {}
// SAFETY: as above; nothing changes them after creation.
unsafe impl Sync for Function {}

impl Drop for Function {
    fn drop(&mut self) {
        // Only a function that lost the race for the cache, or was not found, ends here: no
        // submitted work uses its module.
        // SAFETY: the module was loaded in the context current on this thread.
        unsafe { (self.driver.cuModuleUnload)(self.module) };
    }
}

// SAFETY: the context and stream handles are thread-safe driver objects; the caches are behind
// mutexes.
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

/// Host arrays up to this many bytes reach the GPU as kernel parameters. The driver copies
/// larger ones once the stream has run dry, as it does with all pageable memory.
const CARRIED_UPLOAD: usize = 64 << 10;
/// The bytes one kernel carries, of the 4,352 that parameters may take, and those of the kernel
/// for less.
const MOST_CARRIED: usize = 4096;
const FEW_CARRIED: usize = 512;

static SHARED: OnceLock<Result<Device>> = OnceLock::new();

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Device {
    /// The device at ordinal 0, created on first use; `Err` says why there is none.
    pub fn shared() -> std::result::Result<&'static Device, &'static CudaError> {
        SHARED.get_or_init(Device::create).as_ref()
    }

    /// The shared device if something has used it already.
    pub fn started() -> Option<&'static Device> {
        SHARED.get()?.as_ref().ok()
    }

    fn create() -> Result<Self> {
        let driver = sys::driver()?;
        let none = |r| r == sys::CUDA_ERROR_NO_DEVICE;
        let no_device = || CudaError::NoDevice("no visible GPU at ordinal zero".into());
        // SAFETY: the driver's first call, with the only flags it takes.
        let r = unsafe { (driver.cuInit)(0) };
        if none(r) {
            return Err(no_device());
        }
        driver.check("cuInit", r)?;
        let mut count = 0;
        // SAFETY: an out-parameter.
        driver.check("cuDeviceGetCount", unsafe {
            (driver.cuDeviceGetCount)(&mut count)
        })?;
        if count < 1 {
            return Err(no_device());
        }
        let mut ordinal = 0;
        // SAFETY: an out-parameter and an ordinal below the count.
        driver.check("cuDeviceGet", unsafe {
            (driver.cuDeviceGet)(&mut ordinal, 0)
        })?;
        let attribute = |which| {
            let mut v = 0;
            // SAFETY: a device of the driver and an out-parameter.
            driver
                .check("cuDeviceGetAttribute", unsafe {
                    (driver.cuDeviceGetAttribute)(&mut v, which, ordinal)
                })
                .map(|()| v)
        };
        let major = attribute(sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = attribute(sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        if major < 8 {
            return Err(CudaError::Unsupported(format!(
                "compute capability {major}.{minor}; nuvec needs 8.0 (Ampere) or newer"
            )));
        }
        if attribute(sys::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS)? == 0 {
            return Err(CudaError::Unsupported(
                "the GPU has no concurrent managed memory access (Windows, WSL or Tegra)".into(),
            ));
        }
        let mut total = 0;
        // SAFETY: a valid device and an out-parameter.
        driver.check("cuDeviceTotalMem", unsafe {
            (driver.cuDeviceTotalMem_v2)(&mut total, ordinal)
        })?;
        let mut version = 0;
        // SAFETY: an out-parameter.
        driver.check("cuDriverGetVersion", unsafe {
            (driver.cuDriverGetVersion)(&mut version)
        })?;
        let mut name = [0u8; 256];
        // SAFETY: the driver writes at most the given bytes, ending in NUL.
        driver.check("cuDeviceGetName", unsafe {
            (driver.cuDeviceGetName)(name.as_mut_ptr().cast(), name.len() as i32, ordinal)
        })?;
        let name = CStr::from_bytes_until_nul(&name).unwrap_or_default();
        let info = DeviceInfo {
            name: name.to_string_lossy().into_owned(),
            compute_capability: (major as u32, minor as u32),
            total_memory: total as u64,
            multiprocessors: attribute(sys::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32,
            integrated: attribute(sys::CU_DEVICE_ATTRIBUTE_INTEGRATED)? != 0,
            driver_version: version as u32,
        };
        let mut context = std::ptr::null_mut();
        // SAFETY: a valid device and an out-parameter. The context stays for the process.
        driver.check("cuDevicePrimaryCtxRetain", unsafe {
            (driver.cuDevicePrimaryCtxRetain)(&mut context, ordinal)
        })?;
        // SAFETY: the context just retained.
        driver.check("cuCtxSetCurrent", unsafe {
            (driver.cuCtxSetCurrent)(context)
        })?;
        let new_stream = || {
            let mut stream = std::ptr::null_mut();
            // SAFETY: an out-parameter, with the context current.
            driver
                .check("cuStreamCreate", unsafe {
                    (driver.cuStreamCreate)(&mut stream, sys::CU_STREAM_NON_BLOCKING)
                })
                .map(|()| stream)
        };
        let (stream, reads) = (new_stream()?, new_stream()?);
        let queue = Arc::new(Queue::new(driver, context, stream));
        Ok(Self {
            pool: Pool::new(info.total_memory as usize, driver, context, queue.clone()),
            queue,
            driver,
            ordinal,
            context,
            stream,
            reads,
            info,
            launches: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            functions: Mutex::default(),
        })
    }

    /// Makes the context current on this thread, which the driver needs for most calls.
    pub(crate) fn bind(&self) -> Result<()> {
        // SAFETY: the context lives as long as the process.
        self.driver.check("cuCtxSetCurrent", unsafe {
            (self.driver.cuCtxSetCurrent)(self.context)
        })
    }

    /// The device's ordinal, for driver calls.
    pub(crate) fn ordinal(&self) -> i32 {
        self.ordinal
    }

    /// Compiles PTX for this GPU. The error carries the driver's log.
    fn load(&self, ptx: &str, name: &str) -> Result<Function> {
        self.bind()?;
        let source = CString::new(ptx)
            .map_err(|_| CudaError::InvalidArgument(format!("PTX of {name} has a NUL")))?;
        let mut log = [0u8; 4096];
        let mut options = [
            sys::CU_JIT_ERROR_LOG_BUFFER,
            sys::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values = [
            log.as_mut_ptr().cast::<c_void>(),
            std::ptr::without_provenance_mut(log.len()),
        ];
        let mut module = std::ptr::null_mut();
        // SAFETY: NUL-terminated PTX, and two options with their values: a buffer and its
        // length, passed by value as the driver expects. All live through the call.
        let r = unsafe {
            (self.driver.cuModuleLoadDataEx)(
                &mut module,
                source.as_ptr().cast(),
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        self.driver.check("cuModuleLoadData", r).map_err(|e| {
            let log = CStr::from_bytes_until_nul(&log).unwrap_or_default();
            CudaError::Driver {
                call: "cuModuleLoadData",
                message: format!("{e} (PTX of {name}): {}", log.to_string_lossy().trim()),
            }
        })?;
        let mut f = Function {
            driver: self.driver,
            module,
            entry: std::ptr::null_mut(),
            parameters: crate::cuda_bounds::parameters(ptx, name).ok_or_else(|| {
                CudaError::InvalidArgument(format!("unknown parameters of kernel {name}"))
            })?,
        };
        let entry = CString::new(name)
            .map_err(|_| CudaError::InvalidArgument("a kernel name has a NUL".into()))?;
        // SAFETY: the module just loaded, an out-parameter and a NUL-terminated name.
        self.driver.check("cuModuleGetFunction", unsafe {
            (self.driver.cuModuleGetFunction)(&mut f.entry, f.module, entry.as_ptr())
        })?;
        Ok(f)
    }

    /// What the GPU is.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The UUID of the selected CUDA device. Query only when correlating
    /// devices across processes. Ordinals can change with device visibility.
    pub fn uuid(&self) -> Result<[u8; 16]> {
        let mut bytes = [0; 16];
        // SAFETY: a valid device and 16 writable bytes.
        self.driver.check("cuDeviceGetUuid", unsafe {
            (self.driver.cuDeviceGetUuid_v2)(&mut bytes, self.ordinal)
        })?;
        if bytes == [0; 16] {
            return Err(CudaError::Unsupported("missing CUDA device UUID".into()));
        }
        Ok(bytes)
    }

    /// Waits for every operation submitted to the stream.
    pub fn synchronize(&self) -> Result<()> {
        let submitted = self.queue.submitted();
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.queue.finish();
        self.bind()?;
        // SAFETY: the stream is live; waiting has no other precondition.
        self.driver.check("cuStreamSynchronize", unsafe {
            (self.driver.cuStreamSynchronize)(self.stream)
        })?;
        self.completed.fetch_max(submitted, Ordering::AcqRel);
        self.queue.failure()
    }

    /// Waits only if work was submitted since the last completed wait. Work on the GPU needs
    /// none, as one stream runs in order.
    pub fn settle(&self) -> Result<()> {
        if self.completed.load(Ordering::Acquire) >= self.queue.submitted() {
            return self.queue.failure();
        }
        self.synchronize()
    }

    /// Waits until `block` holds what the last work submitted to it wrote. Later evaluations
    /// may still run.
    pub(crate) fn settle_block(&self, block: sys::CUdeviceptr) -> Result<()> {
        let written = self.queue.written(block);
        if self.completed.load(Ordering::Acquire) >= written {
            return self.queue.failure();
        }
        let Some((end, event)) = self.queue.fence(written) else {
            return self.synchronize();
        };
        self.waits.fetch_add(1, Ordering::Relaxed);
        self.bind()?;
        // SAFETY: events live as long as the process.
        self.driver.check("cuEventSynchronize", unsafe {
            (self.driver.cuEventSynchronize)(event)
        })?;
        self.completed.fetch_max(end, Ordering::AcqRel);
        self.queue.failure()
    }

    /// Copies `bytes` from `from` to the host beside the work that runs.
    ///
    /// # Safety
    /// Both ranges are valid for `bytes`, `to` for writes, and no work writes `from`.
    pub(crate) unsafe fn copy_to_host(
        &self,
        to: *mut c_void,
        from: sys::CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        self.bind()?;
        // SAFETY: the caller vouches for the ranges, and the wait below ends the copy.
        self.driver.check("cuMemcpyDtoHAsync", unsafe {
            (self.driver.cuMemcpyDtoHAsync_v2)(to, from, bytes, self.reads)
        })?;
        // SAFETY: the stream is live.
        self.driver.check("cuStreamSynchronize", unsafe {
            (self.driver.cuStreamSynchronize)(self.reads)
        })
    }

    /// Starts the kernels that still wait for others to join them: the end of an evaluation.
    pub fn flush(&self) {
        self.queue.end();
    }

    /// The stream, for work other than kernels: those launched before go first.
    pub(crate) fn stream(&self) -> sys::CUstream {
        self.queue.flush();
        self.stream
    }

    /// Host waits for the stream so far.
    pub fn waits(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }

    /// Writes `src` to the start of `block` in stream order.
    ///
    /// # Safety
    /// The block is live, holds `src.len()` bytes and has no other user than submitted work.
    pub(crate) unsafe fn upload(&self, block: sys::CUdeviceptr, src: &[u8]) -> Result<()> {
        if src.len() <= CARRIED_UPLOAD {
            for (i, part) in src.chunks(MOST_CARRIED).enumerate() {
                self.carry(block + (i * MOST_CARRIED) as u64, part)?;
            }
            return Ok(());
        }
        self.bind()?;
        self.queue.flush_uses(block);
        // SAFETY: the caller vouches for the block, and the source is borrowed until the wait.
        self.driver.check("cuMemcpyHtoDAsync", unsafe {
            (self.driver.cuMemcpyHtoDAsync_v2)(block, src.as_ptr().cast(), src.len(), self.stream)
        })?;
        self.queue.wrote(block);
        self.synchronize()
    }

    /// Queues a kernel that writes `src`, at most [`MOST_CARRIED`] bytes, to `to`. The last word
    /// is filled up with zeros, for which every block has room.
    fn carry(&self, to: sys::CUdeviceptr, src: &[u8]) -> Result<()> {
        let mut words = [0_u32; MOST_CARRIED / 4];
        for (word, part) in words.iter_mut().zip(src.chunks(4)) {
            let mut bytes = [0; 4];
            bytes[..part.len()].copy_from_slice(part);
            *word = u32::from_ne_bytes(bytes);
        }
        let room = if src.len() <= FEW_CARRIED {
            FEW_CARRIED
        } else {
            MOST_CARRIED
        };
        let f = self.function(Program::Constant(room))?;
        let (mut to, mut n) = (to, src.len().div_ceil(4) as u32);
        let mut arguments = [
            (&raw mut to).cast(),
            words.as_mut_ptr().cast(),
            (&raw mut n).cast(),
        ];
        self.enqueue(&f, (n.div_ceil(256), 1, 1), 256, &mut arguments)
    }

    /// Look up the function before generating PTX. Compile outside the cache lock.
    pub(crate) fn function(&self, key: Program) -> Result<Arc<Function>> {
        self.function_or(key, || unreachable!("it brings its kernel"))
    }

    /// [`Device::function`], where `generate` writes the kernel of a `Program::Generated`.
    pub(crate) fn function_or(
        &self,
        key: Program,
        generate: impl FnOnce() -> ptx::Kernel,
    ) -> Result<Arc<Function>> {
        if let Some(f) = lock(&self.functions).get(&key) {
            return Ok(f.clone());
        }
        let generated = |kernel: ptx::Kernel| self.load(&kernel.ptx, &kernel.name);
        let function = match key {
            Program::Static(code, name) => self.load(code.0, name),
            Program::Softmax(dtype, items) => generated(ptx::softmax(dtype, items)),
            Program::RmsNorm(dtype, add) => generated(ptx::rms_norm(dtype, add)),
            Program::WarpNorm(dtype, items) => generated(ptx::warp_norm(dtype, items)),
            Program::NormRope(dtype, width, norm) => generated(ptx::norm_rope(dtype, width, norm)),
            Program::Generated(_) => generated(generate()),
            Program::Decode(dtype, entry) => generated(ptx::decode(dtype, entry)),
            Program::DecodeAttention(dtype, width, parts) => {
                generated(ptx::decode_attention(dtype, width, parts))
            }
            Program::StepAttention(dtype, width, parts) => {
                generated(ptx::step_attention(dtype, width, parts))
            }
            Program::MergeAttention(dtype, width) => generated(ptx::merge_attention(dtype, width)),
            Program::StepWrite => generated(ptx::step_write()),
            Program::Constant(bytes) => generated(ptx::constant(bytes)),
            Program::PrefillAttention(dtype, width, split, parts) => {
                generated(ptx::prefill_attention(dtype, width, split, parts))
            }
            Program::Gemm(dtype, tile, right) => generated(gemm::gemm(dtype, tile, right)),
            Program::Sgemm(tile, right) => generated(sgemm::tiled(tile, right)),
            Program::AffineTensor(dtype, bits, tile, split) => {
                generated(ptx::affine_tensor(dtype, bits, tile, split))
            }
            Program::Packed(dtype, format, rows, aligned, reads) => {
                generated(packed::rows(dtype, format, rows, aligned, reads))
            }
        }?;
        let f = Arc::new(function);
        let cached = lock(&self.functions)
            .entry(key)
            .or_insert_with(|| f.clone())
            .clone();
        Ok(cached)
    }

    /// Queues `f` with an (X, Y, Z) grid and these arguments (each a pointer to the argument's
    /// value). It starts with the kernels after it, at the latest before a wait.
    pub(crate) fn launch(
        &self,
        f: &Function,
        grid: (u32, u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        self.enqueue(f, grid, block, args)?;
        self.launches.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// [`Device::launch`] that is not counted.
    fn enqueue(
        &self,
        f: &Function,
        grid: (u32, u32, u32),
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        if args.len() != f.parameters.len() {
            return Err(CudaError::InvalidArgument(format!(
                "a kernel of {} parameters got {}",
                f.parameters.len(),
                args.len()
            )));
        }
        let values = args.iter().zip(&f.parameters).map(|(value, &(bytes, of))| {
            // SAFETY: callers pass pointers to values of the kernel's parameter types, which
            // take `bytes` and have no padding.
            (
                unsafe { std::slice::from_raw_parts(value.cast::<u8>(), bytes) },
                of,
            )
        });
        let grid = [grid.0.max(1), grid.1, grid.2];
        self.queue.push(f.entry, grid, block, values);
        Ok(())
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
        let base = Program::RmsNorm(DType::F32, false);
        let f = d.function(base).unwrap();
        for other in [
            Program::RmsNorm(DType::F16, false),
            Program::RmsNorm(DType::F32, true),
            Program::WarpNorm(DType::F32, 1),
            Program::WarpNorm(DType::F32, 2),
        ] {
            assert!(!Arc::ptr_eq(&f, &d.function(other).unwrap()));
        }
        let invalid = Program::Static(Code(&nuvec_kernels::cuda::sgemm::VECTOR.ptx), "missing");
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
