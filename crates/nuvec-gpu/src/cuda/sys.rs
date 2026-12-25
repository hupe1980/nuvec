//! The NVIDIA driver API: the functions nuvec calls, opened at run time from `libcuda.so.1`.
//! Nothing links against CUDA, so one binary runs with and without a GPU. The signatures and
//! constants are those of `cuda.h`, which `scripts/checks/cuda_driver.py` compares.
#![allow(non_snake_case)]

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use super::error::{CudaError, Result};

pub(crate) type CUresult = c_uint;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;
pub(crate) type CUgraph = *mut c_void;
pub(crate) type CUgraphNode = *mut c_void;
pub(crate) type CUgraphExec = *mut c_void;

/// A kernel of a graph (`CUDA_KERNEL_NODE_PARAMS_v2`).
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct CUDA_KERNEL_NODE_PARAMS {
    pub func: CUfunction,
    pub gridDimX: c_uint,
    pub gridDimY: c_uint,
    pub gridDimZ: c_uint,
    pub blockDimX: c_uint,
    pub blockDimY: c_uint,
    pub blockDimZ: c_uint,
    pub sharedMemBytes: c_uint,
    pub kernelParams: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CUcontext,
}

/// A place of managed memory: `kind` 1 is the device with this ordinal.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CUmemLocation {
    pub kind: c_uint,
    pub id: c_int,
}

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub(crate) const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_uint = 16;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_uint = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_uint = 76;
pub(crate) const CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: c_uint = 89;
pub(crate) const CU_MEM_ATTACH_GLOBAL: c_uint = 1;
pub(crate) const CU_MEM_LOCATION_TYPE_DEVICE: c_uint = 1;
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub(crate) const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
pub(crate) const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const LIBRARY: &CStr = c"libcuda.so.1";

macro_rules! driver {
    ($($name:ident($($arg:ty),*);)*) => {
        /// The driver's functions by their exported names.
        pub(crate) struct Driver {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> CUresult,)*
        }

        impl Driver {
            fn open() -> Result<Self> {
                // SAFETY: a constant name. The library's constructors are the driver's own.
                let library = unsafe { libc::dlopen(LIBRARY.as_ptr(), libc::RTLD_NOW) };
                if library.is_null() {
                    // SAFETY: called right after the failed dlopen, on the same thread.
                    let why = unsafe { text(libc::dlerror()) };
                    return Err(CudaError::NoDevice(format!("no NVIDIA driver ({why})")));
                }
                Ok(Self {
                    $($name: {
                        let name = concat!(stringify!($name), "\0");
                        // SAFETY: the library stays open and the name ends in NUL.
                        let symbol = unsafe { libc::dlsym(library, name.as_ptr().cast()) };
                        if symbol.is_null() {
                            return Err(CudaError::Unsupported(format!(
                                "the NVIDIA driver has no {}; update it to release 535 or later",
                                stringify!($name)
                            )));
                        }
                        // SAFETY: the export has this C signature (checked against cuda.h).
                        unsafe {
                            std::mem::transmute::<
                                *mut c_void,
                                unsafe extern "C" fn($($arg),*) -> CUresult,
                            >(symbol)
                        }
                    },)*
                })
            }
        }
    };
}

driver! {
    cuInit(c_uint);
    cuDriverGetVersion(*mut c_int);
    cuGetErrorName(CUresult, *mut *const c_char);
    cuGetErrorString(CUresult, *mut *const c_char);
    cuDeviceGetCount(*mut c_int);
    cuDeviceGet(*mut CUdevice, c_int);
    cuDeviceGetName(*mut c_char, c_int, CUdevice);
    cuDeviceGetUuid_v2(*mut [u8; 16], CUdevice);
    cuDeviceTotalMem_v2(*mut usize, CUdevice);
    cuMemGetInfo_v2(*mut usize, *mut usize);
    cuDeviceGetAttribute(*mut c_int, c_uint, CUdevice);
    cuDevicePrimaryCtxRetain(*mut CUcontext, CUdevice);
    cuCtxSetCurrent(CUcontext);
    cuCtxSynchronize();
    cuModuleLoadDataEx(*mut CUmodule, *const c_void, c_uint, *mut c_uint, *mut *mut c_void);
    cuModuleUnload(CUmodule);
    cuModuleGetFunction(*mut CUfunction, CUmodule, *const c_char);
    cuStreamCreate(*mut CUstream, c_uint);
    cuStreamSynchronize(CUstream);
    cuEventCreate(*mut CUevent, c_uint);
    cuEventRecord(CUevent, CUstream);
    cuEventSynchronize(CUevent);
    cuLaunchKernel(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    cuGraphCreate(*mut CUgraph, c_uint);
    cuGraphAddKernelNode_v2(*mut CUgraphNode, CUgraph, *const CUgraphNode, usize, *const CUDA_KERNEL_NODE_PARAMS);
    cuGraphInstantiateWithFlags(*mut CUgraphExec, CUgraph, u64);
    cuGraphExecKernelNodeSetParams_v2(CUgraphExec, CUgraphNode, *const CUDA_KERNEL_NODE_PARAMS);
    cuGraphLaunch(CUgraphExec, CUstream);
    cuGraphExecDestroy(CUgraphExec);
    cuGraphDestroy(CUgraph);
    cuMemAllocManaged(*mut CUdeviceptr, usize, c_uint);
    cuMemFree_v2(CUdeviceptr);
    cuMemcpyDtoHAsync_v2(*mut c_void, CUdeviceptr, usize, CUstream);
    cuMemcpyHtoDAsync_v2(CUdeviceptr, *const c_void, usize, CUstream);
    cuMemsetD8Async(CUdeviceptr, u8, usize, CUstream);
    cuMemsetD16Async(CUdeviceptr, u16, usize, CUstream);
    cuMemsetD32Async(CUdeviceptr, c_uint, usize, CUstream);
    cuMemPrefetchAsync_v2(CUdeviceptr, usize, CUmemLocation, c_uint, CUstream);
}

/// A C string of the driver or the loader.
///
/// # Safety
/// `s` is null or a NUL-terminated string that lives through the call.
unsafe fn text(s: *const c_char) -> String {
    if s.is_null() {
        return "unknown error".into();
    }
    // SAFETY: forwarded to the caller.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

/// The driver, opened on first use.
pub(crate) fn driver() -> Result<&'static Driver> {
    static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();
    DRIVER
        .get_or_init(Driver::open)
        .as_ref()
        .map_err(Clone::clone)
}

impl Driver {
    /// A call's result as an error with the driver's own words.
    pub(crate) fn check(&self, call: &'static str, r: CUresult) -> Result<()> {
        if r == CUDA_SUCCESS {
            return Ok(());
        }
        let describe = |f: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult| {
            let mut s = std::ptr::null();
            // SAFETY: an out-parameter.
            unsafe { f(r, &mut s) };
            // SAFETY: a static string of the driver, or null for an unknown code.
            unsafe { text(s) }
        };
        Err(CudaError::Driver {
            call,
            message: format!(
                "{} ({}, code {r})",
                describe(self.cuGetErrorString),
                describe(self.cuGetErrorName)
            ),
        })
    }
}
