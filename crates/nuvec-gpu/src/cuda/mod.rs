//! The CUDA runtime (Linux, feature `cuda`): the device, a managed-memory allocator, and launches
//! of the kernels of `nuvec_kernels::cuda`. The counterpart of [`crate::Device`]'s Metal
//! runtime, with the same role. The driver is opened at run time and nothing else of CUDA is
//! needed.

pub mod arrays;
mod device;
mod driver;
mod error;
pub mod kernels;
pub mod layers;
mod memory;
mod queue;
mod sys;

pub use device::{Device, DeviceInfo};
pub use driver::driver_release;
pub use error::{CudaError, Result};
pub use memory::{ArrayBuffer, Buffer};
pub use nuvec_kernels::cuda::{
    arrays::{Combine, Packing, axpby},
    elementwise,
    gemm::Tile,
    layers::KEY_FEATURES,
    packed::Format,
    ptx,
};
