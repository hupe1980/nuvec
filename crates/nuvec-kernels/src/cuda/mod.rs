//! CUDA kernels as PTX that nuvec writes: element-wise work, attention, row reductions, matrix
//! products and packed products. The driver compiles them. The runtime lives in `nuvec_gpu::cuda`.

pub mod arrays;
mod attention;
pub mod elementwise;
pub mod gemm;
pub mod layers;
pub mod packed;
pub mod ptx;
pub mod sgemm;
