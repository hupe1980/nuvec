//! CUDA kernels generated in Rust. PTX covers elementwise work, attention, row reductions
//! and default f32 products. The Linux cuTile kernels handle reduced precision and tuned
//! matrix products. The runtime lives in `nuvec_gpu::cuda`.

mod attention;
pub mod ptx;
pub mod sgemm;
#[cfg(target_os = "linux")]
pub mod tile;
