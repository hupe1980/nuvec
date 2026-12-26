//! Reading and writing arrays: safetensors (MLX's checkpoint format), GGUF (llama.cpp's)
//! and NumPy's `.npy`, any tree of arrays by path ([`save`], [`load_into`]),
//! the IDX format (MNIST) and a minimal [`json`] parser for model files. Files whose
//! tensors are aligned (files nuvec writes are) are memory-mapped without a copy; others,
//! such as mlx-community checkpoints with unpadded headers, are read once at load, in
//! parallel, without being mapped.
//!
//! **Stability:** no promise when this crate is depended on directly; depend on `nuvec`,
//! whose re-exports are semver-tracked.

#![forbid(unsafe_code)]

pub mod data;
mod gguf;
mod idx;
pub mod json;
mod npy;
mod safetensors;
mod tree;

pub use gguf::{Gguf, GgufValue, decode_gguf, encode_gguf, load_gguf, save_gguf};
pub use idx::{parse_idx, read_idx};
pub use npy::{NpyRows, load_npy, save_npy};
pub use nuvec_core::{FileRows, LazyFile};
pub use safetensors::{
    Footprint, LazySafetensors, SafeTensors, SafetensorsPrefix, SaveHandle, TensorInfo,
    align_safetensors, decode_safetensors, encode_safetensors, load_safetensors,
    load_safetensors_cached, load_safetensors_checked, load_safetensors_filtered,
    load_safetensors_owned, safetensors_footprint, safetensors_footprint_filtered,
    safetensors_header, safetensors_layout, safetensors_prefix, safetensors_tensors,
    save_safetensors, save_safetensors_async,
};
pub use tree::{load_into, save};

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
