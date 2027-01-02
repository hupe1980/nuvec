//! Lazy array graph, primitives, dtypes, streams and evaluation: the core of nuvec.
//!
//! Operations on [`Array`]s record a graph and return immediately. Nothing is computed
//! until an array is evaluated, explicitly or by reading it back:
//!
//! ```
//! use nuvec_core::{Result, array, ops};
//!
//! # fn main() -> Result<()> {
//! let a = array![1.0, 2.0, 3.0];
//! let b = ops::full([3], 10.0);
//! let c = (&a + &b) * &a; // lazy: nothing computed yet
//! assert!(!c.is_evaluated());
//! assert_eq!(c.to_vec::<f32>()?, vec![11.0, 24.0, 39.0]);
//! # Ok(())
//! # }
//! ```
//!
//! Operations are methods (`x.exp().sum(-1)`), with free mirrors of MLX's names in [`ops`].
//! They never return `Result`: an invalid call gives a *failed array* carrying the op, the
//! caller's source location and the reason ([`Error::Op`]); arrays computed from it fail
//! with the same error, which surfaces at [`Array::check`], [`Array::eval`], [`Array::item`],
//! [`Array::to_vec`] or [`Array::copy_to_slice`]:
//!
//! ```
//! use nuvec_core::{OpErrorKind, array};
//!
//! let x = array![[1.0, 2.0, 3.0]];
//! let y = x.reshape([2, -1]).exp(); // 3 elements cannot be [2, -1]
//! let err = y.check().unwrap_err();
//! assert!(matches!(err.kind(), Some(OpErrorKind::ReshapeSize { size: 3, .. })));
//! assert_eq!(err.location().unwrap().file(), file!());
//! ```
//!
//! Binary operations promote types (MLX's table) and broadcast shapes (NumPy rules); views
//! (`reshape`, `transpose`, basic indexing with [`Array::i`], `broadcast_to`, `expand_dims`,
//! `squeeze`) share data.
//!
//! Reductions (`sum`, `mean`, `max`, `argmax`, …) work over any axes and layouts;
//! `matmul` broadcasts batch dimensions and uses a SIMD GEMM on the CPU.
//!
//! The default device is Metal on Apple Silicon, and on Linux a CUDA GPU (the `cuda`
//! feature, [`Device::cuda`]) or else the CPU. Operations without a GPU kernel (for example
//! float64) run on the CPU, and arrays of every device mix in one graph.
//!
//! ```
//! use nuvec_core::{Device, array, with_stream};
//!
//! # fn main() -> nuvec_core::Result<()> {
//! let x = array![1.0, 2.0, 3.0];
//! // A Metal kernel on a Mac; an `UnsupportedDevice` error elsewhere.
//! let y = with_stream(Device::gpu(0), || &x * &x);
//! # if y.eval().is_ok() { assert_eq!(y.to_vec::<f32>()?, vec![1.0, 4.0, 9.0]); }
//! # Ok(())
//! # }
//! ```
//!
//! Each thread's default stream is the GPU's when Metal or CUDA is ready, else the CPU's
//! ([`default_device`]); [`with_stream`] changes it for a scope, [`set_default_stream`] for
//! the calling thread.
//!
//! Threads may evaluate arrays that share work concurrently (each node runs once). A
//! transform traces on the calling thread: evaluating its tracers on other threads
//! (rayon, say) while it runs is unsupported.
//!
//! **Stability:** no promise when this crate is depended on directly; depend on `nuvec`,
//! whose re-exports are semver-tracked.

// The only `unsafe` code is the GPU dispatch helpers in `gpu.rs` (nuvec-gpu's dispatch is
// `unsafe`: core vouches for its own kernels staying in bounds).
#![deny(unsafe_code)]

mod array;
mod axes;
mod batching;
mod buffer;
mod cast;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod composed;
mod conv;
mod creation;
#[cfg(all(feature = "cuda", target_os = "linux"))]
mod cuda;
mod custom;
mod derivatives;
mod device;
mod display;
pub mod distributed;
mod dtype;
mod error;
mod eval;
pub mod fast;
pub mod fft;
mod file;
mod file_rows;
mod fp8;
mod hadamard;
pub mod memory;
pub mod metal;
mod products;
// Parts of it are only used by the Metal backend.
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
mod fused;
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
mod fusion;
mod gpu;
pub mod graph;
mod index;
mod indexing;
// Parts of it are only used by the Metal backend.
#[cfg_attr(
    not(all(feature = "metal", target_os = "macos", not(miri))),
    allow(dead_code)
)]
mod kernel;
mod kernels;
pub mod linalg;
pub mod ops;
mod primitive;
mod quantized;
pub mod random;
mod scalar;
mod shape;
mod sorting;
pub mod speculative;
mod transforms;
pub mod tree;
mod view;

#[doc(hidden)]
pub use creation::__private;

pub use array::{Array, HostView};
pub use axes::{Axes, Axis, IntoShape, ScanOptions, VarOptions};
pub use custom::{
    CustomFunction, CustomFunctionFlat, checkpoint, checkpoint_flat, custom_function,
    custom_function_flat,
};
pub use device::{
    BackendStatus, Device, DeviceKind, DeviceReport, Stream, default_device, default_stream,
    device_report, processor_name, set_default_stream, with_stream,
};
pub use dtype::{Category, Complex64, DType, Element, at_least_float, bf16, f16, promote_types};
pub use error::{Error, OpErrorKind, Result};
pub use eval::{Scheduled, async_eval, eval, schedule};
pub use file::{MappedFile, MappedRanges};
pub use file_rows::{FileRows, LazyFile};
pub use index::{ArrayIndex, At, Ellipsis, NewAxis, Step, Stepped};
pub use nuvec_macros as macros;
#[doc(hidden)]
pub use nuvec_macros::{Static, Tree};
pub use primitive::ScatterReduce;
pub use products::QqmmWeight;
pub use quantized::{GatherQmm, Quant, QuantMode, Quantized};
pub use scalar::{Scalar, ScalarOperand, ScalarOrArray};
pub use transforms::{
    GradOutput, InAxes, InAxis, IntoResult, OutAxes, Vmap, grad, grad_flat, jvp, jvp_flat,
    value_and_grad, value_and_grad_flat, vjp, vjp_flat, vmap, vmap_flat,
};
pub use tree::__derive;
pub use tree::{
    LeafKind, Leaves, LoadMode, Param, Static, Tree, TreeDef, Visit, VisitMut, Visitor, VisitorMut,
};

// Graph-level items, public in `graph`, used across the crate by their short paths.
pub(crate) use graph::SliceArg;
pub(crate) use graph::UnaryOp;

/// The everyday names in one import: `use nuvec_core::prelude::*;`. Operations are methods
/// of [`Array`]; the free functions (MLX's names) are in [`ops`], best imported as a module
/// (`use nuvec_core::ops as mx;`, then `mx::zeros([2, 3], DType::F32)`).
pub mod prelude {
    pub use crate::{Array, DType, Ellipsis, Error, NewAxis, Result, Step, array, with_stream};
}

/// Products with at most this many rows give each row the bits of the same row's
/// one-row product: dense matrix products in float32, float16 and bfloat16 always, and
/// quantized and gathered (mixture-of-experts) products recorded or evaluated under
/// [`with_row_exact`]. See the `nuvec` crate's "Determinism" section.
pub const ROW_INDEPENDENT_ROWS: usize = 8;

thread_local! {
    /// Whether operations recorded or evaluated on this thread keep rows independent
    /// ([`with_row_exact`]).
    static ROW_EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with row-exact operations on this thread: quantized and gathered products and
/// attention of up to [`ROW_INDEPENDENT_ROWS`] rows (tokens, for gathers) give each row the
/// bits it has alone. An operation is row-exact if it is recorded inside, wherever it is
/// evaluated, or evaluated inside.
///
/// The products take one matrix-vector product per row, or few-row kernels with the same
/// arithmetic. Outside, they route as MLX does, whose multi-vector kernels are faster from 3
/// rows on but give a row other bits than its one-row product. Attention changes on CUDA only,
/// where it otherwise shares out a row's keys by the number of rows. Speculative verification
/// runs in this mode, and so can batched serving that must equal each request run alone.
pub fn with_row_exact<R>(f: impl FnOnce() -> R) -> R {
    let _mode = RowExact::enter(true);
    f()
}

/// Holds the thread's row-exact mode; dropping it restores the mode before.
pub(crate) struct RowExact(bool);

impl RowExact {
    /// Row-exact if `on`, else as before.
    pub(crate) fn enter(on: bool) -> Self {
        Self(ROW_EXACT.with(|r| r.replace(r.get() || on)))
    }
}

impl Drop for RowExact {
    fn drop(&mut self) {
        ROW_EXACT.with(|r| r.set(self.0));
    }
}

static TF32: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lets float32 products and attention round their factors to TF32, which keeps ten of the 23
/// mantissa bits, where a GPU multiplies it faster. Returns the setting before. Off by
/// default. It applies to the whole process and to everything evaluated afterwards.
/// [`with_row_exact`] takes precedence, and other types are unaffected.
pub fn set_tf32(on: bool) -> bool {
    TF32.swap(on, std::sync::atomic::Ordering::Relaxed)
}

/// Whether float32 factors may round to TF32 ([`set_tf32`]).
pub fn tf32() -> bool {
    TF32.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether operations recorded or evaluated on this thread are row-exact
/// ([`with_row_exact`]).
pub fn row_exact() -> bool {
    ROW_EXACT.with(std::cell::Cell::get)
}

thread_local! {
    /// Whether products evaluated on this thread may take the Neural Accelerator kernels
    /// when they are active.
    pub(crate) static NAX_ROUTE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Lets (`true`, the default) or keeps (`false`) products evaluated on this thread from the
/// Neural Accelerator kernels, so a test compares them with the existing kernels; returns
/// the previous setting. A test diagnostic, not a stable API: `NUVEC_NAX` is the switch.
#[doc(hidden)]
pub fn __nax_route(on: bool) -> bool {
    NAX_ROUTE.with(|r| r.replace(on))
}

/// The GPU dispatches this process has encoded, so a test counts what an evaluation
/// encodes. A test diagnostic, not a stable API: other threads' evaluations count too.
#[doc(hidden)]
pub fn __gpu_dispatches() -> u64 {
    gpu::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
