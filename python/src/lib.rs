//! The native `nuvec` module: MLX's Python API (`mlx.core`) over the Rust engine.
// Unsafe code only in `interop`, where other libraries read and lend raw memory.
#![deny(unsafe_code)]

mod array;
mod classifier;
mod convert;
mod device;
mod distributed;
mod dtype;
mod fft;
mod format;
mod index;
mod interop;
mod kernel;
mod linalg;
mod ops;
mod random;
mod runtime;
mod speech;

use nuvec::{Array, Error, OpErrorKind};
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;

pyo3::import_exception!(queue, Full);

/// A file error is an `OSError`, as in Python, and a `RuntimeError`, as in MLX.
fn file_error(msg: String) -> PyErr {
    static TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
    Python::attach(|py| match TYPE.import(py, "nuvec._errors", "FileError") {
        Ok(ty) => PyErr::from_type(ty.clone(), msg),
        Err(e) => e,
    })
}

/// The Python exception for an engine error, as MLX raises it: `[op] message`.
pub(crate) fn error(e: Error) -> PyErr {
    match e {
        Error::Op { op, kind, .. } => {
            let msg = format!("[{op}] {kind}");
            match kind {
                // An axis given twice is a wrong value, as in MLX.
                OpErrorKind::InvalidAxis { axis, ndim }
                    if (-(ndim as i64)..ndim as i64).contains(&i64::from(axis)) =>
                {
                    PyValueError::new_err(msg)
                }
                OpErrorKind::InvalidAxis { .. } | OpErrorKind::InvalidIndex { .. } => {
                    PyIndexError::new_err(msg)
                }
                OpErrorKind::OutOfMemory { .. } => PyMemoryError::new_err(msg),
                _ => PyValueError::new_err(msg),
            }
        }
        Error::InvalidArgument(msg) => PyValueError::new_err(msg),
        Error::OutOfMemory { .. } => PyMemoryError::new_err(e.to_string()),
        Error::Io(msg) => file_error(msg),
        Error::Busy(msg) => Full::new_err(msg),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// `a`, or the error recorded on it (shape and dtype errors raise at the call, as in MLX).
#[inline]
pub(crate) fn checked(a: Array) -> PyResult<Array> {
    a.check().map_err(error)
}

#[pymodule]
mod _native {
    use pyo3::prelude::*;

    #[allow(non_upper_case_globals)]
    #[pymodule_export]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    #[pymodule_export]
    use crate::array::{ArrayAt, ArrayIterator, PyArr};
    #[pymodule_export]
    use crate::classifier::SequenceClassifier;
    #[pymodule_export]
    use crate::device::{
        DeviceType, PyDevice, PyStream, StreamContext, clear_cache, clear_streams, default_device,
        default_stream, device_count, device_info, get_active_memory, get_array_buffer_size,
        get_cache_memory, get_memory_limit, get_peak_memory, is_available, new_stream,
        new_thread_local_stream, new_thread_unsafe_stream, reset_peak_memory, set_cache_limit,
        set_default_device, set_default_stream, set_memory_limit, set_tf32, set_wired_limit,
        stream, synchronize,
    };
    #[pymodule_export]
    use crate::dtype::{Dtype, DtypeCategory, Finfo, Iinfo, issubdtype};
    #[pymodule_export]
    use crate::format::{PrintOptions, get_printoptions, set_printoptions};
    #[pymodule_export]
    use crate::interop::from_dlpack;
    #[pymodule_export]
    use crate::ops::{
        abs, acos, acosh, add, addmm, all, allclose, any, arange, arccos, arccosh, arcsin, arcsinh,
        arctan, arctan2, arctanh, argmax, argmin, argpartition, argsort, array_equal, as_strided,
        asarray, asin, asinh, astype, async_eval, atan, atan2, atanh, atleast_1d, atleast_2d,
        atleast_3d, bartlett, bitwise_and, bitwise_invert, bitwise_left_shift, bitwise_or,
        bitwise_right_shift, bitwise_xor, blackman, block_masked_mm, broadcast_arrays,
        broadcast_shapes, broadcast_to, can_cast, ceil, clip, concat, concatenate, conj, conjugate,
        contiguous, conv_general, conv_transpose1d, conv_transpose2d, conv_transpose3d, conv1d,
        conv2d, conv3d, convolve, cos, cosh, count_nonzero, cummax, cummin, cumprod, cumsum,
        cumulative_prod, cumulative_sum, degrees, depends, dequantize, diag, diagonal, diff,
        divide, divmod, einsum, einsum_path, empty, empty_like, equal, erf, erfinv, eval, exp,
        expand_dims, expm1, eye, flatten, flip, floor, floor_divide, from_fp8, full, full_like,
        gather_mm, gather_qmm, gather_qqmm, greater, greater_equal, hadamard_transform, hamming,
        hanning, identity, imag, inner, isclose, isdtype, isfinite, isinf, isnan, isneginf,
        isposinf, kron, left_shift, less, less_equal, linspace, load, log, log1p, log2, log10,
        logaddexp, logcumsumexp, logical_and, logical_not, logical_or, logical_xor, logsumexp,
        matmul, matrix_norm, matrix_transpose, max, maximum, mean, median, meshgrid, min, minimum,
        minmax, moveaxis, multiply, nan_to_num, negative, not_equal, ones, ones_like, outer, pad,
        partition, permute_dims, positive, pow, power, prod, put_along_axis, qqmm, quantize,
        quantized_matmul, radians, real, reciprocal, remainder, repeat, reshape, result_type,
        right_shift, roll, round, rsqrt, save, save_gguf, save_safetensors, searchsorted,
        segmented_mm, sigmoid, sign, signbit, sin, sinh, slice, slice_update, softmax, sort, split,
        sqrt, square, squeeze, stack, std_, stop_gradient, subtract, sum, swapaxes, take,
        take_along_axis, tan, tanh, tensordot, tile, to_fp8, topk, trace, transpose, tri, tril,
        triu, trunc, unflatten, unique, unstack, var_, vecdot, view, where_, zeros, zeros_like,
    };
    #[pymodule_export]
    use crate::runtime::{
        _backend, _cli, _cuda_stats, _current_backend, _device_report, _inspect, _is_evaluated,
        _lstsq, _metal_allocator, _set_backend, _transform, _validate, AttentionCache, Batch,
        Chunks, Compiled, CustomFunction, Model, Session, Stream,
    };

    /// Pseudo-random number generation with explicit keys.
    #[pymodule]
    mod random {
        #[pymodule_export]
        use crate::random::{
            _set_state, _state, bernoulli, categorical, gumbel, key, laplace, multivariate_normal,
            normal, permutation, randint, seed, split, truncated_normal, uniform,
        };
    }

    /// Groups of processes and collectives over them.
    #[pymodule]
    mod distributed {
        #[pymodule_export]
        use crate::distributed::{
            PyGroup, all_gather, all_max, all_min, all_sum, init, is_available, recv, recv_like,
            send, sum_scatter,
        };
    }

    /// Fourier transforms.
    #[pymodule]
    mod fft {
        #[pymodule_export]
        use crate::fft::{
            fft, fft2, fftfreq, fftn, fftshift, hfft, ifft, ifft2, ifftn, ifftshift, ihfft, irfft,
            irfft2, irfftn, istft, rfft, rfft2, rfftfreq, rfftn, spectrogram, stft,
        };
    }

    /// Speech: features, WAV files and recognition.
    #[pymodule]
    mod speech {
        #[pymodule_export]
        use crate::speech::{
            LogMel, Parakeet, Segment, Token, Transcript, Whisper, Word, load, mel_filters,
            read_wav, resample,
        };
    }

    /// Linear algebra.
    #[pymodule]
    mod _linalg {
        #[pymodule_export]
        use crate::linalg::{
            cholesky, cholesky_inv, cross, det, diagonal, eig, eigh, eigvals, eigvalsh, inv, lu,
            lu_factor, matrix_norm, norm, outer, pinv, qr, slogdet, solve, solve_triangular, svd,
            trace, tri_inv, vector_norm,
        };
        #[pymodule_export]
        use crate::ops::{matmul, matrix_transpose, tensordot, vecdot};
    }

    /// Metal capture, kernel profile and Neural Accelerator facts.
    #[pymodule]
    mod _metal {
        #[pymodule_export]
        use crate::device::{is_nax_available, profile_report, start_capture, stop_capture};
    }

    /// Fused operations.
    #[pymodule]
    mod fast {
        #[pymodule_export]
        use crate::kernel::{PyMetalKernel, metal_kernel};
        #[pymodule_export]
        use crate::runtime::{
            cross_entropy, gated_delta_update, layer_norm, rms_norm, rope,
            scaled_dot_product_attention,
        };
    }
}
