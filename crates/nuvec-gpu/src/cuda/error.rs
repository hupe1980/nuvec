//! Errors of the CUDA runtime.

use std::fmt;

/// Why a CUDA operation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CudaError {
    /// The device lacks a required capability.
    Unsupported(String),
    /// No visible GPU.
    NoDevice(String),
    /// A driver call failed.
    Driver {
        /// The call.
        call: &'static str,
        /// The driver's message.
        message: String,
    },
    /// Memory for this many bytes could not be allocated (or exceeds the memory limit).
    OutOfMemory {
        /// Bytes asked for.
        bytes: usize,
        /// Bytes left under the memory limit, if known.
        free: Option<usize>,
    },
    /// An argument is invalid.
    InvalidArgument(String),
}

/// `Result` with [`CudaError`].
pub type Result<T> = std::result::Result<T, CudaError>;

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "unsupported CUDA device: {msg}"),
            Self::NoDevice(msg) => write!(f, "no CUDA device: {msg}"),
            Self::Driver { call, message } => write!(f, "CUDA {call}: {message}"),
            Self::OutOfMemory { bytes, free } => {
                write!(
                    f,
                    "CUDA out of memory: {}",
                    crate::error::out_of_memory(*bytes, *free)
                )
            }
            Self::InvalidArgument(msg) => write!(f, "CUDA: {msg}"),
        }
    }
}

impl std::error::Error for CudaError {}
