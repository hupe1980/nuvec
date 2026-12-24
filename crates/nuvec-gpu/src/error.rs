//! Errors of the Metal runtime.

use std::fmt;

/// Why a GPU operation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuError {
    /// This build embeds no kernel library. Builds for macOS (15 or later, nuvec's floor)
    /// always embed one, precompiled or as runtime sources, so they never report this.
    NoKernels,
    /// The kernel library could not be loaded or compiled.
    LibraryLoad(String),
    /// No kernel with this name exists in the library.
    MissingKernel(String),
    /// A compute pipeline could not be created.
    Pipeline {
        /// The kernel name.
        name: String,
        /// Metal's description.
        message: String,
    },
    /// A dispatch argument is invalid (offset out of range, too many arguments, …).
    InvalidArgument(String),
    /// The buffer is used by submitted GPU work that has not been waited on.
    BufferInUse,
    /// Metal could not allocate a buffer or command object of this many bytes.
    OutOfMemory {
        /// Bytes asked for.
        bytes: usize,
        /// Bytes left under the memory limit, if known.
        free: Option<usize>,
    },
    /// The command buffer failed on the GPU.
    CommandBuffer(String),
    /// A file could not be opened or mapped.
    Io(String),
    /// The buffer is a read-only mapped file.
    ReadOnly,
    /// A GPU capture could not start (see `Device::start_capture`).
    Capture(String),
}

/// `Result` with [`GpuError`].
pub type Result<T> = std::result::Result<T, GpuError>;

/// `bytes` do not fit in the `free` ones.
pub(crate) fn out_of_memory(bytes: usize, free: Option<usize>) -> String {
    let left = free.map_or(String::new(), |free| format!(", {free} are free"));
    format!("cannot allocate {bytes} bytes{left}")
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoKernels => f.write_str("the Metal kernel library is unavailable in this build"),
            Self::LibraryLoad(msg) => write!(f, "cannot load the Metal kernel library: {msg}"),
            Self::MissingKernel(name) => write!(f, "no Metal kernel named `{name}`"),
            Self::Pipeline { name, message } => {
                write!(f, "cannot create pipeline `{name}`: {message}")
            }
            Self::InvalidArgument(msg) => write!(f, "invalid dispatch argument: {msg}"),
            Self::BufferInUse => {
                f.write_str("buffer is in use by submitted GPU work; wait for it first")
            }
            Self::OutOfMemory { bytes, free } => {
                write!(f, "Metal out of memory: {}", out_of_memory(*bytes, *free))
            }
            Self::CommandBuffer(msg) => write!(f, "GPU command buffer failed: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::ReadOnly => f.write_str("the buffer is a read-only mapped file"),
            Self::Capture(msg) => write!(f, "GPU capture: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}
