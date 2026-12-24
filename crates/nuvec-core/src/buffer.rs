//! Storage for array data.
//!
//! On a Mac with a GPU, array bytes live in shared Metal buffers from the device's caching
//! allocator (unified memory): CPU kernels and GPU kernels work on the same bytes, with no
//! copies. Arrays computed or created on CUDA use managed allocations, which the CPU can read;
//! host arrays move there when CUDA first uses them. Other arrays use host memory.

use bytemuck::{Pod, Zeroable};

use crate::{Error, Result};

/// A 64-byte block. Backing host buffers with these makes them 64-byte aligned.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
struct Align64([u8; 64]);

enum Storage {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    Cuda(nuvec_gpu::cuda::ArrayBuffer),
    Host(Vec<Align64>),
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    Metal(nuvec_gpu::Buffer),
}

/// A byte buffer, at least 64-byte aligned (Metal buffers are page aligned).
pub(crate) struct Buffer {
    storage: Storage,
    len: usize,
}

/// The GPU whose allocator array storage uses, if any.
#[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
fn device() -> Option<&'static nuvec_gpu::Device> {
    nuvec_gpu::Device::shared()
}

#[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
fn metal_error(e: nuvec_gpu::GpuError) -> Error {
    match e {
        nuvec_gpu::GpuError::OutOfMemory { bytes, free } => Error::OutOfMemory { bytes, free },
        e => Error::Backend(e.to_string()),
    }
}

impl Buffer {
    /// Allocations that submitted work fully initialises; host access waits for that work.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn from_cuda(buffer: impl Into<nuvec_gpu::cuda::ArrayBuffer>) -> Self {
        let buffer = buffer.into();
        let len = buffer.as_ref().len();
        Self::new(Storage::Cuda(buffer), len)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn cuda(&self) -> Result<&nuvec_gpu::cuda::Buffer> {
        match &self.storage {
            Storage::Cuda(b) => Ok(b.as_ref()),
            _ => Err(Error::Backend("expected CUDA array storage".into())),
        }
    }

    /// Whether the bytes live in memory the GPU works on.
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn is_cuda(&self) -> bool {
        matches!(self.storage, Storage::Cuda(_))
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(crate) fn cuda_mut(&mut self) -> Result<&mut nuvec_gpu::cuda::Buffer> {
        match &mut self.storage {
            Storage::Cuda(b) => Ok(b.as_mut()),
            _ => Err(Error::Backend("expected CUDA array storage".into())),
        }
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    fn cuda_read_offset(offset: isize) -> Result<usize> {
        usize::try_from(offset).map_err(|_| Error::Backend("negative CUDA read offset".into()))
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(unsafe_code)]
    pub(crate) fn copy_cuda<T: crate::Element>(&self, offset: isize, dst: &mut [T]) -> Result<()> {
        let offset = Self::cuda_read_offset(offset)?;
        // SAFETY: published buffers are initialized and immutable. The checked
        // element types accept every bit pattern. The copy is synchronous.
        unsafe { self.cuda()?.read_into(offset, dst) }.map_err(crate::cuda::error)
    }

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    #[allow(unsafe_code)]
    pub(crate) fn read_cuda<T: crate::Element>(
        &self,
        offset: isize,
        count: usize,
    ) -> Result<Vec<T>> {
        let offset = Self::cuda_read_offset(offset)?;
        // SAFETY: only immutable storage is published, and the read waits for its producer. The sealed
        // element types accept every bit pattern, and kernels write bools as 0 or 1. The driver
        // wrapper checks bounds.
        unsafe { self.cuda()?.read_to_vec(offset, count) }.map_err(crate::cuda::error)
    }

    /// Storage for GPU work to write (an output of a kernel): as [`try_alloc`](Self::try_alloc),
    /// but it may reuse memory that committed GPU work still uses (as MLX does); GPU work is
    /// ordered after those uses, and CPU access waits for them.
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    pub(crate) fn try_alloc_gpu(len: usize) -> Result<Self> {
        match device() {
            Some(device) => {
                let buffer = device.new_gpu_buffer(len).map_err(metal_error)?;
                Ok(Self::new(Storage::Metal(buffer), len))
            }
            None => Self::try_alloc(len),
        }
    }

    /// A buffer of `len` bytes with unspecified contents (a reused allocation holds stale
    /// bytes). For outputs that are overwritten entirely.
    pub(crate) fn try_alloc(len: usize) -> Result<Self> {
        #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
        if let Some(device) = device() {
            let buffer = device.new_buffer(len).map_err(metal_error)?;
            return Ok(Self::new(Storage::Metal(buffer), len));
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(len.div_ceil(64))
            .map_err(|_| Error::OutOfMemory {
                bytes: len,
                free: None,
            })?;
        blocks.resize(len.div_ceil(64), Align64([0; 64]));
        Ok(Self::new(Storage::Host(blocks), len))
    }

    /// The bytes of the file at `path`: memory-mapped without a copy where arrays live in
    /// Metal memory, read into host memory elsewhere.
    pub(crate) fn map_file(path: &std::path::Path) -> Result<Self> {
        #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
        if let Some(device) = device() {
            let buffer = device.map_file(path).map_err(|e| match e {
                // Over the memory limit (`active + mapped`): refused before anything is
                // wired.
                nuvec_gpu::GpuError::OutOfMemory { bytes, free } => {
                    Error::OutOfMemory { bytes, free }
                }
                e => Error::Io(e.to_string()),
            })?;
            let len = buffer.len();
            return Ok(Self::new(Storage::Metal(buffer), len));
        }
        let bytes =
            std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        let mut buffer = Self::try_alloc(bytes.len())?;
        buffer.bytes_mut().copy_from_slice(&bytes);
        Ok(buffer)
    }

    /// The bytes `offset..offset + len` of the file at `path` (`offset` a page multiple):
    /// mapped without a copy where arrays live in Metal memory, read elsewhere.
    pub(crate) fn map_file_range(
        path: &std::path::Path,
        offset: usize,
        len: usize,
    ) -> Result<Self> {
        #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
        if let Some(device) = device() {
            let buffer = device
                .map_file_range(path, offset, len)
                .map_err(|e| match e {
                    nuvec_gpu::GpuError::OutOfMemory { bytes, free } => {
                        Error::OutOfMemory { bytes, free }
                    }
                    e => Error::Io(e.to_string()),
                })?;
            let len = buffer.len();
            return Ok(Self::new(Storage::Metal(buffer), len));
        }
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(io)?;
        let file_len = file.metadata().map_err(io)?.len();
        if offset
            .checked_add(len)
            .is_none_or(|end| end as u64 > file_len)
        {
            return Err(Error::Io(format!(
                "{}: mapped range exceeds the file",
                path.display()
            )));
        }
        let mut buffer = Self::try_alloc(len)?;
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&file, buffer.bytes_mut(), offset as u64)
            .map_err(io)?;
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = file;
            file.seek(SeekFrom::Start(offset as u64)).map_err(io)?;
            file.read_exact(buffer.bytes_mut()).map_err(io)?;
        }
        Ok(buffer)
    }

    /// A buffer of `len` zero bytes.
    pub(crate) fn try_zeroed(len: usize) -> Result<Self> {
        let mut buffer = Self::try_alloc(len)?;
        if !matches!(buffer.storage, Storage::Host(_)) {
            buffer.bytes_mut().fill(0); // host blocks are already zeroed
        }
        Ok(buffer)
    }

    fn new(storage: Storage, len: usize) -> Self {
        #[cfg(test)]
        live::inc(len);
        Self { storage, len }
    }

    /// Size in bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.storage {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            #[allow(unsafe_code)]
            Storage::Cuda(buffer) => {
                #[cfg(test)]
                crate::cuda::tests::READS.set(crate::cuda::tests::READS.get() + 1);
                let buffer = buffer.as_ref();
                buffer.settle().expect("the CUDA stream completes");
                // SAFETY: the published allocation is immutable, and its producer completed.
                unsafe { buffer.as_slice() }
            }
            Storage::Host(blocks) => &bytemuck::cast_slice(blocks)[..self.len],
            #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
            Storage::Metal(buffer) => buffer
                .contents()
                .expect("no GPU work uses array storage during CPU access"),
        }
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        match &mut self.storage {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Storage::Cuda(_) => unreachable!("CUDA storage cannot be donated to the CPU"),
            Storage::Host(blocks) => &mut bytemuck::cast_slice_mut(blocks)[..self.len],
            #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
            Storage::Metal(buffer) => buffer
                .contents_mut()
                .expect("no GPU work uses array storage during CPU access"),
        }
    }

    /// The contents as `T`s: every whole `T` (a mapped file may end with a partial one).
    pub(crate) fn typed<T: Pod>(&self) -> &[T] {
        let whole = self.len - self.len % size_of::<T>();
        // An empty slice may carry an unaligned dangling pointer; never cast it.
        if whole == 0 {
            &[]
        } else {
            bytemuck::cast_slice(&self.bytes()[..whole])
        }
    }

    /// The contents as mutable `T`s: every whole `T`.
    pub(crate) fn typed_mut<T: Pod>(&mut self) -> &mut [T] {
        let whole = self.len - self.len % size_of::<T>();
        if whole == 0 {
            &mut []
        } else {
            bytemuck::cast_slice_mut(&mut self.bytes_mut()[..whole])
        }
    }

    /// The Metal buffer holding the bytes, if they live in unified GPU memory.
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    pub(crate) fn metal(&self) -> Option<&nuvec_gpu::Buffer> {
        match &self.storage {
            Storage::Metal(buffer) => Some(buffer),
            Storage::Host(_) => None,
        }
    }

    /// The Metal buffer holding the bytes, mutably, if they live in unified GPU memory.
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    pub(crate) fn metal_mut(&mut self) -> Option<&mut nuvec_gpu::Buffer> {
        match &mut self.storage {
            Storage::Metal(buffer) => Some(buffer),
            Storage::Host(_) => None,
        }
    }

    /// Whether the CPU may write the bytes now: host memory, or a Metal buffer that is not
    /// a mapped file and that no submitted GPU work uses.
    pub(crate) fn cpu_writable(&self) -> bool {
        match &self.storage {
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            Storage::Cuda(_) => false,
            Storage::Host(_) => true,
            #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
            Storage::Metal(buffer) => !buffer.is_mapped() && !buffer.in_use(),
        }
    }

    /// Whether the bytes live in GPU-visible unified memory.
    #[cfg_attr(
        not(all(test, feature = "metal", target_os = "macos", not(miri))),
        allow(dead_code)
    )]
    pub(crate) fn is_metal(&self) -> bool {
        #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
        return matches!(self.storage, Storage::Metal(_));
        #[cfg(not(all(feature = "metal", target_os = "macos", not(miri))))]
        false
    }
}

#[cfg(test)]
impl Drop for Buffer {
    fn drop(&mut self) {
        live::dec();
    }
}

/// Per-thread count of live buffers, for memory-retention tests.
#[cfg(test)]
pub(crate) mod live {
    use std::cell::Cell;

    thread_local!(static LIVE: Cell<isize> = const { Cell::new(0) });

    thread_local!(static BYTES: Cell<usize> = const { Cell::new(0) });

    /// Total logical buffer bytes requested on this thread, including freed temporaries.
    pub(crate) fn requested_bytes() -> usize {
        BYTES.get()
    }

    pub(crate) fn inc(len: usize) {
        BYTES.set(BYTES.get() + len);
        LIVE.set(LIVE.get() + 1);
    }
    pub(crate) fn dec() {
        LIVE.set(LIVE.get() - 1);
    }
    pub(crate) fn count() -> isize {
        LIVE.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_and_sized() {
        let mut b = Buffer::try_zeroed(12).unwrap();
        assert_eq!(b.bytes().len(), 12);
        assert_eq!(b.bytes().as_ptr() as usize % 64, 0);
        b.typed_mut::<f32>()[2] = 1.5;
        assert_eq!(b.typed::<f32>(), &[0.0, 0.0, 1.5]);
        assert!(Buffer::try_zeroed(0).unwrap().bytes().is_empty());
    }

    #[test]
    fn zeroed_even_when_reused() {
        let mut dirty = Buffer::try_alloc(4096).unwrap();
        dirty.bytes_mut().fill(0xAB);
        drop(dirty);
        assert!(
            Buffer::try_zeroed(4096)
                .unwrap()
                .bytes()
                .iter()
                .all(|&b| b == 0)
        );
    }

    #[test]
    #[cfg(all(feature = "metal", target_os = "macos", not(miri)))]
    fn arrays_live_in_unified_memory() {
        let Some(device) = device() else { return };
        let before = device.memory();
        let a = crate::ops::imp::zeros(&[1 << 18], crate::DType::F32).unwrap(); // 1 MiB
        a.eval().unwrap(); // filled when evaluated, as MLX's
        let storage = a.data().expect("evaluated data");
        assert!(storage.buffer.is_metal());
        assert!(
            device.memory().active >= before.active + (1 << 20) || device.memory().peak >= 1 << 20
        );
        drop(a);
    }
}
