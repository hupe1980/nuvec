//! Managed memory (`cuMemAllocManaged`) through a size-class cache, as MLX's CUDA
//! allocator sizes its blocks (powers of two below 16 KiB, then 16 KiB pages). The host
//! can read completed results directly. Slice uploads copy on the device stream and wait
//! before returning the host borrow; scalars travel in the command and do not wait. A freed
//! block is reused at once: the queue runs its new uses after the old ones. The driver manages page migration.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use super::device::Device;
use super::error::{CudaError, Result};
use super::queue::Queue;
use super::sys::{self, Driver};
use crate::MemoryStats;

const PAGE: usize = 16 << 10;
/// The GPU's large pages.
const LARGE_PAGE: usize = 2 << 20;

#[derive(Default)]
struct State {
    free: HashMap<usize, Vec<sys::CUdeviceptr>>,
    // At most one idle block whose first four bytes are known to be zero.
    zero: Option<sys::CUdeviceptr>,
    stats: MemoryStats,
}

/// The device's allocator.
pub(crate) struct Pool {
    state: Mutex<State>,
    /// The context every allocation belongs to, made current on the calling thread before
    /// each driver call (evaluations run on any thread).
    ctx: sys::CUcontext,
    driver: &'static Driver,
    /// Waiting kernels, which may use cached blocks.
    queue: Arc<Queue>,
}

// SAFETY: a driver context handle; the driver allows any thread to make it current.
unsafe impl Send for Pool {}
// SAFETY: as above; the state is behind a mutex.
unsafe impl Sync for Pool {}

/// The size class of `n` bytes.
fn rounded(n: usize) -> usize {
    match n {
        0..=8 => 8,
        n if n < PAGE => n.next_power_of_two(),
        n => n.div_ceil(PAGE) * PAGE,
    }
}

impl Pool {
    pub(crate) fn new(
        total: usize,
        driver: &'static Driver,
        ctx: sys::CUcontext,
        queue: Arc<Queue>,
    ) -> Self {
        let limit = total / 20 * 19;
        Self {
            ctx,
            driver,
            queue,
            state: Mutex::new(State {
                stats: MemoryStats {
                    memory_limit: limit,
                    cache_limit: limit,
                    ..Default::default()
                },
                ..Default::default()
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // Driver calls follow under the lock: the context must be current on this thread.
        // SAFETY: a live context of this device.
        unsafe { (self.driver.cuCtxSetCurrent)(self.ctx) };
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A block of at least `len` bytes, its size, whether it holds the scalar zero and whether
    /// it is new.
    fn alloc(&self, len: usize) -> Result<(sys::CUdeviceptr, usize, bool, bool)> {
        if len > isize::MAX as usize {
            return Err(CudaError::OutOfMemory {
                bytes: len,
                free: None,
            });
        }
        let size = rounded(len);
        let mut s = self.lock();
        let free = s.stats.memory_limit.saturating_sub(s.stats.active);
        if size > free {
            return Err(CudaError::OutOfMemory {
                bytes: len,
                free: Some(free),
            });
        }
        let (ptr, new) = match s.free.get_mut(&size).and_then(Vec::pop) {
            Some(p) => {
                s.stats.cache -= size;
                (p, false)
            }
            None => {
                let remaining = s.stats.memory_limit - s.stats.active - size;
                let excess = s.stats.cache.saturating_sub(remaining);
                if excess > 0 {
                    self.release(&mut s, excess);
                }
                let mut p: sys::CUdeviceptr = 0;
                // SAFETY: an out-parameter and a positive size; global attachment makes the
                // memory accessible from every stream and the host.
                let r = unsafe {
                    (self.driver.cuMemAllocManaged)(&mut p, size, sys::CU_MEM_ATTACH_GLOBAL)
                };
                if r != sys::CUDA_SUCCESS {
                    // Give the cache back to the driver and try once more.
                    self.release(&mut s, usize::MAX);
                    // SAFETY: as above.
                    let r = unsafe {
                        (self.driver.cuMemAllocManaged)(&mut p, size, sys::CU_MEM_ATTACH_GLOBAL)
                    };
                    if r == sys::CUDA_ERROR_OUT_OF_MEMORY {
                        return Err(CudaError::OutOfMemory {
                            bytes: len,
                            free: None,
                        });
                    }
                    self.driver.check("cuMemAllocManaged", r)?;
                }
                self.queue.owns(p, size);
                s.stats.system_allocations += 1;
                (p, true)
            }
        };
        s.stats.active += size;
        s.stats.peak = s.stats.peak.max(s.stats.active);
        let zero = s.zero == Some(ptr);
        if zero {
            s.zero = None;
        }
        Ok((ptr, size, zero, new))
    }

    fn free(&self, ptr: sys::CUdeviceptr, size: usize, zero: bool) {
        let mut s = self.lock();
        if zero {
            s.zero = Some(ptr);
        }
        s.stats.active -= size;
        s.stats.cache += size;
        s.free.entry(size).or_default().push(ptr);
        let limit = s
            .stats
            .cache_limit
            .min(s.stats.memory_limit.saturating_sub(s.stats.active));
        let excess = s.stats.cache.saturating_sub(limit);
        if excess > 0 {
            self.release(&mut s, excess);
        }
    }

    /// Frees cached blocks, the largest first, until `bytes` are released.
    fn release(&self, s: &mut State, bytes: usize) {
        // Submitted work may still use cached blocks.
        self.queue.flush();
        // SAFETY: `lock` made the context current; waiting has no other precondition.
        unsafe { (self.driver.cuCtxSynchronize)() };
        let mut freed = 0;
        let mut sizes: Vec<usize> = s.free.keys().copied().collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        for size in sizes {
            while freed < bytes {
                let Some(p) = s.free.get_mut(&size).and_then(Vec::pop) else {
                    break;
                };
                if s.zero == Some(p) {
                    s.zero = None;
                }
                self.queue.disowns(p);
                // SAFETY: a block this pool allocated, not in use (it is in the cache).
                unsafe { (self.driver.cuMemFree_v2)(p) };
                s.stats.cache -= size;
                freed += size;
            }
        }
    }

    pub(crate) fn stats(&self) -> MemoryStats {
        let mut stats = self.lock().stats;
        // Checkpoints are copied to the device, never mapped.
        stats.active_with_mapped = stats.active;
        stats.peak_with_mapped = stats.peak;
        stats
    }

    pub(crate) fn set_memory_limit(&self, bytes: usize) -> usize {
        let mut s = self.lock();
        let old = std::mem::replace(&mut s.stats.memory_limit, bytes);
        let excess = s
            .stats
            .cache
            .saturating_sub(bytes.saturating_sub(s.stats.active));
        if excess > 0 {
            self.release(&mut s, excess);
        }
        old
    }

    pub(crate) fn set_cache_limit(&self, bytes: usize) -> usize {
        let mut s = self.lock();
        let old = std::mem::replace(&mut s.stats.cache_limit, bytes);
        if s.stats.cache > bytes {
            let excess = s.stats.cache - bytes;
            self.release(&mut s, excess);
        }
        old
    }

    pub(crate) fn clear_cache(&self) {
        self.release(&mut self.lock(), usize::MAX);
    }

    pub(crate) fn reset_peak(&self) {
        let mut s = self.lock();
        s.stats.peak = s.stats.active;
    }
}

/// A managed-memory buffer of the shared device; freed into the cache on drop.
pub struct Buffer {
    ptr: sys::CUdeviceptr,
    len: usize,
    size: usize,
    device: &'static Device,
    zero: bool,
}

// SAFETY: a plain allocation handle; access is ordered by the caller (stream order on the
// GPU, synchronisation before host access).
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Buffer({:#x}, {} bytes)", self.ptr, self.len)
    }
}

impl Buffer {
    /// `len` bytes of uninitialised managed memory.
    pub fn new(device: &'static Device, len: usize) -> Result<Self> {
        Self::checkout(device, len).map(|(buffer, _)| buffer)
    }

    fn checkout(device: &'static Device, len: usize) -> Result<(Self, bool)> {
        let (ptr, size, hit, new) = device.pool.alloc(len)?;
        let buffer = Self {
            ptr,
            len,
            size,
            device,
            zero: false,
        };
        if new && size >= LARGE_PAGE {
            // Left to page faults, a kernel's first writes arrive in small pages, which later
            // cost address translation. A driver that cannot prefetch (WSL) falls back to them.
            buffer.prefetch().ok();
        }
        Ok((buffer, hit))
    }

    /// The device address.
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    /// Its length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Waits for submitted GPU work, before host access.
    pub fn settle(&self) -> Result<()> {
        self.device.settle()
    }

    /// Read initialised bytes on the host.
    ///
    /// # Safety
    /// All bytes must be initialised and GPU writes must have completed ([`Self::settle`]).
    pub unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: managed memory is host-accessible and the caller guarantees
        // initialisation and completion for the whole allocation.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Copy a contiguous range into owned host storage. Offset and count are in elements.
    ///
    /// # Safety
    /// The requested range must contain initialized values valid for `T`.
    /// Submitted writes complete first; no later writer may race this read.
    pub unsafe fn read_to_vec<T: Copy>(&self, offset: usize, count: usize) -> Result<Vec<T>> {
        let (_, bytes) = crate::cuda_bounds::readback(self.len, offset, count, size_of::<T>())
            .ok_or_else(|| CudaError::InvalidArgument("CUDA read exceeds storage".into()))?;
        let mut host = Vec::<T>::new();
        host.try_reserve_exact(count)
            .map_err(|_| CudaError::OutOfMemory { bytes, free: None })?;
        // SAFETY: the caller guarantees completed, valid T values. The reserved slots fit.
        unsafe { self.read_into(offset, &mut host.spare_capacity_mut()[..count])? };
        // SAFETY: the synchronous copy initialized exactly count reserved slots.
        unsafe { host.set_len(count) };
        Ok(host)
    }

    /// Copy a contiguous range into existing host storage, after all submitted work.
    /// The offset counts elements of `T`.
    ///
    /// # Safety
    /// The source must be initialized and free of concurrent writers. Every
    /// bit pattern must be valid for `T`, including after a partial copy.
    pub unsafe fn read_into<T: Copy>(&self, offset: usize, dst: &mut [T]) -> Result<()> {
        let (start, bytes) =
            crate::cuda_bounds::readback(self.len, offset, dst.len(), size_of::<T>())
                .ok_or_else(|| CudaError::InvalidArgument("CUDA read exceeds storage".into()))?;
        if dst.is_empty() {
            return Ok(());
        }
        let driver = self.device.driver;
        self.device.settle()?;
        self.device.bind()?;
        // SAFETY: the checked range fits the source and the exclusive destination.
        // Synchronous DtoH completes before the destination borrow ends.
        driver.check("cuMemcpyDtoH", unsafe {
            (driver.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), self.ptr + start as u64, bytes)
        })
    }

    /// Replace the entire allocation from a borrowed host slice.
    /// The copy is ordered after any previous stream use of this cached block.
    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
        if src.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "CUDA upload expected {} bytes, got {}",
                self.len,
                src.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let driver = self.device.driver;
        self.device.bind()?;
        if let Ok(word) = <[u8; 4]>::try_from(src) {
            // A scalar fits in the command: ordered on the stream, with nothing to wait for.
            // SAFETY: one exclusively borrowed 32-bit word of a live allocation.
            driver.check("cuMemsetD32Async", unsafe {
                (driver.cuMemsetD32Async)(
                    self.ptr,
                    u32::from_ne_bytes(word),
                    1,
                    self.device.stream(),
                )
            })?;
            self.device.record_submission();
            return Ok(());
        }
        // SAFETY: the source is initialized, the exclusive destination has the same
        // extent, and both borrows remain live until this stream has completed.
        driver.check("cuMemcpyHtoDAsync", unsafe {
            (driver.cuMemcpyHtoDAsync_v2)(
                self.ptr,
                src.as_ptr().cast(),
                src.len(),
                self.device.stream(),
            )
        })?;
        self.device.synchronize()
    }

    /// Wait for prior uses, including cached block reuse, and initialise the
    /// entire allocation before exposing writable bytes to the host.
    pub fn zeroed_mut(&mut self) -> Result<&mut [u8]> {
        self.device.synchronize()?;
        let ptr = self.ptr as *mut u8;
        // SAFETY: the managed allocation covers len bytes. The device stream
        // is drained and the mutable borrow excludes any new use.
        unsafe { ptr.write_bytes(0, self.len) };
        // SAFETY: every byte is now initialised and exclusively borrowed.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.len) })
    }

    /// Asks the driver to move the pages to the GPU ahead of kernels (a hint; ordered on the
    /// stream).
    pub fn prefetch(&self) -> Result<()> {
        let driver = self.device.driver;
        let location = sys::CUmemLocation {
            kind: sys::CU_MEM_LOCATION_TYPE_DEVICE,
            id: self.device.ordinal(),
        };
        self.device.bind()?;
        // SAFETY: a live managed allocation of `len` bytes and the device's stream.
        driver.check("cuMemPrefetchAsync", unsafe {
            (driver.cuMemPrefetchAsync_v2)(self.ptr, self.len, location, 0, self.device.stream())
        })
    }
}

/// Array storage that discards proof of a scalar zero before any mutable access.
pub struct ArrayBuffer(Buffer);

impl From<Buffer> for ArrayBuffer {
    fn from(buffer: Buffer) -> Self {
        Self(buffer)
    }
}

impl ArrayBuffer {
    /// Check out a private positive FP32 zero, initializing it on a cache miss.
    pub fn zero_f32(device: &'static Device) -> Result<Self> {
        let (mut buffer, hit) = Buffer::checkout(device, 4)?;
        if !hit {
            buffer.copy_from_host(&[0; 4])?;
        }
        buffer.zero = true;
        Ok(Self(buffer))
    }
}

impl AsRef<Buffer> for ArrayBuffer {
    fn as_ref(&self) -> &Buffer {
        &self.0
    }
}

impl AsMut<Buffer> for ArrayBuffer {
    fn as_mut(&mut self) -> &mut Buffer {
        self.0.zero = false;
        &mut self.0
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.device.pool.free(self.ptr, self.size, self.zero);
    }
}

impl Device {
    /// The allocator's use and limits.
    pub fn memory(&self) -> MemoryStats {
        self.pool.stats()
    }

    /// Bytes of the GPU's memory that no process uses.
    pub fn free_memory(&self) -> Result<usize> {
        self.bind()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: two out-parameters, with the context current.
        self.driver.check("cuMemGetInfo", unsafe {
            (self.driver.cuMemGetInfo_v2)(&mut free, &mut total)
        })?;
        Ok(free)
    }

    /// Sets the memory limit and returns the previous one (MLX's `set_memory_limit`).
    pub fn set_memory_limit(&self, bytes: usize) -> usize {
        self.pool.set_memory_limit(bytes)
    }

    /// Sets the cache limit, trimming the cache, and returns the previous one.
    pub fn set_cache_limit(&self, bytes: usize) -> usize {
        self.pool.set_cache_limit(bytes)
    }

    /// Frees every cached block.
    pub fn clear_cache(&self) {
        self.pool.clear_cache();
    }

    /// Resets the peak to the current use.
    pub fn reset_peak(&self) {
        self.pool.reset_peak();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_checkout() {
        let d = match Device::shared() {
            Ok(d) => d,
            Err(e) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() == Ok("1") => panic!("{e}"),
            Err(_) => return,
        };
        let pool = &d.pool;
        d.clear_cache();
        let initial = d.memory().active;
        let zero = || ArrayBuffer::zero_f32(d).unwrap();
        let x = zero();
        let ptr = x.as_ref().device_ptr();
        assert_ne!(ptr, zero().as_ref().device_ptr());
        drop(x);
        assert_eq!(pool.lock().zero, Some(ptr));
        let mut y = zero();
        assert_eq!(y.as_ref().device_ptr(), ptr);
        assert!(pool.lock().zero.is_none());
        y.as_mut().copy_from_host(&[1; 4]).unwrap();
        drop(y);
        assert!(pool.lock().zero.is_none());
        drop(zero());
        let (ordinary, hit) = Buffer::checkout(d, 8).unwrap();
        assert!(hit);
        assert_eq!(ordinary.device_ptr(), ptr);
        assert!(pool.lock().zero.is_none());
        drop(ordinary);
        assert!(pool.lock().zero.is_none());
        drop(zero());
        d.clear_cache();
        assert!(pool.lock().zero.is_none());
        let old = d.set_cache_limit(0);
        drop(zero());
        d.set_cache_limit(old);
        assert!(pool.lock().zero.is_none());
        assert_eq!(d.memory().active, initial);
    }
}
