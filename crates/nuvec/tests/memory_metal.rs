//! `nuvec::memory` and `nuvec::metal`: MLX's quantities on the GPU, zeros without one.

use std::sync::{Mutex, MutexGuard, PoisonError};

use nuvec::{DType, Device, Stream, memory, metal, ops, with_stream};

/// The limits are process-wide: the tests take turns.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn memory_functions_track_the_allocator() {
    let _serial = serial();
    // Physical memory is known with or without a GPU, and agrees with the device's.
    assert!(memory::physical_memory() > 0);
    if let Some(info) = metal::device_info() {
        assert_eq!(memory::physical_memory(), info.physical_memory);
    }
    if !metal::is_available() {
        if memory::available_memory().is_none() {
            // No GPU: every figure is zero and limits change nothing (MLX's CPU build).
            assert_eq!(memory::stats(), memory::MemoryStats::default());
            assert_eq!(memory::set_memory_limit(1 << 20), 0);
        }
        assert_eq!(memory::set_wired_limit(1 << 20), Ok(0));
        assert!(metal::device_info().is_none());
        assert!(!metal::nax().is_active());
        return;
    }
    let info = metal::device_info().unwrap();
    assert!(!info.name.is_empty() && info.recommended_working_set > 0);
    let before = memory::active_memory();
    with_stream(Stream::default_for(Device::gpu(0)), || {
        let x = ops::zeros([64 << 20], DType::U8);
        x.eval().unwrap();
        assert!(memory::active_memory() >= before + (64 << 20));
        assert!(memory::peak_memory() >= memory::active_memory());
        assert_eq!(memory::active_memory(), memory::stats().active_with_mapped);
        drop(x);
    });
    // The buffer went to the cache; clearing it empties the cache.
    assert!(memory::cache_memory() >= 64 << 20);
    memory::clear_cache();
    assert_eq!(memory::cache_memory(), 0);
    memory::reset_peak_memory();
    assert_eq!(memory::peak_memory(), memory::active_memory());
    // Each setter returns the previous limit.
    let limit = memory::stats().memory_limit;
    assert_eq!(memory::set_memory_limit(limit / 2), limit);
    assert_eq!(memory::set_memory_limit(limit), limit / 2);
    let cache = memory::set_cache_limit(1 << 20);
    assert_eq!(memory::set_cache_limit(cache), 1 << 20);
    // Above the recommended working set, the wired limit is refused.
    let e = memory::set_wired_limit(info.recommended_working_set as usize + 1).unwrap_err();
    assert!(matches!(e, nuvec::Error::InvalidArgument(_)), "{e}");
}

#[test]
fn an_allocation_over_the_limit_is_out_of_memory() {
    let _serial = serial();
    if !metal::is_available() {
        return;
    }
    with_stream(Stream::default_for(Device::gpu(0)), reject_allocation);
    let initial = memory::stats().memory_limit;
    let unwind = std::panic::catch_unwind(|| {
        let _restore = RestoreLimit(memory::set_memory_limit(1));
        panic!("interrupted request");
    });
    assert!(unwind.is_err());
    assert_eq!(memory::stats().memory_limit, initial);
}

#[test]
fn work_after_clear_cache_reuses_its_own_intermediates() {
    let _serial = serial();
    if !metal::is_available() {
        return;
    }
    with_stream(Stream::default_for(Device::gpu(0)), || {
        // 1,200 dependent casts, each a new output (no input can be donated to it).
        let chain = || {
            let mut x = ops::ones([1024], DType::F32);
            for _ in 0..600 {
                x = x.astype(DType::F16).astype(DType::F32);
            }
            x
        };
        // Work still on the GPU, as the previous step is while a decode step is encoded.
        let busy = || {
            let a = ops::ones([2048, 2048], DType::F32);
            let b = a.matmul(&a).matmul(&a).matmul(&a);
            nuvec::async_eval(std::slice::from_ref(&b)).unwrap();
            b
        };
        let b = busy();
        chain().eval().unwrap();
        b.eval().unwrap();
        memory::clear_cache();
        let b = busy();
        let before = memory::stats().system_allocations;
        chain().eval().unwrap();
        let made = memory::stats().system_allocations - before;
        // Command buffers that make new buffers commit every 50 dispatches (as MLX's every
        // 50 ops), so later ones reuse their intermediates: about 110 new buffers, against
        // 265 in 256-dispatch command buffers.
        assert!(made < 180, "{made} new buffers for 1,200 casts");
        b.eval().unwrap();
    });
}

#[test]
fn a_large_creation_allocates_when_it_is_evaluated() {
    let _serial = serial();
    if !metal::is_available() {
        return;
    }
    with_stream(Stream::default_for(Device::gpu(0)), || {
        for make in [
            (|| ops::zeros([1 << 26], DType::F32)) as fn() -> nuvec::Array,
            || ops::ones([1 << 26], DType::F32),
            || ops::full([1 << 26], 1.5),
        ] {
            drop(make()); // the 0-d value's first buffer
            memory::reset_peak_memory();
            let before = memory::active_memory();
            let a = make();
            // As MLX's `Full`: only the converted 0-d value (one 256-byte block) exists
            // until the array is evaluated.
            assert!(
                memory::active_memory() <= before + 256,
                "allocated at creation"
            );
            a.eval().unwrap();
            assert!(memory::active_memory() >= before + (256 << 20));
            drop(a);
            // A creation dropped unevaluated never allocates.
            memory::reset_peak_memory();
            let peak = memory::peak_memory();
            drop(make());
            assert!(memory::peak_memory() <= peak + 256);
        }
    });
}

struct RestoreLimit(usize);

impl Drop for RestoreLimit {
    fn drop(&mut self) {
        memory::set_memory_limit(self.0);
    }
}

fn reject_allocation() {
    // Construct the graph first so the limit applies to execution.
    let output = ops::zeros([1 << 20], DType::F32);
    let restore = RestoreLimit(memory::set_memory_limit(memory::active_memory()));
    assert!(output.eval().unwrap_err().is_oom());
    drop(restore);
    assert!(output.eval().unwrap_err().is_oom());
}

fn repeated_requests(device: Device) -> nuvec::Result<()> {
    use nuvec::Array;
    use nuvec::compile::{FlatProgram, Options};

    let _serial = serial();
    with_stream(Stream::default_for(device), || {
        let cube = |xs: &[Array]| {
            let x = &xs[0];
            Ok((vec![x.multiply(x).multiply(x).sum(..)], ()))
        };
        let program = FlatProgram::new(Options::default().cache_capacity(2), cube);
        let mut baseline = None;
        for step in 1..=10_100 {
            let cycle = step - 100;
            let rows = [1, 8, 32, 3][(step - 1) as usize % 4];
            let value = (step % 17) as f32 * 0.125 - 1.;
            let expected = value * value * value * (rows * 64) as f32;
            {
                let input = [Array::from_slice(&vec![value; rows * 64], [rows, 64])];
                let compiled = program.call(&input)?.0.remove(0);
                let eager = cube(&input)?.0.remove(0);
                if step % 100 == 0 {
                    // Two callers consume the same lazy result, then release both handles.
                    std::thread::scope(|scope| {
                        let other = scope.spawn(|| compiled.item::<f32>());
                        assert_eq!(compiled.item::<f32>()?, expected, "cycle {cycle}");
                        assert_eq!(other.join().unwrap()?, expected, "cycle {cycle}");
                        Ok::<_, nuvec::Error>(())
                    })?;
                } else if step % 4 == 0 {
                    // Release an output while the same submission still has a reader.
                    let unused = -&compiled;
                    nuvec::async_eval(&(&unused, &compiled))?;
                    drop(unused);
                }
                nuvec::eval(&(&compiled, &eager))?;
                assert_eq!(compiled.item::<f32>()?, expected, "cycle {cycle}");
                assert_eq!(eager.item::<f32>()?, expected, "cycle {cycle}");
            }
            let cache = program.cache_info();
            assert!(cache.currsize <= 2);
            if step % 100 != 0 {
                continue;
            }
            assert_eq!(cache.currsize, 2);
            assert_eq!(cache.misses, step as u64);
            assert_eq!(cache.evictions, cache.misses - 2);

            if device == Device::gpu(0) && cycle > 0 && cycle % 1000 == 0 {
                let values = std::array::from_fn::<_, 64, _>(|i| i as f32 + value);
                let view = Array::from_slice(&values, [8, 8]).t();
                view.eval()?;
                assert!(memory::active_memory() > baseline.unwrap());
                let limit = memory::stats().memory_limit;
                reject_allocation();
                assert_eq!(memory::stats().memory_limit, limit);
                let transposed = std::array::from_fn::<_, 64, _>(|i| values[i % 8 * 8 + i / 8]);
                assert_eq!((-&view).to_vec::<f32>()?, transposed.map(|x| -x));
                assert_eq!(view.to_vec::<f32>()?, transposed);
            }
            let stats = memory::stats();
            let warm = *baseline.get_or_insert(stats.active_with_mapped);
            assert_eq!(stats.active_with_mapped, warm, "{device:?}, cycle {cycle}");
            eprintln!(
                "{device:?} cycle={cycle} active={} mapped={} cache={} peak={} traces={} misses={}",
                stats.active,
                stats.mapped,
                stats.cache,
                stats.peak_with_mapped,
                cache.currsize,
                cache.misses
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "10,000 requests, run in isolation with --exact"]
fn repeated_cpu_requests() -> nuvec::Result<()> {
    repeated_requests(Device::cpu())
}

#[test]
#[ignore = "10,000 requests and process-wide Metal limits, run in isolation with --exact"]
fn repeated_metal_requests() -> nuvec::Result<()> {
    assert!(metal::is_available());
    repeated_requests(Device::gpu(0))
}
