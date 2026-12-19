//! Linux CUDA deployment and safety checks for the signed evidence collector.
use std::{env, error::Error, fs, path::Path, process::Command};

use nuvec::{Array, BackendStatus, Device, DeviceReport, memory, with_stream};

type Check = Result<(), Box<dyn Error>>;

fn projection(device: Device) -> Check {
    with_stream(device, || -> Check {
        let w = Array::from_slice(&[2_f32, 1.], [2, 1]).check()?;
        let bias = Array::from([1_f32]).check()?;
        for v in [1_f32, 4.] {
            let x = Array::from_slice(&[v, 2., 3., v], [2, 2]);
            let rows = (x.matmul(&w) + &bias).sum(1);
            if device != Device::cpu() {
                nuvec::schedule(std::slice::from_ref(&rows)).eval_qualified_cuda()?;
            }
            if rows.device() != device || rows.to_vec::<f32>()? != [2. * v + 3., v + 7.] {
                return Err("wrong projection device or readback".into());
            }
        }
        Ok(())
    })
}

fn refused(expected: BackendStatus) -> Check {
    let status = DeviceReport::cuda().status;
    eprintln!("CUDA probe {status:?}");
    if status != expected || Device::cuda(0).is_ok() || memory::cuda_device_info().is_ok() {
        return Err("unexpected CUDA refusal".into());
    }
    projection(Device::cpu())
}

fn no_driver() -> Check {
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use nuvec_gpu::cuda::{CudaError, Device as Runtime};
        if !matches!(
            Runtime::shared(),
            Err(CudaError::Driver {
                call: "load CUDA driver",
                ..
            })
        ) {
            return Err("expected driver library load failure".into());
        }
    }
    refused(BackendStatus::DriverError)
}

fn check_gpu(
    model: &str,
    driver: &str,
    observed: &str,
    capability: (u32, u32),
    release: Option<&str>,
) -> Check {
    let expected = match model {
        "A40" => ("NVIDIA A40", (8, 6)),
        "L4" => ("NVIDIA L4", (8, 9)),
        _ => return Err("unknown CUDA model".into()),
    };
    if (observed, capability) != expected || release != Some(driver) {
        return Err("CUDA model, capability or driver release mismatch".into());
    }
    Ok(())
}

fn verify_host(model: &str, driver: &str) -> Check {
    let info = memory::cuda_device_info()?;
    eprintln!("CUDA probe {info:?}");
    check_gpu(
        model,
        driver,
        &info.name,
        info.compute_capability,
        info.driver_release.as_deref(),
    )?;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    {
        use sha2::{Digest, Sha256};
        let device = nuvec_gpu::cuda::Device::shared().map_err(|e| e.to_string())?;
        let digest = Sha256::digest(device.uuid()?);
        use std::fmt::Write;
        let mut hex = String::with_capacity(64);
        for byte in digest {
            write!(hex, "{byte:02x}").unwrap();
        }
        eprintln!("nuvec gpu {hex}");
    }
    Ok(())
}

// Small integers keep the dot products exact across CPU and CUDA. Distinct
// caller inputs expose accidental buffer sharing even when shapes coincide.
fn workload(device: Device, caller: usize, count: usize) -> Check {
    with_stream(device, || -> Check {
        let weights = std::array::from_fn::<_, { 64 * 16 }, _>(|i| (i % 16 + 1) as f32);
        let weights = Array::from_slice(&weights, [64, 16]).check()?;
        let mut input = vec![0_f32; 256 * 64];
        for request in 0..count {
            let rows = if request % 2 == 0 { 1 } else { 256 };
            let base = (1 + caller * 7 + request % 7) as f32;
            for (row, chunk) in input
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .take(rows)
                .enumerate()
            {
                chunk.fill(base + row as f32);
            }
            let x = Array::from_slice(&input[..rows * 64], [rows, 64]).check()?;
            let result = x.matmul(&weights);
            let actual = result.to_vec::<f32>()?;
            if result.device() != device
                || result.shape() != [rows as i32, 16]
                || actual.len() != rows * 16
                || !actual
                    .iter()
                    .enumerate()
                    .all(|(i, &y)| y == (base + (i / 16) as f32) * 64. * (i % 16 + 1) as f32)
            {
                return Err("wrong concurrent projection".into());
            }
        }
        Ok(())
    })
}

const PER_CALLER: usize = 500;

fn concurrent(device: Device) -> Check {
    let ready = std::sync::Barrier::new(2);
    let joined = std::thread::scope(|scope| {
        let start = &ready;
        let callers = [0, 1].map(|id| {
            scope.spawn(move || {
                start.wait();
                workload(device, id, PER_CALLER).map_err(|e| e.to_string())
            })
        });
        callers.map(|thread| thread.join())
    });
    for result in joined {
        result.map_err(|_| "CUDA caller panicked")??;
    }
    Ok(())
}

fn safety(device: Device) -> Check {
    let cpu = with_stream(Device::cpu(), || Array::from([1_f32; 4]));
    with_stream(device, || -> Check {
        let stats = || memory::cuda_stats().ok_or("missing CUDA counters");
        workload(device, 0, 2)?;
        let before = stats()?;
        {
            let x = Array::from([1_f32; 4]).check()?;
            if Device::cuda(1).is_ok()
                || (&x + &cpu).eval().is_ok()
                || Array::from_slice(&[1_f32; 2], [3]).check().is_ok()
            {
                return Err("invalid CUDA work accepted".into());
            }
            #[cfg(all(feature = "cuda", target_os = "linux"))]
            {
                let runtime = nuvec_gpu::cuda::Device::shared().map_err(|e| e.to_string())?;
                let old = runtime.set_memory_limit(stats()?.active_bytes);
                let refused = (&x + &x).eval();
                runtime.set_memory_limit(old);
                if !refused.is_err_and(|e| e.is_oom()) {
                    return Err("expected bounded allocation refusal".into());
                }
            }
        }
        let after = stats()?;
        if after.kernel_launches != before.kernel_launches
            || after.active_bytes != before.active_bytes
        {
            return Err("rejected work launched or retained memory".into());
        }
        projection(device)?;
        let recovered = stats()?;
        concurrent(device)?;
        let end = stats()?;
        if end.active_bytes != before.active_bytes
            || end.kernel_launches < recovered.kernel_launches + 1000
        {
            return Err("stress retained memory or skipped launches".into());
        }
        eprintln!("CUDA counters {end:?}");
        eprintln!(
            "nuvec stress {} {} {}",
            2 * PER_CALLER,
            end.active_bytes.abs_diff(before.active_bytes),
            after.kernel_launches - before.kernel_launches
        );
        Ok(())
    })
}

fn check_tools(path: &std::ffi::OsStr) -> Check {
    for dir in env::split_paths(path).chain([Path::new("/usr/local/cuda/bin").into()]) {
        for tool in ["nvcc", "ptxas", "tileiras", "compute-sanitizer"] {
            let file = dir.join(tool);
            if file.try_exists()? {
                return Err(format!("unexpected toolkit tool {}", file.display()).into());
            }
        }
    }
    Ok(())
}

fn replay(cell: &str) -> Check {
    check_tools(&env::var_os("PATH").ok_or("missing PATH")?)?;
    let cache = env::var_os("CUDA_CACHE_PATH").ok_or("missing private cache")?;
    if fs::read_dir(&cache)?.next().is_some() {
        return Err("cold cache is not empty".into());
    }
    for phase in ["cold", "warm", "hidden"] {
        eprintln!("CUDA phase {phase}");
        let mut child = Command::new(env::current_exe()?);
        child.args([phase, cell]);
        if phase == "hidden" {
            child.env("CUDA_VISIBLE_DEVICES", "");
        }
        if !child.status()?.success() {
            return Err(format!("{phase} probe failed").into());
        }
        if phase == "cold" && fs::read_dir(&cache)?.next().transpose()?.is_none() {
            return Err("no JIT cache output".into());
        }
    }
    Ok(())
}

// Keep the workload and timing boundaries aligned with scripts/cuda_peer.py.
fn benchmark(device: Device) -> Check {
    use std::time::Instant;
    const M: usize = 257;
    const K: usize = 129;
    const N: usize = 65;
    let data = |len: usize, salt: usize| {
        (0..len)
            .map(|i| ((i * 37 + salt) % 17) as f32 - 8.)
            .collect::<Vec<_>>()
    };
    let (mut x, w, bias) = (data(M * K, 1), data(K * N, 7), data(N, 13));
    // Integer inputs keep every intermediate exact in f32.
    let sums: Vec<f32> = w
        .as_chunks::<N>()
        .0
        .iter()
        .map(|r| r.iter().sum())
        .collect();
    let expected: Vec<f32> = x
        .as_chunks::<K>()
        .0
        .iter()
        .map(|r| r.iter().zip(&sums).map(|(a, b)| a * b).sum())
        .collect();
    let offset: f32 = bias.iter().sum();
    with_stream(device, || -> Check {
        let place = |x: &[f32]| {
            (
                Array::from_slice(x, [M, K]),
                Array::from_slice(&w, [K, N]),
                Array::from_slice(&bias, [N]),
            )
        };
        let mut inclusive = [0_u128; 36];
        let mut readback = [0_u128; 36];
        let mut resident = [0_u128; 36];
        for i in 0..36 {
            let start = Instant::now();
            let (a, b, c) = place(&x);
            let y = (a.matmul(&b) + &c).sum(1);
            y.eval()?;
            let ready = start.elapsed().as_nanos();
            let result = y.to_vec::<f32>()?;
            inclusive[i] = start.elapsed().as_nanos();
            readback[i] = inclusive[i] - ready;
            let sign = if i % 2 == 0 { 1. } else { -1. };
            if y.device() != device
                || result.len() != M
                || result
                    .iter()
                    .zip(&expected)
                    .any(|(&v, &dot)| v != offset + sign * dot)
            {
                return Err("inclusive benchmark mismatch".into());
            }
            x.iter_mut().for_each(|v| *v = -*v);
        }
        let peak = memory::cuda_stats().map_or(0, |s| s.peak_bytes);
        let (a, b, c) = place(&x);
        for duration in &mut resident {
            let start = Instant::now();
            let y = (a.matmul(&b) + &c).sum(1);
            y.eval()?;
            *duration = start.elapsed().as_nanos();
            let actual = y.to_vec::<f32>()?;
            if y.device() != device
                || actual.len() != M
                || actual
                    .iter()
                    .zip(&expected)
                    .any(|(&v, &dot)| v != offset + dot)
            {
                return Err("resident benchmark mismatch".into());
            }
        }
        println!(
            r#"{{"inclusive":{inclusive:?},"resident":{resident:?},"readback":{readback:?},"peak_bytes":{peak}}}"#
        );
        Ok(())
    })
}

fn run(mode: &str, cell: &str) -> Check {
    if !cfg!(all(
        feature = "cuda",
        target_os = "linux",
        target_arch = "x86_64"
    )) {
        return Err("requires Linux x86-64 with feature cuda".into());
    }
    // Only matrix identifiers are interpolated into the JSON result.
    if !cell
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || b"./-".contains(&c))
    {
        return Err("invalid cell".into());
    }
    let parts: Vec<_> = cell.split('/').collect();
    let tests = match (mode, parts.as_slice()) {
        ("--cell", [_, "cpu", "none", "no-driver"]) => {
            no_driver()?;
            r#"["driver-error","cpu-recovery"]"#
        }
        ("--cell", [_, _, _, "driver-only"]) => {
            replay(cell)?;
            r#"["cold-jit","warm-jit","readback","second-graph","hidden-device","missing-tools"]"#
        }
        ("cold" | "warm", [_, model, driver, "driver-only"]) => {
            verify_host(model, driver)?;
            return projection(Device::cuda(0)?);
        }
        ("--bench", [_, model, driver, "full"]) => {
            verify_host(model, driver)?;
            return benchmark(Device::cuda(0)?);
        }
        ("--kernels" | "--stress", [_, model, driver, "full"]) => {
            verify_host(model, driver)?;
            let device = Device::cuda(0)?;
            projection(device)?;
            if mode == "--stress" {
                safety(device)?;
            } else {
                workload(device, 0, 2)?;
            }
            eprintln!("nuvec {mode} complete");
            return Ok(());
        }
        ("hidden", [_, _, _, "full"]) => {
            refused(BackendStatus::NoDevice)?;
            eprintln!("nuvec hidden complete");
            return Ok(());
        }
        ("hidden", [_, _, _, "driver-only"]) => return refused(BackendStatus::NoDevice),
        _ => return Err("unsupported CUDA role or arguments".into()),
    };
    println!(
        r#"{{"cell":"{cell}","tests":{tests},"status":"pass","skipped":[],"errors":0,"warnings":0}}"#
    );
    Ok(())
}

fn main() -> Check {
    let args: Vec<_> = env::args().skip(1).collect();
    let [mode, cell] = args.as_slice() else {
        return Err("expected --cell CELL".into());
    };
    run(mode, cell)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_identity() {
        for (model, name, cc) in [("A40", "NVIDIA A40", (8, 6)), ("L4", "NVIDIA L4", (8, 9))] {
            let check = |n, cap, release| check_gpu(model, "595.112.07", n, cap, release);
            let release = Some("595.112.07");
            check(name, cc, release).unwrap();
            assert!(check("NVIDIA L40", cc, release).is_err());
            assert!(check(name, (8, 0), release).is_err());
            for wrong in [None, Some("13020"), Some("595.112.08")] {
                assert!(check(name, cc, wrong).is_err());
            }
        }
    }

    #[test]
    fn cpu_recovery() {
        projection(Device::cpu()).unwrap();
        if DeviceReport::cuda().status == BackendStatus::NotBuilt {
            assert!(no_driver().is_err());
            assert!(refused(BackendStatus::NoDevice).is_err());
        }
    }

    #[test]
    fn benchmark_cpu_oracle() {
        benchmark(Device::cpu()).unwrap();
    }

    #[test]
    fn concurrent_cpu_oracle() {
        concurrent(Device::cpu()).unwrap();
    }

    #[test]
    fn full_result_requires_collector() {
        assert!(run("--cell", "13.2/A40/595.112.07/full").is_err());
    }
}
