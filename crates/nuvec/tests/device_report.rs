//! Isolated process so other tests cannot perturb allocator counters.

use nuvec::{BackendStatus, Device, default_stream, device_report, memory, with_stream};

#[test]
fn diagnostics_do_not_allocate_tensors() {
    let cuda = nuvec::DeviceReport::cuda();
    if let Some(action) = cuda.action() {
        let before = default_stream();
        let err = Device::from_backend("cuda").unwrap_err().to_string();
        assert!(err.contains(action) && err.contains(cuda.status.code()));
        assert_eq!(default_stream(), before);
    }
    validate_shared_graph(Device::from_backend("cpu").unwrap());
    if nuvec::DeviceReport::metal().is_ready() {
        validate_shared_graph(Device::gpu(0));
    }
    if !nuvec::DeviceReport::metal().compiled() {
        let err = Device::from_backend("metal").unwrap_err().to_string();
        assert!(err.contains("not_built"), "{err}");
        if cfg!(target_os = "macos") {
            assert!(err.contains("'metal'"), "{err}");
        }
    }
    let initial = default_stream();
    if cuda.is_ready() || std::env::var("NUVEC_REQUIRE_CUDA").as_deref() == Ok("1") {
        let device = Device::from_backend("cuda").expect("CUDA required for workload checks");
        assert_eq!(device.backend(), "cuda");
        check_workloads(device).unwrap();
        assert_eq!(default_stream(), initial);
    }
    let before = memory::stats();
    with_stream(Device::cpu(), || {
        for _ in 0..32 {
            let [cpu, metal, cuda] = device_report();
            assert!(cpu.selected && cpu.compiled());
            assert_eq!(cpu.status, BackendStatus::Ready);
            assert!(!metal.selected && !cuda.selected);
            assert_eq!(
                metal.compiled(),
                cfg!(all(feature = "metal", target_os = "macos", not(miri)))
            );
        }
    });
    if std::env::var("NUVEC_NAX").as_deref() == Ok("off") {
        assert!(!nuvec::metal::nax().is_active());
    }
    assert_eq!(default_stream(), initial);
    assert_eq!(memory::stats(), before);
}

fn validate_shared_graph(device: Device) {
    check_workloads(device).unwrap();
    with_stream(device, || {
        let x = nuvec::Array::from([1.0_f32, 2.]);
        let y = &x + &x;
        let z = &y * &y;
        let graph = nuvec::schedule(&[y.clone(), z.clone()]);
        let before = memory::stats();
        let dispatches = nuvec::__gpu_dispatches();
        for _ in 0..32 {
            graph.validate().unwrap();
        }
        assert_eq!(memory::stats(), before);
        assert_eq!(nuvec::__gpu_dispatches(), dispatches);
        assert!(!y.is_evaluated() && !z.is_evaluated());
        let bad = x.i(9);
        let err = nuvec::schedule(std::slice::from_ref(&bad))
            .validate()
            .unwrap_err();
        assert_eq!(err, bad.check().unwrap_err());
        graph.eval().unwrap();
        assert_eq!(z.to_vec::<f32>().unwrap(), [4., 16.]);
    });
}

fn attention(width: usize, keys: usize) -> nuvec::Array {
    use nuvec::{Array, fast};
    let q = Array::from_slice(&vec![0.0f32; 2 * width], [1, 1, 2, width]);
    let k = Array::from_slice(&vec![0.0f32; keys * width], [1, 1, keys, width]);
    let v = Array::from_slice(&vec![1.0f32; keys * width], [1, 1, keys, width]);
    fast::scaled_dot_product_attention(&q, &k, &v, 1.0, &fast::AttentionOptions::causal())
}

fn check_workloads(device: Device) -> nuvec::Result<()> {
    use nuvec::{Array, Quantized, grad, schedule};
    with_stream(device, || {
        let x = Array::from_slice(&[1.0f32; 128], [2, 64]);
        let w = Array::from_slice(&[1.0f32; 512], [64, 8]);
        let product = x.matmul(&w);
        let invalid = &product + Array::from([0.0f32; 7]);
        assert!(schedule(&[invalid]).validate().is_err());
        assert!(!product.is_evaluated());
        let y = &product + Array::from([0.0f32; 8]);
        let graph = schedule(std::slice::from_ref(&y));
        graph.validate()?;
        assert_eq!(y.device(), device);
        assert_eq!(y.to_vec::<f32>()?, [64.; 16]);

        let packed = |rows| {
            Quantized::affine(
                Array::from_slice(&[0x1111_1111u32; 64], [8, 8]),
                Array::from_slice(&vec![1.0f32; rows], [rows, 1]),
                Array::from_slice(&[0.0f32; 8], [8, 1]),
                64,
                4,
            )
        };
        let row = Array::from_slice(&[1.0f32; 64], [1, 64]);
        assert!(
            schedule(&[row.quantized_matmul(&packed(7), true)])
                .validate()
                .is_err()
        );
        let quantized = row.quantized_matmul(&packed(8), true);
        assert_eq!(quantized.device(), device);
        assert_eq!(quantized.to_vec::<f32>()?, [64.; 8]);

        for width in [63, 64, 128, 256] {
            for keys in [1, 2, 3] {
                let output = attention(width, keys);
                let graph = schedule(std::slice::from_ref(&output));
                let before = nuvec::__gpu_dispatches();
                graph.validate()?;
                assert_eq!(nuvec::__gpu_dispatches(), before);
                assert!(!output.is_evaluated());
                assert_eq!(output.device(), device);
                if keys == 2 {
                    assert_eq!(output.to_vec::<f32>()?, vec![1.; 2 * width]);
                }
            }
        }
        let x = Array::from([1.0f32, 2., 3.]);
        assert!(grad(|a: &Array| Ok(a * a))(&x).is_err());
        let g = grad(|a: &Array| Ok((a * a).sum(..)))(&x)?;
        assert_eq!(g.device(), device);
        assert_eq!(g.to_vec::<f32>()?, [2., 4., 6.]);
        eprintln!("{device} verified dense, packed, causal attention and gradient cases");
        Ok(())
    })
}
