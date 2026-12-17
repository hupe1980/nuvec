//! Isolated process so other tests cannot perturb allocator counters.

use nuvec::{BackendStatus, Device, default_stream, device_report, memory, with_stream};

#[test]
fn diagnostics_do_not_allocate_tensors() {
    validate_shared_graph(Device::cpu());
    if nuvec::DeviceReport::metal().is_ready() {
        validate_shared_graph(Device::gpu(0));
    }
    let initial = default_stream();
    let before = memory::stats();
    with_stream(Device::cpu(), || {
        for _ in 0..32 {
            let [cpu, metal, cuda] = device_report();
            assert!(cpu.selected && cpu.array_support());
            assert_eq!(cpu.status, BackendStatus::Ready);
            assert!(!metal.selected && !cuda.selected);
            assert_eq!(metal.compiled(), cfg!(all(target_os = "macos", not(miri))));
        }
    });
    if std::env::var("NUVEC_NAX").as_deref() == Ok("off") {
        assert!(!nuvec::metal::nax().is_active());
    }
    assert_eq!(default_stream(), initial);
    assert_eq!(memory::stats(), before);
}

fn validate_shared_graph(device: Device) {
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
