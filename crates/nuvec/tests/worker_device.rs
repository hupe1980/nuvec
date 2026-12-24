//! Selection probes must never change a worker's stream.
use nuvec::{Device, Stream, default_stream, device_report, memory, with_stream};

#[test]
fn resolve_worker() {
    with_stream(Stream::default_for(Device::cpu()), || {
        let before = default_stream();
        for name in ["", "gpu", "cuda:1", "CUDA", "other"] {
            assert!(Device::from_backend(name).is_err());
            assert_eq!(default_stream(), before);
        }
        for report in device_report() {
            let result = Device::from_backend(report.backend);
            assert_eq!(result.is_ok(), report.is_ready());
            if let Ok(device) = result {
                assert_eq!(device.backend(), report.backend);
                with_stream(Stream::default_for(device), || {
                    assert_eq!(default_stream().device, device);
                    assert_eq!(Device::from_backend("cpu").unwrap(), Device::cpu());
                    assert_eq!(default_stream().device, device);
                });
            }
            assert_eq!(default_stream(), before);
        }
    });
}

#[test]
fn cuda_probe() {
    let before = default_stream();
    let result = memory::cuda_device_info();
    assert_eq!(default_stream(), before);
    assert_eq!(result.is_ok(), nuvec::DeviceReport::cuda().is_ready());
    if std::env::var("CUDA_VISIBLE_DEVICES").as_deref() == Ok("") {
        assert!(result.is_err(), "hidden GPU was selectable");
    }
    if let Ok(info) = result {
        eprintln!("CUDA worker {info:?}");
        assert!(!info.name.is_empty());
        assert!(info.compute_capability.0 >= 8);
        assert!(info.total_bytes > 0 && info.driver_version > 0);
        with_stream(Stream::default_for(Device::cuda(0).unwrap()), || {
            let stats = memory::cuda_stats();
            assert_eq!(memory::cuda_device_info().unwrap().uuid, info.uuid);
            assert_eq!(memory::active_memory(), stats.unwrap().active_bytes);
            assert!(memory::available_memory().unwrap() as u64 <= info.total_bytes);
            assert_eq!(stats, memory::cuda_stats());
        });
    } else if cfg!(all(target_os = "linux", feature = "cuda")) {
        // On macOS the required GPU is Metal.
        assert_ne!(std::env::var("NUVEC_REQUIRE_GPU").as_deref(), Ok("1"));
    } else {
        assert!(Device::cuda(0).is_err());
    }
}
