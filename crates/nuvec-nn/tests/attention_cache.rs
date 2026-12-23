//! Incremental attention against fresh causal prefixes.
use nuvec::{Array, Device, Result, fast, with_stream};
use nuvec_nn::AttentionCache;

fn check(device: Device) -> Result<()> {
    with_stream(device, || {
        let input = |heads: usize, seed: usize| {
            let data: Vec<_> = (0..2 * heads * 7 * 64)
                .map(|i| ((i * seed % 41) as f32 - 20.) / 32.)
                .collect();
            Array::from_slice(&data, [2, heads, 7, 64])
        };
        let (q, k, v) = (input(4, 3), input(2, 7), input(2, 13));
        let mut cache = AttentionCache::new(7)?;
        for traditional in [false, true] {
            cache.clear();
            let rotate = |a: &Array, pos: i32| {
                fast::rope(
                    a,
                    64,
                    traditional,
                    Some(10000.),
                    1.,
                    &Array::from(pos),
                    None,
                )
            };
            for end in [2, 3, 4, 5, 6, 7] {
                let start = cache.len();
                let chunk = |a: &Array| a.i((.., .., start..end));
                let prefix = |a: &Array| a.i((.., .., ..end));
                let y = cache.attend(
                    &rotate(&chunk(&q), start),
                    &rotate(&chunk(&k), start),
                    &chunk(&v),
                )?;
                assert_eq!(y.device(), device);
                assert!(y.is_evaluated());
                let expected = fast::scaled_dot_product_attention(
                    &rotate(&prefix(&q), 0),
                    &rotate(&prefix(&k), 0),
                    &prefix(&v),
                    0.125,
                    &fast::AttentionOptions::causal(),
                )
                .i((.., .., start..));
                let values = y.to_vec::<f32>()?;
                let full = expected.to_vec::<f32>()?;
                assert_eq!(values.len(), full.len());
                for (a, b) in values.iter().zip(full) {
                    assert!((a - b).abs() < 2e-5, "{a} {b}");
                }
                assert_eq!(cache.len(), end);
            }
            assert!(cache.attend(&q, &k, &v).is_err());
            assert_eq!(cache.len(), 7);
            assert!(cache.truncate(8).is_err());
            cache.truncate(2)?;
            let err = cache.attend(&q, &k, &v).unwrap_err().to_string();
            assert!(
                err.contains("7 requested") && err.contains("5 available"),
                "{err}"
            );
            assert_eq!(cache.len(), 2);
        }
        Ok(())
    })
}

#[test]
fn prefix_cpu() -> Result<()> {
    check(Device::cpu())
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn prefix_metal() -> Result<()> {
    match Device::from_backend("metal") {
        Ok(d) => check(d),
        Err(_) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1") => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
fn prefix_cuda() -> Result<()> {
    match Device::cuda(0) {
        Ok(d) => check(d),
        Err(_) if std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1") => Ok(()),
        Err(e) => Err(e),
    }
}
