//! Aligned batches from resident arrays and NumPy files.

use nuvec::{Array, Device, DeviceReport, data::Batches, with_stream};

#[test]
fn rejects_inputs_before_iteration() {
    let a = Array::from([1, 2]);
    assert!(Batches::new(0).iter([&a]).is_err());
    assert!(Batches::new(2).iter([]).is_err());
    assert!(Batches::new(2).iter([&Array::from(1)]).is_err());
    assert!(Batches::new(2).iter([&a, &Array::from([1])]).is_err());
    let failed = a.reshape([3]);
    assert_eq!(
        Batches::new(2).iter([&failed]).err().as_ref(),
        failed.error()
    );
}

#[test]
fn ordered_epoch_is_lazy_and_keeps_the_tail() -> nuvec::Result<()> {
    let x = Array::from([0, 1, 2, 3, 4, 5]).add(0).reshape([2, 3]).t();
    let y = Array::from([1u8, 2, 3]);
    let mut epoch = Batches::new(2).iter([&x, &y])?;
    assert_eq!(epoch.len(), 2);
    let [a, b] = epoch.next().unwrap();
    assert!(!x.is_evaluated());
    assert_eq!(a.to_vec::<i32>()?, [0, 3, 1, 4]);
    assert_eq!(b.to_vec::<u8>()?, [1, 2]);
    let [a, b] = epoch.next().unwrap();
    assert_eq!(a.shape(), [1, 2]);
    assert_eq!(b.to_vec::<u8>()?, [3]);
    assert_eq!(epoch.len(), 0);
    assert_eq!(
        Batches::new(usize::MAX).iter([&x])?.next().unwrap()[0].shape(),
        [3, 2]
    );
    assert_eq!(Batches::new(4).drop_last().iter([&x])?.len(), 0);
    let empty = Array::from(Vec::<i32>::new());
    assert_eq!(Batches::new(2).shuffle(0).iter([&empty])?.len(), 0);
    Ok(())
}

#[test]
fn seeded_rows_stay_aligned() -> nuvec::Result<()> {
    let mut devices = vec![Device::cpu()];
    if DeviceReport::metal().is_ready() {
        devices.push(Device::gpu(0));
    }
    for device in devices {
        let (x, y) = with_stream(device, || {
            (
                Array::from((0..20).collect::<Vec<i32>>()).reshape([10, 2]),
                Array::from((0..10).map(|v| v as f32).collect::<Vec<_>>()),
            )
        });
        let plan = Batches::new(4).shuffle(0);
        for (plan, n) in [(plan, 10), (plan.drop_last(), 8)] {
            let mut rows = Vec::new();
            for [a, b] in plan.iter([&x, &y])? {
                assert_eq!(a.device(), device);
                let features = a.to_vec::<i32>()?;
                for (&label, &row) in b.to_vec::<f32>()?.iter().zip(features.as_chunks::<2>().0) {
                    let i = label as i32;
                    assert_eq!(row, [2 * i, 2 * i + 1]);
                    rows.push(i);
                }
            }
            assert_eq!(rows, [2, 8, 4, 9, 1, 6, 7, 3, 0, 5][..n]);
        }
    }
    Ok(())
}

#[test]
fn views_share_storage_and_gradients_follow_rows() -> nuvec::Result<()> {
    for device in [Device::cpu(), Device::gpu(0)] {
        if device != Device::cpu() && !DeviceReport::metal().is_ready() {
            continue;
        }
        with_stream(device, || -> nuvec::Result<()> {
            let x = Array::from([1f32, 2., 3., 4., 5.]);
            for [batch] in Batches::new(2).iter([&x])? {
                batch.eval()?;
                assert_eq!(batch.buffer_id(), x.buffer_id());
            }
            let derivative = nuvec::grad(|x: &Array| -> nuvec::Result<Array> {
                let [batch] = Batches::new(3).shuffle(7).iter([x])?.next().unwrap();
                Ok(batch.sum(..))
            })(&x)?;
            // RandomState(7).permutation(5) begins with 0, 3, 2.
            assert_eq!(derivative.to_vec::<f32>()?, [1., 0., 1., 1., 0.]);
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn sampler_matches_numpy_across_generator_blocks() {
    let mut ids: Vec<_> = (0..1024).collect();
    nuvec::data::Shuffle::new(7).shuffle(&mut ids);
    assert_eq!(
        ids[..10],
        [570, 146, 360, 746, 395, 655, 1023, 465, 171, 305]
    );
    ids.sort_unstable();
    assert!(ids.into_iter().eq(0..1024));
}

#[test]
fn budgeted_file_batches() -> nuvec::Result<()> {
    use nuvec::io::{NpyRows, save_npy};
    let dir = std::env::temp_dir().join(format!("nuvec-batches-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let x = Array::from((0..10).collect::<Vec<i32>>()).reshape([5, 2]);
    let y = Array::from([0u8, 1, 2, 3, 4]);
    for (name, value) in [
        ("x", &x),
        ("y", &y),
        ("short", &y.i(0..4)),
        ("empty", &x.i(0..0)),
        ("zero", &x.i((.., 0..0))),
    ] {
        save_npy(dir.join(name), value)?;
    }
    let features = NpyRows::open(dir.join("x"))?;
    let labels = NpyRows::open(dir.join("y"))?;
    let short = NpyRows::open(dir.join("short"))?;
    let empty = NpyRows::open(dir.join("empty"))?;
    let zero = NpyRows::open(dir.join("zero"))?;
    check_byte_capacity(&features, &labels, &short, &empty, &zero)?;
    let plan = Batches::new(2);
    let columns = [&features, &labels];
    assert!(
        plan.read_npy(columns, 17)
            .err()
            .unwrap()
            .to_string()
            .contains("maximum batch size of 1")
    );
    assert!(plan.read_npy([&features, &short], 18).is_err());
    assert!(plan.shuffle(1).read_npy(columns, 18).is_err());
    assert!(Batches::new(0).read_npy(columns, 18).is_err());
    assert!(plan.read_npy([], 18).is_err());
    assert_eq!(plan.read_npy([&empty], 0)?.len(), 0);
    assert_eq!(plan.drop_last().read_npy(columns, 18)?.len(), 2);
    assert_eq!(Batches::new(usize::MAX).read_npy(columns, 45)?.len(), 1);
    for device in [Device::cpu(), Device::gpu(0)] {
        if device != Device::cpu() && !DeviceReport::metal().is_ready() {
            continue;
        }
        for _ in 0..2 {
            let triples = with_stream(device, || {
                Batches::read_npy_by_bytes([&features, &labels, &labels], 20)
            })?;
            assert_eq!(triples.len(), 3);
            for (batch, [a, b]) in triples.zip(plan.iter([&x, &y])?) {
                let [u, v, w] = batch?;
                assert_eq!(u.device(), device);
                assert_eq!(u.to_vec::<i32>()?, a.to_vec::<i32>()?);
                assert_eq!(v.to_vec::<u8>()?, b.to_vec::<u8>()?);
                assert_eq!(w.to_vec::<u8>()?, b.to_vec::<u8>()?);
            }
        }
        let epoch = with_stream(device, || plan.read_npy(columns, 18))?;
        assert_eq!(epoch.len(), 3);
        for (pair, [a, b]) in epoch.zip(plan.iter([&x, &y])?) {
            let [u, v] = pair?;
            assert_eq!(u.device(), device);
            assert_eq!(u.to_vec::<i32>()?, a.to_vec::<i32>()?);
            assert_eq!(v.to_vec::<u8>()?, b.to_vec::<u8>()?);
        }
    }
    let mut epoch = plan.read_npy(columns, 18)?;
    let first = epoch.next().unwrap()?;
    std::fs::File::create(dir.join("y")).unwrap();
    assert!(plan.read_npy_up_to(columns, 18)?.next().unwrap().is_err());
    let err = epoch.next().unwrap().err().unwrap();
    assert!(matches!(err,nuvec::Error::Io(ref msg) if msg.contains("column 1, rows 2..4")));
    assert!(
        Batches::read_npy_by_bytes(columns, 18)?
            .next()
            .unwrap()
            .is_err()
    );
    assert_eq!(first[1].to_vec::<u8>()?, [0, 1]);
    std::fs::remove_dir_all(dir).unwrap();
    Ok(())
}

fn check_byte_capacity(
    features: &nuvec::io::NpyRows,
    labels: &nuvec::io::NpyRows,
    short: &nuvec::io::NpyRows,
    empty: &nuvec::io::NpyRows,
    zero: &nuvec::io::NpyRows,
) -> nuvec::Result<()> {
    let columns = [features, labels];
    for (max_rows, bytes, full, tail) in [
        (2, 99, 2, 1),
        (4, 26, 2, 1),
        (5, 27, 3, 2),
        (6, 90, 6, 5),
        (usize::MAX, 45, 5, 0),
    ] {
        let plan = Batches::new(max_rows);
        let epoch = plan.read_npy_up_to(columns, bytes)?;
        assert_eq!(epoch.len(), 5usize.div_ceil(full));
        let mut seen = 0;
        for batch in epoch {
            let [x, y] = batch?;
            let n = y.size();
            assert_eq!(n, full.min(5 - seen));
            assert!(n <= max_rows && x.nbytes() + y.nbytes() <= bytes);
            assert!(
                y.to_vec::<u8>()?
                    .into_iter()
                    .map(usize::from)
                    .eq(seen..seen + n)
            );
            assert!(
                x.to_vec::<i32>()?
                    .into_iter()
                    .map(|v| v as usize)
                    .eq(2 * seen..2 * (seen + n))
            );
            seen += n;
        }
        assert_eq!(seen, 5);
        let fixed = plan.drop_last().read_npy_up_to(columns, bytes)?;
        assert_eq!(fixed.len() * full, 5 - tail);
        for pair in fixed {
            assert_eq!(pair?[1].size(), full);
        }
    }
    let plan = Batches::new(2);
    assert_eq!(plan.read_npy_up_to([zero], 0)?.len(), 3);
    assert_eq!(plan.read_npy_up_to([empty], 0)?.len(), 0);
    assert!(plan.shuffle(1).read_npy_up_to(columns, 18).is_err());
    assert!(Batches::new(0).read_npy_up_to(columns, 99).is_err());
    assert!(plan.read_npy_up_to([features, short], 99).is_err());
    assert!(
        Batches::new(10)
            .drop_last()
            .read_npy_up_to(columns, 8)
            .is_err()
    );
    let mut free = Batches::read_npy_by_bytes([zero], 0)?;
    assert_eq!(free.len(), 1);
    assert_eq!(free.next().unwrap()?[0].shape(), [5, 0]);
    assert_eq!(Batches::read_npy_by_bytes([empty], 0)?.len(), 0);
    assert!(Batches::read_npy_by_bytes([], 1).is_err());
    assert!(Batches::read_npy_by_bytes([features, short], usize::MAX).is_err());
    for limit in [0, 8] {
        assert!(
            Batches::read_npy_by_bytes(columns, limit)
                .err()
                .unwrap()
                .to_string()
                .contains("9 bytes")
        );
    }
    for (limit, sizes) in [
        (9, vec![1, 1, 1, 1, 1]),
        (17, vec![1, 1, 1, 1, 1]),
        (18, vec![2, 2, 1]),
        (usize::MAX, vec![5]),
    ] {
        let epoch = Batches::read_npy_by_bytes(columns, limit)?;
        assert_eq!(epoch.len(), sizes.len());
        for (pair, n) in epoch.zip(sizes) {
            let [u, v] = pair?;
            assert_eq!(u.shape()[0], n);
            assert!(u.nbytes() + v.nbytes() <= limit);
        }
    }
    Ok(())
}
