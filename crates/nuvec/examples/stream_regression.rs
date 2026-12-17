//! One epoch of linear least-squares SGD on standardized float32 NumPy columns.
//! Run with feature and target paths. The model has no intercept.
use nuvec::{Array, DType, Error, Result, data::Batches, io::NpyRows};

const LIMIT: usize = 16 << 20;

// Gradient of half the mean squared residual, including a partial final batch.
pub(crate) fn update(w: &Array, x: &Array, y: &Array) -> Result<Array> {
    let residual = x.matmul(w) - y;
    let next = w - x.t().matmul(&residual) * (0.125 / x.shape()[0] as f32);
    nuvec::eval(&next)?;
    Ok(next)
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (Some(features), Some(targets), None) = (args.next(), args.next(), args.next()) else {
        return Err(Error::InvalidArgument(
            "expected features.npy targets.npy".into(),
        ));
    };
    let x = NpyRows::open(features)?;
    let y = NpyRows::open(targets)?;
    let mut w = initial(&x, &y)?;
    let batches = Batches::new(4096).read_npy_up_to([&x, &y], LIMIT)?;
    let steps = batches.len();
    let mut rows = 0;
    for batch in batches {
        let [a, b] = batch?;
        w = update(&w, &a, &b)?;
        rows += a.shape()[0] as usize;
    }
    let weights = coefficients(&w)?;
    println!("rows={rows} steps={steps} weights={weights:?}");
    Ok(())
}

fn coefficients(w: &Array) -> Result<Vec<f32>> {
    let weights = w.to_vec::<f32>()?;
    if !weights.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidArgument(
            "non-finite coefficients, check inputs and feature scaling".into(),
        ));
    }
    Ok(weights)
}

pub(crate) fn initial(x: &NpyRows, y: &NpyRows) -> Result<Array> {
    if x.is_empty()
        || x.shape().len() != 2
        || x.shape()[1] == 0
        || y.shape() != [x.len(), 1]
        || x.dtype() != DType::F32
        || y.dtype() != DType::F32
    {
        return Err(Error::InvalidArgument(
            "expected nonempty float32 features [N,D] and targets [N,1]".into(),
        ));
    }
    if x.row_bytes() + y.row_bytes() > LIMIT {
        return Err(Error::InvalidArgument("one row exceeds 16 MiB".into()));
    }
    Ok(Array::from(vec![0f32; x.shape()[1]]).reshape([-1, 1]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_invalid_inputs() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("nuvec-regression-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let open = |name: &str, a: Array| -> Result<NpyRows> {
            let path = dir.join(name);
            nuvec::io::save_npy(&path, &a)?;
            NpyRows::open(path)
        };
        let x = open("x", Array::from([1f32, 2., 3., 4.]).reshape([2, 2]))?;
        let y = open("y", Array::from([1f32, 2.]).reshape([2, 1]))?;
        assert_eq!(initial(&x, &y)?.shape(), [2, 1]);
        let flat = open("flat", Array::from([1f32, 2.]))?;
        let short = open("short", Array::from([1f32]).reshape([1, 1]))?;
        let ints = open("ints", Array::from([1i32, 2]).reshape([2, 1]))?;
        let empty = open("empty", Array::from(Vec::<f32>::new()).reshape([0, 1]))?;
        for (a, b) in [
            (&flat, &y),
            (&x, &flat),
            (&x, &short),
            (&x, &x),
            (&ints, &y),
            (&x, &ints),
            (&empty, &empty),
        ] {
            assert!(initial(a, b).is_err());
        }
        let wide = open("wide", Array::from(vec![0f32; LIMIT / 4]).reshape([1, -1]))?;
        assert!(initial(&wide, &short).is_err());
        assert!(coefficients(&Array::from([f32::NAN])).is_err());
        assert!(coefficients(&Array::from([f32::INFINITY])).is_err());
        std::fs::remove_dir_all(dir).unwrap();
        Ok(())
    }

    #[test]
    fn gradient() -> Result<()> {
        for device in [nuvec::Device::cpu(), nuvec::Device::gpu(0)] {
            if device != nuvec::Device::cpu() && !nuvec::DeviceReport::metal().is_ready() {
                continue;
            }
            nuvec::with_stream(device, || -> Result<()> {
                let x = Array::from([1f32, 2., -1., 1.]).reshape([2, 2]);
                let y = Array::from([2f32, 1.]).reshape([2, 1]);
                let w = Array::from([0f32, 0.]).reshape([2, 1]);
                let next = update(&w, &x, &y)?;
                assert_eq!(next.to_vec::<f32>()?, [0.0625, 0.3125]);
                let last = update(
                    &next,
                    &Array::from([1f32, 0.]).reshape([1, 2]),
                    &Array::from([1f32]).reshape([1, 1]),
                )?;
                assert_eq!(coefficients(&last)?, [0.1796875, 0.3125]);
                Ok(())
            })?;
        }
        Ok(())
    }
}
