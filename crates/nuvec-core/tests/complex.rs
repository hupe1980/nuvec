//! Functions of complex numbers on CPU and GPU against NumPy's in double precision
//! (`scripts/fixtures/complex_functions.py`), on and beside their branch cuts.

use nuvec_core::{Array, Complex64, DType, Device, ops, with_stream};

type Row = (String, Vec<Complex64>);

fn rows() -> Vec<Row> {
    let text = include_str!("fixtures/complex.txt");
    text.lines()
        .map(|line| {
            let (name, parts) = line.split_once(' ').unwrap();
            let parts: Vec<f32> = parts.split(' ').map(|p| p.parse().unwrap()).collect();
            let (parts, _) = parts.as_chunks::<2>();
            let values = parts.iter().map(|&[re, im]| Complex64::new(re, im));
            (name.to_owned(), values.collect())
        })
        .collect()
}

fn devices() -> Vec<Device> {
    let gpu = nuvec_core::metal::is_available().then(|| Device::gpu(0));
    [Device::cpu()].into_iter().chain(gpu).collect()
}

fn apply(name: &str, x: &[Array]) -> Array {
    let a = &x[0];
    match name {
        "exp" => a.exp(),
        "log" => a.log(),
        "log2" => a.log2(),
        "log10" => a.log10(),
        "log1p" => a.log1p(),
        "sqrt" => a.sqrt(),
        "sin" => a.sin(),
        "cos" => a.cos(),
        "tan" => a.tan(),
        "sinh" => a.sinh(),
        "cosh" => a.cosh(),
        "tanh" => a.tanh(),
        "round" => a.round(0),
        "sign" => a.sign(),
        "arcsin" => a.arcsin(),
        "arccos" => a.arccos(),
        "arctan" => a.arctan(),
        "arcsinh" => a.arcsinh(),
        "arccosh" => a.arccosh(),
        "arctanh" => a.arctanh(),
        "power" => a.power(&x[1]),
        "less" => a.less(&x[1]).astype(DType::Complex64),
        "maximum" => ops::maximum(a, &x[1]),
        "minimum" => ops::minimum(a, &x[1]),
        _ => panic!("{name}"),
    }
}

fn distance(a: Complex64, b: Complex64) -> f64 {
    (f64::from(a.re) - f64::from(b.re)).hypot(f64::from(a.im) - f64::from(b.im))
}

#[test]
fn functions_equal_numpys() {
    let rows = rows();
    let mut names: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    names.dedup();
    names.sort_unstable();
    names.dedup();
    for device in devices() {
        // Rounding the operands of a power moves it by more than the function's own error.
        let limit = |name: &str| match (name, device == Device::cpu()) {
            ("power", _) => 3e-5,
            (_, true) => 3e-7,
            (_, false) => 2e-6,
        };
        let mut wrong = Vec::new();
        for &name in &names {
            let rows: Vec<&Vec<Complex64>> =
                rows.iter().filter(|r| r.0 == name).map(|r| &r.1).collect();
            let column = |i: usize| -> Vec<Complex64> { rows.iter().map(|r| r[i]).collect() };
            let operands = rows[0].len() - 1;
            let out: Vec<Complex64> = with_stream(device, || {
                let x: Vec<Array> = (0..operands).map(|i| Array::from(column(i))).collect();
                apply(name, &x).to_vec().unwrap()
            });
            for (row, out) in rows.iter().zip(out) {
                let want = row[operands];
                let size = f64::from(want.re).hypot(f64::from(want.im));
                if distance(out, want) > limit(name) * size + 1e-30 || out.re.is_nan() {
                    wrong.push(format!(
                        "{name} {:?} = {want:?}, not {out:?}",
                        &row[..operands]
                    ));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{device:?}, {} wrong:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
    }
}

#[test]
fn parts_of_infinities() {
    for device in devices() {
        with_stream(device, || {
            let z = Array::from([
                Complex64::new(f32::INFINITY, 1.0),
                Complex64::new(2.0, f32::NEG_INFINITY),
            ]);
            assert_eq!(z.real().to_vec::<f32>().unwrap(), [f32::INFINITY, 2.0]);
            assert_eq!(z.imag().to_vec::<f32>().unwrap(), [1.0, f32::NEG_INFINITY]);
            let one = Array::from(Complex64::new(3.0, 4.0));
            assert_eq!((one.imag().item::<f32>(), one.imag().ndim()), (Ok(4.0), 0));
        });
    }
}

/// The spread of complex numbers is real: NumPy's and MLX's values.
#[test]
fn variances_are_real() {
    for device in devices() {
        with_stream(device, || {
            let z = Array::from([Complex64::new(1.0, 2.0), Complex64::new(3.0, 0.0)]);
            assert_eq!(z.var(..).item(), Ok(2.0f32));
            assert_eq!(ops::std(&z, ..).item(), Ok(2.0f32.sqrt()));
            let slope = nuvec_core::grad(|x: &Array| Ok(x.var(..)))(&z).unwrap();
            let want = [Complex64::new(-1.0, 1.0), Complex64::new(1.0, -1.0)];
            assert_eq!(slope.to_vec::<Complex64>().unwrap(), want);
        });
    }
}

#[test]
fn order_is_by_real_then_imaginary_part() {
    let c = Complex64::new;
    let data = [c(1.0, 2.0), c(f32::NAN, 0.0), c(-1.0, 5.0), c(1.0, -2.0)];
    for device in devices() {
        with_stream(device, || {
            let z = Array::from(data);
            let order: Vec<u32> = ops::argsort(&z, 0).to_vec().unwrap();
            assert_eq!(order, [2, 3, 0, 1]);
            let z = Array::from([data[0], data[2], data[3]]);
            assert_eq!(z.max(..).item(), Ok(data[0]));
            assert_eq!(z.min(..).item(), Ok(data[2]));
            assert_eq!(z.argmax(..).item(), Ok(0u32));
            let running: Vec<Complex64> = ops::cummax(&z, 0).to_vec().unwrap();
            assert_eq!(running, [data[0]; 3]);
        });
    }
}

/// MLX 0.33's values.
#[test]
fn sums_of_exponentials() {
    let c = Complex64::new;
    let near = |a: Complex64, b: Complex64| assert!(distance(a, b) < 2e-4, "{a:?} {b:?}");
    for device in devices() {
        with_stream(device, || {
            let z = Array::from([c(1.0, 2.0), c(-0.5, 0.25), c(0.0, 0.0), c(-3.0, -4.0)]);
            let w = Array::from([c(0.5, -1.0), c(2.0, 0.0), c(1.0, 1.0), c(0.0, 0.0)]);
            let sums: Vec<Complex64> = ops::logaddexp(&z, &w).to_vec().unwrap();
            let want = [
                (0.105, 1.789),
                (2.0767, 0.0188),
                (1.2136, 0.7473),
                (-0.0323, 0.0389),
            ];
            for (a, (re, im)) in sums.into_iter().zip(want) {
                near(a, c(re, im));
            }
            let running: Vec<Complex64> = ops::logcumsumexp(&z, 0).to_vec().unwrap();
            let want = [
                (1.0, 2.0),
                (0.9849, 1.7752),
                (0.9788, 1.3984),
                (0.9907, 1.4127),
            ];
            for (a, (re, im)) in running.into_iter().zip(want) {
                near(a, c(re, im));
            }
        });
    }
}
