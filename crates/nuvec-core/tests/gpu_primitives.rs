//! Every primitive on the GPU (Metal or CUDA) against the CPU: all element types, strided,
//! reversed, offset and repeated operands, all axes.

use half::{bf16, f16};
use nuvec_core::graph::{
    ArgReduceOp, BinaryOp, Fused, FusedRef, Primitive, ReduceOp, ScanOp, ScatterReduce, UnaryOp,
    from_primitive,
};
use nuvec_core::{Array, DType, Device, Quant, QuantMode, Step as _, fast, ops, with_stream};

const FLOATS: [DType; 3] = [DType::F32, DType::F16, DType::BF16];
const INTEGERS: [DType; 8] = [
    DType::U8,
    DType::U16,
    DType::U32,
    DType::U64,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
];

fn all_types() -> Vec<DType> {
    [&[DType::Bool][..], &INTEGERS, &FLOATS].concat()
}

fn device() -> Option<Device> {
    let device = if cfg!(target_os = "linux") {
        Device::cuda(0)
    } else {
        Device::from_backend("metal")
    };
    match device {
        Ok(d) => Some(d),
        Err(e) => {
            assert!(
                std::env::var("NUVEC_REQUIRE_GPU").as_deref() != Ok("1"),
                "{e}"
            );
            eprintln!("skipped: {e}");
            None
        }
    }
}

/// The values, or the bytes of integers.
enum Values {
    Floats(Vec<f32>),
    Bytes(Vec<u8>),
}

fn values(a: &Array) -> Values {
    match a.dtype() {
        DType::F32 => Values::Floats(a.to_vec().unwrap()),
        DType::F16 => {
            let v: Vec<f16> = a.to_vec().unwrap();
            Values::Floats(v.iter().map(|x| x.to_f32()).collect())
        }
        DType::BF16 => {
            let v: Vec<bf16> = a.to_vec().unwrap();
            Values::Floats(v.iter().map(|x| x.to_f32()).collect())
        }
        DType::Bool => {
            let v: Vec<bool> = a.to_vec().unwrap();
            Values::Bytes(v.into_iter().map(u8::from).collect())
        }
        _ => Values::Bytes(ops::contiguous(a).view(DType::U8).to_vec().unwrap()),
    }
}

/// The spacing of values around 1.
fn spacing(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => 2f32.powi(-10),
        DType::BF16 => 2f32.powi(-7),
        _ => f32::EPSILON,
    }
}

/// A difference that is allowed: in units of the last place, and absolute.
#[derive(Clone, Copy)]
struct Within(f32, f32);
const EXACT: Within = Within(0., 0.);

/// Compares what `f` gives on both devices, and that nothing leaves the GPU.
#[track_caller]
fn check(gpu: Device, name: &str, Within(ulps, off): Within, f: impl Fn() -> Vec<Array>) {
    let run = |device| {
        with_stream(device, || {
            let out = f();
            for a in &out {
                assert_eq!(a.device(), device, "{name}");
                if let Err(e) = a.eval() {
                    panic!("{name} on {device}: {e}");
                }
            }
            let read = |a: &Array| ((a.shape().to_vec(), a.dtype()), values(a));
            out.iter().map(read).collect::<Vec<_>>()
        })
    };
    let (want, got) = (run(Device::cpu()), run(gpu));
    assert_eq!(want.len(), got.len());
    for ((meta, want), (other, got)) in want.iter().zip(&got) {
        assert_eq!(meta, other, "{name}");
        match (want, got) {
            (Values::Bytes(w), Values::Bytes(g)) => {
                let at = w.iter().zip(g).position(|(a, b)| *a != *b);
                let show = |i: usize| (i, w[i], g[i]);
                assert_eq!(at.map(show), None, "{name}: (byte, CPU, GPU)");
            }
            (Values::Floats(w), Values::Floats(g)) => {
                for (i, (&w, &g)) in w.iter().zip(g).enumerate() {
                    let near = (w - g).abs() <= off + ulps * spacing(meta.1) * w.abs();
                    let same = w == g || (w.is_nan() && g.is_nan()) || (w.is_finite() && near);
                    assert!(same, "{name} [{i}]: {w:e} on the CPU, {g:e} on the GPU");
                }
            }
            _ => unreachable!("one type"),
        }
    }
}

/// Products add in float32 in another order; Metal's kernels add half types as they are.
fn product(gpu: Device, dtype: DType) -> Within {
    let metal = gpu.backend() == "metal" && dtype != DType::F32;
    Within(16., if metal { 1024. * spacing(dtype) } else { 2e-3 })
}

fn one(op: Primitive, inputs: &[Array]) -> Vec<Array> {
    from_primitive(op, inputs.to_vec()).unwrap()
}

/// `n` values in [-1, 1), some repeated.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 20) as f32 / 2048. - 1.
        })
        .collect()
}

/// Values of `dtype` for general operations.
fn sample(dtype: DType, shape: &[usize], seed: u32) -> Array {
    let v = noise(shape.iter().product(), seed);
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let floats =
        |by: f32| Array::from_slice(&v.iter().map(|x| x * by).collect::<Vec<_>>(), &shape[..]);
    let whole = |by: f32| {
        let v: Vec<i32> = v.iter().map(|x| (x * by) as i32).collect();
        Array::from_slice(&v, &shape[..])
    };
    match dtype {
        DType::Bool => floats(1.).greater(0.),
        DType::F32 | DType::F16 | DType::BF16 => floats(4.).astype(dtype),
        DType::U64 | DType::I64 => {
            let x = whole(2e9).astype(dtype);
            &x * &whole(9e3).astype(dtype)
        }
        _ => whole(2e9).astype(dtype),
    }
}

/// A `[3, 5, 7]` operand in one of six layouts.
fn laid_out(dtype: DType, layout: usize, seed: u32) -> Array {
    match layout % 6 {
        0 => sample(dtype, &[3, 5, 7], seed),
        1 => sample(dtype, &[7, 3, 5], seed).transpose([1, 2, 0]),
        2 => sample(dtype, &[4, 6, 9], seed).i((1.., ..5, 2..)),
        3 => sample(dtype, &[3, 10, 7], seed).i((.., (..).step(-2), ..)),
        4 => sample(dtype, &[5, 1], seed).broadcast_to([3, 5, 7]),
        _ => sample(dtype, &[], seed).broadcast_to([3, 5, 7]),
    }
}

#[test]
fn unary() {
    use UnaryOp as U;
    let Some(gpu) = device() else { return };
    let general = [
        (U::Negative, 0.),
        (U::Abs, 0.),
        (U::Exp, 4.),
        (U::Sin, 4.),
        (U::Cos, 4.),
        (U::Tanh, 4.),
        (U::Sigmoid, 4.),
        (U::Erf, 4.),
        (U::Expm1, 4.),
        (U::Tan, 8.),
        (U::Sinh, 4.),
        (U::Cosh, 4.),
        (U::ArcSinh, 4.),
        (U::ArcTan, 4.),
        (U::Floor, 0.),
        (U::Ceil, 0.),
        (U::Round, 0.),
        (U::Conjugate, 0.),
        (U::Log, 4.),
        (U::Sqrt, 1.),
        (U::Rsqrt, 2.),
        (U::Log1p, 4.),
        (U::Log2, 4.),
        (U::Log10, 4.),
        (U::ArcCosh, 8.),
    ];
    let unit = [
        (U::ErfInv, 8.),
        (U::ArcCos, 4.),
        (U::ArcSin, 4.),
        (U::ArcTanh, 24.),
    ];
    for dtype in FLOATS {
        // A half type is one step off where the float32 results straddle a boundary.
        let ulps = |u: f32| {
            if dtype == DType::F32 || u == 0. {
                u
            } else {
                1.
            }
        };
        for layout in 0..6 {
            for (op, u) in general {
                // Near a zero of the function the float32 argument decides the result.
                let within = Within(ulps(u), if u > 0. { 1e-6 } else { 0. });
                check(gpu, &format!("{op:?} {dtype} {layout}"), within, || {
                    one(Primitive::Unary(op), &[laid_out(dtype, layout, 3)])
                });
            }
            for (op, u) in unit {
                check(
                    gpu,
                    &format!("{op:?} {dtype} {layout}"),
                    Within(ulps(u), 1e-6),
                    || {
                        let x = laid_out(dtype, layout, 5) * 0.249f32;
                        one(Primitive::Unary(op), &[x])
                    },
                );
            }
        }
    }
    let edges = [
        0.,
        -0.,
        1.,
        -1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        100.,
        -100.,
        89.,
    ];
    for (op, u) in general.into_iter().chain(unit) {
        check(gpu, &format!("{op:?} edges"), Within(u, 1e-6), || {
            one(Primitive::Unary(op), &[Array::from_slice(&edges, [10])])
        });
    }
    for dtype in INTEGERS {
        for op in [U::Negative, U::Abs, U::BitwiseInvert, U::Conjugate] {
            check(gpu, &format!("{op:?} {dtype}"), EXACT, || {
                one(Primitive::Unary(op), &[laid_out(dtype, 1, 7)])
            });
        }
    }
    check(gpu, "invert bool", EXACT, || {
        one(
            Primitive::Unary(U::BitwiseInvert),
            &[laid_out(DType::Bool, 1, 7)],
        )
    });
}

#[test]
fn trigonometry_of_large_arguments() {
    let Some(gpu) = device() else { return };
    if gpu.backend() == "metal" {
        return; // Metal's own functions.
    }
    let x: Vec<f32> = (0..4096)
        .map(|i| (i as f32 - 2048.) * 1.37f32.powi(i % 270))
        .filter(|x| x.is_finite())
        .collect();
    let (x, n) = (&x, x.len());
    for (op, f) in [
        (UnaryOp::Sin, f64::sin as fn(f64) -> f64),
        (UnaryOp::Cos, f64::cos),
        (UnaryOp::Tan, f64::tan),
    ] {
        let got = with_stream(gpu, || {
            one(Primitive::Unary(op), &[Array::from_slice(x, [n])])[0].to_vec::<f32>()
        });
        for (&x, got) in x.iter().zip(got.unwrap()) {
            let want = f(f64::from(x)) as f32;
            assert!(
                (want - got).abs() <= 2. * f32::EPSILON * want.abs(),
                "{op:?}({x:e})"
            );
        }
    }
}

#[test]
fn binary() {
    use BinaryOp as B;
    let Some(gpu) = device() else { return };
    let everywhere = [
        B::Add,
        B::Subtract,
        B::Multiply,
        B::Maximum,
        B::Minimum,
        B::Equal,
        B::NotEqual,
        B::Less,
        B::LessEqual,
        B::Greater,
        B::GreaterEqual,
    ];
    for dtype in all_types() {
        let float = FLOATS.contains(&dtype);
        let mut ops = everywhere.map(|op| (op, 0.)).to_vec();
        if float {
            ops.extend([
                (B::Divide, 1.),
                (B::LogAddExp, 4.),
                (B::ArcTan2, 4.),
                (B::Power, 4.),
            ]);
        } else {
            ops.extend([B::BitwiseAnd, B::BitwiseOr, B::BitwiseXor].map(|op| (op, 0.)));
        }
        if dtype != DType::Bool {
            ops.extend([(B::FloorDivide, 0.), (B::Remainder, 0.)]);
        }
        for (op, ulps) in ops {
            for layout in 0..6 {
                let ulps = if dtype == DType::F32 || ulps == 0. {
                    ulps
                } else {
                    1.
                };
                let near = Within(ulps, if ulps > 0. { 8. * spacing(dtype) } else { 0. });
                check(gpu, &format!("{op:?} {dtype} {layout}"), near, || {
                    let y = laid_out(dtype, layout + 1, 13);
                    one(Primitive::Binary(op), &[laid_out(dtype, layout, 11), y])
                });
            }
        }
        if INTEGERS.contains(&dtype) {
            for op in [B::LeftShift, B::RightShift, B::Power] {
                check(gpu, &format!("{op:?} {dtype}"), EXACT, || {
                    let small =
                        Array::from_slice(&(0..105).map(|i| i % 8).collect::<Vec<_>>(), [3, 5, 7]);
                    let y = small.astype(dtype);
                    one(Primitive::Binary(op), &[laid_out(dtype, 2, 17), y])
                });
            }
            check(gpu, &format!("zero divisor {dtype}"), EXACT, || {
                let (x, zero) = (sample(dtype, &[9], 1), ops::zeros([9], dtype));
                let op = |op| one(Primitive::Binary(op), &[x.clone(), zero.clone()]);
                [op(B::FloorDivide), op(B::Remainder)].concat()
            });
        }
    }
    let edges = [
        0.,
        -0.,
        1.,
        -1.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        2.5,
    ];
    for op in everywhere
        .into_iter()
        .chain([B::Divide, B::Power, B::ArcTan2])
    {
        let ulps = if matches!(op, B::Power | B::ArcTan2) {
            4.
        } else {
            1.
        };
        check(gpu, &format!("{op:?} edges"), Within(ulps, 0.), || {
            let x = Array::from_slice(&edges, [8, 1]).broadcast_to([8, 8]);
            one(Primitive::Binary(op), &[x.clone(), x.t()])
        });
    }
}

#[test]
fn conversions_and_selection() {
    let Some(gpu) = device() else { return };
    for from in all_types() {
        for to in all_types() {
            // What Metal does with floats outside the integers is its own.
            let small = |x: Array| match FLOATS.contains(&from) && to != DType::Bool {
                true => x.abs(),
                false => x,
            };
            check(gpu, &format!("{from} to {to}"), EXACT, || {
                one(Primitive::AsType(to), &[small(laid_out(from, 3, 19))])
            });
        }
        for layout in 0..6 {
            check(gpu, &format!("where {from} {layout}"), EXACT, || {
                let mask = laid_out(DType::Bool, layout + 2, 23);
                let (a, b) = (laid_out(from, layout, 29), laid_out(from, layout + 1, 31));
                one(Primitive::Select, &[mask, a, b])
            });
        }
        check(gpu, &format!("views of {from}"), EXACT, || {
            let x = laid_out(from, 1, 37);
            let mut out = vec![x.reshape([15, 7]), ops::contiguous(&x)];
            out.push(x.view(DType::U8));
            out.push(ops::concatenate(
                &[x.clone(), laid_out(from, 2, 41), laid_out(from, 4, 43)],
                1,
            ));
            out.push(ops::concatenate(
                &[x.clone(), x.i((..0, .., ..)), x.clone()],
                0,
            ));
            let patch = x.i((.., 1..3, ..4));
            out.push(x.slice_update(&patch, (.., (..4).step(-2), (..).step(2))));
            out
        });
    }
}

#[test]
fn reductions() {
    let Some(gpu) = device() else { return };
    let axes: [&[usize]; 7] = [&[0], &[1], &[2], &[0, 1], &[0, 2], &[1, 2], &[0, 1, 2]];
    for dtype in all_types() {
        let mut how = vec![ReduceOp::Sum, ReduceOp::Prod, ReduceOp::Max, ReduceOp::Min];
        if dtype == DType::Bool {
            how = vec![ReduceOp::And, ReduceOp::Or, ReduceOp::Max, ReduceOp::Min];
        }
        for op in how {
            for (layout, axes) in axes.into_iter().enumerate() {
                let near = if matches!(op, ReduceOp::Sum | ReduceOp::Prod) {
                    16.
                } else {
                    0.
                };
                let near = Within(near, near * spacing(dtype));
                check(gpu, &format!("{op:?} {dtype} {axes:?}"), near, || {
                    let axes = axes.iter().copied().collect();
                    one(
                        Primitive::Reduce { op, axes },
                        &[laid_out(dtype, layout, 47)],
                    )
                });
            }
        }
        for op in [ArgReduceOp::Max, ArgReduceOp::Min] {
            for axis in 0..3 {
                check(gpu, &format!("{op:?} {dtype} {axis}"), EXACT, || {
                    one(
                        Primitive::ArgReduce { op, axis },
                        &[laid_out(dtype, axis + 1, 53)],
                    )
                });
            }
        }
    }
    for shape in [
        [1, 1_000_003],
        [3, 70_001],
        [2, 4097],
        [517, 129],
        [4096, 5],
    ] {
        for dtype in [DType::F32, DType::BF16, DType::I32, DType::U8] {
            // The sums of many values in a half type depend on the order on the CPU.
            let near = if dtype == DType::I32 {
                EXACT
            } else {
                Within(4., 2.)
            };
            check(gpu, &format!("rows {shape:?} {dtype}"), near, || {
                let x = sample(dtype, &shape, 59);
                let mut out = vec![x.max(1), x.min(1), x.argmax(1), x.argmin(1)];
                if matches!(dtype, DType::F32 | DType::I32) {
                    out.push(x.sum(1));
                }
                out
            });
        }
    }
    check(gpu, "NaN and ties", EXACT, || {
        let v = [1., f32::NAN, 3., f32::NAN, 2., 2., -0., 0., 0., -0., 5., 5.];
        let x = Array::from_slice(&v, [3, 4]);
        vec![x.max(1), x.min(1), x.argmax(1), x.argmin(1)]
    });
    check(gpu, "empty axis", EXACT, || {
        let x = ops::zeros([3, 0], DType::F32);
        vec![x.sum(1), x.prod(1), ops::zeros([3, 0], DType::Bool).all(1)]
    });
}

#[test]
fn scans_and_sorts() {
    let Some(gpu) = device() else { return };
    for dtype in all_types() {
        let float = FLOATS.contains(&dtype);
        for axis in 0..3 {
            for (op, near) in [
                (ScanOp::Sum, 8.),
                (ScanOp::Prod, 8.),
                (ScanOp::Max, 0.),
                (ScanOp::Min, 0.),
                (ScanOp::LogAddExp, 16.),
            ] {
                if (op == ScanOp::LogAddExp && !float) || dtype == DType::Bool {
                    continue;
                }
                for (reverse, inclusive) in
                    [(false, true), (true, true), (false, false), (true, false)]
                {
                    let name = format!("{op:?} {dtype} {axis} {reverse} {inclusive}");
                    check(gpu, &name, Within(near, near * spacing(dtype)), || {
                        let op = Primitive::Scan {
                            op,
                            axis,
                            reverse,
                            inclusive,
                        };
                        one(op, &[laid_out(dtype, axis + 1, 61)])
                    });
                }
            }
            check(gpu, &format!("sort {dtype} {axis}"), EXACT, || {
                let x = laid_out(dtype, axis + 1, 67);
                [
                    one(Primitive::Sort { axis }, std::slice::from_ref(&x)),
                    one(Primitive::ArgSort { axis }, &[x]),
                ]
                .concat()
            });
        }
    }
    for shape in [[1, 70_001], [5, 256], [5, 257], [3, 5000], [300, 3], [4, 1]] {
        for dtype in [DType::F32, DType::BF16, DType::I64, DType::I8] {
            check(
                gpu,
                &format!("sorted rows {shape:?} {dtype}"),
                EXACT,
                || {
                    let x = sample(dtype, &shape, 71);
                    vec![x.sort(1), x.argsort(1)]
                },
            );
        }
        check(
            gpu,
            &format!("running rows {shape:?}"),
            Within(0., 0.02),
            || {
                let x = sample(DType::F32, &shape, 73);
                vec![
                    x.cumsum(1),
                    x.cummax(1),
                    sample(DType::I32, &shape, 1).cumsum(1),
                ]
            },
        );
    }
    check(gpu, "NaN last", EXACT, || {
        let v = [
            f32::NAN,
            1.,
            -0.,
            0.,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -f32::NAN,
            -1.,
        ];
        let x = Array::from_slice(&v, [8]);
        vec![x.sort(0), x.argsort(0)]
    });
}

#[test]
fn gathers_and_scatters() {
    let Some(gpu) = device() else { return };
    let indices = |axis: usize, n: usize, dtype: DType| {
        let mut shape = [3, 5, 7];
        shape[axis] = n;
        let v = noise(shape.iter().product(), 79);
        // Signed ones also count from the end and leave the axis.
        let (by, low) = if dtype == DType::I32 {
            (9., 0.)
        } else {
            (3., 3.)
        };
        let v: Vec<i32> = v.iter().map(|x| (x * by + low) as i32).collect();
        Array::from_slice(&v, shape.map(|d| d as i32)).astype(dtype)
    };
    for dtype in all_types() {
        for axis in 0..3 {
            for (index, n) in [
                (DType::I32, 4),
                (DType::U32, 9),
                (DType::U8, 1),
                (DType::I64, 3),
            ] {
                check(
                    gpu,
                    &format!("gather {dtype} {axis} {index}"),
                    EXACT,
                    || {
                        let x = laid_out(dtype, axis + 1, 83);
                        let op = Primitive::GatherAxis { axis };
                        one(op, &[x, indices(axis, n, index)])
                    },
                );
            }
            for reduce in [
                ScatterReduce::Sum,
                ScatterReduce::Prod,
                ScatterReduce::Max,
                ScatterReduce::Min,
            ] {
                let near = 32. * spacing(dtype);
                let near = match reduce {
                    ScatterReduce::Sum | ScatterReduce::Prod => Within(32., near),
                    _ => EXACT,
                };
                check(gpu, &format!("{reduce:?} {dtype} {axis}"), near, || {
                    let at = indices(axis, 9, DType::I32);
                    let dims: Vec<usize> = at.shape().iter().map(|&d| d as usize).collect();
                    let updates = sample(dtype, &dims, 89);
                    let op = Primitive::ScatterAxis { axis, reduce };
                    one(op, &[laid_out(dtype, axis + 1, 97), at, updates])
                });
            }
            check(gpu, &format!("put {dtype} {axis}"), EXACT, || {
                // Each target once: the order of repeats is open.
                let mut shape = [3, 5, 7];
                shape[axis] = 2;
                let v: Vec<i32> = (0..shape.iter().product())
                    .map(|i| {
                        let inner: usize = shape[axis + 1..].iter().product();
                        if (i / inner).is_multiple_of(2) { -1 } else { 0 }
                    })
                    .collect();
                let at = Array::from_slice(&v, shape.map(|d| d as i32));
                let op = Primitive::ScatterAxis {
                    axis,
                    reduce: ScatterReduce::None,
                };
                one(
                    op,
                    &[laid_out(dtype, 2, 101), at, sample(dtype, &shape, 103)],
                )
            });
        }
    }
}

#[test]
fn products() {
    let Some(gpu) = device() else { return };
    let near = |dtype| product(gpu, dtype);
    for dtype in FLOATS {
        for (batch, m, k, n) in [
            (&[][..], 3, 5, 7),
            (&[2, 3][..], 4, 9, 5),
            (&[3][..], 65, 64, 72),
            (&[2][..], 130, 33, 129),
            (&[2][..], 1, 700, 600),
            (&[2][..], 3, 0, 4),
        ] {
            let stack = |sides: [usize; 2]| [batch, &sides].concat();
            check(
                gpu,
                &format!("{dtype} {batch:?} {m}x{k}x{n}"),
                near(dtype),
                || {
                    let x = sample(dtype, &stack([m, k]), 107);
                    let y = sample(dtype, &stack([k, n]), 109);
                    let turned = sample(dtype, &stack([n, k]), 113).swapaxes(-1, -2);
                    let single = sample(dtype, &[k, n], 127);
                    let c = sample(dtype, &[n], 131);
                    let mut out = vec![x.matmul(&y), x.matmul(&turned), x.matmul(&single)];
                    out.push(sample(dtype, &[m, k], 137).matmul(&y));
                    out.push(ops::addmm(&c, &x, &y, 0.5, -2.));
                    out
                },
            );
        }
        // From an element that no vector load may start at.
        check(gpu, &format!("{dtype} offset"), near(dtype), || {
            let x = sample(dtype, &[66, 64], 139).reshape([-1]);
            let x = x.i(1..4097).reshape([64, 64]);
            vec![x.matmul(&x), fast::rms_norm(&x, None, 1e-5)]
        });
    }
}

#[test]
fn packed_weights() {
    let Some(gpu) = device() else { return };
    let mut quants: Vec<Quant> = Vec::new();
    for bits in [1, 2, 3, 4, 5, 6, 8] {
        quants.extend([32, 64, 128].map(|group| Quant::affine(group, bits)));
    }
    quants.extend([QuantMode::Mxfp4, QuantMode::Mxfp8, QuantMode::Nvfp4].map(Quant::new));
    for quant in quants {
        for dtype in FLOATS {
            let name = format!("{quant:?} {dtype}");
            // Packing divides, and a rounded quotient may move a code: compared by value.
            let step = 9. / ((1 << quant.bits) - 1) as f32;
            check(gpu, &format!("pack {name}"), Within(8., 1.1 * step), || {
                let packed = ops::quantize(&sample(dtype, &[6, 256], 149), quant);
                vec![packed.dequantize(dtype)]
            });
            let packed = with_stream(Device::cpu(), || {
                let q = ops::quantize(&sample(dtype, &[6, 256], 149), quant);
                let codes = q.weight.to_vec::<u32>().unwrap();
                (codes, values(&q.scales), q.biases.as_ref().map(values))
            });
            let floats = |v: &Values| match v {
                Values::Floats(v) => {
                    let groups = v.len() as i32 / 6;
                    Array::from_slice(v, [6, groups]).astype(dtype)
                }
                Values::Bytes(v) => Array::from_slice(v, [6, v.len() as i32 / 6]),
            };
            // CUDA's block kernels round weights to a half type, as Metal's.
            let near = match product(gpu, dtype) {
                Within(ulps, near) => Within(ulps, near.max(16. * spacing(dtype))),
            };
            check(gpu, &name, near, || {
                let codes = Array::from_slice(&packed.0, [6, packed.0.len() as i32 / 6]);
                let (scales, biases) = (floats(&packed.1), packed.2.as_ref().map(floats));
                let q = nuvec_core::Quantized::new(codes, scales, biases, quant);
                let mut out = vec![q.dequantize(dtype)];
                for rows in [1, 40] {
                    let x = sample(dtype, &[rows, 256], 151);
                    out.push(ops::quantized_matmul(&x, &q, true));
                    out.push(ops::quantized_matmul(
                        &sample(dtype, &[2, rows, 6], 157),
                        &q,
                        false,
                    ));
                }
                // Three experts of two outputs, for rows in any order and sorted by expert.
                let split = |a: &Array| a.reshape([3, 2, -1]);
                let experts = nuvec_core::Quantized::new(
                    split(&q.weight),
                    split(&q.scales),
                    q.biases.as_ref().map(split),
                    quant,
                );
                for rows in [5usize, 100] {
                    let x = sample(dtype, &[rows, 1, 256], 151);
                    for sorted in [false, true] {
                        let ids: Vec<u32> = (0..rows)
                            .map(|i| (if sorted { i * 3 / rows } else { i * 7 % 3 }) as u32)
                            .collect();
                        let ids = Array::from_slice(&ids, [rows as i32]);
                        let options = nuvec_core::GatherQmm::default().sorted_indices(sorted);
                        out.push(x.gather_qmm(&experts, None, Some(&ids), options));
                    }
                    let (from, ids) = (ops::arange(0, 6, 1), ops::arange(0, 6, 1));
                    let [from, ids] = [from.remainder(5), ids.remainder(3)]
                        .map(|a| a.astype(DType::U32).reshape([2, 3]));
                    let options = nuvec_core::GatherQmm::default();
                    out.push(x.gather_qmm(&experts, Some(&from), Some(&ids), options));
                }
                out
            });
        }
    }
}

#[test]
fn generated_arrays() {
    let Some(gpu) = device() else { return };
    for dtype in [&INTEGERS[..], &FLOATS].concat() {
        check(gpu, &format!("arange {dtype}"), EXACT, || {
            vec![ops::arange(3., 120., 3.).astype(dtype), {
                let op = Primitive::Arange {
                    start: 1.25f64.to_bits(),
                    step: 0.75f64.to_bits(),
                    len: 150,
                    dtype,
                };
                one(op, &[]).swap_remove(0)
            }]
        });
    }
    for (width, n) in [(4, 77), (2, 77), (1, 77), (4, 5000), (1, 3)] {
        check(gpu, &format!("bits {width} {n}"), EXACT, || {
            let keys = Array::from_slice(&[1u32, 2, 3, 4, 5, 6], [3, 2]);
            let op = Primitive::RandomBits {
                shape: vec![n],
                width,
            };
            one(op, &[keys])
        });
    }
    check(gpu, "fp8", EXACT, || {
        let codes: Vec<u8> = (0..=255).collect();
        let mut out = vec![ops::to_fp8(&(sample(DType::F32, &[4096], 163) * 120f32))];
        out.extend(FLOATS.map(|d| ops::from_fp8(&Array::from_slice(&codes, [256]), d)));
        out
    });
    check(gpu, "group starts", EXACT, || {
        let ids = Array::from_slice(&[0u32, 0, 2, 2, 5, 5], [6]);
        one(Primitive::SortedOffsets { groups: 7 }, &[ids])
    });
}

#[test]
fn fused_graphs() {
    let Some(gpu) = device() else { return };
    use FusedRef::{Constant, Input, Step};
    for dtype in FLOATS {
        let half = match dtype {
            DType::F16 => u64::from(f16::from_f32(0.5).to_bits()),
            DType::BF16 => u64::from(bf16::from_f32(0.5).to_bits()),
            _ => u64::from(0.5f32.to_bits()),
        };
        let steps = vec![
            (
                Primitive::Binary(BinaryOp::Multiply),
                vec![Input(0), Constant(0)],
            ),
            (Primitive::Unary(UnaryOp::Tanh), vec![Step(0)]),
            (Primitive::Binary(BinaryOp::Less), vec![Step(1), Input(1)]),
            (Primitive::Select, vec![Step(2), Step(1), Input(1)]),
            (Primitive::AsType(DType::I32), vec![Step(0)]),
        ];
        let graph =
            Fused::with_constants(&[dtype; 2], &[(dtype, half)], steps, &[3, 4, 2]).unwrap();
        for layout in 0..6 {
            check(
                gpu,
                &format!("fused {dtype} {layout}"),
                Within(4., 1e-6),
                || {
                    let inputs = [
                        laid_out(dtype, layout, 167),
                        laid_out(dtype, layout + 1, 173),
                    ];
                    one(Primitive::Compiled(graph.clone()), &inputs)
                },
            );
        }
    }
}

/// Gradients of a small network, whose backward pass uses most kinds of operations.
#[test]
fn gradients() {
    let Some(gpu) = device() else { return };
    for dtype in FLOATS {
        check(
            gpu,
            &format!("gradient {dtype}"),
            Within(32., 512. * spacing(dtype)),
            || {
                let x = sample(dtype, &[2, 9, 32], 179);
                let w = sample(dtype, &[32, 32], 181) * 0.1f32;
                let ids = Array::from_slice(&[1, 3, 3, 0], [4]);
                let loss = |w: &Array| {
                    let h = x.matmul(w).tanh();
                    let h = fast::rms_norm(&h, None, 1e-5);
                    let q = h.reshape([2, 9, 2, 16]).transpose([0, 2, 1, 3]);
                    let options = fast::AttentionOptions::causal();
                    let y = fast::scaled_dot_product_attention(&q, &q, &q, 0.25, &options);
                    let y = y.take(&ids, 2).softmax(-1);
                    Ok((&y * &y).sum(..) + h.max(1).logsumexp(..))
                };
                let (value, grad) = nuvec_core::value_and_grad(loss)(&w).unwrap();
                vec![value, grad]
            },
        );
    }
}

/// Fused operations that CUDA composes from others.
#[test]
fn composed_operations() {
    let Some(gpu) = device() else { return };
    for dtype in FLOATS {
        let near = Within(32., 512. * spacing(dtype));
        check(gpu, &format!("attention {dtype}"), near, || {
            let part = |seed, heads, n| sample(dtype, &[2, heads, n, 32], seed);
            let (q, k, v) = (part(191, 4, 12), part(193, 2, 40), part(197, 2, 40));
            let mask = sample(DType::Bool, &[12, 40], 199);
            let sinks = sample(dtype, &[4], 211);
            let options = [
                fast::AttentionOptions::default(),
                fast::AttentionOptions::causal(),
                fast::AttentionOptions::causal().window(8),
                fast::AttentionOptions::causal().sinks(&sinks),
                fast::AttentionOptions::default().mask(&mask),
            ];
            let run = |o| fast::scaled_dot_product_attention(&q, &k, &v, 0.17, o);
            options.iter().map(run).collect()
        });
        check(gpu, &format!("norms and rotations {dtype}"), near, || {
            let x = sample(dtype, &[2, 4, 9, 32], 223);
            let ones = ops::ones([32], dtype);
            vec![
                fast::layer_norm(&x, Some(&ones), None, 1e-5),
                fast::rms_norm(&x, Some(&ones), 1e-5),
                fast::rope(&x, 32, false, Some(1e4), 1., &Array::from(3), None),
                fast::rope(&x, 16, true, Some(1e4), 0.5, &Array::from(0), None),
                x.softmax(-1),
                x.softmax(1),
                x.logsumexp(-1),
            ]
        });
    }
}

/// Attention with windows and sinks at a head width that has its own kernels, for one query, a
/// few and a prompt.
#[test]
fn windows_and_sinks() {
    let Some(gpu) = device() else { return };
    for (dtype, n) in FLOATS.into_iter().flat_map(|t| [1, 5, 40].map(|n| (t, n))) {
        let near = Within(32., 512. * spacing(dtype));
        check(gpu, &format!("{n} queries {dtype}"), near, || {
            let part = |seed, heads, n| sample(dtype, &[2, heads, n, 64], seed);
            let (q, k, v) = (part(227, 4, n), part(229, 2, 70), part(233, 2, 70));
            let sinks = sample(dtype, &[4], 239);
            let causal = fast::AttentionOptions::causal;
            let options = [
                causal().window(3),
                causal().window(48),
                causal().sinks(&sinks),
                causal().window(20).sinks(&sinks),
                fast::AttentionOptions::default().sinks(&sinks),
            ];
            let run = |o| fast::scaled_dot_product_attention(&q, &k, &v, 0.17, o);
            options.iter().map(run).collect()
        });
    }
}

/// Rotations with given wavelengths, with and without a norm and a cache.
#[test]
fn custom_wavelengths() {
    let Some(gpu) = device() else { return };
    for dtype in FLOATS {
        let near = Within(32., 512. * spacing(dtype));
        check(gpu, &format!("wavelengths {dtype}"), near, || {
            let x = sample(dtype, &[2, 3, 7, 64], 241);
            let w = sample(dtype, &[64], 251);
            let cache = sample(dtype, &[2, 3, 16, 64], 257);
            let freqs: Vec<f32> = (0..32).map(|i| 1.3f32.powi(i)).collect();
            let freqs = Array::from_slice(&freqs, [32]);
            let at = Array::from(3);
            let rotation = fast::Rotation {
                dims: 64,
                traditional: false,
                base: None,
                scale: 0.5,
                freqs: Some(&freqs),
            };
            vec![
                fast::rope(&x, 64, false, None, 0.5, &at, Some(&freqs)),
                fast::rope(&x, 64, true, None, 1., &at, Some(&freqs)),
                fast::norm_rope(&x, None, rotation, 3, None),
                fast::norm_rope(&x, Some((&w, 1e-6)), rotation, 3, Some(&cache)),
            ]
        });
    }
}

/// The largest scores of each row, with ties, NaN, infinities and both zeros, and sums of rows
/// by their weights.
#[test]
fn routes_to_experts() {
    let Some(gpu) = device() else { return };
    for (dtype, n) in FLOATS
        .into_iter()
        .flat_map(|t| [1, 5, 8, 60, 128, 1000].map(|n| (t, n)))
    {
        for k in [1, 4, 8, n].into_iter().filter(|&k| k <= n) {
            let near = Within(8., 1e-6);
            check(gpu, &format!("{k} of {n} {dtype}"), near, || {
                // Shares, as a softmax gives, with repeats.
                let x = noise(5 * n, 263)
                    .into_iter()
                    .map(|x| (x.abs() * 64.).round() + 1.);
                let x = Array::from_slice(&x.collect::<Vec<_>>(), [5, n]).astype(dtype);
                let mut odd = noise(2 * n, 269);
                for (i, x) in odd.iter_mut().enumerate() {
                    let special = [f32::NAN, 0., -0., f32::INFINITY, f32::NEG_INFINITY];
                    if i % 3 == 0 {
                        *x = special[i / 3 % 5];
                    }
                }
                let odd = Array::from_slice(&odd, [2, 1, n]).astype(dtype);
                let (top, shares) = fast::moe_route(&x, k as i32, k <= 64);
                let (last, scores) = fast::moe_route(&odd, k as i32, false);
                vec![top, shares, last, scores]
            });
        }
    }
    for (dtype, k) in FLOATS
        .into_iter()
        .flat_map(|t| [1, 4, 8, 31].map(|k| (t, k)))
    {
        // The composition rounds each product, of up to 16, to the type.
        let Within(ulps, off) = product(gpu, dtype);
        let near = Within(ulps, off.max(16. * spacing(dtype)));
        check(gpu, &format!("sum of {k} {dtype}"), near, || {
            let (x, w) = (
                sample(dtype, &[3, 2, k, 65], 271),
                sample(dtype, &[3, 2, k], 277),
            );
            vec![fast::weighted_sum(&x, &w)]
        });
    }
}

/// A sum and its norm: rows within a block's threads, and with whole and partial laps of them.
#[test]
fn residual_norms() {
    let Some(gpu) = device() else { return };
    for (dtype, n) in FLOATS
        .into_iter()
        .flat_map(|t| [7, 256, 1000, 2048, 2305, 4500].map(|n| (t, n)))
    {
        let near = Within(8., 64. * spacing(dtype));
        check(gpu, &format!("{n} features {dtype}"), near, || {
            let part = |seed| sample(dtype, &[2, 3, n], seed);
            let (x, r, w) = (part(281), part(283), sample(dtype, &[n], 293));
            let (sums, y) = fast::add_rms_norm(&x, &r, Some(&w), 1e-6);
            let (_, plain) = fast::add_rms_norm(&x, &r, None, 1e-6);
            vec![sums, y, plain]
        });
    }
}

/// The same keys give the same numbers on every device.
#[test]
fn random_numbers() {
    let Some(gpu) = device() else { return };
    use nuvec_core::random;
    for dtype in FLOATS {
        let near = Within(8., 8. * spacing(dtype));
        check(gpu, &format!("random {dtype}"), near, || {
            let [a, b, c, d] = random::split_n(&random::key(311));
            let logits = random::uniform(-1., 1., [64, 9], dtype, &a);
            vec![
                random::normal([65, 3], dtype, 0.5, 2., &b),
                random::gumbel([33], dtype, &c),
                random::categorical(&logits, -1, &d),
                random::randint(-7, 90, [41], DType::I32, &a),
                random::bernoulli(0.3, [70], &b),
                random::bits([5], 2, &c),
                logits,
            ]
        });
    }
}
