//! Element-wise operations against MLX: every float16 and bfloat16 bit pattern through each
//! unary op, 2^20 pairs through each binary op, and 2^20 float32 patterns, compared by hashes
//! of MLX's outputs (`scripts/fixtures/elementwise_fixtures.py`, `fixtures/elementwise.txt`).

mod common;

#[path = "elementwise/cpu.rs"]
mod cpu;

use std::collections::BTreeMap;

use nuvec_core::{Array, DType, Device, Stream, fast, ops, with_stream};

const FIXTURE: &str = include_str!("fixtures/elementwise.txt");

fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        h = (h ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The output's bits with NaNs canonical, hashed in `chunks` parts as numpy's
/// `array_split` divides them.
fn canonical_words(out: &Array, dtype: DType) -> Vec<u32> {
    let is_nan = out.not_equal(out).to_vec::<bool>().expect("NaNs");
    let words: Vec<u32> = if dtype == DType::F32 {
        out.view(DType::U32).to_vec::<u32>().expect("bits")
    } else {
        let bits = out.view(DType::U16).to_vec::<u16>().expect("bits");
        bits.into_iter().map(u32::from).collect()
    };
    let nan = match dtype {
        DType::F16 => 0x7e00,
        DType::BF16 => 0x7fc0,
        _ => 0x7fc0_0000,
    };
    words
        .into_iter()
        .zip(is_nan)
        .map(|(w, n)| if n { nan } else { w })
        .collect()
}

fn hashes(out: &Array, dtype: DType, chunks: usize) -> Vec<u64> {
    let words = canonical_words(out, dtype);
    let width = if dtype == DType::F32 { 4 } else { 2 };
    let (size, extra) = (words.len() / chunks, words.len() % chunks);
    let mut at = 0;
    (0..chunks)
        .map(|c| {
            let n = size + usize::from(c < extra);
            let part = &words[at..at + n];
            at += n;
            fnv(part
                .iter()
                .flat_map(|w| w.to_le_bytes().into_iter().take(width)))
        })
        .collect()
}

/// The unary inputs and the binary pairs as arrays of `dtype` (the generator's).
fn inputs(dtype: DType) -> (Array, Array, Array) {
    let n = 1u64 << 20;
    if dtype == DType::F32 {
        let x: Vec<u32> = (0..n)
            .map(|i| ((i * 2_654_435_761) & 0xffff_ffff) as u32)
            .collect();
        let y: Vec<u32> = x
            .iter()
            .map(|&x| ((u64::from(x) * 40503 + 12345) & 0xffff_ffff) as u32)
            .collect();
        let a = Array::from_slice(&x, [x.len() as i32]).view(dtype);
        let b = Array::from_slice(&y, [y.len() as i32]).view(dtype);
        return (a.clone(), a, b);
    }
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let (x, y): (Vec<u16>, Vec<u16>) = (0..n)
        .map(|i| {
            (
                (i & 0xffff) as u16,
                (((i * 40503 + 12345) >> 4) & 0xffff) as u16,
            )
        })
        .unzip();
    (
        Array::from_slice(&all, [all.len() as i32]).view(dtype),
        Array::from_slice(&x, [x.len() as i32]).view(dtype),
        Array::from_slice(&y, [y.len() as i32]).view(dtype),
    )
}

/// The generator's `values(n, start)`: `((i · 2654435761 mod 2^32) >> 8) · 2^-21 − 4`.
fn values(n: usize, start: u64) -> Array {
    let v: Vec<f32> = (start..start + n as u64)
        .map(|i| (((i * 2_654_435_761) & 0xffff_ffff) >> 8) as f32 * 2f32.powi(-21) - 4.0)
        .collect();
    Array::from_slice(&v, [n as i32])
}

/// The generator's fused and reduction cases.
fn fused(op: &str, dt: DType) -> Array {
    let x = values(32 * 4096, 0).reshape([32, 4096]).astype(dt);
    let w = values(4096, 7).multiply(0.25).add(1.0).astype(dt);
    let b = values(4096, 13).multiply(0.1).astype(dt);
    match op {
        "rms_norm" => fast::rms_norm(&x, &w, 1e-6),
        "layer_norm" => fast::layer_norm(&x, &w, &b, 1e-5),
        "rope" => fast::rope(
            &x.reshape([1, 16, 64, 128]),
            64,
            false,
            Some(10000.0),
            1.0,
            &Array::from(7i32),
            None,
        ),
        "rope_traditional" => fast::rope(
            &x.reshape([1, 16, 64, 128]),
            128,
            true,
            Some(1e6),
            1.0,
            &Array::from(300i32),
            None,
        ),
        "softmax" => x.softmax(-1),
        "logsumexp" => x.logsumexp(-1),
        "sum" => x.sum(-1),
        "mean" => x.mean(-1),
        "max" => x.max(-1),
        "cumsum" => x.cumsum(-1),
        "logcumsumexp" => x.logcumsumexp(-1),
        "hadamard" => ops::hadamard_transform(&x.reshape([128, 1024]), None),
        "sum_columns" => x.reshape([4096, 32]).sum(0),
        "sum_long_columns" => values(1100 * 32, 0).reshape([1100, 32]).astype(dt).sum(0),
        "conv_depthwise" => x.reshape([1, 256, 512]).conv1d(
            &values(512 * 4, 3)
                .multiply(0.5)
                .reshape([512, 4, 1])
                .astype(dt),
            1,
            0,
            1,
            512,
        ),
        _ => panic!("unknown fused op {op}"),
    }
}

fn unary(op: &str, x: &Array) -> Array {
    match op {
        "abs" => x.abs(),
        "arccos" => x.arccos(),
        "arccosh" => x.arccosh(),
        "arcsin" => x.arcsin(),
        "arcsinh" => x.arcsinh(),
        "arctan" => x.arctan(),
        "arctanh" => x.arctanh(),
        "ceil" => x.ceil(),
        "cos" => x.cos(),
        "cosh" => x.cosh(),
        "erf" => x.erf(),
        "erfinv" => x.erfinv(),
        "exp" => x.exp(),
        "expm1" => x.expm1(),
        "floor" => x.floor(),
        "log" => x.log(),
        "log2" => x.log2(),
        "log10" => x.log10(),
        "log1p" => x.log1p(),
        "negative" => x.negative(),
        "round" => x.round(0),
        "sigmoid" => x.sigmoid(),
        "sign" => x.sign(),
        "sin" => x.sin(),
        "sinh" => x.sinh(),
        "square" => x.square(),
        "sqrt" => x.sqrt(),
        "rsqrt" => x.rsqrt(),
        "tan" => x.tan(),
        "tanh" => x.tanh(),
        _ => panic!("unknown unary op {op}"),
    }
}

fn binary(op: &str, x: &Array, y: &Array) -> Array {
    match op {
        "add" => x.add(y),
        "subtract" => x.subtract(y),
        "multiply" => x.multiply(y),
        "divide" => x.divide(y),
        "floor_divide" => x.floor_divide(y),
        "remainder" => x.remainder(y),
        "logaddexp" => x.logaddexp(y),
        "maximum" => x.maximum(y),
        "minimum" => x.minimum(y),
        "power" => x.power(y),
        "arctan2" => x.arctan2(y),
        _ => panic!("unknown binary op {op}"),
    }
}

fn dtype_from_name(name: &str) -> DType {
    match name {
        "float16" => DType::F16,
        "bfloat16" => DType::BF16,
        "float32" => DType::F32,
        _ => panic!("unknown fixture dtype {name}"),
    }
}

type Differences<'a> = BTreeMap<(&'a str, &'a str), Vec<usize>>;

fn compare_fixture(device: &str) -> Differences<'static> {
    let mut lines = FIXTURE.lines();
    assert_eq!(lines.next(), Some("# mlx=0.33.0 chunks=16"));
    let on = if device == "gpu" {
        Device::gpu(0)
    } else {
        Device::cpu()
    };
    let mut rows = BTreeMap::new();
    for line in lines {
        let mut parts = line.split_whitespace();
        let dev = parts.next().expect("device");
        let name = parts.next().expect("dtype");
        let op = parts.next().expect("op");
        if dev != device {
            continue;
        }
        let want = parts
            .map(|h| h.parse().expect("hash"))
            .collect::<Vec<u64>>();
        assert_eq!(want.len(), 16, "{dev} {name} {op}: hash count");
        let dtype = dtype_from_name(name);
        let got = with_stream(on, || {
            let out = if let Some(f) = op.strip_prefix("fast:") {
                fused(f, dtype)
            } else {
                let (u, x, y) = inputs(dtype);
                if op_is_binary(op) {
                    binary(op, &x, &y)
                } else {
                    unary(op, &u)
                }
            };
            hashes(&out, dtype, 16)
        });
        let bad = (0..16).filter(|&c| got[c] != want[c]).collect();
        assert!(
            rows.insert((name, op), bad).is_none(),
            "duplicate {dev} {name} {op}"
        );
    }
    assert_eq!(rows.len(), 168, "{device} case count");
    rows
}

fn differing(device: &str) -> (usize, Vec<String>) {
    let rows = compare_fixture(device);
    let failures = rows
        .iter()
        .filter(|(_, chunks)| !chunks.is_empty())
        .map(|((dtype, op), chunks)| format!("{device} {dtype} {op}: chunks {chunks:?} differ"))
        .collect();
    (rows.len(), failures)
}

#[test]
#[cfg_attr(miri, ignore = "millions of elements")]
fn gpu_elementwise_ops_equal_mlx_exhaustively() {
    if common::require_gpu().is_none() {
        return;
    }
    // The fixture is MLX on Apple GPUs. A virtual machine's paravirtual device (GitHub's
    // macOS runners) flushes subnormals and has its own math library, for MLX as for nuvec.
    let architecture = nuvec_gpu::Device::shared().map(|d| d.info().architecture.clone());
    if !architecture
        .as_deref()
        .is_some_and(|a| a.starts_with("applegpu"))
    {
        eprintln!("skipped: {architecture:?} is not an Apple GPU");
        return;
    }
    let (checked, failures) = differing("gpu");
    assert!(
        failures.is_empty(),
        "{} of {checked} GPU cases differ from MLX:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// MLX's CPU computes half precision with Accelerate's vector math; nuvec's CPU meets
/// MLX's tolerance there, not its bits. Lists the cases that differ.
#[test]
#[ignore = "reports the CPU cases that differ from MLX's bits"]
fn cpu_elementwise_ops_against_mlx() {
    let (checked, failures) = differing("cpu");
    println!(
        "{} of {checked} CPU cases differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn op_is_binary(op: &str) -> bool {
    matches!(
        op,
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "floor_divide"
            | "remainder"
            | "logaddexp"
            | "maximum"
            | "minimum"
            | "power"
            | "arctan2"
    )
}

/// Strided views (permuted, offset, broadcast; three to five dimensions, rows of odd length,
/// below and above 2^16 elements) give the CPU's bits through every general-layout kernel:
/// unary, binary, select, copy, cast and FP8.
#[test]
fn strided_layouts_equal_the_cpu() {
    if common::require_gpu().is_none() {
        return;
    }
    let layouts: [(&[i32], &[usize]); 4] = [
        (&[3, 5, 7, 9], &[2, 0, 3, 1]),
        (&[2, 3, 4, 5, 7], &[4, 2, 0, 1, 3]),
        (&[4, 37, 3, 151], &[0, 2, 3, 1]),
        (&[2, 9, 61, 67], &[3, 1, 2, 0]),
    ];
    let run = |device: Device| -> Vec<Vec<u8>> {
        with_stream(Stream::default_for(device), || {
            let mut out = Vec::new();
            for (shape, perm) in layouts {
                let n: i32 = shape.iter().product();
                let base = |start: u64| {
                    let flat = values(n as usize + 3, start);
                    let flat = flat.i(3..);
                    ops::transpose(&ops::reshape(&flat, shape), perm)
                };
                let (x, y) = (base(0), base(7));
                // A row broadcast across the leading dimensions.
                let row =
                    ops::broadcast_to(&values(*x.shape().last().unwrap() as usize, 11), x.shape());
                let half = x.astype(DType::F16);
                for a in [
                    -&x,
                    &x * &y,
                    &x + &row,
                    ops::where_(x.greater(&y), &x, &row),
                    ops::flatten(&x, 0, -1),
                    x.astype(DType::BF16),
                    half.clone(),
                    half.swapaxes(0, 1).astype(DType::F32),
                    ops::to_fp8(&x),
                    ops::from_fp8(
                        &ops::to_fp8(&ops::flatten(&x, 0, -1))
                            .reshape(x.shape())
                            .swapaxes(1, 2),
                        DType::F32,
                    ),
                ] {
                    out.push(a.view(DType::U8).to_vec::<u8>().unwrap());
                }
            }
            out
        })
    };
    let (cpu, gpu) = (run(Device::cpu()), run(Device::gpu(0)));
    for (k, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        assert!(c == g, "case {k} differs from the CPU");
    }
}
