//! Transport for the same lazy arrays, layers and reverse pass as native Nuvec.
use nuvec::{Array, Error, Result, value_and_grad_flat};
use nuvec_nn::losses::{Reduction, mse_loss};
use nuvec_nn::{Linear, gelu, relu};
use std::cell::RefCell;

const MAX_VALUES: usize = 1 << 24;
const MAX_NODES: usize = 65536;

#[derive(Default)]
struct Graph {
    data: Vec<f32>,
    instructions: Vec<[usize; 4]>,
    attention: Vec<Attention>,
    layouts: Vec<[i32; 8]>,
}

struct Attention {
    value: usize,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    causal: bool,
}

thread_local! { static GRAPH: RefCell<Graph> = RefCell::default(); }

#[unsafe(no_mangle)]
pub extern "C" fn reserve(len: usize) -> usize {
    GRAPH.with_borrow_mut(|g| {
        g.instructions.clear();
        g.attention.clear();
        g.layouts.clear();
        g.data.clear();
        if len == 0 || len > MAX_VALUES || g.data.try_reserve_exact(len).is_err() {
            return 0;
        }
        g.data.resize(len, 0.);
        g.data.as_mut_ptr() as usize
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn push(op: usize, a: usize, b: usize, c: usize) -> bool {
    GRAPH.with_borrow_mut(|g| {
        if g.instructions.len() >= MAX_NODES || !matches!(op, 0..=15 | 18..=25) {
            return false;
        }
        g.instructions.push([op, a, b, c]);
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn push_layout(
    input: usize,
    axes: usize,
    d0: i32,
    d1: i32,
    d2: i32,
    d3: i32,
    d4: i32,
    d5: i32,
    d6: i32,
    d7: i32,
) -> bool {
    GRAPH.with_borrow_mut(|g| {
        let n = g.instructions.len();
        if n >= MAX_NODES || input >= n {
            return false;
        }
        g.instructions.push([17, input, axes, g.layouts.len()]);
        g.layouts.push([d0, d1, d2, d3, d4, d5, d6, d7]);
        true
    })
}

// Zero-padded dimensions. Each nibble is a one-based source axis.
// A zero permutation denotes reshape, including reshape to a scalar.
fn layout(x: &Array, dims: &[i32; 8], mut axes: usize) -> Result<Array> {
    let rank = dims.iter().position(|&n| n == 0).unwrap_or(8);
    if dims[rank..].iter().any(|&n| n != 0) {
        return Err(invalid());
    }
    let shape = &dims[..rank];
    let mut count = 1usize;
    for &d in shape {
        if d <= 0 {
            return Err(invalid());
        }
        count = count
            .checked_mul(d as usize)
            .filter(|&n| n <= MAX_VALUES)
            .ok_or_else(invalid)?;
    }
    if count != x.size() {
        return Err(invalid());
    }
    let mut width = shape.last().copied().unwrap_or(1);
    let y = if axes == 0 {
        x.clone()
    } else {
        let mut order = [0usize; 8];
        let mut seen = 0usize;
        for axis in &mut order[..rank] {
            *axis = (axes & 15).wrapping_sub(1);
            if *axis >= rank || seen & (1 << *axis) != 0 {
                return Err(invalid());
            }
            seen |= 1 << *axis;
            axes >>= 4;
            width = shape[*axis];
        }
        if axes != 0 {
            return Err(invalid());
        }
        x.reshape(shape).transpose(&order[..rank])
    };
    Ok(if rank < 2 {
        y.reshape(shape)
    } else {
        y.reshape([count as i32 / width, width])
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn push_attention(
    q: usize,
    k: usize,
    v: usize,
    batch: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    causal: u32,
) -> bool {
    GRAPH.with_borrow_mut(|g| {
        let n = g.instructions.len();
        if n >= MAX_NODES
            || q.max(k).max(v) >= n
            || batch == 0
            || heads == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !scale.is_finite()
            || causal > 1
        {
            return false;
        }
        g.instructions.push([16, q, k, g.attention.len()]);
        g.attention.push(Attention {
            value: v,
            batch,
            heads,
            kv_heads,
            scale,
            causal: causal != 0,
        });
        true
    })
}

impl Attention {
    fn restore(&self, x: &Array, heads: usize) -> Result<Array> {
        let [rows, width] = *x.shape() else {
            return Err(invalid());
        };
        let groups = self.batch.checked_mul(heads).ok_or_else(invalid)?;
        if groups > rows as usize || !(rows as usize).is_multiple_of(groups) {
            return Err(invalid());
        }
        x.reshape([self.batch as i32, heads as i32, rows / groups as i32, width])
            .check()
    }
}

fn invalid() -> Error {
    Error::InvalidArgument("Invalid Wasm graph".into())
}

impl Graph {
    fn build(
        &self,
        nodes: &mut Vec<Array>,
        end: usize,
        (mut work, mut total): (usize, usize),
    ) -> Result<(usize, usize)> {
        for &[op, a, b, c] in &self.instructions[nodes.len()..end] {
            let at = |i| nodes.get(i).ok_or_else(invalid);
            if matches!(op, 4 | 8) {
                let x = at(a)?;
                let weight = at(b)?;
                if !(1..=2).contains(&x.ndim()) || weight.shape().len() != 2 {
                    return Err(invalid());
                }
                let width = weight.shape()[usize::from(op == 4)] as usize;
                work = x
                    .size()
                    .checked_mul(width)
                    .and_then(|cost| work.checked_add(cost))
                    .filter(|cost| *cost <= 1 << 30)
                    .ok_or_else(invalid)?;
            }
            let y = match op {
                0 => {
                    if b == 0 && c != 0 {
                        return Err(invalid());
                    }
                    let shape = [b, c];
                    let rank = if b == 0 {
                        0
                    } else if c == 0 {
                        1
                    } else {
                        2
                    };
                    let len = b.max(1).checked_mul(c.max(1)).ok_or_else(invalid)?;
                    let data = self
                        .data
                        .get(a..)
                        .and_then(|v| v.get(..len))
                        .ok_or_else(invalid)?;
                    Array::from_slice(data, &shape[..rank])
                }
                25 => {
                    let x = at(a & 0xffff)?;
                    let &[rows, width] = x.shape() else {
                        return Err(invalid());
                    };
                    let length = (a >> 16) + 1;
                    let offset = b & 0x7fff_ffff;
                    let base = f32::from_bits(c as u32);
                    if width <= 0
                        || width % 2 != 0
                        || !(rows as usize).is_multiple_of(length)
                        || offset + length > 1 << 24
                        || !base.is_finite()
                        || base < 1.
                    {
                        return Err(invalid());
                    }
                    let heads = x.reshape([rows / length as i32, length as i32, width]);
                    nuvec::fast::rope(
                        &heads,
                        width,
                        b >> 31 != 0,
                        Some(base),
                        1.,
                        &Array::from(offset as i32),
                        None,
                    )
                    .reshape([rows, width])
                }
                1 => at(a)?.add(at(b)?),
                2 => at(a)?.multiply(at(b)?),
                3 => at(a)?.sum(..),
                4 => at(a)?.matmul(at(b)?),
                5 => relu(at(a)?),
                6 => gelu(at(a)?),
                7 => at(a)?.softmax(-1),
                // Use the differentiable Rust composition without linking the native graph compiler.
                24 if at(a)?.shape() == at(b)?.shape() => nuvec_nn::silu(at(a)?).multiply(at(b)?),
                8 => Linear::from_weights(
                    at(b)?.clone(),
                    if c == 0 {
                        None
                    } else {
                        Some(at(c - 1)?.clone())
                    },
                )?
                .forward(at(a)?),
                9 => mse_loss(at(a)?, at(b)?, Reduction::Mean).check()?,
                10 => at(a)?.subtract(at(b)?),
                11 => at(a)?.divide(at(b)?),
                12 => at(a)?.mean(..),
                14 | 15 => {
                    // One-based references fit in 16 bits because both precede this step.
                    let param = |id: usize| id.checked_sub(1).map(at).transpose();
                    let weight = param(b & 0xffff)?;
                    let bias = param(b >> 16)?;
                    let eps = f32::from_bits(c as u32);
                    if !eps.is_finite() || eps <= 0. || (op == 14 && bias.is_some()) {
                        return Err(invalid());
                    }
                    if op == 14 {
                        nuvec::fast::rms_norm(at(a)?, weight, eps)
                    } else {
                        nuvec::fast::layer_norm(at(a)?, weight, bias, eps)
                    }
                }
                16 => {
                    let spec = self.attention.get(c).ok_or_else(invalid)?;
                    let q = spec.restore(at(a)?, spec.heads)?;
                    let k = spec.restore(at(b)?, spec.kv_heads)?;
                    let v = spec.restore(at(spec.value)?, spec.kv_heads)?;
                    let rows = at(a)?.shape()[0];
                    let scores = (rows as usize)
                        .checked_mul(k.shape()[2] as usize)
                        .ok_or_else(invalid)?;
                    total = total
                        .checked_add(scores)
                        .filter(|n| *n <= MAX_VALUES)
                        .ok_or_else(invalid)?;
                    let width = (q.shape()[3] + v.shape()[3]) as usize;
                    work = scores
                        .checked_mul(width)
                        .and_then(|n| work.checked_add(n))
                        .filter(|n| *n <= 1 << 30)
                        .ok_or_else(invalid)?;
                    let options = if spec.causal {
                        nuvec::fast::AttentionOptions::causal()
                    } else {
                        Default::default()
                    };
                    nuvec::fast::scaled_dot_product_attention(&q, &k, &v, spec.scale, &options)
                        .reshape([rows, v.shape()[3]])
                }
                17 => layout(at(a)?, self.layouts.get(c).ok_or_else(invalid)?, b)?,
                _ => return Err(invalid()),
            }
            .check()?;
            total = total
                .checked_add(y.size())
                .filter(|n| *n <= MAX_VALUES)
                .ok_or_else(invalid)?;
            nodes.push(y);
        }
        Ok((work, total))
    }

    fn evaluate(&self, start: usize, expected: usize, output: usize) -> Result<Vec<f32>> {
        let n = self.instructions.len();
        if output >= n || start >= n || expected > MAX_VALUES + 1 {
            return Err(invalid());
        }
        let mut prefix = Vec::with_capacity(n);
        if start == 0 {
            self.build(&mut prefix, n, (0, 0))?;
            if prefix[output].size() != expected {
                return Err(invalid());
            }
            return prefix[output].to_vec::<f32>();
        }
        // Scores count toward the budget even though they are not graph outputs.
        let (work, mut total) = self.build(&mut prefix, start, (0, 0))?;
        // Consecutive argument slots refer only to the already built prefix.
        let mut inputs = Vec::new();
        let mut count = 1usize;
        for &[op, index, _, _] in &self.instructions[start..] {
            if op != 13 {
                break;
            }
            let input = prefix.get(index).ok_or_else(invalid)?;
            count = count
                .checked_add(input.size())
                .filter(|&n| n <= expected)
                .ok_or_else(invalid)?;
            total = total
                .checked_add(input.size())
                .filter(|&n| n <= MAX_VALUES)
                .ok_or_else(invalid)?;
            inputs.push(input.clone());
        }
        if inputs.is_empty() || count != expected {
            return Err(invalid());
        }
        let loss = |tracers: &[Array]| -> Result<Array> {
            let mut nodes = prefix.clone();
            nodes.extend_from_slice(tracers);
            self.build(&mut nodes, n, (work, total))?;
            Ok(nodes[output].clone())
        };
        let indices: Vec<_> = (0..inputs.len()).collect();
        let (value, grads) = value_and_grad_flat(loss, &indices)(&inputs)?;
        let mut out = Vec::with_capacity(count);
        out.push(value.item::<f32>()?);
        for grad in grads {
            out.extend(grad.to_vec::<f32>()?);
        }
        Ok(out)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn run(start: usize, expected: usize, output: usize) -> usize {
    GRAPH.with_borrow_mut(|g| {
        let Ok(out) = g.evaluate(start, expected, output) else {
            return 0;
        };
        if expected != out.len() {
            return 0;
        }
        g.data = out;
        g.data.as_ptr() as usize
    })
}

#[test]
fn rejects_bad_references() {
    assert_eq!(reserve(MAX_VALUES + 1), 0);
    assert_ne!(reserve(1), 0);
    assert!(push(0, 0, 0, 1));
    assert_eq!(run(0, 1, 0), 0);
    assert_ne!(reserve(1), 0);
    assert!(!push(16, 0, 0, 0));
    assert!(push(9, 0, 0, 0));
    assert_eq!(run(0, 1, 0), 0);
    assert_ne!(reserve(1), 0);
    assert!(push(1, 0, 0, 0));
    assert_eq!(run(0, 1, 0), 0);
}

#[test]
fn rejects_bad_argument_slots_and_recovers() {
    assert_ne!(reserve(1), 0);
    assert!(push(0, 0, 0, 0));
    assert!(push(13, 1, 0, 0));
    assert_eq!(run(1, 2, 1), 0); // slot cannot refer to itself
    assert_ne!(reserve(1), 0);
    assert!(push(0, 0, 0, 0));
    assert!(push(13, 0, 0, 0));
    assert_eq!(run(1, 2, 2), 0);
    assert_eq!(run(1, 1, 1), 0);
    assert_eq!(run(1, usize::MAX, 1), 0);
    assert_eq!(run(0, 1, 1), 0);
    assert_ne!(run(1, 2, 1), 0);
}

#[test]
fn normalization_rejects_bad_slots_and_eps() {
    for (op, params, eps) in [
        (14, 2, 1e-5_f32),
        (14, 1 << 16, 1e-5),
        (15, 2 << 16, 1e-5),
        (15, 0, f32::NAN),
        (14, 0, 0.),
    ] {
        assert_ne!(reserve(2), 0);
        assert!(push(0, 0, 2, 0));
        assert!(push(op, 0, params, eps.to_bits() as usize));
        assert_eq!(run(0, 2, 1), 0);
    }
    assert_ne!(reserve(2), 0);
    assert!(push(0, 0, 2, 0));
    assert!(push(15, 0, 0, 1e-5_f32.to_bits() as usize));
    assert_ne!(run(0, 2, 1), 0);
}

#[test]
fn attention_checks_metadata_and_score_limits() {
    assert_ne!(reserve(3), 0);
    assert!(push(0, 0, 3, 1));
    assert!(!push_attention(0, 0, 1, 1, 1, 1, 1., 0));
    assert!(!push_attention(0, 0, 0, 1, 3, 2, 1., 0));
    assert!(!push_attention(0, 0, 0, 1, 1, 1, f32::NAN, 0));
    assert!(!push_attention(0, 0, 0, 1, 1, 1, 1., 2));
    assert!(push_attention(0, 0, 0, 2, 1, 1, 1., 0));
    assert_eq!(run(0, 3, 1), 0);
    for (rows, width) in [(4096, 1), (3072, 64), (3, 1)] {
        assert_ne!(reserve(rows * width), 0);
        assert!(push(0, 0, rows, width));
        assert!(push_attention(0, 0, 0, 1, 1, 1, 1., 1));
        assert_eq!(run(0, rows * width, 1) != 0, rows == 3);
    }
}

#[test]
fn layout_rejects_bad_metadata_and_recovers() {
    for (axes, d0, d1, valid) in [
        (0, 2, 2, false),
        (0, 0, 6, false),
        (0, -1, 6, false),
        (0, i32::MAX, 6, false),
        (0x11, 2, 3, false),
        (0x13, 2, 3, false),
        (0x321, 2, 3, false),
        (0x12, 2, 3, true),
    ] {
        assert_ne!(reserve(6), 0);
        assert!(push(0, 0, 2, 3));
        assert!(!push_layout(1, axes, d0, d1, 0, 0, 0, 0, 0, 0));
        assert!(push_layout(0, axes, d0, d1, 0, 0, 0, 0, 0, 0));
        assert_eq!(run(0, 6, 1) != 0, valid);
    }
}

#[test]
fn gradient_budget_includes_primal_attention_scores() {
    // Each score matrix fits alone. Together they exceed MAX_VALUES.
    assert_ne!(reserve(3000), 0);
    assert!(push(0, 0, 3000, 1));
    assert!(push_attention(0, 0, 0, 1, 1, 1, 1., 0));
    assert!(push(13, 1, 0, 0));
    assert!(push_attention(2, 2, 2, 1, 1, 1, 1., 0));
    assert!(push(3, 3, 0, 0));
    assert_eq!(run(2, 3001, 4), 0);
}

// The input is followed by each layer's words, scales, offsets and optional bias.
// Each instruction is [bias | activation << 1, rows, input width, output width].
#[unsafe(no_mangle)]
pub extern "C" fn affine() -> usize {
    GRAPH.with_borrow_mut(|g| {
        // Softmax has no operands. Its row width comes from the validated final layer.
        let (layers, normalize) = match g.instructions.as_slice() {
            [layers @ .., [7, 0, 0, 0]] => (layers, true),
            layers => (layers, false),
        };
        if !(1..=32).contains(&layers.len()) {
            return 0;
        }
        let [_, rows, first, _] = layers[0];
        let mut width = first;
        let mut work = 1 << 30;
        let mut space = MAX_VALUES - g.data.len();
        let mut end = 0;
        for &[flags, m, k, n] in layers {
            if flags > 5
                || m != rows
                || k != width
                || m == 0
                || n == 0
                || k == 0
                || !k.is_multiple_of(64)
                || m > work / k / n
                || m > space / n
            {
                return 0;
            }
            work -= m * k * n;
            space -= m * n;
            if end == 0 {
                end = m * k;
            }
            let groups = (k / 64) * n;
            let metadata = end + groups * 8;
            end = metadata + groups * 2 + (flags & 1) * n;
            if end > g.data.len() || !g.data[metadata..end].iter().all(|v| v.is_finite()) {
                return 0;
            }
            width = n;
        }
        if end != g.data.len() {
            return 0;
        }

        let (input, mut rest) = g.data.split_at(rows * first);
        let mut previous = None;
        for &[flags, m, k, n] in layers {
            let groups = (k / 64) * n;
            let (words, tail) = rest.split_at(groups * 8);
            let (scales, tail) = tail.split_at(groups);
            let (offsets, tail) = tail.split_at(groups);
            let (bias, tail) = tail.split_at((flags & 1) * n);
            rest = tail;
            let x = previous.as_deref().unwrap_or(input);
            let mut y = vec![0.; m * n];
            let weights = nuvec_cpu::Affine {
                codes: bytemuck::cast_slice(words),
                scales: nuvec_cpu::Factors::F32(scales),
                biases: nuvec_cpu::Factors::F32(offsets),
                group_size: 64,
                bits: 4,
            };
            if nuvec_cpu::affine_matmul((m, n, k), x, weights, true, &mut y).is_err() {
                return 0;
            }
            for out in y.chunks_exact_mut(n) {
                for (v, b) in out.iter_mut().zip(bias) {
                    *v += b;
                }
                match flags >> 1 {
                    1 => out.iter_mut().for_each(|v| *v = v.max(0.)),
                    2 => {
                        for v in out {
                            let a = *v / std::f32::consts::SQRT_2;
                            *v *= 0.5 * (1. + nuvec_cpu::erf(a));
                        }
                    }
                    _ => {}
                }
            }
            previous = Some(y);
        }
        g.data = previous.unwrap();
        if normalize {
            for row in g.data.chunks_exact_mut(width) {
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0_f64;
                for v in row.iter_mut() {
                    *v = (*v - max).exp();
                    sum += f64::from(*v);
                }
                let scale = sum.recip() as f32;
                for v in row {
                    *v *= scale;
                }
            }
        }
        g.data.as_ptr() as usize
    })
}

#[test]
fn affine_rejects_malformed_softmax() {
    for steps in [
        &[[7, 0, 0, 0]][..],
        &[[0, 1, 64, 1], [7, 1, 0, 0]],
        &[[7, 0, 0, 0], [0, 1, 64, 1]],
        &[[0, 1, 64, 1], [7, 0, 0, 0], [7, 0, 0, 0]],
    ] {
        assert_ne!(reserve(74), 0);
        for &[op, a, b, c] in steps {
            assert!(push(op, a, b, c));
        }
        assert_eq!(affine(), 0);
    }
}

#[test]
fn affine_checks_buffer_geometry_and_metadata_before_execution() {
    for args in [
        [1, 1, 64, 1],
        [0, 1, 63, 1],
        [0, usize::MAX, 64, 1],
        [6, 1, 64, 1],
        [8, 1, 64, 1],
    ] {
        assert_ne!(reserve(74), 0);
        assert!(push(args[0], args[1], args[2], args[3]));
        assert_eq!(affine(), 0);
    }
    assert_ne!(reserve(74), 0);
    assert!(push(0, 1, 64, 1));
    GRAPH.with_borrow_mut(|g| g.data[72] = f32::INFINITY);
    assert_eq!(affine(), 0);
    GRAPH.with_borrow_mut(|g| {
        g.data[..64].fill(1.);
        g.data[64..72].fill(f32::from_bits(u32::MAX));
        g.data[72..].copy_from_slice(&[-0.5, 1.]);
    });
    assert_ne!(affine(), 0);
    GRAPH.with_borrow(|g| assert_eq!(g.data, [-416.]));
}
