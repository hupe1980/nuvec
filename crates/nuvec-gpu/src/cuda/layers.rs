//! Launching the kernels of [`nuvec_kernels::cuda::layers`]. Operands are dense, and offsets
//! count elements.

use nuvec_kernels::cuda::arrays::THREADS;
use nuvec_kernels::cuda::layers;
use nuvec_kernels::cuda::ptx::DType;

use super::arrays::{Param, dense, invalid, word};
use super::device::Device;
use super::error::Result;
use super::memory::Buffer;
use crate::cuda_bounds::elements;

pub use layers::GatedDelta;

type At<'a> = (&'a Buffer, usize);

/// The shape of a [`gated_delta`].
#[derive(Debug, Clone, Copy)]
pub struct DeltaDims {
    /// Sequences.
    pub batch: usize,
    /// Steps.
    pub length: usize,
    /// Key heads, and value heads, a multiple of them.
    pub heads: [usize; 2],
    /// Features of a value.
    pub values: usize,
}

/// The gated delta rule over `[q, k, v, g, beta, state]`, laid out as
/// [`layers::gated_delta`] says, into the outputs and the next states.
pub fn gated_delta(
    device: &'static Device,
    of: GatedDelta,
    [y, next]: [&mut Buffer; 2],
    [q, k, v, g, beta, state]: [At<'_>; 6],
    dims: DeltaDims,
) -> Result<()> {
    let DeltaDims {
        batch: b,
        length: t,
        heads: [hk, hv],
        values: dv,
    } = dims;
    let width = of.width;
    if !width.is_multiple_of(32) || !(32..=layers::KEY_FEATURES).contains(&width) {
        return Err(invalid("gated delta: unsupported key width"));
    }
    if hk == 0 || !hv.is_multiple_of(hk) {
        return Err(invalid("gated delta: key heads do not divide value heads"));
    }
    let of_all = |dims: &[usize]| {
        elements(dims)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("gated delta: empty or too large"))
    };
    let size = of.dtype.size();
    let [gate, strength, stored] = of.small.map(DType::size);
    let gates = if of.wide_gate { width } else { 1 };
    let (keys, values) = (of_all(&[b, t, hk, width])?, of_all(&[b, t, hv, dv])?);
    let steps = if of.steps { t } else { 1 };
    let rows = of_all(&[b, hv, dv])?;
    let params = vec![
        dense((y, 0), values, size)?,
        dense((next, 0), of_all(&[steps, rows, width])?, stored)?,
        dense(q, keys, size)?,
        dense(k, keys, size)?,
        dense(v, values, size)?,
        dense(g, of_all(&[b, t, hv, gates])?, gate)?,
        dense(beta, of_all(&[b, t, hv])?, strength)?,
        dense(state, of_all(&[rows, width])?, stored)?,
        word(rows)?,
        word(t)?,
        word(hk)?,
        word(hv)?,
        word(dv)?,
    ];
    device.run(
        ("gated_delta", of),
        |name| layers::gated_delta(name, of),
        ([rows.div_ceil(4), 1], 128),
        params,
    )
}

/// `[B, L, C]` rows of `x` convolved per channel with `w` `[C, K]` after the `K − 1` rows of
/// `state`, times their sigmoid if `silu`, into `y`; the last `K − 1` rows go to `next`.
pub fn causal_conv(
    device: &'static Device,
    ty: DType,
    silu: bool,
    [y, next]: [&mut Buffer; 2],
    [x, w, state]: [At<'_>; 3],
    [batch, length, channels, taps]: [usize; 4],
) -> Result<()> {
    let of = |dims: &[usize]| elements(dims).ok_or_else(|| invalid("convolution: too large"));
    let kept = taps
        .checked_sub(1)
        .ok_or_else(|| invalid("convolution: no weights"))?;
    let (outputs, states) = (
        of(&[batch, length, channels])?,
        of(&[batch, kept, channels])?,
    );
    if outputs == 0 {
        return Err(invalid("convolution: no input"));
    }
    let n = outputs + states;
    let size = ty.size();
    let params = vec![
        dense((y, 0), outputs, size)?,
        dense((next, 0), states, size)?,
        dense(x, outputs, size)?,
        dense(w, of(&[channels, taps])?, size)?,
        dense(state, states, size)?,
        word(outputs)?,
        word(n)?,
        word(length)?,
        word(channels)?,
        word(taps)?,
    ];
    device.run(
        ("causal_conv", ty, silu),
        |name| layers::causal_conv(name, ty, silu),
        ([n.div_ceil(THREADS), 1], THREADS),
        params,
    )
}

/// Each of `rows` of `len` elements less its mean, over the root of its variance plus `eps`,
/// times the first of `scales` plus the second. Each of these is one for all elements if its flag
/// is set.
pub fn layer_norm(
    device: &'static Device,
    ty: DType,
    out: &mut Buffer,
    x: At<'_>,
    scales: [(At<'_>, bool); 2],
    [rows, len]: [usize; 2],
    eps: f32,
) -> Result<()> {
    let all = elements(&[rows, len]).filter(|&n| n > 0);
    let all = all.ok_or_else(|| invalid("layer norm: empty or too large"))?;
    let [w, bias] = scales.map(|(at, one)| dense(at, if one { 1 } else { len }, ty.size()));
    let step = |one: bool| Param::Word(u32::from(!one));
    let params = vec![
        dense((out, 0), all, ty.size())?,
        dense(x, all, ty.size())?,
        w?,
        bias?,
        word(len)?,
        step(scales[0].1),
        step(scales[1].1),
        Param::Word(eps.to_bits()),
    ];
    device.run(
        ("layer_norm", ty),
        |name| layers::layer_norm(name, ty),
        ([rows, 1], THREADS),
        params,
    )
}
