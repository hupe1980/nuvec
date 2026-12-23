//! The identity and bilinear layers (MLX's `nn.Identity`, `nn.Bilinear`).

use nuvec::{Array, Param, random};

use super::{record_bias_draw, rewind_bias_draw, uniform_init};
use crate::Module;

/// A layer that returns its input (MLX's `nn.Identity`), as a placeholder.
#[derive(Debug, Clone, Copy, Default, Module)]
pub struct Identity;

impl Identity {
    /// `x`.
    pub fn forward(&self, x: &Array) -> Array {
        x.clone()
    }
}

/// A bilinear layer `y_i = x1ᵀ W_i x2 + b_i` (MLX's `nn.Bilinear`), with `W` of shape
/// `[output, input2, input1]` and `b` of shape `[output]`.
#[derive(Debug, Clone, Module)]
pub struct Bilinear {
    /// The weight, `[output_dims, input2_dims, input1_dims]`.
    pub weight: Param,
    /// The bias, `[output_dims]`.
    pub bias: Option<Param>,
}

impl Bilinear {
    /// A layer with a bias, initialised as MLX's `nn.Bilinear`: weight, then bias, drawn
    /// uniformly from `[-1/√input1, 1/√input1)`.
    #[track_caller]
    pub fn new(input1_dims: i32, input2_dims: i32, output_dims: i32) -> Self {
        let weight = uniform_init(input1_dims, &[output_dims, input2_dims, input1_dims]);
        let before = random::sequence_key();
        let bias = uniform_init(input1_dims, &[output_dims]);
        record_bias_draw(before, &bias);
        Self {
            weight: Param::new(weight),
            bias: Some(Param::new(bias)),
        }
    }

    /// The layer without its bias; right after [`Bilinear::new`] the initialisation equals
    /// MLX's `bias=False`.
    pub fn without_bias(mut self) -> Self {
        if let Some(bias) = self.bias.take() {
            rewind_bias_draw(&bias);
        }
        self
    }

    /// `x1ᵀ W x2 + b` over the last axes of `x1` (`[…, input1]`) and `x2` (`[…, input2]`).
    #[track_caller]
    pub fn forward(&self, x1: &Array, x2: &Array) -> Array {
        let (out, in2, in1) = match self.weight.shape() {
            &[o, i2, i1] => (o, i2, i1),
            _ => (-1, -1, -1),
        };
        let mut shape = x1.shape()[..x1.ndim().saturating_sub(1)].to_vec();
        shape.push(out);
        let x1 = x1.reshape([-1, in1]);
        let x2 = x2.reshape([-1, 1, in2]);
        let w = self.weight.reshape([out * in2, in1]);
        let y = x1.matmul(&w.t()).reshape([-1, out, in2]).swapaxes(-2, -1);
        let y = x2.matmul(&y).squeeze(1).reshape(shape);
        match &self.bias {
            Some(b) => y.add(b),
            None => y,
        }
    }
}
