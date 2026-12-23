//! Recurrent layers (MLX's `nn.RNN`, `nn.GRU`, `nn.LSTM`) over `[N, L, D]` or `[L, D]`
//! sequences, unrolled step by step as MLX.

use nuvec::{Array, DType, Ellipsis, Param, ops, random};

use super::{Activation, record_bias_draw, rewind_bias_draw};
use crate::Module;

/// A uniform draw in `[-1/√hidden, 1/√hidden)`, MLX's recurrent initialisation.
#[track_caller]
fn draw(hidden: i32, shape: &[i32]) -> Param {
    let scale = 1.0 / f64::from(hidden.max(1)).sqrt();
    Param::new(random::uniform(-scale, scale, shape, DType::F32, None))
}

/// `x Wᵀ + b`, as one `addmm` with a bias.
#[track_caller]
fn project(x: &Array, w: &Param, b: Option<&Param>) -> Array {
    match b {
        Some(b) => b.addmm(x, &w.t(), 1.0, 1.0),
        None => x.matmul(&w.t()),
    }
}

/// Step `t` of a projected sequence: `x[..., t, :]`.
#[track_caller]
fn at(x: &Array, t: i32) -> Array {
    x.i((Ellipsis, t, ..))
}

fn tanh(x: &Array) -> Array {
    x.tanh()
}

/// An Elman recurrent layer (MLX's `nn.RNN`): `h_t = f(x_t W_xhᵀ + h_{t−1} W_hhᵀ + b)` with
/// `f = tanh` by default. Names follow MLX: `Wxh`, `Whh`, `bias`.
#[derive(Debug, Clone, Module)]
pub struct Rnn {
    /// The input weight, `[hidden, input]`.
    #[tree(rename = "Wxh")]
    pub wxh: Param,
    /// The hidden weight, `[hidden, hidden]`.
    #[tree(rename = "Whh")]
    pub whh: Param,
    /// The bias, `[hidden]`.
    pub bias: Option<Param>,
    /// The nonlinearity (MLX's default `tanh`).
    #[tree(skip, static_unchecked)]
    pub nonlinearity: Activation,
}

impl Rnn {
    /// A layer with a bias, initialised as MLX's `nn.RNN`: `Wxh`, `Whh` and `bias` drawn
    /// uniformly from `[-1/√hidden, 1/√hidden)`.
    #[track_caller]
    pub fn new(input_size: i32, hidden_size: i32) -> Self {
        let wxh = draw(hidden_size, &[hidden_size, input_size]);
        let whh = draw(hidden_size, &[hidden_size, hidden_size]);
        let before = random::sequence_key();
        let bias = draw(hidden_size, &[hidden_size]);
        record_bias_draw(before, &bias);
        Self {
            wxh,
            whh,
            bias: Some(bias),
            nonlinearity: tanh,
        }
    }

    /// The layer without its bias; right after [`Rnn::new`] the initialisation equals
    /// MLX's `bias=False`.
    pub fn without_bias(mut self) -> Self {
        if let Some(bias) = self.bias.take() {
            rewind_bias_draw(&bias);
        }
        self
    }

    /// Sets the nonlinearity.
    pub fn nonlinearity(mut self, f: Activation) -> Self {
        self.nonlinearity = f;
        self
    }

    /// The hidden states of every step, `[…, L, hidden]`, for `x` (`[…, L, input]`) and an
    /// optional initial hidden state (`[…, hidden]`, zeros by default).
    #[track_caller]
    pub fn forward(&self, x: &Array, hidden: Option<&Array>) -> Array {
        let x = project(x, &self.wxh, self.bias.as_ref());
        let steps = x
            .shape()
            .get(x.ndim().wrapping_sub(2))
            .copied()
            .unwrap_or(0);
        let mut h = hidden.cloned();
        let mut all = Vec::with_capacity(steps.max(0) as usize);
        for t in 0..steps {
            let xt = at(&x, t);
            let pre = match &h {
                Some(h) => xt.addmm(h, &self.whh.t(), 1.0, 1.0),
                None => xt,
            };
            let next = (self.nonlinearity)(&pre);
            all.push(next.clone());
            h = Some(next);
        }
        ops::stack(&all, -2)
    }
}

/// A gated recurrent unit (MLX's `nn.GRU`), with gates in the order reset, update, new.
/// Names follow MLX: `Wx`, `Wh`, `b`, `bhn`.
#[derive(Debug, Clone, Module)]
pub struct Gru {
    /// The input weight, `[3 · hidden, input]`.
    #[tree(rename = "Wx")]
    pub wx: Param,
    /// The hidden weight, `[3 · hidden, hidden]`.
    #[tree(rename = "Wh")]
    pub wh: Param,
    /// The input bias, `[3 · hidden]`.
    pub b: Option<Param>,
    /// The bias of the new gate's hidden projection, `[hidden]`.
    pub bhn: Option<Param>,
}

impl Gru {
    /// A layer with biases, initialised as MLX's `nn.GRU`: `Wx`, `Wh`, `b` and `bhn` drawn
    /// uniformly from `[-1/√hidden, 1/√hidden)`.
    #[track_caller]
    pub fn new(input_size: i32, hidden_size: i32) -> Self {
        let wx = draw(hidden_size, &[3 * hidden_size, input_size]);
        let wh = draw(hidden_size, &[3 * hidden_size, hidden_size]);
        let before = random::sequence_key();
        let b = draw(hidden_size, &[3 * hidden_size]);
        let bhn = draw(hidden_size, &[hidden_size]);
        record_bias_draw(before, &bhn);
        Self {
            wx,
            wh,
            b: Some(b),
            bhn: Some(bhn),
        }
    }

    /// The layer without biases; right after [`Gru::new`] the initialisation equals MLX's
    /// `bias=False`.
    pub fn without_bias(mut self) -> Self {
        self.b = None;
        if let Some(bhn) = self.bhn.take() {
            rewind_bias_draw(&bhn);
        }
        self
    }

    /// The hidden states of every step, `[…, L, hidden]`, for `x` (`[…, L, input]`) and an
    /// optional initial hidden state (`[…, hidden]`, zeros by default).
    #[track_caller]
    pub fn forward(&self, x: &Array, hidden: Option<&Array>) -> Array {
        let size = self.wh.shape().get(1).copied().unwrap_or(0);
        let x = project(x, &self.wx, self.b.as_ref());
        let x_rz = x.i((Ellipsis, ..-size));
        let x_n = x.i((Ellipsis, -size..));
        let steps = x
            .shape()
            .get(x.ndim().wrapping_sub(2))
            .copied()
            .unwrap_or(0);
        let mut h = hidden.cloned();
        let mut all = Vec::with_capacity(steps.max(0) as usize);
        for t in 0..steps {
            let mut rz = at(&x_rz, t);
            let mut h_proj_n = None;
            if let Some(h) = &h {
                let h_proj = h.matmul(&self.wh.t());
                let n = h_proj.i((Ellipsis, -size..));
                h_proj_n = Some(match &self.bhn {
                    Some(bhn) => n.add(bhn),
                    None => n,
                });
                rz = rz.add(h_proj.i((Ellipsis, ..-size)));
            }
            let [r, z] = rz.sigmoid().split_n::<2>(-1);
            let n = at(&x_n, t);
            let n = match (&h_proj_n, &self.bhn) {
                (Some(hn), _) => n.add(r.multiply(hn)),
                (None, Some(bhn)) => n.add(r.multiply(bhn)),
                (None, None) => n,
            };
            let n = n.tanh();
            let keep = ops::subtract(1.0, &z).multiply(n);
            let next = match &h {
                Some(h) => keep.add(z.multiply(h)),
                None => keep,
            };
            all.push(next.clone());
            h = Some(next);
        }
        ops::stack(&all, -2)
    }
}

/// A long short-term memory layer (MLX's `nn.LSTM`), with gates in the order input,
/// forget, cell, output. Names follow MLX: `Wx`, `Wh`, `bias`.
#[derive(Debug, Clone, Module)]
pub struct Lstm {
    /// The input weight, `[4 · hidden, input]`.
    #[tree(rename = "Wx")]
    pub wx: Param,
    /// The hidden weight, `[4 · hidden, hidden]`.
    #[tree(rename = "Wh")]
    pub wh: Param,
    /// The bias, `[4 · hidden]`.
    pub bias: Option<Param>,
}

impl Lstm {
    /// A layer with a bias, initialised as MLX's `nn.LSTM`: `Wx`, `Wh` and `bias` drawn
    /// uniformly from `[-1/√hidden, 1/√hidden)`.
    #[track_caller]
    pub fn new(input_size: i32, hidden_size: i32) -> Self {
        let wx = draw(hidden_size, &[4 * hidden_size, input_size]);
        let wh = draw(hidden_size, &[4 * hidden_size, hidden_size]);
        let before = random::sequence_key();
        let bias = draw(hidden_size, &[4 * hidden_size]);
        record_bias_draw(before, &bias);
        Self {
            wx,
            wh,
            bias: Some(bias),
        }
    }

    /// The layer without its bias; right after [`Lstm::new`] the initialisation equals
    /// MLX's `bias=False`.
    pub fn without_bias(mut self) -> Self {
        if let Some(bias) = self.bias.take() {
            rewind_bias_draw(&bias);
        }
        self
    }

    /// The hidden and cell states of every step, each `[…, L, hidden]`, for `x`
    /// (`[…, L, input]`) and optional initial states (`[…, hidden]`, zeros by default).
    #[track_caller]
    pub fn forward(
        &self,
        x: &Array,
        hidden: Option<&Array>,
        cell: Option<&Array>,
    ) -> (Array, Array) {
        let x = project(x, &self.wx, self.bias.as_ref());
        let steps = x
            .shape()
            .get(x.ndim().wrapping_sub(2))
            .copied()
            .unwrap_or(0);
        let (mut h, mut c) = (hidden.cloned(), cell.cloned());
        let mut all_h = Vec::with_capacity(steps.max(0) as usize);
        let mut all_c = Vec::with_capacity(steps.max(0) as usize);
        for t in 0..steps {
            let xt = at(&x, t);
            let ifgo = match &h {
                Some(h) => xt.addmm(h, &self.wh.t(), 1.0, 1.0),
                None => xt,
            };
            let [i, f, g, o] = ifgo.split_n::<4>(-1);
            let (i, f, g, o) = (i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid());
            let next_c = match &c {
                Some(c) => f.multiply(c).add(i.multiply(&g)),
                None => i.multiply(&g),
            };
            let next_h = o.multiply(next_c.tanh());
            all_c.push(next_c.clone());
            all_h.push(next_h.clone());
            c = Some(next_c);
            h = Some(next_h);
        }
        (ops::stack(&all_h, -2), ops::stack(&all_c, -2))
    }
}
