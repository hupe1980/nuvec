//! Multi-head attention and the transformer encoder and decoder (MLX's
//! `nn.MultiHeadAttention`, `nn.TransformerEncoderLayer`, `nn.TransformerEncoder`,
//! `nn.TransformerDecoderLayer`, `nn.TransformerDecoder`, `nn.Transformer`).

use nuvec::fast::{self, AttentionOptions};
use nuvec::{Array, DType, OpErrorKind, Tree, ops};

use super::{Dropout, LayerNorm, Linear};
use crate::Module;

/// An activation function, as a layer's setting (`nuvec_nn::relu`, `nuvec_nn::gelu`, …).
pub type Activation = fn(&Array) -> Array;

/// The most negative finite value of `dtype` (MLX's `finfo(dtype).min`).
fn lowest(dtype: DType) -> f64 {
    match dtype {
        DType::F16 => -65504.0,
        DType::BF16 => -3.389_531_389_251_535_5e38,
        DType::F64 => f64::MIN,
        _ => f64::from(f32::MIN),
    }
}

/// `Linear::new(i, o)` with or without its bias (drawn as MLX's `bias=` argument).
#[track_caller]
fn linear(input: i32, output: i32, bias: bool) -> Linear {
    let l = Linear::new(input, output);
    if bias { l } else { l.without_bias() }
}

/// The input and output sizes of a [`MultiHeadAttention`] beyond `dims`, and whether its
/// projections have biases. Unset sizes default as MLX: queries, keys, value projection
/// and output to `dims`, value inputs to the key inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MultiHeadAttentionOptions {
    /// Features of the query inputs.
    pub query_input_dims: Option<i32>,
    /// Features of the key inputs.
    pub key_input_dims: Option<i32>,
    /// Features of the value inputs.
    pub value_input_dims: Option<i32>,
    /// Features of the projected values.
    pub value_dims: Option<i32>,
    /// Features of the output.
    pub value_output_dims: Option<i32>,
    /// Biases in the four projections (MLX's default: none).
    pub bias: bool,
}

/// Multi-head scaled dot-product attention with input and output projections (MLX's
/// `nn.MultiHeadAttention`), computed by `fast::scaled_dot_product_attention`.
#[derive(Debug, Clone, Module)]
pub struct MultiHeadAttention {
    /// Projects the queries to `dims`.
    pub query_proj: Linear,
    /// Projects the keys to `dims`.
    pub key_proj: Linear,
    /// Projects the values to `value_dims`.
    pub value_proj: Linear,
    /// Projects the attended values to `value_output_dims`.
    pub out_proj: Linear,
    /// Attention heads.
    #[tree(skip)]
    pub num_heads: i32,
}

impl MultiHeadAttention {
    /// Attention over `dims` features with `num_heads` heads (dividing `dims`) and
    /// projections without biases, initialised as MLX.
    #[track_caller]
    pub fn new(dims: i32, num_heads: i32) -> Self {
        Self::with_options(dims, num_heads, MultiHeadAttentionOptions::default())
    }

    /// [`MultiHeadAttention::new`] with other input and output sizes or biases.
    #[track_caller]
    pub fn with_options(dims: i32, num_heads: i32, options: MultiHeadAttentionOptions) -> Self {
        let o = options;
        let query = o.query_input_dims.unwrap_or(dims);
        let key = o.key_input_dims.unwrap_or(dims);
        let value = o.value_input_dims.unwrap_or(key);
        let value_dims = o.value_dims.unwrap_or(dims);
        let output = o.value_output_dims.unwrap_or(dims);
        Self {
            query_proj: linear(query, dims, o.bias),
            key_proj: linear(key, dims, o.bias),
            value_proj: linear(value, value_dims, o.bias),
            out_proj: linear(value_dims, output, o.bias),
            num_heads,
        }
    }

    /// Attends `queries` (`[B, Lq, query_input]`) to `keys` and `values` (`[B, Lk, …]`),
    /// with an optional additive or boolean `mask` broadcastable to `[B, heads, Lq, Lk]`.
    #[track_caller]
    pub fn forward(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        mask: Option<&Array>,
    ) -> Array {
        let h = self.num_heads;
        let dims = self.query_proj.weight.shape().first().copied().unwrap_or(0);
        if h <= 0 || dims % h != 0 {
            return Array::failure(
                "multi_head_attention",
                OpErrorKind::InvalidArgument(format!(
                    "{dims} features are not divisible by {h} heads"
                )),
            );
        }
        let heads = |x: Array| ops::unflatten(&x, -1, &[h, -1]).transpose([0, 2, 1, 3]);
        let q = heads(self.query_proj.forward(queries));
        let k = heads(self.key_proj.forward(keys));
        let v = heads(self.value_proj.forward(values));
        let d = q.shape().last().copied().unwrap_or(1);
        let scale = (1.0 / f64::from(d)).sqrt() as f32;
        let options = match mask {
            Some(m) => AttentionOptions::default().mask(m),
            None => AttentionOptions::default(),
        };
        let out = fast::scaled_dot_product_attention(&q, &k, &v, scale, &options);
        let out = ops::flatten(&out.transpose([0, 2, 1, 3]), -2, -1);
        self.out_proj.forward(&out)
    }

    /// The additive causal mask `[n, n]`: 0 where key `j ≤` query `i`, else the most
    /// negative finite value of `dtype` (MLX's `create_additive_causal_mask`).
    #[track_caller]
    pub fn create_additive_causal_mask(n: i32, dtype: DType) -> Array {
        let i = ops::arange(0, n, 1);
        let mask = i.expand_dims(1).less(i.expand_dims(0));
        mask.astype(dtype).multiply(lowest(dtype))
    }
}

/// The settings shared by the transformer layers, with MLX's defaults: an MLP of
/// `4 · dims`, no dropout, ReLU, normalisation first, no gradient checkpointing.
#[derive(Debug, Clone, Copy)]
pub struct TransformerOptions {
    /// Hidden features of the MLP (default `4 · dims`).
    pub mlp_dims: Option<i32>,
    /// Dropout after each attention and the MLP's activation.
    pub dropout: f32,
    /// The MLP's activation.
    pub activation: Activation,
    /// Normalise before (`true`) or after each block.
    pub norm_first: bool,
    /// Recompute each layer in the backward pass instead of keeping its activations
    /// (encoders and decoders).
    pub checkpoint: bool,
}

impl Default for TransformerOptions {
    fn default() -> Self {
        Self {
            mlp_dims: None,
            dropout: 0.0,
            activation: crate::relu,
            norm_first: true,
            checkpoint: false,
        }
    }
}

/// `f(input)` under `nuvec::checkpoint`: recomputed in the backward pass.
#[track_caller]
fn checkpointed<I>(input: I, f: fn(&I) -> Array) -> Array
where
    I: Tree + Send + Sync,
{
    match nuvec::checkpoint(f)(&input) {
        Ok(y) => y,
        Err(e) => Array::failure("checkpoint", OpErrorKind::InvalidArgument(e.to_string())),
    }
}

/// A transformer encoder layer (MLX's `nn.TransformerEncoderLayer`): self-attention and an
/// MLP, each with a residual connection, layer normalisation and dropout.
#[derive(Debug, Clone, Module)]
pub struct TransformerEncoderLayer {
    /// The self-attention.
    pub attention: MultiHeadAttention,
    /// The attention block's normalisation.
    pub ln1: LayerNorm,
    /// The MLP block's normalisation.
    pub ln2: LayerNorm,
    /// The MLP's first projection.
    pub linear1: Linear,
    /// The MLP's second projection.
    pub linear2: Linear,
    /// Dropout after the attention.
    pub dropout1: Dropout,
    /// Dropout after the MLP's activation.
    pub dropout2: Dropout,
    /// The MLP's activation.
    #[tree(skip, static_unchecked)]
    pub activation: Activation,
    /// Normalise before (`true`) or after each block.
    #[tree(skip)]
    pub norm_first: bool,
}

impl TransformerEncoderLayer {
    /// A layer with MLX's defaults ([`TransformerOptions::default`]).
    #[track_caller]
    pub fn new(dims: i32, num_heads: i32) -> Self {
        Self::with_options(dims, num_heads, TransformerOptions::default())
    }

    /// A layer with `options` (its `checkpoint` applies to encoders).
    #[track_caller]
    pub fn with_options(dims: i32, num_heads: i32, options: TransformerOptions) -> Self {
        let mlp = options.mlp_dims.unwrap_or(dims * 4);
        Self {
            attention: MultiHeadAttention::new(dims, num_heads),
            ln1: LayerNorm::new(dims),
            ln2: LayerNorm::new(dims),
            linear1: Linear::new(dims, mlp),
            linear2: Linear::new(mlp, dims),
            dropout1: Dropout::new(options.dropout),
            dropout2: Dropout::new(options.dropout),
            activation: options.activation,
            norm_first: options.norm_first,
        }
    }

    /// The layer applied to `x` (`[B, L, dims]`) with an optional attention mask.
    #[track_caller]
    pub fn forward(&self, x: &Array, mask: Option<&Array>) -> Array {
        let mlp = |y: &Array| {
            let y = self.linear1.forward(y);
            let y = (self.activation)(&y);
            self.linear2.forward(&self.dropout2.forward(&y))
        };
        if self.norm_first {
            let y = self.ln1.forward(x);
            let y = self.attention.forward(&y, &y, &y, mask);
            let x = x.add(self.dropout1.forward(&y));
            let y = mlp(&self.ln2.forward(&x));
            x.add(y)
        } else {
            let y = self.attention.forward(x, x, x, mask);
            let x = self.ln1.forward(&x.add(self.dropout1.forward(&y)));
            let y = mlp(&x);
            self.ln2.forward(&x.add(y))
        }
    }
}

/// A stack of [`TransformerEncoderLayer`]s and a final layer normalisation (MLX's
/// `nn.TransformerEncoder`).
#[derive(Debug, Clone, Module)]
pub struct TransformerEncoder {
    /// The layers.
    pub layers: Vec<TransformerEncoderLayer>,
    /// The final normalisation.
    pub ln: LayerNorm,
    /// Recompute each layer in the backward pass.
    #[tree(skip)]
    pub checkpoint: bool,
}

impl TransformerEncoder {
    /// `num_layers` layers with MLX's defaults.
    #[track_caller]
    pub fn new(num_layers: i32, dims: i32, num_heads: i32) -> Self {
        Self::with_options(num_layers, dims, num_heads, TransformerOptions::default())
    }

    /// `num_layers` layers with `options`.
    #[track_caller]
    pub fn with_options(
        num_layers: i32,
        dims: i32,
        num_heads: i32,
        options: TransformerOptions,
    ) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| TransformerEncoderLayer::with_options(dims, num_heads, options))
                .collect(),
            ln: LayerNorm::new(dims),
            checkpoint: options.checkpoint,
        }
    }

    /// The encoded `x` (`[B, L, dims]`), with an optional attention mask.
    #[track_caller]
    pub fn forward(&self, x: &Array, mask: Option<&Array>) -> Array {
        let mut x = x.clone();
        for layer in &self.layers {
            x = if self.checkpoint {
                checkpointed((layer.clone(), x, mask.cloned()), |(l, x, m)| {
                    l.forward(x, m.as_ref())
                })
            } else {
                layer.forward(&x, mask)
            };
        }
        self.ln.forward(&x)
    }
}

/// A transformer decoder layer (MLX's `nn.TransformerDecoderLayer`): self-attention,
/// cross-attention to the encoder's output and an MLP, each with a residual connection,
/// layer normalisation and dropout.
#[derive(Debug, Clone, Module)]
pub struct TransformerDecoderLayer {
    /// The self-attention.
    pub self_attention: MultiHeadAttention,
    /// The attention to the encoder's output.
    pub cross_attention: MultiHeadAttention,
    /// The self-attention block's normalisation.
    pub ln1: LayerNorm,
    /// The cross-attention block's normalisation.
    pub ln2: LayerNorm,
    /// The MLP block's normalisation.
    pub ln3: LayerNorm,
    /// The MLP's first projection.
    pub linear1: Linear,
    /// The MLP's second projection.
    pub linear2: Linear,
    /// Dropout after the self-attention.
    pub dropout1: Dropout,
    /// Dropout after the cross-attention.
    pub dropout2: Dropout,
    /// Dropout after the MLP's activation.
    pub dropout3: Dropout,
    /// The MLP's activation.
    #[tree(skip, static_unchecked)]
    pub activation: Activation,
    /// Normalise before (`true`) or after each block.
    #[tree(skip)]
    pub norm_first: bool,
}

impl TransformerDecoderLayer {
    /// A layer with MLX's defaults ([`TransformerOptions::default`]).
    #[track_caller]
    pub fn new(dims: i32, num_heads: i32) -> Self {
        Self::with_options(dims, num_heads, TransformerOptions::default())
    }

    /// A layer with `options` (its `checkpoint` applies to decoders).
    #[track_caller]
    pub fn with_options(dims: i32, num_heads: i32, options: TransformerOptions) -> Self {
        let mlp = options.mlp_dims.unwrap_or(dims * 4);
        Self {
            self_attention: MultiHeadAttention::new(dims, num_heads),
            cross_attention: MultiHeadAttention::new(dims, num_heads),
            ln1: LayerNorm::new(dims),
            ln2: LayerNorm::new(dims),
            ln3: LayerNorm::new(dims),
            linear1: Linear::new(dims, mlp),
            linear2: Linear::new(mlp, dims),
            dropout1: Dropout::new(options.dropout),
            dropout2: Dropout::new(options.dropout),
            dropout3: Dropout::new(options.dropout),
            activation: options.activation,
            norm_first: options.norm_first,
        }
    }

    /// The layer applied to `x` (`[B, L, dims]`) attending to `memory` (`[B, S, dims]`),
    /// with optional masks for the self- and cross-attention.
    #[track_caller]
    pub fn forward(
        &self,
        x: &Array,
        memory: &Array,
        x_mask: Option<&Array>,
        memory_mask: Option<&Array>,
    ) -> Array {
        let mlp = |y: &Array| {
            let y = self.linear1.forward(y);
            let y = (self.activation)(&y);
            self.linear2.forward(&self.dropout3.forward(&y))
        };
        if self.norm_first {
            let y = self.ln1.forward(x);
            let y = self.self_attention.forward(&y, &y, &y, x_mask);
            let x = x.add(self.dropout1.forward(&y));
            let y = self.ln2.forward(&x);
            let y = self
                .cross_attention
                .forward(&y, memory, memory, memory_mask);
            let x = x.add(self.dropout2.forward(&y));
            let y = mlp(&self.ln3.forward(&x));
            x.add(y)
        } else {
            let y = self.self_attention.forward(x, x, x, x_mask);
            let x = self.ln1.forward(&x.add(self.dropout1.forward(&y)));
            let y = self
                .cross_attention
                .forward(&x, memory, memory, memory_mask);
            let x = self.ln2.forward(&x.add(self.dropout2.forward(&y)));
            let y = mlp(&x);
            self.ln3.forward(&x.add(y))
        }
    }
}

/// A stack of [`TransformerDecoderLayer`]s and a final layer normalisation (MLX's
/// `nn.TransformerDecoder`).
#[derive(Debug, Clone, Module)]
pub struct TransformerDecoder {
    /// The layers.
    pub layers: Vec<TransformerDecoderLayer>,
    /// The final normalisation.
    pub ln: LayerNorm,
    /// Recompute each layer in the backward pass.
    #[tree(skip)]
    pub checkpoint: bool,
}

impl TransformerDecoder {
    /// `num_layers` layers with MLX's defaults.
    #[track_caller]
    pub fn new(num_layers: i32, dims: i32, num_heads: i32) -> Self {
        Self::with_options(num_layers, dims, num_heads, TransformerOptions::default())
    }

    /// `num_layers` layers with `options`.
    #[track_caller]
    pub fn with_options(
        num_layers: i32,
        dims: i32,
        num_heads: i32,
        options: TransformerOptions,
    ) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| TransformerDecoderLayer::with_options(dims, num_heads, options))
                .collect(),
            ln: LayerNorm::new(dims),
            checkpoint: options.checkpoint,
        }
    }

    /// The decoded `x` (`[B, L, dims]`) attending to `memory`, with optional masks.
    #[track_caller]
    pub fn forward(
        &self,
        x: &Array,
        memory: &Array,
        x_mask: Option<&Array>,
        memory_mask: Option<&Array>,
    ) -> Array {
        let mut x = x.clone();
        for layer in &self.layers {
            x = if self.checkpoint {
                let input = (
                    layer.clone(),
                    x,
                    memory.clone(),
                    x_mask.cloned(),
                    memory_mask.cloned(),
                );
                checkpointed(input, |(l, x, m, xm, mm)| {
                    l.forward(x, m, xm.as_ref(), mm.as_ref())
                })
            } else {
                layer.forward(&x, memory, x_mask, memory_mask)
            };
        }
        self.ln.forward(&x)
    }
}

/// An encoder-decoder transformer (MLX's `nn.Transformer`, "Attention Is All You Need").
/// For a custom encoder or decoder, compose them in your own `#[derive(Module)]` struct.
#[derive(Debug, Clone, Module)]
pub struct Transformer {
    /// The encoder.
    pub encoder: TransformerEncoder,
    /// The decoder.
    pub decoder: TransformerDecoder,
}

impl Transformer {
    /// A transformer with MLX's defaults: 512 features, 8 heads, 6 encoder and 6 decoder
    /// layers ([`TransformerOptions::default`]).
    #[track_caller]
    pub fn new() -> Self {
        Self::with_options(512, 8, 6, 6, TransformerOptions::default())
    }

    /// A transformer of the given sizes with `options`.
    #[track_caller]
    pub fn with_options(
        dims: i32,
        num_heads: i32,
        num_encoder_layers: i32,
        num_decoder_layers: i32,
        options: TransformerOptions,
    ) -> Self {
        Self {
            encoder: TransformerEncoder::with_options(num_encoder_layers, dims, num_heads, options),
            decoder: TransformerDecoder::with_options(num_decoder_layers, dims, num_heads, options),
        }
    }

    /// Decodes `tgt` attending to the encoded `src`, with optional masks for the encoder,
    /// the decoder's self-attention and its cross-attention.
    #[track_caller]
    pub fn forward(
        &self,
        src: &Array,
        tgt: &Array,
        src_mask: Option<&Array>,
        tgt_mask: Option<&Array>,
        memory_mask: Option<&Array>,
    ) -> Array {
        let memory = self.encoder.forward(src, src_mask);
        self.decoder.forward(tgt, &memory, tgt_mask, memory_mask)
    }
}

impl Default for Transformer {
    fn default() -> Self {
        Self::new()
    }
}
