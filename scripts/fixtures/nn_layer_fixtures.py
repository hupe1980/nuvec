# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy==2.5.4"]
# ///
"""Records `mlx.nn` layers (normalisation, attention, transformers, pooling, upsampling,
positional encodings, dropout, bilinear and recurrent layers) as test fixtures for nuvec-nn.

Runs MLX on its CPU device with fixed seeds and writes one safetensors file,
`crates/nuvec-nn/tests/fixtures/mlx_nn_layers.safetensors`, which
`crates/nuvec-nn/tests/layers_mlx.rs` replays. Names are `<case>.<kind>.<name>`:

- `init.*`: the parameters MLX draws after `mx.random.seed(seed)` (`<case>.seed`);
- `param.*`: every leaf used for the forward pass (random values replace the init);
- `in.<i>`: the inputs; `out.<i>`: the outputs;
- `ct.<i>`: cotangents; the loss is `Σ sum(out_i · ct_i)`;
- `grad.*`: its gradients for the trainable parameters, `dx.<i>` for the float inputs.

Usage: `just nn-layer-fixtures` (or `uv run scripts/fixtures/nn_layer_fixtures.py`).
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

mx.set_default_device(mx.cpu)
OUT = Path(__file__).resolve().parents[2] / "crates/nuvec-nn/tests/fixtures/mlx_nn_layers.safetensors"
rng = np.random.default_rng(20261222)
out: dict[str, mx.array] = {}


def rand(*shape: int, positive: bool = False) -> mx.array:
    v = rng.normal(size=shape).astype(np.float32)
    return mx.array(np.abs(v) + 0.5 if positive else v)


def put(name: str, **tensors: mx.array) -> None:
    for k, v in tensors.items():
        out[f"{name}.{k}"] = v


def case(name, make, call, inputs, seed=0, diff=None, train=True, randomize=True):
    """Seeds, builds `make()`, records its init, randomizes its leaves, then records the
    outputs of `call(module, *inputs)` and the gradients of `Σ sum(out · ct)`."""
    mx.random.seed(seed)
    module = make()
    module.train(train)
    params = tree_flatten(module.parameters())
    put(name, seed=mx.array(seed), **{f"init.{k}": v for k, v in params})
    if randomize:
        new = [(k, rand(*v.shape, positive="var" in k)) for k, v in params]
        module.update(tree_unflatten(new))
    put(name, **{f"param.{k}": v for k, v in tree_flatten(module.parameters())})
    put(name, **{f"in.{i}": x for i, x in enumerate(inputs)})
    diff = [i for i, x in enumerate(inputs) if mx.issubdtype(x.dtype, mx.floating)] if diff is None else diff

    mx.random.seed(seed + 1000)
    outs = call(module, *inputs)
    outs = outs if isinstance(outs, tuple) else (outs,)
    put(name, **{f"out.{i}": o for i, o in enumerate(outs)})
    cts = [rand(*o.shape) for o in outs]
    put(name, **{f"ct.{i}": c for i, c in enumerate(cts)})

    trainable = module.trainable_parameters()

    def loss(p, xs):
        module.update(p)
        full = list(inputs)
        for i, x in zip(diff, xs):
            full[i] = x
        mx.random.seed(seed + 1000)
        o = call(module, *full)
        o = o if isinstance(o, tuple) else (o,)
        return sum((a * c).sum() for a, c in zip(o, cts))

    g, dx = mx.grad(loss, argnums=(0, 1))(trainable, [inputs[i] for i in diff])
    put(name, **{f"grad.{k}": v for k, v in tree_flatten(g)})
    put(name, **{f"dx.{i}": d for i, d in zip(diff, dx)})
    mx.eval(out)


# ── Normalisation ───────────────────────────────────────────────────────────

case("group_norm", lambda: nn.GroupNorm(4, 8), lambda m, x: m(x), [rand(2, 3, 5, 8)])
case("group_norm_pt", lambda: nn.GroupNorm(4, 8, pytorch_compatible=True), lambda m, x: m(x),
     [rand(2, 3, 5, 8)])
case("group_norm_plain", lambda: nn.GroupNorm(2, 6, affine=False), lambda m, x: m(x), [rand(3, 7, 6)])
case("instance_norm", lambda: nn.InstanceNorm(6, affine=True), lambda m, x: m(x), [rand(2, 4, 5, 6)])
case("instance_norm_plain", lambda: nn.InstanceNorm(6), lambda m, x: m(x), [rand(2, 7, 6)])


def batch_norm(m, x):
    y = m(x)
    return (y, m.running_mean, m.running_var) if "running_mean" in m else y


for ndim, shape in ((2, (8, 6)), (3, (4, 5, 6)), (4, (2, 3, 4, 6))):
    x = rand(*shape)
    case(f"batch_norm{ndim}d_train", lambda: nn.BatchNorm(6, momentum=0.2), batch_norm, [x])
    case(f"batch_norm{ndim}d_eval", lambda: nn.BatchNorm(6), lambda m, x: m(x), [x], train=False)
case("batch_norm_untracked", lambda: nn.BatchNorm(6, track_running_stats=False, affine=False),
     lambda m, x: m(x), [rand(4, 5, 6)], train=False)

# ── Attention and transformers ──────────────────────────────────────────────

put("causal_mask", f32=nn.MultiHeadAttention.create_additive_causal_mask(5),
    f16=nn.MultiHeadAttention.create_additive_causal_mask(5, mx.float16))

mask = nn.MultiHeadAttention.create_additive_causal_mask(5)
case("mha", lambda: nn.MultiHeadAttention(16, 4), lambda m, q, k, v, mk: m(q, k, v, mk),
     [rand(2, 5, 16), rand(2, 7, 16), rand(2, 7, 16), rand(5, 7)], seed=1, diff=[0, 1, 2])
case("mha_dims", lambda: nn.MultiHeadAttention(16, 2, query_input_dims=12, key_input_dims=10,
                                               value_input_dims=6, value_dims=8,
                                               value_output_dims=14, bias=True),
     lambda m, q, k, v: m(q, k, v), [rand(2, 3, 12), rand(2, 4, 10), rand(2, 4, 6)], seed=2)
case("mha_causal", lambda: nn.MultiHeadAttention(8, 2),
     lambda m, x, mk: m(x, x, x, mk), [rand(1, 5, 8), mask], seed=3, diff=[0])

for nf in (True, False):
    tag = "pre" if nf else "post"
    case(f"encoder_layer_{tag}", lambda: nn.TransformerEncoderLayer(16, 4, mlp_dims=24, norm_first=nf),
         lambda m, x, mk: m(x, mk), [rand(2, 5, 16), mask], seed=4, diff=[0])
    case(f"decoder_layer_{tag}", lambda: nn.TransformerDecoderLayer(16, 4, mlp_dims=24, norm_first=nf),
         lambda m, x, mem, mk: m(x, mem, mk, None), [rand(2, 5, 16), rand(2, 6, 16), mask], seed=5,
         diff=[0, 1])
case("encoder_dropout", lambda: nn.TransformerEncoderLayer(16, 4, dropout=0.25),
     lambda m, x: m(x, None), [rand(2, 5, 16)], seed=6)
case("encoder_dropout_eval", lambda: nn.TransformerEncoderLayer(16, 4, dropout=0.25),
     lambda m, x: m(x, None), [rand(2, 5, 16)], seed=6, train=False)
case("encoder_gelu", lambda: nn.TransformerEncoder(2, 16, 4, mlp_dims=24, activation=nn.gelu),
     lambda m, x, mk: m(x, mk), [rand(2, 5, 16), mask], seed=7, diff=[0])
case("transformer", lambda: nn.Transformer(16, 4, 2, 1, mlp_dims=24, norm_first=False),
     lambda m, s, t, mk: m(s, t, None, mk, None), [rand(2, 6, 16), rand(2, 5, 16), mask], seed=8,
     diff=[0, 1])

# ── Pooling ─────────────────────────────────────────────────────────────────

case("max_pool2d", lambda: nn.MaxPool2d(3, stride=2, padding=1), lambda m, x: m(x), [rand(2, 7, 8, 3)])
case("avg_pool1d", lambda: nn.AvgPool1d(3, stride=1), lambda m, x: m(x), [rand(2, 9, 3)])
case("avg_pool2d", lambda: nn.AvgPool2d(2), lambda m, x: m(x), [rand(2, 6, 8, 3)])
case("max_pool3d", lambda: nn.MaxPool3d(2, stride=1), lambda m, x: m(x), [rand(1, 3, 4, 5, 2)])
case("avg_pool3d", lambda: nn.AvgPool3d((2, 1, 2), stride=(1, 1, 2), padding=(1, 0, 0)),
     lambda m, x: m(x), [rand(1, 4, 5, 6, 2)])

# ── Upsampling ──────────────────────────────────────────────────────────────

UPSAMPLE = {
    "nearest2": (2, "nearest", False, False, (2, 3, 4, 2)),
    "nearest_frac": ((1.5, 2.5), "nearest", False, False, (2, 3, 4, 2)),
    "nearest_down": (0.6, "nearest", False, False, (1, 5, 6, 2)),
    "linear2": (2, "linear", False, False, (2, 3, 4, 2)),
    "linear_frac": ((2, 1.5), "linear", False, False, (2, 3, 4, 2)),
    "linear_aligned": (2, "linear", True, False, (2, 3, 4, 2)),
    "linear1d": (3, "linear", False, False, (2, 4, 3)),
    "linear3d": (2, "linear", True, False, (1, 2, 3, 2, 2)),
    "cubic2": (2, "cubic", False, False, (2, 3, 4, 2)),
    "cubic_aligned": ((2, 1.5), "cubic", True, False, (2, 3, 4, 2)),
    "linear_aa": (0.5, "linear", False, True, (1, 8, 6, 2)),
    "cubic_aa": ((0.5, 0.75), "cubic", False, True, (1, 8, 8, 2)),
}
for tag, (scale, mode, align, aa, shape) in UPSAMPLE.items():
    case(f"upsample_{tag}", lambda: nn.Upsample(scale, mode, align, antialias=aa),
         lambda m, x: m(x), [rand(*shape)])

# ── Linear layers, dropout and positional encodings ────────────────────────

case("bilinear", lambda: nn.Bilinear(5, 4, 3), lambda m, a, b: m(a, b), [rand(2, 3, 5), rand(2, 3, 4)],
     seed=9)
case("bilinear_nobias", lambda: nn.Bilinear(5, 4, 3, bias=False), lambda m, a, b: m(a, b),
     [rand(6, 5), rand(6, 4)], seed=10)
case("identity", lambda: nn.Identity(), lambda m, x: m(x), [rand(3, 4)])
case("dropout2d", lambda: nn.Dropout2d(0.5), lambda m, x: m(x), [rand(2, 3, 4, 6)], seed=11)
case("dropout2d_unbatched", lambda: nn.Dropout2d(0.25), lambda m, x: m(x), [rand(3, 4, 6)], seed=12)
case("dropout3d", lambda: nn.Dropout3d(0.5), lambda m, x: m(x), [rand(2, 2, 3, 4, 6)], seed=13)
case("dropout3d_eval", lambda: nn.Dropout3d(0.5), lambda m, x: m(x), [rand(2, 3, 4, 6)], seed=13,
     train=False)

positions = mx.arange(6).astype(mx.float32) * 1.5
case("sinusoidal", lambda: nn.SinusoidalPositionalEncoding(8), lambda m, x: m(x), [positions])
case("sinusoidal_custom", lambda: nn.SinusoidalPositionalEncoding(
    10, min_freq=0.01, max_freq=2.0, scale=1.0, cos_first=True, full_turns=True),
     lambda m, x: m(x), [rand(2, 3)])
case("sinusoidal_two", lambda: nn.SinusoidalPositionalEncoding(2), lambda m, x: m(x), [positions])

put("alibi", slopes8=nn.ALiBi.create_alibi_slope(8), slopes6=nn.ALiBi.create_alibi_slope(6),
    slopes12_f16=nn.ALiBi.create_alibi_slope(12, mx.float16),
    matrix=nn.ALiBi.create_alibi_matrix(7, 6, 6, offset=3))
case("alibi_layer", lambda: nn.ALiBi(), lambda m, s, mk: m(s, offset=2, mask=mk),
     [rand(2, 6, 4, 7), rand(4, 7)])

# ── Recurrent layers ────────────────────────────────────────────────────────

case("rnn", lambda: nn.RNN(5, 6), lambda m, x: m(x), [rand(2, 4, 5)], seed=14)
case("rnn_hidden", lambda: nn.RNN(5, 6, nonlinearity=nn.relu), lambda m, x, h: m(x, h),
     [rand(2, 4, 5), rand(2, 6)], seed=15)
case("rnn_nobias", lambda: nn.RNN(5, 6, bias=False), lambda m, x: m(x), [rand(4, 5)], seed=16)
case("gru", lambda: nn.GRU(5, 6), lambda m, x: m(x), [rand(2, 4, 5)], seed=17)
case("gru_hidden", lambda: nn.GRU(5, 6), lambda m, x, h: m(x, h), [rand(2, 4, 5), rand(2, 6)], seed=18)
case("gru_nobias", lambda: nn.GRU(5, 6, bias=False), lambda m, x: m(x), [rand(3, 5)], seed=19)
case("lstm", lambda: nn.LSTM(5, 6), lambda m, x: m(x), [rand(2, 4, 5)], seed=20)
case("lstm_state", lambda: nn.LSTM(5, 6), lambda m, x, h, c: m(x, h, c),
     [rand(2, 4, 5), rand(2, 6), rand(2, 6)], seed=21)
case("lstm_nobias", lambda: nn.LSTM(5, 6, bias=False), lambda m, x: m(x), [rand(3, 5)], seed=22)

mx.eval(out)
OUT.parent.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(OUT), out)
print(f"wrote {len(out)} tensors -> {OUT.name}")
