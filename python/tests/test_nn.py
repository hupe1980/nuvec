"""`nuvec.nn` against `mlx.nn`: every layer's forward pass and parameter gradients, every
loss, `Module` tree semantics and weight files in both directions."""

import numpy as np
import pytest

import nuvec as nv
from nuvec import _native, nn
from nuvec._device import _use
from nuvec.utils import tree_flatten, tree_unflatten

mx = pytest.importorskip("mlx.core")
mnn = pytest.importorskip("mlx.nn")
mutils = pytest.importorskip("mlx.utils")

READY = {r.backend for r in nv.device_report() if r.is_ready}


@pytest.fixture(params=[b for b in ("cpu", "metal") if b in READY])
def device(request):
    with _use(request.param):
        yield request.param


def sdpa(q, k, v):
    return nv.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask="causal")


_rng = np.random.default_rng(0)


def _x(*shape):
    return _rng.normal(size=shape).astype(np.float32)


ACTIVATIONS = [
    "CELU", "ELU", "GELU", "HardShrink", "HardTanh", "Hardswish", "LeakyReLU", "LogSigmoid",
    "LogSoftmax", "Mish", "ReLU", "ReLU2", "ReLU6", "SELU", "SiLU", "Sigmoid", "Softmax",
    "Softmin", "Softplus", "Softshrink", "Softsign", "Step", "Tanh", "PReLU", "GLU",
]  # fmt: skip

LAYERS = [
    ("Linear", (8, 4), {}, _x(3, 8)),
    ("Linear", (8, 4), {"bias": False}, _x(3, 8)),
    ("Bilinear", (3, 4, 5), {}, (_x(2, 3), _x(2, 4))),
    ("Identity", (), {}, _x(2, 3)),
    ("Embedding", (10, 4), {}, np.array([[1, 2], [3, 9]])),
    ("Conv1d", (3, 4, 3), {"padding": 1}, _x(2, 7, 3)),
    ("Conv2d", (3, 4, 3), {"stride": 2}, _x(2, 7, 7, 3)),
    ("Conv3d", (2, 3, 2), {}, _x(1, 4, 4, 4, 2)),
    ("ConvTranspose1d", (3, 4, 3), {}, _x(2, 5, 3)),
    ("ConvTranspose2d", (3, 4, 3), {"stride": 2}, _x(1, 5, 5, 3)),
    ("ConvTranspose3d", (2, 3, 2), {}, _x(1, 3, 3, 3, 2)),
    ("MaxPool1d", (2,), {}, _x(2, 6, 3)),
    ("AvgPool1d", (3,), {"padding": 1}, _x(2, 6, 3)),
    ("MaxPool2d", (3,), {"stride": 2, "padding": 1}, _x(1, 7, 7, 2)),
    ("AvgPool2d", (2,), {"stride": 1}, _x(1, 5, 5, 2)),
    ("MaxPool3d", (2,), {}, _x(1, 4, 4, 4, 2)),
    ("AvgPool3d", (2,), {}, _x(1, 4, 4, 4, 2)),
    ("LayerNorm", (6,), {}, _x(3, 6)),
    ("RMSNorm", (6,), {}, _x(3, 6)),
    ("GroupNorm", (2, 6), {}, _x(2, 4, 6)),
    ("BatchNorm", (6,), {}, _x(5, 6)),
    ("InstanceNorm", (6,), {"affine": True}, _x(2, 4, 6)),
    ("RoPE", (8,), {}, _x(2, 3, 5, 8)),
    ("SinusoidalPositionalEncoding", (8,), {}, np.arange(5, dtype=np.float32)),
    ("MultiHeadAttention", (8, 2), {}, (_x(2, 5, 8), _x(2, 5, 8), _x(2, 5, 8))),
    ("TransformerEncoderLayer", (8, 2), {"dropout": 0.0}, (_x(2, 5, 8), None)),
    (
        "Transformer",
        (8, 2),
        {"num_encoder_layers": 1, "num_decoder_layers": 1, "dropout": 0.0},
        (_x(2, 5, 8), _x(2, 4, 8), None, None, None),
    ),
    ("RNN", (4, 6), {}, _x(2, 5, 4)),
    ("GRU", (4, 6), {}, _x(2, 5, 4)),
    ("LSTM", (4, 6), {}, _x(2, 5, 4)),
    ("Upsample", (2,), {"mode": "nearest"}, _x(1, 4, 4, 2)),
    ("Upsample", (2,), {"mode": "linear"}, _x(1, 4, 4, 2)),
    ("Upsample", (2,), {"mode": "cubic"}, _x(1, 4, 4, 2)),
    ("Dropout", (0.5,), {}, _x(3, 4)),
    ("Dropout2d", (0.5,), {}, _x(2, 3, 3, 4)),
    ("Dropout3d", (0.5,), {}, _x(1, 2, 3, 3, 4)),
] + [(name, (), {}, _x(3, 4)) for name in ACTIVATIONS]


def _to(x, m):
    if x is None:
        return None
    if isinstance(x, tuple):
        return tuple(_to(i, m) for i in x)
    return m.array(x)


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _pair(name, args, kw):
    ours, theirs = getattr(nn, name)(*args, **kw), getattr(mnn, name)(*args, **kw)
    weights = mutils.tree_flatten(theirs.parameters())
    ours.update(tree_unflatten([(k, nv.array(np.array(v))) for k, v in weights]))
    if name.startswith("Dropout"):  # identical keys are not promised; eval is
        ours.eval()
        theirs.eval()
    return ours, theirs


@pytest.mark.parametrize(
    ("name", "args", "kw", "x"), LAYERS, ids=[f"{c[0]}-{i}" for i, c in enumerate(LAYERS)]
)
def test_layers_match_mlx(device, name, args, kw, x):
    ours, theirs = _pair(name, args, kw)
    xs = x if isinstance(x, tuple) else (x,)
    got, want = _first(ours(*_to(xs, nv))), _first(theirs(*_to(xs, mx)))
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-5)
    if not ours.trainable_parameters():
        return

    def loss(model, *inputs):
        out = _first(model(*inputs))
        return (out * out).sum()

    _, g = nn.value_and_grad(ours, loss)(ours, *_to(xs, nv))
    _, h = mnn.value_and_grad(theirs, loss)(theirs, *_to(xs, mx))
    expected = dict(mutils.tree_flatten(h))
    for key, value in tree_flatten(g):
        np.testing.assert_allclose(
            np.array(value), np.array(expected[key]), rtol=1e-3, atol=1e-4, err_msg=key
        )


def test_alibi_matches_mlx():
    got = nn.ALiBi()(nv.zeros((1, 2, 4, 4)))
    want = mnn.ALiBi()(mx.zeros((1, 2, 4, 4)))
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-6)


_p, _t = _x(4, 5), _x(4, 5)
_labels = np.array([0, 3, 1, 4])
_probs = (1 / (1 + np.exp(-_x(4, 5)))).astype(np.float32)
_binary = (_x(4, 5) > 0).astype(np.float32)
_soft = (np.exp(_t) / np.exp(_t).sum(-1, keepdims=True)).astype(np.float32)
LOSSES = [
    ("mse_loss", (_p, _t), {}),
    ("l1_loss", (_p, _t), {"reduction": "sum"}),
    ("huber_loss", (_p, _t), {}),
    ("smooth_l1_loss", (_p, _t), {"beta": 0.5}),
    ("log_cosh_loss", (_p, _t), {}),
    ("cross_entropy", (_p, _labels), {}),
    ("cross_entropy", (_p, _labels), {"label_smoothing": 0.1, "reduction": "mean"}),
    ("cross_entropy", (_p, _soft), {}),
    ("binary_cross_entropy", (_p, _binary), {}),
    ("binary_cross_entropy", (_probs, _binary), {"with_logits": False}),
    ("nll_loss", (np.log(_probs), _labels), {}),
    ("kl_div_loss", (np.log(_probs), np.log(_probs[::-1].copy())), {}),
    ("gaussian_nll_loss", (_p, _t, np.abs(_x(4, 5)) + 0.1), {}),
    ("hinge_loss", (_p, np.sign(_t)), {}),
    ("cosine_similarity_loss", (_p, _t), {}),
    ("margin_ranking_loss", (_p[:, 0].copy(), _t[:, 0].copy(), np.sign(_x(4))), {}),
    ("triplet_loss", (_p, _t, _x(4, 5)), {}),
]


@pytest.mark.parametrize(("name", "args", "kw"), LOSSES, ids=[c[0] for c in LOSSES])
def test_losses_match_mlx(device, name, args, kw):
    got = getattr(nn.losses, name)(*_to(args, nv), **kw)
    want = getattr(mnn.losses, name)(*_to(args, mx), **kw)
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-5)


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 8), nn.Linear(8, 2)]
        self.extra = {"scale": nv.ones((2,))}
        self.note = "not a parameter"

    def __call__(self, x):
        for layer in self.layers:
            x = nn.relu(layer(x))
        return x * self.extra["scale"]


def test_module_trees_freeze_and_update():
    net = _Net()
    keys = [k for k, _ in tree_flatten(net.parameters())]
    assert keys == [
        "layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias", "extra.scale",
    ]  # fmt: skip
    net.freeze(keys="bias")
    assert "layers.0.bias" not in dict(tree_flatten(net.trainable_parameters()))
    _, g = nn.value_and_grad(net, lambda m, x: m(x).sum())(net, nv.ones((3, 4)))
    assert "layers.1.bias" not in dict(tree_flatten(g))
    net.unfreeze()
    with pytest.raises(ValueError, match="parameter named"):
        net.update({"missing": nv.ones((1,))})
    assert not net.eval().training and net.train().training


def test_weights_round_trip_with_mlx(tmp_path):
    ours = _Net()
    theirs = mnn.Sequential(mnn.Linear(4, 8), mnn.Linear(8, 2))
    for ext in ("safetensors", "npz"):
        path = str(tmp_path / f"w.{ext}")
        theirs.save_weights(path)
        layers = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))
        layers.load_weights(path)
        x = _x(2, 4)
        np.testing.assert_allclose(
            np.array(layers(nv.array(x))), np.array(theirs(mx.array(x))), rtol=1e-6
        )
        mine = str(tmp_path / f"n.{ext}")
        layers.save_weights(mine)
        back = mnn.Sequential(mnn.Linear(4, 8), mnn.Linear(8, 2))
        back.load_weights(mine)
        np.testing.assert_allclose(np.array(back(mx.array(x))), np.array(theirs(mx.array(x))))
    with pytest.raises(ValueError, match="Missing"):
        ours.load_weights(str(tmp_path / "w.safetensors"))


def test_load_weights_rejects_foreign_files(tmp_path):
    net = nn.Linear(2, 2)
    before = np.array(net.weight)
    for name, weights, message in [
        ("shape", {"weight": nv.zeros((3, 2)), "bias": nv.zeros((2,))}, "Expected shape"),
        ("extra", {"weight": nv.zeros((2, 2)), "bias": nv.zeros((2,)), "x": nv.zeros(1)}, "not in"),
        ("missing", {"weight": nv.zeros((2, 2))}, "Missing"),
    ]:
        path = str(tmp_path / f"{name}.safetensors")
        nv.save_safetensors(path, weights)
        with pytest.raises(ValueError, match=message):
            net.load_weights(path)
        np.testing.assert_array_equal(np.array(net.weight), before)


@pytest.mark.parametrize(
    "length, expected, slope",
    [(2, [3, 6], [5 / 3, 5 / 3, 2 / 3]), (4, [0, 2, 3, 6], [11 / 3, 5 / 3, 2 / 3])],
)
def test_grouped_causal_attention(device, length, expected, slope):
    q = nv.zeros((1, 2, length, 1))
    k = nv.zeros((1, 1, 3, 1))
    v = nv.array([[[[2.0], [4.0], [12.0]]]])

    def attend(value):
        return sdpa(q, k, value)

    np.testing.assert_allclose(np.ravel(attend(v).tolist()), expected * 2, atol=2e-5)
    dx = nv.grad(lambda value: attend(value).sum())(v)
    np.testing.assert_allclose(np.ravel(dx.tolist()), slope, atol=2e-5)


def test_projected_heads_merge_in_token_order(device):
    x = nv.array([[[1.0, 2.0], [3.0, 1.0], [1.0, 0.0]]])
    w = nv.array([[1.0, 1.0], [1.0, -1.0]])

    def block(inputs):
        h = (inputs @ w).reshape(1, -1, 2, 1).transpose(0, 2, 1, 3)
        y = sdpa(h, h, h)
        return inputs + y.transpose(0, 2, 1, 3).reshape(1, 3, -1)

    dx = nv.grad(lambda inputs: block(inputs).sum())(x)
    np.testing.assert_allclose(
        block(x).tolist(), [[[4.0, 1.0], [6.982014, 2.992582], [4.635147, 1.635147]]], atol=2e-5
    )
    np.testing.assert_allclose(
        dx.tolist(), [[[2.972262, 1.111765], [5.030345, 1.035803], [1.922152, 0.847896]]], atol=2e-5
    )


@pytest.mark.parametrize("backend", ["cpu", "metal", "cuda"])
def test_attention_cache(backend):
    if backend not in READY:
        pytest.skip(f"{backend} unavailable")
    with _use(backend):
        cache = nv.nn.AttentionCache(capacity=4)
        assert len(cache) == 0 and cache.capacity == 4

        def step(values):
            t = len(values)
            q = nv.array(np.zeros((1, 4, t, 64), np.float32))
            k = nv.array(np.zeros((1, 2, t, 64), np.float32))
            v = np.broadcast_to(np.array(values, np.float32)[:, None], k.shape).copy()
            out = cache.attend(q, k, nv.array(v))
            assert _native._is_evaluated(out)
            return np.array(out)[0, 0, :, 0]

        np.testing.assert_allclose(step([1, 3]), [1, 2])
        checkpoint = len(cache)
        np.testing.assert_allclose(step([5]), [3])
        with pytest.raises(ValueError, match="capacity.*2 requested.*1 available"):
            step([99, 99])
        assert len(cache) == 3
        np.testing.assert_allclose(step([7]), [4])
        with pytest.raises(ValueError, match="capacity"):
            step([99])
        assert len(cache) == 4
        cache.truncate(checkpoint)
        with pytest.raises(ValueError):
            cache.truncate(3)
        np.testing.assert_allclose(step([8, 12]), [4, 6])
        cache.clear()
        np.testing.assert_allclose(step([-3]), [-3])
        np.testing.assert_allclose(step([1]), [-1])

        # Cross the CUDA decode threshold, then overwrite both discarded tokens.
        cache = nv.nn.AttentionCache(capacity=40)
        step([0] * 30)
        step([31])
        np.testing.assert_allclose(step([33]), [2])
        cache.truncate(30)
        np.testing.assert_allclose(step([-31]), [-1])
        np.testing.assert_allclose(step([-33]), [-2])


def test_attention_cache_refuses_invalid_updates():
    with pytest.raises(ValueError, match="positive"):
        nv.nn.AttentionCache(0)
    cache = nv.nn.AttentionCache(3)
    x = nv.array(np.ones((1, 2, 1, 4), np.float32))
    cache.attend(x, x, x)
    with pytest.raises(ValueError):
        cache.attend(x, x, x[:, :1])
    with pytest.raises(ValueError):
        cache.attend(x[:, :1], x[:, :1], x[:, :1])
    with pytest.raises(ValueError, match="inference"):
        nv.grad(lambda q: cache.attend(q, x, x).sum())(x)
    assert len(cache) == 1


@pytest.mark.parametrize("mode", ["affine", "mxfp4"])
def test_quantize_matches_mlx(device, mode):
    def build(m):
        return m.Sequential(m.Embedding(32, 64), m.Linear(64, 64), m.Linear(64, 16))

    ours, theirs = build(nn), build(mnn)
    weights = mutils.tree_flatten(theirs.parameters())
    ours.update(tree_unflatten([(k, nv.array(np.array(v))) for k, v in weights]))
    kw = {"group_size": 32, "bits": 4, "mode": mode}
    nn.quantize(ours, **kw)
    mnn.quantize(theirs, **kw)
    assert type(ours.layers[1]).__name__ == type(theirs.layers[1]).__name__ == "QuantizedLinear"
    assert type(ours.layers[0]).__name__ == "QuantizedEmbedding"
    tokens = np.array([[1, 5, 31]])
    got, want = ours(nv.array(tokens)), theirs(mx.array(tokens))
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-4)
    keys = [k for k, _ in tree_flatten(ours.parameters())]
    assert keys == [k for k, _ in mutils.tree_flatten(theirs.parameters())]


def test_tied_weights_accumulate_like_mlx():
    w = np.random.default_rng(0).standard_normal((5, 3)).astype(np.float32)
    grads = []
    for core, layers in ((nv, nn), (mx, mnn)):
        embed = layers.Embedding(5, 3)
        embed.update({"weight": core.array(w)})
        _, g = layers.value_and_grad(embed, lambda m, x: m.as_linear(m(x)).sum())(
            embed, core.array([1, 2, 2])
        )
        grads.append(np.array(g["weight"]))
    np.testing.assert_allclose(grads[0], grads[1], rtol=1e-6)
