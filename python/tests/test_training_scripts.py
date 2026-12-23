"""MLX's example training loops with only the imports changed: a transformer language model
and an MNIST-shaped MLP, step by step against MLX from the same initial weights."""

from functools import partial
from itertools import pairwise

import numpy as np
import pytest

import nuvec
import nuvec.nn
import nuvec.optimizers
import nuvec.utils

mlx_core = pytest.importorskip("mlx.core")
mlx_nn = pytest.importorskip("mlx.nn")
mlx_optimizers = pytest.importorskip("mlx.optimizers")
mlx_utils = pytest.importorskip("mlx.utils")

LIBS = {
    "nuvec": (nuvec, nuvec.nn, nuvec.optimizers, nuvec.utils),
    "mlx": (mlx_core, mlx_nn, mlx_optimizers, mlx_utils),
}


def _language_model(mx, nn):
    class TransformerLM(nn.Module):
        def __init__(self, vocab: int, layers: int, dims: int, heads: int):
            super().__init__()
            self.embedding = nn.Embedding(vocab, dims)
            self.pe = nn.SinusoidalPositionalEncoding(dims)
            self.transformer = nn.TransformerEncoder(layers, dims, heads, norm_first=True)
            self.out_proj = nn.Linear(dims, vocab)

        def __call__(self, x):
            length = x.shape[1]
            mask = nn.MultiHeadAttention.create_additive_causal_mask(length)
            x = self.embedding(x) + self.pe(mx.arange(length))
            return self.out_proj(self.transformer(x, mask))

    return TransformerLM(vocab=50, layers=2, dims=32, heads=4)


def _mlp(mx, nn):
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [784, 64, 64, 10]
            self.layers = [nn.Linear(i, o) for i, o in pairwise(dims)]

        def __call__(self, x):
            for layer in self.layers[:-1]:
                x = nn.relu(layer(x))
            return self.layers[-1](x)

    return MLP()


_rng = np.random.default_rng(7)
_TOKENS = _rng.integers(0, 50, (8, 17))
_IMAGES = _rng.random((64, 784), dtype=np.float32)
_DIGITS = _rng.integers(0, 10, 64)


def _train(lib, build, optimizer, compiled):
    mx, nn, optim, utils = LIBS[lib]
    model = build(mx, nn)
    # Both start from one seeded MLX initialization: the two agree to the last bit at step
    # one, and an unstable start would amplify rounding differences within 20 steps.
    mlx_core.random.seed(0)
    initial = mlx_utils.tree_flatten(build(mlx_core, mlx_nn).parameters())
    weights = [(k, np.array(v)) for k, v in initial]
    model.update(utils.tree_unflatten([(k, mx.array(v)) for k, v in weights]))
    opt = optimizer(optim)
    if build is _language_model:
        batch = (mx.array(_TOKENS[:, :-1]), mx.array(_TOKENS[:, 1:]))
    else:
        batch = (mx.array(_IMAGES), mx.array(_DIGITS))

    def loss_fn(model, x, y):
        return nn.losses.cross_entropy(model(x), y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        return loss

    if compiled:
        state = [model.state, opt.state]
        step = partial(mx.compile, inputs=state, outputs=state)(step)
    losses = []
    for _ in range(20):
        loss = step(*batch)
        mx.eval(model.state, opt.state)
        losses.append(loss.item())
    return np.array(losses)


@pytest.mark.parametrize("build", [_language_model, _mlp], ids=["transformer-lm", "mnist-mlp"])
@pytest.mark.parametrize(
    "optimizer",
    [
        lambda o: o.SGD(learning_rate=0.1),
        lambda o: o.Adam(learning_rate=3e-3),
        lambda o: o.AdamW(learning_rate=3e-3),
    ],
    ids=["sgd", "adam", "adamw"],
)
@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_training_matches_mlx(build, optimizer, compiled, device):
    if device == "gpu" and not nuvec.metal.is_available():
        pytest.skip("no Metal device")
    # Dropout is off: the two libraries draw different random bits.
    with nuvec.stream(getattr(nuvec, device)), mlx_core.stream(getattr(mlx_core, device)):
        got = _train("nuvec", build, optimizer, compiled)
        want = _train("mlx", build, optimizer, compiled)
    assert got[-1] < got[0]
    # On the GPU, embedding gradients add repeated tokens with float atomics in either
    # library, in a varying order that training amplifies.
    rtol = 1e-4 if device == "cpu" else 1e-2
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-5)
