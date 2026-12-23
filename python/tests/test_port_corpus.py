"""MLX documentation snippets run unchanged with ``import nuvec as mx``.

Each snippet leaves its answer in ``result``; with MLX installed, the same snippet runs
against ``mlx.core`` too and the answers must agree.
"""

import textwrap

import numpy as np
import pytest

import nuvec

SNIPPETS = {
    "quick_start": """
        a = mx.array([1, 2, 3, 4])
        b = mx.array([1.0, 2.0, 3.0, 4.0])
        c = a + b
        mx.eval(c)
        result = [a.shape, a.dtype == mx.int32, b.dtype == mx.float32, c]
    """,
    "lazy_evaluation": """
        def fun(x):
            a = mx.exp(x)
            b = mx.sum(a)
            return a, b

        a, b = fun(mx.arange(4, dtype=mx.float32))
        mx.eval(a, b)
        result = [a, b, b.item()]
    """,
    "grad": """
        x = mx.array(0.0)
        result = [mx.sin(x), mx.grad(mx.sin)(x), mx.grad(mx.grad(mx.sin))(x)]
    """,
    "value_and_grad_loss": """
        def loss_fn(w, x, y):
            return mx.mean(mx.square(w * x - y))

        w = mx.array(1.0)
        x = mx.array([0.5, -0.5])
        y = mx.array([1.5, -1.5])
        loss, dloss_dw = mx.value_and_grad(loss_fn)(w, x, y)
        grad_fn = mx.grad(loss_fn, argnums=(0, 1))
        result = [loss, dloss_dw, *grad_fn(w, x, y)]
    """,
    "grad_dict_params": """
        def loss_fn(params, x, y):
            w, b = params["weight"], params["bias"]
            h = w * x + b
            return mx.mean(mx.square(h - y))

        params = {"weight": mx.array(1.0), "bias": mx.array(0.0)}
        x = mx.array([0.5, -0.5])
        y = mx.array([1.5, -1.5])
        grads = mx.grad(loss_fn)(params, x, y)
        result = [grads["weight"], grads["bias"]]
    """,
    "stop_gradient": """
        def loss_fn(w, x):
            return mx.sum(mx.stop_gradient(w) * x + w * w)

        result = mx.grad(loss_fn)(mx.array([1.0, 2.0]), mx.array([3.0, 4.0]))
    """,
    "vmap": """
        xs = mx.random.uniform(shape=(4, 100), key=mx.random.key(0))
        ys = mx.random.uniform(shape=(100, 4), key=mx.random.key(1))

        def naive_add(xs, ys):
            return [xs[i] + ys[:, i] for i in range(xs.shape[0])]

        vmap_add = mx.vmap(lambda x, y: x + y, in_axes=(0, 1))
        result = [mx.stack(naive_add(xs, ys)), vmap_add(xs, ys)]
    """,
    "compile": """
        def fun(x, y):
            return mx.exp(-x) + y

        x = mx.array(1.0)
        y = mx.array(2.0)
        compiled_fun = mx.compile(fun)
        result = [fun(x, y), compiled_fun(x, y), compiled_fun(mx.array([1.0, 2.0]), y)]
    """,
    "compile_gelu": """
        import math

        def gelu(x):
            return x * (1 + mx.erf(x / math.sqrt(2))) / 2

        x = mx.random.uniform(shape=(32, 64), key=mx.random.key(0))
        result = [gelu(x), mx.compile(gelu)(x)]
    """,
    "indexing": """
        arr = mx.arange(10)
        result = [arr[3], arr[-2], arr[2:8:2], arr[::-1], arr[None].shape]
        arr = mx.arange(8).reshape(2, 2, 2)
        result += [arr[:, :, 0], arr[..., 0], arr[mx.array([0, 1])]]
    """,
    "in_place_updates": """
        a = mx.array([1, 2, 3])
        a[2] = 0
        b = a
        b[2] = 4
        idx = mx.array([0, 1, 0, 1])
        c = mx.array([0, 0])
        c[idx] += 1
        d = mx.array([0, 0])
        d = d.at[idx].add(1)
        result = [a, b, c, d]
    """,
    "random_keys": """
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        result = [
            mx.random.uniform(key=k1, shape=(3,)),
            mx.random.normal(key=k2, shape=(2, 2)),
            mx.random.randint(0, 5, (4,), key=key),
        ]
    """,
    "random_seed": """
        mx.random.seed(42)
        a = mx.random.uniform(shape=(3,))
        mx.random.seed(42)
        b = mx.random.uniform(shape=(3,))
        result = [a, b]
    """,
    "streams_and_devices": """
        a = mx.random.uniform(shape=(8,), key=mx.random.key(0))
        b = mx.random.uniform(shape=(8,), key=mx.random.key(1))
        c = mx.add(a, b, stream=mx.cpu)
        d = mx.add(a, b, stream=mx.gpu) if mx.is_available(mx.gpu) else c
        with mx.stream(mx.cpu):
            e = mx.multiply(c, d)
        result = [c, d, e, mx.default_device() == mx.Device(mx.default_device().type)]
    """,
    "dtypes": """
        a = mx.array([1, 2, 3], dtype=mx.float16)
        result = [
            a.dtype == mx.float16,
            mx.issubdtype(a.dtype, mx.floating),
            mx.issubdtype(mx.int32, mx.integer),
            a.astype(mx.int32),
            mx.finfo(mx.float16).max,
            mx.iinfo(mx.int8).min,
        ]
    """,
    "numpy_conversion": """
        import numpy as np

        a = mx.arange(3)
        b = np.array(a)
        c = mx.array(b)
        result = [b.tolist(), c, mx.array(np.float64(2.5)).dtype == mx.float32]
    """,
    "linear_regression": """
        num_features, num_examples = 10, 64
        w_star = mx.random.normal((num_features,), key=mx.random.key(0))
        X = mx.random.normal((num_examples, num_features), key=mx.random.key(1))
        y = X @ w_star + 1e-2 * mx.random.normal((num_examples,), key=mx.random.key(2))

        def loss_fn(w):
            return 0.5 * mx.mean(mx.square(X @ w - y))

        grad_fn = mx.grad(loss_fn)
        w = 1e-2 * mx.random.normal((num_features,), key=mx.random.key(3))
        for _ in range(100):
            w = w - 0.5 * grad_fn(w)
            mx.eval(w)
        result = [loss_fn(w) < 1e-3, mx.abs(w - w_star).max() < 0.05]
    """,
    "logistic_regression": """
        X = mx.random.normal((32, 4), key=mx.random.key(0))
        w_true = mx.array([1.0, -2.0, 0.5, 0.0])
        y = (X @ w_true) > 0

        def loss_fn(w):
            logits = X @ w
            return mx.mean(mx.logaddexp(0.0, logits) - y * logits)

        w = mx.zeros((4,))
        for _ in range(50):
            loss, g = mx.value_and_grad(loss_fn)(w)
            w = w - 1.0 * g
        result = [loss < 0.3, mx.sign(w[:2])]
    """,
    "reductions": """
        a = mx.arange(12, dtype=mx.float32).reshape(3, 4)
        result = [
            a.sum(), a.sum(axis=0), mx.mean(a, axis=1, keepdims=True), mx.max(a, axis=(0, 1)),
            mx.argmax(a, axis=1), mx.var(a), mx.cumsum(a, axis=1), mx.logsumexp(a, axis=-1),
        ]
    """,
    "shapes": """
        a = mx.arange(24).reshape(2, 3, 4)
        result = [
            a.transpose(2, 0, 1).shape, mx.swapaxes(a, 0, 2).shape, a.flatten().shape,
            mx.expand_dims(a, 0).shape, mx.concatenate([a, a], axis=1).shape,
            mx.stack([a, a]).shape, [p.shape for p in mx.split(a, 2, axis=2)],
            mx.pad(a, ((0, 0), (1, 1), (0, 0))).shape, mx.moveaxis(a, 0, -1).shape,
        ]
    """,
    "attention": """
        q = mx.random.normal((1, 2, 4, 8), key=mx.random.key(0))
        k = mx.random.normal((1, 2, 4, 8), key=mx.random.key(1))
        v = mx.random.normal((1, 2, 4, 8), key=mx.random.key(2))
        scale = 8 ** -0.5
        fused = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
        scores = (q * scale) @ k.swapaxes(-1, -2)
        mask = mx.triu(mx.full((4, 4), -mx.inf), k=1)
        ref = mx.softmax(scores + mask, axis=-1) @ v
        result = [fused, ref]
    """,
    "norms_and_rope": """
        x = mx.random.normal((2, 3, 8), key=mx.random.key(0))
        w = mx.ones((8,))
        result = [
            mx.fast.rms_norm(x, w, 1e-5),
            mx.fast.layer_norm(x, w, None, 1e-5),
            mx.fast.rope(x, 8, traditional=False, base=10000.0, scale=1.0, offset=2),
        ]
    """,
    "quantization": """
        w = mx.random.normal((64, 128), key=mx.random.key(0))
        wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
        w_hat = mx.dequantize(wq, scales, biases, group_size=64, bits=4)
        x = mx.random.normal((2, 128), key=mx.random.key(1))
        y = mx.quantized_matmul(x, wq, scales, biases, transpose=True, group_size=64, bits=4)
        result = [wq.dtype == mx.uint32, wq.shape, scales.shape, w_hat, y]
    """,
    "conv": """
        x = mx.random.normal((1, 8, 8, 3), key=mx.random.key(0))
        w = mx.random.normal((4, 3, 3, 3), key=mx.random.key(1))
        result = [mx.conv2d(x, w, padding=1), mx.conv2d(x, w, stride=2)]
    """,
    "einsum_and_linalg_products": """
        a = mx.arange(6, dtype=mx.float32).reshape(2, 3)
        b = mx.arange(12, dtype=mx.float32).reshape(3, 4)
        result = [
            mx.einsum("ij,jk->ik", a, b), mx.tensordot(a, b, axes=1), mx.outer(a[0], a[1]),
            mx.inner(a, a), mx.matmul(a, b), mx.addmm(mx.ones((2, 4)), a, b, alpha=2.0),
        ]
    """,
    "sort_and_topk": """
        a = mx.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
        result = [mx.sort(a), mx.argsort(a), mx.sort(mx.topk(a, 3)), mx.partition(a, 2)[2]]
    """,
}


def run(snippet: str, module) -> object:
    scope = {"mx": module}
    exec(textwrap.dedent(snippet), scope)  # noqa: S102
    return scope["result"]


def flat(x):
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in flat(v)]
    if hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, np.ndarray):
        return [np.array(x.astype(type(x)([0.0]).dtype) if "bfloat" in str(x.dtype) else x)]
    return [x]


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippet(name):
    ours = run(SNIPPETS[name], nuvec)
    try:
        import mlx.core as mlx
    except ImportError:
        return
    theirs = run(SNIPPETS[name], mlx)
    for a, b in zip(flat(ours), flat(theirs), strict=True):
        if isinstance(b, np.ndarray):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)
        else:
            assert a == b, (a, b)


def test_corpus_size():
    assert len(SNIPPETS) >= 25
