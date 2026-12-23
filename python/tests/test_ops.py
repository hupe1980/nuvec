"""Differential tests: each function against mlx.core on the same inputs.

Inputs vary dtype, broadcasting, layout (transposed, strided, broadcast views) and size
(including empty arrays). Results must match MLX's dtype, shape and values.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import nuvec as nv

mx = pytest.importorskip("mlx.core")
ml_dtypes = pytest.importorskip("ml_dtypes")


@pytest.fixture(autouse=True, params=["cpu", "gpu"] if nv.is_available(nv.gpu) else ["cpu"])
def device(request):
    """Every case on each device, in both libraries."""
    old = nv.default_device(), mx.default_device()
    nv.set_default_device(getattr(nv, request.param))
    mx.set_default_device(getattr(mx, request.param))
    yield request.param
    nv.set_default_device(old[0])
    mx.set_default_device(old[1])


DTYPES = {"float32": np.float32, "float16": np.float16, "int32": np.int32}
RNG = np.random.default_rng(0)


def host(x: Any) -> Any:
    """A NumPy value of an array result (or a tree of them)."""
    if isinstance(x, (list, tuple)):
        return [host(v) for v in x]
    if isinstance(x, (nv.array, mx.array)):
        if x.dtype in (nv.bfloat16, mx.bfloat16):
            x = x.astype(nv.float32 if isinstance(x, nv.array) else mx.float32)
        return np.array(x)
    return x


def same(f: Callable[..., Any], *inputs: np.ndarray, rtol: float = 2e-5, atol: float = 2e-6):
    """``f(module, *arrays)`` in nuvec and MLX gives the same dtype, shape and values."""
    expected = f(mx, *[mx.array(a) for a in inputs])
    actual = f(nv, *[nv.array(a) for a in inputs])
    assert_same(actual, expected, rtol, atol)
    return actual


def assert_same(actual: Any, expected: Any, rtol: float, atol: float) -> None:
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple)) and len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert_same(a, e, rtol, atol)
        return
    if isinstance(expected, mx.array):
        assert isinstance(actual, nv.array), type(actual)
        assert str(actual.dtype).split(".")[-1] == str(expected.dtype).split(".")[-1]
        assert actual.shape == expected.shape
        a, e = host(actual), host(expected)
        if np.issubdtype(e.dtype, np.inexact):
            low = expected.dtype in (mx.float16, mx.bfloat16)
            np.testing.assert_allclose(
                a, e, rtol=1e-2 if low else rtol, atol=1e-2 if low else atol, equal_nan=True
            )
        else:
            np.testing.assert_array_equal(a, e)
        return
    assert actual == expected


def data(shape: tuple[int, ...], dtype: Any = np.float32, low: float = -3, high: float = 3):
    if np.issubdtype(dtype, np.integer):
        return RNG.integers(int(low), int(high) + 1, shape).astype(dtype)
    if dtype is np.bool_:
        return RNG.random(shape) > 0.5
    return RNG.uniform(low, high, shape).astype(dtype)


# ── Element-wise ────────────────────────────────────────────────────────────

UNARY = {
    "abs": (-3, 3),
    "arccos": (-0.9, 0.9),
    "arccosh": (1.1, 4),
    "arcsin": (-0.9, 0.9),
    "arcsinh": (-3, 3),
    "arctan": (-3, 3),
    "arctanh": (-0.9, 0.9),
    "ceil": (-3, 3),
    "cos": (-3, 3),
    "cosh": (-3, 3),
    "degrees": (-3, 3),
    "erf": (-2, 2),
    "erfinv": (-0.9, 0.9),
    "exp": (-3, 3),
    "expm1": (-1, 1),
    "floor": (-3, 3),
    "log": (0.1, 4),
    "log10": (0.1, 4),
    "log1p": (-0.5, 3),
    "log2": (0.1, 4),
    "negative": (-3, 3),
    "radians": (-3, 3),
    "reciprocal": (0.5, 3),
    "rsqrt": (0.1, 4),
    "sigmoid": (-3, 3),
    "sign": (-3, 3),
    "sin": (-3, 3),
    "sinh": (-3, 3),
    "sqrt": (0, 4),
    "square": (-3, 3),
    "tan": (-1, 1),
    "tanh": (-3, 3),
    "isnan": (-3, 3),
    "isinf": (-3, 3),
    "isfinite": (-3, 3),
    "logical_not": (-1, 1),
    "stop_gradient": (-3, 3),
    "trunc": (-3, 3),
    "signbit": (-3, 3),
}

LAYOUTS = {
    "contiguous": lambda a: a,
    "transposed": lambda a: a.T,
    "strided": lambda a: a[::2, ::-1],
    "broadcast": lambda a: a[:1],
}


@pytest.mark.parametrize("name", sorted(UNARY))
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_unary(name, dtype, layout):
    low, high = UNARY[name]
    view = LAYOUTS[layout]
    same(lambda m, a: getattr(m, name)(view(a)), data((4, 6), DTYPES[dtype], low, high))


@pytest.mark.parametrize("name", ["abs", "negative", "sign", "square", "logical_not"])
def test_unary_integer(name):
    same(lambda m, a: getattr(m, name)(a), data((3, 5), np.int32))


@pytest.mark.parametrize("name", sorted(UNARY))
def test_unary_empty(name):
    same(lambda m, a: getattr(m, name)(a), np.zeros((0, 3), np.float32))


BINARY = [
    "add",
    "subtract",
    "multiply",
    "divide",
    "maximum",
    "minimum",
    "power",
    "floor_divide",
    "remainder",
    "logaddexp",
    "arctan2",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "logical_and",
    "logical_or",
]

SHAPES = [((3, 4), (3, 4)), ((3, 4), (4,)), ((2, 1, 3), (4, 3)), ((0, 3), (3,)), ((5,), ())]


@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("shapes", SHAPES, ids=str)
def test_binary_broadcasting(name, shapes):
    a, b = (data(s, np.float32, 0.5, 3) for s in shapes)
    same(lambda m, x, y: getattr(m, name)(x, y), a, b)


@pytest.mark.parametrize("name", ["add", "subtract", "multiply", "maximum", "minimum", "equal"])
@pytest.mark.parametrize("pair", [("int32", "float32"), ("float16", "float32"), ("int32", "int32")])
def test_binary_promotion(name, pair):
    a, b = (data((3, 4), DTYPES[d]) for d in pair)
    same(lambda m, x, y: getattr(m, name)(x, y), a, b)


@pytest.mark.parametrize(
    "name", ["bitwise_and", "bitwise_or", "bitwise_xor", "left_shift", "right_shift"]
)
def test_bitwise(name):
    a, b = data((3, 4), np.int32, 0, 7), data((4,), np.int32, 0, 3)
    same(lambda m, x, y: getattr(m, name)(x, y), a, b)


SCALARS = [2, 1.5, True, -3]


@pytest.mark.parametrize("scalar", SCALARS, ids=repr)
@pytest.mark.parametrize("dtype", ["float32", "float16", "int32"])
@pytest.mark.parametrize(
    "op",
    [
        lambda a, s: a + s,
        lambda a, s: s - a,
        lambda a, s: a * s,
        lambda a, s: s / (a * a + 1),
        lambda a, s: a**2,
        lambda a, s: a < s,
        lambda a, s: a == s,
        lambda a, s: a // 2,
    ],
    ids=["add", "rsub", "mul", "rdiv", "pow", "lt", "eq", "floordiv"],
)
def test_weak_scalars(op, dtype, scalar):
    same(lambda m, a: op(a, scalar), data((3, 4), DTYPES[dtype]))


def test_operators_on_bfloat16():
    x = data((3, 4))
    a, b = nv.array(x).astype(nv.bfloat16), mx.array(x).astype(mx.bfloat16)
    assert_same(a * 2 + 1.5, b * 2 + 1.5, 1e-2, 1e-2)


def test_scalar_overflow_raises():
    with pytest.raises(ValueError):
        nv.array([1, 2], dtype=nv.uint8) + 300


def test_clip_round_nan_to_num_isclose():
    x = data((4, 5))
    same(lambda m, a: m.clip(a, -1, 2), x)
    same(lambda m, a: m.clip(a, None, 0.5), x)
    same(lambda m, a: m.round(a, 1), x)
    same(lambda m, a: m.round(a), x)
    special = np.array([np.nan, np.inf, -np.inf, 1.0], np.float32)
    same(lambda m, a: m.nan_to_num(a), special)
    same(lambda m, a: m.nan_to_num(a, nan=1.0, posinf=2.0, neginf=-2.0), special)
    same(lambda m, a, b: m.isclose(a, b, rtol=0.1), x, x + 0.05)
    same(lambda m, a, b: m.allclose(a, b), x, x)
    same(lambda m, a, b: m.array_equal(a, b), x, x)
    same(lambda m, a: m.isposinf(a), special)
    same(lambda m, a: m.isneginf(a), special)
    same(lambda m, a, b: m.where(a > 0, a, b), x, -x)
    same(lambda m, a: m.where(a > 0, a, 0.0), x)
    same(lambda m, a, b: m.divmod(a, b), x, np.full((5,), 0.7, np.float32))


# ── Reductions and scans ────────────────────────────────────────────────────

REDUCTIONS = ["sum", "prod", "max", "min", "mean", "all", "any", "logsumexp", "var", "std"]
AXES = [None, 0, -1, (0, 2)]


@pytest.mark.parametrize("name", REDUCTIONS)
@pytest.mark.parametrize("axis", AXES, ids=str)
@pytest.mark.parametrize("keepdims", [False, True])
def test_reductions(name, axis, keepdims):
    x = data((2, 3, 4), np.float32, 0.5, 1.5)
    same(lambda m, a: getattr(m, name)(a, axis=axis, keepdims=keepdims), x, rtol=1e-4)
    same(
        lambda m, a: getattr(a.transpose(2, 0, 1), name)(axis=axis, keepdims=keepdims), x, rtol=1e-4
    )


def test_variance_ddof_and_integer_reductions():
    x = data((3, 4))
    same(lambda m, a: m.var(a, axis=1, ddof=1), x)
    same(lambda m, a: m.std(a, ddof=1), x)
    i = data((3, 4), np.int32)
    for name in ("sum", "prod", "max", "min", "mean"):
        same(lambda m, a, name=name: getattr(m, name)(a, axis=0), i)


@pytest.mark.parametrize("name", ["argmax", "argmin"])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_arg_reductions(name, axis):
    same(lambda m, a: getattr(m, name)(a, axis=axis), data((5, 7)))
    same(lambda m, a: getattr(m, name)(a, axis=axis, keepdims=True), data((5, 7)))


@pytest.mark.parametrize("name", ["cumsum", "cumprod", "cummax", "cummin", "logcumsumexp"])
@pytest.mark.parametrize("axis", [None, 0, 1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("inclusive", [False, True])
def test_scans(name, axis, reverse, inclusive):
    x = data((3, 4), np.float32, 0.5, 1.5)
    same(
        lambda m, a: getattr(m, name)(a, axis=axis, reverse=reverse, inclusive=inclusive),
        x,
        rtol=1e-4,
    )


def test_softmax_median_minmax_count():
    x = data((3, 5))
    same(lambda m, a: m.softmax(a), x)
    same(lambda m, a: m.softmax(a, axis=0), x)
    same(lambda m, a: m.softmax(a, axis=-1, precise=True), x)
    same(lambda m, a: m.median(a, axis=1), x)
    same(lambda m, a: m.count_nonzero(a > 0, axis=1), x)


# ── Creation ────────────────────────────────────────────────────────────────


def test_creation():
    same(lambda m: m.zeros((2, 3)))
    same(lambda m: m.ones(4, dtype=m.int32))
    same(lambda m: m.full((2, 2), 3.5))
    same(lambda m: m.full((2, 2), 3))
    same(lambda m: m.full((2, 3), m.array([1.0, 2.0, 3.0])))
    same(lambda m: m.full((2,), 7, dtype=m.float16))
    same(lambda m: m.arange(5))
    same(lambda m: m.arange(1, 10, 3))
    same(lambda m: m.arange(0.0, 1.0, 0.25))
    same(lambda m: m.arange(5, dtype=m.float32))
    same(lambda m: m.arange(10, 0, -3))
    same(lambda m: m.linspace(0, 1, 5))
    same(lambda m: m.linspace(-1, 1, 4, dtype=m.float16))
    same(lambda m: m.eye(3))
    same(lambda m: m.eye(3, 4, k=1))
    same(lambda m: m.identity(2, dtype=m.int32))
    same(lambda m: m.tri(3, 4, k=-1))
    for w in ("hanning", "hamming", "blackman", "bartlett"):
        same(lambda m, w=w: getattr(m, w)(7), rtol=1e-4, atol=1e-6)
    x = data((2, 3))
    same(lambda m, a: m.zeros_like(a), x)
    same(lambda m, a: m.ones_like(a, dtype=m.int32), x)
    same(lambda m, a: m.full_like(a, 2), x)
    same(
        lambda m, a, b: m.meshgrid(a, b),
        np.arange(3, dtype=np.float32),
        np.arange(2, dtype=np.float32),
    )
    same(
        lambda m, a, b: m.meshgrid(a, b, indexing="ij"),
        np.arange(3, dtype=np.float32),
        np.arange(2, dtype=np.float32),
    )


@pytest.mark.parametrize(
    "value",
    [
        1,
        2**40,
        1.5,
        True,
        1 + 2j,
        [1, 2, 3],
        [1, 2**40],
        [1, 2.5],
        [True, 2],
        [[1.0, 2.0], [3.0, 4.0]],
        [],
        [[]],
        [[[1], [2]]],
    ],
    ids=repr,
)
def test_array_from_python(value):
    same(lambda m: m.array(value))


@pytest.mark.parametrize(
    "dtype",
    [np.float64, np.float32, np.float16, np.int64, np.int8, np.uint16, np.bool_, np.complex64],
)
def test_array_from_numpy(dtype):
    x = data((2, 3)).astype(dtype)
    same(lambda m: m.array(x))
    same(lambda m: m.array(x.T))
    same(lambda m: m.array(x[:, ::2]))
    same(lambda m: m.array(np.float64(1.5)))


def test_array_from_bfloat16_numpy():
    x = data((2, 3)).astype(ml_dtypes.bfloat16)
    same(lambda m: m.array(x))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int8", "uint32", "bool_", "complex64"])
def test_array_with_dtype(dtype):
    same(lambda m: m.array([[1, 0, 2]], dtype=getattr(m, dtype)))
    same(
        lambda m: (
            m.array([0.5, -1.5], dtype=getattr(m, dtype)) if dtype != "uint32" else m.array([1])
        )
    )


# ── Shapes ──────────────────────────────────────────────────────────────────


def test_shape_ops():
    x = data((2, 3, 4))
    same(lambda m, a: m.reshape(a, (4, -1)), x)
    same(lambda m, a: a.reshape(6, 4), x)
    same(lambda m, a: m.transpose(a), x)
    same(lambda m, a: m.transpose(a, (1, 0, 2)), x)
    same(lambda m, a: a.transpose(2, 0, 1), x)
    same(lambda m, a: m.flatten(a, 1), x)
    same(lambda m, a: a.flatten(), x)
    same(lambda m, a: m.unflatten(a, 2, (2, 2)), x)
    same(lambda m, a: m.squeeze(m.expand_dims(a, (0, 2))), x)
    same(lambda m, a: m.expand_dims(a, -1), x)
    same(lambda m, a: m.swapaxes(a, 0, 2), x)
    same(lambda m, a: m.moveaxis(a, 0, -1), x)
    same(lambda m, a: m.broadcast_to(a[:, :1], (2, 3, 4)), x)
    same(lambda m, a: m.concatenate([a, a], axis=1), x)
    same(lambda m, a: m.concatenate([a, a], axis=None), x)
    same(lambda m, a: m.stack([a, a]), x)
    same(lambda m, a: m.stack([a, a], axis=-1), x)
    same(lambda m, a: m.split(a, 2, axis=2), x)
    same(lambda m, a: m.split(a, [1, 2], axis=1), x)
    same(lambda m, a: a.split(2, axis=0), x)
    same(lambda m, a: m.repeat(a, 2, axis=1), x)
    same(lambda m, a: m.repeat(a, 2), x)
    same(lambda m, a: m.tile(a, (2, 1, 1)), x)
    same(lambda m, a: m.pad(a, 1), x)
    same(lambda m, a: m.pad(a, [(0, 0), (1, 2), (0, 1)], constant_values=3), x)
    same(lambda m, a: m.pad(a, ((1, 1), (0, 0), (2, 2)), mode="edge"), x)
    same(lambda m, a: m.roll(a, 1), x)
    same(lambda m, a: m.roll(a, -2, axis=2), x)
    same(lambda m, a: m.roll(a, (1, 2), axis=(0, 1)), x)
    same(lambda m, a: m.atleast_1d(a[0, 0, 0]), x)
    same(lambda m, a: m.atleast_2d(a[0, 0]), x)
    same(lambda m, a: m.atleast_3d(a[0]), x)
    same(lambda m, a: m.broadcast_arrays(a, a[0]), x)
    same(lambda m, a: m.unstack(a, axis=1), x)
    assert nv.broadcast_shapes((2, 1), (3,)) == mx.broadcast_shapes((2, 1), (3,))


def test_matrix_ops():
    x = data((4, 4))
    same(lambda m, a: m.tril(a), x)
    same(lambda m, a: m.triu(a, 1), x)
    same(lambda m, a: m.diag(a), x)
    same(lambda m, a: m.diag(a[0], k=1), x)
    same(lambda m, a: m.diagonal(a, 1), x)
    same(lambda m, a: m.trace(a), x)
    same(lambda m, a: m.diff(a), x)
    same(lambda m, a: m.diff(a, n=2, axis=0), x)
    same(lambda m, a: m.flip(a), x)
    same(lambda m, a: m.flip(a, axis=1), x)


# ── Indexing ────────────────────────────────────────────────────────────────

KEYS = [
    0,
    -1,
    slice(1, 3),
    slice(None, None, -1),
    slice(None, None, 2),
    (1, 2),
    (slice(None), 1),
    (Ellipsis, 0),
    (None, 0),
    (0, None, slice(1, 3)),
    (slice(None), None),
    (Ellipsis, None),
    (slice(3, 1), 0),
    (-1, slice(None, None, -2)),
]


@pytest.mark.parametrize("key", KEYS, ids=repr)
def test_basic_indexing(key):
    same(lambda m, a: a[key], data((4, 5, 3)))


@pytest.mark.parametrize(
    "key",
    [
        lambda m: m.array([0, 2]),
        lambda m: m.array([[0, 1], [3, 2]]),
        lambda m: (m.array([0, 2]), m.array([1, 4])),
        lambda m: (slice(None), m.array([0, 4])),
        lambda m: (m.array([0, 1]), slice(None), m.array([2, 0])),
        lambda m: (Ellipsis, m.array([1, 0])),
        lambda m: (m.array([0, -1]), 1),
        lambda m: (1, m.array([0, 1]), slice(None)),
    ],
)
def test_advanced_indexing(key):
    same(lambda m, a: a[key(m)], data((4, 5, 3)))


def test_setitem_and_at():
    x = data((4, 5))

    def assign(m, a, key, value):
        a = m.array(a)
        b = a
        a[key] = value
        return b

    for key in (0, (1, 2), slice(1, 3), (slice(None), 0), (Ellipsis, slice(None, None, 2))):
        same(lambda m, a, key=key: assign(m, a, key, 7.0), x)
    same(lambda m, a: assign(m, a, m.array([0, 2]), 1.0), x)
    same(lambda m, a: assign(m, a, (m.array([0, 2]), m.array([1, 1])), m.array([5.0, 6.0])), x)
    same(lambda m, a: a.at[m.array([0, 0, 1])].add(1.0), x)
    same(lambda m, a: a.at[1:3].multiply(2.0), x)
    same(lambda m, a: a.at[:, 0].maximum(0.0), x)
    # Repeated positions accumulate, on scattered and on flattened (non-adjacent) keys.
    rep = np.array([0, 0, 1, 0], np.int32)
    v = data((4, 5)) + 2.0
    for op in ("subtract", "multiply", "divide", "maximum", "minimum"):
        same(lambda m, a, i, u, op=op: getattr(a.at[i], op)(u), x, rep, v)
        same(lambda m, a, i, op=op: getattr(a.at[i, m.array([1, 1, 1, 1])], op)(3.0), x, rep)
        same(lambda m, a, i, op=op: getattr(a.at[i, 1:3, None], op)(0.5), x, rep)

    def iadd(m, a):
        b = a
        a += 1
        return b

    same(iadd, x)


def test_take_and_scatter():
    x = data((4, 5))
    i = np.array([[0, 2], [1, 3]], np.int32)
    same(lambda m, a, b: m.take(a, b), x, i)
    same(lambda m, a, b: m.take(a, b, axis=1), x, i)
    same(lambda m, a, b: m.take_along_axis(a, b, axis=1), x[:2, :], i)
    same(lambda m, a, b: m.put_along_axis(a, b, m.array(9.0), axis=1), x[:2, :], i)
    same(lambda m, a: m.slice(a, m.array([1, 2]), [0, 1], [2, 2]), x)
    same(lambda m, a, b: m.slice_update(a, b, m.array([1]), [1]), x, np.ones((4, 2), np.float32))


# ── Sorting ─────────────────────────────────────────────────────────────────


def test_sorting():
    x = data((4, 6))
    same(lambda m, a: m.sort(a), x)
    same(lambda m, a: m.sort(a, axis=0), x)
    same(lambda m, a: m.sort(a, axis=None), x)
    same(lambda m, a: m.argsort(a), x)
    same(lambda m, a: m.sort(m.partition(a, 2)[:, :3]), x)
    same(lambda m, a: m.sort(m.topk(a, 2)), x)
    same(lambda m, a: m.sort(m.topk(a, 2, axis=0), axis=0), x)
    s = np.sort(data((8,)))
    same(lambda m, a, v: m.searchsorted(a, v), s, data((5,)))
    same(lambda m, a, v: m.searchsorted(a, v, side="right"), s, s[:3])


# ── Products and convolutions ───────────────────────────────────────────────


def test_products():
    a, b = data((2, 3, 4)), data((4, 5))
    same(lambda m, x, y: x @ y, a, b, rtol=1e-4)
    same(lambda m, x, y: m.matmul(x, y), a, b, rtol=1e-4)
    same(lambda m, x, y: m.matmul(x[0, 0], y), a, b, rtol=1e-4)
    same(lambda m, x, y: m.tensordot(x, y, axes=1), a, b, rtol=1e-4)
    same(lambda m, x, y: m.tensordot(x, y, axes=([2], [0])), a, b, rtol=1e-4)
    same(lambda m, x: m.inner(x, x), a, rtol=1e-4)
    same(lambda m, x, y: m.outer(x[0, 0], y[0]), a, b, rtol=1e-4)
    same(lambda m, x, y: m.kron(x[0], y[:2, :2]), a, b, rtol=1e-4)
    same(lambda m, x, y: m.einsum("bij,jk->bik", x, y), a, b, rtol=1e-4)
    same(lambda m, x: m.einsum("bii->b", x[:, :3, :3]), a, rtol=1e-4)
    same(lambda m, c, x, y: m.addmm(c, x, y, alpha=2.0, beta=0.5), data((3, 5)), a[0], b, rtol=1e-4)
    same(lambda m, x: m.vecdot(x, x), a, rtol=1e-4)


def test_convolutions():
    same(
        lambda m, x, w: m.conv1d(x, w, stride=2, padding=1),
        data((1, 9, 3)),
        data((4, 3, 3)),
        rtol=1e-4,
    )
    same(
        lambda m, x, w: m.conv2d(x, w, padding=(1, 0)),
        data((2, 6, 5, 3)),
        data((4, 3, 2, 3)),
        rtol=1e-4,
    )
    same(
        lambda m, x, w: m.conv2d(x, w, stride=2, groups=3),
        data((1, 6, 6, 3)),
        data((3, 3, 3, 1)),
        rtol=1e-4,
    )
    same(lambda m, x, w: m.conv_transpose1d(x, w), data((1, 5, 2)), data((3, 3, 2)), rtol=1e-4)
    same(
        lambda m, x, w: m.conv_general(x, w, stride=1, padding=([1, 0], [0, 1])),
        data((1, 5, 5, 2)),
        data((2, 3, 3, 2)),
        rtol=1e-4,
    )
    same(lambda m, a, v: m.convolve(a, v), data((7,)), data((3,)), rtol=1e-4)
    same(lambda m, a, v: m.convolve(a, v, mode="same"), data((7,)), data((3,)), rtol=1e-4)


def test_quantization_round_trip():
    w = data((8, 128))
    for kw in ({}, {"group_size": 32, "bits": 8}):
        same(lambda m, x, kw=kw: m.dequantize(*m.quantize(x, **kw), **kw), w, rtol=1e-4, atol=1e-4)
        same(
            lambda m, x, a, kw=kw: m.quantized_matmul(a, *m.quantize(x, **kw), **kw),
            w,
            data((3, 128)),
            rtol=1e-3,
            atol=1e-3,
        )


# ── Types ───────────────────────────────────────────────────────────────────


def test_dtype_objects():
    for name in ("bool_", "uint8", "int16", "int64", "float16", "bfloat16", "float32", "complex64"):
        d, e = getattr(nv, name), getattr(mx, name)
        assert d.size == e.size
        assert repr(d).split(".")[-1] == repr(e).split(".")[-1]
        assert nv.issubdtype(d, nv.floating) == mx.issubdtype(e, mx.floating)
        assert nv.issubdtype(d, nv.integer) == mx.issubdtype(e, mx.integer)
    assert nv.issubdtype(nv.floating, nv.inexact) and not nv.issubdtype(nv.integer, nv.floating)
    for d in ("float16", "bfloat16", "float32"):
        f, g = nv.finfo(getattr(nv, d)), mx.finfo(getattr(mx, d))
        assert (f.min, f.max, f.eps, f.bits) == (g.min, g.max, g.eps, g.bits)
    for d in ("int8", "uint16", "int64"):
        f, g = nv.iinfo(getattr(nv, d)), mx.iinfo(getattr(mx, d))
        assert (f.min, f.max, f.bits) == (g.min, g.max, g.bits)
    with pytest.raises(ValueError, match="not inexact"):
        nv.finfo(nv.int32)
    assert nv.result_type(nv.array([1], nv.int8), 2.0) == nv.float32
    assert nv.result_type(nv.float16, nv.float32) == nv.float32
    assert nv.can_cast(nv.int8, nv.int32) == mx.can_cast(mx.int8, mx.int32)
    assert nv.isdtype(nv.float32, "real floating")


# ── Errors raise at the call, as in MLX ─────────────────────────────────────


def test_errors():
    a = nv.ones((2, 3))
    with pytest.raises(ValueError, match=r"Shapes \(2,3\) and \(4,5\)"):
        a + nv.ones((4, 5))
    with pytest.raises(ValueError):
        a.reshape(4, 4)
    with pytest.raises(IndexError):
        nv.sum(a, axis=5)
    with pytest.raises(ValueError):
        a @ a
    with pytest.raises(ValueError, match="boolean indices"):
        a[nv.array([True, False])]
    with pytest.raises(IndexError):
        a[0, 0, 0]
    with pytest.raises(ValueError, match="non-uniform"):
        nv.array([[1, 2], [3]])
    with pytest.raises(ValueError, match="size 1"):
        a.item()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("vector", [False, True], ids=["scalar_gamma", "vector_gamma"])
@pytest.mark.parametrize(
    "shape",
    [(2, 6, 1, 2, 32, 8), (1, 12, 16, 32, 128, 128)],
    ids=["gqa", "kernel_heads"],
)
def test_gated_delta_update_matches_mlx(dtype, vector, shape):
    b, t, hk, hv, dk, dv = shape
    q = data((b, t, hk, dk), low=-1, high=1)
    k = data((b, t, hk, dk))
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = data((b, t, hv, dv), low=-1, high=1)
    gamma = data((b, t, hv, dk) if vector else (b, t, hv), low=0.7, high=1.0)
    beta = data((b, t, hv), low=0.0, high=1.0)
    state = data((b, hv, dv, dk), low=-0.5, high=0.5)
    mask = RNG.random((b, t)) > 0.3
    # MLX's chunked kernel (16 or more steps per chunk, scalar gates) sums in another order.
    tol = 1e-3 if t > 8 and not vector else 1e-4
    for initial, masked, state_at, every in [
        (False, False, None, False),
        (True, False, None, False),
        (True, True, None, False),
        (False, True, None, True),
        (True, False, None, True),
        (True, True, 2, False),
        (False, False, t - 1, False),
    ]:

        def f(
            m,
            q,
            k,
            v,
            gamma,
            beta,
            state,
            mask,
            initial=initial,
            masked=masked,
            state_at=state_at,
            every=every,
        ):
            low = getattr(m, dtype)
            return m.fast.gated_delta_update(
                q.astype(low),
                k.astype(low),
                v.astype(low),
                gamma,
                beta,
                initial_state=state if initial else None,
                mask=mask if masked else None,
                state_at=state_at,
                intermediate_states=every,
            )

        _, s = same(f, q, k, v, gamma, beta, state, mask, rtol=tol, atol=tol)
        assert len(s.shape) == 4 + (state_at is not None or every)
    with pytest.raises(ValueError):
        nv.fast.gated_delta_update(*map(nv.array, (q, k, v, gamma, beta)), state_at=0)
    with pytest.raises(ValueError):
        nv.fast.gated_delta_update(
            *map(nv.array, (q, k, v, gamma, beta)), state_at=1, intermediate_states=True
        )


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "int32", "int64", "uint8"])
@pytest.mark.parametrize(("start", "stop", "step"), [(0, 7, 1), (-3, 50_000, 2), (0, 255, 1)])
def test_arange_in_a_dtype_matches_mlx_for_exact_steps(dtype, start, stop, step):
    # MLX computes `start + i·step` in the dtype (inexact for half types past 2^11 and
    # wrapping for unsigned negatives); nuvec rounds the exact value once.
    if stop > 2048 and dtype in ("float16", "bfloat16", "uint8"):
        pytest.skip("MLX's value is not the exact one here")
    got = nv.arange(start, stop, step, dtype=getattr(nv, dtype))
    want = mx.arange(start, stop, step, dtype=getattr(mx, dtype))
    assert got.dtype == getattr(nv, dtype)
    np.testing.assert_array_equal(host(got), host(want))


@pytest.mark.parametrize("n", [7, 40_000])
@pytest.mark.parametrize(("step", "dtype"), [(0.1, "float16"), (1.5, "float16"), (0.1, "float32")])
def test_arange_rounds_once_to_the_dtype(n, step, dtype):
    # `start + i·step` in float64, rounded once (not through float32), on every device.
    got = nv.arange(-3, n * step, step, dtype=getattr(nv, dtype))
    want = (-3 + np.arange(len(got)) * float(step)).astype(getattr(np, dtype))
    np.testing.assert_array_equal(host(got), want)
