"""Differential tests: ``nuvec.linalg`` against ``mlx.core.linalg`` on the same inputs.

MLX runs the decompositions only on a CPU stream; nuvec also accepts a GPU stream and must
give the CPU's result there. Factors with a free sign (QR, SVD, eigenvectors) are compared
after normalizing the signs, or through their reconstruction.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import nuvec as nv

mx = pytest.importorskip("mlx.core")

RNG = np.random.default_rng(7)
STREAMS = ["cpu", "gpu"] if nv.is_available(nv.gpu) else ["cpu"]
TOL = {np.float16: (2e-3, 2e-3), np.float32: (2e-4, 2e-5), np.float64: (1e-10, 1e-12)}


def host(x: Any) -> Any:
    if isinstance(x, (list, tuple)):
        return [host(v) for v in x]
    return np.array(x)


def check(actual: Any, expected: Any, rtol: float, atol: float) -> None:
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            check(a, e, rtol, atol)
        return
    assert isinstance(actual, nv.array), type(actual)
    assert str(actual.dtype).split(".")[-1] == str(expected.dtype).split(".")[-1]
    assert actual.shape == expected.shape
    a, e = host(actual), host(expected)
    if np.issubdtype(e.dtype, np.inexact):
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
    else:
        np.testing.assert_array_equal(a, e)


def arr(m: Any, a: np.ndarray) -> Any:
    """``a`` in module ``m``, keeping float64."""
    return m.array(a, dtype=m.float64) if a.dtype == np.float64 else m.array(a)


def same(f: Callable[..., Any], *inputs: np.ndarray, stream: str, dtype: Any = np.float32):
    """``f(module.linalg, *arrays, stream)``: nuvec on ``stream``, MLX on the CPU."""
    expected = f(mx.linalg, *[arr(mx, a) for a in inputs], mx.cpu)
    actual = f(nv.linalg, *[arr(nv, a) for a in inputs], getattr(nv, stream))
    check(actual, expected, *TOL[dtype])
    return actual


def general(*shape: int, dtype: Any = np.float32) -> np.ndarray:
    return RNG.uniform(-1, 1, shape).astype(dtype)


def spd(*shape: int, dtype: Any = np.float32) -> np.ndarray:
    a = RNG.uniform(-1, 1, shape)
    n = shape[-1]
    return (a @ np.swapaxes(a, -1, -2) + n * np.eye(n)).astype(dtype)


def triangular(*shape: int, upper: bool, dtype: Any = np.float32) -> np.ndarray:
    a = RNG.uniform(-1, 1, shape) + 3 * np.eye(shape[-1])
    return (np.triu(a) if upper else np.tril(a)).astype(dtype)


SQUARE = [(3, 3), (5, 5), (2, 4, 4)]
RECT = [(4, 3), (3, 5), (2, 4, 3)]
DTYPES = [np.float32, np.float64]


# ── Unique results: compare values directly ────────────────────────────────


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SQUARE)
@pytest.mark.parametrize("name", ["inv", "det", "slogdet", "lu", "lu_factor", "pinv"])
def test_square(name, shape, dtype, stream):
    a = general(*shape, dtype=dtype) + 2 * np.eye(shape[-1], dtype=dtype)
    same(lambda m, x, s: getattr(m, name)(x, stream=s), a, stream=stream, dtype=dtype)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", RECT)
def test_rectangular(shape, dtype, stream):
    a = general(*shape, dtype=dtype)
    same(lambda m, x, s: m.pinv(x, stream=s), a, stream=stream, dtype=dtype)
    same(lambda m, x, s: m.svd(x, False, stream=s), a, stream=stream, dtype=dtype)
    same(lambda m, x, s: m.svd(x, compute_uv=False, stream=s), a, stream=stream, dtype=dtype)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("shape", SQUARE)
def test_symmetric(shape, upper, dtype, stream):
    a = spd(*shape, dtype=dtype)
    uplo = "U" if upper else "L"
    same(lambda m, x, s: m.cholesky(x, upper, stream=s), a, stream=stream, dtype=dtype)
    same(lambda m, x, s: m.eigvalsh(x, uplo, stream=s), a, stream=stream, dtype=dtype)
    same(lambda m, x, s: m.eigvalsh(x, UPLO=uplo, stream=s), a, stream=stream, dtype=dtype)
    factor = np.array(mx.linalg.cholesky(arr(mx, a), upper=upper, stream=mx.cpu))
    same(
        lambda m, x, s: m.cholesky_inv(x, upper=upper, stream=s),
        factor,
        stream=stream,
        dtype=dtype,
    )
    t = triangular(*shape, upper=upper, dtype=dtype)
    same(lambda m, x, s: m.tri_inv(x, upper, stream=s), t, stream=stream, dtype=dtype)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_solve(dtype, stream):
    a = general(4, 4, dtype=dtype) + 3 * np.eye(4, dtype=dtype)
    for b in (general(4, dtype=dtype), general(4, 2, dtype=dtype)):
        same(lambda m, x, y, s: m.solve(x, y, stream=s), a, b, stream=stream, dtype=dtype)
    batched = np.stack([a, a.T])
    same(
        lambda m, x, y, s: m.solve(x, y, stream=s),
        batched,
        general(2, 4, 3, dtype=dtype),
        stream=stream,
        dtype=dtype,
    )
    # MLX 0.33 fails to broadcast one matrix against a batch of right-hand sides.
    b = general(3, 4, 2, dtype=dtype)
    x = nv.linalg.solve(arr(nv, a), arr(nv, b), stream=getattr(nv, stream))
    np.testing.assert_allclose(a @ host(x), b, rtol=1e-4, atol=1e-5)
    for upper in (False, True):
        t = triangular(4, 4, upper=upper, dtype=dtype)
        b = general(4, 3, dtype=dtype)
        same(
            lambda m, x, y, s, upper=upper: m.solve_triangular(x, y, upper=upper, stream=s),
            t,
            b,
            stream=stream,
            dtype=dtype,
        )


@pytest.mark.parametrize("stream", STREAMS)
def test_singular_slogdet(stream):
    same(lambda m, x, s: m.slogdet(x, stream=s), np.zeros((2, 2), np.float32), stream=stream)


# ── Free signs: normalize, or compare reconstructions ───────────────────────


def roots(z: np.ndarray) -> np.ndarray:
    """Eigenvalues in a canonical order."""
    return np.sort_complex(np.round(z, 4))


def signs(x: np.ndarray, axis: int) -> np.ndarray:
    """Flip each vector along ``axis`` so its largest entry is positive."""
    idx = np.expand_dims(np.argmax(np.abs(x), axis=axis), axis)
    return x * np.sign(np.take_along_axis(x, idx, axis))


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SQUARE + RECT)
def test_qr(shape, dtype, stream):
    a = general(*shape, dtype=dtype)
    q, r = nv.linalg.qr(arr(nv, a), stream=getattr(nv, stream))
    eq, er = mx.linalg.qr(arr(mx, a), stream=mx.cpu)
    assert (q.shape, r.shape, q.dtype, r.dtype) == (
        eq.shape,
        er.shape,
        getattr(nv, str(eq.dtype).split(".")[-1]),
        getattr(nv, str(er.dtype).split(".")[-1]),
    )
    rtol, atol = TOL[dtype]
    np.testing.assert_allclose(signs(host(q), -2), signs(host(eq), -2), rtol=rtol, atol=10 * atol)
    np.testing.assert_allclose(host(q) @ host(r), a, rtol=rtol, atol=10 * atol)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SQUARE + RECT)
def test_svd(shape, dtype, stream):
    a = general(*shape, dtype=dtype)
    u, s, vt = nv.linalg.svd(arr(nv, a), stream=getattr(nv, stream))
    eu, es, evt = mx.linalg.svd(arr(mx, a), stream=mx.cpu)
    assert (u.shape, s.shape, vt.shape) == (eu.shape, es.shape, evt.shape)
    rtol, atol = TOL[dtype]
    np.testing.assert_allclose(host(s), host(es), rtol=rtol, atol=atol)
    k = min(shape[-2:])
    us = host(u)[..., :k] * host(s)[..., None, :]
    np.testing.assert_allclose(us @ host(vt)[..., :k, :], a, rtol=rtol, atol=10 * atol)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SQUARE)
def test_eigh(shape, dtype, stream):
    a = spd(*shape, dtype=dtype)
    w, v = nv.linalg.eigh(arr(nv, a), stream=getattr(nv, stream))
    ew, ev = mx.linalg.eigh(arr(mx, a), stream=mx.cpu)
    rtol, atol = TOL[dtype]
    check(w, ew, rtol, atol)
    assert v.shape == ev.shape
    np.testing.assert_allclose(signs(host(v), -2), signs(host(ev), -2), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("shape", SQUARE)
def test_eig(shape, stream):
    a = general(*shape)
    w, v = nv.linalg.eig(nv.array(a), stream=getattr(nv, stream))
    ew = mx.linalg.eigvals(mx.array(a), stream=mx.cpu)
    assert w.dtype == nv.complex64 and v.dtype == nv.complex64
    assert w.shape == ew.shape and v.shape == shape
    np.testing.assert_allclose(roots(host(w)), roots(host(ew)), atol=1e-3)
    vals = nv.linalg.eigvals(nv.array(a), stream=getattr(nv, stream))
    np.testing.assert_allclose(roots(host(vals)), roots(host(ew)), atol=1e-3)
    av = a.astype(np.complex64) @ host(v)
    np.testing.assert_allclose(av, host(v) * host(w)[..., None, :], atol=1e-4)


def complex_general(*shape: int) -> np.ndarray:
    return (RNG.uniform(-1, 1, shape) + 1j * RNG.uniform(-1, 1, shape)).astype(np.complex64)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("shape", [(3, 3), (4, 2), (2, 3, 5)])
def test_complex_svd(shape, stream):
    a = complex_general(*shape)
    s = same(lambda m, x, st: m.svd(x, False, stream=st), a, stream=stream)
    u, s2, vt = nv.linalg.svd(nv.array(a), stream=getattr(nv, stream))
    eu, _, evt = mx.linalg.svd(mx.array(a), stream=mx.cpu)
    assert (u.dtype, s2.dtype, vt.dtype) == (nv.complex64, nv.float32, nv.complex64)
    assert (u.shape, vt.shape) == (eu.shape, evt.shape)
    k = min(shape[-2:])
    rec = (host(u)[..., :k] * host(s)[..., None, :]) @ host(vt)[..., :k, :]
    np.testing.assert_allclose(rec, a, atol=1e-5)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("uplo", ["L", "U"])
def test_complex_eigh(uplo, stream):
    a = complex_general(2, 4, 4)
    h = a + np.conj(np.swapaxes(a, -1, -2))
    same(lambda m, x, st: m.eigvalsh(x, uplo, stream=st), h, stream=stream)
    w, v = nv.linalg.eigh(nv.array(h), uplo, stream=getattr(nv, stream))
    assert (w.dtype, v.dtype) == (nv.float32, nv.complex64)
    rec = (host(v) * host(w)[..., None, :]) @ np.conj(np.swapaxes(host(v), -1, -2))
    np.testing.assert_allclose(rec, h, atol=1e-5)


@pytest.mark.parametrize("stream", STREAMS)
def test_complex_eig(stream):
    a = complex_general(4, 4)
    w = nv.linalg.eigvals(nv.array(a), stream=getattr(nv, stream))
    ew = mx.linalg.eigvals(mx.array(a), stream=mx.cpu)
    np.testing.assert_allclose(np.sort_complex(host(w)), np.sort_complex(host(ew)), atol=1e-5)
    w, v = nv.linalg.eig(nv.array(a), stream=getattr(nv, stream))
    np.testing.assert_allclose(a @ host(v), host(v) * host(w)[None, :], atol=1e-5)


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("dtype", [np.int32, np.float16])
def test_determinant_dtypes(dtype, stream):
    a = np.array([[1, 2], [3, 4]], dtype)
    tol = np.float16 if dtype is np.float16 else np.float32
    same(lambda m, x, s: m.det(x, stream=s), a, stream=stream, dtype=tol)
    same(lambda m, x, s: m.slogdet(x, stream=s), a, stream=stream, dtype=tol)


# ── Norms and the GPU-capable aliases ───────────────────────────────────────

NORM_CASES: list[Callable[[Any, Any, Any], Any]] = [
    lambda m, x, s: m.norm(x, stream=s),
    lambda m, x, s: m.norm(x, axis=-1, stream=s),
    lambda m, x, s: m.norm(x, 1, axis=[1, 2], stream=s),
    lambda m, x, s: m.norm(x, -1, axis=(2, 1), keepdims=True, stream=s),
    lambda m, x, s: m.norm(x, float("inf"), axis=[1, 2], stream=s),
    lambda m, x, s: m.norm(x, "fro", axis=[0, 2], stream=s),
    lambda m, x, s: m.norm(x, "nuc", axis=[-2, -1], stream=s),
    lambda m, x, s: m.norm(x, 2, axis=[1, 2], stream=s),
    lambda m, x, s: m.norm(x, -2, axis=[1, 2], keepdims=True, stream=s),
    lambda m, x, s: m.norm(x, 3, axis=0, stream=s),
    lambda m, x, s: m.norm(x, 0, axis=1, stream=s),
    lambda m, x, s: m.matrix_norm(x, stream=s),
    lambda m, x, s: m.matrix_norm(x, keepdims=True, ord="nuc", stream=s),
    lambda m, x, s: m.matrix_norm(x, ord=1, stream=s),
    lambda m, x, s: m.matrix_norm(x, ord=-float("inf"), stream=s),
    lambda m, x, s: m.matrix_norm(x, ord=2, stream=s),
    lambda m, x, s: m.vector_norm(x, stream=s),
    lambda m, x, s: m.vector_norm(x, keepdims=True, stream=s),
    lambda m, x, s: m.vector_norm(x, axis=-1, ord=1, stream=s),
    lambda m, x, s: m.vector_norm(x, axis=[0, 2], ord=3, keepdims=True, stream=s),
    lambda m, x, s: m.vector_norm(x, axis=(1, 0), ord=float("inf"), stream=s),
    lambda m, x, s: m.vector_norm(x, axis=1, ord=0, stream=s),
]


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("case", range(len(NORM_CASES)))
def test_norms(case, stream):
    same(NORM_CASES[case], general(2, 3, 4), stream=stream)


@pytest.mark.parametrize("stream", STREAMS)
def test_norm_of_integers(stream):
    for f in (
        lambda m, x, s: m.norm(x, stream=s),
        lambda m, x, s: m.vector_norm(x, stream=s),
        lambda m, x, s: m.matrix_norm(x, stream=s),
    ):
        same(f, np.array([[3, 4], [0, 0]], np.int32), stream=stream)


@pytest.mark.parametrize("stream", STREAMS)
def test_products_and_views(stream):
    x, y, v = general(2, 3, 4), general(4, 2), general(3)
    same(lambda m, a, s: m.diagonal(a, stream=s), x, stream=stream)
    same(lambda m, a, s: m.diagonal(a, offset=1, stream=s), x, stream=stream)
    same(lambda m, a, s: m.trace(a, stream=s), x, stream=stream)
    same(
        lambda m, a, s: m.trace(
            a, offset=-1, dtype=mx.int32 if m is mx.linalg else nv.int32, stream=s
        ),
        x * 10,
        stream=stream,
    )
    same(lambda m, a, s: m.matrix_transpose(a, stream=s), x, stream=stream)
    same(lambda m, a, b, s: m.matmul(a, b, stream=s), x, y, stream=stream)
    same(lambda m, a, b, s: m.tensordot(a, b, 1, stream=s), x, y, stream=stream)
    same(lambda m, a, b, s: m.tensordot(a, b, axes=[[2], [0]], stream=s), x, y, stream=stream)
    same(lambda m, a, b, s: m.vecdot(a, b, 0, stream=s), x, x, stream=stream)
    same(lambda m, a, b, s: m.outer(a, b, stream=s), v, v, stream=stream)
    same(lambda m, a, b, s: m.cross(a, b, stream=s), general(4, 3), general(4, 3), stream=stream)
    same(
        lambda m, a, b, s: m.cross(a, b, axis=0, stream=s),
        general(2, 5),
        general(2, 5),
        stream=stream,
    )
    ints = np.array([1, 0, 0], np.int32), np.array([0, 1, 0], np.int32)
    same(lambda m, a, b, s: m.cross(a, b, stream=s), *ints, stream=stream)


# ── Errors ──────────────────────────────────────────────────────────────────

ERRORS: list[tuple[Callable[[Any], Any], type[Exception]]] = [
    (lambda m: m.linalg.inv(m.array([[2, 0], [0, 2]])), ValueError),
    (lambda m: m.linalg.inv(m.ones((2, 2), dtype=m.float16)), ValueError),
    (lambda m: m.linalg.inv(m.ones((2, 3))), ValueError),
    (lambda m: m.linalg.inv(m.ones((3,))), ValueError),
    (lambda m: m.linalg.qr(m.ones((2, 3), dtype=m.int32)), ValueError),
    (lambda m: m.linalg.svd(m.ones((2, 3), dtype=m.float16)), ValueError),
    (lambda m: m.linalg.pinv(m.ones((2, 3), dtype=m.complex64)), ValueError),
    (lambda m: m.linalg.tensordot(m.ones((2, 2)), m.ones((2, 2)), [[1]]), ValueError),
    (lambda m: m.linalg.cholesky(m.ones((2, 3))), ValueError),
    (lambda m: m.linalg.solve(m.eye(3), m.ones((2,))), ValueError),
    (lambda m: m.linalg.outer(m.ones((2, 2)), m.ones(2)), ValueError),
    (lambda m: m.linalg.cross(m.ones(4), m.ones(4)), ValueError),
    (lambda m: m.linalg.norm(m.ones((2, 2)), "bad"), ValueError),
    (lambda m: m.linalg.norm(m.ones((2,)), "fro"), ValueError),
    (lambda m: m.linalg.norm(m.ones((2, 2, 2)), 2), ValueError),
    (lambda m: m.linalg.matrix_norm(m.ones((2, 2)), ord=3), ValueError),
    (lambda m: m.linalg.matrix_norm(m.ones(3)), IndexError),
    (lambda m: m.linalg.vector_norm(m.ones(3), ord="fro"), TypeError),
]


@pytest.mark.parametrize("case", range(len(ERRORS)))
def test_errors(case):
    f, kind = ERRORS[case]

    def run(m: Any) -> None:
        r = f(m)
        m.eval(*(r if isinstance(r, tuple) else (r,)))

    with mx.stream(mx.cpu), pytest.raises(kind):
        run(mx)
    with pytest.raises(kind):
        run(nv)


def test_mlx_needs_a_cpu_stream_where_nuvec_does_not():
    a = spd(3, 3)
    with pytest.raises(ValueError, match="CPU stream"):
        mx.linalg.inv(mx.array(a), stream=mx.gpu)
    expected = np.array(mx.linalg.inv(mx.array(a), stream=mx.cpu))
    for s in STREAMS:
        np.testing.assert_allclose(
            np.array(nv.linalg.inv(nv.array(a), stream=getattr(nv, s))), expected, rtol=1e-4
        )
