"""Installed-wheel CUDA checks. Qualification requires a real NVIDIA GPU."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import nuvec as nv
from nuvec import _native
from nuvec._device import _use


def _swiglu(a: nv.array, b: nv.array) -> nv.array:
    return a * nv.sigmoid(a) * b


def _rope(x: nv.array, traditional: bool) -> nv.array:
    return nv.fast.rope(x, 64, traditional=traditional, base=10000.0, scale=1.0, offset=17)


def _relu(a: nv.array) -> nv.array:
    return nv.maximum(a, 0)


@pytest.fixture(autouse=True)
def require_cuda() -> None:
    report = nv.device_report()[2]
    if not report.is_ready:
        if os.environ.get("NUVEC_REQUIRE_GPU") == "1":
            pytest.fail(str(report))
        pytest.skip(str(report))
    assert _native._current_backend() == "cpu"


@pytest.mark.parametrize("depth,width,rows_per_request", [(17, 11, (3, 32)), (64, 64, (64, 128))])
def test_cuda_projection(depth: int, width: int, rows_per_request: tuple[int, int]) -> None:
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((depth, width), dtype=np.float32)
    bias = rng.standard_normal(width, dtype=np.float32)
    with _use("cuda"):
        w, b = nv.array(weights), nv.array(bias)
        assert _native._backend(w) == _native._backend(b) == "cuda"
    for rows in rows_per_request:
        x = rng.standard_normal((rows, depth), dtype=np.float32)
        expected = x.astype(np.float64) @ weights + bias
        cpu = (nv.array(x) @ nv.array(weights) + nv.array(bias)).__array__()
        with _use("cuda"):
            batch = nv.array(x)
            x.fill(np.nan)
            result = batch @ w + b
            total = result.sum(axis=1)
            assert _native._backend(result) == _native._backend(total) == "cuda"
            actual = result.__array__()
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(actual, cpu, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(total.__array__(), expected.sum(1), rtol=1e-4, atol=1e-4)
    with pytest.raises(RuntimeError, match="CUDA"), _use("cuda"):
        nv.eval(nv.sin(w))
    assert _native._current_backend() == "cpu"
    assert nv.array([1.0]).item() == 1.0


def test_cuda_sigmoid() -> None:
    a = np.array([[-np.inf, -100, -90, -15, -1, -0.0], [0, 1, 15, 100, np.inf, np.nan]], np.float32)
    expected = (1 / (1 + np.exp(-a.astype(np.float64)))).astype(np.float32)
    cpu = nv.array(a)
    with _use("cuda"):
        x = nv.array(a)
        for actual, ref in [(nv.sigmoid(x), expected), (nv.sigmoid(x.T), expected.T)]:
            assert _native._backend(actual) == "cuda"
            np.testing.assert_array_max_ulp(actual.__array__(), ref, maxulp=3)
        assert nv.sigmoid(x).__array__()[0, 1] > 0
        with pytest.raises(RuntimeError, match="mixed devices"):
            nv.eval(_swiglu(x, cpu))


def test_cuda_gated_projection() -> None:
    rng = np.random.default_rng(72)
    arrays = [
        rng.standard_normal(shape, dtype=np.float32) / 8
        for shape in [(13, 33), (33, 65), (33, 65), (65, 33)]
    ]
    x, g, u, d = (a.astype(np.float64) for a in arrays)
    gate = x @ g
    expected = (gate / (1 + np.exp(-gate)) * (x @ u)) @ d
    with _use("cuda"):
        z, wg, wu, wd = map(nv.array, arrays)
        result = _swiglu(z @ wg, z @ wu) @ wd
        nv.validate(result)
        nv.validate(result)
        assert not _native._is_evaluated(result)
        assert _native._backend(result) == "cuda"
        np.testing.assert_allclose(result.__array__(), expected, rtol=1e-5, atol=1e-6)


def test_cuda_validation() -> None:
    cpu = nv.array([[1.0, 2.0]])
    with _use("cuda"):
        x = nv.array([[1.0, 2.0]])
        y = x + x
        for bad, reason in [(y + cpu, "mixed devices"), (y.sum(axis=0), "axes")]:
            counters = nv.cuda_stats()
            report = nv.cuda_profile(bad)
            assert report.status == "unsupported"
            assert report.code == (
                "mixed_device" if reason == "mixed devices" else "unsupported_operation"
            )
            assert nv.cuda_support(bad).code == report.code
            with pytest.raises(RuntimeError, match=report.code):
                nv.eval_qualified_cuda(bad)
            with pytest.raises(RuntimeError, match=reason) as rejected:
                nv.validate(bad)
            with pytest.raises(RuntimeError) as direct:
                nv.eval(bad)
            assert str(rejected.value) == str(direct.value)
            assert report.code in str(direct.value)
            assert counters == nv.cuda_stats()
            assert not _native._is_evaluated(y) and _native._current_backend() == "cuda"


def test_strict_cuda_matches_admission() -> None:
    with _use("cuda"):
        x = nv.array([[1.0, 2.0], [3.0, 4.0]])
        y = x @ x
        before = nv.cuda_stats()
        decision = nv.cuda_support(y)
        if decision.status == "qualified":
            nv.eval_qualified_cuda(y)
            assert _native._is_evaluated(y)
        else:
            assert decision.code in (
                "untested_host",
                "math_override",
                "platform",
                "missing_identity",
            )
            with pytest.raises(RuntimeError, match=decision.code):
                nv.eval_qualified_cuda(y)
            assert nv.cuda_stats() == before and not _native._is_evaluated(y)
        second = x @ x
        if decision.status == "qualified":
            nv.eval_qualified_cuda(second)
            assert _native._is_evaluated(second)
        for result in (y, second):
            np.testing.assert_array_equal(result.__array__(), [[7, 10], [15, 22]])


def test_cuda_readback() -> None:
    bits = np.array([0, 0x80000000, 1, 0x7FC01234, 0xFF800000, 0x7F800000], np.uint32)
    values = bits.view(np.float32).reshape(3, 2)
    with _use("cuda"):
        x = nv.array(values)
        tail = x[1:]
        host = tail.__array__()
        np.testing.assert_array_equal(host.view(np.uint32), bits[2:].reshape(2, 2))
        host.fill(0)
        np.testing.assert_array_equal(tail.__array__().view(np.uint32), bits[2:].reshape(2, 2))
        np.testing.assert_array_equal(x.T.__array__().view(np.uint32), bits.reshape(3, 2).T)
        assert np.signbit(x[0, 1].item())
        assert x[:0].__array__().shape == (0, 2)


def test_cuda_maximum() -> None:
    a = np.array([[-np.inf, -0.0, np.nan], [np.inf, 1e-40, -2]], np.float32)
    b = np.array([0, np.nan, 3], np.float32)
    cpu = nv.array(a)
    with _use("cuda"):
        x, y = nv.array(a), nv.array(b)
        for actual, ref in [
            (nv.maximum(x, y), np.maximum(a, b)),
            (nv.maximum(y, x), np.maximum(b, a)),
            (nv.maximum(x, x), a),
            (_relu(x.T), np.maximum(a.T, 0)),
            (_relu(x[:0]), a[:0]),
        ]:
            nv.validate(actual)
            assert _native._backend(actual) == "cuda"
            np.testing.assert_array_equal(actual.__array__(), ref)
        for value in (0.0, -0.0, 1.0, 0.0):
            scalar = nv.array(value).__array__()
            assert scalar.item() == value and np.signbit(scalar) == np.signbit(value)
            assert not np.signbit(_relu(x).__array__()[0, 1])
        with pytest.raises(RuntimeError, match="mixed devices"):
            nv.validate(nv.maximum(x, cpu))


def test_cuda_stats() -> None:
    assert nv.cuda_stats() is None
    with _use("cuda"):
        x = nv.array([2.0, 3.0])
        pending = x + x
        before = nv.cuda_stats()
        assert isinstance(before, nv.CudaStats)
        assert before.active_bytes >= 8
        assert before.peak_bytes >= before.active_bytes
        assert before.system_allocations > 0
        assert nv.cuda_stats() == before
        assert not _native._is_evaluated(pending)
        nv.eval(pending)
        after = nv.cuda_stats()
        assert after.kernel_launches == before.kernel_launches + 1
        assert after.active_bytes > before.active_bytes
        assert after.peak_bytes >= max(after.active_bytes, before.peak_bytes)
        pending.__array__()
        assert nv.cuda_stats() == after
        del pending
        released = nv.cuda_stats()
        assert released.active_bytes == before.active_bytes
        assert released.peak_bytes == after.peak_bytes
        assert released.cached_bytes >= after.cached_bytes
    assert nv.cuda_stats() is None


def test_cuda_row_tiles() -> None:
    # Products and partial sums of these dyadic inputs are exact in float32.
    rng = np.random.default_rng(179)
    with _use("cuda"):
        for m, n, k in [
            (1, 1024, 512),
            (1, 256, 1024),
            (1, 160, 288),
            (1, 159, 288),
            (2, 256, 1024),
            (3, 160, 288),
            (4, 1024, 512),
            (5, 1024, 512),
            (36, 512, 1024),
            (40, 768, 3072),
            (168, 768, 3072),
            (208, 768, 3072),
            (32, 768, 768),
            (211, 768, 768),
            (212, 768, 768),
            (213, 768, 768),
            (252, 768, 768),
        ]:
            x = rng.integers(-32, 33, (m, k)).astype(np.float32) / 32
            w = rng.integers(-32, 33, (k, n)).astype(np.float32) / 32
            actual = (nv.array(x) @ nv.array(w)).__array__()
            np.testing.assert_array_equal(actual, x.astype(np.float64) @ w)


def test_cuda_concatenate() -> None:
    data = np.arange(60, dtype=np.float32).reshape(3, 5, 4)
    cpu = nv.array(data)
    with _use("cuda"):
        x = nv.array(data)
        token = nv.broadcast_to(x[:1, :1], (3, 1, 4))
        y = nv.concatenate([x[:, :2], token, x[:, :0], x[:, 2:]], axis=-2)
        nv.validate(y)
        assert not _native._is_evaluated(y) and _native._backend(y) == "cuda"
        ref = np.concatenate(
            [data[:, :2], np.broadcast_to(data[:1, :1], (3, 1, 4)), data[:, 2:]], 1
        )
        np.testing.assert_array_equal(y.__array__(), ref)
        for axis in (0, 1, 2):
            z = nv.concatenate([x[:, ::-1], x], axis=axis)
            np.testing.assert_array_equal(
                z.__array__(), np.concatenate([data[:, ::-1], data], axis)
            )
        with pytest.raises(RuntimeError, match="mixed devices"):
            nv.validate(nv.concatenate([x, cpu]))


def test_cuda_rms_norm() -> None:
    cpu = nv.array([1.0, 1.0])
    rng = np.random.default_rng(180)
    with _use("cuda"):
        for width in (1, 31, 256, 257, 768, 1025):
            data = rng.standard_normal((width, 5), dtype=np.float32)
            data[:, 0] = 0
            x = nv.array(data).T
            values = data.T.astype(np.float64)
            ref = values / np.sqrt((values**2).mean(-1, keepdims=True) + 1e-5)
            w = rng.standard_normal(width + 1, dtype=np.float32)
            for weight, expected in [(None, ref), (nv.array(w)[1:], ref * w[1:])]:
                y = nv.fast.rms_norm(x, weight, 1e-5)
                nv.validate(y)
                assert _native._backend(y) == "cuda"
                np.testing.assert_allclose(y.__array__(), expected, rtol=2e-5, atol=1e-6)
        with pytest.raises(RuntimeError, match="mixed devices"):
            nv.validate(nv.fast.rms_norm(nv.array([[1.0, 2.0]]), cpu, 1e-5))


def test_cuda_attention() -> None:
    rng = np.random.default_rng(181)
    cpu = nv.array(np.ones((1, 1, 1, 64), np.float32))
    with _use("cuda"):
        for nq, nk, scale in [(1, 1, None), (3, 5, 0.0), (53, 53, 1.0), (7, 129, None)]:
            data = [
                rng.standard_normal((1, length, 3, 64), dtype=np.float32) for length in (nq, nk, nk)
            ]
            q, k, v = (nv.array(x).swapaxes(1, 2) for x in data)
            y = nv.fast.scaled_dot_product_attention(
                q, k, v, scale=0.125 if scale is None else scale
            )
            nv.validate(y)
            assert not _native._is_evaluated(y) and _native._backend(y) == "cuda"
            a, b, c = (x.swapaxes(1, 2).astype(np.float64) for x in data)
            scores = (a @ b.swapaxes(-1, -2)) * (0.125 if scale is None else scale)
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            np.testing.assert_allclose(
                y.__array__(), (weights / weights.sum(-1, keepdims=True)) @ c, atol=1e-5, rtol=2e-5
            )
        short = nv.array(np.ones((1, 1, 1, 32), np.float32))
        with pytest.raises(ValueError, match="64"):
            nv.validate(nv.fast.scaled_dot_product_attention(short, short, short, scale=1.0))
        x = nv.array(np.ones((1, 1, 1, 64), np.float32))
        with pytest.raises(RuntimeError, match="mixed devices"):
            nv.validate(nv.fast.scaled_dot_product_attention(x, cpu, x, scale=1.0))


def test_cuda_compiled_outputs() -> None:
    @nv.compile
    def project(x: nv.array, w: nv.array) -> tuple[nv.array, tuple[nv.array]]:
        y = x @ w
        return y, (y.sum(axis=1),)

    rng = np.random.default_rng(195)
    weights = rng.standard_normal((17, 11), dtype=np.float32)
    for device in ("cpu", "cuda", "cuda"):
        data = rng.standard_normal((3, 17), dtype=np.float32)
        expected = data.astype(np.float64) @ weights
        with _use(device):
            x, w = nv.array(data), nv.array(weights)
            before = nv.cuda_stats()
            y, (sums,) = project(x, w)
            nv.validate(y, sums)
            assert _native._backend(y) == _native._backend(sums) == device
            assert not _native._is_evaluated(y) and not _native._is_evaluated(sums)
            if before is not None:
                assert nv.cuda_stats().kernel_launches == before.kernel_launches
            nv.eval(y, sums)
            np.testing.assert_allclose(y.__array__(), expected, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(sums.__array__(), expected.sum(1), rtol=1e-4, atol=1e-4)
    assert _native._current_backend() == "cpu"


def test_packed_weights() -> None:
    with _use("cuda"):
        weights = (
            nv.array(np.full((1, 8), 0x76543210, dtype=np.uint32)),
            nv.array([[0.5]]),
            nv.array([[-1.0]]),
        )
        x = nv.array(np.ones((3, 64), dtype=np.float32))
        y = nv.quantized_matmul(x, *weights)
        nv.validate(y)
        assert _native._backend(y) == "cuda" and not _native._is_evaluated(y)
        np.testing.assert_array_equal(y.__array__(), [[48.0]] * 3)
        dense = nv.dequantize(*weights)
        nv.validate(dense)
        assert _native._backend(dense) == "cuda" and not _native._is_evaluated(dense)
        np.testing.assert_array_equal(dense.__array__(), np.tile(np.arange(8) * 0.5 - 1, (1, 8)))
        with pytest.raises(ValueError):
            nv.dequantize(*weights, group_size=32, bits=8)


def test_cuda_concurrent_preflight() -> None:
    start = Barrier(2)

    def serve(index: int) -> None:
        with _use("cuda"):
            w = nv.array(np.eye(64, dtype=np.float32))
            inputs = [nv.array(np.full((m, 64), 2, dtype=np.float32)) for m in (1, 1024)]
            start.wait(timeout=30)
            for i in range(500):
                y = inputs[(i + index) % 2] @ w
                assert nv.cuda_profile(y).status == "candidate"
                assert not _native._is_evaluated(y)
                assert np.all(y.__array__() == 2)
        assert _native._current_backend() == "cpu"

    with _use("cuda"):
        before = nv.cuda_stats()
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(serve, range(2)))
        after = nv.cuda_stats()
        assert before is not None and after is not None
        assert after.active_bytes == before.active_bytes
        assert after.kernel_launches >= before.kernel_launches + 1000


@pytest.mark.parametrize("width", [1, 10, 33, 129, 1024])
def test_cuda_softmax(width: int) -> None:
    a = np.random.default_rng(42).standard_normal((5, width), dtype=np.float32)
    a[1] = 10000
    a[2, -1] = -10000
    with _use("cuda"):
        x = nv.array(a)
        y = nv.softmax(x[1:], axis=-1)
        assert _native._backend(y) == "cuda"
        got = y.__array__()
    logits = a[1:].astype(np.float64)
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.testing.assert_allclose(got, ex / ex.sum(axis=1, keepdims=True), atol=2e-6, rtol=0)


@pytest.mark.parametrize("traditional", [False, True])
def test_cuda_rope(traditional: bool) -> None:
    data = np.random.default_rng(42).normal(size=(2, 3, 5, 64)).astype(np.float32)
    expected = _rope(nv.array(data), traditional).__array__()
    with _use("cuda"):
        x = nv.array(data)
    y = _rope(x, traditional)
    assert _native._backend(y) == "cuda"
    np.testing.assert_allclose(y.__array__(), expected, atol=1e-5)
