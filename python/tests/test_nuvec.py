"""Exercise the installed wheel and compare with independent NumPy results."""

import itertools
import shutil
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

import nuvec as nv


@pytest.fixture(autouse=True)
def cpu():
    with nv.device("cpu"):
        yield


def test_installation():
    assert nv.__version__ == version("nuvec")
    assert Path(nv.__file__).with_name("py.typed").exists()
    assert nv.current_device() == "cpu"
    assert nv.array(1.0).dtype == np.float32
    assert nv.array(1).dtype == np.int32
    assert nv.array(2**42).item() == 2**42
    assert nv.array(0.5).shape == ()
    assert nv.array(np.float64(0.5)).dtype == np.float64


@pytest.mark.parametrize(
    "dtype",
    [
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
    ],
)
def test_round_trip(dtype):
    a = np.arange(12).reshape(3, 4).astype(dtype)
    if dtype == "complex64":
        a += 2j
    for view in (a, a.T, a[:, ::-1], a[:0], a[0, 0], a.astype(a.dtype.newbyteorder(">"))):
        x = nv.asarray(view)
        assert nv.asarray(x) is x
        assert x.dtype == a.dtype and x.shape == view.shape and x.nbytes == view.nbytes
        np.testing.assert_array_equal(x.numpy(), view)
    x = nv.array(a)
    out = np.asarray(x)
    a[:] = 0
    assert out.any()
    out[:] = 0
    assert np.asarray(x).any()
    with pytest.raises(ValueError, match="copy"):
        x.__array__(copy=False)


def test_lazy_views_and_broadcast():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = nv.array(a)
    y = (x + 1) * 2
    assert "lazy" in repr(y) and not y.is_evaluated
    nv.eval(y, x)
    assert y.is_evaluated
    for key in [(None, ..., 1), (..., -1), (-1, None, 1, slice(None, None, -1)), (0, 0, 0), ()]:
        np.testing.assert_array_equal(x[key], a[key])
    for start, stop, step in itertools.product(
        (None, -9, -1, 0, 3, 8), (None, -9, -1, 0, 3, 8), (-2, -1, 1, 2)
    ):
        s = slice(start, stop, step)
        np.testing.assert_array_equal(x[..., s], a[..., s])
    np.testing.assert_array_equal(x.T, a.T)
    np.testing.assert_array_equal(x.reshape(-1, 4), a.reshape(-1, 4))
    np.testing.assert_array_equal(nv.where(x < 8, x, 0), np.where(a < 8, a, 0))
    np.testing.assert_array_equal(nv.broadcast_to(x[0], x.shape), np.broadcast_to(a[0], a.shape))
    np.testing.assert_array_equal(nv.stack([x[0], x[1]]), a)
    np.testing.assert_array_equal(nv.concatenate([x, x]), np.concatenate([a, a]))
    np.testing.assert_allclose((x @ x.transpose(0, 2, 1)).numpy(), a @ a.transpose(0, 2, 1))
    for op in ("sum", "mean", "max", "min", "prod"):
        np.testing.assert_allclose(
            getattr(nv, op)(x, (0, -1), True),
            getattr(np, op)(a, axis=(0, -1), keepdims=True),
            rtol=1e-5,
        )
    np.testing.assert_allclose(nv.softmax(x).sum(-1), np.ones((2, 3)), atol=1e-6)


def test_transform_composition():
    x = nv.array([1.0, 2.0, 3.0])
    f = lambda a: (a * a).sum()
    assert nv.grad(f)(x).tolist() == [2, 4, 6]
    assert nv.grad(lambda z: nv.grad(f)(z).sum())(x).tolist() == [2, 2, 2]
    value, (dx, dy) = nv.value_and_grad(lambda a, b: (a * b).sum(), argnums=(0, 1))(x, x + 1)
    assert value.item() == 20 and dx.tolist() == [2, 3, 4] and dy.tolist() == [1, 2, 3]
    assert nv.vmap(nv.grad(f))(nv.stack([x, x])).tolist() == [[2, 4, 6]] * 2
    assert nv.vmap(lambda a, b: a + b, in_axes=(0, None))(x, x).shape == (3, 3)
    assert nv.jvp(f, [x], [nv.ones(3)])[1].item() == 12
    assert nv.vjp(f, [x], nv.array(2.0))[1][0].tolist() == [4, 8, 12]
    assert nv.grad(lambda a: a[::-1].sum())(x).tolist() == [1, 1, 1]
    np.testing.assert_allclose(nv.grad(lambda a: nv.sin(a).sum())(x), np.cos(x.numpy()), atol=1e-6)


def test_errors_and_reuse():
    x = nv.ones(3)
    with pytest.raises(ValueError, match="matmul"):
        x @ nv.ones(2)
    with pytest.raises(IndexError):
        x[3]
    with pytest.raises(ValueError):
        x[::0]
    with pytest.raises(TypeError):
        nv.array(["text"])
    with pytest.raises(ValueError, match="ambiguous"):
        bool(x)
    with pytest.raises(ValueError):
        nv.grad(lambda a: a)(x)
    with pytest.raises(ValueError, match="traced"):
        nv.grad(lambda a: nv.array(np.asarray(a).sum()))(x)
    with pytest.raises(TypeError, match="returning"):
        nv.grad(lambda a: 3.0)(x)

    def fail(_):
        raise LookupError("original callback")

    with pytest.raises(LookupError, match="original callback"):
        nv.grad(fail)(x)
    assert nv.grad(lambda a: a.sum())(x).tolist() == [1, 1, 1]
    with pytest.raises(ValueError), nv.device("bad"):
        pass
    assert nv.current_device() == "cpu"


@pytest.mark.parametrize("rhs", [1, 3])
@pytest.mark.parametrize("duplicate", [True, False])
def test_fit(rhs, duplicate):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(1024, 6))
    if duplicate:
        a[:, 1] = a[:, 2]
    y = rng.normal(size=(1024, rhs)) if rhs > 1 else rng.normal(size=1024)
    x, _r, rank, s = np.linalg.lstsq(a, y, rcond=None)
    fit = nv.linalg.lstsq(a, y)
    assert fit.rank == rank and fit.is_full_rank != duplicate
    np.testing.assert_allclose(fit.coefficients, x, atol=1e-12)
    np.testing.assert_allclose(fit.singular_values, s, atol=1e-12)
    np.testing.assert_allclose(fit.residuals, np.atleast_1d(((y - a @ x) ** 2).sum(axis=0)))
    if duplicate:
        with pytest.raises(ValueError, match="numerical rank"):
            nv.linalg.lstsq(a, y, require_full_rank=True)


def test_threads():
    x = nv.arange(64, dtype=nv.float32)
    y = x * x
    with ThreadPoolExecutor(4) as pool:
        assert all(
            np.array_equal(a, np.arange(64) ** 2) for a in pool.map(lambda _: y.numpy(), range(16))
        )


def test_devices():
    if not nv.metal_available():
        with pytest.raises(RuntimeError, match="Metal"), nv.device("metal"):
            pass
        return
    with nv.device("metal"):
        x = nv.array([1.0, 2.0, 3.0])
        y = nv.grad(lambda a: (a * a).sum())(x)
        assert y.device == "metal" and y.tolist() == [2, 4, 6]
    assert nv.current_device() == "cpu"


def test_lm(tmp_path):
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    assert nv.lm.inspect(tmp_path).text == "Missing"
    (tmp_path / "tokenizer.json").write_text(
        '{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}'
    )
    (tmp_path / "chat_template.jinja").write_text("a")
    assert nv.lm.inspect(tmp_path).text == "Ready"
    from nuvec.__main__ import main

    assert main(["--check", "cpu", "--model", str(tmp_path)]) == 0
    model = nv.lm.LocalModel(tmp_path)
    chunks = []
    reply = model.generate("hi", chat=True, max_tokens=1, on_text=chunks.append)
    assert reply.text == "b" and chunks == ["b"] and reply.finish_reason == "length"
    assert reply.first_text_time >= reply.first_token_time >= 0
    hidden = model.generate("a", stop="b", max_tokens=1)
    assert (
        hidden.generated_tokens == 1
        and hidden.text == ""
        and hidden.finish_reason == "stop"
        and hidden.first_text_time is None
    )
    with pytest.raises(ValueError, match="64"):
        model.generate("a", stop=itertools.repeat("end"))

    def fail(_):
        raise LookupError("cancel")

    with pytest.raises(LookupError, match="cancel"):
        model.generate("a", on_text=fail)
    assert model.generate("a", max_tokens=1).text == "b"


def test_compile_and_weak_scalars():
    calls = []

    @nv.compile
    def loss(a):
        calls.append(a.shape)
        return ((a - 2) ** 2).sum()

    assert loss(nv.ones(5)).item() == 5
    assert loss(nv.zeros(5)).item() == 20
    assert calls == [(5,)]
    assert loss(nv.ones(2)).item() == 2 and len(calls) == 2
    assert nv.grad(loss)(nv.ones(3)).tolist() == [-2, -2, -2]

    def fail(_):
        raise LookupError("compile error")

    with pytest.raises(LookupError, match="compile error"):
        nv.compile(fail)(nv.ones(2))
    assert (2.0 * nv.ones(2, nv.float16)).dtype == np.float16
    assert (2 - nv.ones(2, nv.int8)).dtype == np.int8
    with pytest.raises(ValueError):
        nv.ones(2, nv.int8) + 300


def test_range_bounds_and_strict_cutoff():
    assert nv.arange(2**33, 2**33 + 2).tolist() == [2**33, 2**33 + 1]
    with pytest.raises(ValueError, match="step"):
        nv.arange(1, 2, 0)
    x = nv.array([[1.0, 0.0], [0.0, 0.001]])
    fit = nv.linalg.lstsq(x, [1.0, 1.0], rcond=0.01)
    assert fit.rank == 1 and fit.residuals.item() == 1.0
    with pytest.raises(ValueError, match="rcond"):
        nv.linalg.lstsq(x, [1.0, 1.0], rcond=-1)
    with pytest.raises(TypeError, match="real"):
        nv.linalg.lstsq(x, [1j, 1.0])


def test_numpy_dispatch():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    x = nv.array(a) + 1
    for op in (np.sin, np.cos, np.square, np.negative, np.absolute, np.sqrt):
        y = op(x)
        assert isinstance(y, nv.Array) and not y.is_evaluated
        np.testing.assert_allclose(y, op(a + 1), atol=1e-6)
    for op in (np.add, np.multiply, np.subtract, np.divide, np.less, np.maximum):
        y = op(a, x)
        assert isinstance(y, nv.Array)
        np.testing.assert_allclose(y, op(a, a + 1))
    for op in (np.sum, np.max, np.min, np.mean, np.prod):
        np.testing.assert_allclose(op(x, axis=-1, keepdims=True), op(a + 1, axis=-1, keepdims=True))
    np.testing.assert_allclose(np.add.reduce(x), (a + 1).sum(axis=0))
    np.testing.assert_allclose(nv.grad(lambda z: np.sum(np.sin(z)))(x), np.cos(a + 1), atol=1e-6)
    dest = np.zeros_like(a)
    for fn in (
        lambda: np.sin(x, out=dest),
        lambda: np.add.at(x, 0, 1),
        lambda: np.sin(x, where=a > 0),
    ):
        with pytest.raises(TypeError):
            fn()
    assert not dest.any()


def test_statistics():
    a = np.array([[3, 1, 3], [4, 4, 2]], dtype=np.float32)
    x = nv.array(a)
    for axis in (None, 0, -1):
        for op, ref in ((nv.argmax, np.argmax), (nv.argmin, np.argmin)):
            result = op(x, axis=axis, keepdims=True)
            assert result.dtype == nv.uint32
            np.testing.assert_array_equal(result, ref(a, axis=axis, keepdims=True))
            np.testing.assert_array_equal(ref(x, axis=axis), ref(a, axis=axis))
    for axis in (None, 0, -1, (0, 1)):
        for op, ref in ((nv.var, np.var), (nv.std, np.std)):
            result = op(x, axis=axis, ddof=1, keepdims=True)
            np.testing.assert_allclose(result, ref(a, axis=axis, ddof=1, keepdims=True), rtol=1e-6)
            np.testing.assert_allclose(ref(x, axis=axis), ref(a, axis=axis), rtol=1e-6)
    with pytest.raises(ValueError):
        x.argmax(axis=2)
    with pytest.raises(ValueError):
        x.var(axis=(1, 1))
    np.testing.assert_allclose(nv.grad(nv.var)(x), 2 * (a - a.mean()) / a.size, atol=1e-6)


def test_reductions_never_retry_on_host():
    x = nv.arange(4.0) + 1
    dest = np.array(12, dtype=np.int64)
    for op in (np.argmax, np.argmin, np.sum, np.mean, np.std, np.var):
        with pytest.raises(ValueError, match="immutable"):
            op(x, out=dest)
        assert not x.is_evaluated and dest.item() == 12
    scalar = nv.array(5.0)
    for op in (np.sum, np.max, np.min, np.prod, np.argmax, np.argmin):
        for axis in (0, -1):
            assert op(scalar, axis=axis).item() == op(np.array(5.0), axis=axis)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_numpy_device_parity(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = a.T
    with nv.device(device):
        x = nv.array(a)
        for f in (
            np.negative,
            np.absolute,
            np.exp,
            np.log,
            np.sqrt,
            np.sin,
            np.cos,
            np.tanh,
            np.log1p,
            np.square,
        ):
            np.testing.assert_allclose(f(x), f(a), atol=1e-6)
        for f in (
            np.add,
            np.subtract,
            np.multiply,
            np.divide,
            np.power,
            np.maximum,
            np.minimum,
            np.matmul,
            np.equal,
            np.not_equal,
            np.less,
            np.less_equal,
            np.greater,
            np.greater_equal,
        ):
            for left, right, expected in [(x, b, f(a, b)), (b, x, f(b, a))]:
                result = f(left, right)
                assert isinstance(result, nv.Array)
                np.testing.assert_allclose(result, expected, atol=1e-6)
        for f in (np.add, np.multiply, np.minimum, np.maximum):
            np.testing.assert_allclose(f.reduce(x), f.reduce(a))
        for f in (np.std, np.argmax, np.var, np.argmin):
            np.testing.assert_allclose(f(x, axis=1), f(a, axis=1))


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_shape_dispatch(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    a = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4)
    with nv.device(device):
        for fn in (
            lambda z: np.reshape(z, (6, -1)),
            lambda z: np.transpose(z, (3, 2, 0, 1)),
            lambda z: np.ravel(z.T),
            lambda z: np.expand_dims(z, (-1, 0)),
            lambda z: np.squeeze(z, 1),
            lambda z: np.swapaxes(z, 0, -1),
            lambda z: np.moveaxis(z, (0, 3), (-1, 1)),
            lambda z: np.stack((a, z), axis=-1),
            lambda z: np.concatenate([z, a], axis=None),
            lambda z: np.broadcast_to(z, (2, 2, 3, 4)),
            lambda z: np.where(a > 5, z, 0),
        ):
            x = nv.array(a) + 1
            y = fn(x)
            assert isinstance(y, nv.Array) and not x.is_evaluated
            np.testing.assert_array_equal(y, fn(a + 1))
        empty = nv.ones((0, 1, 2))
        assert empty.squeeze().expand_dims(-1).shape == (0, 2, 1)
        assert nv.ravel(empty).shape == (0,)
        assert np.shape(empty) == (0, 1, 2) and np.ndim(empty) == 3 and np.size(empty, 1) == 1


def test_shape_validation():
    x = nv.ones((2, 1, 3)) + 1
    for fn in (
        lambda: nv.squeeze(x, 0),
        lambda: x.moveaxis((0, -3), (0, 1)),
        lambda: x.moveaxis((0, 1), 0),
        lambda: x.expand_dims((0, -5)),
        lambda: nv.swapaxes(x, 0, 3),
        lambda: nv.transpose(x, (0, 0, 1)),
    ):
        with pytest.raises(ValueError):
            fn()
    assert not x.is_evaluated


def test_function_dispatch_boundaries():
    x = nv.arange(6.0) + 1
    dest = np.full((2, 6), 7.0)
    with pytest.raises(TypeError):
        np.stack([x, x], out=dest)
    with pytest.raises(TypeError):
        np.sum(x, 0, np.float64)
    with pytest.raises(TypeError):
        np.median(x)
    with pytest.raises(ValueError):
        np.reshape(x, (2, 3), order="F")
    assert not x.is_evaluated and (dest == 7).all()
    host = np.ones(6, dtype=np.float32)
    result = np.stack([x, host])
    host.fill(5)
    np.testing.assert_array_equal(result[1], np.ones(6))
    assert np.sum(x, 0, None, None, True).shape == (1,)
    assert np.var(x, 0, None, None, 1, True).shape == (1,)
    assert np.max(x, 0, None, True).shape == (1,)


def test_numpy_shape_transforms():
    def loss(a):
        batch = np.reshape(a, (2, 3))
        return np.sum(np.square(np.stack([batch, batch])))

    x = nv.arange(6.0)
    np.testing.assert_allclose(nv.grad(loss)(x), np.arange(6.0) * 4)
    run = nv.compile(loss)
    assert run(x).item() == 110 and run(x + 1).item() == 182


def test_numpy_dispatch_defaults_and_foreign_override():
    class Foreign:
        def __array_function__(self, func, types, args, kwargs):
            return "foreign"

    x = nv.array(3.0)
    assert np.squeeze(x, axis=0).shape == ()
    assert np.squeeze(x, axis=-1).shape == ()
    assert np.broadcast_to(x, (2,), subok=False).shape == (2,)
    assert np.stack([x, x], out=None, dtype=None).shape == (2,)
    assert np.stack([x, Foreign()]) == "foreign"
    with pytest.raises(ValueError, match="immutable"):
        np.argmax(np.arange(3), out=x)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_selection(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = nv.array(a)
        for key in (
            [1, 0, 1],
            (slice(None), [-1, 0], slice(None, None, -1)),
            (None, ..., [[2, 0], [1, 1]]),
            np.array([0], dtype=np.uint64),
            [],
        ):
            np.testing.assert_array_equal(x[key], a[key])
        np.testing.assert_array_equal(np.take(x, [[-2, 0]]), np.take(a, [[-2, 0]]))
        np.testing.assert_array_equal(nv.take(x, 0, axis=-2), a[:, 0])
        idx = np.array([[[1, 0]]])
        np.testing.assert_array_equal(
            np.take_along_axis(x, idx, axis=-1), np.take_along_axis(a, idx, axis=-1)
        )
        v = np.array([[3.0, 2.0, 3.0, 1.0], [2.0, np.nan, 2.0, 3.0]], dtype=np.float32)
        z = nv.array(v) + 0
        order = np.argsort(z, kind="stable")
        values = z.take_along_axis(order, mode="clip")
        assert not z.is_evaluated and not order.is_evaluated
        np.testing.assert_array_equal(order, np.argsort(v, kind="stable"))
        np.testing.assert_array_equal(values, np.sort(v))
        np.testing.assert_array_equal(np.sort(z, axis=None), np.sort(v, axis=None))
        np.testing.assert_array_equal(nv.sort(z, 0), np.sort(v, axis=0))
        g = nv.grad(lambda t: t[[1, 1, 0]].sum())(nv.arange(4.0))
        assert g.tolist() == [1, 2, 0, 0]


def test_selection_bounds():
    x = nv.arange(4.0) + 1
    for indices in ([4], [-5], np.array([2**64 - 1], dtype=np.uint64)):
        with pytest.raises(IndexError):
            x.take(indices)
    for indices in ([True, False], [1.2], nv.array([0, 2])):
        with pytest.raises(TypeError):
            x.take(indices)
    with pytest.raises(IndexError):
        x[[0], [1]]
    with pytest.raises(IndexError):
        nv.ones((0, 2)).take([0], 0)
    assert nv.ones((0, 2)).take([], 0).shape == (0, 2)
    with pytest.raises(ValueError):
        x.take([1], mode="wrap")
    assert not x.is_evaluated


def test_selection_dispatch():
    x = nv.arange(4.0) + 1
    dest = np.zeros(2, dtype=np.float32)
    with pytest.raises(ValueError):
        np.take(x, [0, 1], out=dest)
    with pytest.raises(TypeError):
        np.sort(x, kind="heapsort")
    assert not x.is_evaluated and not dest.any()
    idx = np.array([-1, 1])
    y = x[idx]
    idx[:] = 0
    assert y.tolist() == [4, 2]
    pick = nv.compile(lambda a, i: np.take(a, i, mode="clip"))
    assert pick(x, nv.array([-1, 8, 2])).tolist() == [1, 4, 3]
    assert pick(x, nv.array([2, 0, 1])).tolist() == [3, 1, 2]
    assert x.take(nv.array(np.array([2**64 - 1], np.uint64)), mode="clip").item() == 4


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_advanced_indexing(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with nv.device(device):
        for key in (
            True,
            False,
            np.bool_(True),
            np.array(False),
            [False, True],
            a > 9,
            a[..., 0] % 8 == 0,
            np.zeros_like(a, dtype=bool),
            np.zeros((2, 0), dtype=bool),
            ([1, 0], [0, -1]),
            ([[0], [1]], [1, 0, 2], slice(None, None, -1)),
            (slice(None), [2, 0], [1, -1]),
            np.ix_([1, 0], [2, 1], [-1, 0, 2]),
            (slice(None), [2, 0], ..., [1, 0]),
            (1, slice(None), [3, 0]),
            ([0, 1], None, slice(None), [1, 2]),
            (None, ..., [True, False, True, False]),
            ([True, False], [2, 1]),
            (np.array(1), None, [2, 0]),
            (False, ..., None),
            (True, [1, 0], True),
            (slice(None), [True, False, True], [False, True, False, True]),
        ):
            x = nv.array(a) + 1
            y = x[key]
            assert not x.is_evaluated
            np.testing.assert_array_equal(y, (a + 1)[key], err_msg=str(key))
        assert nv.ones((0, 3))[[], []].shape == (0,)
        assert nv.array(3)[True].tolist() == [3]


def test_advanced_validation():
    x = nv.ones((2, 3)) + 1
    for key in (
        [True],
        np.ones((2, 4), bool),
        ([0, 1], [0, 1, 2]),
        (np.array([2**64 - 1], dtype=np.uint64), [0]),
        ([0], [-4]),
        (0, 0, [0]),
    ):
        with pytest.raises(IndexError):
            x[key]
    assert not x.is_evaluated


def test_index_ownership():
    x = nv.arange(6.0).reshape(2, 3) + 1
    mask = x > 2
    for key in ([mask], (slice(None), mask)):
        with pytest.raises(TypeError, match="host"):
            x[key]
    with pytest.raises(TypeError, match="host"):
        x.take([mask])
    assert not mask.is_evaluated and not x.is_evaluated
    rows = np.array([True, False])
    cols = np.array([2, 0])
    y = x[rows, cols]
    rows[:] = False
    cols[:] = 1
    assert y.tolist() == [3.0, 1.0]


def test_advanced_transforms():
    x = nv.arange(6.0).reshape(2, 3)

    def loss(a):
        return a[[1, 0, 1], [2, 1, 2]].sum()

    assert nv.grad(loss)(x).tolist() == [[0, 1, 0], [0, 0, 2]]
    mask = np.array([[True, False, True], [False, True, False]])
    assert nv.grad(lambda z: z[mask].sum())(x).tolist() == mask.tolist()
    run = nv.compile(lambda z: z[mask])
    assert run(x).tolist() == [0, 2, 4]
    assert run(x + 1).tolist() == [1, 3, 5]


def test_outer_index_graph(monkeypatch):
    x = nv.broadcast_to(nv.array([1.0]), (4096, 4096)) + 1
    i = np.arange(4096, dtype=np.int32)

    def forbid_grid(*args, **kwargs):
        raise AssertionError("outer indexing must not materialize a host grid")

    monkeypatch.setattr(np, "ravel_multi_index", forbid_grid)
    y = x[np.ix_(i, i)]
    assert y.shape == (4096, 4096) and not x.is_evaluated and not y.is_evaluated


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_device_masks(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        a = np.array([[0, -3, 0], [1, 0, 7]], dtype=np.float32)
        for size in (0, 1, 3, 6, 9):
            x = (nv.array(a) + 0).T
            m = x != 0
            ids = nv.flatnonzero(m, size=size, fill_value=-7)
            picked = x.masked_select(m, size=size, fill_value=12)
            assert not x.is_evaluated and not m.is_evaluated
            assert ids.dtype == nv.int32 and picked.dtype == x.dtype
            assert ids.tolist() == ([1, 2, 5] + [-7] * size)[:size]
            assert picked.tolist() == ([1, -3, 7] + [12] * size)[:size]
        for axis in (None, 0, -1, (0, 1)):
            np.testing.assert_array_equal(
                np.count_nonzero(x, axis=axis, keepdims=True),
                np.count_nonzero(a.T, axis=axis, keepdims=True),
            )
        assert x.count_nonzero().item() == 3
        assert nv.flatnonzero(nv.zeros(4), size=3).tolist() == [-1] * 3
        assert nv.flatnonzero(nv.array([0.0, np.nan, np.inf]), size=2).tolist() == [1, 2]
        assert nv.flatnonzero(nv.array(1), size=2).tolist() == [0, -1]
        assert nv.masked_select(x, nv.array([True, False]), size=4).tolist() == [0, -3, 0, 0]
        assert nv.masked_select(
            nv.zeros((0, 3)), nv.array(True), size=2, fill_value=8
        ).tolist() == [8, 8]
        assert nv.flatnonzero(nv.ones(8193), size=2).tolist() == [0, 1]


def test_mask_grad_and_compile():
    x = nv.array([2.0, -3.0, 4.0, 5.0])

    def select(a):
        return nv.masked_select(a, a > 0, size=2, fill_value=-9)

    run = nv.compile(select)
    assert run(x).tolist() == [2, 4]
    assert run(-x).tolist() == [3, -9]
    assert nv.grad(lambda a: select(a).sum())(x).tolist() == [1, 0, 1, 0]
    assert nv.grad(lambda a: select(a).sum())(-x).tolist() == [0, 1, 0, 0]
    assert nv.grad(lambda a: select(a).sum())(-nv.ones(4)).tolist() == [0] * 4


def test_mask_validation():
    x = nv.arange(4.0) + 1
    for size in (-1, 2**31 - 1, 2**31):
        with pytest.raises(ValueError, match="size"):
            nv.flatnonzero(x, size=size)
    with pytest.raises(TypeError, match="boolean"):
        nv.masked_select(x, x, size=3)
    with pytest.raises(ValueError):
        nv.masked_select(x, nv.array([True, False]), size=2)
    with pytest.raises(TypeError):
        nv.masked_select(x, x > 0, size=True)
    with pytest.raises(TypeError):
        nv.masked_select(x, x > 0, size=1, fill_value=[1, 2])
    assert not x.is_evaluated


def test_mask_host_snapshot_and_padding():
    x = nv.array([2.0, -3.0, float("nan")])
    host = np.array([True, False, False])
    y = x.masked_select(host, size=3)
    host[:] = False
    assert y.tolist() == [2, 0, 0]
    grad = nv.grad(lambda a: a.masked_select(a > 0, size=3).sum())
    assert grad(x).tolist() == [1, 0, 0]
    assert grad(nv.zeros(0)).tolist() == []
    assert x.masked_select([False, True, False], size=2, fill_value=8).tolist() == [-3, 8]


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_mask_batches(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        x = nv.array([[1.0, -2.0, 4.0], [-1.0, 4.0, 3.0]])

        def pick(row):
            return row.masked_select(row > 0, size=3, fill_value=-1)

        assert nv.vmap(pick)(x).tolist() == [[1, 4, -1], [4, 3, -1]]
        assert nv.vmap(nv.grad(lambda a: pick(a).sum()))(x).tolist() == [[1, 0, 1], [0, 1, 1]]
        assert nv.jvp(pick, [x[0]], [nv.ones(3)])[1].tolist() == [1, 1, 0]


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_exact_device_selection(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        x = nv.array(a)
        for mask in (
            np.array(True),
            np.array(False),
            np.array([True, False]),
            a[..., 0] > 4,
            a % 3 == 1,
            a < 0,
        ):
            np.testing.assert_array_equal(x[nv.array(mask)], a[mask])
        np.testing.assert_array_equal(x.T[x.T > 12], a.T[a.T > 12])
        assert x.masked_select(x > 21).tolist() == [22, 23]
        assert nv.masked_select(x, [True, False, False, False]).tolist() == [0, 4, 8, 12, 16, 20]
        for host in (a.T, a > 30, a % 4 == 0, np.zeros((2, 0, 3)), np.array([0.0, np.nan, -1.0])):
            y = nv.array(host)
            np.testing.assert_array_equal(np.flatnonzero(y), np.flatnonzero(host))
            np.testing.assert_array_equal(np.argwhere(y), np.argwhere(host))
            for indices in (np.nonzero(y), np.where(y), nv.nonzero(y)):
                for got, want in zip(indices, np.nonzero(host), strict=True):
                    np.testing.assert_array_equal(got, want)
        for scalar in (False, True):
            assert nv.argwhere(nv.array(scalar)).shape == (int(scalar), 0)
        assert nv.argwhere(nv.zeros((2, 0)), size=2).tolist() == [[-1, -1], [-1, -1]]


def test_exact_readback_boundary():
    x = nv.arange(6.0) + 1
    mask = nv.arange(3.0) > 0
    with pytest.raises(IndexError, match="shape"):
        x[mask]
    assert not x.is_evaluated and not mask.is_evaluated
    y = x.reshape(3, 2)[mask]
    assert y.shape == (2, 2) and not x.is_evaluated
    assert y.tolist() == [[3, 4], [5, 6]]
    with pytest.raises(ValueError, match="scalar"):
        nv.nonzero(nv.array(1))
    with pytest.raises(TypeError, match="host"):
        x[nv.array([1, 2])]


def test_coordinate_transforms():
    x = nv.array([[0, 1], [2, 0]])
    for fn in (lambda a: a[a > 0], lambda a: a.masked_select(a > 0), np.argwhere, np.flatnonzero):
        with pytest.raises(ValueError, match="size="):
            nv.compile(fn)(x)
    run = nv.compile(lambda a: nv.argwhere(a, size=3))
    assert run(x).tolist() == [[0, 1], [1, 0], [-1, -1]]
    assert run(x + 1).tolist() == [[0, 0], [0, 1], [1, 0]]
    mask = nv.array([True, False])
    assert nv.grad(lambda a: a[mask].sum())(nv.ones((2, 2))).tolist() == [[1, 1], [0, 0]]


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_large_mask_boundaries(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        for n in (32767, 32768, 32769, 65535, 65536, 65537, 131091):
            host = np.arange(n, dtype=np.int32)
            for mask in (host % 17 == 0, host >= n - 2, host < n):
                x = nv.array(mask)
                expected = np.flatnonzero(mask)
                for k in (3, len(expected) + 2):
                    ids = x.flatnonzero(size=k, fill_value=-9)
                    want = np.full(k, -9, dtype=np.int32)
                    want[: len(expected)] = expected[:k]
                    np.testing.assert_array_equal(ids, want)
        a = np.arange(65537, dtype=np.float32)
        reverse = nv.array(a)[::-1]
        np.testing.assert_array_equal(reverse[reverse < 17], a[:17][::-1])
        batch = nv.stack([reverse, -reverse])
        pick_rows = nv.vmap(lambda row: row.masked_select(row > 65532, size=3, fill_value=-1))
        assert pick_rows(batch).tolist() == [[65536, 65535, 65534], [-1, -1, -1]]
        x = nv.array(a)

        def pick(t):
            return t.masked_select(t > 65532, size=3, fill_value=-1)

        run = nv.compile(pick)
        assert run(x).tolist() == [65533, 65534, 65535]
        assert run(-x).tolist() == [-1, -1, -1]
        grad = nv.grad(lambda t: pick(t).sum())(x)
        expected = np.zeros_like(a)
        expected[65533:65536] = 1
        np.testing.assert_array_equal(grad, expected)


@pytest.mark.parametrize("cols", [None, 3])
def test_sample_weight(cols):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(52, 4))
    b = rng.normal(size=52 if cols is None else (52, cols))
    w = rng.uniform(size=52)
    w[::3] = 0
    scale = np.sqrt(w)
    x, rss, rank, s = np.linalg.lstsq(a * scale[:, None], (b.T * scale).T, rcond=None)
    fit = nv.linalg.lstsq(a, b, sample_weight=nv.asarray(w[::-1])[::-1])
    assert fit.rank == rank
    for actual, expected in zip(
        (fit.coefficients, fit.residuals, fit.singular_values), (x, rss, s)
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_weight_validation():
    for w in (1, [[1], [1]], [1], [-1, 1], [np.nan, 0], [1, np.inf], [0, 0]):
        with pytest.raises(ValueError, match="weight"):
            nv.linalg.lstsq([[1], [1]], [1, 2], sample_weight=w)
    with pytest.raises(TypeError, match="real"):
        nv.linalg.lstsq([[1]], [1], sample_weight=[1j])
    with pytest.raises(ValueError, match="finite"):
        nv.linalg.lstsq([[1], [np.inf]], [1, 2], sample_weight=[1, 0])


def test_lstsq_consumes_provider_once():
    class Source:
        calls = 0

        def __array__(self, dtype=None, copy=None):
            self.calls += 1
            assert self.calls == 1
            return np.array([1.0, 3.0], dtype=dtype)

    fit = nv.linalg.lstsq([[1], [1]], Source(), sample_weight=Source())
    assert fit.coefficients.item() == pytest.approx(2.5)


def test_report_names_round_trip() -> None:
    initial = nv.current_device()
    for report in nv.device_report():
        assert report.is_ready == (report.status == "ready")
        if report.is_ready:
            with nv.device(report.backend):
                assert nv.current_device() == report.backend
                assert nv.array([1.0]).device == report.backend
                assert [r.backend for r in nv.device_report() if r.selected] == [report.backend]
        else:
            with pytest.raises(RuntimeError) as err, nv.device(report.backend):
                pytest.fail("unavailable device selected")
            assert report.backend.lower() in str(err.value).lower()
            assert f"Still using '{initial}'." in str(err.value)
            assert report.status in str(err.value)
            assert report.action and report.action in str(err.value)
            assert nv.current_device() == initial
            with nv.device("cpu"):
                assert (nv.array([2.0]) * 3).item() == 6.0
        assert nv.current_device() == initial
    with pytest.raises(ValueError, match="metal"), nv.device("gpu"):
        pytest.fail("ambiguous device selected")
    assert nv.current_device() == initial


def test_nested_device_exception_and_thread_isolation() -> None:
    outer = "metal" if nv.metal_available() else "cpu"
    with nv.device(outer):
        with pytest.raises(LookupError), nv.device("cpu"):
            assert nv.current_device() == "cpu"
            raise LookupError("user code failed")
        assert nv.current_device() == outer
        with ThreadPoolExecutor(max_workers=1) as pool:
            from threading import Barrier

            barrier = Barrier(2, timeout=10)

            def worker() -> str:
                with nv.device("cpu"):
                    barrier.wait()
                    barrier.wait()
                    return nv.current_device()

            future = pool.submit(worker)
            barrier.wait()
            observed = nv.current_device()
            barrier.wait()
            assert observed == outer
            assert future.result() == "cpu"
    assert nv.current_device() == "cpu"


def test_device_report() -> None:
    initial = nv.current_device()
    before = nv.device_report()
    assert tuple(r.backend for r in before) == ("cpu", "metal", "cuda")
    assert sum(r.selected for r in before) == 1
    cpu, metal, cuda = before
    assert cpu.selected == (initial == "cpu")
    assert metal.selected == (initial == "metal")
    assert cpu.status == "ready" and cpu.action is None
    assert (metal.status == "ready") == nv.metal_available()
    assert cuda.selected == (initial == "cuda")
    if cuda.array_support:
        assert cuda.compiled and cuda.status in {
            "ready",
            "no_device",
            "unsupported",
            "driver_error",
        }
    else:
        assert cuda.status == ("kernel_only" if cuda.compiled else "not_built")
    assert (cuda.action is None) == cuda.is_ready
    with nv.device("cpu"):
        for _ in range(10):
            assert nv.device_report()[0].selected
            assert nv.current_device() == "cpu"
    assert nv.device_report() == before
    with pytest.raises(AttributeError):
        cpu.status = "unsupported"


@pytest.mark.parametrize(
    "status", ["ready", "not_built", "kernel_only", "no_device", "unsupported", "driver_error"]
)
def test_device_report_codes(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    from nuvec import _native

    initial = nv.current_device()
    compiled = status != "not_built"
    arrays = compiled and status != "kernel_only"
    action = None if status == "ready" else "Use CPU."
    row = ("metal", compiled, arrays, False, status, action)
    monkeypatch.setattr(_native, "device_report", lambda: [row])
    (report,) = nv.device_report()
    assert report == row
    assert report.status == status
    assert nv.current_device() == initial


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_gated_activations(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    gate = np.array([[-3.0], [0.0], [2.0]], dtype=np.float32)
    values = np.array([2.0, -0.5], dtype=np.float32)
    s = 1 / (1 + np.exp(-gate.astype(np.float64)))
    with nv.device(device):
        g, x = nv.array(gate), nv.array(values)
        np.testing.assert_allclose(nv.silu(g).numpy(), gate * s, rtol=2e-6)
        np.testing.assert_allclose(nv.swiglu(g, x).numpy(), gate * s * values, rtol=2e-6)
        gradient = nv.grad(lambda z: nv.swiglu(z, x).sum())(g)
        expected = values.sum() * s * (1 + gate * (1 - s))
        np.testing.assert_allclose(gradient.numpy(), expected, rtol=2e-6, atol=1e-7)


def test_validate_shared_outputs() -> None:
    nv.validate()
    x = nv.array([2.0])
    y = x + x
    z = y * y
    for _ in range(2):
        nv.validate(y, z, y)
    with pytest.raises(TypeError):
        nv.validate(y, 3)
    assert not y.is_evaluated and not z.is_evaluated
    nv.eval(y, z)
    nv.validate(z)
    assert z.item() == 16


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_guard_host_reads(backend) -> None:
    if backend == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(backend), nv.guard_host_reads():
        a = nv.array([2.0])
        x = np.add(a, a)
        nv.validate(x)
        assert "lazy" in repr(x)
        for convert in (np.asarray, np.array):
            with pytest.raises(RuntimeError, match="numpy"):
                convert(x)
        with pytest.raises(RuntimeError, match="item"):
            bool(x)
        with pytest.raises(ValueError, match="copy.*numpy"):
            x.__array__(copy=False)
        with pytest.raises(ValueError, match="ambiguous"):
            bool(nv.array([1.0, 2.0]))
        assert not x.is_evaluated
        assert x.eval() is x
        host = x.numpy()
        host[0] = 0
        assert x.item() == 4 and x.tolist() == [4]
    assert bool(x) and np.asarray(x)[0] == 4


def test_guard_isolation() -> None:
    import asyncio
    from contextvars import Context

    x = nv.array([1.0])
    with nv.guard_host_reads():
        with pytest.raises(LookupError), nv.guard_host_reads():
            raise LookupError
        with pytest.raises(RuntimeError):
            bool(x)
        with ThreadPoolExecutor(2) as pool:
            assert pool.submit(Context().run, bool, x).result()

    async def exercise():
        entered = asyncio.Event()
        done = asyncio.Event()

        async def guarded():
            with nv.guard_host_reads():
                entered.set()
                await done.wait()
                with pytest.raises(RuntimeError):
                    bool(x)

        task = asyncio.create_task(guarded())
        await entered.wait()
        try:
            assert bool(x)
        finally:
            done.set()
        await task

    asyncio.run(exercise())


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_relu(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        x = nv.array([-2.0, 0.0, 3.0])
        np.testing.assert_array_equal(nv.relu(x).numpy(), [0, 0, 3])
        np.testing.assert_array_equal(nv.grad(lambda t: nv.relu(t).sum())(x).numpy(), [0, 0, 1])


def test_cuda_stats_outside_scope():
    with nv.device("cpu"):
        x = nv.array([1.0])
        pending = x + x
        assert nv.cuda_stats() is None
        assert nv.current_device() == "cpu"
        assert not pending.is_evaluated


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_rms_norm(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        x = nv.array([[3.0, 4.0], [0.0, 0.0]])
        w = nv.array([2.0, -1.0])
        y = nv.rms_norm(x, w)
        expected = np.array([[3.0, 4.0], [0.0, 0.0]]) / np.sqrt([[12.500001], [1e-6]])
        np.testing.assert_allclose(y.numpy(), expected * [2, -1], rtol=2e-6)
        grad = nv.grad(lambda v: nv.rms_norm(x, v).sum())(w)
        np.testing.assert_allclose(grad.numpy(), expected.sum(0), rtol=2e-6)
        with pytest.raises(ValueError, match="weight"):
            nv.rms_norm(x, nv.array([1.0]))


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_attention(device):
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(device):
        x = nv.array([[[[1.0, 0.0], [0.0, 1.0]]]])
        for scale in [None, 1.0, 0.0]:
            y = nv.scaled_dot_product_attention(x, x, x, scale=scale)
            a = np.exp(2**-0.5 if scale is None else scale)
            np.testing.assert_allclose(
                y.numpy()[0, 0], np.array([[a, 1], [1, a]]) / (a + 1), atol=1e-6
            )
        grad = nv.grad(lambda v: nv.scaled_dot_product_attention(x, x, v).sum())(x)
        np.testing.assert_allclose(grad.numpy(), np.ones(x.shape), atol=1e-6)
        with pytest.raises(ValueError, match="4-D"):
            nv.scaled_dot_product_attention(x[0], x, x)


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_compiled_gradients(device):
    if device == "metal" and not nv.device_report()[1].is_ready:
        pytest.skip("Metal unavailable")
    with nv.device(device):
        f = nv.compile(nv.value_and_grad(lambda x: (x * x).sum()))
        dot = nv.compile(nv.value_and_grad(lambda a, b: (a * b).sum(), argnums=(0, 1)))
        for xs, expected in [([1.0, 2.0, 3.0], 14), ([2.0, 3.0, 4.0], 29)]:
            x, y = nv.array(xs), nv.array([2.0, 3.0, 4.0])
            with nv.guard_host_reads():
                value, grad = f(x)
                result, (dx, dy) = dot(x, y)
                assert not grad.is_evaluated
                nv.eval(value, grad, result, dx, dy)
            assert value.item() == expected and grad.tolist() == [2 * i for i in xs]
            assert result.item() == np.dot(xs, [2, 3, 4])
            assert dx.tolist() == y.tolist() and dy.tolist() == xs
        assert f.cache_info().hits == dot.cache_info().hits == 1


def test_compiled_structure():
    @nv.compile
    def run(x):
        return (x,) if x.size == 1 else (x, (x, x + 1))

    def exercise(i):
        with nv.device("cpu"):
            x = nv.ones(1 + i % 2)
            result = run(x)
            assert isinstance(result, tuple) and len(result) == x.size
            assert result[0].tolist() == x.tolist()
            if x.size == 2:
                assert result[1][0].tolist() == x.tolist()
                assert result[1][1].tolist() == [2, 2]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(exercise, range(100)))
    assert run.cache_info().currsize == 2


def test_compiled_recovery():
    import gc
    import weakref

    x = nv.ones(1)

    class Pair(tuple):
        pass

    for bad in ((), [], {}, None, Pair((x, x))):
        run = nv.compile(lambda a, bad=bad: (a, (a, bad)))
        with pytest.raises(TypeError, match=r"output\[1\]\[1\]"):
            run(x)
    depth = 33

    @nv.compile
    def nested(a):
        result = a
        for _ in range(depth):
            result = (result,)
        return result

    with pytest.raises(TypeError, match="32"):
        nested(x)
    depth = 32
    result = nested(x)
    for _ in range(depth):
        (result,) = result
    assert result.item() == 1
    assert nested.cache_info().misses == 2 and nested.cache_info().currsize == 1
    ref = weakref.ref(nested)
    del nested
    gc.collect()
    assert ref() is None


def test_cache_info():
    @nv.compile(cache_capacity=2)
    def f(x):
        return x * x + x

    for n in (1, 2, 1):
        f(nv.ones(n))
    assert f.cache_info() == (1, 2, 0, 2, 2)
    for n in (3, 2):
        f(nv.ones(n))
    assert f.cache_info() == (1, 4, 2, 2, 2)
    with pytest.raises(AttributeError):
        f.cache_info().hits = 0
    run = nv.compile(lambda a: a.sum(), cache_capacity=0)
    for _ in range(2):
        run(nv.ones(1))
    assert run.cache_info() == (0, 2, 0, 0, 0)
    nv.grad(run)(nv.ones(3))
    assert run.cache_info().misses == 2
    for invalid in (True, 1.0, None, "4"):
        with pytest.raises(TypeError):
            nv.compile(cache_capacity=invalid)
    for invalid in (-1, 2**64):
        with pytest.raises(ValueError):
            nv.compile(cache_capacity=invalid)


def test_compiled_cache_signature_and_eviction():
    run = nv.compile(nv.value_and_grad(lambda x: (x * x).sum()), cache_capacity=2)
    for device in ["cpu"] + (["metal"] if nv.device_report()[1].is_ready else []):
        with nv.device(device):
            for n in (2, 3, 2):
                x = nv.ones(n)
                value, grad = run(x)
                eager_value, eager_grad = nv.value_and_grad(lambda a: (a * a).sum())(x)
                nv.eval(value, grad)
                assert value.item() == eager_value.item() == n
                assert grad.tolist() == eager_grad.tolist() == [2] * n
            info = run.cache_info()
            assert info.currsize == 2 and info.misses == (2 if device == "cpu" else 4)
    for capacity in (64, 65):
        f = nv.compile(lambda x: x + x, cache_capacity=capacity)
        inputs = [nv.ones(n) for n in range(1, 66)]
        for x in inputs:
            f(x)
        before = f.cache_info()
        for x in inputs * 4:
            assert f(x).tolist() == [2] * x.size
        after = f.cache_info()
        assert after.hits - before.hits == (260 if capacity == 65 else 0)
        assert after.evictions - before.evictions == (260 if capacity == 64 else 0)


def test_compile_concurrent_replacement():
    from threading import Barrier

    both = Barrier(2, timeout=10)

    @nv.compile(cache_capacity=1)
    def race(x):
        both.wait()
        return x, (x + 1,)

    def submit(v):
        with nv.device("cpu"):
            return race(nv.array([v]))[1][0].item()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(submit, [1, 2])) == [2, 3]
    assert race.cache_info() == (0, 2, 0, 1, 1)


@pytest.mark.parametrize("device", ["cpu", "metal", "cuda"])
@pytest.mark.parametrize("width,nq,nk", [(64, 3, 3), (128, 1, 7), (128, 3, 7), (256, 3, 7)])
def test_causal_gqa(device, width, nq, nk):
    if not next(r for r in nv.device_report() if r.backend == device).is_ready:
        pytest.skip(f"{device} unavailable")
    rng = np.random.default_rng(width)
    # Two batches and two KV heads catch incorrect strides across groups and batches.
    q, k, v = [
        rng.standard_normal((2, length, heads, width), dtype=np.float32)
        for length, heads in [(nq, 8), (nk, 2), (nk, 2)]
    ]
    with nv.device(device):
        result = nv.scaled_dot_product_attention(
            *(nv.array(a).swapaxes(1, 2) for a in (q, k, v)), causal=True
        )
        nv.validate(result)
        assert result.device == device
        actual = result.numpy()
    q, k, v = [a.swapaxes(1, 2).astype(np.float64) for a in (q, k, v)]
    scores = q @ k.repeat(4, axis=1).swapaxes(-1, -2) / np.sqrt(width)
    scores[..., np.triu(np.ones((nq, nk), dtype=bool), nk - nq + 1)] = -np.inf
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    expected = (weights / weights.sum(-1, keepdims=True)) @ v.repeat(4, axis=1)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=2e-5)


def test_offline_cuda_profile() -> None:
    x = nv.array([[1, 2], [3, 4]], dtype=nv.float32)
    y = (x @ x) + x
    assert nv.cuda_profile(y).status == "candidate"
    report = nv.cuda_profile((y, nv.sin(y)))
    assert (report.status, report.operation, report.code) == (
        "unsupported",
        "sin",
        "unsupported_operation",
    )
    assert report.remedy
    assert nv.cuda_profile(x.sum(axis=0)).code == "unsupported_operation"
    assert nv.cuda_profile(nv.broadcast_to(x, (1,) * 7 + (2, 2))).code == "invalid_layout"
    assert nv.cuda_profile(nv.array([1], dtype=nv.int32)).code == "experimental_dtype"
    assert nv.cuda_profile(nv.array([1], dtype=nv.int16)).code == "unsupported_dtype"
    assert nv.cuda_profile().code == "empty_graph"
    assert not y.is_evaluated
    assert nv.array([1.0]).device == "cpu"
    np.testing.assert_array_equal(y.numpy(), [[8, 12], [18, 26]])


def test_strict_cuda_does_not_submit_cpu_arrays() -> None:
    x = nv.array([[1.0, 2.0], [3.0, 4.0]])
    y = x @ x
    for bad, code in [
        (nv.sin(y), "unsupported_operation"),
        (y.sum(axis=0), "unsupported_operation"),
    ]:
        report = nv.cuda_support((y, bad))
        assert (report.status, report.code) == ("outside_profile", code)
        with pytest.raises(RuntimeError, match=code):
            nv.eval_qualified_cuda((y, bad))
        assert not bad.is_evaluated
    host = nv.cuda_support(y)
    assert host.status in ("unavailable", "outside_profile")
    assert host.remedy and host.operation
    with pytest.raises(RuntimeError, match=host.code):
        nv.eval_qualified_cuda(y)
    assert not y.is_evaluated and nv.current_device() == "cpu"
    np.testing.assert_array_equal(y.numpy(), [[7, 10], [15, 22]])


@pytest.mark.parametrize(
    ("status", "code"),
    [
        ("outside_profile", "untested_host"),
        ("unknown", "missing_identity"),
        ("outside_profile", "math_override"),
    ],
)
def test_cuda_host_report_preserves_native_refusal(monkeypatch, status, code):
    from nuvec import _native

    report = (status, code, "host", "Check CUDA settings.")
    monkeypatch.setattr(_native, "cuda_support", lambda handles: report)
    x = nv.array([[2.0]])
    y = x @ x
    result = nv.cuda_support(y)
    assert (result.status, result.code, result.operation, result.remedy) == report
    assert not y.is_evaluated


@pytest.mark.parametrize("dtype", list("?bhiqBHIQefdF"))
def test_scalar_without_snapshot(monkeypatch, dtype):
    kind = np.dtype(dtype).kind
    value = {
        "u": 2 ** (np.dtype(dtype).itemsize * 8) - 1,
        "i": -1,
        "c": 2 - 3j,
        "b": True,
        "f": -0.0,
    }[kind]
    source = np.array([0, value], dtype=dtype)
    x = nv.array(source)[1:].reshape(1, 1)
    monkeypatch.setattr(nv.Array, "numpy", lambda self: pytest.fail("unexpected snapshot"))
    expected = source[1].item()
    actual = x.item()
    assert type(actual) is type(expected) and actual == expected
    assert bool(x) == bool(expected)
    if kind == "f":
        assert np.signbit(actual)


def test_scalar_read_boundaries():
    with nv.guard_host_reads():
        for n in (0, 2):
            x = nv.ones(n) + 1
            with pytest.raises(ValueError, match="ambiguous"):
                bool(x)
            with pytest.raises(ValueError, match="needs one element"):
                x.item()
            assert not x.is_evaluated
        x = nv.ones(1) + 1
        with pytest.raises(RuntimeError, match="implicit truth"):
            bool(x)
        assert not x.is_evaluated
        assert x.item() == x.item() == 2
    with pytest.raises(ValueError, match="traced"):
        nv.grad(lambda x: x * x.item())(nv.array(1.0))


@pytest.mark.parametrize("dtype", list("?bhiqBHIQefdF"))
def test_numpy_out(dtype):
    host = np.arange(6).reshape(2, 3).astype(dtype)
    x = nv.array(host).T
    storage = np.ones(8, dtype=dtype)
    out = storage[1:-1].reshape(3, 2)
    for _ in range(2):
        assert x.numpy(out=out) is out
        np.testing.assert_array_equal(out, host.T)
        out.fill(0)
    np.testing.assert_array_equal(x.numpy(), host.T)
    assert storage[0] == storage[-1] == 1
    for shape in [(), (2, 0)]:
        dst = np.empty(shape, dtype=dtype)
        assert nv.array(np.ones(shape, dtype=dtype)).numpy(out=dst) is dst
        assert dst.all()


def test_numpy_out_validation():
    x = nv.ones((2, 3)) + 1
    dst = np.zeros((2, 3), dtype=np.float32)
    readonly = dst.view()
    readonly.flags.writeable = False
    misaligned = np.ndarray(dst.shape, dtype=dst.dtype, buffer=bytearray(dst.nbytes + 1), offset=1)
    for bad in ([], dst.astype("f8"), dst.byteswap().view(dst.dtype.newbyteorder())):
        with pytest.raises(TypeError, match="out"):
            x.numpy(out=bad)
    for bad in (dst.reshape(3, 2), dst[:, ::-1], readonly, misaligned):
        with pytest.raises(ValueError, match="out"):
            x.numpy(out=bad)
    assert not x.is_evaluated and not dst.any()
    with pytest.raises(ValueError, match="traced"):
        nv.grad(lambda a: a * a.numpy(out=dst).sum())(nv.array(dst))
    assert not dst.any()
    with nv.guard_host_reads():
        assert x.numpy(out=dst) is dst
    assert (dst == 2).all()


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_workload_refusals_and_explicit_retry(backend):
    if not any(r.backend == backend and r.is_ready for r in nv.device_report()):
        pytest.skip(f"{backend} unavailable")

    with nv.device(backend):
        x = nv.ones((2, 64))
        product = x @ nv.ones((64, 8))
        with pytest.raises(ValueError, match="shape") as bad_bias:
            product + nv.zeros(7)
        assert not product.is_evaluated
        y = product + nv.zeros(8)
        nv.validate(y)
        assert y.device == backend and not y.is_evaluated
        np.testing.assert_array_equal(y.numpy(), np.full((2, 8), 64.0))

        codes = nv.array(np.full((8, 8), 0x11111111, dtype=np.uint32))
        with pytest.raises(ValueError, match="scales") as bad_scale:
            nv.quantized_matmul(x, nv.Quantized(codes, nv.ones((7, 1)), nv.zeros((8, 1))))
        weights = nv.Quantized(codes, nv.ones((8, 1)), nv.zeros((8, 1)))
        packed = nv.quantized_matmul(nv.ones((1, 64)), weights)
        np.testing.assert_array_equal(packed.numpy(), np.full((1, 8), 64.0))

        with pytest.raises(ValueError, match="4-D") as bad_rank:
            nv.scaled_dot_product_attention(x, x, x)
        for width in (63, 64):
            shape = (1, 1, 2, width)
            zeros = nv.zeros(shape)
            output = nv.scaled_dot_product_attention(zeros, zeros, nv.ones(shape), causal=True)
            np.testing.assert_array_equal(output.numpy(), np.ones(shape))

        values = nv.array([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="scalar") as bad_loss:
            nv.grad(lambda v: v * v)(values)
        assert nv.grad(lambda v: (v * v).sum())(values).tolist() == [2.0, 4.0, 6.0]
        for failure in (bad_bias, bad_scale, bad_rank, bad_loss):
            assert "286331153" not in str(failure.value)
            assert str(Path.cwd()) not in str(failure.value)
        assert nv.current_device() == backend


@pytest.mark.parametrize("traditional", [False, True])
def test_rope(traditional: bool) -> None:
    data = np.random.default_rng(42).normal(size=(2, 3, 5, 6)).astype(np.float32)
    x = nv.array(data)
    y = nv.rope(x, offset=17, traditional=traditional, base=256)
    assert not y.is_evaluated
    expected = np.empty_like(data)
    for i in range(3):
        a, b = (2 * i, 2 * i + 1) if traditional else (i, i + 3)
        angle = np.arange(17, 22) * 256 ** (-i / 3)
        c, s = np.cos(angle), np.sin(angle)
        expected[..., a] = data[..., a] * c - data[..., b] * s
        expected[..., b] = data[..., b] * c + data[..., a] * s
    np.testing.assert_allclose(y.numpy(), expected, atol=3e-6)
    for i in range(5):
        step = nv.rope(x[:, :, i : i + 1], offset=17 + i, traditional=traditional, base=256)
        np.testing.assert_allclose(step.numpy(), expected[:, :, i : i + 1], atol=3e-6)

    def loss(z: nv.Array) -> nv.Array:
        rotated = nv.rope(z, offset=17, traditional=traditional)
        return (rotated * rotated).sum()

    np.testing.assert_allclose(nv.grad(loss)(x).numpy(), 2 * data, atol=1e-6)


def test_rope_invalid_inputs() -> None:
    x = nv.array(np.ones((1, 2, 4), dtype=np.float32))
    for offset in (-1, 2**24 - 1):
        with pytest.raises(ValueError, match="positions"):
            nv.rope(x, offset=offset)
    for base in (0, np.nan, np.inf, 1e40):
        with pytest.raises(ValueError, match="base"):
            nv.rope(x, base=base)
    for shape in ((2, 4), (1, 2, 3), (1, 2, 0)):
        with pytest.raises(ValueError, match="width"):
            nv.rope(nv.array(np.ones(shape, dtype=np.float32)))


@pytest.mark.parametrize("device", ["cpu", "metal", "cuda"])
@pytest.mark.parametrize("traditional", [False, True])
def test_rope_causal_decode(device: str, traditional: bool) -> None:
    if not any(r.backend == device and r.is_ready for r in nv.device_report()):
        pytest.skip(f"{device} unavailable")
    rng = np.random.default_rng(42)
    q, k, v = [rng.normal(size=(2, 5, h, 64)).astype(np.float32) for h in (4, 2, 2)]

    def heads(data: np.ndarray) -> nv.Array:
        return nv.array(data).swapaxes(1, 2)

    with nv.device(device):
        keys = nv.rope(heads(k), offset=17, traditional=traditional)
        values = heads(v)
        query = nv.rope(heads(q), offset=17, traditional=traditional)
        step = nv.rope(heads(q[:, -1:]), offset=21, traditional=traditional)
        full = nv.scaled_dot_product_attention(query, keys, values, causal=True)
        last = nv.scaled_dot_product_attention(step, keys, values, causal=True)
        assert last.device == full.device == device
        np.testing.assert_allclose(last.numpy(), full.numpy()[:, :, -1:], atol=1e-5)
