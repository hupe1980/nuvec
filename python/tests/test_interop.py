"""Sharing memory with NumPy and other libraries: buffer protocol, DLPack, Array API."""

import ctypes
import gc

import numpy as np
import pytest

import nuvec as nv

DTYPES = [
    "bool_", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
    "float16", "float32", "complex64",
]  # fmt: skip


def values(shape: tuple[int, ...], dtype: str) -> nv.array:
    size = int(np.prod(shape))
    return (nv.arange(size) % 7).astype(getattr(nv, dtype)).reshape(shape)


@pytest.mark.parametrize("dtype", DTYPES)
def test_numpy_shares_every_layout(dtype: str) -> None:
    x = values((3, 4, 5), dtype)
    base = np.array(x)
    for got, want in [
        (x, base),
        (x.transpose(2, 0, 1), base.transpose(2, 0, 1)),
        (x[1:, ::2, ::-1], base[1:, ::2, ::-1]),
        (nv.broadcast_to(x[:, :1], (3, 4, 5)), np.broadcast_to(base[:, :1], (3, 4, 5))),
        (x[0, 0, 0], base[0, 0, 0]),
        (x[:0], base[:0]),
    ]:
        shared = np.asarray(got, copy=False)
        assert shared.dtype == want.dtype
        np.testing.assert_array_equal(shared, want)
        np.testing.assert_array_equal(np.from_dlpack(got), want)


def test_shared_memory_is_read_only_and_copies_are_not() -> None:
    x = nv.array([1.0, 2.0])
    with pytest.raises(ValueError, match="read-only"):
        np.asarray(x)[0] = 9
    with pytest.raises(ValueError, match="read-only"):
        np.from_dlpack(x)[0] = 9
    copy = np.array(x)
    copy[0] = 9
    np.from_dlpack(x, copy=True)[0] = 9
    assert x.tolist() == [1.0, 2.0]
    with pytest.raises(TypeError, match="not writable"):
        (ctypes.c_float * 2).from_buffer(x)


def test_shared_memory_outlives_and_ignores_the_array() -> None:
    x = nv.arange(1 << 16).astype(nv.float32) + 0
    shared, capsule_view = np.asarray(x), np.from_dlpack(x)
    want = shared.copy()
    # Updates that could reuse the buffer, then allocations that could take it.
    x[:4] = 100
    x += 1
    nv.eval(x)
    del x
    gc.collect()
    nv.eval([nv.zeros((1 << 16,)) + i for i in range(8)])
    np.testing.assert_array_equal(shared, want)
    np.testing.assert_array_equal(capsule_view, want)


def test_released_views_free_their_memory() -> None:
    nv.synchronize()
    before = nv.get_active_memory()
    for _ in range(4):
        x = nv.ones((1 << 20,)) + 0
        views = [memoryview(x), np.asarray(x), x.__dlpack__(), x.__dlpack__(max_version=(1, 0))]
        np.from_dlpack(x)
        del x, views
    gc.collect()
    nv.synchronize()
    assert nv.get_active_memory() - before < 1 << 20


def test_bfloat16_goes_through_dlpack_and_ml_dtypes() -> None:
    pytest.importorskip("ml_dtypes")
    x = nv.array([1.5, -2.0], dtype=nv.bfloat16)
    with pytest.raises(BufferError, match="bfloat16"):
        memoryview(x)
    assert np.array(x).tolist() == [1.5, -2.0]
    assert nv.from_dlpack(x).dtype == nv.bfloat16
    assert nv.from_dlpack(x).tolist() == [1.5, -2.0]


class Tensor:
    """Another library's array: only DLPack, before or since version 1."""

    def __init__(self, x: np.ndarray, legacy: bool = False) -> None:
        self.x, self.legacy = x, legacy

    def __dlpack_device__(self) -> tuple[int, int]:
        return (1, 0)

    def __dlpack__(self, **kwargs: object) -> object:
        if self.legacy and kwargs:
            raise TypeError("unexpected keyword")
        return self.x.__dlpack__(**kwargs)


@pytest.mark.parametrize("legacy", [False, True])
def test_arrays_from_other_libraries(legacy: bool) -> None:
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    for x in [base, base.T, base[::2, ::-1], base[:, :0], np.array(3.0, np.float32)]:
        for y in [nv.from_dlpack(Tensor(x, legacy)), nv.array(Tensor(x, legacy))]:
            assert y.dtype == nv.float32
            np.testing.assert_array_equal(np.asarray(y), x)
    # As for NumPy input, float64 becomes float32 unless asked for.
    wide = Tensor(np.ones(2), legacy)
    assert nv.array(wide).dtype == nv.float32
    assert nv.array(wide, dtype=nv.int32).dtype == nv.int32


def test_unusable_requests_are_errors() -> None:
    x = nv.array([1.0])
    with pytest.raises(BufferError, match="dl_device"):
        x.__dlpack__(dl_device=(2, 0))
    with pytest.raises(BufferError, match="max_version"):
        x.__dlpack__(copy=False)
    with pytest.raises(BufferError, match="copies"):
        nv.from_dlpack(x, copy=False)

    class Used(Tensor):
        def __dlpack__(self, **kwargs: object) -> object:
            return capsule

    capsule = x.__dlpack__()
    assert nv.from_dlpack(Used(np.ones(1))).tolist() == [1.0]
    with pytest.raises(ValueError):  # consumed capsules hold nothing
        nv.from_dlpack(Used(np.ones(1)))
    with pytest.raises(AttributeError):
        nv.from_dlpack(3)


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", ctypes.c_int32 * 2),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("offset", ctypes.c_uint64),
        ("context", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"device": (2, 0)}, "device type 2"),
        ({"ndim": -1}, "rank"),
        ({"shape": None}, "no shape"),
        ({"dims": (-1, 2)}, "invalid shape"),
        ({"dims": (1 << 40, 2)}, "invalid shape"),
        ({"dims": ((1 << 31) - 1,) * 3}, "invalid shape"),
        ({"lanes": 4}, "type"),
        ({"code": 3}, "type"),
    ],
)
def test_malformed_tensors_are_refused_unread(change: dict, message: str) -> None:
    fields = dict(change)
    dims = fields.pop("dims", (1, 2))
    shape = (ctypes.c_int64 * len(dims))(*dims)
    # The data pointer is unreadable, so reading an element would crash.
    tensor = DLTensor(8, (1, 0), len(dims), 2, 32, 1, ctypes.addressof(shape))
    for name, value in fields.items():
        setattr(tensor, name, value)
    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = (
        ctypes.py_object,
        [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p],
    )

    class Producer:
        def __dlpack_device__(self) -> tuple[int, int]:
            return (1, 0)

        def __dlpack__(self, **kwargs: object) -> object:
            return new(ctypes.addressof(tensor), b"dltensor", None)

    with pytest.raises((ValueError, TypeError), match=message):
        nv.from_dlpack(Producer())


def test_array_api_namespace() -> None:
    x = nv.array([1.0])
    assert x.__array_namespace__() is nv
    assert x.__array_namespace__(api_version="2023.12") is nv
    with pytest.raises(ValueError, match="2999"):
        x.__array_namespace__(api_version="2999.01")
    info = nv.__array_namespace_info__()
    assert info.default_dtypes()["real floating"] == nv.float32
    assert info.dtypes(kind="bool") == {"bool": nv.bool_}
    assert info.dtypes(kind=("bool", "complex floating"))["complex64"] == nv.complex64
    assert nv.default_device() in info.devices()
    with pytest.raises(ValueError, match="unknown dtype kind"):
        info.dtypes(kind="decimal")


def test_float_lists_convert_like_the_general_path():
    values = [1.5, 2, -3, 1e40, 16777217, float("-inf")]
    x = nv.array(values)
    assert x.dtype == nv.float32
    np.testing.assert_array_equal(np.asarray(x), np.asarray(nv.array([values]))[0])
    assert nv.array([1.0, True]).tolist() == [1.0, 1.0]
    assert nv.array([1.0, 2j]).dtype == nv.complex64
    assert nv.array([1.0, 2], dtype=nv.float16).dtype == nv.float16
    with pytest.raises(ValueError, match="out of the int64 range"):
        nv.array([1.0, 2**70])
    with pytest.raises(ValueError, match="non-uniform"):
        nv.array([1.0, [2.0]])
