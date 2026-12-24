"""The native array: construction, properties, printing, conversion and mutation."""

import copy
import pickle

import numpy as np
import pytest

import nuvec as nv


def test_properties():
    a = nv.array([[1, 2, 3], [4, 5, 6]], dtype=nv.int16)
    assert a.shape == (2, 3) and a.ndim == 2 and a.size == 6
    assert a.dtype is nv.int16 and a.itemsize == 2 and a.nbytes == 12
    assert a.T.shape == (3, 2) and a.mT.shape == (3, 2)
    assert len(a) == 2
    assert nv.array(1.5).shape == ()
    with pytest.raises(TypeError):
        len(nv.array(1.5))


def test_dtypes_are_singletons():
    assert nv.array([1.0]).dtype is nv.float32
    assert nv.array([1.0]).dtype == nv.float32
    assert nv.float32.size == 4 and nv.bfloat16.size == 2
    assert repr(nv.float32) == "nuvec.float32"
    assert {nv.float32: 1}[nv.array([1.0]).dtype] == 1
    assert pickle.loads(pickle.dumps(nv.float16)) is nv.float16


@pytest.mark.parametrize(
    "value, dtype",
    [
        (1, nv.int32),
        (2**40, nv.int64),
        (1.5, nv.float32),
        (True, nv.bool_),
        (1 + 2j, nv.complex64),
        ([1, 2.5], nv.float32),
        ([True, 2], nv.int32),
        (np.float64(1.5), nv.float32),
        (np.arange(3, dtype=np.int64), nv.int64),
        (np.zeros(2, np.float64), nv.float32),
    ],
)
def test_inferred_dtypes(value, dtype):
    assert nv.array(value).dtype is dtype


def test_repr():
    assert repr(nv.array([1, 2, 3])) == "array([1, 2, 3], dtype=int32)"
    assert repr(nv.array([1 / 3, 2])) == "array([0.333333, 2], dtype=float32)"
    assert repr(nv.array([1e10, 1e-5])) == "array([1e+10, 1e-05], dtype=float32)"
    assert repr(nv.array([True, False])) == "array([True, False], dtype=bool)"
    assert repr(nv.array([], dtype=nv.float32)) == "array([], dtype=float32)"
    assert repr(nv.array([[1, 2], [3, 4]])) == "array([[1, 2],\n       [3, 4]], dtype=int32)"
    assert repr(nv.array(1 + 2j)) == "array(1+2j, dtype=complex64)"
    assert repr(nv.arange(2000)) == "array([0, 1, 2, ..., 1997, 1998, 1999], dtype=int32)"
    with nv.printoptions(precision=2):
        assert repr(nv.array([1 / 3])) == "array([0.33], dtype=float32)"
    assert nv.get_printoptions().precision == -1


def test_python_conversions():
    a = nv.array([[1.5, 2.0], [3.0, 4.0]])
    assert a.tolist() == [[1.5, 2.0], [3.0, 4.0]]
    assert nv.array(2).item() == 2 and isinstance(nv.array(2).item(), int)
    assert nv.array(True).item() is True
    assert float(nv.array(2.5)) == 2.5 and int(nv.array(3)) == 3
    assert complex(nv.array(1 + 2j)) == 1 + 2j
    assert [5, 6, 7][nv.array(1)] == 6
    assert bool(nv.array(1)) and not bool(nv.array(0))
    with pytest.raises(ValueError):
        bool(nv.array([1, 2]))
    assert [x.tolist() for x in a] == [[1.5, 2.0], [3.0, 4.0]]
    assert nv.array([[]]).tolist() == [[]]


def test_numpy_protocol():
    a = nv.array([[1, 2], [3, 4]], dtype=nv.int8)
    n = np.asarray(a)
    assert n.dtype == np.int8 and n.tolist() == [[1, 2], [3, 4]]
    assert np.array(a, dtype=np.float64).dtype == np.float64
    assert np.asarray(a.T).tolist() == [[1, 3], [2, 4]]
    assert np.asarray(a, copy=False).tolist() == a.tolist()
    with pytest.raises(ValueError, match="copy"):
        np.asarray(a, dtype=np.float64, copy=False)
    b = nv.array(np.array([1.5, 2.5]).astype(">f4"))
    assert b.tolist() == [1.5, 2.5]


def test_bfloat16_to_numpy():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    a = nv.array([1.0, 2.5]).astype(nv.bfloat16)
    n = np.asarray(a)
    assert n.dtype == ml_dtypes.bfloat16 and n.astype(np.float32).tolist() == [1.0, 2.5]
    assert nv.array(n).dtype is nv.bfloat16


def test_inplace_operators_alias_like_mlx():
    x = nv.array([1.0, 2.0])
    y = x
    x += 1
    assert y.tolist() == [2.0, 3.0]
    x[0] = 10
    assert y.tolist() == [10.0, 3.0]
    z = nv.array([1.0, 2.0])
    w = z + 0
    z[1] = 5
    assert w.tolist() == [1.0, 2.0]


def test_copy_pickle_hash():
    a = nv.array([[1.0, 2.0]])
    b = copy.copy(a)
    c = copy.deepcopy(a)
    a[0, 0] = 9
    assert b.tolist() == c.tolist() == [[1.0, 2.0]]
    p = pickle.loads(pickle.dumps(a))
    assert p.tolist() == a.tolist() and p.dtype is a.dtype
    assert hash(a) != hash(b) and {a: 1}[a] == 1


def test_comparisons_with_other_types():
    a = nv.array([1, 2])
    assert (a == None) is False
    assert (a != "x") is True
    assert (a == [1, 3]).tolist() == [True, False]


def test_methods():
    a = nv.array([[1.0, -2.0], [3.0, 4.0]])
    assert a.abs().sum().item() == 10
    assert a.sum(axis=0).tolist() == [4, 2]
    assert a.max(keepdims=True).shape == (1, 1)
    assert a.reshape(4).tolist() == [1, -2, 3, 4] == a.flatten().tolist()
    assert a.reshape((1, 4)).shape == (1, 4)
    assert a.transpose().tolist() == [[1, 3], [-2, 4]]
    assert a.astype(nv.int32).dtype is nv.int32
    assert a.view(nv.int32).dtype is nv.int32
    assert a.round().tolist() == a.tolist()
    assert [p.shape for p in a.split(2)] == [(1, 2), (1, 2)]
    assert a.square().tolist() == [[1, 4], [9, 16]]
    assert a.cumsum().tolist() == [1, -1, 2, 6]
    assert a.argmax().item() == 3
    assert a.var().item() == 5.25
    assert a.at[0, 0].add(1).tolist() == [[2, -2], [3, 4]]
    assert a.real.tolist() == a.tolist() and a.imag.tolist() == [[0, 0], [0, 0]]


def test_streams_and_devices():
    assert repr(nv.cpu) == "DeviceType.cpu"
    assert repr(nv.Device(nv.cpu)) == "Device(cpu, 0)"
    # A device equals its type at index 0, as in MLX (`default_device() == gpu` selects fast paths).
    assert nv.Device(nv.gpu) == nv.gpu and nv.gpu == nv.Device(nv.gpu)
    assert nv.Device(nv.gpu, 1) != nv.gpu and nv.Device(nv.cpu) != nv.gpu
    assert nv.Device(nv.cpu) != "cpu" and len({nv.Device(nv.cpu), nv.Device(nv.cpu)}) == 1
    s = nv.new_stream(nv.cpu)
    assert s.device == nv.Device(nv.cpu)
    with nv.stream(nv.cpu):
        assert nv.default_device() == nv.Device(nv.cpu)
        a = nv.ones((2,)) + 1
    assert (a + nv.add(a, a, stream=nv.cpu)).tolist() == [6, 6]
    nv.synchronize()
    assert nv.get_active_memory() >= 0 and nv.get_peak_memory() >= 0


def test_eval_trees():
    a = nv.ones((2,)) * 3
    tree = {"x": [a, (a + 1,)], "n": 3}
    nv.eval(tree)
    nv.async_eval(a + 2)
    assert a.tolist() == [3, 3]


def test_save_and_load(tmp_path):
    a = nv.arange(6).reshape(2, 3)
    nv.save(tmp_path / "a.npy", a)
    assert nv.load(tmp_path / "a.npy").tolist() == a.tolist()
    nv.save_safetensors(str(tmp_path / "w"), {"a": a}, {"note": "x"})
    loaded, meta = nv.load(str(tmp_path / "w.safetensors"), return_metadata=True)
    assert loaded["a"].tolist() == a.tolist() and meta == {"note": "x"}
    nv.savez(tmp_path / "z", a, b=a + 1)
    z = nv.load(tmp_path / "z.npz")
    assert z["arr_0"].tolist() == a.tolist() and z["b"].tolist() == (a + 1).tolist()
    nv.savez_compressed(tmp_path / "c.npz", a)
    assert nv.load(tmp_path / "c.npz")["arr_0"].dtype is nv.int32


def test_load_refuses_untrusted_layouts(tmp_path):
    np.savez(tmp_path / "o.npz", a=np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="unsupported dtype"):
        nv.load(tmp_path / "o.npz")
    header = b'{"w":{"dtype":"F32","shape":[1048576,1048576],"data_offsets":[0,16]}}'
    path = tmp_path / "big.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(16))
    with pytest.raises(ValueError, match="do not hold"):
        nv.load(str(path))


@pytest.mark.parametrize(
    "shape,mask,value",
    [
        ((3,), [True, False, True], [10.0, 20.0]),
        ((3,), [True, False, True], [5.0]),
        ((3,), [True, False, True], 2.7),
        ((2, 2), [True, False], [7.0, 8.0]),
        ((2, 2), [True, True], [[7.0, 8.0]]),
        ((2, 3), [[True, False, True], [False, True, True]], [1.0, 2.0, 3.0, 4.0]),
    ],
)
def test_masked_assignment_matches_mlx(shape, mask, value):
    mx = pytest.importorskip("mlx.core")
    results = []
    for m in (nv, mx):
        x = m.arange(int(np.prod(shape)), dtype=m.float32).reshape(shape)
        x[m.array(mask)] = value if isinstance(value, float) else m.array(value)
        results.append(np.array(x))
    np.testing.assert_array_equal(*results)
    with pytest.raises(ValueError, match="masked_scatter"):
        y = nv.zeros((2, 2))
        y[nv.array([True, False, True])] = 0


def _gguf(kvs, tensors):
    """A GGUF v3 file: ``kvs`` are ``(key, type, packed value)``, ``tensors`` are
    ``(name, ggml dims, type, bytes)`` at 32-byte aligned offsets."""
    import struct

    def s(x):
        return struct.pack("<Q", len(x.encode())) + x.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    out += b"".join(s(k) + struct.pack("<I", t) + v for k, t, v in kvs)
    offset, data = 0, b""
    for name, dims, t, raw in tensors:
        out += s(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, t, offset)
        data += bytes(offset - len(data)) + raw
        offset = (offset + len(raw) + 31) // 32 * 32
    return out + bytes(-len(out) % 32) + data if tensors else out


def _dtype(a):
    return str(a.dtype).rsplit(".", 1)[-1]


def _ggml_q4_k(raw):
    """ggml's ``dequantize_row_q4_K``."""
    out = []
    for b in raw.reshape(-1, 144):
        d, dmin = b[:4].view("<f2").astype(np.float32)
        sc, q = b[4:16].astype(np.int32), b[16:]
        for j in range(8):
            if j < 4:
                s, m = sc[j] & 63, sc[j + 4] & 63
            else:
                s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4)
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
            nib = (q[32 * (j // 2) : 32 * (j // 2) + 32] >> (4 * (j % 2))) & 15
            out.append(np.float32(d * s) * nib.astype(np.float32) - np.float32(dmin * m))
    return np.concatenate(out).astype(np.float16)


def test_gguf_tensors_and_metadata_match_mlx(tmp_path):
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(0)

    def blocks(n, size, halfs):
        raw = rng.integers(0, 256, (n, size), dtype=np.uint8)
        for at in halfs:  # finite float16 scales
            raw[:, at : at + 2] = rng.normal(0, 0.05, (n, 1)).astype("<f2").view(np.uint8)
        return raw

    q4k = blocks(2, 144, [0, 2])
    tensors = [
        ("f32", [3, 2], 0, rng.normal(size=6).astype("<f4").tobytes()),
        ("f16", [5], 1, rng.normal(size=5).astype("<f2").tobytes()),
        ("i8", [2, 2], 24, rng.integers(-128, 127, 4, dtype=np.int8).tobytes()),
        ("i16", [3], 25, rng.integers(-999, 999, 3).astype("<i2").tobytes()),
        ("i32", [], 26, np.int32(-7).tobytes()),
        (
            "bf16",
            [4],
            30,
            rng.normal(size=4).astype("<f4").view("<u4").__rshift__(16).astype("<u2").tobytes(),
        ),
        ("blk.0.q4_0.weight", [64, 3], 2, blocks(6, 18, [0]).tobytes()),
        ("blk.0.q4_1.weight", [32, 2, 2], 3, blocks(4, 20, [0, 2]).tobytes()),
        ("q8_0", [32, 2], 8, blocks(2, 34, [0]).tobytes()),
        ("q2_k.weight", [256, 2], 10, blocks(2, 84, [80, 82]).tobytes()),
        ("q6_k.weight", [512], 14, blocks(2, 210, [208]).tobytes()),
        ("q4_k.weight", [256, 2], 12, q4k.tobytes()),
        ("empty", [0, 2], 0, b""),
    ]
    import struct

    def arr(t, fmt, *v):
        return struct.pack(f"<IQ{len(v)}{fmt}", t, len(v), *v)

    kvs = [
        ("u8", 0, struct.pack("<B", 200)),
        ("i16", 3, struct.pack("<h", -300)),
        ("u32", 4, struct.pack("<I", 4_000_000_000)),
        ("f32", 6, struct.pack("<f", 1.5)),
        ("bool", 7, struct.pack("<?", True)),
        ("str", 8, struct.pack("<Q", 6) + "héllo".encode()),
        ("u64", 10, struct.pack("<Q", 2**63 + 5)),
        ("i64", 11, struct.pack("<q", -(2**40))),
        ("a_i32", 9, arr(5, "i", 1, -2, 3)),
        ("a_bool", 9, arr(7, "?", True, False)),
        ("a_empty", 9, arr(0, "B")),
        ("a_str", 9, struct.pack("<IQ", 8, 2) + struct.pack("<Q", 1) + b"a" + struct.pack("<Q", 0)),
    ]
    path = tmp_path / "hand.gguf"
    path.write_bytes(_gguf(kvs, tensors))
    got, got_meta = nv.load(str(path), return_metadata=True)
    want, want_meta = mx.load(str(path), return_metadata=True)
    # MLX dequantizes Q4_K with each pair of sub-blocks sharing the first one's scale and
    # min; nuvec follows ggml's definition.
    assert not np.array_equal(np.array(want.pop("q4_k.weight")), _ggml_q4_k(q4k).reshape(2, 256))
    q4k_got = np.array(got.pop("q4_k.weight"))
    assert q4k_got.dtype == np.float16
    np.testing.assert_array_equal(
        q4k_got.view(np.uint16), _ggml_q4_k(q4k).reshape(2, 256).view(np.uint16)
    )
    assert sorted(got) == sorted(want)
    for k in want:
        g, w = np.array(got[k]), np.array(want[k])
        assert (_dtype(got[k]), g.shape) == (_dtype(want[k]), w.shape), k
        assert g.tobytes() == w.tobytes(), k
    assert sorted(got_meta) == sorted(want_meta)
    for k, w in want_meta.items():
        g = got_meta[k]
        if isinstance(w, mx.array):
            assert _dtype(g) == _dtype(w) and np.array_equal(np.array(g), np.array(w)), k
        else:
            assert g == w, k
    # float64 values read as float32; alone, as MLX crashes reading what follows one.
    for value in (struct.pack("<d", 2.25), arr(12, "d", 1.5, 2.5)):
        path.write_bytes(_gguf([("f", 12 if len(value) == 8 else 9, value)], []))
        got = nv.load(str(path), return_metadata=True)[1]["f"]
        want = mx.load(str(path), return_metadata=True)[1]["f"]
        assert _dtype(got) == _dtype(want) == "float32" and got.tolist() == want.tolist()


def test_gguf_save_matches_mlx(tmp_path):
    mx = pytest.importorskip("mlx.core")
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    cases = [
        ({"w": w}, {}),
        ({"w": w.astype(np.float16)}, {"s": "hi"}),
        ({"w": w.astype(np.int8).T}, {"l": ["x", "yz"]}),
        ({"w": w.astype(np.int16)}, {"e": []}),
        ({"w": w.astype(np.int32)[None]}, {"a": "u8"}),
        ({"w": w}, {"a": "f32v"}),
        ({}, {"a": "boolv"}),
        ({"z": np.zeros((0, 3), np.float32)}, {}),
    ]
    values = {"u8": (np.uint8(3),), "f32v": (np.float32([1.5, 2.5]),), "boolv": (np.bool_([True]),)}
    for i, (arrays, meta) in enumerate(cases):
        for lib, mod in (("nv", nv), ("mx", mx)):
            m = {
                k: mod.array(values[v][0]) if isinstance(v, str) and v in values else v
                for k, v in meta.items()
            }
            mod.save_gguf(
                str(tmp_path / f"{lib}{i}"), {k: mod.array(a) for k, a in arrays.items()}, m
            )
        ours, theirs = (tmp_path / f"{lib}{i}.gguf" for lib in ("nv", "mx"))
        assert ours.read_bytes() == theirs.read_bytes(), i
        nv_back = nv.load(str(theirs), return_metadata=True)
        mx_back = mx.load(str(ours), return_metadata=True)
        for k in arrays:
            assert np.array_equal(np.array(nv_back[0][k]), np.array(mx_back[0][k]))
    (tmp_path / "noext").write_bytes((tmp_path / "nv0.gguf").read_bytes())
    assert nv.load(str(tmp_path / "noext"), format="gguf")["w"].tolist() == w.tolist()
    # Several entries: MLX orders them by its hash map, nuvec in the given order.
    arrays = {"a": np.ones(3, np.float32), "b": np.ones((2, 1), np.float16), "c": np.int32([5])}
    meta = {"k": "v", "n": [1, 2]}
    nv.save_gguf(
        tmp_path / "many.gguf",
        {k: nv.array(v) for k, v in arrays.items()},
        {"k": "v", "n": nv.array([1, 2])},
    )
    back, back_meta = mx.load(str(tmp_path / "many.gguf"), return_metadata=True)
    assert {k: np.array(v).tolist() for k, v in back.items()} == {
        k: v.tolist() for k, v in arrays.items()
    }
    assert back_meta["k"] == "v" and np.array(back_meta["n"]).tolist() == meta["n"]


def test_gguf_rejects_what_mlx_rejects(tmp_path):
    mx = pytest.importorskip("mlx.core")
    for bad in (
        {"arrays": {"w": nv.zeros(2, dtype=nv.uint8)}},
        {"arrays": {}, "metadata": {"k": nv.zeros((2, 2))}},
        {"arrays": {}, "metadata": {"k": nv.zeros(0)}},
        {"arrays": {}, "metadata": {"k": nv.array(1.0, dtype=nv.float16)}},
    ):
        with pytest.raises(ValueError):
            nv.save_gguf(str(tmp_path / "bad"), **bad)
    f32 = np.ones(4, np.float32).tobytes()
    q = np.zeros(36, np.uint8).tobytes()
    for kvs, tensors, match in (
        ([], [("w", [4], 6, f32)], "unsupported type Q5_0"),
        ([], [("w", [4], 27 + 1000, f32)], "unsupported type"),
        ([], [("w.weight", [16, 4], 2, q)], "incompatible last dimension"),
        ([], [("w", [4], 0, f32), ("w", [4], 0, f32)], "duplicate tensor"),
        ([("n", 9, (9).to_bytes(4, "little") + bytes(12))], [], "nested"),
    ):
        path = tmp_path / "bad.gguf"
        path.write_bytes(_gguf(kvs, tensors))
        with pytest.raises(ValueError, match=match):
            nv.load(str(path))
        if "unsupported type" not in match or tensors[0][2] == 6:
            with pytest.raises((RuntimeError, ValueError)):
                mx.load(str(path))
    whole = _gguf([("k", 8, (5).to_bytes(8, "little") + b"hello")], [("w", [4], 0, f32)])
    for n in (0, 3, 8, 20, 30, 40, len(whole) - 1):
        (tmp_path / "t.gguf").write_bytes(whole[:n])
        with pytest.raises(ValueError):
            nv.load(str(tmp_path / "t.gguf"))
