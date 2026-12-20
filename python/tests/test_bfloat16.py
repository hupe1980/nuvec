"""Installed BF16 interop with and without the optional dtype provider."""

import json
import os
import subprocess
import sys
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np
import pytest

import nuvec as nv


def test_optional_provider():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
import nuvec as nv
assert "ml_dtypes" not in sys.modules
sys.modules["ml_dtypes"] = None
for request in [lambda: nv.bfloat16, lambda: nv.ones(2, dtype="bfloat16"),
                lambda: nv.array([1.0]).astype("bfloat16")]:
    try:
        request()
    except ImportError as error:
        assert "nuvec[bf16]" in str(error)
    else:
        raise AssertionError("missing BF16 provider accepted")
assert nv.ones(2).sum().item() == 2
assert not hasattr(nv, "invalid_dtype")
""",
        ],
        check=True,
        timeout=30,
    )


def test_void_is_not_bfloat16():
    with pytest.raises(TypeError):
        nv.array(np.zeros(4, dtype="V2"))


def test_bfloat16_storage():
    bf = pytest.importorskip("ml_dtypes").bfloat16
    assert nv.bfloat16 is bf
    bits = np.arange(65536, dtype=np.uint16)
    host = bits.copy().view(bf)
    x = nv.array(host)
    host[:] = 0
    assert x.dtype == bf and x.nbytes == 131072
    out = x.numpy()
    assert out.dtype == bf and out.flags.writeable
    np.testing.assert_array_equal(out.view(np.uint16), bits)
    out[:] = 0
    np.testing.assert_array_equal(x.numpy().view(np.uint16), bits)


def test_bfloat16_views():
    bf = pytest.importorskip("ml_dtypes").bfloat16
    a = np.arange(12, dtype=np.float32).astype(bf).reshape(3, 4)
    unaligned = np.ndarray(a.shape, dtype=bf, buffer=bytearray(a.nbytes + 1), offset=1)
    unaligned[:] = a
    for view in (a.T[::-1], a[:0], a[1, 1], unaligned, a.byteswap().view(a.dtype.newbyteorder())):
        x = nv.array(view)
        assert x.dtype == bf and x.shape == view.shape
        np.testing.assert_array_equal(x.numpy().astype(np.float32), view.astype(np.float32))


@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_bfloat16_cast(device):
    bf = pytest.importorskip("ml_dtypes").bfloat16
    if device == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    bits = np.array([0x8001, 0x80008001, 0x3F808000, 0x3F818000], dtype=np.uint32)
    expected = [1, 0x8001, 0x3F80, 0x3F82]
    with nv.device(device):
        x = nv.array(bits.view(np.float32))
        y = x.astype("bfloat16")
        assert y.dtype == bf and y.device == device and not y.is_evaluated
        assert y.astype(nv.bfloat16) is y
        np.testing.assert_array_equal(y.numpy().view(np.uint16), expected)
        compiled = nv.compile(lambda z: z.astype(nv.bfloat16).astype(nv.float32))
        np.testing.assert_array_equal(compiled(x).numpy().view(np.uint32), np.array(expected) << 16)
        a = nv.ones((2, 3), dtype=nv.bfloat16)
        assert (a @ a.T).numpy().tolist() == [[3, 3], [3, 3]]
        grad = nv.grad(lambda z: (z * z).sum())(a)
        assert grad.dtype == bf
        np.testing.assert_array_equal(grad.numpy().astype(np.float32), np.full(a.shape, 2))
        weights = nv.quantize(nv.ones((2, 64), dtype=bf))
        output = nv.quantized_matmul(nv.ones((1, 64), dtype=bf), weights)
        assert output.dtype == bf and output.device == device
        assert output.tolist() == [[64, 64]]


@pytest.mark.parametrize("device", ["cpu", "metal", "cuda"])
def test_bfloat16_projection(device):
    report = next(row for row in nv.device_report() if row.backend == device)
    if device == "cuda" and os.environ.get("NUVEC_REQUIRE_GPU") == "1":
        assert report.is_ready, report
        bf = nv.bfloat16
    else:
        if not report.is_ready:
            pytest.skip(str(report))
        bf = pytest.importorskip("ml_dtypes").bfloat16

    bits = np.array([0x8001, 0x80008001, 0x80000000, 0x3F808000, 0x3F818000, 0x41CA8003], "u4")
    expected = np.array([1, 0x8001, 0x8000, 0x3F80, 0x3F82, 0x41CB], "u4")
    with nv.device(device):
        src = nv.array(bits.view(np.float32))
        narrow = src.astype(bf)
        assert src.device == narrow.device == device
        assert narrow.shape == bits.shape and narrow.dtype == bf
        np.testing.assert_array_equal(narrow.numpy().view(np.uint16), expected)
        wide = narrow.astype(nv.float32)
        assert wide.device == device and wide.shape == bits.shape and wide.dtype == nv.float32
        np.testing.assert_array_equal(wide.numpy().view(np.uint32), expected << 16)

        # Sparse inputs keep all three packing permutations distinct after BF16 rounding.
        words = [sum(((9 * w + j) % 16) << (4 * j) for j in range(8)) for w in range(16)]
        q = nv.Quantized(
            nv.array([words], dtype=nv.uint32),
            nv.array([[0.5, 0.25]], dtype=bf),
            nv.array([[-1.0, 2.0]], dtype=bf),
        )
        host = np.zeros((1, 128), dtype=bf)
        host[0, [0, 8, 64, 72]] = [1, 2, 4, 8]
        x = nv.array(host)
        assert all(t.device == device for t in (x, *q.arrays))
        y = nv.quantized_matmul(x, q)
        assert y.device == device and y.shape == (1, 1) and y.dtype == bf
        assert y.item() == 40.0 and bool(y)
        np.testing.assert_array_equal(y.numpy().view(np.uint16), [[0x4220]])


def test_installed_bfloat16_check():
    for backend in ("cpu", "metal", "cuda"):
        report = next(row for row in nv.device_report() if row.backend == backend)
        if backend == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            assert not report.is_ready, report
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "nuvec",
                "--check",
                backend,
                "--workload",
                "bf16",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        payload = json.loads(proc.stdout)
        assert report._asdict() in payload["devices"]
        check = payload["check"]
        assert check["backend"] == backend and check["workload"] == "bf16"
        if not report.is_ready:
            assert proc.returncode == 1 and check["status"] == "unavailable"
        elif find_spec("ml_dtypes") is None:
            assert proc.returncode == 1 and check["status"] == "failed"
            assert check["reason"] == "dependency"
            assert "ml-dtypes" in check["action"]
        else:
            assert proc.returncode == 0 and check["status"] == "passed"


def test_bfloat16_dependency(monkeypatch, capsys):
    import nuvec.__main__ as cli

    monkeypatch.setattr(nv.Array, "astype", Mock(side_effect=ImportError("private")))
    assert cli.main(["--check", "cpu", "--workload", "bf16"]) == 1
    text = capsys.readouterr().out
    assert "dependency" in text and "ml-dtypes" in text and "private" not in text


@pytest.mark.parametrize("reason", ["value", "shape", "device", "dtype"])
def test_bfloat16_failure(monkeypatch, capsys, reason):
    import nuvec.__main__ as cli

    bf = pytest.importorskip("ml_dtypes").bfloat16
    result = Mock(device="cpu", shape=(6,), dtype=np.dtype(bf))
    result.numpy.return_value = np.array(
        [0, 0x8001, 0x8000, 0x3F80, 0x3F82, 0x41CB], np.uint16
    ).view(bf)
    if reason != "value":
        setattr(result, reason, "invalid")
    monkeypatch.setattr(nv.Array, "astype", lambda *_: result)
    assert cli.main(["--check", "cpu", "--workload", "bf16", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["check"]["reason"] == reason


def test_unavailable_before_provider(monkeypatch):
    import nuvec.__main__ as cli

    verify = Mock(side_effect=AssertionError("unexpected execution"))
    monkeypatch.setattr(cli, "_verify", verify)
    unavailable = nv.DeviceReport("metal", False, False, False, "not_built", "Use CPU.")
    assert cli._check(unavailable, "bf16")["status"] == "unavailable"
    verify.assert_not_called()


def test_bfloat16_alias(monkeypatch):
    from nuvec.__main__ import _check

    bf = pytest.importorskip("ml_dtypes").bfloat16
    monkeypatch.setitem(np.sctypeDict, "bfloat16", np.uint16)
    x = nv.array([1.5, -2.0], dtype="bfloat16")
    assert x.dtype.type is bf
    assert x.numpy().dtype.type is bf
    assert x.numpy().tolist() == [1.5, -2.0]
    assert nv.array([1], dtype=np.uint16).dtype.type is np.uint16
    assert _check(nv.device_report()[0], "bf16")["status"] == "passed"
    assert np.sctypeDict["bfloat16"] is np.uint16


def test_bfloat16_retry():
    pytest.importorskip("ml_dtypes")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
import nuvec as nv
from unittest.mock import patch
import importlib

sys.modules["ml_dtypes"] = None
try:
    nv.bfloat16
except ImportError:
    pass
else:
    raise AssertionError("provider unexpectedly available")
del sys.modules["ml_dtypes"]
import ml_dtypes
with patch.object(importlib, "import_module", wraps=importlib.import_module) as lookup:
    assert nv.bfloat16 is ml_dtypes.bfloat16
    x = nv.ones(2, dtype="bfloat16")
    assert x.dtype.type is nv.bfloat16
    lookup.assert_called_once_with("ml_dtypes")
""",
        ],
        check=True,
        timeout=30,
    )


def test_incompatible_provider():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import nuvec as nv
from nuvec.__main__ import _check

cpu = nv.device_report()[0]
for provider in (SimpleNamespace(), SimpleNamespace(bfloat16=np.uint16),
                 SimpleNamespace(bfloat16=np.float16), SimpleNamespace(bfloat16=None)):
    sys.modules["ml_dtypes"] = provider
    try:
        nv.array([1.5], dtype="bfloat16")
    except ImportError as error:
        assert "ml-dtypes" in str(error)
    else:
        raise AssertionError("incompatible provider accepted")
    assert _check(cpu, "bf16")["reason"] == "dependency"
with patch("importlib.import_module", side_effect=OSError("private loader path")):
    report = _check(cpu, "bf16")
    assert report["reason"] == "dependency" and "private" not in str(report)
    try:
        nv.bfloat16
    except ImportError as error:
        assert isinstance(error.__cause__, OSError)
    else:
        raise AssertionError("loader failure ignored")
del sys.modules["ml_dtypes"]
with nv.device("cpu"):
    assert nv.ones(2).sum().item() == 2
from importlib.util import find_spec
if find_spec("ml_dtypes"):
    assert _check(cpu, "bf16")["status"] == "passed"
""",
        ],
        check=True,
        timeout=30,
    )


def test_bfloat_scalar_without_snapshot(monkeypatch):
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    for value in (1.0078125, -0.0, np.inf, np.nan):
        x = nv.array(np.array([value], dtype=bf16))
        monkeypatch.setattr(nv.Array, "numpy", lambda self: pytest.fail("unexpected snapshot"))
        actual = x.item()
        assert type(actual) is float
        assert actual == value or (np.isnan(value) and np.isnan(actual))
        assert bool(x) == bool(value)


@pytest.mark.parametrize("device", ["metal", "cuda"])
def test_pending_device_scalar(device):
    report = next(row for row in nv.device_report() if row.backend == device)
    if not report.is_ready:
        pytest.skip(str(report))
    with nv.device(device):
        dtypes = [nv.float32, nv.float16]
        if find_spec("ml_dtypes"):
            dtypes.append(nv.bfloat16)
        for dtype in dtypes:
            x = nv.array([[1.5]], dtype=dtype)
            value = x @ x
            assert value.device == device
            with nv.guard_host_reads():
                with pytest.raises(RuntimeError, match="implicit truth"):
                    bool(value)
                assert not value.is_evaluated
                assert value.item() == 2.25
            assert bool(value) and value.item() == 2.25


def test_cuda_half_product():
    report = next(row for row in nv.device_report() if row.backend == "cuda")
    if os.environ.get("NUVEC_REQUIRE_GPU") == "1":
        assert report.is_ready, report
    if not report.is_ready:
        pytest.skip(str(report))
    with nv.device("cuda"):
        dtypes = [nv.float16]
        if find_spec("ml_dtypes"):
            dtypes.append(nv.bfloat16)
        for dtype in dtypes:
            # Rounding each partial sum to either half format would lose the unit.
            x = nv.array([[4096, 1, -4096]], dtype=dtype)
            w = nv.array([[1], [1], [1]], dtype=dtype)
            y = x @ w
            assert y.device == "cuda" and y.dtype == dtype
            assert nv.cuda_profile(y).code == "experimental_dtype"
            with pytest.raises(RuntimeError, match="unsupported_dtype"):
                (y + y).eval()
            assert not y.is_evaluated
            np.testing.assert_array_equal(y.numpy(), [[1]])


@pytest.mark.parametrize("device", ["cpu", "metal", "cuda"])
def test_numpy_out_float(device):
    report = next(row for row in nv.device_report() if row.backend == device)
    if device == "cuda" and os.environ.get("NUVEC_REQUIRE_GPU") == "1":
        assert report.is_ready, report
    if not report.is_ready:
        pytest.skip(str(report))
    with nv.device(device):
        dtypes = [nv.float16, nv.float32]
        if find_spec("ml_dtypes"):
            dtypes.append(nv.bfloat16)
        for dtype in dtypes:
            x = nv.array([[1, 2], [3, 4]], dtype=dtype)
            dst = np.zeros((2, 2), dtype=dtype)
            for y, expected in [(x @ x, [[7, 10], [15, 22]]), (x, [[1, 2], [3, 4]])]:
                assert y.numpy(out=dst) is dst
                np.testing.assert_array_equal(dst, expected)
