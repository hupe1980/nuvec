"""Differential tests: ``nuvec.fft`` against ``mlx.core.fft`` on the same inputs.

Where MLX 0.33 is wrong or refuses, NumPy in float64 is the reference.
"""

from typing import Any

import numpy as np
import pytest

import nuvec as nv

mx = pytest.importorskip("mlx.core")

RNG = np.random.default_rng(11)
STREAMS = [nv.cpu, nv.gpu] if nv.is_available(nv.gpu) else [nv.cpu]
REAL = RNG.standard_normal((3, 10, 12), dtype=np.float32)
COMPLEX = (REAL + 1j * RNG.standard_normal(REAL.shape)).astype(np.complex64)
SIGNAL = RNG.standard_normal((2, 1000), dtype=np.float32)
HANN = np.hanning(65)[:-1].astype(np.float32)


@pytest.fixture(params=STREAMS, ids=str, autouse=True)
def stream(request: pytest.FixtureRequest) -> Any:
    before = nv.default_device()
    nv.set_default_device(request.param)
    yield request.param
    nv.set_default_device(before)


def close(actual: Any, expected: Any, tol: float = 1e-5) -> None:
    a, e = np.array(actual), np.array(expected)
    assert a.shape == e.shape
    assert a.dtype == e.dtype
    assert np.abs(a - e).max(initial=0) <= tol * max(1.0, np.abs(e).max(initial=0))


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft", "hfft", "ihfft"])
@pytest.mark.parametrize("kw", [{}, {"n": 7}, {"n": 17, "axis": 1}, {"axis": 0}])
def test_one_axis(name: str, norm: str, kw: dict[str, int]) -> None:
    x = REAL if name in ("rfft", "ihfft") else COMPLEX
    got = getattr(nv.fft, name)(nv.array(x), norm=norm, **kw)
    close(got, getattr(mx.fft, name)(mx.array(x), norm=norm, **kw))


@pytest.mark.parametrize("name", ["fft", "ifft", "rfft", "irfft"])
@pytest.mark.parametrize("kw", [{}, {"s": [6, 5]}, {"axes": [0, 2]}, {"s": [4, 9], "axes": [2, 1]}])
def test_several_axes(name: str, kw: dict[str, list[int]]) -> None:
    x = REAL if name == "rfft" else COMPLEX
    for suffix in ("2", "n"):
        got = getattr(nv.fft, name + suffix)(nv.array(x), **kw)
        # MLX's n-dimensional forms ask for the axes; nuvec takes the last ones, as NumPy does.
        kw = {"axes": [-2, -1], **kw} if "s" in kw else kw
        close(got, getattr(mx.fft, name + suffix)(mx.array(x), **kw))


@pytest.mark.parametrize("n", [1, 2, 3, 97, 1009, 2310, 4096, 5000, 10007, 1 << 17])
def test_lengths(n: int) -> None:
    x = RNG.standard_normal((2, n)) + 1j * RNG.standard_normal((2, n))
    want = np.fft.fft(x.astype(np.complex64).astype(np.complex128))
    got = np.array(nv.fft.fft(nv.array(x.astype(np.complex64))))
    assert np.linalg.norm(got - want) <= 1e-6 * np.linalg.norm(want)


def test_shifts_and_frequencies() -> None:
    for m, axes in ((1, None), (2, [1]), (3, [0, 2])):
        x = REAL[:, : 6 + m]
        for name in ("fftshift", "ifftshift"):
            got = getattr(nv.fft, name)(nv.array(x), axes=axes)
            close(got, getattr(mx.fft, name)(mx.array(x), axes=axes), 0)
    for n, d in ((8, 1.0), (9, 0.5)):
        for name in ("fftfreq", "rfftfreq"):
            close(getattr(nv.fft, name)(n, d), getattr(mx.fft, name)(n, d))


@pytest.mark.parametrize(
    "kw",
    [
        {"hop_length": 16},
        {"center": False},
        {"pad_mode": "constant", "norm": "ortho"},
        {"pad_mode": "edge", "onesided": False},
        {"win_length": 40},
    ],
)
def test_short_time(kw: dict[str, Any]) -> None:
    window = kw.get("win_length") is None
    a = nv.fft.stft(nv.array(SIGNAL), 64, window=nv.array(HANN) if window else None, **kw)
    b = mx.fft.stft(mx.array(SIGNAL), 64, window=mx.array(HANN) if window else None, **kw)
    close(a, b)
    if kw.get("center", True) and window:
        kw = {k: v for k, v in kw.items() if k != "pad_mode"}
        back = nv.fft.istft(a, 64, window=nv.array(HANN), length=960, **kw)
        close(back, SIGNAL[:, :960])


def test_gradients() -> None:
    def loss(m: Any) -> Any:
        w = m.array(COMPLEX[0, :, :7])
        return lambda x: m.sum(m.abs(m.fft.rfft(x) * w) ** 2)

    x = REAL[0]
    close(nv.grad(loss(nv))(nv.array(x)), mx.grad(loss(mx))(mx.array(x)), 1e-4)


def test_misuse() -> None:
    x = nv.array(REAL)
    with pytest.raises(ValueError, match="norm"):
        nv.fft.fft(x, norm="unitary")
    with pytest.raises(ValueError):
        nv.fft.fft(x, n=0)
    with pytest.raises(ValueError):
        nv.fft.fftn(x, s=[4], axes=[0, 1])
