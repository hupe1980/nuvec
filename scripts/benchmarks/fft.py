# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "nuvec", "numpy"]
# ///
"""Time Fourier transforms against MLX on the same Mac.

Each case evaluates four transforms of one input at once, alternating between the libraries,
and prints the best time per transform.
Inputs are 32 MB; spectrograms are of 8 signals of 480,000 samples.

Usage: `python scripts/benchmarks/fft.py [case ...]`, for example `rfft "stft 400"`.
"""

import sys
import time
from collections.abc import Callable, Iterator
from typing import Any

import mlx.core as mx
import numpy as np

import nuvec as nv

BYTES = 32 << 20
TIMES = 4
ROUNDS = 25


def cases() -> Iterator[tuple[str, tuple[int, ...], bool, Callable[[Any, Any], Any]]]:
    for n in (64, 256, 400, 512, 1024, 4096, 1009, 65536, 1 << 20):
        b = BYTES // (8 * n)
        yield f"fft {n}", (b, n), True, lambda m, x: m.fft.fft(x)
        yield f"rfft {n}", (2 * b, n), False, lambda m, x: m.fft.rfft(x)
        yield f"irfft {n}", (2 * b, n // 2 + 1), True, lambda m, x, n=n: m.fft.irfft(x, n)
    for n in (256, 1024):
        b = BYTES // (8 * n * n)
        yield f"fft2 {n}", (b, n, n), True, lambda m, x: m.fft.fft2(x)
        yield f"rfft2 {n}", (2 * b, n, n), False, lambda m, x: m.fft.rfft2(x)
    for n in (256, 1024):
        yield f"fft {n} columns", (n, BYTES // (8 * n)), True, lambda m, x: m.fft.fft(x, axis=0)
    for n, hop in ((400, 160), (512, 160), (2048, 512)):
        window = np.hanning(n + 1)[:-1].astype(np.float32)

        def stft(m: Any, x: Any, n: int = n, hop: int = hop, w: Any = window) -> Any:
            return m.fft.stft(x, n, hop, window=m.array(w))

        yield f"stft {n}/{hop}", (8, 480_000), False, stft


def main() -> None:
    only = sys.argv[1:]
    rng = np.random.default_rng(0)
    print(f"{'case':18} {'nuvec ms':>9} {'mlx ms':>9} {'mlx/nuvec':>10}")
    for name, shape, is_complex, f in cases():
        if only and not any(o in name for o in only):
            continue
        x = rng.standard_normal(shape, dtype=np.float32)
        if is_complex:
            x = (x + 1j * rng.standard_normal(shape, dtype=np.float32)).astype(np.complex64)
        inputs = {m: m.array(x) for m in (nv, mx)}
        best = {nv: np.inf, mx: np.inf}
        for i in range(ROUNDS + 1):
            for m in (nv, mx) if i % 2 else (mx, nv):
                y = inputs[m]
                m.eval(y)
                t = time.perf_counter()
                m.eval([f(m, y) for _ in range(TIMES)])
                t = (time.perf_counter() - t) / TIMES * 1e3
                if i:
                    best[m] = min(best[m], t)
        print(f"{name:18} {best[nv]:9.3f} {best[mx]:9.3f} {best[mx] / best[nv]:10.2f}", flush=True)


if __name__ == "__main__":
    main()
