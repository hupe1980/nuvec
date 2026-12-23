# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "mlx==0.33.0; sys_platform == 'darwin' and platform_machine == 'arm64'"]
# ///
"""Run from the repo root with uv run scripts/forecasting/bench_lstsq.py [--accelerate]."""

import argparse
import platform
import statistics
import sys
import time

from measure_process import build, measure


def mlx_qr():
    import mlx.core as mx
    import numpy as np

    mx.set_default_device(mx.cpu)
    m = 34888
    i = np.arange(m)
    day, hour = i // 96, i // 4 % 24
    month = np.searchsorted(
        [31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], day, side="right"
    )
    t = (8 * np.sin(0.117 * i) + np.cos(0.031 * i)) / 10
    x = np.zeros((m, 285))
    x[i, 7 * hour + (day + 2) % 7] = 1
    k = month > 0
    for j in range(4):
        if j:
            x[i, 167 + 3 * hour + j] = t**j
        x[i[k], 240 + 4 * (month[k] - 1) + j] = t[k] ** j
    x[:, 284] = i / m
    a, b = (
        mx.array(x, dtype=mx.float64),
        mx.array((20 + np.sin(0.07 * i))[:, None], dtype=mx.float64),
    )
    del x
    mx.eval(a, b)
    times = []
    for run in range(6):
        start = time.perf_counter()
        q, r = mx.linalg.qr(a)
        beta = mx.linalg.solve_triangular(r, q.T @ b, upper=True)
        mx.eval(beta)
        elapsed = (time.perf_counter() - start) * 1000
        if run:
            times.append(elapsed)
        else:
            np.testing.assert_allclose(
                mx.sum((a @ beta - b) ** 2).item(), 17431.0560162, rtol=0, atol=1e-6
            )
        del q, r, beta
    print(
        f"MLX {mx.__version__} qr median_ms={statistics.median(times):.3f} min_ms={min(times):.3f} max_ms={max(times):.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerate", action="store_true")
    args = parser.parse_args()
    features = ["--features", "accelerate"] if args.accelerate else []
    binary = build("nuvec-core", "--bench", "lstsq", *features)
    print(
        "34888 × 285, f64, one warm-up and five solves,",
        "Accelerate" if args.accelerate else "faer",
    )
    for case in ("qr", "lstsq", "duplicate", "constant"):
        line, mb = measure([binary, "--bench"], NUVEC_LSTSQ_CASE=case)
        print(f"{line} peak_MB={mb:.2f}", flush=True)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        line, mb = measure([sys.executable, __file__, "--mlx-worker"])
        print(f"{line} peak_MB={mb:.2f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--mlx-worker"]:
        mlx_qr()
    else:
        main()
