# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy>=2"]
# ///
"""Compiled element-wise functions (GELU, SwiGLU gating, an Adam step): nuvec vs MLX on
the same machine, uncompiled and compiled.

Runs `cargo bench -p nuvec-compile --bench compile` and the same cases in MLX with the
same method (one call per `async_eval`, sustained after a warm-up, best of three bursts),
alternating the two programs twice, then prints microseconds per call and the nuvec/MLX
time ratios with their geometric means.

Usage: `just bench-compile`. Use `uv run scripts/benchmarks/compile.py --replay` for CPU replay.
Use --adam for matched trials. Redirect stdout to save every sample. Columns are
size, dtype, variant, mode, first runtime,
Nuvec µs and MLX µs. First use includes compilation, excluding process startup.
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
SIZES = [1 << 12, 1 << 20, 1 << 24]
DTYPES = {"float32": mx.float32, "float16": mx.float16}


# As in crates/nuvec-compile/benches/compile.rs.
def gelu(x):
    inner = (x + (x * x * x) * 0.044715) * 0.7978846
    return [(x * 0.5) * (mx.tanh(inner) + 1.0)]


def swiglu(g, u):
    return [g * mx.sigmoid(g) * u]


def adam(p, m, v, g):
    m = m * 0.9 + g * 0.1
    v = v * 0.999 + (g * g) * 0.001
    step = m / (mx.sqrt(v) + 1e-8)
    return [p - step * 1e-3, m, v]


def geglu(g, u):  # mlx-lm's Gemma `geglu`: nn.gelu_approx(g) * u
    return [0.5 * g * (1 + mx.tanh(0.7978846 * (g + 0.044715 * g ** 3))) * u]


def swiglu_oai(g, u):  # mlx-lm's gpt-oss `swiglu`, alpha 1.702, limit 7
    g = mx.minimum(g, 7.0)
    u = mx.clip(u, -7.0, 7.0)
    return [(u + 1) * (g * mx.sigmoid(1.702 * g))]


CASES = [("gelu", 1, gelu), ("swiglu", 2, swiglu), ("geglu", 2, geglu),
         ("swiglu-oai", 2, swiglu_oai), ("adam", 4, adam)]


def mlx_results() -> dict[tuple[str, int, str], tuple[float, float]]:
    mx.set_default_device(mx.gpu)
    out = {}
    for label, dtype in DTYPES.items():
        for name, arity, f in CASES:
            compiled = mx.compile(f)
            for n in SIZES:
                xs = [mx.random.uniform(0, 1, (n,)).astype(dtype) for _ in range(arity)]
                mx.eval(xs)
                reps = min(max(100_000_000 // n, 20), 4000)

                def burst(run, reps=reps) -> float:
                    t = time.perf_counter()
                    # Count the final synchronous call in reps, as in the Rust benchmark.
                    for _ in range(reps - 1):
                        mx.async_eval(run())
                    mx.eval(run())
                    return (time.perf_counter() - t) / reps

                def best(run) -> float:
                    burst(run)
                    return min(burst(run) for _ in range(3)) * 1e6

                plain = best(partial(f, *xs))
                fused = best(partial(compiled, *xs))
                out[(name, n, label)] = (plain, fused)
    return out


def nuvec_results() -> dict[tuple[str, int, str], tuple[float, float]]:
    proc = subprocess.run(["cargo", "bench", "-q", "-p", "nuvec-compile", "--bench", "compile"],
                          cwd=ROOT, capture_output=True, text=True, check=True)
    out = {}
    for line in proc.stdout.splitlines():
        name, n, label, plain, fused = line.split("\t")
        out[(name, int(n), label)] = (float(plain), float(fused))
    return out


def matched_adam(n: int, label: str, variant: str) -> None:
    """One fresh driver and one Rust process per case. Emit paired microseconds."""
    import numpy as np

    if os.environ.get("NUVEC_PROFILE", "0") != "0":
        raise ValueError("Run the Rust bench directly for profiling. Disable NUVEC_PROFILE for timings.")
    if n not in SIZES or label not in DTYPES or variant not in ("eager", "compiled"):
        raise ValueError("unknown Adam case")
    dtype = DTYPES[label]
    mx.set_default_device(mx.gpu)
    run = mx.compile(adam) if variant == "compiled" else adam
    # Tiling gives both runtimes the same exactly representable inputs.
    table = (1 + np.arange(127)[:, None] * np.arange(1, 5) % 127) / 128
    xs = [mx.array(np.resize(col, n).astype(label)) for col in table.T]
    mx.eval(xs)
    start = time.perf_counter_ns()
    first = run(*xs)
    mx.eval(first)
    cold = (time.perf_counter_ns() - start) / 1000
    second = run(*first, xs[3][::-1])
    tol = 1e-5 if dtype == mx.float32 else 5e-3
    p, m, v, g = table.T
    for result in (first, second):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        p = p - 1e-3 * m / (np.sqrt(v) + 1e-8)
        for actual, ref in zip(reversed(result), (v, m, p), strict=True):
            if actual.dtype != dtype or actual.shape != (n,):
                raise ValueError("unexpected Adam output")
            np.testing.assert_allclose(np.asarray(actual), np.resize(ref, n), rtol=tol, atol=tol)
        g = g[(n - 1 - np.arange(127)) % 127]
    del first, second, result, actual

    def mlx_sample(mode):
        reps = min(max(100_000_000 // n, 20), 4000) if mode == "burst" else 1
        start = time.perf_counter_ns()
        for _ in range(reps - 1):
            mx.async_eval(run(*xs))
        y = run(*xs)
        built = time.perf_counter_ns()
        mx.eval(y)
        stop = built if mode == "build" else time.perf_counter_ns()
        return (stop - start) / (1000 * reps)

    def record(mode, order, a, b):
        if not sys.stdout.isatty():
            print(n, label, variant, mode, order, a, b)

    cmd = ["cargo", "bench", "-q", "-p", "nuvec-compile", "--bench", "compile",
           "--", "--adam", str(n), label, variant]
    with subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        def rust_sample(mode):
            print(mode, file=proc.stdin, flush=True)
            return float(proc.stdout.readline())

        rust_cold = float(proc.stdout.readline())
        record("first", "mlx", rust_cold, cold)
        print(f"{n} {label} {variant} · Nuvec / MLX µs · first {rust_cold:.2f} / {cold:.2f}",
              file=sys.stderr)
        for mode in ("build", "completed", "burst"):
            samples = {"rust": [], "mlx": []}
            for i in range(-10, 60):
                if i % 2:
                    a, b = rust_sample(mode), mlx_sample(mode)
                else:
                    b, a = mlx_sample(mode), rust_sample(mode)
                if i >= 0:
                    order = "rust" if i % 2 else "mlx"
                    samples[order].append((a, b))
                    record(mode, order, a, b)
            for order, pairs in samples.items():
                a, b = np.asarray(pairs).T
                p95 = np.quantile([a, b], 0.95, axis=1, method="inverted_cdf")
                print(f"  {mode} ({order} first) p50 {np.median(a):.2f} / {np.median(b):.2f}"
                      f"  p95 {p95[0]:.2f} / {p95[1]:.2f}  paired {np.median(a/b):.3f}×",
                      file=sys.stderr)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Rust Adam benchmark failed")


def main() -> None:
    if sys.argv[1:] == ["--adam"]:
        for n in reversed(SIZES):
            for label in DTYPES:
                for variant in ("compiled", "eager"):
                    subprocess.run([sys.executable, __file__, "--adam", str(n), label, variant],
                                   check=True)
        return
    if len(sys.argv) == 5 and sys.argv[1] == "--adam":
        matched_adam(int(sys.argv[2]), sys.argv[3], sys.argv[4])
        return
    if sys.argv[1:] == ["--replay"]:
        print("CPU replay · steps, first trace + replay (ns), warm replay (ns), completed (ns)", flush=True)
        subprocess.run(["cargo", "bench", "-q", "-p", "nuvec-compile", "--bench", "compile",
                        "--", "--replay"], cwd=ROOT, check=True)
        return
    if sys.argv[1:]:
        raise SystemExit("usage: compile.py [--replay | --adam [SIZE DTYPE eager|compiled]]")
    runs = [(nuvec_results(), mlx_results()) for _ in range(2)]

    def best(side, key, i):
        return min(r[side][key][i] for r in runs)

    print(f"GPU compiled element-wise functions, {platform.machine()} {platform.mac_ver()[0]}; "
          f"MLX {mx.__version__}; µs per call (best of 3 bursts x 2 alternating runs)")
    print("| case | elements | dtype | nuvec µs (plain / compiled) | MLX µs (plain / compiled) "
          "| nuvec / MLX (plain / compiled) |")
    print("|---|---:|---|---:|---:|---:|")
    for label in DTYPES:
        ratios: list[list[float]] = [[], []]
        for name, _, _ in CASES:
            for n in SIZES:
                o = [best(0, (name, n, label), i) for i in range(2)]
                t = [best(1, (name, n, label), i) for i in range(2)]
                r = [o[i] / t[i] for i in range(2)]
                ratios[0].append(r[0])
                ratios[1].append(r[1])
                print(f"| {name} | {n} | {label} | {o[0]:.1f} / {o[1]:.1f} | "
                      f"{t[0]:.1f} / {t[1]:.1f} | {r[0]:.2f}× / {r[1]:.2f}× |")
        gm = [math.exp(sum(math.log(x) for x in rs) / len(rs)) for rs in ratios]
        print(f"| **geomean** | | {label} | | | **{gm[0]:.2f}× / {gm[1]:.2f}×** |")


if __name__ == "__main__":
    main()
