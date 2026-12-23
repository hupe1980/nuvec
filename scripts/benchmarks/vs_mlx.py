# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy==2.5.4"]
# ///
"""Compares nuvec and MLX on the same machine.

Times identical workloads in MLX (CPU device, pinned version), runs
`cargo bench -p nuvec-core --bench vs_mlx`, and prints a markdown table with median
times and the nuvec/MLX ratio (lower is better for nuvec).

Use `just bench-mlx` for the full table, or run this script with `--activations-only`
to measure just the four CPU activation cells (no GPU needed).
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]


def median_us(samples: list[float]) -> float:
    return sorted(samples)[len(samples) // 2] * 1e6


def bench(reps: int, run) -> float:
    # As many warm-up runs as timed ones, as the Rust side: the GPU clock ramps up.
    for _ in range(max(reps, 3)):
        run()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        run()
        samples.append(time.perf_counter() - start)
    return median_us(samples)


def mlx_results(device=mx.cpu, prefix: str = "", *, activations_only: bool = False) -> dict[str, float]:
    mx.set_default_device(device)
    out: dict[str, float] = {}
    one = mx.array(1.0, dtype=mx.float32)

    if not prefix:
        for tag, dtype in (("f16", mx.float16), ("bf16", mx.bfloat16)):
            a = mx.arange(-4.0, 4.0, 1.0 / 512).astype(dtype)
            b = -a
            mx.eval(a, b)
            out[f"cpu_sigmoid_{tag}_4096"] = bench(100, lambda a=a: mx.eval(mx.sigmoid(a)))
            out[f"cpu_logaddexp_{tag}_4096"] = bench(100, lambda a=a, b=b: mx.eval(mx.logaddexp(a, b)))

    if activations_only:
        return out

    def dispatch() -> None:
        x = mx.array(0.0, dtype=mx.float32)
        for _ in range(10_000):
            x = x + one
        mx.eval(x)

    out[prefix + "dispatch_10k"] = bench(20 if not prefix else 10, dispatch)

    def dispatch_named() -> None:
        x = mx.array(0.0, dtype=mx.float32)
        for _ in range(10_000):
            x = mx.add(x, one)
        mx.eval(x)

    if not prefix:
        out["dispatch_10k_named"] = bench(20, dispatch_named)
    # Op-level cells: element-wise, reduction and creation kernels at 1K and 1M elements.
    for tag, size in (("1k", 1_000), ("1m", 1_000_000)):
        x = mx.arange(0, size, 1, dtype=mx.float32) / size
        mx.eval(x)
        out[f"{prefix}op_exp_{tag}"] = bench(50, lambda x=x: mx.eval(mx.exp(x)))
        out[f"{prefix}op_mul_{tag}"] = bench(50, lambda x=x: mx.eval(x * x))
        out[f"{prefix}op_max_{tag}"] = bench(50, lambda x=x: mx.eval(mx.max(x)))
        out[f"{prefix}op_arange_{tag}"] = bench(
            50, lambda size=size: mx.eval(mx.arange(0, size, 1, dtype=mx.float32)))
    a = mx.arange(0, 1e6, 1, dtype=mx.float32)
    b = mx.ones((1_000_000,), dtype=mx.float32)
    mx.eval(a, b)
    out[prefix + "add_1m"] = bench(50, lambda: mx.eval(a + b))
    out[prefix + "sum_1m"] = bench(50, lambda: mx.eval(mx.sum(a)))
    m, n = a.reshape(1000, 1000), b.reshape(1000, 1000)
    mx.eval(m, n)
    out[prefix + "add_strided_1m"] = bench(50, lambda: mx.eval(m.T + n))
    out[prefix + "sum_axis_1k"] = bench(50, lambda: mx.eval(mx.sum(m, axis=1)))
    for size in (256, 1024):
        x, y = mx.ones((size, size)), mx.ones((size, size))
        mx.eval(x, y)
        out[f"{prefix}matmul_{size}"] = bench(20 if prefix else (10 if size > 512 else 50), lambda x=x, y=y: mx.eval(x @ y))
    return out


def nuvec_results(activations_only: bool) -> dict[str, float]:
    proc = subprocess.run(
        # `accelerate` as `nuvec` enables it by default (MLX's CPU uses Accelerate too).
        ["cargo", "bench", "-q", "-p", "nuvec-core", "--features", "accelerate", "--bench", "vs_mlx",
         *(["--", "--activations-only"] if activations_only else [])],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    results = {}
    for line in proc.stdout.splitlines():
        name, _, value = line.partition("\t")
        if value:
            results[name] = float(value)
    return results


def machine() -> str:
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return f"{cpu}, {platform.system()} {platform.release()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activations-only", action="store_true")
    args = parser.parse_args()
    theirs = mlx_results(activations_only=args.activations_only)
    if not args.activations_only:
        theirs.update(mlx_results(mx.gpu, "gpu_"))
    ours = nuvec_results(args.activations_only)
    print(f"Machine: {machine()}")
    print(f"MLX {mx.__version__}; rows without a prefix use the CPU device, `gpu_` rows the GPU.")
    print("nuvec release build. Medians over repeated runs; MLX timings include Python overhead.\n")
    print("| workload | nuvec (µs) | MLX (µs) | nuvec / MLX |")
    print("|---|---:|---:|---:|")
    for name, mlx_us in theirs.items():
        ours_us = ours.get(name)
        if ours_us is None:
            print(f"| {name} | n/a | {mlx_us:.1f} | n/a |")
        else:
            print(f"| {name} | {ours_us:.1f} | {mlx_us:.1f} | {ours_us / mlx_us:.2f}× |")


if __name__ == "__main__":
    main()
