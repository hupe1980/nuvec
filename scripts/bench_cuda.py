# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx[cuda13]==0.33.0"]
# ///
"""Compare MLX CUDA kernels with cuda_bench. TF32 defaults to off for this runner."""

import argparse
import json
import math
import os
import time


def bench(mx, f, iters):
    for _ in range(3):
        mx.eval(f())
    mx.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        mx.async_eval(f())
    mx.synchronize()
    return (time.perf_counter() - t) / iters


def emit(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def bench_bandwidth(mx):
    n = 1 << 26
    for dt, name in [
        (mx.float32, "float32"),
        (mx.float16, "float16"),
        (mx.bfloat16, "bfloat16"),
    ]:
        a = mx.ones((n,), dtype=dt)
        b = mx.ones((n,), dtype=dt)
        mx.eval(a, b)
        for op, f, arity in [
            ("Add", lambda a=a, b=b: a + b, 2),
            ("Exp", lambda a=a: mx.exp(a), 1),
        ]:
            s = bench(mx, f, 20)
            size = a.itemsize
            emit(
                op=op,
                dtype=name,
                n=n,
                ms=s * 1e3,
                gbps=(arity + 1) * n * size / s / 1e9,
            )
        x = mx.ones((8192, 8192), dtype=dt)
        mx.eval(x)
        s = bench(mx, lambda x=x: mx.sum(x, axis=-1), 20)
        emit(
            op="RowSum",
            dtype=name,
            shape=[8192, 8192],
            ms=s * 1e3,
            gbps=8192 * 8192 * x.itemsize / s / 1e9,
        )


def bench_attention(mx, *, sdpa_first=False):
    shape = (1, 20, 1500, 64)
    index = mx.arange(20 * 1500 * 64, dtype=mx.int32).reshape(shape)
    q, k, v = [
        ((index + 37 * seed) % 251 - 125).astype(mx.float32) / 128 for seed in range(3)
    ]
    mx.eval(q, k, v)

    def decomposed():
        scores = (q @ k.swapaxes(-1, -2)) * 0.125
        return mx.contiguous(
            (mx.softmax(scores, axis=-1, precise=True) @ v).swapaxes(1, 2)
        )

    def sdpa():
        result = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
        return mx.contiguous(result.swapaxes(1, 2))

    if not mx.allclose(decomposed(), sdpa(), rtol=1e-4, atol=1e-4).item():
        raise SystemExit("attention controls disagree")
    routes = [("decomposed", decomposed), ("sdpa", sdpa)]
    if sdpa_first:
        routes.reverse()
    # Report a complete pair or no timings if the second measurement fails.
    results = [(route, bench(mx, operation, 20) * 1e3) for route, operation in routes]
    if not all(math.isfinite(ms) and ms > 0 for _, ms in results):
        raise SystemExit("invalid attention timing")
    for route, ms in results:
        emit(
            op="Attention",
            route=route,
            dtype="float32",
            shape=shape,
            output="BLHD",
            ms=ms,
        )


def main(gemm=None, attention=False):
    tf32 = os.environ.setdefault("MLX_ENABLE_TF32", "0")
    if tf32 not in ("0", "1"):
        raise SystemExit("MLX_ENABLE_TF32 must be 0 or 1")
    if "NVIDIA_TF32_OVERRIDE" in os.environ:
        raise SystemExit("unset NVIDIA_TF32_OVERRIDE before comparing TF32 modes")
    if attention and tf32 != "0":
        raise SystemExit("attention requires MLX_ENABLE_TF32=0")
    import mlx.core as mx

    if not mx.cuda.is_available():
        raise SystemExit("MLX CUDA is unavailable")
    mx.set_default_device(mx.gpu)
    dev = mx.device_info() if hasattr(mx, "device_info") else {}
    emit(
        tool="mlx",
        version=mx.__version__,
        tf32=tf32,
        device=str(dev.get("device_name", "")),
    )
    if attention:
        return bench_attention(mx, sdpa_first=attention == "sdpa-first")
    if not gemm:
        bench_bandwidth(mx)
    for dt, name in [
        (mx.float16, "float16"),
        (mx.bfloat16, "bfloat16"),
        (mx.float32, "float32"),
    ]:
        if gemm and gemm not in ("all", name):
            continue
        for size in [1024, 2048, 4096, 8192]:
            # A GPU at its power limit runs constant matrices faster than real ones.
            a, b = [
                mx.random.uniform(-0.5, 0.5, (size, size)).astype(dt) for _ in range(2)
            ]
            mx.eval(a, b)
            s = bench(mx, lambda a=a, b=b: a @ b, 5 if size >= 8192 else 20)
            emit(
                op="Gemm",
                tf32=tf32,
                dtype=name,
                size=size,
                ms=s * 1e3,
                tflops=2 * size**3 / s / 1e12,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--attention",
        nargs="?",
        const="decomposed-first",
        choices=("decomposed-first", "sdpa-first"),
        help="compare unmasked FP32 attention in the selected order",
    )
    mode.add_argument(
        "--gemm", choices=("all", "float16", "bfloat16", "float32"), help="time only matrix products"
    )
    args = parser.parse_args()
    main(args.gemm, args.attention)
