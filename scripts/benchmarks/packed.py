"""Measure resident packed and dense products in Nuvec or MLX."""

import argparse
import hashlib
import json
import os
import platform
from statistics import quantiles
from time import perf_counter_ns

import numpy as np


def row_counts(short_batches):
    return (*range(1, 9), 16, 17, 32) if short_batches else (1, 16)


def fixture(rows, k=4096, n=1024):
    # Products are multiples of 1/64. Every possible partial sum fits float32.
    rng = np.random.default_rng(205)
    codes = rng.integers(0, 16, (n, k), dtype=np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    words = np.bitwise_or.reduce(codes.reshape(n, -1, 8) << shifts, axis=2)
    w = np.ascontiguousarray(codes.T, dtype=np.int32) - 8
    x = rng.integers(-8, 8, (rows, k), dtype=np.int32)
    return x.astype("f") / 8, w.astype("f") / 8, words, (x @ w).astype("f") / 64


def block_inputs(x, expected):
    residual = x[:, : expected.shape[1]].copy()
    return residual, np.maximum(expected + residual, 0)


def load_one_minute():
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


def native_digest(path):
    with open(path, "rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def select_mlx(mx, backend):
    if backend == "mlx-cpu":
        return mx.stream(mx.cpu)
    if backend == "mlx-metal":
        return select_metal(mx)
    raise ValueError("unknown MLX backend")


def select_metal(mx):
    metal = getattr(mx, "metal", None)
    if metal is None or not metal.is_available():
        raise RuntimeError("MLX Metal is unavailable on this installation")
    return mx.stream(mx.gpu)


def validate(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.dtype != expected.dtype:
        raise ValueError(f"expected {expected.dtype}, got {actual.dtype}")
    if not np.array_equal(actual, expected):
        raise ValueError("product differs from integer reference")


def measure(run, export, expected, clock=perf_counter_ns):
    routes = ("packed", "dense")
    record = {route: {"warm_ns": []} for route in routes}
    for i in range(-5, 40):
        for route in routes if i % 2 == 0 else routes[::-1]:
            start = clock()
            y = run(route)
            elapsed = clock() - start
            if elapsed <= 0:
                raise ValueError("nonpositive duration")
            if i == -5:
                record[route]["first_ns"] = elapsed
            elif i >= 0:
                record[route]["warm_ns"].append(elapsed)
            if i in (-5, 39):
                validate(export(y), expected)
            del y
    for timings in record.values():
        q1, median, q3 = quantiles(timings["warm_ns"], method="inclusive")
        timings.update(q1_ns=q1, median_ns=median, q3_ns=q3)
    return record


def compare(api, backend, rows, block=False):
    x, w, words, expected = fixture(rows)
    k, n = w.shape
    scale = np.full((n, k // 64), 0.125, dtype=np.float32)
    bias = np.full_like(scale, -1)
    a, dense = api.array(x), api.array(w)
    parts = api.array(words), api.array(scale), api.array(bias)
    api.eval(a, dense, *parts)
    if block:
        host, expected = block_inputs(x, expected)
        residual = api.array(host)
        api.eval(residual)

    if backend.startswith("mlx-"):

        def packed():
            return api.quantized_matmul(a, *parts, group_size=64, bits=4)
    else:
        q = api.Quantized(*parts)

        def packed():
            return api.quantized_matmul(a, q)

    def run(route):
        y = packed() if route == "packed" else a @ dense
        if block:
            y = api.maximum(y + residual, 0)
        api.eval(y)
        return y

    def export(y):
        if not backend.startswith("mlx-") and y.device != backend:
            raise ValueError("unexpected backend")
        return np.asarray(y)

    return {
        "mnk": [rows, n, k],
        "weight_bytes": {
            "packed": words.nbytes + scale.nbytes + bias.nbytes,
            "dense": w.nbytes,
        },
        **measure(run, export, expected),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "backend", choices=("cpu", "metal", "cuda", "mlx-cpu", "mlx-metal")
    )
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--rows",
        type=int,
        nargs="+",
        metavar="N",
        help="measure distinct row counts from 1 to 32 in the given order",
    )
    profile.add_argument(
        "--short-batches", action="store_true", help="measure 1–8, 16, 17 and 32 rows"
    )
    parser.add_argument(
        "--block", action="store_true", help="include residual addition and ReLU"
    )
    args = parser.parse_args(argv)
    if args.rows is None:
        args.rows = row_counts(args.short_batches)
    elif any(n < 1 or n > 32 for n in args.rows) or len(set(args.rows)) != len(
        args.rows
    ):
        parser.error("--rows requires distinct integers from 1 to 32")
    return parser, args


def main():
    parser, args = parse_args()
    if args.backend.startswith("mlx-"):
        try:
            import mlx.core as api
        except ImportError:
            parser.error(f"install MLX in a separate environment for {args.backend}")
        try:
            scope = select_mlx(api, args.backend)
        except RuntimeError as exc:
            parser.error(str(exc))
        native = api
        engine = "mlx"
    else:
        try:
            import nuvec as api
            from nuvec import _native as native
        except ImportError:
            parser.error(
                "install a Nuvec wheel in this interpreter for the requested backend"
            )

        scope = api.device(args.backend)
        engine = "nuvec"

    digest = native_digest(native.__file__)
    load_before = load_one_minute()
    with scope:
        cases = [compare(api, args.backend, rows, args.block) for rows in args.rows]
    print(
        json.dumps(
            {
                "machine": platform.machine(),
                "logical_cpus": os.cpu_count(),
                "load_1m_before": load_before,
                "load_1m_after": load_one_minute(),
                "engine": engine,
                engine: api.__version__,
                "native_sha256": digest,
                "workload": "block" if args.block else "projection",
                "numpy": np.__version__,
                "backend": args.backend,
                "dtype": "float32",
                "first_order": ["dense", "packed"],
                "warm_order": "packed first on even zero-based pairs, dense first on odd pairs",
                "cases": cases,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
