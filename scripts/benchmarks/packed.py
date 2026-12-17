"""Measure resident packed and dense products with an installed Nuvec wheel."""

import argparse
import json
from time import perf_counter_ns

import numpy as np


def fixture(rows, k=4096, n=1024):
    # Products are multiples of 1/64. Every possible partial sum fits float32.
    rng = np.random.default_rng(205)
    codes = rng.integers(0, 16, (n, k), dtype=np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    words = np.bitwise_or.reduce(codes.reshape(n, -1, 8) << shifts, axis=2)
    w = np.ascontiguousarray(codes.T, dtype=np.int32) - 8
    x = rng.integers(-8, 8, (rows, k), dtype=np.int32)
    return x.astype("f") / 8, w.astype("f") / 8, words, (x @ w).astype("f") / 64


def validate(actual, expected):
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
    return record


def compare(nv, backend, rows):
    x, w, words, expected = fixture(rows)
    k, n = w.shape
    scale = np.full((n, k // 64), 0.125, dtype=np.float32)
    bias = np.full_like(scale, -1)
    a, dense = nv.array(x), nv.array(w)
    q = nv.Quantized(nv.array(words), nv.array(scale), nv.array(bias))
    nv.eval(a, dense, *q.arrays)

    def run(route):
        y = nv.quantized_matmul(a, q) if route == "packed" else a @ dense
        nv.eval(y)
        return y

    def export(y):
        if y.device != backend or y.dtype != nv.float32:
            raise ValueError("unexpected backend or dtype")
        return y.numpy()

    return {
        "mnk": [rows, n, k],
        "weight_bytes": {
            "packed": words.nbytes + scale.nbytes + bias.nbytes,
            "dense": w.nbytes,
        },
        **measure(run, export, expected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("backend", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    import nuvec as nv

    with nv.device(args.backend):
        cases = [compare(nv, args.backend, rows) for rows in (1, 16)]
    print(
        json.dumps(
            {
                "nuvec": nv.__version__,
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
