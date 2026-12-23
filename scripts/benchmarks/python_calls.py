"""Per-call Python overhead: nuvec vs mlx.core on the same machine.

Every case builds a lazy result (no evaluation), so the time is the binding's cost:
argument conversion, the operation's graph node and the result object. Cases run
interleaved (one batch of each in turn per round) and the median per-call time is printed
in microseconds with the nuvec/MLX ratio.

Usage: install the nuvec wheel and `mlx==0.33.0` into one environment, then run
`python scripts/benchmarks/python_calls.py [--rounds N]`.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections.abc import Callable
from types import ModuleType


def cases(m: ModuleType) -> dict[str, Callable[[], object]]:
    a = m.array([1.0, 2.0, 3.0, 4.0])
    b = m.array([4.0, 3.0, 2.0, 1.0])
    x = m.ones((8, 8))
    i = m.array([0, 2])
    m.eval(a, b, x, i)
    return {
        "array([1.,2,3,4])": lambda: m.array([1.0, 2, 3, 4]),
        "array(1.5)": lambda: m.array(1.5),
        "zeros((8,8))": lambda: m.zeros((8, 8)),
        "arange(10)": lambda: m.arange(10),
        "a + b": lambda: a + b,
        "a + 1.0": lambda: a + 1.0,
        "2 * a": lambda: 2 * a,
        "a < b": lambda: a < b,
        "add(a, b)": lambda: m.add(a, b),
        "exp(a)": lambda: m.exp(a),
        "a @ x[:4,:4]": lambda: x[:4, :4] @ x[:4, :4],
        "a.sum()": lambda: a.sum(),
        "sum(x, axis=0)": lambda: m.sum(x, axis=0),
        "a[1:3]": lambda: a[1:3],
        "x[1]": lambda: x[1],
        "x[:, None]": lambda: x[:, None],
        "a[i]": lambda: a[i],
        "x.reshape(4,16)": lambda: x.reshape(4, 16),
        "x.T": lambda: x.T,
        "a.astype(float16)": lambda: a.astype(m.float16),
        "a.shape": lambda: a.shape,
        "a.dtype": lambda: a.dtype,
        "a.size": lambda: a.size,
        "where(a<b,a,b)": lambda: m.where(a < b, a, b),
    }


def batch_time(fn: Callable[[], object], n: int) -> float:
    start = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - start) / n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--batch", type=int, default=200)
    args = parser.parse_args()

    import mlx.core as mx

    import nuvec as nv

    ours, theirs = cases(nv), cases(mx)
    for f in [*ours.values(), *theirs.values()]:
        for _ in range(500):
            f()
    samples: dict[str, tuple[list[float], list[float]]] = {k: ([], []) for k in ours}
    for _ in range(args.rounds):
        for name in ours:
            samples[name][0].append(batch_time(ours[name], args.batch))
            samples[name][1].append(batch_time(theirs[name], args.batch))

    print(f"{'call':22} {'nuvec µs':>9} {'MLX µs':>9} {'ratio':>6}")
    ratios = []
    for name, (n, m) in samples.items():
        a, b = statistics.median(n) / 1000, statistics.median(m) / 1000
        ratios.append(a / b)
        print(f"{name:22} {a:9.3f} {b:9.3f} {a / b:6.2f}")
    geo = statistics.geometric_mean(ratios)
    print(f"{'geometric mean':22} {'':9} {'':9} {geo:6.2f}")
    print(f"slower than MLX: {sum(r > 1.0 for r in ratios)} of {len(ratios)} calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
