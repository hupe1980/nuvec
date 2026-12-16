"""Measure completed calls on one installed wheel. Use a fresh process per configuration."""

import argparse
import json
import resource
import sys
from statistics import median
from time import perf_counter_ns

import nuvec as nv
from nuvec import _native


def measure(device, shapes, capacity):
    xs = [nv.ones((i, 16)) for i in range(1, shapes + 1)]
    opts = {} if capacity is None else {"cache_capacity": capacity}
    f = nv.compile(lambda x: x * x + x, **opts)
    nv.eval(*xs)
    start = perf_counter_ns()
    f(xs[0]).eval()
    first = perf_counter_ns() - start
    for x in xs[1:]:
        f(x).eval()
    before = f.cache_info() if hasattr(f, "cache_info") else None
    stats = getattr(_native, "metal_allocator", None) if device == "metal" else None
    initial = stats()[0] if stats else None
    samples = []
    for x in xs * (100 if shapes == 1 else 4):
        start = perf_counter_ns()
        y = f(x)
        y.eval()
        samples.append(perf_counter_ns() - start)
    after = f.cache_info() if before else None
    allocations, peak = stats() if stats else (None, None)
    for x in xs:
        y = f(x)
        if y.shape != x.shape or not (y.numpy() == 2).all():
            raise ValueError(f"incorrect result at shape {x.shape}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "device": device,
        "shapes": shapes,
        "capacity": capacity,
        "cold_ns": first,
        "warm_calls": len(samples),
        "median_ns": median(samples),
        "hits": after.hits - before.hits if before else None,
        "misses": after.misses - before.misses if before else None,
        "metal_allocations": allocations - initial if stats else None,
        "metal_peak_bytes": peak,
        "rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--shapes", choices=(1, 64, 65), type=int, default=65)
    parser.add_argument("--capacity", type=int)
    args = parser.parse_args()
    with nv.device(args.device):
        print(json.dumps(measure(args.device, args.shapes, args.capacity)))
