"""Measure completed calls on one installed wheel. Use a fresh process per configuration."""

import argparse
import json
import resource
import sys
from statistics import median
from time import perf_counter_ns

import numpy as np

import nuvec as nv
from nuvec import _native
from nuvec._device import _use


def measure(device, shapes, shapeless):
    xs = [nv.ones((i, 16)) for i in range(1, shapes + 1)]
    f = nv.compile(lambda x: x * x + x, shapeless=shapeless)
    nv.eval(*xs)
    start = perf_counter_ns()
    nv.eval(f(xs[0]))
    first = perf_counter_ns() - start
    for x in xs[1:]:
        nv.eval(f(x))
    stats = _native._metal_allocator if device == "metal" else None
    initial = stats()[0] if stats else None
    samples = []
    for x in xs * (100 if shapes == 1 else 4):
        start = perf_counter_ns()
        y = f(x)
        nv.eval(y)
        samples.append(perf_counter_ns() - start)
    allocations, peak = stats() if stats else (None, None)
    for x in xs:
        y = f(x)
        if y.shape != x.shape or not (np.asarray(y) == 2).all():
            raise ValueError(f"incorrect result at shape {x.shape}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "device": device,
        "shapes": shapes,
        "shapeless": shapeless,
        "cold_ns": first,
        "warm_calls": len(samples),
        "median_ns": median(samples),
        "metal_allocations": allocations - initial if stats else None,
        "metal_peak_bytes": peak,
        "rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--shapes", choices=(1, 64, 65), type=int, default=65)
    parser.add_argument("--shapeless", action="store_true")
    args = parser.parse_args()
    with _use(args.device):
        print(json.dumps(measure(args.device, args.shapes, args.shapeless)))
