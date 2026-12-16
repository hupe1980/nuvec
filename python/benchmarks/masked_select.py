"""Measure selection plus readback in a fresh process for each device."""

import argparse
import resource
import sys
from statistics import median
from time import perf_counter

import numpy as np

import nuvec as nv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=["cpu", "metal"])
parser.add_argument(
    "--mode",
    choices=["fixed", "exact", "host"],
    default="fixed",
    help="fixed keeps 4096 matches. exact and host return all matches.",
)
parser.add_argument("--length", type=int, default=1 << 20)
parser.add_argument("--threshold", type=float, default=1.5)
args = parser.parse_args()
if args.length < 0:
    parser.error("--length must be nonnegative")
a = np.random.default_rng(42).standard_normal(args.length, dtype=np.float32)
capacity = 4096 if args.mode == "fixed" else None
matches = a[a > args.threshold]
expected = matches
if capacity is not None:
    expected = np.zeros(capacity, dtype=a.dtype)
    expected[: len(matches)] = matches[:capacity]
with nv.device(args.device):
    x = nv.array(a).eval()
    samples = []
    for _ in range(12):
        start = perf_counter()
        mask = x > args.threshold
        if args.mode == "host":
            values = x[mask.numpy()].numpy()
        else:
            values = nv.masked_select(x, mask, size=capacity).numpy()
        samples.append(1000 * (perf_counter() - start))
        np.testing.assert_array_equal(values, expected)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(
    args.device,
    args.mode,
    args.length,
    "inputs",
    len(matches),
    "matches",
    len(expected),
    "outputs",
    "median ms",
    median(samples[2:]),
    "whole process peak RSS bytes",
    peak if sys.platform == "darwin" else peak * 1024,
)
