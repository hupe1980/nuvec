"""Measure a float32 feed-forward block, including result readback."""

import argparse
import json
import resource
import sys
from statistics import median
from time import perf_counter_ns

import numpy as np

import nuvec as nv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=["cpu", "metal", "cuda"])
parser.add_argument("shape", choices=["edge", "aligned"])
parser.add_argument("--mode", choices=["resident", "fresh"], help="time separate phases")
args = parser.parse_args()
rows, width, hidden = (31, 255, 513) if args.shape == "edge" else (256, 512, 1024)
rng = np.random.default_rng(72)
shapes = [(rows, width), (width, hidden), (width, hidden), (hidden, width)]
host = [rng.standard_normal(shape, dtype=np.float32) for shape in shapes]
for weight in host[1:]:
    weight /= np.sqrt(weight.shape[0])


def rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def split() -> None:
    gate, up, down = [nv.array(a).eval() for a in host[1:]]
    resident = nv.array(host[0]).eval() if args.mode == "resident" else None
    samples = []
    for i in range(19):
        start = perf_counter_ns()
        if resident is None:
            x = nv.array(host[0]).eval()
            placed = perf_counter_ns()
        else:
            x = resident
            placed = start
        y = (nv.swiglu(x @ gate, x @ up) @ down).eval()
        done = perf_counter_ns()
        actual = y.numpy()
        end = perf_counter_ns()
        if y.device != args.device:
            raise RuntimeError(f"unexpected device {y.device}")
        del x, y
        if i == 0:
            initial_rss = rss_bytes()
            a, g, u, d = (v.astype(np.float64) for v in host)
            z = a @ g
            expected = ((z / (1 + np.exp(-z))) * (a @ u)) @ d
        error = float(np.max(np.abs(actual - expected)))
        samples.append(
            {
                "index": i,
                "placement_ns": placed - start,
                "execution_ns": done - placed,
                "export_ns": end - done,
                "total_ns": end - start,
                "max_abs_error": error if np.isfinite(error) else None,
                "correct": bool(np.allclose(actual, expected, rtol=1e-4, atol=1e-4)),
            }
        )
        del actual
    passed = all(row["correct"] for row in samples)
    print(
        json.dumps(
            {
                "version": 1,
                "device": args.device,
                "shape": [rows, width, hidden],
                "precision": "f32",
                "seed": 72,
                "mode": args.mode,
                "cold": samples[0],
                "warmups": samples[1:4],
                "samples": samples[4:],
                "rss_before_reference_bytes": initial_rss,
                "peak_rss_bytes": rss_bytes(),
                "passed": passed,
            },
            allow_nan=False,
        )
    )
    if not passed:
        raise SystemExit(1)


with nv.device(args.device):
    if args.mode:
        split()
        raise SystemExit(0)
    x, gate, up, down = [nv.array(a).eval() for a in host]

    def project() -> np.ndarray:
        y = nv.swiglu(x @ gate, x @ up) @ down
        if y.device != args.device:
            raise RuntimeError(f"unexpected device {y.device}")
        return y.numpy()

    for _ in range(3):
        project()
    samples = []
    for _ in range(15):
        start = perf_counter_ns()
        actual = project()
        samples.append((perf_counter_ns() - start) / 1e6)

peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
a, g, u, d = (v.astype(np.float64) for v in host)
z = a @ g
expected = ((z / (1 + np.exp(-z))) * (a @ u)) @ d
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
print(
    json.dumps(
        {
            "device": args.device,
            "shape": [rows, width, hidden],
            "median_ms": median(samples),
            "rows_per_second": 1000 * rows / median(samples),
            "samples_ms": samples,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "max_abs_error": float(np.max(np.abs(actual - expected))),
        },
        allow_nan=False,
    )
)
