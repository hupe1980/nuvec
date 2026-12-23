"""Run from the repository root with an installed nuvec wheel."""

import argparse
import resource
import sys
from statistics import median
from time import perf_counter

import numpy as np

import nuvec as nv
from nuvec._device import _use

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", nargs="?", choices=("full", "duplicate", "constant", "weighted"))
selected = parser.parse_args().case
m, n = 34888, 285
i = np.arange(m)
h = i // 4 % 24
day = i // 96
month = np.searchsorted([31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334], day, side="right")
y = 20.0 + np.sin(0.07 * i)
with _use("cpu"):
    for case, rank, rss in [
        ("full", 285, 17431.0560162),
        ("duplicate", 284, 17431.26602392),
        ("constant", 180, 17436.37530243),
        ("weighted", 285, 2 * 17431.0560162),
    ]:
        if selected and selected != case:
            continue
        weights = nv.asarray(np.full(m, 2.0), nv.float64) if case == "weighted" else None
        a = np.zeros((m, n))
        a[i, 7 * h + (day + 2) % 7] = 1.0
        t = (
            np.full(m, 0.4)
            if case == "constant"
            else (8 * np.sin(0.117 * i) + np.cos(0.031 * i)) / 10
        )
        k = i[month > 0]
        for j in range(3):
            a[i, 168 + h * 3 + j] = t ** (j + 1)
        for j in range(4):
            a[k, 240 + (month[k] - 1) * 4 + j] = t[k] ** j
        a[:, 284] = a[:, 0] if case == "duplicate" else i / m
        start = perf_counter()
        x, b = nv.asarray(a, nv.float64), nv.asarray(y, nv.float64)
        print(case, "rank", rank, "input conversion ms", 1e3 * (perf_counter() - start))
        del a
        times = []
        for _ in range(6):
            start = perf_counter()
            fit = nv.linalg.lstsq(x, b, sample_weight=weights)
            assert abs(fit.residuals.item() - rss) < 1e-6 and fit.rank == rank
            assert np.isfinite(np.asarray(fit.coefficients)).all()
            times.append(1e3 * (perf_counter() - start))
        print("solve ms", times[1:], "median", median(times[1:]))
        del x, b

peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print("whole process peak RSS bytes", peak if sys.platform == "darwin" else peak * 1024)
