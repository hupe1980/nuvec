"""Measure compact Q/K storage on the three wide attention-gradient products."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/fixtures/qualification/attention_products"
STEEL = ROOT / "crates/nuvec-kernels/src/metal/steel_gemm.h"
EXPERIMENTS = ROOT / "site/static/experiments"
HISTORY = EXPERIMENTS / "attention-release-kernel-profile-m4-pro.json"
SOURCES = (FIXTURES / "worker.swift", FIXTURES / "products.metal", STEEL, HISTORY)
OPS = ("score", "dq", "dk")
VARIANTS = ("wide", "compact")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positions(cols):
    return (
        (0, 0, 0),
        (1, 1, 3),
        (2, 1023, cols - 1),
        (31, 513, 15),
        (32, 63, 31),
        (47, 127, 17),
        (62, 3, 5),
        (63, 1023, cols - 1),
    )


def reference(op, h, row, col):
    def q(i, j):
        return 32 + (3 * h + 5 * i + 7 * j) % 17

    def k(i, j):
        return 35 + (5 * (h // 2) + 7 * i + 3 * j) % 13

    def ds(i, j):
        return math.ldexp(float((7 * h + 3 * i + 5 * j) % 17 - 8), -31)

    if op == "score":
        return math.fsum(q(row, ix) * k(col, ix) for ix in range(64))
    if op == "dq":
        return math.fsum(ds(row, ix) * k(ix, col) for ix in range(1024))
    return math.fsum(ds(ix, row) * q(ix, col) for ix in range(1024))


def analyze(raw):
    require(set(raw["checks"]) == set(OPS) and raw["gpu"] == "Apple M4 Pro", "different device or products")
    for op in OPS:
        cols = 1024 if op == "score" else 64
        checks = raw["checks"][op]
        require(checks["equal_elements"] == 64 * 1024 * cols, "storage variants differ")
        require([p["at"] for p in checks["probes"]] == list(map(list, positions(cols))), "wrong FP64 probes")
        for p in checks["probes"]:
            expected = reference(op, *p["at"])
            require(p["values"] == [expected, expected], "independent FP64 result differs")
    expected = [
        (i + 1, OPS[(i + j) % 3], VARIANTS[(i + v) % 2]) for i in range(6) for j in range(3) for v in range(2)
    ]
    rows = raw["trials"]
    require([(r["round"], r["op"], r["variant"]) for r in rows] == expected, "missing or reordered trial")
    require(
        all(type(r["us"]) in (int, float) and math.isfinite(r["us"]) and r["us"] > 0 for r in rows),
        "invalid GPU interval",
    )
    (profile,) = (
        r
        for r in json.loads(HISTORY.read_bytes())["cases"]
        if r["engine"] == "candidate" and r["dtype"] == "float16"
    )
    total = profile["total_gpu_us"]
    result = {}
    for op, layout in zip(OPS, ("nt", "nn", "tn"), strict=True):
        (kernel,) = (
            k for k in profile["kernels"] if k["kernel_grid"].startswith(f"nuvec_gemm_{layout}_float32_")
        )
        require(kernel["dispatches"] == 20, "different historical tile count")
        samples = [[r["us"] for r in rows if r["op"] == op and r["variant"] == v] for v in VARIANTS]
        gains = [1 - compact / wide for wide, compact in zip(*samples, strict=True)]
        gain = statistics.median(gains)
        wins = sum(r > 0 for r in gains)
        projected = gain * kernel["gpu_us"] / total
        result[op] = {
            "wide_median_us": statistics.median(samples[0]),
            "compact_median_us": statistics.median(samples[1]),
            "median_paired_saving": gain,
            "compact_wins": wins,
            "projected_step_saving": projected,
            "meets_followup_gate": projected >= 0.03 and wins >= 5,
        }
    # FP16 Q and K are contiguous in the archived benchmark. The Q-sized
    # vector cast row also includes another operation, so crediting it all
    # gives an optimistic bound on removing the two conversions.
    cast_keys = {f"nuvec_cast_float16_float32_cn [{grid}, 1, 1]" for grid in (2097152, 1048576)}
    casts = [k for k in profile["kernels"] if k["kernel_grid"] in cast_keys]
    require(len(casts) == 2, "missing contiguous cast rows")
    cast_bound = sum(k["gpu_us"] for k in casts) / total
    combined = sum(v["projected_step_saving"] for v in result.values())
    return {
        "products": result,
        "combined_product_projection": combined,
        "historical_cast_upper_bound": cast_bound,
        "combined_meets_gate": combined >= 0.03,
    }


def check(report):
    require(report["schema"] == "nuvec-attention-products-v1", "unknown report schema")
    require(
        report["sources"] == {p.name: digest(p) for p in SOURCES},
        "different fixture, Steel kernel or profile",
    )
    for key in ("worker_sha256", "metallib_sha256"):
        h = report[key]
        require(
            isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h),
            "invalid artifact identity",
        )
    summary = analyze(report["raw"])
    require(report["summary"] == summary, "published decision differs")
    return summary


def make_report(work, raw):
    return {
        "schema": "nuvec-attention-products-v1",
        "sources": {p.name: digest(p) for p in SOURCES},
        "worker_sha256": digest(work / "worker"),
        "metallib_sha256": digest(work / "products.metallib"),
        "host": {
            "macos": platform.mac_ver()[0],
            "swift": subprocess.check_output(["swiftc", "--version"], text=True).strip(),
            "sdk": subprocess.check_output(
                ["xcrun", "--sdk", "macosx", "--show-sdk-version"], text=True
            ).strip(),
        },
        "raw": raw,
        "summary": analyze(raw),
    }


def collect(path):
    from heldout_adapter import write_once

    require(not path.exists(), "choose a fresh output path")
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        air = work / "products.air"
        lib = work / "products.metallib"
        subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-I",
                STEEL.parent,
                "-c",
                FIXTURES / "products.metal",
                "-o",
                air,
            ],
            check=True,
        )
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", air, "-o", lib], check=True)
        subprocess.run(["swiftc", "-O", FIXTURES / "worker.swift", "-o", work / "worker"], check=True)
        raw = json.loads(subprocess.check_output([work / "worker", lib]))
        report = make_report(work, raw)
        check(report)
        write_once(path, report)
        return report["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "collect"])
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "check":
            with args.report.open("rb") as stream:
                raw = stream.read(131073)
            require(len(raw) <= 131072, "report exceeds 128 KiB")
            summary = check(json.loads(raw))
        else:
            summary = collect(args.report)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"attention-products: {error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
