"""Measure f32 projections in fresh processes. Run from the repository root."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


def verify(actual, expected):
    if len(actual) != len(expected) or not all(
        math.isclose(x, y, rel_tol=0, abs_tol=0.001) for x, y in zip(actual, expected)
    ):
        raise ValueError("projection disagrees with the f64 reference")


def mlx(size, mode):
    import mlx.core as mx
    import numpy as np

    if mx.default_device() != mx.gpu:
        raise RuntimeError("MLX GPU required")
    m, k, n = (4096, 1024, 256) if size == "large" else (257, 129, 65)

    def data(shape, salt):
        i = np.arange(np.prod(shape), dtype=np.int32)
        return (((i * 37 + salt) % 257 - 128).astype(np.float32) / 128).reshape(shape)

    source = data((m, k), 1), data((k, n), 7), data((n,), 13)
    x, w, bias = source
    fixed = mode != "inclusive"
    if fixed:
        weights = mx.array(w), mx.array(bias)
        mx.eval(*weights)
    if mode == "resident":
        placed = mx.array(x)
        mx.eval(placed)
    if mode != "resident":
        # Reassociate the row sum to avoid another full matrix product.
        dot = x @ w.sum(axis=1, dtype=np.float64)
        offset = bias.sum(dtype=np.float64)
        expected = (dot + offset, offset - dot)
    mx.synchronize()
    samples = []
    for i in range(36):
        start = time.perf_counter()
        a = placed if mode == "resident" else mx.array(x)
        b, c = weights if fixed else (mx.array(w), mx.array(bias))
        y = mx.sum(a @ b + c, axis=1)
        mx.eval(y)
        mx.synchronize()
        if mode != "resident":
            result = np.array(y)
        samples.append((time.perf_counter() - start) * 1000)
        if mode != "resident":
            verify(result, expected[i % 2])
            np.negative(x, out=x)
            del result
        del a, b, c, y
    print(json.dumps({"ms": samples, "peak_bytes": mx.get_peak_memory()}))


BINARY = Path("target/release/examples/cuda_projection")
PHASES = ("placement", "execution", "readback")


def warm_stats(values):
    samples = sorted(values[6:])
    return {"median": statistics.median(samples), "p95": samples[28]}


def timing_summary(values, unit):
    if (
        not isinstance(values, list)
        or len(values) != 36
        or not all(type(x) in (float, int) and 0 < x < math.inf for x in values)
    ):
        raise ValueError(
            "expected first call, five warmups and 30 positive finite timings"
        )
    return {
        f"first_{unit}": values[0],
        **{f"{name}_{unit}": v for name, v in warm_stats(values).items()},
    }


def summarize(record, *, phases=False):
    keys = {"ms", "peak_bytes"}
    if phases:
        keys.add("phases_ms")
    if not isinstance(record, dict) or set(record) != keys:
        raise ValueError("unexpected benchmark worker fields")
    peak = record["peak_bytes"]
    if peak is not None and (type(peak) is not int or peak < 0):
        raise ValueError("invalid allocation peak")
    ms = record["ms"]
    summary = timing_summary(ms, "ms")
    if phases:
        rows = record["phases_ms"]
        if not isinstance(rows, list) or len(rows) != len(ms):
            raise ValueError("expected one phase breakdown per sample")
        for total, row in zip(ms, rows):
            if (
                not isinstance(row, list)
                or len(row) != len(PHASES)
                or not all(type(v) in (float, int) and 0 <= v < math.inf for v in row)
                or not math.isclose(sum(row), total, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("invalid or inconsistent phase durations")
        summary["phase_medians_ms"] = {
            name: statistics.median(values)
            for name, values in zip(PHASES, zip(*rows[6:]))
        }
    return summary


def worker(cmd):
    # The largest valid record is under 5 KiB. Stop excess output before wait4.
    limit = 64 * 1024
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        output = proc.stdout.read(limit + 1)
        if len(output) > limit:
            proc.kill()
            raise ValueError("worker output exceeds 64 KiB")
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    return output, usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def run(engine, size, mode, binary=BINARY, *, phases=False, **metadata):
    if engine == "mlx":
        cmd = [sys.executable, __file__, "--mlx-worker", size, mode]
    else:
        cmd = [binary, size, engine, mode]
        if phases:
            cmd.append("--phases")
    output, rss = worker(cmd)
    record = json.loads(output)
    summary = summarize(record, phases=phases)
    if (engine == "cpu") != (record["peak_bytes"] is None):
        raise ValueError("unexpected memory accounting for engine")
    print(
        json.dumps(
            dict(
                engine=engine,
                size=size,
                mode=mode,
                **metadata,
                rss_bytes=rss,
                **summary,
                **record,
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    return summary


def fingerprint(path):
    # Avoid inflating the parent RSS before spawning a measured process.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnose(engine, binary=BINARY):
    digest = fingerprint(binary)
    results = {"inclusive": [], "streaming": []}
    for pair in range(4):
        for mode in reversed(results) if pair % 2 else results:
            results[mode].append(
                run(
                    engine, "large", mode, binary, phases=True, pair=pair, sha256=digest
                )
            )
    if digest != fingerprint(binary):
        raise ValueError("executable changed during diagnostics, discard this run")
    print("Warm process medians in ms (min / median / max)", file=sys.stderr)
    for mode, records in results.items():
        for name in ("total", *PHASES):
            values = [
                r["median_ms"] if name == "total" else r["phase_medians_ms"][name]
                for r in records
            ]
            flag = (
                "  spread >=2x"
                if max(values) > 0 and max(values) >= 2 * min(values)
                else ""
            )
            print(
                f"{mode:10} {name:10} {min(values):.4f} / {statistics.median(values):.4f} / {max(values):.4f}{flag}",
                file=sys.stderr,
            )


def compare(baseline, candidate=BINARY, *, modes=("inclusive", "resident")):
    paths = (baseline.resolve(), candidate.resolve())
    hashes = [fingerprint(path) for path in paths]
    if hashes[0] == hashes[1]:
        raise ValueError("comparison requires distinct binaries")
    for size in ("large", "small"):
        for mode in modes:
            for pair, order in enumerate(((0, 1), (1, 0))):
                for i in order:
                    run(
                        "cuda",
                        size,
                        mode,
                        paths[i],
                        pair=pair,
                        variant=("before", "after")[i],
                        sha256=hashes[i],
                    )


GATED = {"edge": [31, 255, 513], "aligned": [256, 512, 1024]}
GATED_PHASES = ("placement_ns", "execution_ns", "export_ns")


def gated_order():
    for shape in GATED:
        for pair in range(4):
            for position in range(2):
                yield (
                    shape,
                    pair,
                    position,
                    ("resident", "fresh")[(pair + position) % 2],
                )


def wheel_digest(origin):
    archive = json.loads(origin or "{}").get("archive_info", {})
    digest = archive.get("hashes", {}).get("sha256")
    legacy = archive.get("hash", "")
    if digest is None and legacy.startswith("sha256="):
        digest = legacy.removeprefix("sha256=")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(
            "missing installed wheel SHA-256. Upgrade pip and reinstall the local "
            "wheel with python -m pip install --no-deps --force-reinstall WHEEL"
        )
    return digest


def collect_gated(device, revision):
    import platform
    from importlib.metadata import distribution

    digest = wheel_digest(distribution("nuvec").read_text("direct_url.json"))
    model = platform.machine()
    driver = None
    if device == "cuda":
        info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        model, driver = info.strip().split(", ")
    elif sys.platform == "darwin":
        model = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    for shape, pair, position, mode in gated_order():
        p = subprocess.run(
            [
                sys.executable,
                "python/benchmarks/gated_projection.py",
                device,
                shape,
                "--mode",
                mode,
            ],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
            check=False,
        )
        row = (
            json.loads(p.stdout)
            if p.stdout.strip()
            else {"passed": False, "exit": p.returncode}
        )
        row.update(
            revision=revision,
            wheel_sha256=digest,
            system=platform.platform(),
            python=platform.python_version(),
            hardware=model,
            driver=driver,
            pair=pair,
            position=position,
            fixture=shape,
            mode=mode,
            device=device,
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        p.check_returncode()


def check_gated(row, expected, digest):
    name, pair, position, mode = expected
    if (row["version"], row["fixture"], row["pair"], row["position"], row["mode"]) != (
        1,
        name,
        pair,
        position,
        mode,
    ):
        raise ValueError("unexpected record or order")
    if (
        any(
            type(row[k]) is not int
            for k in (
                "pair",
                "position",
                "version",
                "peak_rss_bytes",
                "rss_before_reference_bytes",
            )
        )
        or not 0 < row["rss_before_reference_bytes"] <= row["peak_rss_bytes"]
    ):
        raise ValueError("invalid gated metadata")
    if row["device"] not in ("cpu", "metal", "cuda") or any(
        not isinstance(row[k], str) or not row[k].strip()
        for k in ("revision", "system", "hardware", "python")
    ):
        raise ValueError("missing gated identity")
    if row["device"] == "cuda" and not (
        isinstance(row["driver"], str) and row["driver"]
    ):
        raise ValueError("missing driver")
    if row["shape"] != GATED[name] or row["precision"] != "f32" or row["seed"] != 72:
        raise ValueError("invalid gated fixture")
    if row["wheel_sha256"] != digest or row["passed"] is not True:
        raise ValueError("wrong wheel or failed worker")
    if len(row["samples"]) != 15 or len(row["warmups"]) != 3:
        raise ValueError("incomplete sample set")
    for i, s in enumerate([row["cold"], *row["warmups"], *row["samples"]]):
        parts = [s[k] for k in GATED_PHASES]
        total = s["total_ns"]
        if (
            type(s["index"]) is not int
            or s["index"] != i
            or any(type(t) != int or t < 0 for t in [*parts, total])
            or not total
            or sum(parts) != total
            or (mode == "resident") != (parts[0] == 0)
        ):
            raise ValueError("invalid phases or sample order")
        e = s["max_abs_error"]
        if (
            s["correct"] is not True
            or type(e) not in (float, int)
            or not math.isfinite(e)
            or e < 0
        ):
            raise ValueError("invalid numerical result")


def replay_gated(path, digest):
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("expected trusted wheel SHA-256")
    cells = {}
    identity = None
    with path.open("rb") as f:
        for expected in gated_order():
            line = f.readline(1048577)
            if not line or len(line) > 1048576:
                raise ValueError("missing or oversized record")
            row = json.loads(line)
            check_gated(row, expected, digest)
            key = tuple(
                row[k]
                for k in (
                    "revision",
                    "system",
                    "python",
                    "hardware",
                    "driver",
                    "device",
                )
            )
            if identity is not None and key != identity:
                raise ValueError("inconsistent configuration")
            identity = key
            cells.setdefault((row["fixture"], row["mode"]), []).append(row)
        if f.read(1):
            raise ValueError("extra records")
    for (name, mode), group in cells.items():
        medians = [
            statistics.median(s["total_ns"] for s in r["samples"]) for r in group
        ]
        dominant = [
            k
            for k in GATED_PHASES
            if all(
                statistics.median(s[k] / s["total_ns"] for s in r["samples"]) > 0.5
                for r in group
            )
        ]
        warm = statistics.median(medians)
        yield {
            "fixture": name,
            "mode": mode,
            "median_ns": warm,
            "phase_median_ns": {
                phase.removesuffix("_ns"): statistics.median(
                    statistics.median(s[phase] for s in row["samples"]) for row in group
                )
                for phase in GATED_PHASES
            },
            "range_ns": [min(medians), max(medians)],
            "cold_ns": [r["cold"]["total_ns"] for r in group],
            "rows_per_second": GATED[name][0] * 1e9 / warm,
            "peak_rss_bytes": max(r["peak_rss_bytes"] for r in group),
            "dominant": dominant[0].removesuffix("_ns") if dominant else "inconclusive",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("resident", "streaming", "inclusive"),
        help="measure one boundary (paired runs default to inclusive and resident)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--baseline",
        type=Path,
        help="alternate this saved CUDA executable with the current build",
    )
    group.add_argument(
        "--diagnose",
        choices=("cpu", "cuda"),
        help="time placement, execution and readback in four alternating large request pairs",
    )
    group.add_argument("--mlx-worker", nargs=2, help=argparse.SUPPRESS)
    group.add_argument(
        "--gated",
        choices=("cpu", "metal", "cuda"),
        help="collect four alternating pairs for each gated shape",
    )
    group.add_argument(
        "--verify-gated", type=Path, help="verify a complete gated JSONL run offline"
    )
    parser.add_argument("--revision", help="source identity for --gated")
    parser.add_argument("--sha256", help="trusted wheel digest for --verify-gated")
    args = parser.parse_args()
    if args.gated or args.verify_gated:
        if (
            args.mode
            or bool(args.revision) != bool(args.gated)
            or bool(args.sha256) != bool(args.verify_gated)
        ):
            parser.error(
                "use --gated DEVICE --revision ID or --verify-gated PATH --sha256 HASH"
            )
        try:
            if args.gated:
                collect_gated(args.gated, args.revision)
            else:
                print(
                    json.dumps(
                        list(replay_gated(args.verify_gated, args.sha256)),
                        allow_nan=False,
                    )
                )
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            OverflowError,
            RecursionError,
        ) as err:
            parser.error(str(err))
        sys.exit(0)
    if args.diagnose and args.mode:
        parser.error("--diagnose compares both host modes, omit --mode")
    if sys.platform != "linux" and not (
        sys.platform == "darwin" and args.diagnose == "cpu"
    ):
        parser.error("requires Linux with CUDA or --diagnose cpu on macOS")
    if not args.mlx_worker and not BINARY.is_file():
        feature = "" if args.diagnose == "cpu" else " --features cuda"
        parser.error(
            f"build the example first: cargo build --release --locked -p nuvec-core{feature} --example cuda_projection"
        )
    os.environ.update(MLX_ENABLE_TF32="0")
    if args.mlx_worker:
        mlx(*args.mlx_worker)
    elif args.diagnose:
        diagnose(args.diagnose)
    elif args.baseline:
        compare(
            args.baseline,
            modes=(args.mode,) if args.mode else ("inclusive", "resident"),
        )
    else:
        modes = (args.mode,) if args.mode else ("resident", "streaming", "inclusive")
        for shape in ("small", "large"):
            for boundary in modes:
                for backend in ("cuda", "cpu", "mlx"):
                    run(backend, shape, boundary)
