"""Compare CUDA requests under closed-loop load or scheduled arrivals."""

import argparse
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns, sleep

import numpy as np

import nuvec as nv
from nuvec._device import _use

SAMPLES = 200


def model(count):
    rng = np.random.default_rng(42)

    def inputs(*shape: int) -> np.ndarray:
        return rng.integers(-2, 3, size=shape).astype(np.float32) / 16

    x = inputs(count, 512)
    w, b, v, c = inputs(512, 1024), inputs(1024), inputs(1024, 256), inputs(256)
    expected = np.maximum(x @ w + b, 0) @ v + c
    weights = [nv.array(a) for a in (w, b, v, c)]
    return x, weights, expected


def check_device(before):
    after = nv.cuda_stats()
    if before is None or after is None or after.active_bytes != before.active_bytes:
        raise RuntimeError(f"Device storage changed across requests: {before} -> {after}")
    if after.kernel_launches <= before.kernel_launches:
        raise RuntimeError("No CUDA launches recorded")


def measure(callers: int, rows: int) -> dict[str, int | float]:
    x, weights, expected = model(4)
    start = Barrier(callers, timeout=30)

    def worker(index: int):
        with _use("cuda"):
            a = nv.array(x[index : index + rows])
            first, bias, second, offset = weights
            outputs = np.empty((SAMPLES, rows, 256), np.float32)
            times = []

            def request(out: np.ndarray) -> None:
                out[...] = nv.maximum(a @ first + bias, 0) @ second + offset

            try:
                for _ in range(10):
                    request(outputs[0])
                start.wait()
            except BaseException:
                start.abort()
                raise
            begin = perf_counter_ns()
            for dst in outputs:
                tick = perf_counter_ns()
                request(dst)
                times.append(perf_counter_ns() - tick)
            return begin, perf_counter_ns(), times, outputs

    before = nv.cuda_stats()
    if before is None:
        raise RuntimeError("Run with a CUDA wheel on an NVIDIA GPU")
    with ThreadPoolExecutor(callers) as pool:
        results = list(pool.map(worker, range(callers)))
    check_device(before)
    for i, (_, _, _, actual) in enumerate(results):
        np.testing.assert_array_equal(actual, np.broadcast_to(expected[i : i + rows], actual.shape))
    elapsed = max(r[1] for r in results) - min(r[0] for r in results)
    p50, p95 = np.percentile([r[2] for r in results], [50, 95])
    return {
        "callers": callers,
        "rows": rows,
        "requests": callers * SAMPLES,
        "p50_us": round(float(p50) / 1000, 2),
        "p95_us": round(float(p95) / 1000, 2),
        "rows_per_second": round(callers * SAMPLES * rows * 1e9 / elapsed),
    }


def intervals(filename):
    path = Path(filename)
    try:
        if not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            data = stream.read(65537)
    except (OSError, ValueError):
        raise argparse.ArgumentTypeError("expected a readable local file") from None
    if len(data) > 65536:
        raise argparse.ArgumentTypeError("interval file exceeds 64 KiB")
    lines = data.replace(b"\r\n", b"\n").removesuffix(b"\n").split(b"\n")
    if len(lines) > 4096:
        raise argparse.ArgumentTypeError("expected at most 4096 intervals")
    arrivals = []
    elapsed = 0
    for index, line in enumerate(lines, 1):
        digits = line.lstrip(b"0")
        if not line.isdigit() or len(digits) > 8:
            raise argparse.ArgumentTypeError(f"invalid microsecond gap on line {index}")
        elapsed += int(digits or b"0")
        if index == 1 and elapsed:
            raise argparse.ArgumentTypeError("first gap must be zero")
        if elapsed > 10_000_000:
            raise argparse.ArgumentTypeError("schedule exceeds 10 seconds")
        arrivals.append(elapsed * 1000)
    return arrivals


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    load = parser.add_mutually_exclusive_group()
    load.add_argument(
        "--intervals-us",
        metavar="FILE",
        type=intervals,
        dest="arrivals",
        help="one gap in microseconds per line, starting with zero",
    )
    load.add_argument("--rate", type=int, help="scheduled requests/s (100 to 1000000)")
    parser.add_argument(
        "--input-mode",
        choices=("resident", "host"),
        default="resident",
        help="reuse GPU inputs (default) or time host normalization and upload",
    )
    parser.add_argument("--deadline-us", type=int, help="per-request budget (default 500 µs)")
    args = parser.parse_args(argv)
    if args.rate is None and args.arrivals is None:
        if args.deadline_us is not None or args.input_mode == "host":
            parser.error("--deadline-us and host preparation require --rate or --intervals-us")
    elif args.rate is not None and not 100 <= args.rate <= 1_000_000:
        parser.error("--rate must be between 100 and 1000000")
    if args.deadline_us is None:
        args.deadline_us = 500
    elif not 1 <= args.deadline_us <= 1_000_000:
        parser.error("--deadline-us must be between 1 and 1000000")
    if args.rate is not None:
        args.arrivals = schedule(args.rate)
    return args


def schedule(rate):
    rng = np.random.default_rng(42)
    return np.cumsum(rng.exponential(1e9 / rate, 1000)).astype(np.int64).tolist()


def replay(arrivals, cap, deadline_us, serve, clock=perf_counter_ns, pause=sleep):
    # Read the clock once per dispatch. Late wakes count against each row's budget.
    batches = []
    wakes = []
    first = 0
    origin = clock()
    while first < len(arrivals):
        start = clock() - origin
        if start < arrivals[first]:
            while start < arrivals[first]:
                pause((arrivals[first] - start) / 1e9)
                start = clock() - origin
            wakes.append(start - arrivals[first])
        end = bisect_right(arrivals, start, first, min(first + cap, len(arrivals)))
        prepared = serve(first, end)
        batches.append((first, end, start, clock() - origin, prepared or 0))
        first = end

    wait = np.empty(len(arrivals), np.int64)
    service = np.empty_like(wait)
    preparation = np.empty_like(wait)
    for first, end, start, finish, prepared in batches:
        wait[first:end] = np.subtract(start, arrivals[first:end])
        preparation[first:end] = prepared
        service[first:end] = finish - start - prepared
    total = wait + preparation + service
    result = {
        "cap": cap,
        "requests": len(arrivals),
        "batches": len(batches),
        "wakes": len(wakes),
        "wake_p95_us": round(float(np.percentile(wakes, 95)) / 1000, 2) if wakes else None,
        "deadline_us": deadline_us,
        "misses": int(np.count_nonzero(total > deadline_us * 1000)),
    }
    for prefix, samples in (
        ("", total),
        ("wait_", wait),
        ("preparation_", preparation),
        ("service_", service),
    ):
        for p, ns in zip((50, 95), np.percentile(samples, [50, 95]), strict=True):
            result[f"{prefix}p{p}_us"] = round(float(ns) / 1000, 2)
    return result


def compare(arrivals, deadline_us, input_mode, rate=None, caps=(1, 4, 4, 1)):
    x, weights, expected = model(len(arrivals))
    host = input_mode == "host"
    inputs = np.zeros((4, 512), np.int8) if host else nv.array(np.zeros((4, 512), np.float32))
    outputs = np.empty((4, 256), np.float32)
    first, bias, second, offset = weights

    def serve(i, end):
        prepared = 0
        if host:
            start = perf_counter_ns()
            values = np.divide(inputs[i:end], 16, dtype=np.float32)
            prepared = perf_counter_ns() - start
            batch = nv.array(values)
        else:
            batch = inputs[i:end]
        outputs[i:end] = nv.maximum(batch @ first + bias, 0) @ second + offset
        return prepared

    for rows in range(1, 5):
        for _ in range(10):
            serve(0, rows)
    inputs = (x * 16).astype(np.int8) if host else nv.array(x)
    outputs = np.empty_like(expected)
    for cap in caps:
        outputs.fill(np.nan)
        before = nv.cuda_stats()
        report = replay(arrivals, cap, deadline_us, serve)
        check_device(before)
        np.testing.assert_array_equal(outputs, expected)
        yield {
            "rate": rate,
            "schedule": "supplied" if rate is None else "poisson",
            "fixture": "synthetic",
            "input_mode": input_mode,
            **report,
        }


if __name__ == "__main__":
    args = options()
    cuda = next(row for row in nv.device_report() if row.backend == "cuda")
    if not cuda.is_ready:
        raise SystemExit(f"CUDA unavailable ({cuda.status}). Run python -m nuvec --check cuda")
    with _use("cuda"):
        if args.arrivals is not None:
            for report in compare(args.arrivals, args.deadline_us, args.input_mode, args.rate):
                print(json.dumps(report), flush=True)
        else:
            for workers, batch in ((1, 1), (4, 1), (1, 2), (1, 3), (1, 4)):
                print(json.dumps(measure(workers, batch)), flush=True)
