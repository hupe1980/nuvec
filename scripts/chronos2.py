# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "chronos-forecasting==2.3.2", "torch==2.15.0", "numpy==2.5.5",
#   "transformers==4.57.6", "accelerate==1.16.0", "huggingface-hub==0.36.2",
# ]
# ///
"""Check nuvec's Chronos-2 example against raw official FP32 CPU predictions."""

import argparse
import hashlib
import io
import json
import math
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from measure_process import build, measure

REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DIGESTS = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
CASES = ("baseline", "group", "weather")
LEVELS = [0.01, *(i / 100 for i in range(5, 100, 5)), 0.99]
GAP = 56
ATOL = 1e-4
WORKLOAD = {
    "model": "amazon/chronos-2",
    "revision": REVISION,
    "checkpoint_sha256": DIGESTS,
    "precision": "float32",
    "levels": LEVELS,
    "atol": ATOL,
    "release_utc": "2025-12-30T10:00:00Z",
    "delivery_utc": "2025-12-31T00:00:00Z",
    "step_minutes": 15,
    "history": 672,
    "gap": GAP,
    "delivery_steps": 96,
    "groups": 2,
    "warmup_batches": 1,
    "reference": "chronos-forecasting 2.3.2, torch 2.15.0 CPU",
}


def checkpoint():
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            "amazon/chronos-2", revision=REVISION, allow_patterns=list(DIGESTS)
        )
    )
    for name, digest in DIGESTS.items():
        with (path / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} does not match {REVISION}")
    return path


def inputs(case):
    # Jan 1 at 00:00 UTC is i=0. Only history ending by Dec 30 at 10:00 is released.
    i = np.arange(34888 - 672, 35040)
    t = (8 * np.sin(0.117 * i) + np.cos(0.031 * i)).astype("f")
    tasks = []
    for group in range(2):
        y = (20 + np.sin(0.07 * i[:672] + group)).astype("f")
        y[130:136] = np.nan
        if case == "group" and group == 1:
            y *= -1
        future = t[672:].copy()
        if case == "weather" and group == 0:
            future.fill(0)
        tasks.append(
            {
                "target": y,
                "past_covariates": {"temperature": t[:672]},
                "future_covariates": {"temperature": future},
            }
        )
    return tasks


def validate(raw):
    if (
        raw.shape != (2, 1, len(LEVELS), 152)
        or raw.dtype != np.float32
        or not np.isfinite(raw).all()
    ):
        raise ValueError("expected finite FP32 [2,1,21,152] raw predictions")


def reference(model, output, iterations):
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(4)
    pipe = Chronos2Pipeline.from_pretrained(
        str(model), device_map="cpu", dtype=torch.float32
    )
    if list(pipe.quantiles) != LEVELS or pipe.model.dtype != torch.float32:
        raise ValueError("unexpected quantiles or model precision")
    for case in CASES:
        batch = inputs(case)

        def predict(batch=batch):
            return (
                torch.stack(
                    pipe.predict(batch, prediction_length=152, cross_learning=False)
                )
                .cpu()
                .numpy()
            )

        raw = predict()
        validate(raw)
        if case == "baseline":
            start = time.perf_counter()
            for _ in range(iterations):
                last = predict()
            print(
                f"ms_per_batch={(time.perf_counter() - start) * 1000 / iterations:.4f}"
            )
            np.testing.assert_allclose(last, raw, atol=1e-5, rtol=0)
        np.save(output / f"official-{case}.npy", raw)


def check_controls(data):
    base = data["baseline"]
    for case, changed, threshold in [("group", 1, 1.0), ("weather", 0, 1e-5)]:
        delta = np.abs(data[case] - base)
        if delta[changed].max() <= threshold or delta[1 - changed].max() > 1e-5:
            raise ValueError(f"{case} perturbation failed sensitivity or isolation")


def compare(expected, actual):
    for data in (expected, actual):
        for case in CASES:
            validate(data[case])
        check_controls(data)
    maxima = {}
    for case in CASES:
        maxima[case] = float(np.abs(actual[case] - expected[case]).max())
        np.testing.assert_allclose(
            actual[case], expected[case], atol=ATOL, rtol=0, err_msg=case
        )
    error = np.abs(actual["baseline"] - expected["baseline"])
    levels = []
    print("level   max_all   max_delivery   mae_delivery")
    for j, q in enumerate(LEVELS):
        raw = error[:, :, j]
        delivery = raw[:, :, GAP:]
        mae = float(delivery.mean(dtype=np.float64))
        levels.append(
            {
                "q": q,
                "max_all": float(raw.max()),
                "max_delivery": float(delivery.max()),
                "mae_delivery": mae,
            }
        )
        print(f"{q:.2f} {raw.max():.7g} {delivery.max():.7g} {mae:.7g}")
    return {"max_by_case": maxima, "levels": levels}


def timing(ms, mb):
    if not all(
        type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (ms, mb)
    ):
        raise ValueError("invalid batch time or peak RSS")
    return {"ms_per_batch": ms, "series_per_second": 2000 / ms, "peak_rss_mb": mb}


def report(label, line, mb):
    ms = float(line.removeprefix("ms_per_batch="))
    metrics = timing(ms, mb)
    print(
        f"{label} {ms:.3f} ms/batch {2000 / ms:.2f} series/s peak_MB={mb:.2f}",
        flush=True,
    )

    return metrics


def evaluate(out, devices):
    """Load only the fixed local output names, never a path from the report."""
    hashes = {}

    def read(stem):
        values = {}
        for case in CASES:
            if stem == "official":
                name = f"official-{case}.npy"
            else:
                name = f"{stem}.npy" if case == "baseline" else f"{stem}.{case}.npy"
            path = out / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 32768:
                raise ValueError(f"invalid raw prediction file {name}")
            raw = path.read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            values[case] = np.load(io.BytesIO(raw), allow_pickle=False)
        return values

    expected = read("official")
    errors = {}
    for device in devices:
        if device not in ("cpu", "metal"):
            raise ValueError("unexpected device")
        print(f"nuvec {device} vs official CPU")
        errors[device] = compare(expected, read(device))
    return {"raw_sha256": hashes, "errors": errors}


def check(out):
    data = json.loads((out / "report.json").read_bytes())
    if data["schema"] != 1 or data["workload"] != WORKLOAD:
        raise ValueError("forecast workload differs")
    devices = data["devices"]
    if (
        not isinstance(devices, list)
        or not devices
        or len(set(devices)) != len(devices)
        or set(devices) - {"cpu", "metal"}
    ):
        raise ValueError("invalid device list")
    if (
        type(data["iterations"]) is not int
        or not 1 <= data["iterations"] <= 1000
        or set(data["timing"]) != {"official", *devices}
    ):
        raise ValueError("incomplete timing record")
    for metrics in data["timing"].values():
        if metrics != timing(metrics["ms_per_batch"], metrics["peak_rss_mb"]):
            raise ValueError("inconsistent throughput")
    if evaluate(out, devices) != data["comparison"]:
        raise ValueError("raw predictions or recorded errors differ")
    print("Verified raw predictions, controls and per-level errors.")


def run(args, out):
    model = checkpoint()
    features = ["--features", "accelerate"] if args.accelerate else []
    binary = build("nuvec-nn", "--example", "chronos2", *features)
    print(
        f"amazon/chronos-2 {REVISION} FP32, 2 series/batch, 1 warm-up + {args.iterations} timed batches",
        flush=True,
    )
    summary, mb = measure(
        [
            sys.executable,
            __file__,
            "--reference",
            str(model),
            str(out),
            str(args.iterations),
        ]
    )
    timings = {"official": report("official CPU", summary, mb)}
    for device in args.devices:
        path = out / f"{device}.npy"
        line, mb = measure(
            [
                binary,
                model / "model.safetensors",
                device,
                path,
                str(args.iterations),
                "--controls",
            ]
        )
        timings[device] = report(f"nuvec {device}", line, mb)
    evidence = {
        "schema": 1,
        "workload": WORKLOAD,
        "devices": args.devices,
        "iterations": args.iterations,
        "accelerate_requested": args.accelerate,
        "host": platform.platform(),
        "timing": timings,
        "comparison": evaluate(out, args.devices),
    }
    if args.output:
        path = out / "report.json"
        with path.open("x") as file:
            json.dump(evidence, file, indent=2, allow_nan=False)
            file.write("\n")
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["cpu", "metal"],
    )
    parser.add_argument(
        "--accelerate",
        action="store_true",
        help="enable Accelerate CPU projections on Apple targets",
    )
    parser.add_argument("--iterations", type=int, help="timed batches (default 10)")
    parser.add_argument(
        "--output", type=Path, help="new directory to retain raw .npy arrays"
    )
    parser.add_argument(
        "--check",
        type=Path,
        help="verify retained predictions and report without inference",
    )
    args = parser.parse_args()
    if args.check:
        if (
            args.devices
            or args.iterations is not None
            or args.accelerate
            or args.output
        ):
            parser.error("--check takes only a saved output directory")
        try:
            check(args.check)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AssertionError,
            EOFError,
            AttributeError,
            OverflowError,
        ) as error:
            parser.error(str(error))
        return
    if args.devices is None:
        args.devices = ["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]
    if args.iterations is None:
        args.iterations = 10
    if not 1 <= args.iterations <= 1000 or len(set(args.devices)) != len(args.devices):
        parser.error("use 1..1000 iterations and unique devices")
    if args.output:
        args.output.mkdir(parents=True)
        run(args, args.output)
    else:
        with tempfile.TemporaryDirectory() as out:
            run(args, Path(out))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--reference"]:
        reference(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        main()
