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
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import chronos_evidence as ev
import numpy as np
from measure_process import build, measure

REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DIGESTS = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
CASES = ("baseline", "group", "weather")
LEVELS = [0.01, *(i / 100 for i in range(5, 100, 5)), 0.99]
RUST_DEVICES = ("cpu", "metal")
WHEEL_DEVICES = ("cpu", "metal", "cuda")
LABELS = (*RUST_DEVICES, *(f"wheel-{d}" for d in WHEEL_DEVICES))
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
    setup = time.perf_counter_ns()
    from importlib.metadata import version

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
            start = time.perf_counter_ns()
            setup = start - setup
            for _ in range(iterations):
                last = predict()
            elapsed = time.perf_counter_ns() - start
            np.testing.assert_allclose(last, raw, atol=1e-5, rtol=0)
        np.save(output / f"official-{case}.npy", raw)

    record = ev.identity(
        "official",
        sys.executable,
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "chronos": version("chronos-forecasting"),
            "numpy": np.__version__,
        },
    )
    ev.finish(output, record, iterations, elapsed, ev.rss(), setup, WORKLOAD)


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


def evaluate(out, devices):
    """Load only the fixed local output names, never a path from the report."""
    hashes = {}

    def read(stem):
        values = {}
        for case, name in zip(CASES, ev.names(stem), strict=True):
            raw = ev.read(out / name, 32768)
            hashes[name] = ev.digest(raw)
            stream = io.BytesIO(raw)
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError(f"{name}: expected NPY 1.0")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                stream, max_header_size=1024
            )
            if shape != (2, 1, 21, 152) or fortran or dtype != np.float32:
                raise ValueError(
                    f"{name}: expected finite FP32 [2,1,21,152] raw predictions"
                )
            if len(raw) - stream.tell() != 6384 * 4:
                raise ValueError(f"{name}: wrong length for raw predictions")
            values[case] = np.frombuffer(
                raw, dtype=dtype, offset=stream.tell()
            ).reshape(shape)
        return values

    expected = read("official")
    errors = {}
    for device in devices:
        if device not in LABELS:
            raise ValueError("unexpected device")
        print(f"nuvec {device} vs official CPU")
        errors[device] = compare(expected, read(device))
    return {"raw_sha256": hashes, "errors": errors}


def assemble(out, labels, iterations):
    comparison = evaluate(out, labels)
    processes, timings = ev.records(
        out,
        labels,
        iterations,
        {"workload": WORKLOAD, "raw_sha256": comparison["raw_sha256"]},
    )
    ev.save(
        out / "report.json",
        {
            "schema": 2,
            "devices": labels,
            "workload": WORKLOAD,
            "iterations": iterations,
            "timing": timings,
            "processes": processes,
            "comparison": comparison,
        },
    )
    for role, m in timings.items():
        print(
            f"{role} {m['ms_per_batch']:.3f} ms/batch {m['series_per_second']:.2f} series/s peak_MB={m['peak_rss_mb']:.2f}"
        )


def check(out, require_evidence=False):
    data = ev.parse(ev.read(out / "report.json"))
    if (
        type(data["schema"]) != int
        or data["schema"] not in (1, 2)
        or data["workload"] != WORKLOAD
    ):
        raise ValueError("forecast workload differs")
    if data["schema"] == 1 and require_evidence:
        raise ValueError("schema 1 supports numerical replay only")
    devices = data["devices"]
    if (
        not isinstance(devices, list)
        or not devices
        or len(set(devices)) != len(devices)
        or set(devices) - set(LABELS)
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
    if data["schema"] == 2:
        manifest, timing_data = ev.records(
            out,
            devices,
            data["iterations"],
            {"workload": WORKLOAD, "raw_sha256": data["comparison"]["raw_sha256"]},
        )
        for role, entry in manifest.items():
            if (
                data["processes"].get(role) != entry
                or data["timing"][role] != timing_data[role]
            ):
                raise ValueError(f"{role}: process identity, counters or timing differ")
        if set(data["processes"]) != set(manifest):
            raise ValueError("unexpected process role")
        print("Verified process records and timing consistency.")
    else:
        print("Schema 1: numerical replay only.")
    print("Verified raw predictions, controls and per-level errors.")


def run(args, out):
    model = checkpoint()
    features = ["--features", "accelerate"] if args.accelerate else []
    if not args.wheel_python:
        binary = build("nuvec-nn", "--example", "chronos2", *features)
    print(
        f"amazon/chronos-2 {REVISION} FP32, 2 series/batch, 1 warm-up + {args.iterations} timed batches",
        flush=True,
    )
    measure(
        [
            sys.executable,
            __file__,
            "--reference",
            str(model),
            str(out),
            str(args.iterations),
        ]
    )

    labels = []
    for device in args.devices:
        if args.wheel_python:
            label = f"wheel-{device}"
            command = [
                args.wheel_python,
                Path(__file__).with_name("chronos_forecast.py"),
                device,
                model / "model.safetensors",
                out,
                "--iterations",
                str(args.iterations),
            ]
        else:
            label = device
            command = [
                binary,
                model / "model.safetensors",
                device,
                out / f"{device}.npy",
                str(args.iterations),
                "--controls",
            ]
        labels.append(label)
        line, mb = measure(command)
        if not args.wheel_python:
            elapsed, setup, version = line.split()
            record = ev.identity(
                label,
                binary,
                {
                    "build": "accelerate" if args.accelerate else "default",
                    "nuvec": version,
                },
            )
            ev.finish(
                out,
                record,
                args.iterations,
                int(elapsed),
                round(mb * 1e6),
                int(setup),
                WORKLOAD,
            )
    assemble(out, labels, args.iterations)
    if args.output:
        print(out / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=WHEEL_DEVICES,
    )
    parser.add_argument(
        "--wheel-python",
        type=Path,
        help="Python interpreter with nuvec, NumPy and safetensors installed, required for CUDA",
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
    parser.add_argument(
        "--require-evidence",
        action="store_true",
        help="require schema 2 process records during replay",
    )
    args = parser.parse_args()
    if args.require_evidence and not args.check:
        parser.error("--require-evidence needs --check DIR")
    if args.check:
        if (
            args.devices
            or args.wheel_python
            or args.iterations is not None
            or args.accelerate
            or args.output
        ):
            parser.error("--check takes only a saved output directory")
        try:
            check(args.check, args.require_evidence)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AssertionError,
            EOFError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as error:
            parser.error(str(error))
        return
    if args.devices is None:
        args.devices = ["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]
    if args.wheel_python and args.accelerate:
        parser.error("--accelerate is a Rust build option and cannot modify a wheel")
    if "cuda" in args.devices and not args.wheel_python:
        parser.error("CUDA forecasting requires --wheel-python PATH")
    if args.iterations is None:
        args.iterations = 10
    if not 1 <= args.iterations <= 1000 or len(set(args.devices)) != len(args.devices):
        parser.error("use 1..1000 iterations and unique devices")
    if args.wheel_python:
        # Keep the venv path intact. Resolving symlinks can select the base interpreter.
        args.wheel_python = args.wheel_python.absolute()
        if not args.wheel_python.is_file() or not os.access(args.wheel_python, os.X_OK):
            parser.error("--wheel-python needs an executable Python interpreter path")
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
