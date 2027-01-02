# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "chronos-forecasting==2.3.2", "torch==2.15.0", "numpy==2.5.5",
#   "transformers==4.57.6", "accelerate==1.16.0", "huggingface-hub==0.36.2",
# ]
# ///
"""Compare nuvec's Chronos-2 forecasts with the official pipeline (float32, CPU).

    uv run scripts/forecasting/chronos2.py [cpu metal]
    uv run scripts/forecasting/chronos2.py cuda --python .venv/bin/python

The first form runs the Rust example, the second an installed wheel.
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DIGESTS = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
}
CASES = ("baseline", "group", "weather")
LEVELS = [0.01, *(i / 100 for i in range(5, 100, 5)), 0.99]
GAP = 56
ATOL = 1e-4
HERE = Path(__file__).resolve().parent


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


def check_controls(data):
    base = data["baseline"]
    for case, changed, threshold in [("group", 1, 1.0), ("weather", 0, 1e-5)]:
        delta = np.abs(data[case] - base)
        if delta[changed].max() <= threshold or delta[1 - changed].max() > 1e-5:
            raise ValueError(f"{case} perturbation failed sensitivity or isolation")


def reference(model, out, iterations=10):
    """The official predictions of every case; milliseconds per batch."""
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(4)
    pipe = Chronos2Pipeline.from_pretrained(
        str(model), device_map="cpu", dtype=torch.float32
    )
    if list(pipe.quantiles) != LEVELS:
        raise ValueError("unexpected quantiles")

    def predict(batch):
        rows = pipe.predict(batch, prediction_length=152, cross_learning=False)
        return torch.stack(rows).cpu().numpy()

    for case in CASES:
        np.save(out / f"official-{case}.npy", predict(inputs(case)))
    batch = inputs("baseline")
    start = time.perf_counter()
    for _ in range(iterations):
        predict(batch)
    return (time.perf_counter() - start) * 1e3 / iterations


def read(out, label):
    data = {case: np.load(out / f"{label}-{case}.npy") for case in CASES}
    for raw in data.values():
        validate(raw)
    check_controls(data)
    return data


def rust(model, out, device):
    subprocess.run(
        ["cargo", "build", "-q", "--release", "-p", "nuvec", "--example", "chronos2"],
        cwd=HERE.parents[1],
        check=True,
    )
    path = out / f"{device}.npy"
    command = ["cargo", "run", "-q", "--release", "-p", "nuvec", "--example", "chronos2"]
    line = subprocess.check_output(
        [*command, "--", model, device, path, "10", "--controls"],
        cwd=HERE.parents[1],
        text=True,
    )
    path.rename(out / f"{device}-baseline.npy")
    for case in CASES[1:]:
        (out / f"{device}.{case}.npy").rename(out / f"{device}-{case}.npy")
    return int(line.split()[0]) / 1e7


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default = ["cpu", "metal"] if sys.platform == "darwin" else ["cpu"]
    parser.add_argument("devices", nargs="*", default=default)
    parser.add_argument(
        "--python", help="interpreter with nuvec, NumPy and safetensors: test its wheel"
    )
    args = parser.parse_args()
    model = checkpoint()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        print(f"official cpu: {reference(model, out):.1f} ms per batch")
        expected = read(out, "official")
        for device in args.devices:
            weights = model / "model.safetensors"
            if args.python:
                label = f"wheel-{device}"
                script = HERE / "chronos_forecast.py"
                command = [args.python, script, device, weights, out]
                speed = subprocess.check_output(command, text=True).strip()
            else:
                label = device
                speed = f"{rust(weights, out, device):.1f} ms per batch"
            actual = read(out, label)
            error = max(np.abs(actual[c] - expected[c]).max() for c in CASES)
            print(f"{label}: {speed}, largest error {error:.2g}")
            if error > ATOL:
                raise SystemExit(f"{label} differs by more than {ATOL}")


if __name__ == "__main__":
    main()
