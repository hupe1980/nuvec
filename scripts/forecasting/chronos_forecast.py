"""Run the fixed Chronos-2 forecast using an installed nuvec source wheel."""

import argparse
import hashlib
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import chronos_evidence as ev
import numpy as np
from chronos2 import (
    CASES,
    DIGESTS,
    GAP,
    LEVELS,
    REVISION,
    WORKLOAD,
    check_controls,
    inputs,
    validate,
)
from chronos_patch import (
    block_weights,
    encoder_layer,
    insert_register,
    prepare,
    projection_weights,
    rotary_tables,
)
from numpy.typing import NDArray


def verify_checkpoint(path):
    with path.open("rb") as file:
        if (
            hashlib.file_digest(file, "sha256").hexdigest()
            != DIGESTS["model.safetensors"]
        ):
            raise ValueError(f"expected full Chronos-2 checkpoint from {REVISION}")


def load(nv, path):
    verify_checkpoint(path)
    from safetensors import safe_open

    def place(tensors):
        return tuple(nv.array(t).eval() for t in tensors)

    with safe_open(path, framework="np") as model:
        embed = place(projection_weights(model, "input_patch_embedding"))
        token = nv.array(model.get_tensor("shared.weight")[1]).eval()
        blocks = [place(block_weights(model, index)) for index in range(12)]
        norm = nv.array(model.get_tensor("encoder.final_layer_norm.weight")).eval()
        head = place(projection_weights(model, "output_patch_embedding"))
    return embed, token, blocks, norm, head, rotary_tables(nv)


def project(nv, x, weights):
    a, b, c, d, e, f = weights
    return nv.relu(x @ a + b) @ c + d + (x @ e + f)


STEP = timedelta(minutes=15)


@dataclass(frozen=True)
class Batch:
    ids: tuple[str, str]
    release: datetime
    delivery_start: datetime
    weather_issued: datetime
    history_starts: tuple[datetime, ...]
    future_starts: tuple[datetime, ...]
    target: NDArray[np.float32]
    past_temperature: NDArray[np.float32]
    future_temperature: NDArray[np.float32]


@dataclass(frozen=True)
class Forecast:
    ids: tuple[str, str]
    raw_levels: tuple[float, ...]
    raw: NDArray[np.float32]
    levels: tuple[float, ...]
    delivery_starts: tuple[datetime, ...]
    delivery: NDArray[np.float32]


def example_batch(case="baseline") -> Batch:
    tasks = inputs(case)
    release = datetime.fromisoformat(WORKLOAD["release_utc"])
    return Batch(
        ("north", "south"),
        release,
        release + GAP * STEP,
        release,
        tuple(release - i * STEP for i in range(672, 0, -1)),
        tuple(release + i * STEP for i in range(152)),
        np.stack([t["target"] for t in tasks]),
        np.stack([t["past_covariates"]["temperature"] for t in tasks]),
        np.stack([t["future_covariates"]["temperature"] for t in tasks]),
    )


def _utc(t):
    return isinstance(t, datetime) and t.utcoffset() == timedelta(0)


def forecast(
    model, batch: Batch, *, levels: tuple[float, ...] = (0.05, 0.5, 0.95)
) -> Forecast:
    """Forecast two independent groups with a verified model on the current device."""
    b = batch
    if (
        len(b.ids) != 2
        or not all(isinstance(v, str) and v.strip() for v in b.ids)
        or b.ids[0] == b.ids[1]
    ):
        raise ValueError("ids: expected two distinct group names")
    if (
        not 1 <= len(levels) <= len(LEVELS)
        or any(q not in LEVELS for q in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("levels: choose distinct model quantiles from LEVELS")
    if (
        not _utc(b.release)
        or b.release.minute % 15
        or b.release.second
        or b.release.microsecond
    ):
        raise ValueError("release: expected a UTC quarter hour")
    if not _utc(b.weather_issued) or b.weather_issued > b.release:
        raise ValueError("weather_issued: expected UTC at or before release")
    if not _utc(b.delivery_start) or b.delivery_start - b.release != GAP * STEP:
        raise ValueError("delivery_start: expected 14 hours after release in UTC")
    for field, start, size in (
        ("history_starts", -672, 672),
        ("future_starts", 0, 152),
    ):
        ts = getattr(b, field)
        if len(ts) != size or any(
            not _utc(t) or t - b.release != i * STEP for i, t in enumerate(ts, start)
        ):
            raise ValueError(
                f"{field}: expected {size} consecutive UTC quarter hours starting at release offset {start}"
            )
    for field, n in (
        ("target", 672),
        ("past_temperature", 672),
        ("future_temperature", 152),
    ):
        a = getattr(b, field)
        if not isinstance(a, np.ndarray) or a.shape != (2, n) or a.dtype != np.float32:
            raise ValueError(f"{field}: expected float32 [2,{n}]")
    tasks = [
        {
            "target": b.target[i],
            "past_covariates": {"temperature": b.past_temperature[i]},
            "future_covariates": {"temperature": b.future_temperature[i]},
        }
        for i in range(2)
    ]
    raw = _predict(model, prepare(tasks, with_stats=True))
    validate(raw)
    delivery = raw[:, 0, [LEVELS.index(q) for q in levels], GAP:]
    return Forecast(
        tuple(b.ids),
        tuple(LEVELS),
        raw,
        tuple(levels),
        tuple(b.future_starts[GAP:]),
        delivery,
    )


def predict(nv, model, case, trace=None):
    return _predict(model, prepare(inputs(case), with_stats=True), trace)


def _predict(model, prepared, trace=None, marker=None):
    import nuvec as nv

    embed, token, blocks, norm, head, tables = model
    patches, means, scales = prepared
    mean = nv.array(means)
    scale = nv.array(scales)
    rows = insert_register(nv, project(nv, nv.array(patches), embed), token)
    for weights in blocks:
        (rows,) = encoder_layer(nv, rows, weights, tables)
        if trace is not None:
            trace.append(rows.numpy())
    # Skip weather rows, 42 context patches and the register. Keep the 56-step gap.
    future = rows.reshape(2, 2, 53, 768)[:, 0, 43:, :].reshape(20, 768)
    logits = project(nv, nv.rms_norm(future, norm), head)
    raw = (
        logits.reshape(2, 10, 21, 16)
        .swapaxes(1, 2)
        .reshape(2, 1, 21, 160)[:, :, :, :152]
    )
    # Invert arcsinh in f32 on all three devices using existing CUDA primitives.
    y = (nv.exp(raw) + nv.exp(raw * -1.0) * -1.0) * 0.5 * scale + mean
    if y.device != nv.current_device():
        raise ValueError("unexpected forecast device")
    if marker:
        marker.pop_range()
        marker.push_range("export")
    return y.numpy()


def run(device, path, out, iterations, trace=False, wheel=None, control=None):
    setup = perf_counter_ns()
    if not 1 <= iterations <= 1000:
        raise ValueError("use 1..1000 iterations")
    import nuvec as nv

    stem = f"wheel-{device}"
    if control:
        if device != "cuda" or trace or iterations != 1:
            raise ValueError("profiling needs CUDA, one iteration and no layer trace")
        import uuid

        import nvtx

        run_id = uuid.uuid4().hex
        control_digest = ev.digest(ev.read(control / "wheel-cuda.process.json"))
    with nv.device(device), nv.guard_host_reads():
        model = load(nv, path)
        baseline = predict(nv, model, "baseline")
        validate(baseline)
        before = nv.cuda_stats()
        start = perf_counter_ns()
        setup = start - setup
        if control:
            with nvtx.annotate("forecast-" + run_id):
                nvtx.push_range("prepare")
                prepared = prepare(inputs("baseline"), with_stats=True)
                nvtx.pop_range()
                nvtx.push_range("graph")
                last = _predict(model, prepared, marker=nvtx)
                nvtx.pop_range()
        else:
            for _ in range(iterations):
                last = predict(nv, model, "baseline")
        elapsed = perf_counter_ns() - start
        after = nv.cuda_stats()
        np.testing.assert_allclose(last, baseline, atol=1e-5, rtol=0)
        data = {"baseline": baseline}
        for case in CASES[1:]:
            data[case] = predict(nv, model, case)
            validate(data[case])
        check_controls(data)
        for case, raw in data.items():
            suffix = "" if case == "baseline" else "." + case
            with (out / f"{stem}{suffix}.npy").open("xb") as file:
                np.save(file, raw, allow_pickle=False)
        if trace:
            states = []
            predict(nv, model, "baseline", states)
            with (out / f"{stem}.trace.npy").open("xb") as file:
                np.save(file, np.stack(states), allow_pickle=False)
    record = ev.identity(
        stem,
        nv._native.__file__,
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "nuvec": version("nuvec"),
        },
    )
    if control:
        record.update(
            run_id=run_id, control_sha256=control_digest, boundary="diagnostic"
        )
    if wheel:
        record["wheel_sha256"] = ev.file_digest(wheel)
    if device == "cuda":
        hw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            text=True,
        )
        record["hardware"], record["driver"] = hw.strip().split(", ")
        ev.save(
            out / f"{stem}.stats.json",
            {
                "run_id": record["run_id"],
                "iterations": iterations,
                "before": before._asdict(),
                "after": after._asdict(),
            },
        )
    ev.finish(out, record, iterations, elapsed, ev.rss(), setup, WORKLOAD)
    return elapsed / 1e6 / iterations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("device", choices=("cpu", "metal", "cuda"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "output", type=Path, help="existing directory for new raw prediction files"
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="save all 12 block outputs in a separate untimed run",
    )
    parser.add_argument(
        "--wheel", type=Path, help="also record SHA-256 of the supplied wheel archive"
    )
    parser.add_argument(
        "--profile-control",
        type=Path,
        help="mark one CUDA batch for Nsight against a saved control",
    )
    args = parser.parse_args()
    try:
        ms = run(
            args.device,
            args.checkpoint,
            args.output,
            args.iterations,
            args.trace,
            args.wheel,
            args.profile_control,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"ms_per_batch={ms:.6f}")
