"""Forecast with Chronos-2 on an installed nuvec wheel.

    python scripts/forecasting/chronos_forecast.py cpu|metal|cuda model.safetensors OUTPUT_DIR
"""

import argparse
import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from chronos2 import CASES, DIGESTS, GAP, LEVELS, REVISION, inputs, validate
from numpy.typing import NDArray


def evaluated(nv, *arrays):
    """Evaluate `arrays` now; return the one array, or all of them."""
    nv.eval(*arrays)
    return arrays[0] if len(arrays) == 1 else arrays


def use(nv, device):
    """A stream on `device` (cpu, metal or cuda), refusing a backend that is not ready."""
    report = next(r for r in nv.device_report() if r.backend == device)
    if not report.is_ready:
        raise RuntimeError(f"{device}: {report.status}; {report.action}")
    return nv.stream(nv.cpu if device == "cpu" else nv.gpu)


def relu(nv, x):
    return nv.maximum(x, 0.0)


def rms_norm(nv, x, weight):
    return nv.fast.rms_norm(x, weight, 1e-6)


def projection_weights(model, name):
    for layer in ("hidden", "output", "residual"):
        for key in ("weight", "bias"):
            yield np.ascontiguousarray(
                model.get_tensor(f"{name}.{layer}_layer.{key}").T
            )


def block_weights(model, index):
    prefix = f"encoder.block.{index}.layer"
    for part in range(2):
        layer = f"{prefix}.{part}"
        yield model.get_tensor(f"{layer}.layer_norm.weight")
        for key in "qkvo":
            yield np.ascontiguousarray(
                model.get_tensor(f"{layer}.self_attention.{key}.weight").T
            )
    for key in ("layer_norm", "mlp.wi", "mlp.wo"):
        yield np.ascontiguousarray(model.get_tensor(f"{prefix}.2.{key}.weight").T)


def prepare(tasks, *, with_stats=False):
    # Match the example's time, transformed value and validity channels.
    rows = []
    time = (np.arange(-672, 160, dtype=np.float32) / 8192).reshape(-1, 16)
    stats = []
    for group, task in enumerate(tasks):
        if not np.isfinite(task["future_covariates"]["temperature"]).all():
            raise ValueError("future_temperature: expected finite weather")
        weather = np.concatenate(
            [
                task[key]["temperature"]
                for key in ("past_covariates", "future_covariates")
            ]
        )
        for field, series in (
            ("target", task["target"]),
            ("past_temperature", weather),
        ):
            history = series[:672]
            valid = np.isfinite(history)
            if (
                np.isinf(history).any()
                or (field == "past_temperature" and not valid.all())
                or not valid.reshape(-1, 16).any(axis=1).all()
            ):
                raise ValueError(
                    f"{field}: invalid history or empty patch for group index {group}"
                )
            with np.errstate(over="ignore", invalid="ignore"):
                mean = np.nanmean(history)
                scale = np.nanstd(history)
            # FP32 rounding can give a constant series a small nonzero std.
            if (
                not np.isfinite(scale)
                or scale <= 0
                or np.nanmin(history) == np.nanmax(history)
            ):
                raise ValueError(
                    f"{field}: expected positive finite history scale for group index {group}"
                )
            if field == "target":
                stats.append((mean, scale))
            values = np.pad(series, (0, 832 - len(series)), constant_values=np.nan)
            with np.errstate(over="ignore", invalid="ignore"):
                z = np.arcsinh((values - mean) / scale).reshape(-1, 16)
            if np.isinf(z).any():
                raise ValueError(
                    f"{field}: normalization overflow for group index {group}"
                )
            rows.append(np.column_stack((time, np.nan_to_num(z), np.isfinite(z))))
    packed = np.vstack(rows)
    if with_stats:
        mean, scale = np.array(stats).T.copy().reshape(2, 2, 1, 1, 1)
        return packed, mean, scale
    return packed


def finish_block(nv, rows, weights):
    scale, wq, wk, wv, wo, ff_scale, wi, out = weights
    # Each timestamp in each group is a separate two-token sequence.
    pairs = rows.reshape(2, 2, 53, 768).swapaxes(1, 2).reshape(106, 2, 768)
    h = rms_norm(nv, pairs, scale).reshape(-1, 768)
    q, k, v = ((h @ w).reshape(106, 2, 12, 64).swapaxes(1, 2) for w in (wq, wk, wv))
    mixed = nv.fast.scaled_dot_product_attention(q, k, v, scale=1.0)
    projected = mixed.swapaxes(1, 2).reshape(-1, 768) @ wo
    x = pairs + projected.reshape(106, 2, 768)
    h = rms_norm(nv, x, ff_scale).reshape(-1, 768)
    x = x + (relu(nv, h @ wi) @ out).reshape(106, 2, 768)
    return x.reshape(2, 53, 2, 768).swapaxes(1, 2).reshape(4, 53, 768)


def rotary_tables(nv):
    angles = np.outer(np.arange(53), 10000.0 ** (-np.arange(32) / 32))
    return list(
        evaluated(
            nv,
            *(
                nv.array(a.astype(np.float32))
                for a in (np.cos(angles), np.sin(angles), -np.sin(angles))
            ),
        )
    )


def insert_register(nv, embedded, token):
    patches = embedded.reshape(4, 52, 768)
    register = nv.broadcast_to(token, (4, 1, 768))
    return nv.concatenate([patches[:, :42], register, patches[:, 42:]], axis=1)


def encoder_layer(nv, rows, weights, tables):
    scale, *matrices = weights
    h = rms_norm(nv, rows, scale).reshape(-1, 768)
    q, k, v = (
        (h @ matrix).reshape(4, 53, 12, 64).swapaxes(1, 2) for matrix in matrices[:3]
    )
    cos, sin, neg_sin = tables

    def rotate(x):
        lo, hi = x[:, :, :, :32], x[:, :, :, 32:]
        return nv.concatenate([lo * cos + hi * neg_sin, hi * cos + lo * sin], axis=-1)

    mixed = nv.fast.scaled_dot_product_attention(rotate(q), rotate(k), v, scale=1.0)
    projected = mixed.swapaxes(1, 2).reshape(-1, 768) @ matrices[3]
    residual = rows + projected.reshape(4, 53, 768)
    return finish_block(nv, residual, matrices[4:])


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
        return evaluated(nv, *(nv.array(t) for t in tensors))

    with safe_open(path, framework="np") as model:
        embed = place(projection_weights(model, "input_patch_embedding"))
        token = evaluated(nv, nv.array(model.get_tensor("shared.weight")[1]))
        blocks = [place(block_weights(model, index)) for index in range(12)]
        norm = evaluated(
            nv, nv.array(model.get_tensor("encoder.final_layer_norm.weight"))
        )
        head = place(projection_weights(model, "output_patch_embedding"))
    return embed, token, blocks, norm, head, rotary_tables(nv)


def project(nv, x, weights):
    a, b, c, d, e, f = weights
    return relu(nv, x @ a + b) @ c + d + (x @ e + f)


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
    release = datetime.fromisoformat("2025-12-30T10:00:00Z")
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


def predict(nv, model, case):
    return _predict(model, prepare(inputs(case), with_stats=True))


def _predict(model, prepared):
    import nuvec as nv

    embed, token, blocks, norm, head, tables = model
    patches, means, scales = prepared
    mean = nv.array(means)
    scale = nv.array(scales)
    rows = insert_register(nv, project(nv, nv.array(patches), embed), token)
    for weights in blocks:
        rows = encoder_layer(nv, rows, weights, tables)
    # Skip weather rows, 42 context patches and the register. Keep the 56-step gap.
    future = rows.reshape(2, 2, 53, 768)[:, 0, 43:, :].reshape(20, 768)
    logits = project(nv, rms_norm(nv, future, norm), head)
    raw = (
        logits.reshape(2, 10, 21, 16)
        .swapaxes(1, 2)
        .reshape(2, 1, 21, 160)[:, :, :, :152]
    )
    # Invert arcsinh in f32 on all three devices using existing CUDA primitives.
    y = (nv.exp(raw) + nv.exp(raw * -1.0) * -1.0) * 0.5 * scale + mean
    return np.array(y)


def run(device, path, out, iterations=10):
    """Write the predictions of every case to `out`; milliseconds per batch."""
    import nuvec as nv

    with use(nv, device):
        model = load(nv, path)
        for case in CASES:
            raw = predict(nv, model, case)
            validate(raw)
            np.save(out / f"wheel-{device}-{case}.npy", raw)
        start = perf_counter_ns()
        for _ in range(iterations):
            predict(nv, model, "baseline")
        return (perf_counter_ns() - start) / 1e6 / iterations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "metal", "cuda"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="existing directory")
    args = parser.parse_args()
    print(f"{run(args.device, args.checkpoint, args.output):.3f} ms per batch")
