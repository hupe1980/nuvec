"""Measure the Chronos-2 embedding and first encoder block with resident weights and fresh patches."""

import argparse
import hashlib
import json
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from chronos2 import DIGESTS, REVISION, inputs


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


# Exact stage-specific extracts of the public checkpoint for isolated hosts.
PATCH_SHA256 = "c8565ec4482bbcb9a2792ba9be392e07bce55e9a9a33db13da16479172e43242"
ENCODER_SHA256 = "c601299ee64956c1740b08fee4a89c5b1ccfc403d9fc69d4109cf047e7438ee0"
ATTENTION_SHA256 = "b22479847ea0e5e0a3eea1d43c5eb828107907075872bbe60c297844a76703bf"
BLOCK_SHA256 = "d280c00fa80c6e1f4b9df15bd2d2f7e0d9102bcd2be1a22898e80352fbe03ce7"
EXTRACTS = {
    "joint": PATCH_SHA256,
    "split": PATCH_SHA256,
    "qkv": ENCODER_SHA256,
    "attention": ATTENTION_SHA256,
    "block": BLOCK_SHA256,
}


def weights(path, mode="joint"):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest not in (
        DIGESTS["model.safetensors"],
        EXTRACTS[mode],
    ):
        raise ValueError(f"expected Chronos-2 revision {REVISION}")
    from safetensors import safe_open

    with safe_open(path, framework="np") as model:
        arrays = list(projection_weights(model, "input_patch_embedding"))
        if mode in ("qkv", "attention", "block"):
            arrays.append(model.get_tensor("shared.weight")[1].copy())
            arrays.extend(block_weights(model, 0, mode))
        return arrays, digest


def projection_weights(model, name):
    for layer in ("hidden", "output", "residual"):
        for key in ("weight", "bias"):
            yield np.ascontiguousarray(
                model.get_tensor(f"{name}.{layer}_layer.{key}").T
            )


def block_weights(model, index, mode="block"):
    prefix = f"encoder.block.{index}.layer"
    for part in range(2 if mode == "block" else 1):
        layer = f"{prefix}.{part}"
        yield model.get_tensor(f"{layer}.layer_norm.weight")
        for key in "qkv" if mode == "qkv" else "qkvo":
            yield np.ascontiguousarray(
                model.get_tensor(f"{layer}.self_attention.{key}.weight").T
            )
    if mode == "block":
        for key in ("layer_norm", "mlp.wi", "mlp.wo"):
            yield np.ascontiguousarray(model.get_tensor(f"{prefix}.2.{key}.weight").T)


def patches(case="baseline"):
    return prepare(inputs(case))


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


def batches(batch, split):
    """Keep the original group/series order within each time span."""
    if not split:
        return [batch]
    rows = batch.reshape(4, 52, 48)
    return [part.reshape(-1, 48) for part in (rows[:, :42], rows[:, 42:])]


def restore(outputs):
    if len(outputs) == 1:
        return outputs[0]
    parts = [y.reshape(4, -1, 768) for y in outputs]
    return np.concatenate(parts, axis=1).reshape(208, 768)


def products(nv, batch, weights):
    """Probe the three resident matrix products separately after request timing."""
    a, b, c, _, e, _ = weights
    x = evaluated(nv, nv.array(batch))
    h = evaluated(nv, relu(nv, x @ a + b))
    result = {"rows": len(batch)}
    for name, lhs, rhs in (("hidden", x, a), ("output", h, c), ("residual", x, e)):
        times = []
        for _ in range(18):
            start = perf_counter_ns()
            y = evaluated(nv, lhs @ rhs)
            times.append(perf_counter_ns() - start)
            del y
        result[name + "_ns"] = median(times[3:])
    return result


def reference_qkv(embedded, extra, attention=False):
    token, scale, *matrices = extra
    patches = embedded.reshape(4, 52, 768)
    rows = np.empty((4, 53, 768), dtype=np.float64)
    rows[:, :42] = patches[:, :42]
    rows[:, 42] = token
    rows[:, 43:] = patches[:, 42:]
    normalized = rows / np.sqrt(np.mean(rows**2, axis=-1, keepdims=True) + 1e-6)
    projections = [(normalized * scale) @ matrix for matrix in matrices[:3]]
    if not attention:
        return np.stack(projections)
    q, k, v = (x.reshape(4, 53, 12, 64).swapaxes(1, 2) for x in projections)
    # Independent complex rotation followed by materialized, unscaled scores.
    phase = np.exp(1j * np.arange(53)[:, None] / 10000 ** (np.arange(32) / 32))

    def rotate(x):
        z = (x[..., :32] + 1j * x[..., 32:]) * phase
        return np.concatenate([z.real, z.imag], axis=-1)

    scores = rotate(q) @ rotate(k).swapaxes(-1, -2)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    mixed = (probs / probs.sum(-1, keepdims=True)) @ v
    return rows + mixed.swapaxes(1, 2).reshape(4, 53, 768) @ matrices[3]


def reference_block(rows, weights):
    """Use all four series and mask unrelated keys, independently of device packing."""
    scale, wq, wk, wv, wo, ff_scale, wi, out = weights
    h = rows * scale / np.sqrt(np.mean(rows**2, axis=-1, keepdims=True) + 1e-6)
    q, k, v = (
        (h @ w).reshape(4, 53, 12, 64).transpose(1, 2, 0, 3) for w in (wq, wk, wv)
    )
    groups = np.array([0, 0, 1, 1])
    scores = q @ k.swapaxes(-1, -2)
    scores = np.where(groups[:, None] == groups, scores, -np.inf)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    mixed = (probs / probs.sum(-1, keepdims=True)) @ v
    x = rows + mixed.transpose(2, 0, 1, 3).reshape(rows.shape) @ wo
    h = x * ff_scale / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)
    return x + np.maximum(h @ wi, 0) @ out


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


def isolation(baseline, changed):
    if not np.array_equal(baseline[2:], changed[2:]):
        raise ValueError("weather perturbation leaked across groups")
    delta = float(np.max(np.abs(baseline[0] - changed[0])))
    if not np.isfinite(delta) or delta == 0:
        raise ValueError("paired target must respond to its weather series")
    return {"paired_target_max_delta": delta, "other_group_max_delta": 0.0}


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


def encoder_layer(nv, rows, weights, tables, mode="block"):
    scale, *matrices = weights
    h = rms_norm(nv, rows, scale).reshape(-1, 768)
    results = [(h @ matrix).reshape(4, 53, 768) for matrix in matrices[:3]]
    if tables is not None:
        cos, sin, neg_sin = tables

        def rotate(x):
            lo, hi = x[:, :, :, :32], x[:, :, :, 32:]
            return nv.concatenate(
                [lo * cos + hi * neg_sin, hi * cos + lo * sin], axis=-1
            )

        q, k, v = (x.reshape(4, 53, 12, 64).swapaxes(1, 2) for x in results)
        mixed = nv.fast.scaled_dot_product_attention(rotate(q), rotate(k), v, scale=1.0)
        projected = mixed.swapaxes(1, 2).reshape(-1, 768) @ matrices[3]
        residual = rows + projected.reshape(4, 53, 768)
        results = [
            finish_block(nv, residual, matrices[4:]) if mode == "block" else residual
        ]
    nv.eval(*results)
    return results


def reference(batch, host, mode):
    a, b, c, d, e, f = (v.astype(np.float64) for v in host[:6])
    embedded = np.maximum(batch @ a + b, 0) @ c + d + (batch @ e + f)
    if mode in ("joint", "split"):
        return embedded
    rows = reference_qkv(embedded, host[6:12], mode != "qkv")
    return reference_block(rows, host[12:]) if mode == "block" else rows


def run(device, path, mode="joint"):
    import nuvec as nv

    host, digest = weights(path, mode)
    batch = patches()
    expected = reference(batch, host, mode)
    parts = batches(batch, mode == "split")
    qkv = mode == "qkv"
    attention = mode in ("attention", "block")
    records = []
    with use(nv, device):
        a, b, c, d, e, f = evaluated(nv, *(nv.array(v) for v in host[:6]))
        extra = [evaluated(nv, nv.array(v)) for v in host[6:]]
        tables = rotary_tables(nv) if attention else None

        def forward(x):
            embedding = relu(nv, x @ a + b) @ c + d + (x @ e + f)
            if qkv or attention:
                return encoder_layer(
                    nv,
                    insert_register(nv, embedding, extra[0]),
                    extra[1:],
                    tables,
                    mode,
                )
            return [evaluated(nv, embedding)]

        before = nv.cuda_stats()
        if device == "cuda" and before is None:
            raise RuntimeError("CUDA counters unavailable")
        for i in range(19):
            outputs = []
            placement = execution = export = 0
            start = perf_counter_ns()
            for part in parts:
                begin = perf_counter_ns()
                x = evaluated(nv, nv.array(part))
                placed = perf_counter_ns()
                y = forward(x)
                done = perf_counter_ns()
                outputs.append(
                    np.stack([np.array(v) for v in y]) if qkv else np.array(y[0])
                )
                end = perf_counter_ns()
                placement += placed - begin
                execution += done - placed
                export += end - done
                del x, y
            result = restore(outputs)
            total = perf_counter_ns() - start
            if result.dtype != np.float32 or not np.isfinite(result).all():
                raise ValueError("unexpected precision or nonfinite output")
            np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)
            records.append(
                {
                    "index": i,
                    "placement_ns": placement,
                    "execution_ns": execution,
                    "export_ns": export,
                    "overhead_ns": total - placement - execution - export,
                    "total_ns": total,
                    "max_abs_error": float(np.abs(result - expected).max()),
                }
            )
            if i == 18 and mode == "block":
                baseline = result
            del outputs, result
        after = nv.cuda_stats()
        # Keep the counterfactual outside the timed interval and CUDA counters.
        control = None
        if mode == "block":
            changed = patches("weather")
            actual = np.array(forward(evaluated(nv, nv.array(changed)))[0])
            np.testing.assert_allclose(
                actual, reference(changed, host, mode), atol=1e-4, rtol=1e-4
            )
            control = isolation(baseline, actual)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        probes = (
            []
            if qkv or attention
            else [products(nv, part, (a, b, c, d, e, f)) for part in parts]
        )
    times = {
        key: median(r[key] for r in records[4:])
        for key in records[0]
        if key.endswith("_ns")
    }
    return {
        "schedule": mode,
        "isolation": control,
        "products": probes,
        "cuda_before": before._asdict() if before else None,
        "cuda_after": after._asdict() if after else None,
        "device": device,
        "revision": REVISION,
        "sha256": digest,
        "shape": list(expected.shape),
        "median": times,
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "cold": records[0],
        "warmups": records[1:4],
        "samples": records[4:],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "metal", "cuda"])
    parser.add_argument("checkpoint", type=Path)
    mode = parser.add_mutually_exclusive_group()
    parser.set_defaults(mode="joint")
    mode.add_argument(
        "--block",
        dest="mode",
        action="store_const",
        const="block",
        help="run the first encoder block and check weather isolation",
    )
    mode.add_argument(
        "--attention",
        dest="mode",
        action="store_const",
        const="attention",
        help="include rotary embeddings, first time attention and output residual",
    )
    mode.add_argument(
        "--qkv",
        dest="mode",
        action="store_const",
        const="qkv",
        help="extend the joint embedding to the first attention projections",
    )
    mode.add_argument(
        "--split",
        dest="mode",
        action="store_const",
        const="split",
        help="embed history and future separately and restore series order",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.device, args.checkpoint, args.mode),
            allow_nan=False,
        )
    )
