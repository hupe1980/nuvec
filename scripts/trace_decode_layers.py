# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""Compare the decoder boundaries on the archived gpt-oss shared prefix."""

import argparse
import base64
import hashlib
import json
import math
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from release_evidence import checkout, digest, release_commit

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "site/static/experiments"
CONFIRMATION = EXPERIMENTS / "gpt-oss-integrated-decode-m4-pro.json"
SCORES = EXPERIMENTS / "gpt-oss-greedy-prefix-m4-pro.json"
LAYERS, WIDTH, GROUP = 24, 2880, 64
CANDIDATES = (3422, 6508)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode_array(x):
    import mlx.core as mx
    import numpy as np

    return base64.b64encode(np.array(x.view(mx.uint8)).tobytes()).decode("ascii")


def reference(model_path, prompt, step, tmp):
    import mlx.core as mx
    import mlx_lm
    from greedy_reference import run
    from mlx_lm.utils import load

    model, _ = load(str(model_path))
    blocks, head = {}, []
    position = len(prompt) + step - 1

    def observe(block, index):
        def forward(x, mask, cache):
            capture = x.shape[1] == 1 and cache.offset == position
            result = block(x, mask, cache)
            if capture:
                require(index not in blocks, "observed the same block twice")
                blocks[index] = result
            return result

        return forward

    for index, block in enumerate(model.model.layers):
        model.model.layers[index] = observe(block, index)
    norm = model.model.norm

    def observe_norm(x):
        result = norm(x)
        if len(blocks) == LAYERS and not head:
            head.append(result)
        return result

    model.model.norm = observe_norm
    tokens, top2, inspection = run(model, prompt, step + 1, step)
    require(set(blocks) == set(range(LAYERS)) and len(head) == 1, "incomplete reference trace")
    layers = mx.concatenate([blocks[i] for i in range(LAYERS)], axis=0).reshape(LAYERS, WIDTH)
    require(layers.dtype == head[0].dtype == mx.bfloat16, "expected BF16 block outputs")
    trace = {"blocks": encode_array(layers), "head": encode_array(head[0]), "logits": inspection["logits"]}
    readout = model.lm_head
    require(
        (readout.bits, readout.group_size, readout.mode) == (8, GROUP, "affine"), "unexpected output head"
    )
    require(
        readout.weight.dtype == mx.uint32 and readout.scales.dtype == readout.biases.dtype == mx.bfloat16,
        "unexpected affine head storage",
    )
    weights = [
        {key: encode_array(getattr(readout, key)[token]) for key in ("weight", "scales", "biases")}
        for token in CANDIDATES
    ]
    ref = {
        "snapshot": model_path.name,
        "prefill_step_size": 2048,
        "cases": [{"prompt": prompt, "tokens": tokens, "top2": top2}],
    }
    (tmp / "reference.json").write_text(json.dumps(ref))
    return (
        trace,
        weights,
        tokens,
        {
            "mlx": mx.__version__,
            "mlx_lm": mlx_lm.__version__,
            "chip": mx.device_info()["device_name"],
            "macos": platform.mac_ver()[0],
        },
    )


def native(model_path, binary, step, tmp):
    import mlx.core as mx

    args = [
        binary,
        "--model",
        model_path,
        "--reference",
        tmp / "reference.json",
        "--tokens",
        str(step + 1),
        "--jsonl",
        "--inspect-step",
        str(step),
        "--layer-trace",
        tmp / "native.safetensors",
    ]
    child = subprocess.run(args, capture_output=True, text=True, timeout=600, check=False)
    require(
        child.returncode == 1 and "greedy token divergence" in child.stderr,
        f"unexpected parity result ({child.returncode}): {child.stderr[-500:]}",
    )
    scores, verdict = [json.loads(line) for line in child.stdout.splitlines()]
    require(scores["step"] == step and scores["logits_dtype"] == "bfloat16", "wrong native scoring step")
    data = mx.load(str(tmp / "native.safetensors"))
    require(
        data["blocks"].shape == (LAYERS, WIDTH) and data["head"].shape == (1, 1, WIDTH),
        "unexpected native capture dimensions",
    )
    require(data["blocks"].dtype == data["head"].dtype == mx.bfloat16, "expected BF16 native trace")
    return {
        "blocks": encode_array(data["blocks"]),
        "head": encode_array(data["head"]),
        "logits": scores["logits"],
    }, verdict


def raw(encoded, size):
    require(isinstance(encoded, str) and len(encoded) == 4 * ((size + 2) // 3), "wrong capture size")
    data = base64.b64decode(encoded, validate=True)
    require(len(data) == size, "truncated capture")
    return data


def bf16(encoded, count):
    data = raw(encoded, count * 2)
    values = [struct.unpack("<f", b"\0\0" + word)[0] for (word,) in struct.iter_unpack("2s", data)]
    require(all(map(math.isfinite, values)), "nonfinite captured value")
    return values


def compare_rows(left, right):
    error = [x - y for x, y in zip(left, right, strict=True)]
    norm_squared = math.fsum(y * y for y in right)
    require(norm_squared > 0, "expected a nonzero reference residual")
    return {
        "unequal": sum(x != 0 for x in error),
        "max_abs": max(map(abs, error)),
        "relative_l2": math.sqrt(math.fsum(d * d for d in error) / norm_squared),
    }


def round_bf16(value):
    """Round a finite score to nearest BF16, ties to even."""
    _, exponent = math.frexp(value)
    spacing = math.ldexp(1.0, max(-133, exponent - 8))
    return round(value / spacing) * spacing


def workload():
    archive = json.loads(CONFIRMATION.read_bytes())
    scores = json.loads(SCORES.read_bytes())
    prompt = archive["prompt_ids"]["tag"][-1]
    require(
        prompt == archive["prompt_ids"]["mlx_lm"][-1] and len(prompt) == scores["prompt_tokens"] == 921,
        "different input prompt",
    )
    require(
        archive["snapshot"] == scores["snapshot"]
        and archive["builds"]["tag"]["commit"] == scores["release_commit"],
        "different checkpoint or tag",
    )
    step = scores["verdict"]["step"]
    prefix = archive["continuations"]["tag"][:step]
    require(
        prefix == archive["continuations"]["mlx_lm"][:step] == scores["shared_generated_prefix_ids"]
        and step == 22,
        "different generated prefix",
    )
    require(
        [archive["continuations"][e][step] for e in ("tag", "mlx_lm")] == list(CANDIDATES),
        "different first divergence",
    )
    return archive, scores, prompt, prefix


def evaluate(record):
    archive, scores, prompt, prefix = workload()
    require(record["protocol"] == "nuvec-decode-layer-trace-v1", "unknown trace")
    require(
        record["confirmation_sha256"] == digest(CONFIRMATION) and record["scores_sha256"] == digest(SCORES),
        "different supporting evidence",
    )
    require(
        record["checkpoint"] == archive["model"]
        and record["snapshot"] == archive["snapshot"]
        and record["release_commit"] == scores["release_commit"],
        "different source identity",
    )
    for field in (
        "example_sha256",
        "binary_sha256",
        "collector_sha256",
        "reference_driver_sha256",
        "config_sha256",
    ):
        value = record[field]
        require(
            isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
            "invalid artifact identity",
        )
    require(
        record["prompt_sha256"] == archive["prefix"][-1]["sha256"] == scores["prompt_sha256"]
        and record["shared_input_sha256"] == token_hash(prompt + prefix),
        "different shared-prefix identity",
    )
    require(
        record["step"] == len(prefix)
        and record["shared_input_tokens"] == len(prompt) + len(prefix)
        and record["prefill_step_size"] == scores["prefill_step_size"],
        "different token schedule",
    )
    require(
        record["environment"]["mlx"] == scores["mlx"] and record["environment"]["mlx_lm"] == scores["mlx_lm"],
        "different reference libraries",
    )
    require(
        record["dimensions"] == [LAYERS, WIDTH]
        and record["head_group_size"] == GROUP
        and record["candidate_ids"] == list(CANDIDATES),
        "unsupported layout or candidate pair",
    )
    require(
        record["mlx_token_ids"] == prefix + [CANDIDATES[1]] and record["native_verdict"] == scores["verdict"],
        "instrumentation changed the continuation",
    )
    layers, heads = {}, {}
    for peer, expected in (("nuvec", "nuvec"), ("mlx_lm", "mlx_reference")):
        trace = record["observations"][peer]
        require(trace["logits"] == scores[expected]["logits"], "instrumentation changed observed scores")
        layers[peer] = bf16(trace["blocks"], LAYERS * WIDTH)
        heads[peer] = bf16(trace["head"], WIDTH)
    metrics = []
    for layer in range(LAYERS):
        span = slice(layer * WIDTH, (layer + 1) * WIDTH)
        metrics.append(compare_rows(layers["nuvec"][span], layers["mlx_lm"][span]))
    require(len(record["affine_rows"]) == 2, "wrong number of output rows")
    high = {peer: [] for peer in heads}
    for row in record["affine_rows"]:
        codes = raw(row["weight"], WIDTH)
        scales = bf16(row["scales"], WIDTH // GROUP)
        biases = bf16(row["biases"], WIDTH // GROUP)
        weights = [q * scales[i // GROUP] + biases[i // GROUP] for i, q in enumerate(codes)]
        for peer, hidden in heads.items():
            high[peer].append(math.fsum(h * w for h, w in zip(hidden, weights, strict=True)))
    return {
        "first_unequal_block": next((i for i, m in enumerate(metrics) if m["unequal"]), None),
        "blocks": metrics,
        "head_input": compare_rows(heads["nuvec"], heads["mlx_lm"]),
        "binary64_logits": high,
        "binary64_rounded_to_bf16": {e: list(map(round_bf16, x)) for e, x in high.items()},
        "binary64_margin_second_minus_first": {e: x[1] - x[0] for e, x in high.items()},
    }


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def assemble(model, binary, ref_capture, native_capture):
    archive, scores, prompt, prefix = workload()
    ref, rows, ids, env = ref_capture
    observed, verdict = native_capture
    record = {
        "protocol": "nuvec-decode-layer-trace-v1",
        "checkpoint": archive["model"],
        "snapshot": model.name,
        "release_commit": scores["release_commit"],
        "confirmation_sha256": digest(CONFIRMATION),
        "scores_sha256": digest(SCORES),
        "config_sha256": digest(model / "config.json"),
        "example_sha256": digest(ROOT / "crates/nuvec-lm/examples/greedy_parity.rs"),
        "binary_sha256": digest(binary),
        "reference_driver_sha256": digest(ROOT / "scripts/greedy_reference.py"),
        "collector_sha256": digest(Path(__file__)),
        "environment": env,
        "step": len(prefix),
        "prefill_step_size": 2048,
        "prompt_sha256": token_hash(prompt),
        "shared_input_sha256": token_hash(prompt + prefix),
        "shared_input_tokens": len(prompt) + len(prefix),
        "dimensions": [LAYERS, WIDTH],
        "head_group_size": GROUP,
        "candidate_ids": list(CANDIDATES),
        "mlx_token_ids": ids,
        "native_verdict": verdict,
        "observations": {"nuvec": observed, "mlx_lm": ref},
        "affine_rows": rows,
    }
    record["summary"] = evaluate(record)
    return record


def collect(model, tmp):
    import gc

    import mlx.core as mx

    _, scores, prompt, prefix = workload()
    require(
        model.is_dir() and model.name == scores["snapshot"], "provide the exact cached snapshot directory"
    )
    require(
        release_commit("v0.16.0") == scores["release_commit"], "local tag differs from the measured release"
    )
    example = Path("crates/nuvec-lm/examples/greedy_parity.rs")
    target = tmp / "build"
    with checkout(scores["release_commit"]) as tree:
        shutil.copyfile(ROOT / example, tree / example)
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "-p",
                "nuvec-lm",
                "--example",
                "greedy_parity",
                "--target-dir",
                target,
            ],
            cwd=tree,
            check=True,
        )
    binary = target / "release/examples/greedy_parity"
    ref = reference(model, prompt, len(prefix), tmp)
    gc.collect()
    mx.clear_cache()
    return assemble(model, binary, ref, native(model, binary, len(prefix), tmp))


def verify(record):
    require(evaluate(record) == record["summary"], "recorded summary differs from raw values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", type=Path, help="verify a trace offline")
    modes.add_argument("--out", type=Path, help="collect into a new JSON file")
    parser.add_argument("--model", type=Path, help="exact local checkpoint snapshot directory")
    args = parser.parse_args()
    if args.check:
        require(
            args.model is None and args.check.stat().st_size <= 2_000_000, "expected a bounded offline trace"
        )
        data = json.loads(args.check.read_bytes())
        verify(data)
    else:
        require(args.model is not None, "collection requires --model")
        require(not args.out.exists(), "select a fresh output path")
        from bench_parity import write_atomic

        with tempfile.TemporaryDirectory() as name:
            data = collect(args.model.resolve(), Path(name))
        write_atomic(args.out, data)
    print(json.dumps({k: v for k, v in data["summary"].items() if k != "blocks"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        sys.exit(f"layer trace: {error}")
