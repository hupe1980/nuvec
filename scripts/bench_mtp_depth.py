"""Measure exact native Qwen draft depths 0, 1 and 3 on one cached checkpoint."""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

from bench_exact_verify import PROMPTS, check_rounds
from bench_parity import ROOT, snapshot, source_identity, token_digest, write_atomic
from release_evidence import digest

MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
DEPTHS = (0, 1, 3)


def compare_mlx(model, prompt_ids, serial_ids, work):
    """Run the pinned independent greedy oracle outside all timed observations."""
    corpus = work / "code-prompt.json"
    reference = work / "mlx-output.json"
    corpus.write_text(json.dumps({"cases": [{"prompt": prompt_ids}]}))
    subprocess.run(["uv", "run", "--offline", "--python", "3.13",
                    str(ROOT / "scripts/greedy_reference.py"), str(model),
                    "--prompts-from", str(corpus), "--lengths", str(len(prompt_ids)),
                    "--tokens", str(len(serial_ids)), "--out", str(reference)], check=True)
    oracle = json.loads(reference.read_text())
    case, = oracle["cases"]
    ids = case["tokens"]
    if case["prompt"] != prompt_ids or len(ids) != len(serial_ids):
        raise ValueError("the MLX oracle did not replay the exact complete code workload")
    index = next((i for i, (a, b) in enumerate(zip(serial_ids, ids)) if a != b), None)
    return {"prompt": "code", "mlx": oracle["mlx"], "mlx_lm": oracle["mlx_lm"],
            "prefill_step_size": oracle["prefill_step_size"], "prompt_ids": prompt_ids,
            "mlx_ids": ids, "mlx_ids_sha256": token_digest(ids), "nuvec_ids_sha256": token_digest(serial_ids),
            "matched_prefix_tokens": len(ids) if index is None else index, "first_divergent_index": index,
            "mlx_top_two_at_first_divergence": None if index is None else case["top2"][index],
            "oracle_sha256": digest(ROOT / "scripts/greedy_reference.py")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="canonical target checkpoint ID")
    parser.add_argument("--model-dir", type=Path, help="local snapshot directory for the target")
    parser.add_argument("--mtp-weights", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    if args.tokens <= max(DEPTHS):
        parser.error("--tokens must permit a full depth-three verification")
    if os.getenv("NUVEC_PROFILE") == "1":
        parser.error("run timings with Metal dispatch profiling disabled")
    model = args.model_dir or snapshot(args.model)
    if not model or not args.mtp_weights.is_file():
        parser.error("supply a cached target and its extracted native MTP weights")
    index = model / "model.safetensors.index.json"
    if index.is_file():
        weights = set(json.loads(index.read_text())["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    if not all((model / name).is_file() for name in weights):
        parser.error("target snapshot is missing weight shards; use --model-dir for a full cached copy")
    if args.out.exists():
        parser.error("choose a new output file to preserve the previous measurement")
    subprocess.run(["cargo", "build", "--release", "--example", "bench", "--example", "bench_prompt_ids", "-p", "nuvec-lm"], cwd=ROOT, check=True)
    target = json.loads(subprocess.check_output(["cargo","metadata","--format-version","1","--no-deps"], cwd=ROOT))["target_directory"]
    prompts = {"code": PROMPTS["code"], "long_prose": (
        "During a clear night a garden cools as the soil radiates energy. Clouds and wind change the rate. " * 205
        + PROMPTS["natural"])}
    with tempfile.TemporaryDirectory() as tmp:
        examples = Path(target) / "release/examples"
        binary = Path(shutil.copy2(examples / "bench", Path(tmp) / "bench"))
        probe = Path(shutil.copy2(examples / "bench_prompt_ids", Path(tmp) / "probe"))
        tokenized = {name: json.loads(subprocess.check_output(
            [probe, model / "tokenizer.json", text, "1"], text=True)) for name, text in prompts.items()}
        report = {"schema": "nuvec-native-mtp-depth-v1", "model": args.model, "snapshot": model.name,
                  "head_sha256": digest(args.mtp_weights), "binary_sha256": digest(binary),
                  "config_sha256": digest(model / "config.json"), "tokenizer_sha256": digest(model / "tokenizer.json"),
                  "score_method": "Check every emitted ID, draft prefix, correction and aggregate against serial greedy decoding.",
                  "source": source_identity(), "macos": platform.mac_ver()[0],
                  "chip": subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"], text=True).strip(),
                  "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
                  "collector_sha256": digest(Path(__file__)),
                  "method": "Each fresh process warms one complete generation, then measures one complete generation. "
                            "Decode throughput excludes its first generated token. Peak includes mapped memory.",
                  "tokens": args.tokens, "row_exact": True, "ignore_eos": True, "status": "incomplete", "cells": []}
        for name, prompt in prompts.items():
            text_file = Path(tmp) / "prompt.txt"
            text_file.write_text(prompt)
            cell = {"prompt": name, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "prompt_tokens": len(tokenized[name]), "prompt_ids_sha256": token_digest(tokenized[name]),
                    "samples": [], "summary": {}}
            report["cells"].append(cell)
            reference = None
            for round_idx in range(3):
                order = DEPTHS[round_idx:] + DEPTHS[:round_idx]
                for depth in order:
                    cmd = [binary, "--model", model, "--text-file", text_file, "--max-tokens", str(args.tokens),
                           "--row-exact", "--ignore-eos", "--emit-ids", "--runs", "1", "--repeats", "1"]
                    if depth:
                        cmd += ["--drafter", "mtp", "--draft", str(depth), "--policy", "fixed",
                                "--mtp-weights", args.mtp_weights]
                    print(f"{name}, round {round_idx+1}, native MTP depth {depth}", flush=True)
                    output = subprocess.check_output(cmd, text=True)
                    sample, = [json.loads(line) for line in output.splitlines() if line.startswith('{"repeats"')]
                    sample.update(depth=depth, trial=round_idx+1)
                    cell["samples"].append(sample)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    write_atomic(args.out, report)
                    if sample["tokens"] != args.tokens or len(sample["ids"]) != args.tokens:
                        raise ValueError(f"incomplete output; see {args.out}")
                    if reference is None:
                        if depth != 0:
                            raise ValueError("the first observation must be plain greedy decoding")
                        reference = sample["ids"]
                        cell["serial_ids_sha256"] = token_digest(reference)
                    if sample["prompt_tokens"] != cell["prompt_tokens"]:
                        raise ValueError(f"prompt length changed; see {args.out}")
                    check_rounds(sample, reference, depth)
                    if any(not math.isfinite(sample[k]) or sample[k] <= 0
                           for k in ("decode", "ttft_s", "decode_s", "peak_bytes")):
                        raise ValueError(f"invalid measurement; see {args.out}")
            for depth in DEPTHS:
                rows = [r for r in cell["samples"] if r["depth"] == depth]
                cell["summary"][str(depth)] = {"median_decode_tok_s": statistics.median(r["decode"] for r in rows),
                                               "median_peak_bytes": statistics.median(r["peak_bytes"] for r in rows),
                                               "median_ttft_s": statistics.median(r["ttft_s"] for r in rows),
                                               "verifies": sum(r["verifies"] for r in rows),
                                               "accepted": sum(r["accepted"] for r in rows),
                                               "drafted": sum(r["drafted"] for r in rows)}
        code, _ = report["cells"]
        report["mlx_code_check"] = compare_mlx(model, tokenized["code"], code["samples"][0]["ids"], Path(tmp))
        report["status"] = "complete"
        write_atomic(args.out, report)


if __name__ == "__main__":
    main()
