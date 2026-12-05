# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""Confirm one archived decode cell on a Mac, or check a saved confirmation offline."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from release_evidence import digest, replay_driver

ENGINES = ("tag", "working", "mlx_lm")
HOST_FIELDS = (
    "machine",
    "chip",
    "cpu_cores",
    "gpu_cores",
    "memory_bytes",
    "macos",
    "sdk",
    "power",
    "rust",
    "mlx",
    "mlx_lm",
    "python",
)
PROTOCOL = "nuvec-paired-decode-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_hash(ids):
    require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), "invalid token IDs")
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def workload(quick, model, repeat):
    setting = quick["settings"]
    require(
        setting["tier"] == "quick" and setting["decode_eos"] == "ignored", "expected quick greedy cohort"
    )
    env = quick["environment"]
    require(env["nuvec"]["dirty"] is False, "expected a clean tagged build")
    require(re.fullmatch(r"[a-f0-9]{40}", env["nuvec"]["commit"]), "invalid archived commit")
    require(setting["baseline"]["ref"] == "v" + env["nuvec"]["version"], "expected a named release tag")
    require(setting["gates"]["gate"] == 0.98, "unexpected MLX throughput target")
    require(setting["baseline"]["commit"] == env["nuvec"]["commit"], "tag commit differs")
    cells = next((m for m in quick["models"] if m["id"] == model and m["status"] == "ok"), None)
    require(cells is not None, "checkpoint missing from archive")
    require(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*/[a-zA-Z0-9][a-zA-Z0-9_.-]*", model)
        and re.fullmatch(r"[a-f0-9]{40}", cells["snapshot"]),
        "invalid cached repository or revision",
    )
    repeats = setting["legacy_repeats"]
    require(repeat in repeats and len(repeats) == len(set(repeats)), "unknown or duplicate repeat")
    prefix = []
    for r in repeats[: repeats.index(repeat) + 1]:
        (row,) = [c for c in cells["decode"] if c["repeats"] == r]
        p = row["prompt_sha256"]["mlx_lm"]
        n = row["prompt_tokens"]["mlx_lm"]
        require(
            p == row["prompt_sha256"]["nuvec"] and re.fullmatch(r"[a-f0-9]{64}", p), "archive ID mismatch"
        )
        require(n == row["prompt_tokens"]["nuvec"] and n > 0, "archive length mismatch")
        prefix.append({"repeats": r, "prompt_tokens": n, "sha256": p})
    return cells["snapshot"], prefix


def evaluate(quick, data):
    """Validate identities, matched work and coverage before computing a result."""
    require(data["protocol"] == PROTOCOL, "unknown confirmation protocol")
    snapshot, prefix = workload(quick, data["model"], data["repeats"])
    require(data["snapshot"] == snapshot and data["prefix"] == prefix, "different workload")
    env = quick["environment"]
    for field in HOST_FIELDS:
        require(data["environment"][field] == env[field], f"host differs on {field}")
    require(data["build_flags"] == env["build_flags"], "build flags differ")
    require(data["driver_sha256"] == env["driver_sha256"], "quick benchmark driver differs")
    require(data["probe_sha256"] == env["probe_sha256"], "tokenizer probe differs")
    for e in ENGINES:
        ids = data["prompt_ids"][e]
        require(len(ids) == len(prefix), "missing tokenized prefix input")
        for values, expected in zip(ids, prefix):
            require(
                len(values) == expected["prompt_tokens"] and token_hash(values) == expected["sha256"],
                f"{e} prompt IDs changed",
            )
    builds = data["builds"]
    require(builds["tag"]["commit"] == env["nuvec"]["commit"], "clean source mismatch")
    working = data["environment"]["nuvec"]
    require(
        re.fullmatch(r"[a-f0-9]{40}", builds["working"]["commit"])
        and builds["working"]["commit"] == working["commit"]
        and type(working["dirty"]) is bool,
        "working source mismatch",
    )
    require(
        builds["tag"]["archive_binary_sha256"] == env["nuvec"]["binary_sha256"], "archive binary mismatch"
    )
    for sha in [
        builds["working"]["source_sha256"],
        builds["tag"]["binary_sha256"],
        builds["working"]["binary_sha256"],
        data["confirmation_sha256"],
    ]:
        require(isinstance(sha, str) and re.fullmatch(r"[a-f0-9]{64}", sha), "missing build identity")
    budget, count = (quick["settings"][k] for k in ("max_tokens", "runs_per_pass"))
    require(
        type(budget) is int and budget >= 2 and type(count) is int and count > 0,
        "invalid archive run counts",
    )
    orders = set(itertools.permutations(ENGINES))
    observed = {e: [] for e in ENGINES}
    ratios = {e: [] for e in ENGINES[:-1]}
    for index, trial in enumerate(data["trials"]):
        order = tuple(t["engine"] for t in trial)
        require(order in orders, "missing or repeated engine order")
        orders.remove(order)
        middle = {}
        for peer in trial:
            e = peer["engine"]
            require(
                peer["triplet"] == index + 1
                and peer["worker_sha256"]
                == (data["driver_sha256"] if e == "mlx_lm" else builds[e]["binary_sha256"]),
                "different worker identity",
            )
            samples = peer["samples"]
            expected = [r for r in prefix for _ in range(count)]
            require(len(samples) == len(expected), "wrong number of samples")
            rates = []
            for row, wanted in zip(samples, expected):
                require(
                    row["tokens"] == budget
                    and all(row[k] == wanted[k] for k in ("repeats", "prompt_tokens")),
                    "wrong decoded budget or prompt",
                )
                rate, seconds = row["decode"], row["decode_s"]
                require(
                    all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (rate, seconds)),
                    "invalid decode timing",
                )
                # The Rust worker rounds seconds to four decimals and rates to two.
                require(
                    abs(seconds * rate - (budget - 1)) <= 0.00006 * rate + 0.006 * seconds,
                    "inconsistent token rate",
                )
                if row["repeats"] == data["repeats"]:
                    rates.append(rate)
            observed[e].extend(rates)
            middle[e] = statistics.median(rates)
        for e, paired in ratios.items():
            paired.append(middle[e] / middle["mlx_lm"])
    require(not orders, "incomplete six-order confirmation")
    outputs = data["continuations"]
    for e in ENGINES:
        require(len(outputs[e]) == budget, "short untimed continuation")
        token_hash(outputs[e])

    def divergence(a, b):
        return next((i for i, (x, y) in enumerate(zip(outputs[a], outputs[b])) if x != y), None)

    medians = {e: statistics.median(v) for e, v in observed.items()}
    result = {}
    gate = quick["settings"]["gates"]["gate"]
    for e, paired in ratios.items():
        ratio = medians[e] / medians["mlx_lm"]
        misses = sum(x < gate for x in paired)
        result[e] = {
            "median_ratio": ratio,
            "triplet_ratios": paired,
            "triplets_below_target": misses,
            "reproduced_miss": ratio < gate and misses >= 5,
            "first_divergence_from_mlx": divergence(e, "mlx_lm"),
        }
    return {
        "tag_binary_matches_archive": builds["tag"]["binary_sha256"] == builds["tag"]["archive_binary_sha256"],
        "median_tok_s": medians,
        "vs_mlx_lm": result,
        "working_tag_first_divergence": divergence("working", "tag"),
    }


def collect(quick, data, tmp):
    import bench_parity as parity
    from confirm_warm_load import ORDERS

    original = quick["environment"]
    snapshot, prefix = workload(quick, data["model"], data["repeats"])
    from release_evidence import release_commit

    require(
        release_commit(quick["settings"]["baseline"]["ref"]) == original["nuvec"]["commit"],
        "local tag differs from archived commit",
    )
    snap = parity.snapshot(data["model"], snapshot)
    require(snap is not None, "pinned checkpoint is missing from the local cache")
    driver = replay_driver(original["driver_sha256"], tmp)
    probe_source = parity.ROOT / "crates/nuvec-lm/examples/bench_prompt_ids.rs"
    data.update(
        protocol=PROTOCOL,
        snapshot=snapshot,
        prefix=prefix,
        environment=parity.environment(None),
        driver_sha256=digest(driver),
        probe_sha256=digest(probe_source),
        confirmation_sha256=digest(Path(__file__)),
        build_flags=parity.build_flags(),
    )
    require(all(data["environment"][k] == original[k] for k in HOST_FIELDS), "host differs from archive")
    require(
        data["build_flags"] == original["build_flags"]
        and data["driver_sha256"] == original["driver_sha256"]
        and data["probe_sha256"] == original["probe_sha256"],
        "benchmark tools or flags differ from archive",
    )
    repeat_args = [str(x["repeats"]) for x in prefix]
    reps = ",".join(repeat_args)
    count = str(quick["settings"]["runs_per_pass"])
    budget = str(quick["settings"]["max_tokens"])
    worker = [sys.executable, str(driver), "--mlx-worker"]
    child_env = {**os.environ, "HF_HUB_OFFLINE": "1"}

    def invoke(cmd):
        result = subprocess.run(
            cmd, env=child_env, capture_output=True, text=True, timeout=600, check=False
        )
        if result.returncode:
            raise ValueError(f"{Path(cmd[0]).name} failed ({result.returncode}): {result.stderr[-1500:]}")
        return result.stdout

    (mlx_ids,) = parity.lines(invoke([*worker, "ids", snap, tmp / "ids", "2048"]))
    data["prompt_ids"] = {"mlx_lm": mlx_ids["decode_ids"][: len(prefix)]}
    commands = {"mlx_lm": [*worker, "decode", snap, reps, count]}
    builds = {}
    for e, ref in [("tag", quick["settings"]["baseline"]["commit"]), ("working", None)]:
        source_before = parity.source_identity() if ref is None else ref
        if ref:
            path, _ = parity.build(ref)
        else:
            # Compile the disposable working tree in its own target directory. Its
            # Rust binary and Metal library must come from the same source revision.
            target = tmp / "working-build"
            subprocess.run(
                ["cargo", "build", "--locked", "--release", "-q", "-p", "nuvec-lm",
                 "--example", "bench", "--example", "bench_prompt_ids", "--target-dir", target],
                cwd=parity.ROOT, check=True,
            )
            path = target / "release" / "examples" / "bench"
        executable = Path(shutil.copy2(path, tmp / e))
        probe = path.parent / "bench_prompt_ids"
        data["prompt_ids"][e] = [
            json.loads(line)
            for line in invoke([probe, snap / "tokenizer.json", parity.TEXT, *repeat_args]).splitlines()
        ]
        require(
            ref or parity.source_identity() == source_before, "working source changed during compilation"
        )
        builds[e] = {"binary_sha256": digest(executable), "commit": ref or parity.git("rev-parse", "HEAD")}
        if ref:
            builds[e]["archive_binary_sha256"] = original["nuvec"]["binary_sha256"]
        else:
            builds[e]["source_sha256"] = source_before
        commands[e] = [
            executable,
            "--model",
            snap,
            "--text",
            parity.TEXT,
            "--repeats",
            reps,
            "--runs",
            count,
            "--max-tokens",
            budget,
            "--ignore-eos",
        ]
    for e in ENGINES:
        require(
            [token_hash(p) for p in data["prompt_ids"][e]] == [p["sha256"] for p in prefix],
            f"{e} prompt IDs differ from archive",
        )
    data.update(builds=builds, trials=[])
    for index, order in enumerate(ORDERS, 1):
        engines = [ENGINES[i] for i in order]
        print(f"Triplet {index}/6  {' → '.join(engines)}", flush=True)
        trial = []
        for e in engines:
            rows = parity.lines(invoke(commands[e]))
            trial.append(
                {
                    "engine": e,
                    "triplet": index,
                    "worker_sha256": data["driver_sha256"] if e == "mlx_lm" else builds[e]["binary_sha256"],
                    "samples": [
                        {k: row[k] for k in ("repeats", "prompt_tokens", "tokens", "decode_s", "decode")}
                        for row in rows
                    ],
                }
            )
        data["trials"].append(trial)

    corpus, gold = tmp / "prompt.json", tmp / "gold.json"
    corpus.write_text(json.dumps({"cases": [{"prompt": data["prompt_ids"]["mlx_lm"][-1]}]}))
    invoke(
        [
            sys.executable,
            str(parity.ROOT / "scripts/greedy_reference.py"),
            str(snap),
            "--prompts-from",
            corpus,
            "--tokens",
            budget,
            "--lengths",
            str(prefix[-1]["prompt_tokens"]),
            "--out",
            gold,
        ]
    )
    (reference,) = json.loads(gold.read_bytes())["cases"]
    require(reference["prompt"] == data["prompt_ids"]["mlx_lm"][-1], "untimed reference prompt changed")
    data["continuations"] = {"mlx_lm": reference["tokens"]}
    for e in ENGINES[:-1]:
        command = [
            tmp / e,
            "--model",
            snap,
            "--text",
            parity.TEXT,
            "--repeats",
            str(data["repeats"]),
            "--runs",
            "1",
            "--max-tokens",
            budget,
            "--ignore-eos",
            "--emit-ids",
        ]
        (row,) = parity.lines(invoke(command))
        data["continuations"][e] = row["ids"]
    data["summary"] = evaluate(quick, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quick", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--repeats", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    quick = json.loads(args.quick.read_bytes())
    if args.check:
        require(
            args.model is None and args.repeats is None,
            "--check reads the workload from the saved confirmation",
        )
        data = json.loads(args.check.read_bytes())
        require(data["quick_sha256"] == digest(args.quick), "different quick archive")
        require(data["summary"] == evaluate(quick, data), "summary differs from its observations")
    else:
        require(
            args.model and args.repeats and args.repeats > 0,
            "collection needs --model and positive --repeats",
        )
        require(args.out.resolve() != args.quick.resolve(), "use a distinct confirmation output file")
        import bench_parity as parity

        data = {"quick_sha256": digest(args.quick), "model": args.model, "repeats": args.repeats}
        with tempfile.TemporaryDirectory() as name:
            collect(quick, data, Path(name))
        parity.write_atomic(args.out, data)
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        sys.exit(f"decode confirmation: {error}")
