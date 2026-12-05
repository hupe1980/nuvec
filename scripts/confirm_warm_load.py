# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "jsonschema==4.23.0"]
# ///
"""Replay a quick record's warm load, balancing three engines over all six orders."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import bench_parity as parity
from release_evidence import digest, release_commit, replay_driver

ENGINES = ("candidate", "baseline", "mlx_lm")
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1))
METRICS = ("model_ready_s", "first_token_s")


def invoke(command):
    result = subprocess.run(
        command,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    (row,) = parity.lines(result.stdout)
    return row


def confirm(model, revision, peers, worker, temporary):
    snap = parity.snapshot(model, revision)
    if snap is None:
        raise ValueError(f"{model}: missing snapshot {revision}")
    invoke([*worker, "ids", str(snap), str(temporary), "2048"])
    first = temporary / "first-token.txt"
    (prompt,) = parity.read_ids(str(first))
    commands = {
        key: [
            peer,
            "--model",
            str(snap),
            "--text",
            parity.TEXT,
            "--phase",
            "load",
            "--first-token-ids",
            str(first),
        ]
        for key, peer in peers.items()
    }
    commands["mlx_lm"] = [*worker, "load", str(snap), str(first)]

    def sample(engine):
        row = invoke(commands[engine])
        if row.get("phase") != "load" or any(
            not math.isfinite(row[m]) or row[m] <= 0 for m in METRICS
        ):
            raise ValueError(f"{engine}: invalid load measurement {row}")
        return {key: row[key] for key in METRICS}

    for engine in ENGINES:
        sample(engine)
    trials = []
    for order in ORDERS:
        print(f"{model}: {' → '.join(ENGINES[i] for i in order)}", flush=True)
        trials.append([{"engine": ENGINES[i], **sample(ENGINES[i])} for i in order])
    summary = {}
    for key in METRICS:
        values = {
            e: [s[key] for t in trials for s in t if s["engine"] == e] for e in ENGINES
        }
        summary[key] = {
            "median_s": {e: statistics.median(v) for e, v in values.items()},
            "best_s": {e: min(v) for e, v in values.items()},
            "baseline_over_candidate_best": min(values["baseline"])
            / min(values["candidate"]),
            "baseline_over_candidate_median": statistics.median(values["baseline"])
            / statistics.median(values["candidate"]),
        }
    return {
        "model": model,
        "snapshot": revision,
        "first_token_prompt_ids": prompt,
        "priming_order": ENGINES,
        "trials": trials,
        "summary": summary,
    }


def measured_peers(candidate, baseline, working_binary):
    """Resolve the two native executables and verify both against the measured record."""
    peers = {}
    if working_binary is not None:
        if candidate["dirty"] is not True or candidate.get("build") != "cargo-release-default":
            raise ValueError("--working-binary requires a measured working-tree release build")
        if digest(working_binary) != candidate["binary_sha256"]:
            raise ValueError("candidate executable differs from quick record")
        if (release_commit(baseline["ref"]) != baseline["commit"]
                or candidate["binary_sha256"] == baseline["binary_sha256"]):
            raise ValueError("the quick record requires a distinct historical release control")
        peers["candidate"] = working_binary.resolve()
    else:
        if candidate["dirty"] is not False or candidate["commit"] == baseline["commit"]:
            raise ValueError("clean peers must be distinct; supply --working-binary for a working candidate")
        peers["candidate"], _ = parity.build(candidate["commit"])
    peers["baseline"], _ = parity.build(baseline["commit"])
    for engine, identity in (("candidate", candidate), ("baseline", baseline)):
        if digest(peers[engine]) != identity["binary_sha256"]:
            raise ValueError(f"{engine} executable differs from quick record")
    return peers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("model", nargs="+")
    parser.add_argument(
        "--working-binary", type=Path,
        help="frozen candidate executable from a working-tree quick record",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.record.read_bytes())
    original = record["environment"]
    candidate = original["nuvec"]
    baseline = record["settings"]["regression_baseline"]
    peers = measured_peers(candidate, baseline, args.working_binary)
    env = parity.environment(candidate["commit"])
    if args.working_binary is not None:
        env["nuvec"] = dict(candidate)
    for key in (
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
    ):
        if env[key] != original[key]:
            raise ValueError(f"quick record differs on {key}")
    revisions = {m["id"]: m["snapshot"] for m in record["models"] if m["status"] == "ok"}
    results = []
    with tempfile.TemporaryDirectory() as name:
        driver = replay_driver(original["driver_sha256"], Path(name))
        driver_sha256 = digest(driver)
        worker = [sys.executable, str(driver), "--mlx-worker"]
        for i, model in enumerate(args.model):
            results.append(
                confirm(model, revisions[model], peers, worker, Path(name) / str(i))
            )
    if any(digest(peers[k]) != peer["binary_sha256"]
           for k, peer in (("candidate", candidate), ("baseline", baseline))):
        raise ValueError("native executable changed during warm-load measurements")
    parity.write_atomic(
        args.out,
        {
            "protocol": "warm-load-all-six-orders-v1",
            "quick_sha256": digest(args.record),
            "benchmark_driver_sha256": driver_sha256,
            "confirmation_driver_sha256": digest(Path(__file__)),
            "environment": env,
            "candidate": candidate,
            "baseline": baseline,
            "models": results,
        },
    )


if __name__ == "__main__":
    main()
