# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""Compare two frozen Nuvec trainers and mlx-lm on the archived 30B routed training recipe."""

import argparse
import itertools
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import training_capacity as capacity

PEERS = ("baseline", "candidate", "mlx")
ORDERS = tuple(itertools.permutations(PEERS))
BASE_LENGTH = 128
GROUPED_LENGTH = 256
BUDGET = 18 * (1 << 30)
SNAPSHOT = "d388dead1515f5e085ef7a0431dd8fadf0886c57"
HOST_FIELDS = ("chip", "memory_bytes", "macos", "mlx", "mlx_lm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def workload(archive, length):
    cells = capacity.checked_report(archive)
    expected_lengths = [BASE_LENGTH] if length == BASE_LENGTH else [GROUPED_LENGTH, 512]
    recipe = archive["recipe"]
    require(
        recipe["snapshot"] == SNAPSHOT
        and recipe.get("routed_b")
        and recipe["last_layers"] == 1
        and archive["lengths"] == expected_lengths
        and len([c for c in cells if c["length"] == length]) == 4,
        "expected the archived routed training workload",
    )


def cell_for(archive, report, peer, checkpoint):
    engine = "mlx" if peer == "mlx" else "nuvec"
    length = report.get("length", BASE_LENGTH)
    cell = next(
        c
        for c in archive["cells"]
        if c["engine"] == engine and c["checkpoint"] is checkpoint and c["length"] == length
    )
    return dict(
        cell, run=capacity.identity([report["host"], report["workers"][peer], peer, cell["workload"]])
    )


def speed(sample):
    return sum(sample["tokens_per_step"][1:]) / math.fsum(sample["seconds"][1:])


def validate(report, archive):
    grouped = report["schema"] == "nuvec-routed-backward-v2"
    if grouped:
        require(report.get("length") == GROUPED_LENGTH and report.get("budget_bytes") == BUDGET, "incorrect capacity gate")
        require(report["workers"]["baseline"] == archive["host"]["binary_sha256"], "control differs from archive")
    else:
        require(report["schema"] == "nuvec-routed-backward-v1" and "length" not in report, "unknown campaign")
    workload(archive, GROUPED_LENGTH if grouped else BASE_LENGTH)
    require(
        report["recipe"] == archive["recipe"],
        "different training recipe",
    )
    require(re.fullmatch(r"[a-f0-9]{64}", report["collector_sha256"]), "invalid collector identity")
    require(report["host"] == {k: archive["host"][k] for k in HOST_FIELDS}, "different host or runtime")
    require(
        set(report["workers"]) == set(PEERS)
        and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in report["workers"].values())
        and report["workers"]["candidate"] != report["workers"]["baseline"],
        "invalid worker identities",
    )
    require(len(report["sessions"]) == 12 and len(report["confirmations"]) == 2, "incomplete matrix")
    summary = []
    for checkpoint in (False, True):
        sessions = [s for s in report["sessions"] if s["checkpoint"] is checkpoint]
        observed = {peer: [] for peer in PEERS}
        errors = {"baseline": [], "candidate": []}
        seen = set()
        for session in sessions:
            peers = tuple(t["peer"] for t in session["trials"])
            require(peers in ORDERS and peers not in seen, "missing or repeated engine order")
            seen.add(peers)
            pair = {}
            for sample in session["trials"]:
                peer = sample["peer"]
                cell = cell_for(archive, report, peer, checkpoint)
                require(
                    sample["number"] == ORDERS.index(peers) + 1 and capacity.valid_trial(sample, cell),
                    "invalid timed trial or independent worker identity",
                )
                observed[peer].append(sample)
                pair[peer] = sample
            for peer, differences in errors.items():
                differences.extend(
                    abs(a - b) / max(abs(b), 1e-12)
                    for a, b in zip(pair[peer]["losses"], pair["mlx"]["losses"])
                )
        require(seen == set(ORDERS), "missing process orders")
        checks = [t for t in report["confirmations"] if t["checkpoint"] is checkpoint]
        require(
            len(checks) == 1
            and checks[0]["number"] == 7
            and checks[0]["peer"] == "candidate"
            and capacity.valid_trial(checks[0], cell_for(archive, report, "candidate", checkpoint)),
            "invalid candidate confirmation",
        )
        rates = {p: statistics.median(speed(s) for s in rows) for p, rows in observed.items()}
        peaks = {p: max(s["peak_bytes"] for s in rows) for p, rows in observed.items()}
        saved = peaks["baseline"] - peaks["candidate"]
        ratio = rates["candidate"] / rates["baseline"]
        confirmed = checks[0]["peak_bytes"] <= peaks["baseline"] - (1 << 30)
        memory_gate = saved >= 1 << 30 and confirmed
        if grouped:
            memory_gate = max(peaks["candidate"], checks[0]["peak_bytes"]) <= BUDGET
        confirmation_errors = [
            abs(a - b) / max(abs(b), 1e-12) for a, b in zip(checks[0]["losses"], observed["mlx"][0]["losses"])
        ]
        passed_loss = (
            all(max(e) <= 0.02 and statistics.mean(e) <= 0.01 for e in errors.values())
            and max(confirmation_errors) <= 0.02
            and statistics.mean(confirmation_errors) <= 0.01
        )
        summary.append(
            {
                "checkpoint": checkpoint,
                "trained_tokens_per_second": rates,
                "peak_bytes": peaks,
                "bytes_saved": saved,
                "relative_rate": ratio,
                "max_relative_loss": {p: max(e) for p, e in errors.items()},
                "mean_relative_loss": {p: statistics.mean(e) for p, e in errors.items()},
                "confirmation_peak": checks[0]["peak_bytes"],
                "qualified": memory_gate and ratio >= 0.97 and passed_loss,
            }
        )
    return summary


def collect(args, archive, work):
    length = args.length
    workload(archive, length)
    src = args.model
    recipe = archive["recipe"]
    host = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "macos": platform.mac_ver()[0],
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
    }
    require(host == {k: archive["host"][k] for k in HOST_FIELDS}, "host or runtime differs from archive")
    require(
        src.name == recipe["snapshot"]
        and capacity.digest(src / "config.json") == recipe["config_sha256"]
        and {p.name: capacity.digest(p) for p in src.glob("*.safetensors")} == recipe["shards"],
        "different checkpoint or shards",
    )
    layers, _, ids = capacity.prepare_inputs(
        SimpleNamespace(num_layers=None, corpus=args.corpus),
        src,
        json.loads((src / "config.json").read_bytes()),
        [length],
        recipe,
    )
    batch = work / "tokens.json"
    batch.write_text(json.dumps(capacity.make_batch(length, 0, ids)))
    require(
        all(c["tokens_sha256"] == capacity.digest(batch) for c in archive["cells"] if c["length"] == length),
        "different training tokens",
    )
    bins = {p: Path(shutil.copy2(getattr(args, p), work / p)) for p in ("baseline", "candidate")}
    driver = Path(capacity.__file__)
    adapter = work / "initial.safetensors"
    subprocess.run([sys.executable, driver, "init", src, "-", adapter, "-", "off", str(layers)], check=True)
    require(
        capacity.digest(adapter) == recipe["adapter_sha256"]
        and capacity.routed_factors(adapter) == recipe["routed_b"],
        "different starting adapter",
    )
    report = {
        "schema": "nuvec-routed-backward-v1",
        "archive_sha256": capacity.digest(args.archive),
        "collector_sha256": capacity.digest(Path(__file__)),
        "recipe": recipe,
        "host": host,
        "workers": {**{p: capacity.digest(b) for p, b in bins.items()}, "mlx": capacity.digest(driver)},
        "sessions": [],
        "confirmations": [],
    }
    if length == GROUPED_LENGTH:
        report.update(schema="nuvec-routed-backward-v2", length=length, budget_bytes=BUDGET)
    require(report["workers"]["baseline"] != report["workers"]["candidate"], "identical comparison binaries")
    if length == GROUPED_LENGTH:
        require(report["workers"]["baseline"] == archive["host"]["binary_sha256"], "control differs from archive")

    def trial(peer, checkpoint, n):
        c = cell_for(archive, report, peer, checkpoint)
        s = capacity.trial(c, src, batch, adapter, bins.get(peer), layers, n)
        require(capacity.valid_trial(s, c), f"invalid {peer} trial {n}: {s}")
        return dict(s, peer=peer)

    for n, order in enumerate(ORDERS, 1):
        for checkpoint in (False, True) if n % 2 else (True, False):
            print(f"Order {n}/6, checkpoint {checkpoint}: {' → '.join(order)}", flush=True)
            samples = [trial(peer, checkpoint, n) for peer in order]
            report["sessions"].append({"checkpoint": checkpoint, "trials": samples})
    report["confirmations"] = [dict(trial("candidate", ck, 7), checkpoint=ck) for ck in (False, True)]
    report["summary"] = validate(report, archive)
    return report


def project_capacity(report, archive, source):
    """Translate the three balanced rotations and the independent confirmation to the public format."""
    require(report["schema"] == "nuvec-routed-backward-v2", "expected a grouped 256-token campaign")
    require(validate(report, archive) == report["summary"], "recorded summary differs")
    host = dict(
        report["host"], nuvec_base_commit="unreported (prebuilt executable)",
        binary_sha256=report["workers"]["candidate"], driver_sha256=report["workers"]["mlx"],
    )
    run = capacity.identity([host, report["recipe"]])
    orders = [1, 4, 5]
    cells = []
    for original in archive["cells"]:
        if original["length"] != report["length"]:
            continue
        cell = {k: v for k, v in original.items() if k not in ("matched_loss", "trials")}
        peer = "candidate" if cell["engine"] == "nuvec" else "mlx"
        raw = {
            s["number"]: s for group in report["sessions"] if group["checkpoint"] is cell["checkpoint"]
            for s in group["trials"] if s["peer"] == peer
        }
        cell.update(run=run, trials=[project_trial(raw[order], run, n) for n, order in enumerate(orders, 1)])
        cells.append(cell)
    for ours in (c for c in cells if c["engine"] == "nuvec"):
        peer = next(c for c in cells if c["engine"] == "mlx" and c["workload"] == ours["workload"])
        ours["matched_loss"] = capacity.compare_losses(ours, peer)
    selection = {peer: capacity.select(cells, BUDGET, peer) for peer in ("nuvec", "mlx")}
    projected = {
        "schema": "nuvec-training-capacity-v2",
        "projection": {"source": source.name, "sha256": capacity.digest(source), "orders": orders,
                       "selection": "Three preselected rotations. Each engine occupies every position once per mode."},
        "host": host, "recipe": report["recipe"], "lengths": [report["length"]], "budget_bytes": BUDGET,
        "cells": cells, "selection": selection, "comparison": capacity.loss_gate(cells),
    }
    if choice := selection["nuvec"]:
        raw = next(c for c in report["confirmations"] if c["checkpoint"] is choice["checkpoint"])
        projected["confirmation"] = dict(project_trial(raw, run, 4), length=report["length"],
                                         checkpoint=choice["checkpoint"], fits=raw["peak_bytes"] <= BUDGET)
    capacity.checked_report(projected)
    return projected


def project_trial(sample, run, number):
    fields = {k: v for k, v in sample.items() if k not in ("peer", "checkpoint")}
    return dict(fields, run=run, source_number=sample["number"], number=number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="published training capacity report with matching length")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="collect physical trials into a new file")
    mode.add_argument("--check", type=Path, help="verify a saved comparison with standard-library Python")
    parser.add_argument("--length", type=int, choices=(BASE_LENGTH, GROUPED_LENGTH), default=BASE_LENGTH)
    parser.add_argument("--capacity-out", type=Path, help="write the balanced 256-token public capacity report")
    for flag in ("baseline", "candidate", "model", "corpus"):
        parser.add_argument("--" + flag, type=Path)
    args = parser.parse_args()
    archive = json.loads(args.archive.read_bytes())
    if args.check:
        report = json.loads(args.check.read_bytes())
        require(report["archive_sha256"] == capacity.digest(args.archive), "different archive")
        require(report["summary"] == validate(report, archive), "recorded summary differs")
    else:
        require(
            all((args.baseline, args.candidate, args.model, args.corpus)),
            "supply both binaries, model and corpus",
        )
        require(not args.out.exists(), "choose a new output file")
        require(
            sys.platform == "darwin" and platform.machine() == "arm64",
            "collection needs an Apple Silicon Mac",
        )
        require(
            not any(
                os.environ.get(k, "0") != "0"
                for k in ("NUVEC_PROFILE", "MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")
            ),
            "disable GPU diagnostics for the timed trials",
        )
        with tempfile.TemporaryDirectory() as d:
            report = collect(args, archive, Path(d))
        capacity.write_report(args.out, report)
    if args.capacity_out:
        require(not args.capacity_out.exists(), "choose a new capacity output file")
        capacity.write_report(args.capacity_out, project_capacity(report, archive, args.check or args.out))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, StopIteration, subprocess.SubprocessError) as error:
        sys.exit(f"routed backward comparison: {error}")
