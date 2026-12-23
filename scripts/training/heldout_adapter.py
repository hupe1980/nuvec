# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "safetensors==0.8.0", "numpy==2.5.5"]  # recorded
# ///
"""Measure the 30B adapter on three reserved Rust files, or verify its report offline."""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import training_capacity as capacity
from bench_lora import snapshot

ROOT = capacity.ROOT
ARCHIVE = ROOT / "site/static/experiments/moe-grouped-training-512-m4-pro.json"
REVISION = "84868caebcd2678149647016bc20ca76e832d365"
SOURCE_DIR = "crates/nuvec-lm/src/model"
FILES = ("gemma.rs", "prompt_cache.rs", "shard.rs")
WIDTH = 512
MATCH = 32
TOLERANCE = 0.01  # nats per target for every file and state
ENGINES = ("nuvec", "mlx")
STATES = ("base", "adapted")
COHORT_SHA256 = "bec7480132152631353513c8ae5f39d8198ed61b6c1aba79419f681714994032"
SCHEMA = "nuvec-heldout-adapter-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source(name):
    return subprocess.check_output(["git", "show", f"{REVISION}:{SOURCE_DIR}/{name}"], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def windows(ids, training):
    """Cover every next token once, preserving one context ID at each seam."""
    require(len(ids) >= 2, "held-out file needs at least two tokens")
    rows, offsets, excluded = [], [], []
    training_spans = {}
    for start in range(0, len(ids) - 1, WIDTH - 1):
        row = ids[start : start + WIDTH]
        n = min(MATCH, len(row))
        if n not in training_spans:
            training_spans[n] = {tuple(training[i : i + n]) for i in range(len(training) - n + 1)}
        shared = any(tuple(row[i : i + n]) in training_spans[n] for i in range(len(row) - n + 1))
        if shared:
            excluded.append(start)
        else:
            offsets.append(start)
            rows.append(row)
    require(rows, "all evaluation windows overlap the training text")
    return rows, offsets, excluded


def make_inputs(work, model, recipe):
    from tokenizers import Tokenizer

    tokenizer_file = model / "tokenizer.json"
    require(
        capacity.digest(tokenizer_file) == recipe["corpus"]["tokenizer_sha256"],
        "tokenizer differs from recipe",
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def encode(raw):
        return tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids

    train_text = source("mtp.rs")
    require(sha(train_text) == recipe["corpus"]["sha256"], "training text differs from recipe")
    train_ids = encode(train_text)
    require(len(train_ids) == recipe["corpus"]["tokens"], "training token count differs from recipe")
    training = work / "train.json"
    training.write_text(json.dumps(capacity.make_batch(WIDTH, 0, train_ids)))
    files = []
    for name in FILES:
        raw = source(name)
        ids = encode(raw)
        rows, offsets, excluded = windows(ids, train_ids)
        tokens = work / (name + ".json")
        tokens.write_text(json.dumps(rows))
        files.append(
            {
                "file": name,
                "source_sha256": sha(raw),
                "source_tokens": len(ids),
                "starts": offsets,
                "lengths": [len(r) for r in rows],
                "excluded_starts": excluded,
                "targets": sum(len(r) - 1 for r in rows),
                "batch_sha256": capacity.digest(tokens),
            }
        )
    return {
        "revision": REVISION,
        "train_batch_sha256": capacity.digest(training),
        "width": WIDTH,
        "stride": WIDTH - 1,
        "reject_shared_tokens": MATCH,
        "files": files,
    }


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def summarize(report):
    """Check all paired measurements before deciding which change the data support."""
    cohort = report["cohort"]
    require(
        capacity.identity(cohort) == COHORT_SHA256,
        "held-out cohort differs from the frozen files and windows",
    )
    weights = report["training"]["adapted"]
    observations = {}
    for row in report["observations"]:
        key = (row["file"], row["engine"], row["state"])
        require(key not in observations, "duplicate evaluation cell")
        observations[key] = row
    expected = {(name, engine, state) for name in FILES for engine in ENGINES for state in STATES}
    require(set(observations) == expected, "incomplete or unexpected evaluation cells")

    per_file = []
    totals = {engine: {state: [] for state in STATES} for engine in ENGINES}
    parity = True
    for f in cohort["files"]:
        means = {}
        for engine in ENGINES:
            means[engine] = {}
            for state in STATES:
                row = observations[f["file"], engine, state]
                require(
                    row["batch_sha256"] == f["batch_sha256"] and row["worker"] == report["workers"][engine],
                    "mixed token batch or evaluator identity",
                )
                require(row["adapter"] == (weights if state == "adapted" else None), "mixed adapter identity")
                count, nll = row["targets"], row["sum_nll"]
                require(type(count) is int and count == f["targets"], "wrong number of supervised targets")
                require(
                    finite(nll)
                    and nll >= 0
                    and finite(row["mean_nll"])
                    and math.isclose(nll / count, row["mean_nll"], rel_tol=1e-8, abs_tol=1e-12),
                    "invalid NLL total or mean",
                )
                means[engine][state] = nll / count
                totals[engine][state].append(nll)
            means[engine]["delta"] = means[engine]["adapted"] - means[engine]["base"]
        gap = max(abs(means["mlx"][s] - means["nuvec"][s]) for s in STATES)
        per_file.append(
            {"file": f["file"], "targets": f["targets"], "mean_nll": means, "max_engine_gap": gap}
        )
        parity &= gap <= TOLERANCE
    targets = sum(f["targets"] for f in cohort["files"])
    pooled = {e: {s: math.fsum(totals[e][s]) / targets for s in STATES} for e in ENGINES}
    for v in pooled.values():
        v["delta"] = v["adapted"] - v["base"]
    decision = "inconclusive"
    if parity and all(v["delta"] < 0 for v in pooled.values()):
        decision = "improved"
    elif parity and all(v["delta"] > 0 for v in pooled.values()):
        decision = "worse"
    return {
        "per_file": per_file,
        "targets": targets,
        "pooled_mean_nll": pooled,
        "parity": parity,
        "decision": decision,
    }


def checked(report):
    require(report["schema"] == SCHEMA, "unsupported held-out report")
    archive = json.loads(ARCHIVE.read_bytes())
    require(
        report["capacity_sha256"] == capacity.digest(ARCHIVE) and report["recipe"] == archive["recipe"],
        "capacity report or recipe differs",
    )
    expected = next(c for c in archive["cells"] if c["engine"] == "nuvec" and not c["checkpoint"])
    require(report["cohort"]["train_batch_sha256"] == expected["tokens_sha256"], "training windows differ")
    train = report["training"]
    require(
        train["checkpoint"] is False and train["initial_sha256"] == report["recipe"]["adapter_sha256"],
        "training checkpoint mode or initial adapter differs",
    )
    require(
        train["targets_per_step"] == [2044] * capacity.UPDATES
        and len(train["losses"]) == capacity.UPDATES
        and all(finite(v) and v > 0 for v in train["losses"]),
        "incomplete six-update training",
    )
    require(
        train["updated_expert_rows"] == archive["confirmation"]["updated_expert_rows"],
        "wrong trained experts",
    )
    require(
        all(
            math.isclose(a, b, rel_tol=0.01)
            for a, b in zip(train["losses"], archive["confirmation"]["losses"], strict=True)
        ),
        "training loss differs from the frozen six-step control",
    )
    for value in (
        train["worker"],
        train["adapted"]["weights_sha256"],
        train["adapted"]["config_sha256"],
        report["workers"]["nuvec"],
        report["workers"]["mlx"],
        report["collector_sha256"],
    ):
        require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "invalid artifact identity")
    require(train["adapted"]["weights_sha256"] != train["initial_sha256"], "adapter was unchanged")
    require(report["workers"]["mlx"] == report["collector_sha256"], "incorrect reference worker")
    require(
        report["host"]["mlx"] == "0.32.5" and report["host"]["mlx_lm"] == "0.32.2", "wrong reference versions"
    )
    result = summarize(report)
    require(report["summary"] == result, "published result differs from observations")
    return result


def adapter_identity(directory):
    return {
        "weights_sha256": capacity.digest(directory / "adapters.safetensors"),
        "config_sha256": capacity.digest(directory / "adapter_config.json"),
    }


def mlx_worker(model, files, adapter):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.tuner.trainer import default_loss

    lm, _ = load(str(model), adapter_path=str(adapter) if adapter else None)
    lm.eval()
    for path in files:
        sums = []
        targets = 0
        for row in json.loads(path.read_bytes()):
            # No padding: the upstream inclusive mask covers exactly len(row)-1 next tokens.
            ce, n = default_loss(lm, mx.array([row]), mx.array([[0, len(row) - 1]]))
            mx.eval(ce, n)
            count = n.item()
            require(count == len(row) - 1, "MLX counted a different set of targets")
            sums.append(float(ce.item()) * count)
            targets += count
        nll = math.fsum(sums)
        print(
            "EVAL "
            + json.dumps({"file": path.stem, "targets": targets, "sum_nll": nll, "mean_nll": nll / targets}),
            flush=True,
        )


def outputs(command, prefix):
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    require(process.returncode == 0, f"{Path(command[0]).name} failed: {process.stderr[-1500:]}")
    return [
        json.loads(line[len(prefix) :]) for line in process.stdout.splitlines() if line.startswith(prefix)
    ]


def write_once(path, report):
    """Make only a complete result visible and preserve any existing report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent) as temp:
        json.dump(report, temp, indent=2, allow_nan=False)
        temp.write("\n")
        temp.flush()
        os.link(temp.name, path)


def load_report(path):
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    require(len(raw) <= 1024 * 1024, "unexpectedly large held-out report")
    return json.loads(raw)


def publish_bundle(destination, adapted, report):
    """Expose the report last, after both verified adapter files are in place."""
    destination.mkdir()
    with ExitStack() as rollback:
        rollback.callback(destination.rmdir)
        for name in ("adapters.safetensors", "adapter_config.json"):
            target = destination / name
            os.link(adapted / name, target)
            rollback.callback(target.unlink)
        write_once(destination / "report.json", report)
        rollback.pop_all()


def collect(args):
    require(version("mlx") == "0.32.5" and version("mlx-lm") == "0.32.2", "use the pinned MLX environment")
    destination = args.bundle or args.out
    require(not os.path.lexists(destination), f"{destination} already exists; choose a fresh output path")
    if args.bundle:
        destination.parent.mkdir(parents=True, exist_ok=True)
    archive = json.loads(ARCHIVE.read_bytes())
    recipe = archive["recipe"]
    model = snapshot(args.model, recipe["snapshot"])
    require(
        model.name == recipe["snapshot"]
        and capacity.digest(model / "config.json") == recipe["config_sha256"],
        "checkpoint revision or configuration differs",
    )
    require(
        {p.name: capacity.digest(p) for p in model.glob("*.safetensors")} == recipe["shards"],
        "checkpoint shards differ",
    )
    if args.binary is None:
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "-p", "nuvec", "--bin", "nuvec"],
            cwd=ROOT,
            check=True,
        )
        args.binary = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release/nuvec"
    evaluator = args.binary.resolve()
    trainer = (args.trainer or args.binary).resolve()
    for path in (trainer, evaluator):
        require(
            path.is_file() and os.access(path, os.X_OK),
            f"build the release nuvec binary or supply its path: {path}",
        )
    # Stage a bundle on its destination volume so publication can link complete files.
    with tempfile.TemporaryDirectory(dir=destination.parent if args.bundle else None) as temp:
        work = Path(temp)
        cohort = make_inputs(work, model, recipe)
        require(capacity.identity(cohort) == COHORT_SHA256, "tokenization differs from the frozen cohort")
        initial = work / "initial.safetensors"
        if args.initial:
            shutil.copyfile(args.initial, initial)
        else:
            subprocess.run(
                [sys.executable, capacity.__file__, "init", model, "-", initial, "-", "off", "1"], check=True
            )
        require(capacity.digest(initial) == recipe["adapter_sha256"], "initial adapter differs")
        adapted = work / "trained"
        trainer_sha = capacity.digest(trainer)
        evaluator_sha = capacity.digest(evaluator)
        updates = outputs(
            [
                trainer,
                "lora",
                "--model",
                model,
                "--train",
                "--token-batch",
                work / "train.json",
                "--resume-adapter-file",
                initial,
                "--adapter-path",
                adapted,
                "--batch-size",
                "4",
                "--iters",
                "6",
                "--num-layers",
                "1",
                "--max-seq-length",
                "512",
                "--steps-per-report",
                "1",
            ],
            "REPORT ",
        )
        require([u["iteration"] for u in updates] == list(range(1, 7)), "missing training iterations")
        counts = [0, *(u["trained_tokens"] for u in updates)]
        state = adapter_identity(adapted)
        training = {
            "worker": trainer_sha,
            "initial_sha256": capacity.digest(initial),
            "adapted": state,
            "checkpoint": False,
            "updated_expert_rows": capacity.updated_rows(
                adapted / "adapters.safetensors", recipe["routed_b"]
            ),
            "targets_per_step": [b - a for a, b in itertools.pairwise(counts)],
            "losses": [u["train_loss"] for u in updates],
        }
        script_sha = capacity.digest(Path(__file__))
        workers = {"nuvec": evaluator_sha, "mlx": script_sha}
        report = {
            "schema": SCHEMA,
            "capacity_sha256": capacity.digest(ARCHIVE),
            "collector_sha256": script_sha,
            "recipe": recipe,
            "cohort": cohort,
            "training": training,
            "workers": workers,
            "observations": [],
            "host": {
                "chip": subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                ).strip(),
                "macos": platform.mac_ver()[0],
                "mlx": version("mlx"),
                "mlx_lm": version("mlx-lm"),
            },
        }
        files = [work / (name + ".json") for name in FILES]
        for role in STATES:
            applied = state if role == "adapted" else None
            args_adapter = ["--adapter-path", adapted] if applied else []
            print(f"Evaluating {role} on {len(files)} files", file=sys.stderr, flush=True)
            for engine in ENGINES:
                if engine == "nuvec":
                    rows = []
                    for path in files:
                        obs = outputs(
                            [
                                evaluator,
                                "lora",
                                "--model",
                                model,
                                "--test",
                                "--token-batch",
                                path,
                                "--batch-size",
                                "1",
                                "--max-seq-length",
                                "512",
                                *args_adapter,
                            ],
                            "EVAL ",
                        )
                        require(len(obs) == 1, "expected one native EVAL row per file")
                        rows.append(dict(obs[0], file=path.stem))
                else:
                    rows = outputs(
                        [sys.executable, __file__, "_mlx", "--model", model, *args_adapter, *files], "EVAL "
                    )
                require([r["file"] for r in rows] == list(FILES), "missing or reordered evaluation files")
                for path, row in zip(files, rows, strict=True):
                    report["observations"].append(
                        dict(
                            row,
                            batch_sha256=capacity.digest(path),
                            engine=engine,
                            state=role,
                            adapter=applied,
                            worker=workers[engine],
                        )
                    )
        require(
            trainer_sha == capacity.digest(trainer)
            and evaluator_sha == capacity.digest(evaluator)
            and adapter_identity(adapted) == state
            and capacity.digest(Path(__file__)) == script_sha,
            "worker, collector or adapter changed during collection",
        )
        report["summary"] = summarize(report)
        checked(report)
        if args.bundle:
            publish_bundle(destination, adapted, report)
        else:
            write_once(destination, report)
        return report["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser(
        "collect", help="train the fixed recipe and score base and adapter on the reserved files"
    )
    dest = run.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path, help="write the checked report to a new file")
    dest.add_argument(
        "--bundle", type=Path, help="keep the loadable adapter and report.json in a new directory"
    )
    run.add_argument("--model", help="local pinned checkpoint (detected in the cache by default)")
    run.add_argument(
        "--binary",
        type=Path,
        help="use an existing release nuvec binary as the evaluation worker (otherwise built automatically)",
    )
    run.add_argument("--trainer", type=Path, help="frozen training worker (defaults to --binary)")
    run.add_argument("--initial", type=Path, help="reuse an exact copy of the archived initialization")
    check = sub.add_parser("check", help="verify and summarize a published report without MLX or weights")
    check.add_argument("report", type=Path)
    if sys.argv[1:2] == ["_mlx"]:
        worker = argparse.ArgumentParser()
        worker.add_argument("--model", type=Path, required=True)
        worker.add_argument("--adapter-path", type=Path)
        worker.add_argument("files", nargs="+", type=Path)
        args = worker.parse_args(sys.argv[2:])
        mlx_worker(args.model, args.files, args.adapter_path)
        return
    args = parser.parse_args()
    try:
        if args.action == "check":
            summary = checked(load_report(args.report))
        else:
            summary = collect(args)
    except (OSError, KeyError, TypeError, OverflowError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"heldout-adapter: {error}\n")
    print("Mean negative log-likelihood in nats per target (lower is better)")
    print(
        f"{'File':16} {'Targets':>7} {'Nuvec base':>11} {'Nuvec adapted':>14} {'Nuvec change':>13} {'MLX change':>12}"
    )
    for row in summary["per_file"]:
        native = row["mean_nll"]["nuvec"]
        print(
            f"{row['file']:16} {row['targets']:7} {native['base']:11.6f} {native['adapted']:14.6f} "
            f"{native['delta']:+13.6f} {row['mean_nll']['mlx']['delta']:+12.6f}"
        )
    native, reference = (summary["pooled_mean_nll"][engine] for engine in ENGINES)
    print(
        f"{'Token-weighted':16} {summary['targets']:7} {native['base']:11.6f} {native['adapted']:14.6f} "
        f"{native['delta']:+13.6f} {reference['delta']:+12.6f}"
    )
    print(
        f"Held-out result: {summary['decision']}. Cross-engine agreement: "
        f"{'passed' if summary['parity'] else 'failed'} at {TOLERANCE:g} nats/target."
    )


if __name__ == "__main__":
    main()
