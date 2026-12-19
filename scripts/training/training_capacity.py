"""Measure which fixed QLoRA workloads fit under an allocator byte budget on one Mac."""

import hashlib
import json
import math
import os
import platform
import re
import statistics
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKEN_SEED = 127
UPDATES = 6
TRIALS = (1, 2, 3)
CORPUS_WINDOWS = "first four consecutive windows, no added special tokens"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def valid_trial(t, cell):
    if not isinstance(t, dict) or t.get("status") != "complete" or any(
            t.get(k) != cell[k] for k in ("engine", "workload", "run")):
        return False
    if any(type(t.get(k)) is not int or t[k] <= 0 for k in ("peak_bytes", "rss_bytes")):
        return False
    expected = cell.get("routed_b", {})
    updated = t.get("updated_expert_rows", {})
    if (not isinstance(updated, dict) or updated.keys() != expected.keys()
            or any(type(updated[k]) is not int or not 1 <= updated[k] <= shape[0] for k, shape in expected.items())):
        return False
    for field in ("seconds", "losses", "tokens_per_step"):
        values = t.get(field)
        if not isinstance(values, list) or len(values) != UPDATES:
            return False
        if not all(type(x) in (float, int) and math.isfinite(x) for x in values):
            return False
    counts = t["tokens_per_step"]
    return (all(x > 0 for x in t["seconds"]) and all(type(x) is int for x in counts)
            and counts == [4 * (cell["length"] - 1)] * UPDATES)


def assess(cell):
    trials = cell.get("trials")
    if (type(cell.get("length")) is not int or cell["length"] < 2 or type(cell.get("checkpoint")) is not bool
            or not isinstance(cell.get("run"), str) or not cell["run"] or cell.get("engine") not in ("mlx", "nuvec")
            or not isinstance(cell.get("workload"), str) or not cell["workload"]
            or not isinstance(trials, list) or len(trials) != len(TRIALS)):
        return None
    if not all(valid_trial(t, cell) and type(t.get("number")) is int for t in trials):
        return None
    if sorted(t["number"] for t in trials) != list(TRIALS):
        return None
    rates = [sum(t["tokens_per_step"][1:]) / math.fsum(t["seconds"][1:]) for t in trials]
    if not all(math.isfinite(rate) and rate > 0 for rate in rates):
        return None
    return {"length": cell["length"], "checkpoint": cell["checkpoint"],
            "peak_bytes": max(t["peak_bytes"] for t in trials), "trained_tokens_per_second": statistics.median(rates)}


def checked_report(report):
    """Check run-level identities before returning cells eligible for offline selection."""
    if not isinstance(report, dict) or report.get("schema") != "nuvec-training-capacity-v2":
        raise ValueError("unrecognized training capacity report")
    if report.get("status") == "missing_prerequisite":
        raise ValueError(report["detail"])
    host, recipe = report.get("host"), report.get("recipe")
    for record, keys in [(host, ("chip", "memory_bytes", "macos", "mlx", "mlx_lm", "nuvec_base_commit",
                                "binary_sha256", "driver_sha256")),
                         (recipe, ("snapshot", "config_sha256", "shards", "adapter_sha256", "optimizer", "mask"))]:
        if not isinstance(record, dict) or not all(record.get(k) for k in keys):
            raise ValueError("incomplete host or training recipe identity")
    if (type(host["memory_bytes"]) is not int or host["memory_bytes"] <= 0
            or not isinstance(recipe["shards"], dict) or type(recipe.get("seed")) is not int
            or any(type(recipe.get(k)) not in (int, float) or not math.isfinite(recipe[k]) or recipe[k] <= 0
                   for k in ("rank", "last_layers", "learning_rate", "adapter_scale"))):
        raise ValueError("invalid host memory or training recipe")
    if (recipe.get("batch_size"), recipe.get("warmup_updates"), recipe.get("timed_updates")) != (4, 1, 5):
        raise ValueError("unexpected batch size or update schedule")
    if not isinstance(report.get("cells"), list):
        raise ValueError("missing training cells")
    lengths = report.get("lengths")
    if (not isinstance(lengths, list) or not lengths or not all(type(n) is int and n >= 2 for n in lengths)
            or len(set(lengths)) != len(lengths)):
        raise ValueError("invalid length matrix")
    if type(recipe["last_layers"]) is not int:
        raise ValueError("invalid trailing layer count")
    if "corpus" in recipe:
        corpus = recipe["corpus"]
        if (not isinstance(corpus, dict) or corpus.get("windows") != CORPUS_WINDOWS
                or type(corpus.get("tokens")) is not int or corpus["tokens"] < 4 * max(lengths)
                or any(not re.fullmatch(r"[a-f0-9]{64}", str(corpus.get(k, "")))
                       for k in ("sha256", "tokenizer_sha256"))):
            raise ValueError("invalid corpus identity")
    routed = recipe.get("routed_b", {})
    if (not isinstance(routed, dict) or any(not k.endswith(".lora_b") or not isinstance(shape, list)
                                            or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape)
                                            for k, shape in routed.items())):
        raise ValueError("invalid routed adapter identity")
    run_id = identity([host, recipe])
    seen = set()
    for cell in report["cells"]:
        if (not isinstance(cell, dict) or cell.get("engine") not in ("mlx", "nuvec")
                or type(cell.get("checkpoint")) is not bool or type(cell.get("length")) is not int
                or cell["length"] not in lengths or cell.get("routed_b", {}) != routed
                or cell.get("run") != run_id or not re.fullmatch(r"[a-f0-9]{64}", str(cell.get("tokens_sha256", "")))
                or cell.get("workload") != identity([recipe, cell["tokens_sha256"], cell["length"], cell["checkpoint"]])):
            raise ValueError("invalid cell or training workload identity")
        key = (cell["engine"], cell["length"], cell["checkpoint"])
        if key in seen:
            raise ValueError("duplicate training cell")
        seen.add(key)
    return report["cells"]


def outcome(cell, budget):
    measured = assess(cell)
    if measured:
        return "fits" if measured["peak_bytes"] <= budget else "over_budget"
    trials = cell.get("trials")
    if not isinstance(trials, list) or not all(isinstance(t, dict) for t in trials):
        return "incomplete"
    if (len(trials) == len(TRIALS) and all(type(t.get("number")) is int for t in trials)
            and {t["number"] for t in trials} == set(TRIALS)
            and all(t.get("status") == "allocation_failure" and all(t.get(k) == cell[k] for k in ("engine", "workload", "run"))
                    for t in trials)):
        return "allocation_failure"
    return "incomplete"


def select(cells, budget, engine):
    if type(budget) is not int or budget <= 0:
        raise ValueError("budget must be a positive number of bytes")
    eligible = []
    seen = set()
    for c in cells:
        if c["engine"] != engine:
            continue
        key = (c["length"], c["checkpoint"])
        if key in seen:
            raise ValueError(f"duplicate {engine} cell {key}")
        seen.add(key)
        result = assess(c)
        if result and result["peak_bytes"] <= budget:
            eligible.append(result)
    return max(eligible, default=None, key=lambda x: (
        x["length"], x["trained_tokens_per_second"], not x["checkpoint"]))


def compare_losses(ours, peer):
    if (ours.get("engine"), peer.get("engine")) != ("nuvec", "mlx") or any(
            ours.get(k) != peer.get(k) for k in ("run", "workload", "length", "checkpoint")):
        return None
    if not assess(ours) or not assess(peer):
        return None
    errors = []
    for a, b in zip(sorted(ours["trials"], key=lambda x: x["number"]),
                    sorted(peer["trials"], key=lambda x: x["number"])):
        for observed, expected in zip(a["losses"], b["losses"]):
            errors.append(abs(observed - expected) / max(abs(expected), 1e-12))
    return {"max_relative": max(errors), "mean_relative": statistics.mean(errors),
            "passed": max(errors) <= 0.02 and statistics.mean(errors) <= 0.01}


# Only the reference child imports MLX. Both engines consume identical saved token IDs
# and adapter bytes. A four-row corpus produces exactly one batch per epoch.
def mlx_child(action, model_path, batch_path, init_path, output, checkpoint, layers):
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import lora
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.utils import load

    model, tokenizer = load(model_path)
    if action == "init":
        from safetensors.numpy import save_file
        mx.random.seed(0)
        model.freeze()
        lora.linear_to_lora_layers(model, int(layers), lora.CONFIG_DEFAULTS["lora_parameters"])
        values = {k: np.array(v, dtype=np.float32) for k, v in sorted(tree_flatten(model.trainable_parameters()))}
        save_file(values, init_path)
        return
    rows = json.loads(Path(batch_path).read_text())

    class Tokens(list):
        def process(self, row):
            return row, 0

    class Report(TrainingCallback):
        def on_train_loss_report(self, info):
            data = dict(info, peak_bytes=int(mx.get_peak_memory()))
            print("REPORT " + json.dumps(data), flush=True)

    from types import SimpleNamespace
    args = dict(lora.CONFIG_DEFAULTS, num_layers=int(layers), batch_size=4, iters=UPDATES, steps_per_report=1,
                max_seq_length=len(rows[0]), adapter_path=output, resume_adapter_file=init_path,
                grad_checkpoint=checkpoint == "on")
    np.random.seed(0)
    lora.train_model(SimpleNamespace(**args), model, Tokens(rows), [], Report())


def make_batch(length, vocab, corpus_ids=None):
    if corpus_ids is not None:
        if len(corpus_ids) < 4 * length:
            raise ValueError(f"--corpus needs at least {4 * length} tokens for four {length}-token rows")
        return [corpus_ids[i * length:(i + 1) * length] for i in range(4)]
    import random
    # Uniform IDs exercise the real embedding, full vocabulary projection and all
    # optimizer updates. They are a capacity fixture, not an adaptation-quality corpus.
    rng = random.Random(TOKEN_SEED)
    return [[rng.randrange(vocab) for _ in range(length)] for _ in range(4)]


def prepare_inputs(args, snap, config, lengths, saved_recipe):
    """Validate the corpus and training depth before loading any weights."""
    layers = args.num_layers if args.num_layers is not None else (saved_recipe or {}).get("last_layers", 16)
    if not 1 <= layers <= config["num_hidden_layers"]:
        raise ValueError(f"--num-layers must be between 1 and {config['num_hidden_layers']}")
    if saved_recipe and layers != saved_recipe["last_layers"]:
        raise ValueError("--num-layers differs from the saved recipe")
    expected = (saved_recipe or {}).get("corpus")
    if saved_recipe and bool(args.corpus) != bool(expected):
        raise ValueError("replay requires the same --corpus setting as the saved recipe")
    if not args.corpus:
        return layers, None, None
    from tokenizers import Tokenizer

    source = args.corpus.read_bytes()
    tokenizer = (snap / "tokenizer.json").read_bytes()
    corpus = {"sha256": hashlib.sha256(source).hexdigest(),
              "tokenizer_sha256": hashlib.sha256(tokenizer).hexdigest(), "windows": CORPUS_WINDOWS}
    if expected and any(expected.get(k) != v for k, v in corpus.items()):
        raise ValueError("the corpus or tokenizer differs from the saved recipe")
    ids = Tokenizer.from_str(tokenizer.decode()).encode(source.decode("utf-8"), add_special_tokens=False).ids
    if len(ids) < 4 * max(lengths):
        raise ValueError(f"--corpus has {len(ids)} tokens; need {4 * max(lengths)}")
    corpus["tokens"] = len(ids)
    if expected and expected != corpus:
        raise ValueError("the tokenized corpus differs from the saved recipe")
    return layers, corpus, ids


def routed_factors(adapter):
    """The independently generated LoRA B factors all start at exactly zero."""
    import numpy as np
    from safetensors import safe_open

    factors = {}
    with safe_open(adapter, framework="numpy") as tensors:
        for key in tensors.keys():
            if key.endswith(".lora_b") and len(shape := tensors.get_slice(key).get_shape()) == 3:
                if np.any(tensors.get_tensor(key) != 0):
                    raise ValueError(f"expected a zero-initialized routed factor: {key}")
                factors[key] = list(shape)
    return factors


def updated_rows(adapter, factors):
    import numpy as np
    from safetensors import safe_open

    counts = {}
    with safe_open(adapter, framework="numpy") as tensors:
        for key, shape in factors.items():
            if key not in tensors.keys():
                raise ValueError(f"missing trained routed factor: {key}")
            b = tensors.get_tensor(key)
            if list(b.shape) != shape or not np.isfinite(b).all():
                raise ValueError(f"invalid trained routed factor: {key}")
            counts[key] = int(np.any(b != 0, axis=(1, 2)).sum())
            if counts[key] == 0:
                raise ValueError(f"routed factor received no update: {key}")
    return counts


def write_report(dest, report):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=dest.parent, delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, dest)


def trial(cell, snap, batch_file, adapter, binary, layers, number):
    # The child has a fresh allocator and RSS maximum. Only classify known allocation
    # failures as OOM. A SIGKILL is indistinguishable from interruption.
    engine, checkpoint = cell["engine"], cell["checkpoint"]
    record = {k: cell[k] for k in ("engine", "workload", "run")}
    record["number"] = number
    with tempfile.TemporaryDirectory() as output:
        if engine == "nuvec":
            cmd = [binary, "--model", snap, "--token-batch", batch_file, "--resume-adapter-file",
                   adapter, "--adapter-path", output, "--train", "--batch-size", "4", "--iters",
                   str(UPDATES), "--num-layers", str(layers), "--max-seq-length", str(cell["length"]),
                   "--steps-per-report", "1"]
            if checkpoint:
                cmd.append("--grad-checkpoint")
        else:
            cmd = [sys.executable, __file__, "train", snap, batch_file, adapter, output,
                   "on" if checkpoint else "off", str(layers)]
        run = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True)
        if run.returncode == 0 and cell.get("routed_b"):
            from safetensors import SafetensorError
            try:
                record["updated_expert_rows"] = updated_rows(Path(output) / "adapters.safetensors", cell["routed_b"])
            except (OSError, ValueError, SafetensorError) as error:
                record.update(status="invalid", detail=str(error))
    if run.returncode:
        reason = "allocation_failure" if re.search(r"out of memory|outofmemory|insufficient memory", run.stderr, re.I) else "interrupted"
        return dict(record, status=reason, exit_code=run.returncode, detail=run.stderr[-1200:])
    lines = [json.loads(s[7:]) for s in run.stdout.splitlines() if s.startswith("REPORT ")]
    rss = re.search(r"^\s*(\d+)\s+maximum resident set size", run.stderr, re.M)
    if [r["iteration"] for r in lines] != list(range(1, UPDATES + 1)) or not rss:
        return dict(record, status="invalid", detail="incomplete optimizer updates or missing RSS")
    previous, counts = 0, []
    for row in lines:
        total = int(row["trained_tokens"])
        counts.append(total - previous)
        previous = total
    return dict(record, status=record.get("status", "complete"), peak_bytes=max(r["peak_bytes"] for r in lines),
                rss_bytes=int(rss[1]), losses=[r["train_loss"] for r in lines],
                tokens_per_step=counts, seconds=[1 / r["iterations_per_second"] for r in lines])


def confirm(cell, snap, batch, adapter, binary, layers, budget):
    check = trial(cell, snap, batch, adapter, binary, layers, 4)
    valid = valid_trial(check, cell)
    if not valid and check["status"] == "complete":
        check.update(status="invalid", detail="recorded optimizer updates or training identities failed validation")
    if valid and check["peak_bytes"] > budget:
        check["detail"] = f"allocator peak {check['peak_bytes']:,} bytes exceeds budget {budget:,} bytes"
    return dict(check, length=cell["length"], checkpoint=cell["checkpoint"],
                fits=valid and check["peak_bytes"] <= budget)


def confirmed(check, cell, budget):
    return (isinstance(check, dict) and check.get("number") == 4 and check.get("length") == cell["length"]
            and check.get("checkpoint") is cell["checkpoint"] and valid_trial(check, cell)
            and check["peak_bytes"] <= budget and check.get("fits") is True)


def loss_gate(cells):
    peers = {c["workload"]: c for c in cells if c["engine"] == "mlx"}
    results = [compare_losses(c, peers[c["workload"]]) for c in cells
               if c["engine"] == "nuvec" and c["workload"] in peers]
    checks = [r for r in results if r is not None]
    return {"matched_pairs": len(checks), "qualified": bool(checks) and all(r["passed"] for r in checks)}


def lookup(report, budget):
    """Describe each measured fit and the loss evidence for that exact setting."""
    cells = checked_report(report)
    indexed = {(c["engine"], c["length"], c["checkpoint"]): c for c in cells}
    selection = {}
    nearest = {}
    for engine in ("nuvec", "mlx"):
        choice = select(cells, budget, engine)
        selection[engine] = choice
        nearest[engine] = None
        if choice is None:
            measured = (assess(c) for c in cells if c["engine"] == engine)
            smallest = min((m for m in measured if m is not None), default=None,
                           key=lambda m: (m["peak_bytes"], m["length"], m["checkpoint"]))
            if smallest is not None:
                nearest[engine] = smallest | {"shortfall_bytes": smallest["peak_bytes"] - budget}
            continue

        key = (choice["length"], choice["checkpoint"])
        ours, peer = indexed.get(("nuvec", *key)), indexed.get(("mlx", *key))
        choice["matched_loss"] = compare_losses(ours, peer) if ours and peer else None
        choice["headroom_bytes"] = budget - choice["peak_bytes"]

    return {"host": report["host"], "recipe": report["recipe"], "budget_bytes": budget,
            "comparison": loss_gate(cells), "selection": selection, "nearest_over_budget": nearest,
            "outcomes": [{k: c[k] for k in ("engine", "length", "checkpoint")} |
                         {"status": outcome(c, budget)} for c in cells]}


def run_capacity(args):
    from bench_lora import snapshot
    if args.select:
        print(json.dumps(lookup(json.loads(args.select.read_bytes()), args.budget_bytes), indent=2))
        return
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise ValueError("collection requires Apple Silicon; --select reads existing reports on any host")
    if args.replay:
        report = json.loads(args.replay.read_bytes())
        cells = checked_report(report)
        choice = select(cells, args.budget_bytes, "nuvec")
        if not choice:
            raise ValueError("no measured Nuvec recipe at this budget")
        saved = next(c for c in cells if c["engine"] == "nuvec" and
                     (c["length"], c["checkpoint"]) == (choice["length"], choice["checkpoint"]))
        check = collect(args, snapshot, (report["recipe"], saved))
        if not check["fits"]:
            raise ValueError(f"replay {check['status']}: {check['detail']}")
        return
    # Writers may replace the report atomically, so keep the lock on a stable inode.
    import fcntl
    lock_dir = ROOT / "target/training-capacity-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / identity(str(args.out.resolve()))).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another collection is writing {args.out}") from error
        collect(args, snapshot)


def collect(args, snapshot, replay=None):
    lengths = [replay[1]["length"]] if replay else [int(x) for x in args.lengths.split(",")]
    if not lengths or len(set(lengths)) != len(lengths) or min(lengths) < 2:
        raise ValueError("supply distinct lengths of at least two tokens")
    if args.budget_bytes <= 0:
        raise ValueError("--budget-bytes must be positive")
    try:
        snap = (snapshot(args.model, replay[0]["snapshot"]) if replay else snapshot(args.model)).resolve()
        config = json.loads((snap / "config.json").read_bytes())
        if not any(snap.glob("*.safetensors")):
            raise FileNotFoundError("no local model weight shards")
    except FileNotFoundError as error:
        detail = f"missing model prerequisite for {args.model}: {error}"
        if not replay and not args.out.exists():
            write_report(args.out, {"schema": "nuvec-training-capacity-v2", "status": "missing_prerequisite",
                                    "detail": detail, "model": args.model, "lengths": lengths, "cells": []})
        raise ValueError(detail) from error
    if max(lengths) > config["max_position_embeddings"]:
        raise ValueError("length exceeds the model context")
    layers, corpus, corpus_ids = prepare_inputs(args, snap, config, lengths, replay[0] if replay else None)
    model_identity = {"snapshot": snap.name, "config_sha256": digest(snap / "config.json"),
                      "shards": {p.name: digest(p) for p in sorted(snap.glob("*.safetensors"))}}
    if replay and any(replay[0][k] != v for k, v in model_identity.items()):
        raise ValueError("the supplied model differs from the saved checkpoint; use --model PATH for the original snapshot")
    binary = args.binary
    if binary is None:
        subprocess.run(["cargo", "build", "--release", "-p", "nuvec-lm", "--example", "lora"],
                       cwd=ROOT, check=True)
        target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
        binary = target / "release/examples/lora"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"expected an executable Nuvec lora example at {binary}")
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        binary = Path(shutil.copy2(binary, work / "lora"))
        adapter = work / "initial.safetensors"
        subprocess.run([sys.executable, __file__, "init", snap, "-", adapter, "-", "off", str(layers)], check=True)
        recipe = {**model_identity,
                  "adapter_sha256": digest(adapter), "batch_size": 4, "rank": 8, "last_layers": layers,
                  "optimizer": "Adam", "learning_rate": 1e-5, "adapter_scale": 20, "seed": 0,
                  "adapter_dropout": 0.0,
                  "mask": "all next tokens", "warmup_updates": 1, "timed_updates": 5}
        if corpus:
            recipe["corpus"] = corpus
        else:
            recipe["token_seed"] = TOKEN_SEED
        if factors := routed_factors(adapter):
            recipe["routed_b"] = factors
        elif (config.get("model_type") == "qwen3_moe" and not config.get("mlp_only_layers")
              and config.get("decoder_sparse_step") == 1):
            raise ValueError("the Qwen3 MoE initialization contains no routed adapter factors")
        host = {"chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
                "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
                "macos": platform.mac_ver()[0], "mlx": version("mlx"), "mlx_lm": version("mlx-lm"),
                "nuvec_base_commit": git, "binary_sha256": digest(binary), "driver_sha256": digest(Path(__file__))}
        if args.binary is not None:
            host.update(collector_commit=git, nuvec_base_commit="unreported (prebuilt executable)")
        run_id = identity([host, recipe])
        if replay:
            saved_recipe, cell = replay
            if recipe != saved_recipe:
                raise ValueError("replay needs the same snapshot, adapter and optimizer as the saved recipe")
            length = cell["length"]
            batch = work / "tokens.json"
            batch.write_text(json.dumps(make_batch(length, config["vocab_size"], corpus_ids)))
            if digest(batch) != cell["tokens_sha256"]:
                raise ValueError("the regenerated token batch differs from the saved recipe")
            check = confirm(dict(cell, run=run_id), snap, batch, adapter, binary, layers, args.budget_bytes)
            print(json.dumps({"host": host, "recipe": recipe, "budget_bytes": args.budget_bytes,
                              "confirmation": check}, indent=2))
            return check
        report = {"schema": "nuvec-training-capacity-v2", "host": host, "recipe": recipe,
                  "lengths": lengths, "budget_bytes": args.budget_bytes, "cells": []}
        if args.out.exists():
            old = json.loads(args.out.read_bytes())
            if old.get("status") == "missing_prerequisite" and old.get("model") == args.model:
                old = report
            if any(old.get(k) != report[k] for k in ("schema", "host", "recipe", "lengths", "budget_bytes")):
                raise ValueError("existing report describes another run; choose a different --out")
            checked_report(old)
            report = old
        for length in lengths:
            batch = work / f"tokens-{length}.json"
            batch.write_text(json.dumps(make_batch(length, config["vocab_size"], corpus_ids)))
            for ckpt in (False, True):
                pair = {}
                work_id = identity([recipe, digest(batch), length, ckpt])
                for engine in ("nuvec", "mlx"):
                    hits = [c for c in report["cells"] if (c["length"], c["checkpoint"], c["engine"]) == (length, ckpt, engine)]
                    if len(hits) > 1 or (hits and hits[0]["workload"] != work_id):
                        raise ValueError("conflicting saved training cell")
                    if not hits:
                        hits = [dict(length=length, checkpoint=ckpt, engine=engine, workload=work_id, run=run_id,
                                     tokens_sha256=digest(batch), trials=[])]
                        if factors:
                            hits[0]["routed_b"] = factors
                        report["cells"].extend(hits)
                    pair[engine] = hits[0]
                for cell in pair.values():
                    if any(type(t.get("number")) is not int or t["number"] not in TRIALS for t in cell["trials"]):
                        raise ValueError("invalid saved trial number")
                for n in TRIALS:
                    for engine in (("nuvec", "mlx") if n % 2 else ("mlx", "nuvec")):
                        cell = pair[engine]
                        saved = [t for t in cell["trials"] if t.get("number") == n]
                        if len(saved) > 1:
                            raise ValueError(f"duplicate saved trial {n}")
                        if saved and valid_trial(saved[0], cell):
                            continue
                        print(f"{engine} length={length}, checkpoint={ckpt}, trial={n}", flush=True)
                        sample = trial(cell, snap, batch, adapter, binary, layers, n)
                        cell["trials"] = [t for t in cell["trials"] if t["number"] != n] + [sample]
                        write_report(args.out, report)
                pair["nuvec"]["matched_loss"] = compare_losses(pair["nuvec"], pair["mlx"])
        report["selection"] = {e: select(report["cells"], args.budget_bytes, e) for e in ("nuvec", "mlx")}
        choice = report["selection"]["nuvec"]
        report["comparison"] = loss_gate(report["cells"])
        if choice:
            cell = next(c for c in report["cells"] if c["engine"] == "nuvec" and
                        (c["length"], c["checkpoint"]) == (choice["length"], choice["checkpoint"]))
            previous = report.get("confirmation")
            if not confirmed(previous, cell, args.budget_bytes):
                if previous:
                    report.setdefault("previous_confirmations", []).append(previous)
                report["confirmation"] = confirm(cell, snap, work / f"tokens-{cell['length']}.json",
                                                 adapter, binary, layers, args.budget_bytes)
        write_report(args.out, report)
        print(json.dumps(report["selection"], indent=2))
        if (any(outcome(c, args.budget_bytes) == "incomplete" for c in report["cells"])
                or not report["comparison"]["qualified"] or (choice and not report["confirmation"]["fits"])):
            raise ValueError(f"pilot incomplete or a loss/confirmation gate missed; see {args.out}")


if __name__ == "__main__":
    mlx_child(*sys.argv[1:])
