# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""LoRA training, nuvec-lm against `mlx_lm.lora`: the same synthetic dataset (200 rows of
`--words` words, about 500 tokens by default; `text` rows, or with `--data-format chat` a
user message of a quarter of the words and the assistant's answer of the rest), Qwen3-0.6B-4bit by default, mlx-lm's
defaults (16 layers, rank 8, batch 4, Adam 1e-5), 50 iterations, interleaved rounds.
Compares Tokens/sec (mean of the reports after the first), peak memory, and each report's
training loss (first round).

    uv run scripts/training/bench_lora.py [--model mlx-community/Qwen3-0.6B-4bit] [--rounds 3]
        [--words 400] [--max-seq-length 2048] [--grad-checkpoint]
        [--data-format text|chat] [--mask-prompt] [--steps-per-report 10]
"""

import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORDS = ("the lighthouse keeper climbed the spiral stairs every evening counting steps "
         "while the sea below kept its own slow time against the rocks and the gulls").split()
# mlx-lm reports through a training callback; this runner prints each report as nuvec's
# `lora` example does: `REPORT {"iteration", "train_loss", "tokens_per_second", "peak_memory"}`.
MLX_RUNNER = """
import json, sys
import mlx_lm.lora as lora
from mlx_lm.tuner.callbacks import TrainingCallback
class Report(TrainingCallback):
    def on_train_loss_report(self, info):
        print("REPORT " + json.dumps(info), flush=True)
args = vars(lora.build_parser().parse_args(sys.argv[1:]))
for k, v in lora.CONFIG_DEFAULTS.items():
    if args.get(k) is None:
        args[k] = v
lora.get_reporting_callbacks = lambda *a, **k: Report()  # `run` builds its own otherwise
lora.run(lora.types.SimpleNamespace(**args))
"""


def snapshot(model, revision=None):
    if model is not None and Path(model).is_dir():
        return Path(model).resolve()
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    if revision is not None and not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("use --model PATH to replay this local model directory")
    if model is None:
        hits = list(hub.glob(f"models--*/snapshots/{revision}"))
        if len(hits) != 1:
            raise ValueError(f"cannot uniquely locate cached snapshot {revision}; supply --model PATH")
        return hits[0]
    repo = hub / f"models--{model.replace('/', '--')}"
    ref = revision or (repo / "refs" / "main").read_text().strip()
    return repo / "snapshots" / ref


def data(dirname, words, fmt):
    rng = random.Random(0)
    say = lambda n: " ".join(rng.choice(WORDS) for _ in range(n))
    for split, n in (("train", 200), ("valid", 20)):
        with open(Path(dirname) / f"{split}.jsonl", "w") as f:
            for _ in range(n):
                if fmt == "chat":
                    row = {"messages": [{"role": "user", "content": say(words // 4)},
                                        {"role": "assistant", "content": say(words - words // 4)}]}
                else:
                    row = {"text": say(words)}
                f.write(json.dumps(row) + "\n")


def parse(out, iterations, interval):
    rows = [json.loads(line[7:]) for line in out.splitlines() if line.startswith("REPORT ")]
    expected = [*range(interval, iterations, interval), iterations]
    if (any(not isinstance(r, dict) or type(r.get("iteration")) is not int for r in rows)
            or [r["iteration"] for r in rows] != expected):
        raise ValueError(f"expected loss and timing reports at iterations {expected}")
    for r in rows:
        for field in ("tokens_per_second", "peak_memory", "train_loss"):
            value = r.get(field)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or (field != "train_loss" and value <= 0)):
                raise ValueError(f"invalid {field} at iteration {r['iteration']}")
    return (statistics.mean(r["tokens_per_second"] for r in rows[1:]),
            max(r["peak_memory"] for r in rows), [r["train_loss"] for r in rows])


def parse_budget(text):
    """Parse decimal or binary memory units without rounding a fit boundary."""
    units = {"B": 1, "KB": 1000, "MB": 1000**2, "GB": 1000**3,
             "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(B|KiB|MiB|GiB|KB|MB|GB)?", text.strip())
    if not match:
        raise argparse.ArgumentTypeError("use bytes or an explicit unit, for example 6000000000, 6GB or 6GiB")
    size = Fraction(match[1]) * units[match[2] or "B"]
    if size <= 0 or size.denominator != 1:
        raise argparse.ArgumentTypeError("budget must represent a positive whole number of bytes")
    return int(size)


def show_selection(path, budget):
    from training_capacity import lookup

    result = lookup(json.loads(path.read_bytes()), budget)
    print(f"{result['host']['chip']} | allocator budget {budget:,} bytes | {result['recipe']['snapshot']}")
    for engine, choice in result["selection"].items():
        if choice is None:
            closest = result["nearest_over_budget"][engine]
            if closest is None:
                print(f"{engine:5}  no measured fit (no complete setting)")
            else:
                checkpoint = "on" if closest["checkpoint"] else "off"
                print(f"{engine:5}  no measured fit. Closest setting had a worst-trial peak of {closest['peak_bytes']:,} bytes "
                      f"at {closest['length']:,} tokens/row with checkpoint {checkpoint}, "
                      f"short by {closest['shortfall_bytes']:,} B")
            continue
        checkpoint = "on" if choice["checkpoint"] else "off"
        loss = choice["matched_loss"]
        verdict = "unavailable" if loss is None else ("passed" if loss["passed"] else "failed")
        print(f"{engine:5}  {choice['length']:,} tokens/row  checkpoint {checkpoint}  "
              f"{choice['peak_bytes']:,} peak bytes  {choice['headroom_bytes']:,} spare bytes  "
              f"{choice['trained_tokens_per_second']:,.0f} trained tokens/s  matched loss {verdict}")
    print("Use --json for the recipe, loss differences and per-setting outcomes.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--engines", default="nuvec,mlx")
    p.add_argument("--words", type=int, default=400)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--data-format", choices=["text", "chat"], default="text")
    p.add_argument("--mask-prompt", action="store_true")
    p.add_argument("--steps-per-report", type=int, default=10)
    p.add_argument("--capacity", action="store_true", help="measure 4-row training workloads against a byte budget")
    budgets = p.add_mutually_exclusive_group()
    budgets.add_argument("--budget", type=parse_budget, dest="budget_bytes", metavar="SIZE",
                         help="allocator budget, e.g. 6GiB, 1.5GB or an exact byte count")
    budgets.add_argument("--budget-bytes", type=int, help="allocator budget in whole bytes")
    p.add_argument("--out", type=Path, default=ROOT / "target/training-capacity.json")
    p.add_argument("--select", type=Path, metavar="REPORT", help="look up a budget in a saved capacity report")
    p.add_argument("--json", action="store_true", help="print the full machine-readable --select result")
    p.add_argument("--replay", type=Path, metavar="REPORT", help="repeat only the selected Nuvec recipe on this Mac")
    p.add_argument("--lengths", default="512,2048", help="distinct token lengths for the capacity matrix")
    p.add_argument("--binary", type=Path, help="use a prebuilt Nuvec lora example for collection or replay")
    p.add_argument("--corpus", type=Path, help="calibrate or replay four consecutive token windows from a local UTF-8 excerpt")
    p.add_argument("--num-layers", type=int, help="trailing blocks to adapt in a capacity run (default 16; replay uses the recorded count)")
    a = p.parse_args()
    explicit = {arg.split("=")[0] for arg in sys.argv[1:] if arg.startswith("--")}
    if a.replay and "--model" not in explicit:
        a.model = None
    if a.capacity or a.select or a.replay:
        supported = {"--capacity", "--budget", "--budget-bytes"}
        if a.select and a.replay:
            p.error("choose either offline --select or on-device --replay")
        supported.add("--select" if a.select else "--replay")
        if a.select:
            supported.add("--json")
        if a.replay:
            supported.update(("--model", "--binary", "--corpus", "--num-layers"))
        elif not a.select:
            supported.update(("--model", "--binary", "--lengths", "--out", "--corpus", "--num-layers"))
        if extra := sorted(explicit - supported):
            p.error(f"unsupported in this capacity mode: {', '.join(extra)}")
        from training_capacity import run_capacity
        if not a.budget_bytes or a.budget_bytes <= 0:
            p.error("supply a positive allocator budget, for example --budget 6GiB")
        try:
            if a.select and not a.json:
                show_selection(a.select, a.budget_bytes)
            else:
                run_capacity(a)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            p.exit(1, f"training capacity: {error}\n")
        return
    if extra := sorted(explicit & {"--budget", "--budget-bytes", "--lengths", "--out", "--json", "--binary", "--corpus", "--num-layers"}):
        p.error(f"{', '.join(extra)} requires --capacity or --select")
    engines = a.engines.split(",")
    if len(set(engines)) != len(engines) or not set(engines) <= {"nuvec", "mlx"}:
        p.error("--engines accepts nuvec, mlx, or both once each")
    if a.rounds < 1 or a.steps_per_report < 1 or a.iters <= a.steps_per_report:
        p.error("use positive --rounds and --steps-per-report, with --iters larger than one report interval")
    snap = snapshot(a.model)
    if "nuvec" in engines:
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "nuvec-lm", "--example", "lora"],
                       cwd=ROOT, check=True)
    common = ["--iters", str(a.iters), "--batch-size", "4", "--steps-per-report", str(a.steps_per_report),
              "--steps-per-eval", "1000", "--val-batches", "1", "--seed", "0", "--train",
              "--max-seq-length", str(a.max_seq_length)] + (["--grad-checkpoint"] * a.grad_checkpoint)
    common += ["--mask-prompt"] * a.mask_prompt
    results = {e: [] for e in engines}
    with tempfile.TemporaryDirectory() as tmp:
        data(tmp, a.words, a.data_format)
        for r in range(a.rounds):
            for e in engines:
                adapters = Path(tmp) / f"adapters-{e}"
                if e == "mlx":
                    cmd = [sys.executable, "-c", MLX_RUNNER, "--model", str(snap),
                           "--data", tmp, "--adapter-path", str(adapters), *common]
                else:
                    cmd = [str(ROOT / "target/release/examples/lora"), "--model", str(snap),
                           "--data", tmp, "--adapter-path", str(adapters), *common]
                out = subprocess.run(cmd, capture_output=True, text=True)
                if out.returncode:
                    sys.exit(f"{e} failed:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}")
                try:
                    tps, peak, losses = parse(out.stdout + out.stderr, a.iters, a.steps_per_report)
                except ValueError as error:
                    p.exit(1, f"{e} round {r + 1}: {error}\n")
                results[e].append((tps, peak, losses))
                print(f"round {r + 1} {e}: {tps:.1f} tok/s, peak {peak:.3f} GB, last loss {losses[-1]:.3f}",
                      flush=True)
    ckpt = ", gradient checkpointing" if a.grad_checkpoint else ""
    ckpt += f", {a.data_format} rows" + (", masked prompts" if a.mask_prompt else "")
    print(f"\n{a.model}, batch 4, {a.words} words per row{ckpt}, {a.iters} iterations, "
          f"median of {a.rounds} rounds")
    med = {e: (statistics.median(x[0] for x in v), statistics.median(x[1] for x in v))
           for e, v in results.items()}
    for e, (t, m) in med.items():
        print(f"{e}: {t:.1f} tok/s, peak {m:.3f} GB")
    if {"nuvec", "mlx"} <= med.keys():
        print(f"nuvec / mlx-lm: speed {med['nuvec'][0] / med['mlx'][0]:.2f}×, "
              f"peak {med['nuvec'][1] / med['mlx'][1]:.2f}×")
        ours, theirs = results["nuvec"][0][2], results["mlx"][0][2]
        worst = max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(ours, theirs, strict=True))
        print("losses (nuvec | mlx-lm): " + ", ".join(f"{x:.4f}|{y:.4f}" for x, y in zip(ours, theirs))
              + f"; largest relative difference {worst:.2e}")


if __name__ == "__main__":
    main()
