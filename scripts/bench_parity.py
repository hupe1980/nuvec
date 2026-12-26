# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "mlx-lm==0.32.2", "jsonschema==4.23.0"]
# ///
"""Parity record: nuvec-lm vs mlx-lm over a roster of models, on the same machine and day.

Models come from the local Hugging Face cache (nothing is downloaded; missing models are
recorded as skipped). Both engines get the same token ids and are timed the same way, from
outside the generation loop. Every measurement runs in a fresh child process; passes
alternate between the engines and the record keeps medians and samples.

Sections (`--sections`, default all):

- `decode`: greedy generation after prompts of about 25, 960 and 3,840 tokens (128 tokens,
  end-of-sequence ignored); also the legacy prefill rows (`ttft.legacy`).
- `ttft`: time to the first token after exactly 2,048 and 32,768 prompt tokens (plus the
  per-model extras of the roster).
- `memory`: peak memory per phase (load, decode, prefill at each length): nuvec's
  allocator high-water plus mapped files against mlx-lm's `get_peak_memory`, and the
  process's peak resident size for both.
- `load`: seconds to a loaded model and to its first token, warm (after a priming run) and
  cold (after `sudo -n purge`, when available without a password).
- `concurrency`: aggregate tokens per second of 1, 4 and 8 requests served together
  (nuvec `Batcher` vs mlx-lm `BatchGenerator`), and whether nuvec's batched tokens equal
  each request generated alone (information: with MLX's routing they may differ in their
  low bits, as mlx-lm's do).

Tiers (`--tier`):

- `smoke` (about 10 minutes): a dense and a mixture-of-experts
  model (`SMOKE_MODELS`), decode and time to first token at 2,048 tokens; regressions
  below 0.97. The check before a release that touches kernels, the scheduler or models.
- `quick` (default, about 45 minutes): one model per architecture (`QUICK_MODELS`), decode,
  time to first token at 2,048 tokens, memory, warm load and 4 concurrent requests.
- `full`: every roster model, 32K tokens and each model's longer extras, cold loads and 1, 4
  and 8 requests: hours; run it in pieces with `--budget` and `--resume`.

Regressions: unless `--no-baseline`, the preceding release on the first-parent history
runs as a third engine. A dirty working tree based on a tag may use that clean tag as its
control. Override with `--baseline REF`. Warm loads run in every engine order. Each cell
records HEAD against it (`vs_baseline`, best sample against best sample: interference
only slows runs down). A cell below 0.97 is measured once more (every
engine, a fresh pass); if it stays below, it is listed in `summary.regressions` and the run
exits 4. Models the baseline cannot run have no comparison.

Ratios are oriented so that above 1.00 favours nuvec (speeds nuvec / mlx-lm, times and
memory mlx-lm / nuvec). Speed and time cells are marked against the gate (0.98) and the
goal (1.0).

Usage: `just bench-parity [models…] [--tier smoke|quick|full] [--baseline REF | --no-baseline]
[--sections decode,ttft] [--out PATH] [--release]
[--resume] [--budget SECONDS] [--nuvec-ref REF] [--no-cold] [--no-max-context]
[--prompt-tokens 2048,32768] [--concurrency 1,4,8]`.

Each child's output is cached under `target/bench-parity/session-*/<model>/jobs/`; `--resume` reuses
it, and `--budget` stops starting children after that many seconds (exit 3), so a long run
can be continued.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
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
import time
from pathlib import Path

from release_evidence import checkout, commit, digest, previous_release

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "site/static/benchmarks"
WORK = ROOT / "target/bench-parity"
REPLAY_HOME = ROOT / ".qualification/paired-decode"
# (id, kind, extra TTFT prompt lengths)
ROSTER = [
    ("mlx-community/Qwen3-0.6B-4bit", "dense", []),
    ("mlx-community/Llama-3.2-3B-Instruct-4bit", "dense", []),
    ("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "dense", []),
    ("mlx-community/Qwen3-8B-4bit", "dense", []),
    ("mlx-community/Qwen3.5-9B-4bit", "hybrid", []),
    ("mlx-community/Qwen3.8-27B-4bit", "hybrid", []),
    ("mlx-community/Qwen3-30B-A3B-4bit", "moe", []),
    ("mlx-community/Qwen3.6-35B-A3B-4bit", "hybrid-moe", [32768, 65536, 261952]),
    ("mlx-community/gpt-oss-20b-MXFP4-Q8", "moe", []),
    ("lmstudio-community/gpt-oss-20b-MLX-8bit", "moe", []),
    ("mlx-community/gemma-4-e4b-it-4bit", "dense", []),
    ("mlx-community/gemma-4-26b-a4b-it-4bit", "moe", []),
    ("mlx-community/gemma-3-4b-it-qat-4bit", "dense", []),
    ("mlx-community/gemma-2-2b-it-4bit", "dense", []),
    ("mlx-community/Ministral-3-3B-Instruct-2512-4bit", "dense", []),
]
MAX_CONTEXT = 261952
TEXT = ("The lighthouse keeper climbed the spiral stairs every evening, counting the steps "
        "and listening to the sea against the rocks below. ")
REPEATS = [1, 40, 160]  # about 25, 960 and 3,840 prompt tokens
RUNS = 2  # per pass
PASSES = 2
MAX_TOKENS = 128
GATE, GOAL = 0.98, 1.0
# A decode cell needs at least this many tokens over at least this many seconds.
MIN_DECODE_TOKENS, MIN_DECODE_S = 8, 0.010
CONC_PROMPT, CONC_TOKENS = 512, 128
LOAD_SAMPLES = 3
SECTIONS = ["decode", "ttft", "memory", "load", "concurrency", "speculative"]
# Speculative decoding (beyond mlx-lm, so not gated): nuvec's drafters against mlx-lm's
# plain decode of the same prompt. MTP drafts need the original checkpoint's `mtp.*`
# tensors (`scripts/extract_mtp.py`), found as `<dir>/<name>.safetensors` in
# `NUVEC_MTP_DIR` (default `~/.cache/nuvec/mtp`).
SPEC_DRAFTERS = {"lookup": ["--draft", "4", "--drafter", "lookup", "--policy", "adaptive"]}
MTP_WEIGHTS = {"mlx-community/Qwen3.5-9B-4bit": "Qwen--Qwen3.5-9B",
               "mlx-community/Qwen3.8-27B-4bit": "Qwen--Qwen3.8-27B",
               "mlx-community/Qwen3.6-35B-A3B-4bit": "Qwen--Qwen3.6-35B-A3B"}
# The smoke tier: two architectures, decode and first token, in about 10 minutes. The quick
# tier (the default): one model per architecture and the cells that move with kernel and
# scheduler changes, in about 45 minutes. The full tier adds the long contexts, cold loads
# and the whole roster.
SMOKE_MODELS = ["mlx-community/Qwen3-8B-4bit", "mlx-community/Qwen3-30B-A3B-4bit"]
QUICK_MODELS = ["mlx-community/Qwen3-8B-4bit", "mlx-community/Qwen3.5-9B-4bit",
                "mlx-community/Qwen3-30B-A3B-4bit", "mlx-community/gpt-oss-20b-MXFP4-Q8"]
TIERS = {"smoke": {"prompt_tokens": "2048", "concurrency": "", "sections": "decode,ttft"},
         "quick": {"prompt_tokens": "2048", "concurrency": "4"},
         "full": {"prompt_tokens": "2048,32768", "concurrency": "1,4,8"}}
# A cell below this ratio to the baseline release is measured once more, then reported.
REGRESSION = 0.97
GIB = 1 << 30


class OutOfBudget(Exception):
    pass


# ── Helpers ────────────────────────────────────────────────────────────────────────────

def sh(*cmd: str, timeout: float | None = None) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def snapshot(model: str, revision: str | None = None) -> Path | None:
    """The cached snapshot directory: the one `refs/main` names, else the newest."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    hub = Path(os.environ.get("HF_HUB_CACHE", hub))
    repo = hub / f"models--{model.replace('/', '--')}"
    if revision is not None:
        path = repo / "snapshots" / revision
        return path if (path / "config.json").is_file() else None
    ref = repo / "refs" / "main"
    if ref.exists():
        path = repo / "snapshots" / ref.read_text().strip()
        if (path / "config.json").exists():
            return path
    found = sorted((p.parent for p in (repo / "snapshots").glob("*/config.json")),
                   key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def slug(model: str) -> str:
    return model.split("/")[-1]


def max_positions(snap: Path) -> int | None:
    config = json.loads((snap / "config.json").read_text())
    for c in (config, config.get("text_config") or {}):
        if "max_position_embeddings" in c:
            return int(c["max_position_embeddings"])
    return None


def weight_bytes(snap: Path) -> int:
    return sum(p.stat().st_size for p in snap.glob("*.safetensors"))


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def lines(out: str) -> list[dict]:
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def source_identity() -> str:
    """Identify the actual benchmark sources, including unpublished working-tree edits."""
    paths = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others",
                                     "--exclude-standard", "--", "crates", "Cargo.toml", "Cargo.lock",
                                     "rust-toolchain.toml", "scripts/bench_parity.py"], cwd=ROOT)
    digest = hashlib.sha256()
    for name in sorted(set(paths.split(b"\0")) - {b""}):
        path = ROOT / os.fsdecode(name)
        parts = path.relative_to(ROOT).parts
        if "tests" in parts or "benches" in parts or (path.suffix == ".md"):
            continue
        if "examples" in parts and path.name != "bench.rs":
            continue
        if path.is_file():
            digest.update(name + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def workspace_version() -> str:
    text = (ROOT / "Cargo.toml").read_text()
    return re.search(r'^version = "([^"]+)"', text, re.MULTILINE).group(1)


def git(*args: str) -> str:
    return sh("git", "-C", str(ROOT), *args)


# ── Environment ────────────────────────────────────────────────────────────────────────

def environment(nuvec_ref: str | None) -> dict:
    from importlib.metadata import version

    swap = sh("sysctl", "-n", "vm.swapusage")
    m = re.search(r"used = ([\d.]+)M", swap)
    gpu = re.search(r"Total Number of Cores: (\d+)", sh("system_profiler", "SPDisplaysDataType"))
    batt = sh("pmset", "-g", "batt", timeout=2)
    low_power = re.search(r"\b(?:low)?powermode\s+(\d)", sh("pmset", "-g", timeout=2))
    if nuvec_ref:
        commit, dirty = git("rev-parse", "--verify", "--end-of-options", nuvec_ref + "^{commit}"), False
        ver = re.search(r'^version = "([^"]+)"', git("show", f"{nuvec_ref}:Cargo.toml"),
                        re.MULTILINE).group(1)
    else:
        commit, dirty, ver = git("rev-parse", "HEAD"), bool(tree_changes()), \
            workspace_version()
    return {
        "machine": sh("sysctl", "-n", "hw.model"),
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "cpu_cores": {"performance": int(sh("sysctl", "-n", "hw.perflevel0.physicalcpu") or 0),
                      "efficiency": int(sh("sysctl", "-n", "hw.perflevel1.physicalcpu") or 0)},
        "gpu_cores": int(gpu.group(1)) if gpu else None,
        "memory_bytes": int(sh("sysctl", "-n", "hw.memsize")),
        "macos": {"version": sh("sw_vers", "-productVersion"),
                  "build": sh("sw_vers", "-buildVersion")},
        "power": {"source": "ac" if "AC Power" in batt else
                  "battery" if "Battery Power" in batt else "unknown",
                  "low_power_mode": bool(low_power and low_power.group(1) == "1")},
        "load_average_at_start": os.getloadavg(),
        "sdk": sh("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "swap_used_bytes_at_start": int(float(m.group(1)) * (1 << 20)) if m else 0,
        "nuvec": {"version": ver, "commit": commit, "dirty": dirty},
        "rust": sh("rustc", "-V"),
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "python": platform.python_version(),
    }


def machine_slug(env: dict) -> str:
    chip = re.sub(r"[^a-z0-9]+", "-", env["chip"].lower().removeprefix("apple ")).strip("-")
    return f"{chip}-{env['memory_bytes'] // GIB}gb"


# ── The mlx-lm worker (runs in a child process) ──────────────────────────────────────────

def read_ids(path: str) -> list[list[int]]:
    return [[int(t) for t in line.split(",")] for line in Path(path).read_text().splitlines()
            if line.strip()]


def decode_rate(tokens: int, seconds: float) -> float:
    """The first token belongs to prefill."""
    return max(0, tokens - 1) / seconds if seconds > 0 else 0.0


def mlx_worker(mode: str, snap: str, rest: list[str]) -> None:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.utils import load_tokenizer

    if mode == "ids":
        out = Path(rest[0])
        out.mkdir(parents=True, exist_ok=True)
        tokenizer = load_tokenizer(Path(snap))
        limit = max_positions(Path(snap))
        lengths = [int(n) for n in rest[1].split(",")]
        base = tokenizer.encode(TEXT * 64)
        reps = max(lengths) // len(base) + 2

        def write(name: str, prompts: list[list[int]]) -> None:
            tmp = out / f".{name}"
            tmp.write_text("".join(",".join(map(str, p)) + "\n" for p in prompts))
            tmp.replace(out / name)

        if max(lengths) > len(base):
            long = tokenizer.encode(TEXT * 64 * reps)
        else:
            long = base
        for n in lengths:
            if limit is None or n <= limit:
                write(f"ttft-{n}.txt", [long[:n]])
        write("first-token.txt", [base[:16]])
        concurrent = [tokenizer.encode(f"{i + 1}. " + TEXT * 64)[:CONC_PROMPT] for i in range(8)]
        if any(len(prompt) != CONC_PROMPT for prompt in concurrent):
            raise ValueError(f"expected {CONC_PROMPT} tokens per concurrency prompt")
        write("concurrency.txt", concurrent)
        print(json.dumps({"limit": limit, "decode_ids": [tokenizer.encode(TEXT * r) for r in REPEATS]}))
        return

    load_start = time.perf_counter()
    model, tokenizer = load(snap)
    model_ready = time.perf_counter() - load_start
    tokenizer.eos_token_ids = []  # generate to max_tokens

    def run(prompt: list[int], max_tokens: int) -> tuple[float, float, int]:
        start = time.perf_counter()
        first = last = None
        count = 0
        for _ in stream_generate(model, tokenizer, prompt, max_tokens=max_tokens):
            now = time.perf_counter()
            first = first or now
            last = now
            count += 1
        if first is None:
            raise ValueError("generation produced no first token")
        return first - start, last - first, count

    def warm_up() -> None:
        run(tokenizer.encode(TEXT), MAX_TOKENS)

    if mode == "load":
        prompt = read_ids(rest[0])[0]
        first, _, _ = run(prompt, 1)
        print(json.dumps({"phase": "load", "model_ready_s": model_ready,
                          "first_token_s": model_ready + first}), flush=True)
    elif mode.startswith("memory-"):
        if mode != "memory-load":
            warm_up()
            mx.reset_peak_memory()
            run(read_ids(rest[0])[0], MAX_TOKENS if mode == "memory-decode" else 1)
        print(json.dumps({"phase": mode, "peak_bytes": mx.get_peak_memory()}), flush=True)
    elif mode in ("decode", "paired"):
        repeats = [int(r) for r in rest[0].split(",")]
        runs = int(rest[1])
        warm_up()
        for r in repeats:
            ids = tokenizer.encode(TEXT * r)
            for _ in range(runs):
                if mode == "paired":
                    mx.synchronize()
                    mx.reset_peak_memory()
                first, decode_s, tokens = run(ids, MAX_TOKENS)
                extra = {}
                if mode == "paired":
                    mx.synchronize()
                    extra = {"prompt": token_digest(ids), "peak_bytes": mx.get_peak_memory()}
                print(json.dumps({"repeats": r, "prompt_tokens": len(ids),
                                  "prefill": len(ids) / first, "ttft_s": first,
                                  "decode": decode_rate(tokens, decode_s), "decode_s": decode_s, "tokens": tokens, **extra}),
                      flush=True)
    elif mode == "ttft":
        files, runs = rest[0].split(","), int(rest[1])
        warm_up()
        for path in files:
            ids = read_ids(path)[0]
            for _ in range(runs):
                first, _, _ = run(ids, 1)
                print(json.dumps({"ids_file": Path(path).name, "prompt_tokens": len(ids),
                                  "ttft_s": first, "prefill": len(ids) / first}), flush=True)
    elif mode == "concurrency":
        from mlx_lm.generate import BatchGenerator

        n = int(rest[1])
        prompts = read_ids(rest[0])[:n]
        warm_up()
        gen = BatchGenerator(model, stop_tokens=[], completion_batch_size=n,
                             prefill_batch_size=n, max_tokens=CONC_TOKENS)
        start = time.perf_counter()
        uids = gen.insert(prompts, [CONC_TOKENS] * n)
        counts = {u: 0 for u in uids}
        decode_start = None
        finished = 0
        while finished < n:
            for r in gen.next_generated():
                counts[r.uid] += 1
                if decode_start is None and all(counts.values()):
                    decode_start = time.perf_counter()
                if r.finish_reason is not None:
                    finished += 1
        wall = time.perf_counter() - start
        decode_wall = time.perf_counter() - (decode_start or start)
        gen.close()
        total = sum(counts.values())
        print(json.dumps({"level": n, "total_tokens": total, "wall_s": wall,
                          "decode_wall_s": decode_wall, "decode_tokens": total - n}),
              flush=True)
    else:
        raise SystemExit(f"unknown worker mode {mode}")


# ── Children and the job cache ───────────────────────────────────────────────────────────

class Runner:
    def __init__(self, args, bench: Path, ref_tag: str, base: Path | None = None,
                 base_tag: str = ""):
        self.args = args
        self.work = WORK
        self.bench = bench
        self.ref_tag = ref_tag  # "" for the working tree, "@<sha>" for --nuvec-ref
        self.guarded = base is not None and getattr(args, "tier", None) == "smoke"
        self.base = base  # the baseline release's bench binary (`--baseline`)
        self.base_tag = base_tag
        self.extra = 0  # extra samples per cell while re-measuring suspected regressions
        self.deadline = time.monotonic() + args.budget if args.budget else None

    def child(self, cmd: list[str]) -> tuple[list[dict], int, str | None]:
        """Runs one child; returns its JSON lines, its peak resident bytes (`ru_maxrss`,
        bytes on macOS) and an error."""
        with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
            proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True,
                                    env={**os.environ, "HF_HUB_OFFLINE": "1"})
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            out.seek(0)
            err.seek(0)
            stdout, stderr = out.read(), err.read()
        if proc.returncode:
            tail = [l for l in stderr.strip().splitlines() if l.strip()][-1:] or ["no output"]
            return lines(stdout), usage.ru_maxrss, f"exit {proc.returncode}: {tail[0][:300]}"
        return lines(stdout), usage.ru_maxrss, None

    def path(self, model: str, key: str, engine: str) -> Path:
        tag = {"nuvec": self.ref_tag, "base": self.base_tag}.get(engine, "")
        name = "nuvec" if engine == "base" else engine
        return self.work / slug(model) / "jobs" / f"{name}{tag}-{key}.json"

    def engines(self, pass_index: int = 0) -> list[str]:
        """The engines of one comparison, in the order they alternate."""
        if self.guarded and self.base and pass_index % 2:
            return ["base", "nuvec", "mlx"]
        return ["nuvec", *(["base"] if self.base else []), "mlx"]

    def cached(self, model: str, key: str, engines: list[str] | tuple[str, ...] | None = None) -> bool:
        """A resume or confirmation reuses a complete matched round in this session."""
        return (self.args.resume or self.extra > 0) and all(
            self.path(model, key, engine).exists() for engine in (engines or self.engines()))

    def job(self, model: str, key: str, engine: str, cmd: list[str],
            fresh: bool = False) -> dict:
        """A cached child run: {"lines", "maxrss", "error"}; `fresh` ignores the cache."""
        tag = {"nuvec": self.ref_tag, "base": self.base_tag}.get(engine, "")
        name = "nuvec" if engine == "base" else engine
        path = self.path(model, key, engine)
        if (self.args.resume or self.extra > 0) and not fresh and path.exists():
            return json.loads(path.read_text())
        if self.deadline and time.monotonic() > self.deadline:
            raise OutOfBudget
        if not self.args.quiet:
            print(f"  {slug(model)}: {name}{tag} {key}", file=sys.stderr, flush=True)
        if self.guarded:
            check_smoke_host()
        if engine in ("nuvec", "base"):
            binary = self.bench if engine == "nuvec" else self.base
            out, maxrss, error = self.child([str(binary), *cmd])
        else:
            out, maxrss, error = self.child([sys.executable, __file__, "--mlx-worker", *cmd])
        if self.guarded:
            check_smoke_host()
        result = {"lines": out, "maxrss": maxrss, "error": error}
        write_atomic(path, result)
        return result


# ── Record pieces ───────────────────────────────────────────────────────────────────────

def warm_load_orders(engines: list[str]) -> list[tuple[str, ...]]:
    """Every engine occupies every position, including in the confirmation block."""
    orders = list(itertools.permutations(engines))
    return orders * ((LOAD_SAMPLES + len(orders) - 1) // len(orders))


def metric(samples: list[float], unit: str) -> dict | None:
    if not samples:
        return None
    return {"median": statistics.median(samples), "samples": samples, "unit": unit}


def pair(ours: list[float] | None, theirs: list[float] | None, unit: str,
         higher_is_better: bool, gated: bool = True, reason: str | None = None) -> dict:
    n, m = metric(ours or [], unit), metric(theirs or [], unit)
    p: dict = {"nuvec": n, "mlx_lm": m, "ratio": None}
    if n is None or m is None:
        p["reason"] = reason or ("nuvec failed" if n is None else "mlx-lm failed")
        return p
    if n["median"] <= 0 or m["median"] <= 0:
        p.update(nuvec=None, mlx_lm=None, reason="non-positive median")
        return p
    ratio = n["median"] / m["median"] if higher_is_better else m["median"] / n["median"]
    p["ratio"] = round(ratio, 4)
    if gated:
        p["gate_pass"] = ratio >= GATE
        p["goal_pass"] = ratio >= GOAL
    return p


def attach(p: dict, base: list[float] | None, higher_is_better: bool) -> None:
    """Adds the baseline release's samples to a pair, and HEAD's ratio to them (above 1
    favours HEAD; `None` when either side is missing, e.g. a model the baseline lacks).

    The ratio compares each engine's best sample (the highest speed, the lowest time or
    memory): other work on the machine only ever slows a run down, so the best sample is
    the stable estimate when some passes are disturbed. Medians stay in the record."""
    n = p.get("nuvec")
    m = metric(base or [], n["unit"]) if n else None
    p["baseline"] = m
    p["vs_baseline"] = None
    if m and n:
        best = max if higher_is_better else min
        ours, theirs = best(n["samples"]), best(m["samples"])
        if ours > 0 and theirs > 0:
            r = ours / theirs if higher_is_better else theirs / ours
            p["vs_baseline"] = round(r, 4)


def decode_check(row: dict) -> str | None:
    """Why a decode row is not a valid measurement, or None."""
    if row.get("tokens", 0) < MIN_DECODE_TOKENS:
        return f"generation ended after {row.get('tokens', 0)} tokens"
    if row.get("decode_s", 1.0) < MIN_DECODE_S:
        return f"decode took {row.get('decode_s')} s"
    return None


def side(rows: list[dict], key: str, check=None) -> tuple[list[float] | None, str | None]:
    if not rows:
        return None, None
    for row in rows:
        why = check(row) if check else None
        if why:
            return None, why
    return [row[key] for row in rows], None


def run_model(r: Runner, model: str, kind: str, extras: list[int], sections: list[str],
              prompt_tokens: list[int], levels: list[int]) -> dict:
    snap = snapshot(model)
    entry: dict = {"id": model, "kind": kind}
    if snap is None:
        entry.update(status="skipped", reason="not in the local Hugging Face cache")
        return entry
    entry["snapshot"] = snap.name
    s = str(snap)
    problems: list[str] = []
    lengths = sorted(set(prompt_tokens + extras))
    if r.args.no_max_context:
        lengths = [n for n in lengths if n < MAX_CONTEXT]
    prompts = r.work / slug(model) / "prompts"
    ids = r.job(model, "ids-" + "-".join(map(str, lengths)), "mlx",
                ["ids", s, str(prompts), ",".join(map(str, lengths))])
    if ids["error"]:
        entry.update(status="failed", reason=f"prompt ids: {ids['error']}")
        return entry
    passes = range(r.args.passes + r.extra)
    text = ["--model", s, "--text", TEXT]
    # The baseline's results per job key (its failures are not problems of this record).
    base: dict[str, list[dict]] = {}

    def base_lines(key: str) -> list[dict]:
        return [x for res in base.get(key, []) if not res["error"] for x in res["lines"]]

    def both(key: str, nuvec_cmd: list[str], mlx_cmd: list[str], p: int):
        fresh = not r.cached(model, f"{key}-p{p}")
        jobs = {engine: r.job(model, f"{key}-p{p}", engine,
                              mlx_cmd if engine == "mlx" else nuvec_cmd, fresh)
                for engine in r.engines(p)}
        if r.base:
            base.setdefault(key, []).append(jobs["base"])
        a, b = jobs["nuvec"], jobs["mlx"]
        for e, res in (("nuvec", a), ("mlx-lm", b)):
            if res["error"]:
                problems.append(f"{key} {e}: {res['error']}")
        return a, b

    if "decode" in sections:
        ours, theirs = [], []
        for p in passes:
            a, b = both("decode",
                        [*text, "--repeats", ",".join(map(str, REPEATS)), "--runs",
                         str(r.args.runs), "--max-tokens", str(MAX_TOKENS), "--ignore-eos"],
                        ["decode", s, ",".join(map(str, REPEATS)), str(r.args.runs)], p)
            ours += a["lines"]
            theirs += b["lines"]
        decode, legacy = [], []
        hashes = {"mlx_lm": [token_digest(row) for row in ids["lines"][0]["decode_ids"]]}
        for name, probe in (("nuvec", "bench_prompt_ids"), ("baseline", "base_prompt_ids")):
            if (r.work / probe).exists():
                try:
                    hashes[name] = prompt_hashes(r.work / probe, snap)
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    entry.setdefault("prompt_identity_errors", {})[name] = str(error)
        for i, rep in enumerate(REPEATS):
            o = [x for x in ours if x.get("repeats") == rep]
            t = [x for x in theirs if x.get("repeats") == rep]
            on, owhy = side(o, "decode", decode_check)
            tn, twhy = side(t, "decode", decode_check)
            why = "; ".join(f"{e}: {w}" for e, w in (("nuvec", owhy), ("mlx-lm", twhy)) if w)
            tokens = {k: v[0]["prompt_tokens"] for k, v in (("nuvec", o), ("mlx_lm", t)) if v}
            workload = {"prompt_sha256": {name: values[i] for name, values in hashes.items()},
                        "repeats": rep, "prompt_tokens": tokens}
            decode.append({**workload,
                           "tok_s": pair(on, tn, "tok/s", True, reason=why or None)})
            legacy.append({**workload,
                           "prefill_tok_s": pair(side(o, "prefill")[0], side(t, "prefill")[0],
                                                 "tok/s", True)})
            if r.base:
                bl = [x for x in base_lines("decode") if x.get("repeats") == rep]
                if bl:
                    tokens["baseline"] = bl[0]["prompt_tokens"]
                attach(decode[-1]["tok_s"], side(bl, "decode", decode_check)[0], True)
                attach(legacy[-1]["prefill_tok_s"], side(bl, "prefill")[0], True)
        entry["decode"] = decode
        entry.setdefault("ttft", {})["legacy"] = legacy

    if "ttft" in sections:
        cells = []
        for n in lengths:
            f = prompts / f"ttft-{n}.txt"
            if not f.exists():
                cells.append({"prompt_tokens": n,
                              "ttft_s": pair(None, None, "s", False, reason="context limit"),
                              "prefill_tok_s": pair(None, None, "tok/s", True,
                                                    reason="context limit")})
                continue
            if n >= 65536 and weight_bytes(snap) + 2 * GIB > os.sysconf("SC_PHYS_PAGES") * \
                    os.sysconf("SC_PAGE_SIZE"):
                reason = "not enough memory"
                cells.append({"prompt_tokens": n, "ttft_s": pair(None, None, "s", False,
                              reason=reason), "prefill_tok_s": pair(None, None, "tok/s",
                              True, reason=reason)})
                continue
            runs = 1 if n >= 65536 else r.args.runs
            o, t, errors = [], [], []
            # One sample per engine at the longest context (about 20 minutes each).
            for p in range(1 + r.extra) if n >= MAX_CONTEXT else passes:
                a, b = both(f"ttft-{n}", [*text, "--ids-file", str(f), "--runs", str(runs)],
                            ["ttft", s, str(f), str(runs)], p)
                o += a["lines"]
                t += b["lines"]
                errors += [f"{e}: {x['error']}" for e, x in (("nuvec", a), ("mlx-lm", b))
                           if x["error"]]
            why = "; ".join(errors)[:300] or None
            cells.append({"prompt_tokens": n,
                          "ttft_s": pair(side(o, "ttft_s")[0], side(t, "ttft_s")[0], "s",
                                         False, reason=why),
                          "prefill_tok_s": pair(side(o, "prefill")[0], side(t, "prefill")[0],
                                                "tok/s", True, reason=why)})
            if r.base:
                bl = base_lines(f"ttft-{n}")
                attach(cells[-1]["ttft_s"], side(bl, "ttft_s")[0], False)
                attach(cells[-1]["prefill_tok_s"], side(bl, "prefill")[0], True)
        entry.setdefault("ttft", {})["lengths"] = cells

    if "memory" in sections:
        mem = {}
        phases = [("load", "memory-load", None), ("decode", "memory-decode",
                                                  prompts / "first-token.txt")]
        phases += [(f"prefill_{n}", f"memory-prefill:{n}", prompts / f"ttft-{n}.txt")
                   for n in lengths if n <= 65536 and (prompts / f"ttft-{n}.txt").exists()]
        for name, phase, f in phases:
            extra = ["--ids-file", str(f)] if f else []
            o, t = [], []
            for p in passes:
                a, b = both(f"mem-{name}", [*text, "--phase", phase, *extra],
                            [phase.split(":")[0], s, *([str(f)] if f else [])], p)
                o.append(a)
                t.append(b)
            ol = [x["lines"][0] for x in o if x["lines"] and not x["error"]]
            tl = [x["lines"][0] for x in t if x["lines"] and not x["error"]]
            cell = {
                "peak_bytes": pair([x["peak_with_mapped_bytes"] for x in ol],
                                   [x["peak_bytes"] for x in tl], "bytes", False, False),
                "os_peak_rss_bytes": pair([x["maxrss"] for x in o if not x["error"]],
                                          [x["maxrss"] for x in t if not x["error"]],
                                          "bytes", False, False),
            }
            if r.base:
                bl = [res["lines"][0] for res in base.get(f"mem-{name}", [])
                      if res["lines"] and not res["error"]]
                attach(cell["peak_bytes"], [x["peak_with_mapped_bytes"] for x in bl], False)
            if ol:
                last = ol[-1]
                cell["nuvec_raw"] = {"peak_bytes": last["peak_bytes"],
                                     "active_bytes": last["active_bytes"],
                                     "mapped_bytes": last["mapped_bytes"]}
            mem[name] = cell
        entry["memory"] = mem

    if "load" in sections:
        first = prompts / "first-token.txt"
        res = {}
        native = [*text, "--phase", "load", "--first-token-ids", str(first)]
        commands = {"nuvec": native, "base": native, "mlx": ["load", s, str(first)]}
        engines = r.engines()
        for engine in engines:
            r.job(model, "load-prime", engine, commands[engine])
        warm = warm_load_orders(engines)
        modes = [("warm", warm * (1 + r.extra), None)]
        if not r.args.no_cold:
            modes.append(("cold", [("nuvec", "mlx")] * LOAD_SAMPLES, ["sudo", "-n", "/usr/sbin/purge"]))
        for mode, orders, prep in modes:
            samples = {engine: [] for engine in engines}
            purge_failed = False
            for i, order in enumerate(orders):
                key = f"load-{mode}-{i}"
                fresh = not r.cached(model, key, order)
                for engine in order:
                    if prep and fresh and subprocess.run(prep, capture_output=True, check=False).returncode != 0:
                        purge_failed = True
                        break
                    sample = r.job(model, key, engine, commands[engine], fresh)
                    if sample["error"]:
                        if engine != "base":
                            problems.append(f"load {engine}: {sample['error']}")
                    else:
                        samples[engine].extend(sample["lines"])
                if purge_failed:
                    break
            if purge_failed:
                why = "purge unavailable (needs passwordless sudo)"
                res[mode] = {"model_ready_s": pair(None, None, "s", False, reason=why),
                             "first_token_s": pair(None, None, "s", False, reason=why)}
            else:
                res[mode] = {}
                for key in ("model_ready_s", "first_token_s"):
                    cell = pair(side(samples["nuvec"], key)[0], side(samples["mlx"], key)[0], "s", False)
                    if r.base and mode == "warm":
                        attach(cell, side(samples["base"], key)[0], False)
                    res[mode][key] = cell
        if r.args.no_cold:
            why = "not run (--no-cold)"
            res["cold"] = {"model_ready_s": pair(None, None, "s", False, reason=why),
                           "first_token_s": pair(None, None, "s", False, reason=why)}
        entry["load"] = res

    if "concurrency" in sections:
        f = prompts / "concurrency.txt"
        rows = []
        for n in levels:
            cmd = [*text, "--batch", str(n), "--ids-file", str(f), "--max-tokens",
                   str(CONC_TOKENS)]
            o, t, bl = [], [], []
            # One sample per engine, and one more per re-measurement.
            for i in range(1 + r.extra):
                key = f"conc-{n}" + (f"-r{i}" if i else "")
                fresh = not r.cached(model, key)
                a = r.job(model, key, "nuvec", cmd, fresh)
                if r.base:
                    c = r.job(model, key, "base", cmd, fresh)
                    bl += c["lines"][:1] if not c["error"] else []
                b = r.job(model, key, "mlx", ["concurrency", s, str(f), str(n)], fresh)
                for e, res_ in (("nuvec", a), ("mlx-lm", b)):
                    if res_["error"]:
                        problems.append(f"concurrency {n} {e}: {res_['error']}")
                o += a["lines"][:1] if not a["error"] else []
                t += b["lines"][:1] if not b["error"] else []
            rows.append({
                "level": n,
                "total_tokens": n * CONC_TOKENS,
                "wall_s": pair(side(o, "wall_s")[0], side(t, "wall_s")[0], "s", False),
                "aggregate_tok_s": pair([x["total_tokens"] / x["wall_s"] for x in o],
                                        [x["total_tokens"] / x["wall_s"] for x in t],
                                        "tok/s", True),
                "decode_aggregate_tok_s": pair(
                    [x["decode_tokens"] / x["decode_wall_s"] for x in o],
                    [x["decode_tokens"] / x["decode_wall_s"] for x in t], "tok/s", True),
                "nuvec_matches_solo": all(x["matches_solo"] for x in o) if o else None,
            })
            if r.base:
                attach(rows[-1]["aggregate_tok_s"],
                       [x["total_tokens"] / x["wall_s"] for x in bl], True)
        entry["concurrency"] = rows

    if "speculative" in sections:
        drafters = dict(SPEC_DRAFTERS)
        mtp_dir = Path(os.environ.get("NUVEC_MTP_DIR", Path.home() / ".cache/nuvec/mtp"))
        if model in MTP_WEIGHTS and (w := mtp_dir / f"{MTP_WEIGHTS[model]}.safetensors").is_file():
            drafters["mtp"] = ["--draft", "1", "--drafter", "mtp", "--mtp-weights", str(w)]
        theirs: list[dict] = []
        ours: dict[str, list[dict]] = {d: [] for d in drafters}
        for p in passes:
            # One mlx-lm plain decode per pass, then each drafter (fresh processes).
            key = f"spec-plain-p{p}"
            b = r.job(model, key, "mlx", ["decode", s, "1", str(r.args.runs)],
                      not r.cached(model, key))
            if b["error"]:
                problems.append(f"speculative mlx-lm: {b['error']}")
            theirs += b["lines"]
            for d, extra in drafters.items():
                key = f"spec-{d}-p{p}"
                a = r.job(model, key, "nuvec",
                          [*text, "--repeats", "1", "--runs", str(r.args.runs), "--max-tokens",
                           str(MAX_TOKENS), "--ignore-eos", *extra], not r.cached(model, key))
                if a["error"]:
                    problems.append(f"speculative {d}: {a['error']}")
                ours[d] += [x for x in a["lines"] if x.get("repeats") == 1]
        tn, twhy = side(theirs, "decode", decode_check)
        cells = []
        for d in drafters:
            on, owhy = side(ours[d], "decode", decode_check)
            why = "; ".join(f"{e}: {w}" for e, w in (("nuvec", owhy), ("mlx-lm", twhy)) if w)
            cells.append({"drafter": d, "tok_s": pair(on, tn, "tok/s", True, gated=False,
                                                       reason=why or None)})
        entry["speculative"] = cells

    if problems:
        entry["status"] = "partial"
        entry["reason"] = "; ".join(problems)[:2000]
    else:
        entry["status"] = "ok"
    return entry


def pairs_of(entry: dict):
    """(metric key, Pair) for every gated or summarised cell of a model."""
    for row in entry.get("decode", []):
        yield "decode", row["tok_s"]
    for row in entry.get("ttft", {}).get("legacy", []):
        if row["repeats"] != 1:  # the ≈25-token row is not a prefill measurement
            yield "prefill_legacy", row["prefill_tok_s"]
    for row in entry.get("ttft", {}).get("lengths", []):
        yield f"ttft_{row['prompt_tokens']}", row["ttft_s"]
    for cell in entry.get("memory", {}).values():
        yield "memory", cell["peak_bytes"]
    for mode, cell in entry.get("load", {}).items():
        yield f"load_{mode}", cell["first_token_s"]
    for row in entry.get("concurrency", []):
        yield f"concurrency_{row['level']}", row["aggregate_tok_s"]
    for row in entry.get("speculative", []):
        yield f"speculative_{row['drafter']}", row["tok_s"]


def baseline_cells(entry: dict):
    """(section, cell, Pair) for every cell compared with the baseline release."""
    for key, cell in entry.get("load", {}).get("warm", {}).items():
        yield "load", f"warm {key}", cell
    for row in entry.get("decode", []):
        yield "decode", f"decode after {row['repeats']}x", row["tok_s"]
    for row in entry.get("ttft", {}).get("lengths", []):
        yield "ttft", f"ttft {row['prompt_tokens']}", row["ttft_s"]
    for name, cell in entry.get("memory", {}).items():
        yield "memory", f"memory {name}", cell["peak_bytes"]
    for row in entry.get("concurrency", []):
        yield "concurrency", f"concurrency {row['level']}", row["aggregate_tok_s"]


def samples(cell: dict, side: str, minimum: int = 1) -> list:
    metric = cell.get(side)
    values = metric.get("samples") if isinstance(metric, dict) else None
    if (not isinstance(values, list) or len(values) < minimum
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError(f"missing or invalid {side} samples")
    return values


def best_ratio(section: str, cell: dict, first: int | None = None) -> float:
    """Compare the original pass or all samples, before rounding for display."""
    higher = section in ("decode", "concurrency")
    best = max if higher else min
    ours, previous = (best(samples(cell, side)[:first]) for side in ("nuvec", "baseline"))
    return ours / previous if higher else previous / ours


def baseline_ratio(section: str, cell: dict) -> float:
    measured = best_ratio(section, cell)
    shown = cell.get("vs_baseline")
    if (not math.isfinite(measured) or measured <= 0 or type(shown) not in (int, float)
            or shown != round(measured, 4)):
        raise ValueError(f"inconsistent or missing ratio for {section}")
    return measured


def require_confirmation(entry: dict, redo: dict, sections: set[str], runs: int) -> None:
    if redo.get("status") != "ok" or redo.get("snapshot") != entry.get("snapshot"):
        raise ValueError("confirmation failed or checkpoint changed")
    updated = {key: pair for _, key, pair in baseline_cells(redo)}
    for section, key, pair in baseline_cells(entry):
        if section not in sections or pair.get("vs_baseline") is None:
            continue
        new = updated.get(key, {})
        baseline_ratio(section, new)
        for side in ("nuvec", "baseline", "mlx_lm"):
            old = samples(pair, side)
            extra = runs if section in ("decode", "ttft") else 1
            if section == "ttft" and int(key.split()[1]) >= 65536:
                extra = 1
            if section == "load":
                extra = len(old)
            if samples(new, side, len(old) + extra)[:len(old)] != old:
                raise ValueError(f"{side} replaced original {key} samples")


def require_smoke(entry: dict, count: int) -> None:
    required = {*(f"decode after {r}x" for r in REPEATS), "ttft 2048"}
    if entry["status"] != "ok" or not entry.get("snapshot"):
        raise ValueError("incomplete smoke measurement")
    for section, key, cell in baseline_cells(entry):
        if key not in required:
            raise ValueError(f"unexpected or duplicate smoke cell {key}")
        required.remove(key)
        for side in ("nuvec", "baseline", "mlx_lm"):
            samples(cell, side, count)
        baseline_ratio(section, cell)
    if required:
        raise ValueError(f"missing smoke cells {sorted(required)}")


def suspects(entry: dict, threshold: float) -> set[str]:
    """The sections with a cell below the regression threshold."""
    return {sec for sec, _, p in baseline_cells(entry)
            if p.get("vs_baseline") is not None and baseline_ratio(sec, p) < threshold}


def geomean(values: list[float]) -> dict | None:
    return {"value": round(statistics.geometric_mean(values), 4), "n": len(values)} \
        if values else None


def summary(models: list[dict], threshold: float = REGRESSION) -> dict:
    groups: dict[str, list[float]] = {}
    below_gate: dict[str, list] = {}
    below_goal: dict[str, list] = {}
    flags = []
    for entry in models:
        if entry["status"] in ("skipped", "failed"):
            continue
        for key, p in pairs_of(entry):
            if p["ratio"] is None:
                continue
            groups.setdefault(key, []).append(p["ratio"])
            if "gate_pass" in p:
                if not p["gate_pass"]:
                    below_gate.setdefault(key, []).append({"model": entry["id"],
                                                           "ratio": p["ratio"]})
                if not p["goal_pass"]:
                    below_goal.setdefault(key, []).append({"model": entry["id"],
                                                           "ratio": p["ratio"]})
        # Batched tokens may differ in their low bits from each request run alone, as
        # mlx-lm's (products route as MLX's; `GenerateOptions::row_exact` is tested in
        # CI): recorded, not flagged.
    out: dict = {"below_gate": below_gate, "below_goal": below_goal, "correctness_flags": flags}
    vs = [(e["id"], cell, baseline_ratio(sec, p)) for e in models if e["status"] not in
          ("skipped", "failed") for sec, cell, p in baseline_cells(e)
          if p.get("vs_baseline") is not None]
    if vs:
        out["baseline_geomean"] = geomean([v for _, _, v in vs])
        out["regressions"] = [{"model": m, "cell": c, "vs_baseline": round(v, 4)} for m, c, v in vs
                              if v < threshold]
    for name, keys in (("decode_geomean", ["decode"]), ("memory_geomean", ["memory"]),
                       ("load_warm_geomean", ["load_warm"]),
                       ("load_cold_geomean", ["load_cold"])):
        g = geomean([v for k in keys for v in groups.get(k, [])])
        if g:
            out[name] = g
    ttft = {k.removeprefix("ttft_"): geomean(v) for k, v in groups.items()
            if k.startswith("ttft_")}
    if "prefill_legacy" in groups:
        ttft["legacy_prefill"] = geomean(groups["prefill_legacy"])
    if ttft:
        out["ttft_geomean"] = ttft
    conc = {k.removeprefix("concurrency_"): geomean(v) for k, v in groups.items()
            if k.startswith("concurrency_")}
    if conc:
        out["concurrency_geomean"] = conc
    spec = {k.removeprefix("speculative_"): geomean(v) for k, v in groups.items()
            if k.startswith("speculative_")}
    if spec:
        out["speculative_geomean"] = spec
    return out


def validate(record: dict, schema_name: str) -> None:
    import jsonschema

    schema = json.loads((BENCH_DIR / schema_name).read_text())
    jsonschema.validate(record, schema)


# ── Markdown ──────────────────────────────────────────────────────────────────────────

def fmt_ratio(p: dict) -> str:
    if p["ratio"] is None:
        return "—"
    mark = " ⚠" if p.get("gate_pass") is False else ""
    return f"{p['ratio']:.2f}×{mark}"


def med(p: dict, k: str, digits: int = 1) -> str:
    return f"{p[k]['median']:.{digits}f}" if p.get(k) else "—"


def gigabytes(pair: dict, engine: str) -> str:
    value = pair.get(engine)
    return f"{value['median'] / 1e9:.2f}" if value else "—"


def markdown(record: dict) -> str:
    env = record["environment"]
    build = env["nuvec"]
    status = "working tree" if build["dirty"] else "commit"
    candidate = f"nuvec {build['version']} ({status} {build['commit'][:12]})"
    tier = record["settings"].get("tier", "unspecified")
    out = [(f"{env['chip']}, {env['memory_bytes'] // GIB} GB, macOS {env['macos']['version']}; "
           f"{candidate}, mlx {env['mlx']}, mlx-lm {env['mlx_lm']}; "
           f"{record['created'][:10]}, {tier} tier, {len(record['models'])} checkpoints. "
           f"Ratios above 1.00 favour nuvec; ⚠ marks an MLX cell below {GATE}×."), ""]
    rows = [m for m in record["models"] if "decode" in m]
    if rows:
        out += [("| model | kind | prompt | prefill nuvec / mlx-lm (tok/s) | ratio "
                "| decode nuvec / mlx-lm (tok/s) | ratio |"), "|---|---|---:|---:|---:|---:|---:|"]
        for m in rows:
            for d, lg in zip(m["decode"], m["ttft"]["legacy"]):
                t = d["prompt_tokens"]
                tokens = str(t.get("nuvec", t.get("mlx_lm", "?")))
                p = lg["prefill_tok_s"]
                out.append(f"| {slug(m['id'])} | {m['kind']} | {tokens} | {med(p, 'nuvec')} / "
                           f"{med(p, 'mlx_lm')} | {fmt_ratio(p)} | {med(d['tok_s'], 'nuvec')} / "
                           f"{med(d['tok_s'], 'mlx_lm')} | {fmt_ratio(d['tok_s'])} |")
        out.append("")
    rows = [m for m in record["models"] if m.get("ttft", {}).get("lengths")]
    if rows:
        out += ["| model | prompt | TTFT nuvec / mlx-lm (s) | ratio |", "|---|---:|---:|---:|"]
        for m in rows:
            for c in m["ttft"]["lengths"]:
                p = c["ttft_s"]
                out.append(f"| {slug(m['id'])} | {c['prompt_tokens']} | {med(p, 'nuvec', 2)} / "
                           f"{med(p, 'mlx_lm', 2)} | {fmt_ratio(p)} |")
        out.append("")
    rows = [m for m in record["models"] if m.get("memory")]
    if rows:
        out += ["| model | phase | peak nuvec / mlx-lm (GB) | ratio |", "|---|---|---:|---:|"]
        for m in rows:
            for name, c in m["memory"].items():
                p = c["peak_bytes"]
                ours, theirs = (gigabytes(p, engine) for engine in ("nuvec", "mlx_lm"))
                out.append(f"| {slug(m['id'])} | {name} | {ours} / {theirs} "
                           f"| {fmt_ratio(p)} |")
        out.append("")
    rows = [m for m in record["models"] if m.get("load")]
    if rows:
        out += ["| model | load | first token nuvec / mlx-lm (s) | ratio |",
                "|---|---|---:|---:|"]
        for m in rows:
            for mode, c in m["load"].items():
                p = c["first_token_s"]
                out.append(f"| {slug(m['id'])} | {mode} | {med(p, 'nuvec', 2)} / "
                           f"{med(p, 'mlx_lm', 2)} | {fmt_ratio(p)} |")
        out.append("")
    rows = [m for m in record["models"] if m.get("concurrency")]
    if rows:
        out += ["| model | requests | aggregate nuvec / mlx-lm (tok/s) | ratio | same tokens |",
                "|---|---:|---:|---:|---|"]
        for m in rows:
            for c in m["concurrency"]:
                p = c["aggregate_tok_s"]
                out.append(f"| {slug(m['id'])} | {c['level']} | {med(p, 'nuvec')} / "
                           f"{med(p, 'mlx_lm')} | {fmt_ratio(p)} | {c['nuvec_matches_solo']} |")
        out.append("")
    rows = [m for m in record["models"] if m.get("speculative")]
    if rows:
        out += ["| model | drafter | nuvec / mlx-lm plain decode (tok/s) | ratio |",
                "|---|---|---:|---:|"]
        for m in rows:
            for c in m["speculative"]:
                p = c["tok_s"]
                out.append(f"| {slug(m['id'])} | {c['drafter']} | {med(p, 'nuvec')} / "
                           f"{med(p, 'mlx_lm')} | {fmt_ratio(p)} |")
        out.append("")
    s = record["summary"]
    parts = [f"{k}: {v['value']:.2f}× (n={v['n']})" for k, v in s.items()
             if isinstance(v, dict) and "value" in v and k != "baseline_geomean"]
    for k in ("ttft_geomean", "concurrency_geomean", "speculative_geomean"):
        parts += [f"{k} {n}: {v['value']:.2f}×" for n, v in s.get(k, {}).items() if v]
    out.append("Geometric means: " + "; ".join(parts))
    if base := record["settings"].get("regression_baseline"):
        cells = [(m, sec, c, p) for m in record["models"] for sec, c, p in baseline_cells(m)
                 if p.get("vs_baseline") is not None]
        if cells:
            out += ["", f"| model | cell | candidate / {base['ref']} | ratio |",
                    "|---|---|---:|---:|"]
            for m, sec, c, p in cells:
                ours, previous = (
                    gigabytes(p, engine) + " GB" if p["nuvec"]["unit"] == "bytes"
                    else med(p, engine, 2) for engine in ("nuvec", "baseline")
                )
                out.append(f"| {slug(m['id'])} | {c} | {ours} / "
                           f"{previous} | {p['vs_baseline']:.2f}×"
                           f"{' ⚠' if baseline_ratio(sec, p) < base['threshold'] else ''} |")
            out.append("")
        out.append(f"Against {base['ref']}: {s['baseline_geomean']['value']:.2f}× "
                   f"(n={s['baseline_geomean']['n']})" if s.get("baseline_geomean") else
                   f"Against {base['ref']}: no comparable cells")
        for x in s.get("regressions", []):
            out.append(f"- REGRESSION {slug(x['model'])} {x['cell']}: "
                       f"{x['vs_baseline']:.2f}× {base['ref']}")
    for m in record["models"]:
        if m["status"] != "ok":
            out.append(f"- {m['id']}: {m['status']} ({m.get('reason', '')[:300]})")
    return "\n".join(out)


# ── Release index ─────────────────────────────────────────────────────────────

def tree_changes() -> list[str]:
    """Uncommitted changes outside the benchmark records (which runs add themselves)."""
    return [line for line in git("status", "--porcelain").splitlines()
            if "site/static/benchmarks/" not in line]


def archive_report(data: dict, directory: Path) -> tuple[Path, str]:
    """The full content digest names an immutable record, including failed experiments."""
    encoded = (json.dumps(data, indent=1) + "\n").encode()
    sha = hashlib.sha256(encoded).hexdigest()
    path = directory / f"{sha}.json"
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f"{path}: existing report does not match its content digest")
    else:
        write_atomic(path, data)
    return path, sha


def add_to_index(version: str, entry: dict, directory: Path = BENCH_DIR) -> None:
    index_path = directory / "index.json"
    # Lock a permanent sibling, since the index inode changes at each atomic replacement.
    # Place the lock in the build cache so it cannot become a public site artifact.
    lock_dir = ROOT / "target/bench-parity"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "index.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = (json.loads(index_path.read_bytes()) if index_path.exists() else
                 {"schema": "nuvec-parity-index", "releases": []})
        release = next((r for r in index["releases"] if r["version"] == version), None)
        if release is None:
            release = {"version": version, "records": []}
            index["releases"].insert(0, release)
        if entry not in release["records"]:
            release["records"].append(entry)
            write_atomic(index_path, index)


# ── Main ──────────────────────────────────────────────────────────────────────────────

def build_flags() -> dict:
    public = ("MACOSX_DEPLOYMENT_TARGET", "NUVEC_METALLIB", "NUVEC_NAX", "NUVEC_PROFILE",
              "NUVEC_ATTENTION_CAPPED_KERNEL", "NUVEC_CONV_WINOGRAD")
    flags = {key: os.environ.get(key, "") for key in public}
    # Keep compiler paths and definitions private while identifying build overrides.
    keys = {"RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "CARGO_BUILD_TARGET",
            "CARGO_BUILD_RUSTFLAGS", "SDKROOT", "DEVELOPER_DIR"}
    overrides = {k: v for k, v in os.environ.items()
                 if k in keys or k.startswith("CARGO_PROFILE_RELEASE_")
                 or (k.startswith("CARGO_TARGET_") and k.endswith(("_RUSTFLAGS", "_LINKER")))}
    flags["cargo_overrides_sha256"] = hashlib.sha256(json.dumps(overrides, sort_keys=True).encode()).hexdigest()
    return flags


def build(ref: str | None, skip: bool = False) -> tuple[Path, str]:
    probe = "bench_prompt_ids"
    src = Path(f"crates/nuvec/examples/{probe}.rs")
    sha = commit(ref or "HEAD")
    target = WORK / "builds" / sha if ref else ROOT / "target"
    directory = target / "release/examples"
    bench = directory / "bench"
    if skip and not ref:
        return bench, ""
    args = ["cargo", "build", "--locked", "--release", "-q", "-p", "nuvec",
            "--example", "bench", "--example", probe, "--target-dir", target]
    if not ref:
        subprocess.run(args, cwd=ROOT, check=True)
        return bench, ""
    target.mkdir(parents=True, exist_ok=True)
    metadata = target / "measurement-build.json"
    with (target / "build.lock").open("a") as lock, checkout(sha) as tree:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rust = subprocess.check_output(["rustc", "-Vv"], cwd=tree, text=True)
        inputs = {"commit": sha, "rust": rust, "sdk": sh("xcrun", "--show-sdk-build-version"),
                  "flags": build_flags(), "probe": digest(ROOT / src)}
        try:
            cached = json.loads(metadata.read_bytes())
            ready = (cached["inputs"] == inputs and cached["bench"] == digest(bench)
                     and cached["probe"] == digest(directory / probe))
        except (OSError, ValueError, KeyError, TypeError):
            ready = False
        if not ready:
            # The probe calls the tagged tokenizer. The timed benchmark source is untouched.
            # Releases before 0.27 keep the examples and the tokenizer in `nuvec-lm`.
            package = "nuvec" if (tree / src).exists() else "nuvec-lm"
            code = (ROOT / src).read_text()
            if package == "nuvec-lm":
                code = code.replace("nuvec::lm::", "nuvec_lm::")
            (tree / f"crates/{package}/examples/{probe}.rs").write_text(code)
            subprocess.run([*args[:6], package, *args[7:]], cwd=tree, check=True)
            write_atomic(metadata, {"inputs": inputs, "bench": digest(bench), "probe": digest(directory / probe)})
    return bench, f"@{sha[:12]}"


def prompt_hashes(probe: Path, snap: Path) -> list[str]:
    result = subprocess.run([probe, snap / "tokenizer.json",
                             TEXT, *map(str, REPEATS)], check=True, text=True, capture_output=True)
    return [token_digest(json.loads(line)) for line in result.stdout.splitlines()]


def token_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


PAIR_ORDER = ("AB", "BA", "BA", "AB", "AB", "BA")
PAIR_MODEL = "mlx-community/Qwen3-30B-A3B-4bit"


def compiler_activity() -> str:
    """Sample build interference outside the timed child. Never record process details."""
    try:
        result = subprocess.run(
            ["/usr/bin/pgrep", "-x", r"rustc|clang|clang\+\+"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return {0: "detected", 1: "clear"}.get(result.returncode, "unknown")


def paired_power():
    batt = sh("pmset", "-g", "batt", timeout=2)
    if "AC Power" in batt and re.search(r"\b(?:low)?powermode\s+0\b", sh("pmset", "-g", timeout=2)):
        return "ac"
    return "battery" if "Battery Power" in batt else "unknown"


def check_smoke_host() -> None:
    """Keep probes outside the timed worker and refuse uncertain measurements."""
    if paired_power() != "ac":
        raise ValueError("smoke requires AC power and normal power mode")
    activity = compiler_activity()
    if activity != "clear":
        raise ValueError(f"smoke compiler activity: {activity}. Pause builds and verify pgrep.")


def replay_directory(raw: bytes) -> Path:
    if REPLAY_HOME.parent.is_symlink() or REPLAY_HOME.is_symlink():
        raise ValueError("refusing a linked replay store")
    return REPLAY_HOME / hashlib.sha256(raw).hexdigest()


def verify_replay(folder: Path, raw: bytes) -> tuple[Path, Path]:
    """Only inspect local files. Never execute a path supplied by a record."""
    env = json.loads(raw)["environment"]
    if not env.get("probe_binary_sha256"):
        raise ValueError("missing probe_binary_sha256. A source hash cannot identify the "
                         "executable. Collect a fresh decode record.")
    if env["probe_binary_sha256"] in (env["probe_sha256"], env["nuvec"]["binary_sha256"]):
        raise ValueError("the prompt probe must have its own executable digest")
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"missing or linked local replay directory: {folder}")
    record = folder / "record.json"
    if record.is_symlink() or not record.is_file() or record.read_bytes() != raw:
        raise ValueError("replay record differs from the original")
    bench, probe = folder / "bench", folder / "bench_prompt_ids"
    for path, expected in ((bench, env["nuvec"]["binary_sha256"]),
                           (probe, env["probe_binary_sha256"])):
        if (path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK)
                or digest(path) != expected):
            raise ValueError(f"missing, changed or non-executable replay file: {path.name}")
    return bench, probe


def replay_files(raw: bytes) -> tuple[Path, Path]:
    return verify_replay(replay_directory(raw), raw)


def save_replay(record: dict, session: Path) -> Path | None:
    """Preserve only completed long decode comparisons, including failed gates."""
    models = [model for model in record["models"] if model["id"] == PAIR_MODEL]
    if len(models) != 1 or not re.fullmatch("[0-9a-f]{40}", models[0].get("snapshot", "")):
        return None
    cells = [cell for cell in models[0].get("decode", []) if cell["repeats"] == 160]
    if len(cells) != 1 or type(cells[0]["tok_s"].get("gate_pass")) is not bool:
        return None
    cell = cells[0]
    for key in ("prompt_tokens", "prompt_sha256"):
        values = cell[key]
        if values.get("nuvec") is None or values["nuvec"] != values.get("mlx_lm"):
            return None
    raw = (json.dumps(record, indent=1) + "\n").encode()
    folder = replay_directory(raw)
    REPLAY_HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.exists() or folder.is_symlink():
        verify_replay(folder, raw)
        return folder
    with tempfile.TemporaryDirectory(dir=REPLAY_HOME) as tmp:
        staged = Path(tmp) / "ready"
        staged.mkdir(mode=0o700)
        (staged / "record.json").write_bytes(raw)
        for name in ("bench", "bench_prompt_ids"):
            binary = session / name
            if binary.is_symlink() or not binary.is_file():
                raise ValueError(f"missing or linked measurement binary: {name}")
            shutil.copy2(binary, staged / name)
        verify_replay(staged, raw)
        staged.rename(folder)
    return folder


def paired_decode(source: Path, directory: Path) -> None:
    """Replay only the long decode cell. Never write into a release record."""
    from importlib.util import find_spec

    raw = source.read_bytes()
    bench, probe = replay_files(raw)
    base = json.loads(raw)
    env = base["environment"]
    model, = [m for m in base["models"] if m["id"] == PAIR_MODEL]
    cell, = [c for c in model["decode"] if c["repeats"] == 160]
    prompt_tokens = cell["prompt_tokens"]["nuvec"]
    if prompt_tokens != cell["prompt_tokens"]["mlx_lm"] or type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("unmatched prompt lengths in original record")
    revision = model["snapshot"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a pinned model revision")
    snap = snapshot(PAIR_MODEL, revision)
    if snap is None:
        raise ValueError("missing pinned model in cache")
    host = environment(None)
    for key in ("machine", "chip", "macos", "mlx", "mlx_lm", "python"):
        if host[key] != env[key]:
            raise ValueError(f"{key} differs from original record")
    if base["settings"]["max_tokens"] != MAX_TOKENS or base["settings"]["decode_eos"] != "ignored":
        raise ValueError("original decode settings differ")
    if paired_power() != "ac":
        raise ValueError("requires AC and normal power mode")
    mlx = find_spec("mlx.core")
    if not mlx or not mlx.origin:
        raise ValueError("MLX native module missing")
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"choose a new output directory: {directory}")
    prompt = prompt_hashes(probe.resolve(), snap)[REPEATS.index(160)]
    if not all(cell["prompt_sha256"][k] == prompt for k in ("nuvec", "mlx_lm")):
        raise ValueError("prompt digest differs from original record")
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "paired.json"
    files = {"A": Path(mlx.origin), "B": bench.resolve()}
    commands = {
        "A": [sys.executable, __file__, "--mlx-worker", "paired", str(snap), "160", "1"],
        "B": [str(files["B"]), "--model", str(snap), "--text", TEXT, "--repeats", "160",
              "--runs", "1", "--max-tokens", str(MAX_TOKENS), "--ignore-eos"],
    }
    record = {
        "schema": "nuvec-qwen-decode-replay-v2", "floor": 0.98, "model": PAIR_MODEL,
        "revision": revision, "precision": "4bit", "phase": "warm", "environment": host,
        "source": hashlib.sha256(raw).hexdigest(), "original": cell["tok_s"],
        "prompt": prompt, "prompt_tokens": prompt_tokens, "driver": digest(Path(__file__)),
        "artifacts": {"A": digest(files["A"]), "B": env["nuvec"]["binary_sha256"]},
        "probe_binary_sha256": env["probe_binary_sha256"],
        "nuvec": env["nuvec"], "sessions": [],
    }
    write_atomic(path, record)
    runner = Runner(argparse.Namespace(budget=0), bench, "")
    for _ in range(2):
        session = []
        record["sessions"].append(session)
        for order in PAIR_ORDER:
            pair = {"order": order, "before": paired_power(), "load": os.getloadavg(), "samples": []}
            session.append(pair)
            try:
                for key in order:
                    if paired_power() != "ac":
                        raise ValueError("power state changed")
                    artifact = digest(files[key])
                    if artifact != record["artifacts"][key] or digest(Path(__file__)) != record["driver"]:
                        raise ValueError("benchmark artifact changed")
                    before = compiler_activity()
                    rows, rss, error = runner.child(commands[key])
                    after = compiler_activity()
                    if error or len(rows) != 1:
                        raise ValueError(error or "expected one decode sample")
                    row = rows[0]
                    if row["repeats"] != 160 or row["prompt_tokens"] != prompt_tokens or row["tokens"] != MAX_TOKENS:
                        raise ValueError("worker returned a different workload")
                    if key == "A" and row["prompt"] != prompt:
                        raise ValueError("MLX prompt changed")
                    pair["samples"].append(dict(row, engine=key, artifact=artifact,
                                                prompt=prompt, rss_bytes=rss, compilers=[before, after]))
            finally:
                pair["after"] = paired_power()
                write_atomic(path, record)
            if pair["after"] != "ac":
                raise ValueError("power state changed")
    print(path)


def main() -> int:
    if sys.argv[1:2] == ["--check-replay"]:
        parser = argparse.ArgumentParser(description="Verify local replay files without running them.")
        parser.add_argument("source", type=Path)
        options = parser.parse_args(sys.argv[2:])
        try:
            bench, _ = replay_files(options.source.read_bytes())
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        print(f"verified replay files: {bench.parent}")
        return 0
    if sys.argv[1:2] == ["--paired-decode"]:
        parser = argparse.ArgumentParser(description=paired_decode.__doc__)
        for name in ("source", "directory"):
            parser.add_argument(name, type=Path)
        options = parser.parse_args(sys.argv[2:])
        try:
            paired_decode(**vars(options))
        except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 epilog="Verify saved binaries with --check-replay RECORD or run "
                                        "--paired-decode RECORD NEW_DIRECTORY.")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--sections")
    ap.add_argument("--tier", choices=sorted(TIERS), default="quick")
    ap.add_argument("--baseline", help="release to compare against (default: the latest "
                    "v* tag before HEAD)")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--regression-threshold", type=float)
    ap.add_argument("--prompt-tokens")
    ap.add_argument("--no-max-context", action="store_true")
    ap.add_argument("--concurrency")
    ap.add_argument("--out", type=Path, default=WORK / "record.json")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="with --release: accept an uncommitted tree (recorded as dirty)")
    ap.add_argument("--no-cold", action="store_true")
    ap.add_argument("--nuvec-ref")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--passes", type=int, default=PASSES)
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="use the built bench example")
    args = ap.parse_args()

    tier = TIERS[args.tier]
    sections = [s for s in (args.sections or tier.get("sections", ",".join(SECTIONS)))
                .split(",") if s]
    if args.regression_threshold is None:
        args.regression_threshold = REGRESSION
    if not REGRESSION <= args.regression_threshold <= 1:
        ap.error(f"--regression-threshold must be between {REGRESSION} and 1")
    if args.passes < 1 or args.runs < 1:
        ap.error("--passes and --runs must be positive")
    if unknown := set(sections) - set(SECTIONS):
        ap.error(f"unknown sections {sorted(unknown)}")
    if args.nuvec_ref and not args.baseline:
        # Keep the older tagged decode-only diagnostic as the default for this invocation.
        sections = [s for s in sections if s == "decode"]
    elif args.nuvec_ref and args.tier == "quick" and not args.sections:
        sections = [s for s in sections if s != "speculative"]
    if args.release and not args.nuvec_ref and not args.allow_dirty and tree_changes():
        ap.error("--release needs a clean working tree (or --allow-dirty)")
    quick = args.tier != "full"
    if quick:
        args.no_cold = True
    candidate_sha = commit(args.nuvec_ref or "HEAD")
    baseline = None
    if args.no_baseline and args.baseline:
        ap.error("choose either --no-baseline or --baseline")
    if not args.no_baseline and (not args.nuvec_ref or args.baseline):
        try:
            dirty = not args.nuvec_ref and bool(tree_changes())
            if args.baseline:
                baseline = args.baseline
            elif dirty and git("tag", "--points-at", candidate_sha, "--list", "v*"):
                baseline = git("describe", "--tags", "--abbrev=0", "--match", "v*", candidate_sha)
            else:
                baseline = previous_release(candidate_sha)
            if commit(baseline) == candidate_sha and not dirty:
                ap.error("candidate and regression baseline resolve to the same clean commit")
        except ValueError as error:
            ap.error(str(error))
    if baseline and args.tier == "smoke":
        try:
            check_smoke_host()
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    bench, tag = build(args.nuvec_ref, args.no_build)
    base, base_tag = build(baseline) if baseline else (None, "")
    runner = Runner(args, bench, tag, base, base_tag)
    env = environment(args.nuvec_ref)
    if not args.nuvec_ref:
        env["nuvec"]["source_sha256"] = source_identity()
    roster = {m: (k, e) for m, k, e in ROSTER}
    models = args.models or {"smoke": SMOKE_MODELS, "quick": QUICK_MODELS}.get(
        args.tier, [m for m, _, _ in ROSTER])
    prompt_tokens = [int(n) for n in (args.prompt_tokens or tier["prompt_tokens"]).split(",")
                     if n]
    levels = [int(n) for n in (args.concurrency or tier["concurrency"]).split(",") if n]
    session_path = WORK / "session.json"
    env["nuvec"]["binary_sha256"] = digest(bench)
    env["nuvec"]["build"] = "unverified" if args.no_build and not args.nuvec_ref else "cargo-release-default"
    env["driver_sha256"] = digest(Path(__file__))
    env["probe_sha256"] = digest(ROOT / "crates/nuvec/examples/bench_prompt_ids.rs")
    env["build_flags"] = build_flags()
    if args.nuvec_ref:
        built = json.loads((WORK / "builds" / candidate_sha / "measurement-build.json").read_bytes())
        env["rust"] = built["inputs"]["rust"].splitlines()[0]
    control = None
    if base:
        control_sha = commit(baseline)
        built = json.loads((WORK / "builds" / control_sha / "measurement-build.json").read_bytes())
        control = {"ref": baseline, "commit": control_sha, "binary_sha256": digest(base),
                   "rust": built["inputs"]["rust"].splitlines()[0], "threshold": args.regression_threshold}
    identity = {
        "harness_sha256": env["driver_sha256"], "probe_sha256": env["probe_sha256"],
        "build": env["nuvec"], "build_flags": env["build_flags"], "baseline": control, "oracle": [env["mlx"], env["mlx_lm"]],
        "machine": {key: env[key] for key in ("machine", "chip", "cpu_cores", "gpu_cores", "memory_bytes",
                                              "macos", "sdk", "power", "python", "rust")},
        "runs": args.runs, "passes": args.passes,
        "tier": args.tier, "sections": sections, "lengths": prompt_tokens, "levels": levels,
        "cold": not args.no_cold, "max_context": not args.no_max_context,
        "probes": {name: digest(binary.with_name("bench_prompt_ids"))
                   for name, binary in (("bench", bench), ("base", base))
                   if binary and binary.with_name("bench_prompt_ids").exists()},
        "snapshots": {model: snap.name if (snap := snapshot(model)) else None for model in models},
    }
    if "bench" in identity["probes"]:
        env["probe_binary_sha256"] = identity["probes"]["bench"]
    WORK.mkdir(parents=True, exist_ok=True)
    if args.resume:
        saved = json.loads(session_path.read_text()) if session_path.is_file() else {}
        folder = saved.get("folder", "")
        if (saved.get("identity") != identity or not re.fullmatch(r"session-[a-z0-9_]+", folder)
                or not (WORK / folder).is_dir()):
            ap.error("cached measurements have a different session identity; start without --resume")
        runner.work = WORK / folder
    else:
        runner.work = Path(tempfile.mkdtemp(prefix="session-", dir=WORK))
        shutil.copy2(bench, runner.work / "bench")
        for binary, name in ((bench, "bench_prompt_ids"), (base, "base_prompt_ids")):
            if binary and binary.with_name("bench_prompt_ids").exists():
                shutil.copy2(binary.with_name("bench_prompt_ids"), runner.work / name)
        if base:
            shutil.copy2(base, runner.work / "base")
        write_atomic(session_path, {"identity": identity, "folder": runner.work.name})
    runner.bench = runner.work / "bench"
    if digest(runner.bench) != env["nuvec"]["binary_sha256"]:
        ap.error("cached candidate binary differs from session identity")
    if base:
        runner.base = runner.work / "base"
        if digest(runner.base) != control["binary_sha256"]:
            ap.error("cached control binary differs from session identity")
    for name, expected in identity["probes"].items():
        if digest(runner.work / f"{name}_prompt_ids") != expected:
            ap.error(f"cached {name} tokenizer probe differs from session identity")
    results = []
    try:
        for model in models:
            kind, extras = roster.get(model, ("dense", []))
            extras = [] if quick else extras
            entry = run_model(runner, model, kind, extras, sections, prompt_tokens, levels)
            if (baseline and args.tier == "smoke" and not args.sections
                    and not args.models and not args.prompt_tokens):
                require_smoke(entry, args.passes * args.runs)
            # Keep the initial samples and append one fresh matched pass for each
            # suspected section. All samples that triggered a confirmation remain visible.
            if again := suspects(entry, args.regression_threshold):
                print(f"  {slug(model)}: re-measuring {', '.join(sorted(again))}",
                      file=sys.stderr, flush=True)
                runner.extra = 1
                redo = run_model(runner, model, kind, extras, [x for x in sections
                                 if x in again], prompt_tokens, levels)
                runner.extra = 0
                require_confirmation(entry, redo, again, args.runs)
                for key in ("decode", "memory", "load", "concurrency"):
                    if key in redo:
                        entry[key] = redo[key]
                for key, value in redo.get("ttft", {}).items():
                    entry.setdefault("ttft", {})[key] = value
            results.append(entry)
    except ValueError as error:
        print(f"{model}: incomplete measurement: {error}", file=sys.stderr)
        return 1
    except OutOfBudget:
        print(f"budget spent after {len(results)} of {len(models)} models; run again with "
              "--resume", file=sys.stderr)
        return 3
    settings = {
        "tier": args.tier, "decode_eos": "ignored",
        "passes": args.passes, "runs_per_pass": args.runs, "max_tokens": MAX_TOKENS,
        "prompt_tokens": prompt_tokens, "legacy_repeats": REPEATS,
        "extra_prompt_tokens": {m: e for m, _, e in ROSTER if e and m in models},
        "concurrency": {"levels": levels, "prompt_tokens": CONC_PROMPT,
                        "max_tokens": CONC_TOKENS, "eos": "ignored"},
        "load": {"samples": len(warm_load_orders(runner.engines())),
                 "warm_orders": [list(order) for order in warm_load_orders(runner.engines())], "first_token_prompt_tokens": 16,
                 "cold_method": None if args.no_cold else "sudo -n purge"},
        "memory": {"method": "peak_with_mapped-vs-get_peak_memory+ru_maxrss",
                   "note": "nuvec counts mapped files whole; both engines copy unaligned "
                           "(mlx-community) checkpoints once"},
        "gates": {"gate": GATE, "goal": GOAL},
    }
    if args.nuvec_ref:
        settings["baseline"] = {"ref": args.nuvec_ref, "commit": env["nuvec"]["commit"]}
    if baseline:
        settings["regression_baseline"] = control
    record = {
        "schema": "nuvec-parity-record", "schema_version": 1,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "environment": env, "settings": settings, "sections": sections,
        "models": results, "summary": summary(results, args.regression_threshold),
    }
    if digest(Path(__file__)) != env["driver_sha256"]:
        ap.error("benchmark driver changed during measurements; start a fresh run")
    validate(record, "parity-record-v1.schema.json")
    out = args.out
    if args.release:
        if not args.nuvec_ref and (unexpected := tree_changes()) and not args.allow_dirty:
            print(f"unexpected changes during the run: {unexpected}", file=sys.stderr)
            return 1
        version = env["nuvec"]["version"]
        tagged = (not env["nuvec"]["dirty"] and env["nuvec"]["build"] != "unverified" and
                  git("rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}") == candidate_sha)
        cohort = version if tagged else "unreleased"
        out, sha = archive_report(record, BENCH_DIR / cohort)
        add_to_index(cohort, {"kind": "performance-only", "tier": args.tier,
                              "machine": machine_slug(env), "path": str(out.relative_to(BENCH_DIR)),
                              "sha256": sha})
    else:
        write_atomic(out, record)
    print(markdown(record))
    print(f"\nrecord: {out}")
    try:
        if folder := save_replay(record, runner.work):
            print(f"local replay: {folder / 'record.json'}")
    except (OSError, ValueError) as exc:
        ap.error(f"record saved, but replay archive failed: {exc}")
    return 4 if record["summary"].get("regressions") else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--mlx-worker":
        mlx_worker(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(main())
