"""Generate and score the fixed six-task Rust adapter comparison."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import heldout_adapter as study

ROOT = study.ROOT
TASKS = ROOT / "scripts/fixtures/qualification/completions/tasks.json"
TASKS_SHA = "48bdefb3ef55ccfd007222416a0693de0eb1831365c6a7dc5cab46e905a73e3c"
PRIMARY = ROOT / "site/static/experiments/moe-heldout-adapter-m4-pro.json"
PUBLIC = ROOT / "site/static/experiments/moe-rust-completions-m4-pro.json"
PROMPT_FILES = {
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "special_tokens_map.json": "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
}
U64_MAX = 2**64 - 1
WORDS = {
    "if",
    "else",
    "as",
    "true",
    "false",
    "core",
    "cmp",
    "u8",
    "u16",
    "u32",
    "u64",
    "u128",
    "usize",
    "MAX",
    "MIN",
    "min",
    "max",
    "clamp",
    "saturating_add",
    "saturating_sub",
    "saturating_mul",
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "checked_add",
    "checked_sub",
    "checked_mul",
    "checked_div",
    "unwrap_or",
    "div_ceil",
    "midpoint",
    "from",
}
TOKEN = re.compile(
    r"\s+|0x[0-9a-fA-F_]+(?:u(?:8|16|32|64|128|size))?|[0-9][0-9_]*(?:u(?:8|16|32|64|128|size))?"
    r"|[a-zA-Z_]\w*|::|<<|>>|<=|>=|==|!=|&&|\|\||[(){}.+*/%<>&|^,-]",
    re.ASCII,
)

# Only the trusted harness runs in Node. The guest receives primitive u64s,
# exports solve, and has no imports, WASI handles, or host callback.
WASM_RUNNER = """
const fs = require('node:fs');
const module_ = new WebAssembly.Module(fs.readFileSync(process.argv[1]));
if (WebAssembly.Module.imports(module_).length) throw Error('unexpected imports');
const solve = new WebAssembly.Instance(module_, {}).exports.solve;
const args = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(args.map(row => {
  try { return BigInt.asUintN(64, solve(...row.map(BigInt))).toString(); }
  catch (e) { if (e instanceof WebAssembly.RuntimeError) return null; throw e; }
})));
"""


def cohort():
    study.require(study.capacity.digest(TASKS) == TASKS_SHA, "the frozen Rust task manifest changed")
    return json.loads(TASKS.read_bytes())


def prompt(task, manifest):
    signature = ", ".join(f"{name}: u64" for name in task["arguments"])
    return manifest["prompt"].format(requirement=task["requirement"], signature=signature)


def expression(text, task):
    """Admit bounded integer expressions. No item declarations, macros, or host paths."""
    if len(text.encode()) > 2048:
        return None
    text = text.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:rust)?\s*\n(.*?)\n```", text, re.DOTALL)
        if not match:
            return None
        text = match[1].strip()
    if not text or not text.isascii() or "//" in text or "/*" in text:
        return None
    allowed = WORDS.union(task["arguments"])
    pos, count, nesting = 0, 0, []
    while pos < len(text):
        match = TOKEN.match(text, pos)
        if not match:
            return None
        pos = match.end()
        token = match[0]
        if token.isspace():
            continue
        count += 1
        if count > 256 or ((token.isidentifier() or token.startswith("_")) and token not in allowed):
            return None
        if token in ("(", "{"):
            nesting.append(token)
            if len(nesting) > 24:
                return None
        if token in (")", "}") and (not nesting or nesting.pop() != {")": "(", "}": "{"}[token]):
            return None
    return None if nesting else text


def score(text, task, work):
    body = expression(text, task)
    if body is None:
        return {"status": "unsupported", "actual": []}
    signature = ", ".join(f"{arg}: u64" for arg in task["arguments"])
    rust = (
        "#![no_std]\n#[panic_handler] fn panic(_: &core::panic::PanicInfo<'_>) -> ! "
        "{ core::arch::wasm32::unreachable() }\n"
        f'#[no_mangle] pub extern "C" fn solve({signature}) -> u64 {{\n{body}\n}}\n'
    )
    module = work / "answer.wasm"
    built = subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--target=wasm32-unknown-unknown",
            "--crate-type=cdylib",
            "--crate-name=answer",
            "-Coverflow-checks=yes",
            "-Cpanic=abort",
            "-Awarnings",
            "-o",
            module,
            "-",
        ],
        input=rust,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if built.returncode != 0:
        if (
            built.returncode < 0
            or "internal compiler error" in built.stderr
            or "linking with" in built.stderr
        ):
            raise RuntimeError(f"Rust compiler failed: {built.stderr[-1000:]}")
        return {"status": "compile-error", "actual": []}
    study.require(module.stat().st_size <= 2**20, "compiled expression exceeds module size limit")
    vectors = task["vectors"]
    # Decimal strings preserve values above JavaScript's Number precision.
    inputs = [[str(i) for i in row[:-1]] for row in vectors]
    ran = subprocess.run(
        ["node", "--max-old-space-size=64", "-e", WASM_RUNNER, module],
        input=json.dumps(inputs),
        text=True,
        capture_output=True,
        check=True,
        timeout=5,
    )
    actual = [None if v is None else int(v) for v in json.loads(ran.stdout)]
    if None in actual:
        status = "trap"
    else:
        status = "pass" if actual == [v[-1] for v in vectors] else "wrong-result"
    return {"status": status, "actual": actual}


def verify_controls(manifest, work):
    for task in manifest["cases"]:
        result = score(task["control"], task, work)
        study.require(
            result["status"] == "pass", f"{task['id']}: reference failed; verify Rust target and Node"
        )


def entries(manifest):
    for i, task in enumerate(manifest["cases"]):
        for state in ("adapter", "base") if i % 2 else ("base", "adapter"):
            yield task, state


def summary(manifest, observations):
    results = {
        s: {r["id"]: r["score"]["status"] for r in observations if r["state"] == s}
        for s in ("base", "adapter")
    }
    changes = {"gained": [], "lost": [], "both_pass": [], "both_fail": []}
    for task in manifest["cases"]:
        key = task["id"]
        pair = tuple(results[s][key] == "pass" for s in ("base", "adapter"))
        label = {
            (False, True): "gained",
            (True, False): "lost",
            (True, True): "both_pass",
            (False, False): "both_fail",
        }[pair]
        changes[label].append(key)
    delta = len(changes["gained"]) - len(changes["lost"])
    return {
        "passed": {s: sum(v == "pass" for v in states.values()) for s, states in results.items()},
        "paired": changes,
        "delta_tasks": delta,
        "outcome": "more" if delta > 0 else "fewer" if delta < 0 else "tie",
    }


def check(report, manifest, *, rescore=False):
    primary = json.loads(PRIMARY.read_bytes())
    study.require(report["schema"] == 1 and report["cohort_sha256"] == TASKS_SHA, "different protocol")
    study.require(report["primary_sha256"] == study.capacity.digest(PRIMARY), "different training report")
    study.require(
        report["adapter"] == primary["training"]["adapted"]
        and report["snapshot"] == primary["recipe"]["snapshot"],
        "different weights",
    )
    study.require(report["prompt_files"] == PROMPT_FILES, "different chat template or decoding configuration")
    host = report["host"]
    study.require(
        all(isinstance(host[k], str) and host[k] for k in ("chip", "rustc", "node", "macos"))
        and type(host["memory_bytes"]) is int
        and host["memory_bytes"] > 0,
        "missing host context",
    )
    for key in ("worker_sha256", "scorer_sha256"):
        study.require(bool(re.fullmatch(r"[a-f0-9]{64}", report[key])), "invalid worker identity")
    observations = report["observations"]
    expected = list(entries(manifest))
    study.require(len(observations) == len(expected), "incomplete comparison")
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        if rescore:
            verify_controls(manifest, work)
        prompt_tokens = {}
        for (task, state), row in zip(expected, observations, strict=True):
            ident = task["id"]
            digest = hashlib.sha256(prompt(task, manifest).encode()).hexdigest()
            study.require(
                (row["id"], row["state"], row["prompt_sha256"]) == (ident, state, digest),
                "wrong task, state or prompt",
            )
            out = row["completion"]
            study.require(isinstance(out, str) and len(out.encode()) <= 8192, "invalid response")
            stats = row["generation"]
            n = stats["generated_tokens"]
            study.require(type(n) is int and 0 <= n <= manifest["max_tokens"], "invalid completion length")
            count = stats["prompt_tokens"]
            study.require(
                type(count) is int and count > 0 and prompt_tokens.setdefault(ident, count) == count,
                "different paired prompt lengths",
            )
            wall, elapsed = row["process_seconds"], stats["generation_seconds"]
            study.require(
                all(type(v) in (int, float) and math.isfinite(v) for v in (wall, elapsed))
                and 0 < elapsed <= wall,
                "invalid process or generation time",
            )
            for v in (stats["peak_allocator_bytes"], row["peak_rss_bytes"]):
                study.require(type(v) is int and v > 0, "missing measured peak")
            outcome = row["score"]
            label, actual = outcome["status"], outcome["actual"]
            valid = expression(out, task) is not None
            study.require((label == "unsupported") == (not valid), "response language mismatch")
            if label in ("unsupported", "compile-error"):
                study.require(actual == [], "unexecuted expression has results")
            else:
                study.require(
                    isinstance(actual, list)
                    and len(actual) == len(task["vectors"])
                    and all(v is None or type(v) is int and 0 <= v <= U64_MAX for v in actual),
                    "invalid execution values",
                )
                wanted = [v[-1] for v in task["vectors"]]
                inferred = "trap" if None in actual else "pass" if actual == wanted else "wrong-result"
                study.require(label == inferred, "incorrect behavior verdict")
            if rescore:
                study.require(score(out, task, work) == outcome, f"{ident}/{state}: execution differs")
    computed = summary(manifest, observations)
    study.require(computed == report["summary"], "wrong paired outcome")
    return computed


def verify_model(model, recipe):
    study.require(
        model.name == recipe["snapshot"]
        and study.capacity.digest(model / "config.json") == recipe["config_sha256"]
        and study.capacity.digest(model / "tokenizer.json") == recipe["corpus"]["tokenizer_sha256"]
        and {p.name: study.capacity.digest(p) for p in model.glob("*.safetensors")} == recipe["shards"],
        "wrong frozen model or tokenizer",
    )
    config_hashes = {p.name: study.capacity.digest(p) for p in (model / name for name in PROMPT_FILES)}
    alternate_templates = [
        model / "generation_config.json",
        model / "chat_template.jinja",
        *model.glob("additional_chat_templates/*.jinja"),
    ]
    study.require(
        config_hashes == PROMPT_FILES and not any(p.exists() for p in alternate_templates),
        "different chat template or decoding configuration",
    )


def identity(adapter, worker):
    return {
        "cohort_sha256": study.capacity.digest(TASKS),
        "primary_sha256": study.capacity.digest(PRIMARY),
        "adapter": study.adapter_identity(adapter),
        "worker_sha256": study.capacity.digest(worker),
        "scorer_sha256": study.capacity.digest(Path(__file__)),
    }


def collect(args, manifest):
    primary = json.loads(PRIMARY.read_bytes())
    recipe = primary["recipe"]
    model, adapter, worker = args.model.resolve(), args.adapter.resolve(), args.binary.resolve()
    study.require(not args.out.exists(), "choose a new output file")
    study.require(study.adapter_identity(adapter) == primary["training"]["adapted"], "wrong trained adapter")
    study.require(platform.system() == "Darwin", "fresh collection requires macOS process RSS accounting")
    observations = []
    before = identity(adapter, worker)
    study.require(before["cohort_sha256"] == TASKS_SHA, "task manifest changed")
    verify_model(model, recipe)
    context = {
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "macos": platform.mac_ver()[0],
        "rustc": subprocess.check_output(["rustc", "-V"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
    }
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        # Execute private copies so an independently rebuilt binary or replaced
        # adapter directory cannot mix parameter states within the paired run.
        frozen_worker = Path(shutil.copy2(worker, work / "generate"))
        frozen_adapter = work / "adapter"
        frozen_adapter.mkdir()
        for filename in ("adapters.safetensors", "adapter_config.json"):
            shutil.copyfile(adapter / filename, frozen_adapter / filename)
        study.require(identity(frozen_adapter, frozen_worker) == before, "inputs changed during staging")
        verify_controls(manifest, work)
        for task, state in entries(manifest):
            text = prompt(task, manifest)
            cmd = [
                "/usr/bin/time",
                "-l",
                frozen_worker,
                "--model",
                model,
                "--prompt",
                "-",
                "--temp",
                "0",
                "--max-tokens",
                str(manifest["max_tokens"]),
                "--chat-template-config",
                '{"enable_thinking":false}',
                "--raw-output",
            ]
            if state == "adapter":
                cmd.extend(["--adapter-path", frozen_adapter])
            start = time.monotonic()
            run = subprocess.run(
                cmd,
                input=text.encode(),
                capture_output=True,
                env={**os.environ, "LC_ALL": "C"},
                timeout=180,
                check=True,
            )
            wall = time.monotonic() - start
            stderr = run.stderr.decode()
            (metrics,) = (json.loads(s[9:]) for s in stderr.splitlines() if s.startswith("GENERATE "))
            (rss,) = re.findall(r"^\s*(\d+)\s+maximum resident set size\s*$", stderr, re.MULTILINE)
            out = run.stdout.decode()
            record = {
                "id": task["id"],
                "state": state,
                "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "completion": out,
                "generation": metrics,
                "process_seconds": wall,
                "peak_rss_bytes": int(rss),
                "score": score(out, task, work),
            }
            observations.append(record)
            print(f"{task['id']:16} {state:7} {record['score']['status']}", flush=True)
        study.require(identity(frozen_adapter, frozen_worker) == before, "staged inputs changed")
    verify_model(model, recipe)
    study.require(identity(adapter, worker) == before, "inputs changed during collection")
    report = {
        "schema": 1,
        **before,
        "snapshot": recipe["snapshot"],
        "prompt_files": PROMPT_FILES,
        "host": context,
        "observations": observations,
        "summary": summary(manifest, observations),
    }
    check(report, manifest)
    study.write_once(args.out, report)
    return report["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("check", help="inspect and verify the published comparison offline")
    cmd.add_argument("report", type=Path, nargs="?", default=PUBLIC)
    cmd.add_argument("--rescore", action="store_true", help="recompile and execute the archived responses")
    run = sub.add_parser("collect", help="generate one fresh base/adapter response per task on a Mac")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--adapter", type=Path, required=True)
    run.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/generate")
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = cohort()
    try:
        if args.action == "check":
            report = study.load_report(args.report)
            result = check(report, manifest, rescore=args.rescore)
            print("Task              Base            Adapter         Generation seconds (base / adapter)")
            for case in manifest["cases"]:
                pair = {r["state"]: r for r in report["observations"] if r["id"] == case["id"]}
                base, adapter = pair["base"], pair["adapter"]
                print(
                    f"{case['id']:16}  {base['score']['status']:14}  {adapter['score']['status']:14}  "
                    f"{base['generation']['generation_seconds']:.3f} / {adapter['generation']['generation_seconds']:.3f}"
                )
            for state in ("base", "adapter"):
                rows = [r for r in report["observations"] if r["state"] == state]
                wall = statistics.median(r["process_seconds"] for r in rows)
                rss = max(r["peak_rss_bytes"] for r in rows)
                metal = max(r["generation"]["peak_allocator_bytes"] for r in rows)
                print(
                    f"{state}: median process {wall:.3f} s, peak RSS {rss / 2**30:.2f} GiB, "
                    f"peak Metal allocator {metal / 2**30:.2f} GiB (mapped weights excluded)"
                )
        else:
            result = collect(args, manifest)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"rust-completion-quality: {err}\n")
    print(
        f"Passed all eight checks: base {result['passed']['base']}/6, adapter {result['passed']['adapter']}/6 "
        f"(change {result['delta_tasks']:+d} tasks)."
    )


if __name__ == "__main__":
    main()
