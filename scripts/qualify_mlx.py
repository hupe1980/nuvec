# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "numpy"]
# ///
"""Check nuvec's numerical fixtures and frozen greedy prompts against the pinned MLX."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from bench_parity import ROOT, environment, snapshot, source_identity, write_atomic
from release_evidence import checkout, commit, digest

FIXTURE = Path("crates/nuvec-core/tests/fixtures/elementwise.txt")
PROMPTS = ROOT / "scripts/fixtures/qualification"
MODELS = ("Qwen3-8B-4bit", "Qwen3.5-9B-4bit")


def check_models(work, report, tree, cargo_env):
    for name in MODELS:
        corpus_path = PROMPTS / f"{name}.json"
        corpus = json.loads(corpus_path.read_bytes())
        model = corpus["model"]
        checkpoint = snapshot(model, corpus["snapshot"])
        if not checkpoint:
            raise ValueError(f"missing checkpoint {model} at {corpus['snapshot']}")
        reference = work / f"{name}.json"
        subprocess.run(
            [
                sys.executable,
                ROOT / "scripts/greedy_reference.py",
                checkpoint,
                "--prompts-from",
                corpus_path,
                "--out",
                reference,
            ],
            cwd=ROOT,
            check=True,
        )
        replay = subprocess.run(
            [
                "cargo",
                "run",
                "--quiet",
                "--release",
                "-p",
                "nuvec-lm",
                "--example",
                "greedy_parity",
                "--",
                "--model",
                checkpoint,
                "--reference",
                reference,
                "--jsonl",
            ],
            cwd=tree,
            env=cargo_env,
            text=True,
            stdout=subprocess.PIPE,
            check=False,
        )
        cases = [json.loads(line) for line in replay.stdout.splitlines()]
        report.setdefault("greedy", []).append(
            {
                "model": model,
                "snapshot": checkpoint.name,
                "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                "cases": cases,
            }
        )
        replay.check_returncode()
        expected = [len(case["prompt"]) for case in corpus["cases"]]
        if [c["prompt_tokens"] for c in cases] != expected or not all(
            c["status"] == "pass" and c["matched_tokens"] == 256 for c in cases
        ):
            raise ValueError(f"{model}: incomplete greedy replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-only", action="store_true", help="skip model generation")
    parser.add_argument("--nuvec-ref", help="qualify an isolated checkout of this revision")
    args = parser.parse_args()
    directory = ROOT / "target/qualification"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / ("fixtures.json" if args.fixture_only else "report.json")
    report = {"mlx": version("mlx"), "mlx_lm": version("mlx-lm")}
    try:
        with checkout(args.nuvec_ref) as tree, tempfile.TemporaryDirectory(dir=directory) as temp:
            revision = commit("HEAD", tree)
            report["environment"] = environment(revision if args.nuvec_ref else None)
            if not args.nuvec_ref:
                report["environment"]["nuvec"]["source_sha256"] = source_identity()
            report["environment"]["rust"] = subprocess.check_output(["rustc", "-V"], cwd=tree, text=True).strip()
            report["mode"] = "fixtures" if args.fixture_only else "full"
            report["driver_sha256"] = {name: digest(ROOT / "scripts" / name) for name in
                                       ("qualify_mlx.py", "greedy_reference.py", "elementwise_fixtures.py",
                                        "bench_parity.py", "release_evidence.py")}
            cargo_env = dict(os.environ)
            if args.nuvec_ref:
                cargo_env["CARGO_TARGET_DIR"] = str(directory / revision / "cargo")
            work = Path(temp)
            fixture, meta = work / "elementwise.txt", work / "machine.json"
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "scripts/elementwise_fixtures.py",
                    "--out",
                    fixture,
                    "--metadata",
                    meta,
                ],
                cwd=ROOT,
                check=True,
            )
            machine = json.loads(meta.read_bytes())
            report["machine"] = machine
            if not str(machine.get("architecture", "")).startswith("applegpu"):
                raise ValueError("qualification requires a physical Apple GPU")
            observed = fixture.read_bytes()
            if observed != (tree / FIXTURE).read_bytes():
                raise ValueError(
                    f"generated MLX {report['mlx']} fixture differs from {FIXTURE.name}"
                )
            report["fixture_rows"] = len(observed.splitlines()) - 1
            report["fixture_sha256"] = hashlib.sha256(observed).hexdigest()
            subprocess.run(
                ["cargo", "test", "-p", "nuvec-core", "--test", "elementwise", "--test", "mlx"],
                cwd=tree,
                env={**cargo_env, "NUVEC_REQUIRE_GPU": "1", "NUVEC_REQUIRE_CPU_PROFILE": "1"},
                check=True,
            )
            if not args.fixture_only:
                report["replay_source_sha256"] = digest(tree / "crates/nuvec-lm/examples/greedy_parity.rs")
                check_models(work, report, tree, cargo_env)
        report["status"] = "passed"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        report.update(status="failed", reason=str(error))
    write_atomic(dest, report)
    print(dest, report["status"], report.get("reason", ""))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
