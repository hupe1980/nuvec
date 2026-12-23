# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "mlx-lm==0.32.2", "numpy"]
# ///
"""Check nuvec's numerical fixtures and frozen greedy prompts against the pinned MLX."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from bench_parity import ROOT, environment, snapshot, source_identity, write_atomic
from release_evidence import checkout, commit, digest

GENERATOR = ROOT / "scripts/fixtures/elementwise_fixtures.py"
FIXTURE = Path("crates/nuvec-core/tests/fixtures/elementwise.txt")
PROMPTS = Path("scripts/fixtures/qualification")
MODELS = ("Qwen3-8B-4bit", "Qwen3.5-9B-4bit")


def driver_digests():
    scripts = ROOT / "scripts"
    drivers = (
        scripts / "qualify_mlx.py",
        scripts / "greedy_reference.py",
        GENERATOR,
        scripts / "bench_parity.py",
        scripts / "release_evidence.py",
    )
    return {path.name: digest(path) for path in drivers}


def report_path(output, fixture_only):
    if output is None:
        directory = ROOT / ".qualification"
        directory.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=directory, prefix="run-"))
        output = run / ("fixtures.json" if fixture_only else "report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch(mode=0o600, exist_ok=False)
    return output


def fixture_rows(raw, mlx):
    """Check the tagged oracle before spending time on the GPU."""
    lines = raw.decode("ascii").splitlines()
    if not lines or lines[0] != f"# mlx={mlx} chunks=16":
        raise ValueError(f"expected MLX {mlx} fixture with 16 chunks")
    ops = {
        (device, dtype): set()
        for device in ("cpu", "gpu")
        for dtype in ("float16", "bfloat16", "float32")
    }
    for i, line in enumerate(lines[1:], 2):
        fields = line.split()
        group = ops.get(tuple(fields[:2]))
        if group is None or len(fields) != 19 or any(
            not word.isdecimal() or int(word) >= 2**64 for word in fields[3:]
        ):
            raise ValueError(f"invalid fixture row {i}")
        op = fields[2]
        if op in group:
            raise ValueError(f"duplicate fixture row {i}")
        group.add(op)
    expected = ops["cpu", "float32"]
    if len(expected) != 56 or any(group != expected for group in ops.values()):
        raise ValueError("incomplete or inconsistent fixture operations")
    return len(lines) - 1


def prepare_models(tree, work):
    """Freeze the measured revision's prompt bytes before starting any GPU work."""
    inputs = []
    for name in MODELS:
        raw = (tree / PROMPTS / f"{name}.json").read_bytes()
        corpus = json.loads(raw)
        model = f"mlx-community/{name}"
        revision = corpus["snapshot"]
        if corpus["model"] != model or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"invalid frozen identity for {name}")
        checkpoint = snapshot(model, revision)
        if not checkpoint or checkpoint.is_symlink() or checkpoint.name != revision:
            raise ValueError(f"missing or redirected checkpoint {model} at {revision}")
        lengths = [len(c["prompt"]) for c in corpus["cases"]]
        if lengths != [24, 200, 1000, 1537, 2048, 3500, 4350, 8192]:
            raise ValueError(f"unexpected frozen prompt lengths for {name}")
        index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())
        shards = set(index["weight_map"].values())
        if not shards or shards != {p.name for p in checkpoint.glob("*.safetensors")}:
            raise ValueError(f"missing or unexpected shards for {name}")
        for file in ("config.json", "tokenizer.json", "tokenizer_config.json", *shards):
            path = checkpoint / file
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty {name}/{file}")
        corpus_path = work / f"{name}-prompts.json"
        corpus_path.write_bytes(raw)
        inputs.append((name, corpus_path, corpus, checkpoint))
    return inputs


def checkpoint_report(dest, report, phase):
    report["phase"] = phase
    write_atomic(dest, report)
    print(f"{dest}: {phase}", flush=True)


def stream_cases(command, tree, cargo_env, report, dest):
    cases = report["greedy"][-1]["cases"]
    with subprocess.Popen(
        command, cwd=tree, env=cargo_env, text=True, stdout=subprocess.PIPE
    ) as replay:
        try:
            for line in replay.stdout:
                case = json.loads(line)
                cases.append(case)
                write_atomic(dest, report)
                print(
                    f"  {case['prompt_tokens']} prompt tokens: {case['status']}",
                    flush=True,
                )
        except BaseException:
            replay.kill()
            raise
        if replay.wait():
            raise subprocess.CalledProcessError(replay.returncode, command)


def check_models(work, report, tree, cargo_env, inputs, dest):
    for name, corpus_path, corpus, checkpoint in inputs:
        model = corpus["model"]
        checkpoint_report(dest, report, f"reference {name}")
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
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            check=True,
        )
        generated = json.loads(reference.read_bytes())
        if (
            generated["snapshot"] != checkpoint.name
            or [c["prompt"] for c in generated["cases"]]
            != [c["prompt"] for c in corpus["cases"]]
            or any(len(c["tokens"]) != 256 for c in generated["cases"])
        ):
            raise ValueError(f"{model}: reference differs from frozen workload")
        report.setdefault("greedy", []).append(
            {
                "model": model,
                "snapshot": checkpoint.name,
                "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
                "cases": [],
            }
        )
        checkpoint_report(dest, report, f"replay {name}")
        stream_cases(
            [
                "cargo",
                "run",
                "--locked",
                "--quiet",
                "--release",
                "-p",
                "nuvec",
                "--example",
                "greedy_parity",
                "--",
                "--model",
                checkpoint,
                "--reference",
                reference,
                "--jsonl",
            ],
            tree,
            cargo_env,
            report,
            dest,
        )
        cases = report["greedy"][-1]["cases"]
        expected = [len(case["prompt"]) for case in corpus["cases"]]
        if [c["prompt_tokens"] for c in cases] != expected or not all(
            c["status"] == "pass" and c["matched_tokens"] == 256 for c in cases
        ):
            raise ValueError(f"{model}: incomplete greedy replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="inspect the host and frozen inputs without building or running models",
    )
    mode.add_argument(
        "--fixture-only", action="store_true", help="skip model generation"
    )
    parser.add_argument(
        "--nuvec-ref", help="qualify an isolated checkout of this revision"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="new report file (default: unique run under .qualification/)",
    )
    args = parser.parse_args()
    try:
        dest = report_path(args.out, args.fixture_only)
    except OSError as error:
        parser.error(str(error))
    directory = ROOT / "target/qualification"
    scope = (
        "preflight" if args.preflight else "fixtures" if args.fixture_only else "full"
    )
    report = {"status": "running", "mode": scope}
    checkpoint_report(dest, report, "preflight")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        report.update(mlx=version("mlx"), mlx_lm=version("mlx-lm"))
        with (
            checkout(args.nuvec_ref) as tree,
            tempfile.TemporaryDirectory(dir=directory) as temp,
        ):
            revision = commit("HEAD", tree)
            report["environment"] = environment(revision if args.nuvec_ref else None)
            if not args.nuvec_ref:
                report["environment"]["nuvec"]["source_sha256"] = source_identity()
            report["environment"]["rust"] = subprocess.check_output(
                ["rustc", "-V"], cwd=tree, text=True
            ).strip()
            report["driver_sha256"] = driver_digests()
            cargo_env = dict(os.environ)
            if args.nuvec_ref:
                cargo_env["CARGO_TARGET_DIR"] = str(directory / revision / "cargo")
            work = Path(temp)
            oracle = (tree / FIXTURE).read_bytes()
            report["fixture_rows"] = fixture_rows(oracle, report["mlx"])
            report["fixture_sha256"] = hashlib.sha256(oracle).hexdigest()
            if not args.fixture_only:
                inputs = prepare_models(tree, work)
                report["inputs"] = [
                    {
                        "model": corpus["model"],
                        "snapshot": path.name,
                        "prompts": len(corpus["cases"]),
                        "corpus_sha256": digest(frozen),
                    }
                    for _, frozen, corpus, path in inputs
                ]
            report["free_bytes"] = shutil.disk_usage(directory).free
            report["metal_compiler_available"] = (
                bool(shutil.which("xcrun"))
                and subprocess.run(
                    ["xcrun", "metal", "--version"], capture_output=True, check=False
                ).returncode
                == 0
            )
            if args.preflight:
                if not report["metal_compiler_available"]:
                    print(
                        "Offline Metal compiler unavailable. Check the shader compilation mode before timing.",
                        file=sys.stderr,
                    )
                report.update(status="inputs-ready", phase="complete")
                write_atomic(dest, report)
                print(
                    f"{dest}: inputs ready, {report['free_bytes'] / 2**30:.1f} GiB free, "
                    f"{report['environment']['swap_used_bytes_at_start'] / 2**30:.1f} GiB swap in use"
                )
                return 0
            checkpoint_report(dest, report, "generate fixtures")
            fixture, meta = work / "elementwise.txt", work / "machine.json"
            subprocess.run(
                [
                    sys.executable,
                    GENERATOR,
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
            if observed != oracle:
                raise ValueError(
                    f"generated MLX {report['mlx']} fixture differs from {FIXTURE.name}"
                )
            checkpoint_report(dest, report, "replay fixtures")
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--locked",
                    "-p",
                    "nuvec-core",
                    "--test",
                    "elementwise",
                    "--test",
                    "mlx",
                ],
                cwd=tree,
                env={
                    **cargo_env,
                    "NUVEC_REQUIRE_GPU": "1",
                    "NUVEC_REQUIRE_CPU_PROFILE": "1",
                },
                check=True,
            )
            if not args.fixture_only:
                report["replay_source_sha256"] = digest(
                    tree / "crates/nuvec/examples/greedy_parity.rs"
                )
                check_models(work, report, tree, cargo_env, inputs, dest)
        report.update(status="passed", phase="complete")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ImportError,
        subprocess.CalledProcessError,
        KeyboardInterrupt,
    ) as error:
        report.update(status="failed", reason=str(error) or type(error).__name__)
    write_atomic(dest, report)
    print(dest, report["status"], report.get("reason", ""))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
