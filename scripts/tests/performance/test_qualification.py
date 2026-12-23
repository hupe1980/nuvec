# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema==4.23.0"]
# ///
"""Check quick-tier benchmark coverage, ratios, and comparison failures."""

import copy
import io
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_parity as parity
import qualify_mlx as qualification
import validate_parity as validator
from bench_parity import (
    BENCH_DIR,
    QUICK_MODELS,
    REPEATS,
    ROOT,
    Runner,
    markdown,
    run_model,
    summary,
    warm_load_orders,
)
from confirm_warm_load import measured_peers
from release_evidence import digest, previous_release, release_commit, replay_driver
from validate_parity import (
    CandidateRegression,
    compare,
    publish,
    require_quick,
    require_release,
    validate,
)

from scripts.tests.reports import changed


def quick():
    metric = {"samples": [1.0] * 4}
    pair = {"nuvec": metric, "mlx_lm": metric, "baseline": metric, "vs_baseline": 1.0}
    sample = {
        "status": "ok",
        "snapshot": "revision",
        "decode": [{"repeats": r, "tok_s": pair} for r in REPEATS],
        "ttft": {"lengths": [{"prompt_tokens": 2048, "ttft_s": pair}]},
        "memory": {key: {"peak_bytes": pair} for key in ("load", "decode", "prefill_2048")},
        "load": {"warm": {k: pair for k in ("first_token_s", "model_ready_s")}},
        "concurrency": [{"level": 4, "nuvec_matches_solo": True, "aggregate_tok_s": pair}],
    }
    return {
        "settings": {
            "tier": "quick",
            "passes": 2,
            "runs_per_pass": 2,
            "max_tokens": 128,
            "concurrency": {"prompt_tokens": 512, "max_tokens": 128, "eos": "ignored"},
            "load": {"samples": 3},
            "regression_baseline": {"ref": "v0.15.0", "threshold": 0.97},
        },
        "models": [dict(copy.deepcopy(sample), id=name) for name in QUICK_MODELS],
    }


class QualificationTests(unittest.TestCase):
    def test_decode_excludes_first_token(self):
        for tokens, seconds, expected in ((0, 0.01, 0), (1, 0.01, 0), (3, 0, 0), (3, 0.5, 4)):
            self.assertEqual(parity.decode_rate(tokens, seconds), expected)

    def test_fixture_rows(self):
        raw = (ROOT / qualification.FIXTURE).read_bytes()
        mlx = tomllib.loads((ROOT / "scripts/oracle.toml").read_text())["mlx"]
        self.assertEqual(qualification.fixture_rows(raw, mlx), 336)
        lines = raw.splitlines()
        for bad, reason in [
            (raw.replace(f"mlx={mlx}".encode(), b"mlx=0.0.1"), "expected MLX"),
            (raw.replace(lines[2], lines[1]), "duplicate"),
            (b"\n".join(lines[:-1]), "incomplete"),
            (raw.replace(b"gpu float16 abs ", b"gpu float16 typo "), "inconsistent"),
            (raw.replace(lines[1].split()[3], str(2**64).encode()), "invalid"),
            (raw + b"bad row", "invalid"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                qualification.fixture_rows(bad, mlx)

    def test_interrupted_numerics(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(qualification, "ROOT", Path(tmp)),
        ):
            dest = qualification.report_path(None, False)
            self.assertNotEqual(dest, qualification.report_path(None, False))
            self.assertEqual(dest.parent.parent, Path(tmp) / ".qualification")
            report = {"status": "running", "phase": "replay", "greedy": [{"cases": []}]}
            row = {"prompt_tokens": 24, "matched_tokens": 256, "status": "pass"}
            worker = [
                sys.executable,
                "-c",
                f"print({json.dumps(row)!r}); raise SystemExit(4)",
            ]
            with (
                redirect_stdout(io.StringIO()),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                qualification.stream_cases(worker, tmp, os.environ, report, dest)
            before = dest.read_bytes()
            self.assertEqual(json.loads(before)["greedy"][0]["cases"], [row])
            self.assertEqual(json.loads(before)["status"], "running")
            with self.assertRaises(FileExistsError):
                qualification.report_path(dest, True)
            self.assertEqual(dest.read_bytes(), before)

    def test_frozen_model_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with (
                patch.object(qualification, "snapshot", return_value=None),
                self.assertRaisesRegex(ValueError, "missing or redirected"),
            ):
                qualification.prepare_models(ROOT, directory)
            with (
                patch.object(qualification, "snapshot", return_value=directory),
                self.assertRaisesRegex(ValueError, "redirected"),
            ):
                qualification.prepare_models(ROOT, directory)

            def cached(model, revision):
                path = directory / revision
                path.mkdir(exist_ok=True)
                for file in (
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "model.safetensors",
                ):
                    (path / file).write_text("{}")
                (path / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"w": "model.safetensors"}})
                )
                return path

            with patch.object(qualification, "snapshot", side_effect=cached):
                inputs = qualification.prepare_models(ROOT, directory)
            self.assertEqual(len(inputs), 2)
            inputs[0][-1].joinpath("model.safetensors").unlink()
            with (
                patch.object(qualification, "snapshot", return_value=inputs[0][-1]),
                self.assertRaisesRegex(ValueError, "shards"),
            ):
                qualification.prepare_models(ROOT, directory)
            for name, frozen, corpus, path in inputs:
                self.assertEqual(path.name, corpus["snapshot"])
                self.assertEqual(
                    frozen.read_bytes(),
                    (ROOT / qualification.PROMPTS / f"{name}.json").read_bytes(),
                )

    def test_driver_digest_uses_the_fixture_generator(self):
        drivers = qualification.driver_digests()
        self.assertEqual(
            drivers["elementwise_fixtures.py"],
            digest(ROOT / "scripts/fixtures/elementwise_fixtures.py"),
        )

    def test_reference_prompt_substitution(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            corpus = {"model": "qwen", "cases": [{"prompt": [1]}]}
            checkpoint = work / "revision"
            reference = {
                "snapshot": "revision",
                "cases": [{"prompt": [2], "tokens": [1] * 256}],
            }
            (work / "qwen.json").write_text(json.dumps(reference))
            inputs = [("qwen", work / "corpus", corpus, checkpoint)]
            with (
                patch("qualify_mlx.subprocess.run"),
                patch("qualify_mlx.stream_cases") as run,
                redirect_stdout(io.StringIO()),
                self.assertRaisesRegex(ValueError, "reference differs"),
            ):
                qualification.check_models(work, {}, ROOT, {}, inputs, work / "report.json")
                run.assert_not_called()

    def test_published_working_numerics_replays_the_tagged_corpora(self):
        tagged = json.loads(next((BENCH_DIR / "0.16.0/numerics").glob("*.json")).read_bytes())
        for name in ("working-numerics-m4-pro.json", "grouped-runtime-numerics-m4-pro.json"):
            with self.subTest(record=name):
                current = json.loads((ROOT / "site/static/experiments" / name).read_bytes())
                self.assertTrue(current["environment"]["nuvec"]["dirty"])
                self.assertEqual(current["status"], "passed")
                self.assertEqual(current["mode"], "full")
                self.assertEqual(current["fixture_rows"], 336)
                self.assertEqual(current["fixture_sha256"], tagged["fixture_sha256"])
                self.assertEqual(current["greedy"], tagged["greedy"])
                self.assertEqual(sum(row["matched_tokens"] for model in current["greedy"]
                                     for row in model["cases"]), 4096)

    def test_working_warm_load_replay_verifies_both_binaries(self):
        with tempfile.TemporaryDirectory() as name:
            working, tag = Path(name) / "working", Path(name) / "tag"
            working.write_bytes(b"working executable")
            tag.write_bytes(b"historical executable")
            commit = "a" * 40
            candidate = {"dirty": True, "commit": commit, "build": "cargo-release-default",
                             "binary_sha256": digest(working)}
            baseline = {"ref": "v0.16.0", "commit": commit, "binary_sha256": digest(tag)}
            with (
                patch("confirm_warm_load.parity.build", return_value=(tag, "")) as build,
                self.assertRaisesRegex(ValueError, "candidate executable differs"),
            ):
                measured_peers(candidate, baseline, tag)
                build.assert_not_called()
                with self.assertRaisesRegex(ValueError, "supply --working-binary"):
                    measured_peers(candidate, baseline, None)
                with patch("confirm_warm_load.release_commit", return_value=commit):
                    self.assertEqual(measured_peers(candidate, baseline, working),
                                     {"candidate": working.resolve(), "baseline": tag})
                    build.assert_called_once_with(commit)
                    with self.assertRaisesRegex(ValueError, "baseline executable differs"):
                        measured_peers(candidate, {**baseline, "binary_sha256": "0" * 64}, working)
                with self.assertRaisesRegex(ValueError, "measured working-tree"):
                    measured_peers({**candidate, "dirty": False}, baseline, working)
                with self.assertRaisesRegex(ValueError, "measured working-tree"):
                    measured_peers({**candidate, "build": "unverified"}, baseline, working)
                with (
                    patch("confirm_warm_load.release_commit", return_value="b" * 40),
                    self.assertRaisesRegex(ValueError, "historical release control"),
                ):
                    measured_peers(candidate, baseline, working)
                with self.assertRaisesRegex(ValueError, "clean peers must be distinct"):
                    measured_peers({**candidate, "dirty": False}, baseline, None)

    def test_confirmation_retains_the_sample_that_triggered_it(self):
        args = SimpleNamespace(resume=False, quiet=True, budget=None, passes=1, no_max_context=True)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            runner = Runner(args, root / "candidate", "", root / "control", "@old")
            runner.work = root
            def measure(seconds):
                row = {"total_tokens": 128, "wall_s": seconds, "decode_tokens": 124,
                           "decode_wall_s": seconds, "matches_solo": True}
                return [row], 2048, None
            model = ("fixture/model", "dense", [], ["concurrency"], [2048], [4])
            with patch("bench_parity.snapshot", return_value=root), patch.object(
                    runner, "child", side_effect=[([], 512, None), measure(4), measure(2), measure(3),
                                                  measure(2), measure(2), measure(3)]) as child:
                first = run_model(runner, *model)
                screened = runner.path(model[0], "conc-4", "nuvec").read_bytes()
                self.assertEqual(first["concurrency"][0]["aggregate_tok_s"]["vs_baseline"], 0.5)
                runner.extra = 1
                again = run_model(runner, *model)
                metric = again["concurrency"][0]["aggregate_tok_s"]
                self.assertEqual(metric["nuvec"]["samples"], [32, 64])
                self.assertEqual(metric["vs_baseline"], 1.0)
                self.assertEqual(runner.path(model[0], "conc-4", "nuvec").read_bytes(), screened)
                self.assertEqual(child.call_count, 7)
                args.resume = True
                self.assertEqual(run_model(runner, *model), again)
                self.assertEqual(child.call_count, 7)

    def test_warm_load_without_control_balances_both_positions(self):
        self.assertEqual(warm_load_orders(["nuvec", "mlx"]),
                         [("nuvec", "mlx"), ("mlx", "nuvec")] * 2)

    def test_load_confirmation_only_launches_new_or_incomplete_rounds(self):
        args = SimpleNamespace(resume=False, quiet=True, budget=None, passes=1,
                               no_max_context=True, no_cold=False)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            runner = Runner(args, root / "candidate", "", root / "control", "@old")
            runner.work = root
            model = ("fixture/model", "dense", [], ["load"], [2048], [])
            result = ([{"model_ready_s": 1.0, "first_token_s": 2.0}], 2048, None)
            with patch("bench_parity.snapshot", return_value=root), patch.object(
                    runner, "child", return_value=result) as child, patch(
                    "bench_parity.subprocess.run", return_value=SimpleNamespace(returncode=0)) as purge:
                with patch.object(runner, "job", wraps=runner.job) as jobs:
                    initial = run_model(runner, *model)
                schedule = {}
                for call in jobs.call_args_list:
                    _, key, engine, *_ = call.args
                    if key.startswith("load-warm-"):
                        schedule.setdefault(key, []).append(engine)
                orders = [tuple(engines) for engines in schedule.values()]
                self.assertCountEqual(orders, itertools.permutations(runner.engines()))
                self.assertEqual(len(initial["load"]["warm"]["first_token_s"]["nuvec"]["samples"]), 6)
                self.assertGreater(purge.call_count, 0)
                child.reset_mock()
                purge.reset_mock()
                runner.extra = 1
                repeated = run_model(runner, *model)
                self.assertEqual(len(repeated["load"]["warm"]["first_token_s"]["nuvec"]["samples"]), 12)
                self.assertEqual(child.call_count, 18)
                purge.assert_not_called()
                runner.path(model[0], "load-warm-1", "base").unlink()
                child.reset_mock()
                args.resume = True
                run_model(runner, *model)
                self.assertEqual(child.call_count, 3)
                purge.assert_not_called()

    def test_historical_quick_driver_is_still_available_for_physical_replay(self):
        reference = json.loads(next((BENCH_DIR / "0.16.0").glob("*.json")).read_bytes())
        expected = reference["environment"]["driver_sha256"]
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            worker = replay_driver(expected, tmp)
            self.assertEqual(digest(worker), expected)
            subprocess.run([sys.executable, worker, "--help"], check=True, capture_output=True)
            self.assertEqual(replay_driver(digest(ROOT / "scripts/bench_parity.py"), tmp),
                             ROOT / "scripts/bench_parity.py")
            with self.assertRaisesRegex(ValueError, "unavailable"):
                replay_driver("f" * 64, tmp)
            with self.assertRaisesRegex(ValueError, "invalid"):
                replay_driver("../other", tmp)
            with (
                patch("release_evidence.gzip.decompress", return_value=b"changed worker"),
                self.assertRaisesRegex(ValueError, "digest differs"),
            ):
                replay_driver(expected, tmp)

    def test_archived_candidate_and_release_tags(self):
        path = BENCH_DIR / "qualification/m4-pro-mlx-0.32.5-quick.json"
        report = json.loads(path.read_bytes())
        require_quick(report, "v0.15.0")
        self.assertTrue(report["environment"]["nuvec"]["dirty"])
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            def git(*args):
                subprocess.run(["git", "-c", "user.name=Tester", "-c", "user.email=t@example.org",
                                *args], cwd=root, check=True, capture_output=True)
            git("init", "--quiet")
            git("commit", "--allow-empty", "-m", "previous")
            git("tag", "v0.1.0")
            git("commit", "--allow-empty", "-m", "current")
            git("tag", "-a", "v0.2.0", "-m", "annotated")
            self.assertEqual(previous_release("v0.2.0", root), "v0.1.0")
            self.assertNotEqual(release_commit("v0.1.0", root), release_commit("v0.2.0", root))
            with self.assertRaises(ValueError):
                release_commit("v9.0.0", root)

    def test_release_evidence_and_publication(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            def git(*args):
                subprocess.run(["git", "-c", "user.name=Tester", "-c", "user.email=t@example.org",
                                *args], cwd=root, check=True, capture_output=True)
            git("init", "--quiet")
            git("commit", "--allow-empty", "-m", "previous")
            git("tag", "v0.15.0")
            replay = ROOT / "crates/nuvec/examples/greedy_parity.rs"
            for source in [ROOT / "scripts/qualify_mlx.py", replay, *sorted((ROOT / "scripts/fixtures/qualification").glob("*.json")),
                           ROOT / "crates/nuvec-core/tests/fixtures/elementwise.txt"]:
                dest = root / source.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
            git("add", ".")
            git("commit", "-m", "release fixtures")
            git("tag", "-a", "v0.16.0", "-m", "current")
            tag, prior = "v0.16.0", "v0.15.0"
            record = json.loads((BENCH_DIR / "qualification/m4-pro-mlx-0.32.5-quick.json").read_bytes())
            numerical = json.loads((ROOT / "site/static/qualification/m4-pro-mlx-0.32.5.json").read_bytes())
            env = record["environment"]
            env.update(driver_sha256="b" * 64, probe_sha256="c" * 64, build_flags={})
            oracle = tomllib.loads((ROOT / "scripts/oracle.toml").read_text())
            env.update(mlx=oracle["mlx"], mlx_lm=oracle["mlx-lm"])
            numerical.update(mlx=oracle["mlx"], mlx_lm=oracle["mlx-lm"])
            env["nuvec"].update(build="cargo-release-default", dirty=False, version=tag[1:],
                                commit=release_commit(tag, root))
            record["settings"]["decode_eos"] = "ignored"
            record["settings"]["regression_baseline"].update(commit=release_commit(prior, root),
                                                              binary_sha256="a" * 64, rust=env["rust"])
            for model in record["models"]:
                for row in model["decode"] + model["ttft"]["legacy"]:
                    row["prompt_tokens"]["baseline"] = row["prompt_tokens"]["nuvec"]
                    row["prompt_sha256"] = dict.fromkeys(("nuvec", "mlx_lm", "baseline"), "a" * 64)
            # The archived record names the fixture of its own release; this one is the current file.
            fixture = ROOT / "crates/nuvec-core/tests/fixtures/elementwise.txt"
            numerical.update(replay_source_sha256=digest(replay), fixture_sha256=digest(fixture), environment=copy.deepcopy(env), mode="full", driver_sha256=dict.fromkeys(
                ("qualify_mlx.py", "greedy_reference.py", "elementwise_fixtures.py",
                 "bench_parity.py", "release_evidence.py"), "a" * 64))
            require_release(record, numerical, tag, prior, root)
            for ref, src, keys, value in (
                    (tag, "perf", ["environment", "nuvec", "dirty"], True),
                    (tag, "perf", ["environment", "nuvec", "commit"], "c" * 40),
                    (tag, "perf", ["settings", "regression_baseline", "commit"], env["nuvec"]["commit"]),
                    (tag, "numeric", ["mode"], "fixtures"),
                    (tag, "numeric", ["status"], "running"),
                    (tag, "numeric", ["replay_source_sha256"], "0" * 64),
                    (tag, "numeric", ["greedy", 0, "snapshot"], "b" * 40),
                    (tag, "numeric", ["environment", "chip"], "a different chip"),
                    (tag, "numeric", ["greedy", 0, "corpus_sha256"], "d" * 64),
                    (tag, "numeric", ["fixture_sha256"], "d" * 64),
                    (tag, "numeric", ["greedy", 0, "cases", 3, "matched_tokens"], 255)):
                with self.subTest(source=src, keys=keys):
                    inputs = changed({"perf": record, "numeric": numerical}, [src, *keys], value)
                    with self.assertRaises(ValueError):
                        require_release(inputs["perf"], inputs["numeric"], ref, prior, root)
            with self.assertRaisesRegex(ValueError, "distinct"):
                require_release(record, numerical, tag, tag, root)
            directory = root / "public"
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda _: publish(record, numerical, tag, directory), range(2)))
            index = directory / "index.json"
            entry, = json.loads(index.read_bytes())["releases"][0]["records"]
            self.assertEqual(validate([index]), 0)
            numerics_path = directory / entry["numerics"]
            saved = index.read_bytes()
            numerics_path.write_text("{}")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(validate([index]), 1)
            with self.assertRaisesRegex(ValueError, "content digest"):
                publish(record, numerical, tag, directory)
            self.assertEqual(index.read_bytes(), saved)
            numerics_path.unlink()
            with redirect_stderr(io.StringIO()):
                self.assertEqual(validate([index]), 1)

    def test_matched_comparison_requires_workload_identity(self):
        record = json.loads((BENCH_DIR / "qualification/m4-pro-mlx-0.32.5-quick.json").read_bytes())
        env = record["environment"]
        env.update(driver_sha256="b" * 64, probe_sha256="c" * 64, build_flags={})
        env["nuvec"]["build"] = "cargo-release-default"
        record["settings"]["decode_eos"] = "ignored"
        for model in record["models"]:
            for row in model["decode"] + model["ttft"]["legacy"]:
                row["prompt_sha256"] = {"nuvec": "a" * 64, "mlx_lm": "a" * 64}
        with tempfile.TemporaryDirectory() as name, redirect_stdout(io.StringIO()):
            first, second = Path(name) / "base.json", Path(name) / "candidate.json"
            first.write_text(json.dumps(record))
            self.assertEqual(compare(first, first, 0.02), 0)
            for keys, value in (
                (["environment", "mlx"], "different"), (["environment", "macos", "build"], ""),
                (["environment", "gpu_cores"], 10), (["environment", "driver_sha256"], "c" * 64),
                (["models", 0, "snapshot"], "different"), (["settings", "max_tokens"], 64),
                (["settings", "passes"], 3), (["settings", "decode_eos"], "stopped"),
                (["models", 0, "decode", 0, "prompt_sha256", "nuvec"], "f" * 64),
                (["models", 0, "decode", 0, "prompt_tokens", "nuvec"], 7),
                (["models", 0, "decode", 0, "tok_s", "nuvec", "unit"], "ms"),
            ):
                candidate = changed(record, keys, value)
                second.write_text(json.dumps(candidate))
                with redirect_stderr(io.StringIO()) as messages:
                    self.assertEqual(compare(first, second, 0.02), 1, keys)
                self.assertIn(str(keys[-1]) if keys[-1] not in ("nuvec", "build") else str(keys[-2]),
                              messages.getvalue())
            candidate = copy.deepcopy(record)
            row = candidate["models"][0]["decode"][0]["tok_s"]
            row["nuvec"]["samples"] = [v / 2 for v in row["nuvec"]["samples"]]
            row["nuvec"]["median"] /= 2
            row["ratio"] = round(row["nuvec"]["median"] / row["mlx_lm"]["median"], 4)
            second.write_text(json.dumps(candidate))
            self.assertEqual(compare(first, second, 0.02), 1)

    def test_invalid_record_input(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as messages:
            path = Path(tmp) / "record.json"
            self.assertEqual(validate([path]), 1)
            path.write_text("{")
            self.assertEqual(validate([path]), 1)
            self.assertIn(str(path), messages.getvalue())
            numerical = Path(tmp) / "numerics" / ("a" * 64 + ".json")
            numerical.parent.mkdir()
            numerical.write_text(json.dumps({"mode": "full", "status": "passed", "fixture_rows": 336}))
            self.assertEqual(validate([numerical]), 1)
            self.assertIn("modified numerical archive", messages.getvalue())

    def test_render_quick_summary_with_warm_loads(self):
        record = json.loads((BENCH_DIR / "0.8.0/m4-pro-48gb-quick.json").read_text())
        record["summary"] = summary(record["models"])
        self.assertIn("load_warm_geomean", record["summary"])
        self.assertIn("first token nuvec / mlx-lm", markdown(record))

    def test_quick_gate(self):
        require_quick(quick(), "v0.15.0")
        for change in (
            lambda r: r["models"].pop(),
            lambda r: r["settings"].update(runs_per_pass=3),
            lambda r: r["settings"].update(passes=1),
            lambda r: r["settings"]["load"].update(samples=1),
            lambda r: r["settings"]["concurrency"].update(prompt_tokens=128),
            lambda r: r["models"].append(r["models"][0]),
            lambda r: r["models"][0]["decode"].pop(),
            lambda r: r["models"][0]["decode"].append(r["models"][0]["decode"][0]),
            lambda r: r["models"][0]["load"]["warm"].pop("first_token_s"),
            lambda r: r["models"][0]["decode"][0]["tok_s"].pop("baseline"),
            lambda r: r["models"][0]["memory"]["load"]["peak_bytes"].update(vs_baseline=0.5),
            lambda r: r["settings"]["regression_baseline"].update(threshold=0.5),
            lambda r: r["settings"]["regression_baseline"].update(threshold=True),
            lambda r: r["models"][0]["decode"][0]["tok_s"].update(vs_baseline=True),
            lambda r: r["models"][0]["decode"][0]["tok_s"]["nuvec"].update(samples=[True] * 4),
            lambda r: r["models"][0]["decode"][0]["tok_s"].update(vs_baseline=1.1),
            lambda r: r["models"][0]["concurrency"][0].update(nuvec_matches_solo=None),
        ):
            record = quick()
            change(record)
            with self.assertRaises(ValueError):
                require_quick(record, "v0.15.0")

    def test_threshold_before_build(self):
        for tier in ("smoke", "quick"):
            for value in ("0.96999", "1.01", "nan", "inf", "-inf"):
                with patch.object(sys, "argv", ["bench", "--tier", tier,
                                                f"--regression-threshold={value}"]), \
                        patch.object(parity, "commit") as commit, redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as exc:
                    parity.main()
                self.assertEqual(exc.exception.code, 2)
                commit.assert_not_called()

    def test_unrounded_gate(self):
        for ratio in (0.96999, 0.97, 0.97001):
            for section in ("ttft", "decode"):
                record = quick()
                entry = record["models"][0]
                cell = {"nuvec": {"samples": [ratio if section == "decode" else 1] * 4},
                        "baseline": {"samples": [1 if section == "decode" else ratio] * 4},
                        "mlx_lm": {"samples": [1] * 4}, "vs_baseline": 0.97}
                if section == "decode":
                    entry["decode"][0]["tok_s"] = cell
                else:
                    entry["ttft"]["lengths"][0]["ttft_s"] = cell
                self.assertEqual(parity.suspects(entry, 0.97), {section} if ratio < 0.97 else set())
                if ratio >= 0.97:
                    require_quick(record, "v0.15.0")
                    continue
                with self.assertRaisesRegex(ValueError, "samples"):
                    require_quick(record, "v0.15.0")
                for side in ("nuvec", "baseline", "mlx_lm"):
                    cell[side]["samples"] += cell[side]["samples"][:2]
                with self.assertRaises(CandidateRegression):
                    require_quick(record, "v0.15.0")

    def test_partial_repeat_cannot_clear_a_suspect(self):
        record = quick()
        cell = record["models"][0]["decode"][0]["tok_s"] = {
            "nuvec": {"samples": [0.96] * 4 + [1.0, 1.0]},
            "baseline": {"samples": [1.0] * 4},
            "mlx_lm": {"samples": [1.0] * 6},
            "vs_baseline": 1.0,
        }
        with self.assertRaisesRegex(ValueError, "baseline"):
            require_quick(record, "v0.15.0")
        cell["baseline"]["samples"].extend([1.0, 1.0])
        require_quick(record, "v0.15.0")

    def test_confirmation_exit_status(self):
        record = quick()
        entry = record["models"][0]
        cell = entry["decode"][0]["tok_s"] = {
            "nuvec": {"samples": [0.96999] * 6},
            "baseline": {"samples": [1] * 6},
            "mlx_lm": {"samples": [1] * 6},
            "vs_baseline": 0.97,
        }
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "record.json"
            with patch.object(validator, "validate", return_value=False), redirect_stderr(io.StringIO()), \
                    patch.object(sys, "argv", ["validate", "--require-quick", "v0.15.0", str(path)]):
                path.write_text(json.dumps(record))
                self.assertEqual(validator.main(), 4)
                cell["baseline"]["samples"].pop()
                path.write_text(json.dumps(record))
                self.assertEqual(validator.main(), 1)

    def test_first_token_modes(self):
        import ttft_parts

        for flags in [
            ["--generate", "--no-clear"],
            ["--tokens", "2", "--ids-file", "unread"],
            ["--tokens", "2050"],
            ["--runs", "0"],
        ]:
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["profile", "model", *flags]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as exit_code,
            ):
                ttft_parts.main()
            self.assertEqual(exit_code.exception.code, 2)

    def test_first_token_prompt(self):
        from ttft_parts import prompt_ids

        with tempfile.TemporaryDirectory() as work:
            path = Path(work, "ids")
            path.write_bytes(b"0, 7,9\r\n")
            self.assertEqual(prompt_ids(path), [0, 7, 9])
            for row in ["", "1", "1,2\n3,4", "1,", "-1,1", "1,4294967296",
                        "2,3.0", "1," * 2049 + "1", " " * 32768 + "1,2"]:
                path.write_text(row)
                with self.assertRaises(ValueError):
                    prompt_ids(path)

    def test_smoke_preflight_stops_before_build(self):
        with (
            patch.object(sys, "argv", ["bench", "--tier", "smoke", "--baseline", "v0.21.0"]),
            patch.object(parity, "commit", return_value="a" * 40),
            patch.object(parity, "tree_changes", return_value=["dirty"]),
            patch.object(parity, "paired_power", return_value="battery"),
            patch.object(parity, "build") as build,
            redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertEqual(parity.main(), 1)
            self.assertIn("AC power", errors.getvalue())
            build.assert_not_called()

    def test_smoke_power_timeout(self):
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("pmset", 2)):
            self.assertEqual(parity.paired_power(), "unknown")

    def test_smoke_control_order(self):
        args = SimpleNamespace(tier="smoke", budget=None)
        runner = Runner(args, Path("new"), "", Path("old"))
        self.assertEqual(runner.engines(0), ["nuvec", "base", "mlx"])
        self.assertEqual(runner.engines(1), ["base", "nuvec", "mlx"])
        self.assertEqual(runner.engines(2), runner.engines(0))
        runner.base = None
        self.assertEqual(runner.engines(1), ["nuvec", "mlx"])

    def test_smoke_interference_is_never_cached(self):
        args = SimpleNamespace(tier="smoke", budget=None, resume=False, quiet=True)
        for power, compiler in [("battery", "clear"), ("unknown", "clear"),
                                ("ac", "detected"), ("ac", "unknown")]:
            for after in (False, True):
                with (
                    self.subTest(power=power, compiler=compiler, after=after),
                    tempfile.TemporaryDirectory() as name,
                    patch.object(parity, "paired_power", side_effect=["ac"] * after + [power]),
                    patch.object(parity, "compiler_activity", side_effect=["clear"] * after + [compiler]),
                    patch.object(Runner, "child", return_value=([], 0, None)) as child,
                ):
                    runner = Runner(args, Path("new"), "", Path("old"))
                    runner.work = Path(name)
                    with self.assertRaisesRegex(ValueError, "smoke"):
                        runner.job("fixture", "decode-p0", "base", [])
                    self.assertEqual(child.call_count, int(after))
                    self.assertFalse(runner.path("fixture", "decode-p0", "base").exists())

    def test_smoke_replay(self):
        def cell(values, unit):
            result = parity.pair(values, [1.] * len(values), unit, unit == "tok/s")
            parity.attach(result, [1.] * len(values), unit == "tok/s")
            return result

        def model(name, n=4):
            engines = ("nuvec", "mlx_lm", "baseline")
            return {
                "id": name, "status": "ok", "snapshot": "a" * 40,
                "decode": [{"repeats": r, "prompt_tokens": dict.fromkeys(engines, r),
                            "prompt_sha256": dict.fromkeys(engines, "a" * 64),
                            "tok_s": cell([1.] * n, "tok/s")} for r in REPEATS],
                "ttft": {"lengths": [{"prompt_tokens": 2048, "ttft_s": cell([1.] * 4, "s")}]},
            }

        a, b = parity.SMOKE_MODELS
        settings = quick()["settings"]
        settings.update(tier="smoke", decode_eos="ignored", legacy_repeats=REPEATS, prompt_tokens=[2048])
        record = {"settings": settings, "sections": ["decode", "ttft"], "models": [model(a), model(b)]}

        def check():
            validator.require_smoke_record(record, "v0.15.0")

        def cli():
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "smoke.json"
                path.write_text(json.dumps(record))
                argv = ["validate", "--require-smoke", "v0.15.0", str(path)]
                with patch.object(validator, "validate", return_value=0), patch.object(sys, "argv", argv), \
                        redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    return validator.main()

        self.assertEqual(cli(), 0)
        with patch.dict(record, models=[model(a), model(a)]), self.assertRaises(ValueError):
            check()
        latency = record["models"][0]["ttft"]["lengths"][0]
        latency["ttft_s"] = cell([1.1] * 4 + [1., 1.], "s")
        check()
        latency["ttft_s"] = cell([1.1] * 6, "s")
        self.assertEqual(cli(), 4)
        latency["ttft_s"] = cell([1.] * 4, "s")
        with patch.dict(latency["ttft_s"]["baseline"], unit="tok/s"):
            self.assertEqual(cli(), 1)
        check()
        for bad in ({"tier": "quick"}, {"passes": 1}, {"decode_eos": "stop"},
                    {"regression_baseline": {"ref": "v0.15.0", "threshold": 0.95}}):
            with patch.dict(settings, bad), self.assertRaises(ValueError):
                check()
        row = record["models"][0]["decode"][0]
        with patch.dict(row["prompt_sha256"], baseline="b" * 64), self.assertRaises(ValueError):
            check()
        row["tok_s"] = cell([0.96999] * 4 + [1., 1.], "tok/s")
        with self.assertRaisesRegex(ValueError, "samples"):
            check()
        record["models"][0] = model(a, 6)
        with self.assertRaisesRegex(ValueError, "samples"):
            check()
        row = record["models"][0]["decode"][0]
        row["tok_s"] = cell([0.96999] * 4 + [1., 1.], "tok/s")
        check()
        row["tok_s"] = cell([0.96999] * 6, "tok/s")
        with self.assertRaises(CandidateRegression):
            check()
        self.assertEqual(cli(), 4)
        record["models"][1] = model(b, 5)
        self.assertEqual(cli(), 1)
        with self.assertRaisesRegex(ValueError, "samples"):
            check()

    def test_smoke_confirmation(self):
        model = quick()["models"][0]
        entry = {key: model[key] for key in ("snapshot", "status", "decode", "ttft")}
        parity.require_smoke(entry, 4)
        redo = copy.deepcopy(entry)
        with self.assertRaises(ValueError):
            parity.require_confirmation(entry, redo, {"decode"}, 2)
        redo["decode"][0]["tok_s"]["nuvec"]["samples"].extend([1, 1])
        parity.require_confirmation(entry, redo, {"decode"}, 2)
        redo["decode"][0]["tok_s"]["nuvec"]["samples"][0] = 0.9
        with self.assertRaisesRegex(ValueError, "replaced"):
            parity.require_confirmation(entry, redo, {"decode"}, 2)
        entry.pop("ttft")
        with self.assertRaisesRegex(ValueError, "missing"):
            parity.require_smoke(entry, 4)

    def test_gate_recomputes_direction_from_samples(self):
        for section, key, baseline in (
            ("decode", "tok_s", 2.0),
            ("concurrency", "aggregate_tok_s", 2.0),
        ):
            record = quick()
            record["models"][0][section][0][key] = {
                "nuvec": {"samples": [1.0] * 6},
                "mlx_lm": {"samples": [1.0] * 6},
                "baseline": {"samples": [baseline] * 6},
                "vs_baseline": 0.5,
            }
            with self.assertRaises(CandidateRegression):
                require_quick(record, "v0.15.0")
        record = quick()
        warm = record["models"][0]["load"]["warm"]
        warm["first_token_s"] = {
            "nuvec": {"samples": [2.0] * 6},
            "baseline": {"samples": [1.0] * 6},
            "mlx_lm": {"samples": [1.0] * 6},
            "vs_baseline": 0.5,
        }
        with self.assertRaises(CandidateRegression):
            require_quick(record, "v0.15.0")

    def test_disjoint_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d) / "a", Path(d) / "b"
            for name, path in (("a", p), ("b", q)):
                path.write_text(
                    json.dumps(
                        {
                            "models": [
                                {"id": name, "decode": [{"repeats": 1, "tok_s": {"ratio": 1}}]}
                            ]
                        }
                    )
                )
            with redirect_stderr(io.StringIO()) as messages:
                self.assertEqual(compare(p, q, 0.02), 1)
            self.assertIn("disjoint", messages.getvalue())


class ClassifierTests(unittest.TestCase):
    def record(self, ratio=1, reverse=False):
        participant = {
            "version": "0.24.0",
            "build": "a" * 64,
            "backend": "webgpu",
            "adapter": "apple",
            "load_ns": 12,
            "first_ns": 15,
            "peaks": [128, 128],
            "maps": [132, 168],
            "readbacks": 1,
        }
        return dict(
            validator.CLASSIFIER,
            host="mac",
            runtime="Chrome",
            route="webgpu",
            batch=1,
            A=participant,
            B=dict(participant, build="c" * 64),
            reverse=reverse,
            samples=[
                [i, role, 100 if role == "A" else round(100 * ratio), 10, 1, 0]
                for i in range(30)
                for role in ("BA" if (i % 2) ^ reverse else "AB")
            ],
        )

    def test_threshold(self):
        for ratio, status in [(1.02, "pass"), (1.03, "pass"), (1.04, "regression")]:
            with self.subTest(ratio=ratio):
                records = [self.record(ratio)]
                if ratio > 1.03:
                    self.assertEqual(
                        validator.classifier_verdict(records)["status"], "repeat"
                    )
                    records.append(self.record(ratio, True))
                self.assertEqual(
                    validator.classifier_verdict(records)["status"], status
                )
        self.assertEqual(
            validator.classifier_verdict([self.record(1.04), self.record(1, True)])[
                "status"
            ],
            "inconclusive",
        )

    def test_incomplete(self):
        for change in (
            {"reverse": False},
            {"host": "other"},
            {"runtime": "Firefox"},
            {"B": None},
        ):
            with self.subTest(change=change):
                runs = [self.record(1.04), self.record(1.04, True) | change]
                self.assertNotEqual(
                    validator.classifier_verdict(runs)["status"], "regression"
                )
        record = self.record()
        for row in record["samples"][1::4]:
            row[2] = 110
        self.assertEqual(
            validator.classifier_verdict([record])["status"], "inconclusive"
        )

    def test_integrity(self):
        for key, value in (
            ("model", "b" * 64),
            ("fixture", "x"),
            ("warmups", 4),
            ("batch", 2),
            ("boundary", "enqueue"),
            ("samples", []),
            ("reverse", 0),
        ):
            with self.subTest(key=key):
                self.assertNotEqual(
                    validator.classifier_verdict([self.record() | {key: value}])[
                        "status"
                    ],
                    "pass",
                )
        for key, value in (
            ("adapter", "other"),
            ("build", ""),
            ("maps", [132, 4]),
            ("peaks", [-1, 1]),
            ("backend", "wasm"),
            ("readbacks", 2),
            ("first_ns", False),
        ):
            r = self.record()
            r["B"][key] = value
            self.assertNotEqual(validator.classifier_verdict([r])["status"], "pass")
        for index, value in [
            (0, 2),
            (1, "A"),
            (2, float("nan")),
            (2, float("inf")),
            (2, 0),
            (2, True),
            (3, 9),
            (4, 0),
            (5, 2.1e-5),
            (5, -1),
        ]:
            r = self.record()
            r["samples"][-2][index] = value
            self.assertNotEqual(validator.classifier_verdict([r])["status"], "pass")

    def test_bounded_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.json"
            for data in [
                b" " * 1048576 + b"{}",
                b'{"batch":1,"batch":1797}',
                b"[" * 2000,
            ]:
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    validator.read_classifier(path)

    def test_trace_and_missing(self):
        r = self.record()
        r["B"]["maps"].insert(1, 256)
        self.assertEqual(validator.classifier_verdict([r])["status"], "regression")
        for key in ("A", "B", "samples"):
            del r[key]
        r["missing"] = True
        self.assertEqual(validator.classifier_verdict([r])["status"], "missing")
        full = self.record()
        full["batch"] = 1797
        for role in "AB":
            full[role]["maps"] = [132, 72008]
        for row in full["samples"]:
            row[3:5] = [17970, 1797]
        self.assertEqual(validator.classifier_verdict([full])["status"], "pass")
        full["samples"][-1][4] -= 1
        self.assertEqual(validator.classifier_verdict([full])["status"], "invalid")

    def test_blocked_schedule(self):
        def blocked(reverse):
            record = self.record(reverse=reverse)
            record["schedule"] = "blocked"
            for i in range(30):
                order = "BA" if (i < 15) == reverse else "AB"
                for j, role in enumerate(order):
                    row = record["samples"][2 * i + j]
                    row[1] = role
                    row[2] = 100 if role == "A" else (104 if order == "AB" else 101)
            return record

        runs = [blocked(False), blocked(True)]
        result = validator.classifier_verdict(runs)
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["schedule"], "blocked")
        for run in result["runs"]:
            self.assertEqual((run["AB"], run["BA"]), (1.04, 1.01))
            self.assertAlmostEqual(run["order_gap"], 0.03)
        for record in runs:
            for row in record["samples"]:
                if row[1] == "B":
                    row[2] = 104
        self.assertEqual(validator.classifier_verdict(runs)["status"], "regression")
        mixed = [runs[0], self.record(1.04, True)]
        self.assertEqual(validator.classifier_verdict(mixed)["status"], "inconclusive")
        for value in (None, True, [], "unknown", "alternating"):
            changed = runs[0] | {"schedule": value}
            self.assertEqual(validator.classifier_verdict([changed])["status"], "invalid")
        runs[0]["samples"][30][1] = "A"
        self.assertEqual(validator.classifier_verdict(runs)["status"], "invalid")

    def test_missing_repeat_preserves_observations(self):
        missing = self.record(reverse=True)
        for key in ("A", "B", "samples"):
            del missing[key]
        missing["missing"] = True
        missing["runtime"] = "unavailable"
        first = self.record(1.04)
        result = validator.classifier_verdict([first, missing])
        self.assertEqual(result["status"], "inconclusive")
        self.assertEqual(result["runs"][0]["median"], 1.04)
        first["B"]["maps"].insert(1, 256)
        self.assertEqual(
            validator.classifier_verdict([first, missing])["status"], "regression"
        )
        for field in ("host", "runtime"):
            with self.subTest(field=field):
                self.assertEqual(
                    validator.classifier_verdict([first, missing | {field: []}])["status"],
                    "invalid",
                )

    def test_reversed_build_identity(self):
        first = self.record(1.04)
        repeat = self.record(1.04, True)
        repeat["B"]["build"] = "b" * 64
        self.assertEqual(
            validator.classifier_verdict([first, repeat])["status"], "inconclusive"
        )

    def test_identical_binary_noise(self):
        for ratio in (0.90, 1.04):
            r = self.record(ratio)
            r["B"]["build"] = r["A"]["build"]
            self.assertEqual(
                validator.classifier_verdict([r])["status"], "inconclusive"
            )
