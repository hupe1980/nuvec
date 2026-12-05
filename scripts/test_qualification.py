# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema==4.23.0"]
# ///
"""Check quick-tier benchmark coverage, ratios, and comparison failures."""

import copy
import io
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench_parity import BENCH_DIR, QUICK_MODELS, REPEATS, ROOT, Runner, markdown, run_model, summary, warm_load_orders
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
            candidate = dict(dirty=True, commit=commit, build="cargo-release-default",
                             binary_sha256=digest(working))
            baseline = dict(ref="v0.16.0", commit=commit, binary_sha256=digest(tag))
            with patch("confirm_warm_load.parity.build", return_value=(tag, "")) as build:
                with self.assertRaisesRegex(ValueError, "candidate executable differs"):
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
                with patch("confirm_warm_load.release_commit", return_value="b" * 40):
                    with self.assertRaisesRegex(ValueError, "historical release control"):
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
                row = dict(total_tokens=128, wall_s=seconds, decode_tokens=124,
                           decode_wall_s=seconds, matches_solo=True)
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
            result = ([dict(model_ready_s=1.0, first_token_s=2.0)], 2048, None)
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
            with patch("release_evidence.gzip.decompress", return_value=b"changed worker"):
                with self.assertRaisesRegex(ValueError, "digest differs"):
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
            for source in [ROOT / "scripts/qualify_mlx.py", *sorted((ROOT / "scripts/fixtures/qualification").glob("*.json")),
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
            env["nuvec"].update(build="cargo-release-default", dirty=False, version=tag[1:],
                                commit=release_commit(tag, root))
            record["settings"]["decode_eos"] = "ignored"
            record["settings"]["regression_baseline"].update(commit=release_commit(prior, root),
                                                              binary_sha256="a" * 64, rust=env["rust"])
            for model in record["models"]:
                for row in model["decode"] + model["ttft"]["legacy"]:
                    row["prompt_tokens"]["baseline"] = row["prompt_tokens"]["nuvec"]
                    row["prompt_sha256"] = dict.fromkeys(("nuvec", "mlx_lm", "baseline"), "a" * 64)
            numerical.update(environment=copy.deepcopy(env), mode="full", driver_sha256=dict.fromkeys(
                ("qualify_mlx.py", "greedy_reference.py", "elementwise_fixtures.py",
                 "bench_parity.py", "release_evidence.py"), "a" * 64))
            require_release(record, numerical, tag, prior, root)
            for ref, src, keys, value in (
                    (tag, "perf", ["environment", "nuvec", "dirty"], True),
                    (tag, "perf", ["environment", "nuvec", "commit"], "c" * 40),
                    (tag, "perf", ["settings", "regression_baseline", "commit"], env["nuvec"]["commit"]),
                    (tag, "numeric", ["mode"], "fixtures"),
                    (tag, "numeric", ["environment", "chip"], "a different chip"),
                    (tag, "numeric", ["greedy", 0, "corpus_sha256"], "d" * 64),
                    (tag, "numeric", ["fixture_sha256"], "d" * 64),
                    (tag, "numeric", ["greedy", 0, "cases", 3, "matched_tokens"], 255)):
                perf, num = copy.deepcopy(record), copy.deepcopy(numerical)
                field = perf if src == "perf" else num
                for key in keys[:-1]:
                    field = field[key]
                field[keys[-1]] = value
                with self.assertRaises(ValueError):
                    require_release(perf, num, ref, prior, root)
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
                candidate = copy.deepcopy(record)
                field = candidate
                for key in keys[:-1]:
                    field = field[key]
                field[keys[-1]] = value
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
            lambda r: r["models"][0]["decode"][0]["tok_s"].update(vs_baseline=1.1),
            lambda r: r["models"][0]["concurrency"][0].update(nuvec_matches_solo=None),
        ):
            record = quick()
            change(record)
            with self.assertRaises(ValueError):
                require_quick(record, "v0.15.0")

    def test_gate_recomputes_direction_from_samples(self):
        for section, key, baseline in (
            ("decode", "tok_s", 2.0),
            ("concurrency", "aggregate_tok_s", 2.0),
        ):
            record = quick()
            cell = record["models"][0][section][0][key]
            record["models"][0][section][0][key] = {
                **cell,
                "baseline": {"samples": [baseline] * 4},
                "vs_baseline": 0.5,
            }
            with self.assertRaises(CandidateRegression):
                require_quick(record, "v0.15.0")
        record = quick()
        warm = record["models"][0]["load"]["warm"]
        warm["first_token_s"] = {
            **warm["first_token_s"],
            "nuvec": {"samples": [2.0] * 3},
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


if __name__ == "__main__":
    unittest.main()
