import copy
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from unittest.mock import patch

from training_capacity import (
    assess, checked_report, collect, compare_losses, confirm, confirmed, identity, loss_gate, make_batch, outcome,
    prepare_inputs, routed_factors, run_capacity, select, trial, updated_rows, valid_trial,
)


def cell(length=32, checkpoint=False, peak=100):
    return {"length": length, "checkpoint": checkpoint, "engine": "nuvec", "workload": "a", "run": "run",
            "trials": [{"number": n, "workload": "a", "run": "run", "engine": "nuvec", "status": "complete", "peak_bytes": peak,
                        "rss_bytes": 1000, "tokens_per_step": [4 * (length - 1)] * 6,
                        "seconds": [1.0] * 6, "losses": [1.0] * 6} for n in (1, 2, 3)]}


class CapacityTests(unittest.TestCase):
    def test_ordinary_training_rejects_mislabeled_engines_and_incomplete_steps(self):
        from bench_lora import parse

        script = Path(__file__).resolve().parents[1] / "bench_lora.py"
        for engines in ("mx", "mlx,mlx", "nuvec,"):
            result = subprocess.run([sys.executable, "-S", str(script), "--engines", engines], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"--engines accepts", result.stderr)

        def reports(steps, speed=100):
            return "\n".join("REPORT " + json.dumps(dict(iteration=i, tokens_per_second=speed,
                                                       train_loss=0.0, peak_memory=1.5)) for i in steps)
        self.assertEqual(parse(reports([2, 4, 5]), 5, 2), (100, 1.5, [0.0] * 3))
        for steps in ([2, 5], [2, 2, 5], [2, 4, 6]):
            with self.assertRaisesRegex(ValueError, "expected loss"):
                parse(reports(steps), 5, 2)
        with self.assertRaisesRegex(ValueError, "tokens_per_second"):
            parse(reports([2, 4, 5], float("nan")), 5, 2)

    def test_corpus_replay_identity_and_depth_before_loading_weights(self):
        class FakeTokenizer:
            @staticmethod
            def from_str(_):
                return FakeTokenizer()

            def encode(self, text, *, add_special_tokens):
                assert not add_special_tokens
                return SimpleNamespace(ids=[ord(c) for c in text])

        with TemporaryDirectory() as work, patch.dict(sys.modules, tokenizers=SimpleNamespace(Tokenizer=FakeTokenizer)):
            path = Path(work)
            (path / "tokenizer.json").write_text("one")
            source = path / "text"
            source.write_bytes(b"abcdefgh")
            args = SimpleNamespace(corpus=source, num_layers=1)
            config = {"num_hidden_layers": 48}
            layers, corpus, ids = prepare_inputs(args, path, config, [2], None)
            self.assertEqual((layers, corpus["sha256"]), (1, hashlib.sha256(b"abcdefgh").hexdigest()))
            self.assertEqual(make_batch(2, 256, ids), [[97, 98], [99, 100], [101, 102], [103, 104]])
            with self.assertRaisesRegex(ValueError, "at least 12"):
                make_batch(3, 256, ids)
            with self.assertRaisesRegex(ValueError, "need 12"):
                prepare_inputs(args, path, config, [3], None)
            saved = dict(last_layers=1, corpus=corpus)
            args.num_layers = None
            self.assertEqual(prepare_inputs(args, path, config, [2], saved), (1, corpus, ids))
            args.num_layers = 2
            with self.assertRaisesRegex(ValueError, "layers differs"):
                prepare_inputs(args, path, config, [2], saved)
            args.num_layers = 1
            source.write_bytes(b"xbcdefgh")
            with self.assertRaisesRegex(ValueError, "corpus or tokenizer"):
                prepare_inputs(args, path, config, [2], saved)
            source.write_bytes(b"abcdefgh")
            (path / "tokenizer.json").write_text("two")
            with self.assertRaisesRegex(ValueError, "corpus or tokenizer"):
                prepare_inputs(args, path, config, [2], saved)
            args.corpus = None
            with self.assertRaisesRegex(ValueError, "same --corpus"):
                prepare_inputs(args, path, config, [2], saved)

            # Exercise the entry point with a placeholder shard. Neither a weight
            # read nor a process launch is valid until the recipe is verified.
            (path / "weights.safetensors").touch()
            (path / "config.json").write_text(json.dumps({**config, "max_position_embeddings": 32}))
            args.model, args.budget_bytes, args.corpus = str(path), 100, source
            with patch("training_capacity.digest") as shard_digest, patch("subprocess.run") as launch:
                with self.assertRaisesRegex(ValueError, "corpus or tokenizer"):
                    collect(args, lambda *_: path, (dict(saved, snapshot=path.name), {"length": 2}))
                shard_digest.assert_not_called()
                launch.assert_not_called()

    def test_replay_resolves_exact_cached_snapshot(self):
        from bench_lora import snapshot
        rev = "a" * 40
        with TemporaryDirectory() as work, patch.dict("os.environ", HF_HUB_CACHE=work):
            root = Path(work)
            target = root / "models--org--one" / "snapshots" / rev
            target.mkdir(parents=True)
            self.assertEqual(snapshot(None, rev), target)
            (root / "models--org--two" / "snapshots" / rev).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "supply --model PATH"):
                snapshot(None, rev)
            self.assertEqual(snapshot("org/one", rev), target)
            with self.assertRaisesRegex(ValueError, "use --model PATH"):
                snapshot(None, "../custom")

    def test_routed_update_proof_required_for_selection(self):
        row = cell()
        row["routed_b"] = {"x.lora_b": [4, 8, 2]}
        self.assertIsNone(assess(row))
        for t in row["trials"]:
            t["updated_expert_rows"] = {"x.lora_b": 3}
        self.assertIsNotNone(assess(row))
        for invalid in (0, 5, True):
            row["trials"][0]["updated_expert_rows"]["x.lora_b"] = invalid
            self.assertIsNone(assess(row))

    @unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("numpy"),
                         "requires the collection environment")
    def test_saved_routed_factor_change(self):
        import numpy as np
        from safetensors.numpy import save_file
        with TemporaryDirectory() as work:
            path = Path(work) / "adapter.safetensors"
            key = "a.lora_b"
            b = np.zeros((3, 4, 2), dtype=np.float32)
            save_file({key: b}, path)
            factors = routed_factors(path)
            self.assertEqual(factors, {key: [3, 4, 2]})
            with self.assertRaisesRegex(ValueError, "no update"):
                updated_rows(path, factors)
            b[1, 0, 0] = 1
            save_file({key: b}, path)
            self.assertEqual(updated_rows(path, factors), {key: 1})
            b[0, 0, 0] = np.nan
            save_file({key: b}, path)
            with self.assertRaisesRegex(ValueError, "invalid trained"):
                updated_rows(path, factors)

    def test_budget_units_are_exact_through_the_offline_cli(self):
        root = Path(__file__).resolve().parents[2]
        command = [sys.executable, "-S", str(root / "scripts/bench_lora.py"), "--json", "--select",
                   str(root / "site/static/experiments/training-capacity-m4-pro.json"), "--budget"]
        for size, expected in (("6GiB", 6 * 1024**3), ("1.5 GB", 1500000000),
                               ("0.000001MB", 1), ("9007199254740993B", 9007199254740993)):
            with self.subTest(size=size):
                result = json.loads(subprocess.check_output([*command, size], text=True))
                self.assertEqual(result["budget_bytes"], expected)
        for args in (["0"], ["1G"], ["0.1B"], ["-1MiB"], ["6GiB", "--budget-bytes", "1"]):
            with self.subTest(args=args):
                result = subprocess.run([*command, *args], capture_output=True)
                self.assertEqual(result.returncode, 2)

    def test_budget_boundary_and_ties(self):
        small, big = cell(), cell(64, peak=150)
        other = cell(64, True, 149)
        self.assertIsNone(select([small], 99, "nuvec"))
        self.assertEqual(select([small, big], 149, "nuvec")["length"], 32)
        self.assertFalse(select([small, big, other], 150, "nuvec")["checkpoint"])
        for trial in other["trials"]:
            trial["seconds"] = [0.5] * 6
        self.assertTrue(select([big, other], 150, "nuvec")["checkpoint"])

    def test_incomplete_duplicated_or_invalid_trial(self):
        for key, value in [("number", 2), ("status", "interrupted"), ("rss_bytes", 0),
                           ("peak_bytes", -1), ("workload", "b"), ("losses", [1] * 5),
                           ("seconds", [float("nan")] * 6), ("seconds", ["1"] * 6), ("number", True), ("tokens_per_step", [0] * 6)]:
            row = cell()
            row["trials"][0][key] = value
            self.assertIsNone(assess(row), key)
        row = cell()
        row["trials"].pop()
        self.assertIsNone(assess(row))

    def test_peer_losses_and_identity(self):
        a = cell()
        b = copy.deepcopy(a)
        b["engine"] = "mlx"
        for trial in b["trials"]:
            trial["engine"] = "mlx"
        self.assertTrue(compare_losses(a, b)["passed"])
        b["trials"][1]["losses"][0] *= 2
        self.assertFalse(compare_losses(a, b)["passed"])
        b["workload"] = "changed"
        self.assertIsNone(compare_losses(a, b))

    def test_incomplete_identity_and_wrong_peer(self):
        a = cell()
        self.assertIsNone(compare_losses(a, a))
        for key in ("workload", "trials", "length", "checkpoint"):
            malformed = a.copy()
            del malformed[key]
            self.assertIsNone(assess(malformed))
        for status in ("interrupted", "allocation_failure", "invalid"):
            a["trials"][0]["status"] = status
            self.assertIsNone(select([a], 1000, "nuvec"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select([a, a], 1000, "nuvec")

    def test_rejects_modified_recipe_or_token_digest(self):
        recipe = dict(snapshot="fixture", config_sha256="hash", adapter_sha256="initial", shards={"w": "hash"},
                      mask="all next tokens", optimizer="Adam", warmup_updates=1, timed_updates=5, batch_size=4,
                      seed=0, adapter_scale=20, rank=8, last_layers=16, learning_rate=1e-5)
        host = dict(chip="M4 Pro", macos="27", memory_bytes=1024, mlx="0.32.5", mlx_lm="0.32.2",
                    nuvec_base_commit="commit", binary_sha256="binary", driver_sha256="driver")
        row = dict(cell(), tokens_sha256="a" * 64)
        row["workload"] = identity([recipe, row["tokens_sha256"], row["length"], row["checkpoint"]])
        row["run"] = identity([host, recipe])
        report = dict(schema="nuvec-training-capacity-v2", lengths=[32], cells=[row], recipe=recipe, host=host)
        self.assertEqual(checked_report(report), [row])
        for record, key, replacement in [(recipe, "mask", "completion"), (recipe, "optimizer", "SGD"),
                                          (recipe, "adapter_sha256", "new"), (row, "tokens_sha256", "b" * 64),
                                          (host, "binary_sha256", ""), (report, "lengths", [64])]:
            original = record[key]
            record[key] = replacement
            with self.assertRaises(ValueError):
                checked_report(report)
            record[key] = original

    def test_missing_model_has_distinct_status_and_preserves_an_existing_report(self):
        with TemporaryDirectory() as work:
            output = Path(work) / "report.json"
            args = SimpleNamespace(model="missing/fixture", out=output, select=None, replay=None, lengths="512", budget_bytes=100)
            with (patch("sys.platform", "darwin"), patch("platform.machine", return_value="arm64"),
                  patch("bench_lora.snapshot", side_effect=FileNotFoundError("weights"))):
                with self.assertRaisesRegex(ValueError, "missing model prerequisite"):
                    run_capacity(args)
                self.assertEqual(json.loads(output.read_text())["status"], "missing_prerequisite")
                output.write_text("keep prior evidence")
                with self.assertRaises(ValueError):
                    run_capacity(args)
                self.assertEqual(output.read_text(), "keep prior evidence")

    def test_published_pilot_replays_offline(self):
        path = Path(__file__).resolve().parents[2] / "site/static/experiments/training-capacity-m4-pro.json"
        report = json.loads(path.read_bytes())
        cells = checked_report(report)
        budget = report["budget_bytes"]
        self.assertEqual(len(cells), 8)
        for engine in ("mlx", "nuvec"):
            self.assertEqual(select(cells, budget, engine), report["selection"][engine])
        for ours in (c for c in cells if c["engine"] == "nuvec"):
            peer = next(c for c in cells if c["engine"] == "mlx" and c["workload"] == ours["workload"])
            self.assertEqual(compare_losses(ours, peer), ours["matched_loss"])
            self.assertTrue(ours["matched_loss"]["passed"])
        check = report["confirmation"]
        chosen = next(c for c in cells if c["engine"] == "nuvec" and c["workload"] == check["workload"])
        self.assertTrue(valid_trial(check, chosen))
        self.assertEqual(check["length"], report["selection"]["nuvec"]["length"])
        self.assertEqual(check["checkpoint"], report["selection"]["nuvec"]["checkpoint"])
        self.assertLessEqual(check["peak_bytes"], budget)

    def test_published_routed_corpus_report(self):
        path = Path(__file__).resolve().parents[2] / "site/static/experiments/moe-training-capacity-m4-pro.json"
        report = json.loads(path.read_bytes())
        cells = checked_report(report)
        recipe, budget = report["recipe"], report["budget_bytes"]
        self.assertEqual(recipe["last_layers"], 1)
        self.assertEqual(recipe["corpus"]["tokens"], 2628)
        self.assertEqual(recipe["corpus"]["sha256"], "23cdc2dfd49ea09b15717c9d9c3f2ab531f85d23d6b4dd6ffb1951b0478bdb07")
        self.assertEqual({name.split(".")[-2] for name in recipe["routed_b"]}, {"down_proj", "gate_proj", "up_proj"})
        self.assertEqual({shape[0] for shape in recipe["routed_b"].values()}, {128})
        self.assertEqual(len(cells), 4)
        self.assertEqual({c["length"] for c in cells}, {128})
        self.assertEqual(loss_gate(cells), report["comparison"])
        for c in cells:
            self.assertIsNotNone(assess(c))
        for engine in ("mlx", "nuvec"):
            self.assertEqual(select(cells, budget, engine), report["selection"][engine])
        check = report["confirmation"]
        chosen = next(c for c in cells if c["engine"] == "nuvec" and c["workload"] == check["workload"])
        self.assertTrue(confirmed(check, chosen, budget))
        # A tampered provenance field must fail before the cached summaries are usable.
        for value in (True, 511):
            recipe["corpus"]["tokens"] = value
            with self.assertRaisesRegex(ValueError, "corpus identity"):
                checked_report(report)

    def test_longer_routed_rows_use_the_same_trainer_and_pass_matched_checks(self):
        experiments = Path(__file__).resolve().parents[2] / "site/static/experiments"
        original = json.loads((experiments / "moe-routed-training-capacity-m4-pro.json").read_bytes())
        report = json.loads((experiments / "moe-training-lengths-m4-pro.json").read_bytes())
        self.assertEqual(report["recipe"], original["recipe"])
        self.assertEqual(report["host"]["binary_sha256"], original["host"]["binary_sha256"])
        cells = checked_report(report)
        self.assertEqual(len(cells), 8)
        self.assertEqual(report["lengths"], [256, 512])
        self.assertEqual(loss_gate(cells), {"matched_pairs": 4, "qualified": True})
        for cell in cells:
            self.assertIsNotNone(assess(cell))
            if cell["engine"] == "nuvec":
                peer = next(c for c in cells if c["engine"] == "mlx" and c["workload"] == cell["workload"])
                self.assertEqual(compare_losses(cell, peer), cell["matched_loss"])
        for engine in ("nuvec", "mlx"):
            self.assertEqual(select(cells, 24 * 2**30, engine), report["selection"][engine])
        shortest = min(assess(c)["peak_bytes"] for c in cells if c["engine"] == "nuvec")
        self.assertEqual(shortest - 18 * 2**30, 526_468_608)
        selected = next(c for c in cells if c["engine"] == "nuvec" and c["length"] == 512 and not c["checkpoint"])
        self.assertTrue(confirmed(report["confirmation"], selected, 24 * 2**30))

    def test_select_cli_without_site_packages(self):
        root = Path(__file__).resolve().parents[2]
        command = [sys.executable, "-S", str(root / "scripts/bench_lora.py"), "--select",
                   str(root / "site/static/experiments/training-capacity-m4-pro.json"), "--budget-bytes"]
        report = json.loads(subprocess.check_output([*command, "6442450944", "--json"], text=True))
        summary = subprocess.check_output([*command, "6442450944"], text=True)
        for engine, row in report["selection"].items():
            self.assertIn(f"{engine:5}  {row['length']:,} tokens/row", summary)
        self.assertEqual(summary.count("matched loss passed"), 2)
        no_fit = subprocess.check_output([*command, "1"], text=True)
        self.assertEqual(no_fit.count("no measured fit"), 2)
        self.assertEqual(no_fit.count("worst-trial peak"), 2)

    def test_selected_loss_uses_the_same_setting(self):
        # 135-capacity-verdict/SR-001. A passing short control survives all three cases.
        root = Path(__file__).resolve().parents[2]
        source = root / "site/static/experiments/training-capacity-m4-pro.json"
        report = json.loads(source.read_bytes())
        chosen = report["selection"]["nuvec"]
        peer = next(c for c in report["cells"] if c["engine"] == "mlx" and
                    (c["length"], c["checkpoint"]) == (chosen["length"], chosen["checkpoint"]))
        with TemporaryDirectory() as work:
            path = Path(work) / "report.json"
            command = [sys.executable, "-S", str(root / "scripts/bench_lora.py"),
                       "--select", str(path), "--budget", "6GiB"]
            for expected in ("passed", "failed", "unavailable"):
                if expected == "failed":
                    peer["trials"][0]["losses"][0] *= 2
                if expected == "unavailable":
                    report["cells"].remove(peer)
                path.write_text(json.dumps(report))
                answer = json.loads(subprocess.check_output([*command, "--json"]))
                loss = answer["selection"]["nuvec"]["matched_loss"]
                status = "unavailable" if loss is None else ("passed" if loss["passed"] else "failed")
                self.assertEqual(status, expected)
                summary = subprocess.check_output(command, text=True)
                row = next(line for line in summary.splitlines() if line.startswith("nuvec "))
                self.assertIn(f"matched loss {expected}", row)
                if expected == "unavailable":
                    self.assertTrue(answer["comparison"]["qualified"])

    def test_lookup_explains_smallest_peak_and_exact_boundary(self):
        from training_capacity import lookup

        root = Path(__file__).resolve().parents[2]
        report = json.loads((root / "site/static/experiments/moe-training-capacity-m4-pro.json").read_bytes())
        measured = min(assess(c)["peak_bytes"] for c in report["cells"] if c["engine"] == "nuvec")
        miss = lookup(report, measured - 1)
        self.assertIsNone(miss["selection"]["nuvec"])
        self.assertEqual(miss["nearest_over_budget"]["nuvec"]["shortfall_bytes"], 1)
        fit = lookup(report, measured)
        self.assertEqual(fit["selection"]["nuvec"]["headroom_bytes"], 0)
        self.assertIsNone(fit["nearest_over_budget"]["nuvec"])
        command = [sys.executable, "-S", str(root / "scripts/bench_lora.py"), "--select",
                   str(root / "site/static/experiments/moe-training-capacity-m4-pro.json"),
                   "--budget-bytes", str(measured - 1)]
        human = subprocess.check_output(command, text=True)
        self.assertIn(f"{measured:,} bytes", human)
        self.assertIn("short by 1 B", human)
        report["cells"] = [c for c in report["cells"] if c["engine"] == "mlx"]
        self.assertIsNone(lookup(report, measured)["nearest_over_budget"]["nuvec"])
        report["cells"] = None
        with self.assertRaisesRegex(ValueError, "training cells"):
            lookup(report, measured)

    def test_resume_rechecks_current_choice_and_requires_a_matched_control(self):
        old = cell()
        check = dict(old["trials"][0], number=4, checkpoint=False, length=32, fits=True)
        self.assertTrue(confirmed(check, old, 100))
        self.assertFalse(confirmed(check, cell(64), 100))
        self.assertFalse(confirmed(check, old, 99))
        self.assertFalse(confirmed(dict(check, status="interrupted"), old, 100))
        self.assertFalse(confirmed(dict(check, seconds=[]), old, 100))
        peer = copy.deepcopy(old)
        peer["engine"] = "mlx"
        self.assertIsNone(compare_losses(old, peer))
        for trial in peer["trials"]:
            trial["engine"] = "mlx"
        self.assertTrue(loss_gate([old, peer])["qualified"])
        for t in peer["trials"]:
            t["status"] = "allocation_failure"
        self.assertFalse(loss_gate([old, peer])["qualified"])

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires the collection environment")
    def test_invalid_routed_artifact_retains_training_diagnostics(self):
        row = dict(cell(), routed_b={"down.lora_b": [4, 8, 2]})
        reports = [dict(iteration=i, trained_tokens=124 * i, peak_bytes=100, train_loss=12.0,
                        iterations_per_second=1) for i in range(1, 7)]
        result = SimpleNamespace(returncode=0, stdout="\n".join("REPORT " + json.dumps(r) for r in reports),
                                 stderr="1000 maximum resident set size")
        with patch("subprocess.run", return_value=result), patch("training_capacity.updated_rows",
                side_effect=ValueError("unchanged routed adapter")):
            observation = trial(row, "snapshot", "tokens", "initial", "trainer", 1, 4)
        self.assertEqual(observation["status"], "invalid")
        self.assertEqual(observation["detail"], "unchanged routed adapter")
        self.assertEqual(observation["losses"], [12.0] * 6)
        self.assertEqual(observation["tokens_per_step"], [124] * 6)
        self.assertEqual(observation["peak_bytes"], 100)
        self.assertFalse(valid_trial(observation, row))

    def test_replay_preserves_invalid_versus_over_budget_diagnostics(self):
        row = cell()
        sample = dict(row["trials"][0], number=4)
        detail = "routed factor received no update: down_proj.lora_b"
        cases = [
            (dict(sample, status="invalid", detail=detail), "invalid", detail),
            (dict(sample, seconds=[]), "invalid", "failed validation"),
            (sample, "complete", "allocator peak 100 bytes exceeds budget 99 bytes"),
        ]
        for trial, status, expected in cases:
            with self.subTest(expected=expected), patch("training_capacity.trial", return_value=trial):
                checked = confirm(row, None, None, None, None, 1, 99)
                self.assertFalse(checked["fits"])
                self.assertEqual(checked["status"], status)
                self.assertIn(expected, checked["detail"])

                from bench_lora import main
                root = Path(__file__).resolve().parents[2]
                args = ["bench_lora.py", "--replay",
                        str(root / "site/static/experiments/moe-training-capacity-m4-pro.json"), "--budget", "32GiB"]
                with (patch.object(sys, "argv", args), patch("sys.platform", "darwin"),
                      patch("platform.machine", return_value="arm64"), patch("training_capacity.collect", return_value=checked),
                      patch.object(sys, "stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit) as exit):
                    main()
                self.assertEqual(exit.exception.code, 1)
                self.assertIn(expected, stderr.getvalue())

    def test_failure_dispositions(self):
        row = cell()
        self.assertEqual(outcome(row, 99), "over_budget")
        self.assertEqual(outcome(row, 100), "fits")
        for t in row["trials"]:
            t["status"] = "allocation_failure"
        self.assertEqual(outcome(row, 100), "allocation_failure")
        row["trials"][0]["status"] = "interrupted"
        self.assertEqual(outcome(row, 100), "incomplete")


if __name__ == "__main__":
    unittest.main()
