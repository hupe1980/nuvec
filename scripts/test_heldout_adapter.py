"""Recompute the held-out quality decision from the published measurements."""

import copy
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import heldout_adapter as quality

RAW = Path(__file__).resolve().parents[1] / "site/static/experiments/moe-heldout-adapter-m4-pro.json"


class HeldOutAdapterTests(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(RAW.read_bytes())

    def test_atomic_output_and_bounded_input(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "report.json"
            with self.assertRaises(ValueError):
                quality.write_once(path, {"bad": float("nan")})
            self.assertFalse(path.exists())
            quality.write_once(path, {"original": 1})
            with self.assertRaises(FileExistsError):
                quality.write_once(path, {"replacement": 1})
            self.assertEqual(quality.load_report(path), {"original": 1})
            path.write_bytes(b"0" * (1024 * 1024 + 1))
            with self.assertRaisesRegex(ValueError, "large"):
                quality.load_report(path)

    def test_bundle_is_loadable_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source, bundle = root / "trained", root / "bundle"
            source.mkdir()
            (source / "adapters.safetensors").write_bytes(b"factors")
            with self.assertRaises(FileNotFoundError):
                quality.publish_bundle(bundle, source, self.report)
            self.assertFalse(bundle.exists())
            (source / "adapter_config.json").write_text("{}")
            quality.publish_bundle(bundle, source, self.report)
            self.assertEqual(quality.adapter_identity(source), quality.adapter_identity(bundle))
            self.assertEqual(quality.load_report(bundle / "report.json"), self.report)
            with self.assertRaises(FileExistsError):
                quality.publish_bundle(bundle, source, {})
            self.assertEqual(quality.load_report(bundle / "report.json"), self.report)

    @unittest.skipUnless(shutil.which("just"), "public just command requires just")
    def test_public_recipe_forwards_paths_and_subcommands(self):
        with tempfile.TemporaryDirectory() as name:
            missing = Path(name) / "missing report.json"
            result = subprocess.run(
                ["just", "adapter-quality", "check", str(missing)],
                cwd=quality.ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(str(missing), result.stderr)
            # Help is also available on hosts without the optional MLX environment.
            sentinel = Path(name) / "uv"
            sentinel.write_text("#!/bin/sh\nexit 99\n")
            sentinel.chmod(0o755)
            help_text = subprocess.check_output(
                ["just", "adapter-quality", "collect", "--help"],
                cwd=quality.ROOT,
                env={**os.environ, "PATH": name + os.pathsep + os.environ["PATH"]},
                text=True,
            )
            self.assertIn("--bundle", help_text)

    def test_published_complete_comparison(self):
        self.assertEqual(
            quality.capacity.digest(RAW), "ac209c8a07ca3b7194827c970cb5c2e462655296cc06775dc01bdd61b79f4e81"
        )
        result = quality.checked(self.report)
        self.assertEqual(result["targets"], 11995)
        self.assertEqual([f["targets"] for f in result["per_file"]], [4375, 2875, 4745])
        self.assertEqual(len(self.report["observations"]), 12)

    def test_downstream_transfer_on_frozen_budget_module(self):
        path = RAW.with_name("moe-heldout-mrun-budget-m4-pro.json")
        self.assertEqual(
            quality.capacity.digest(path), "a35b3fb8f0c2f79936ee8d6a48874c57a4b8a8de94af9eca3bb9bf9f6ab2668a"
        )
        result = json.loads(path.read_bytes())
        manifest = result["manifest"]
        self.assertEqual(
            manifest["url"],
            "https://raw.githubusercontent.com/hupe1980/mrun/c45cfb34b6becb131bc5f3eafc87cf3035055ef0/crates/mrun-engine/src/budget.rs",
        )
        self.assertEqual(
            manifest["source_sha256"], "497167478c55988b2a0f7d20c67537319f2ff0282b72e70836dd2f1575592fbe"
        )
        self.assertEqual(
            manifest["batch_sha256"], "a4bdc6aabb3fa54813536833ede2237c7d0251f5ee1c90e7eadfc37dcb6aeb92"
        )
        self.assertEqual(manifest["starts"], list(range(0, 9630, 511)))
        self.assertEqual(manifest["lengths"], [512] * 18 + [433])
        self.assertEqual(manifest["excluded_starts"], [])
        self.assertEqual(result["adapter"], self.report["training"]["adapted"])
        self.assertEqual(result["snapshot"], self.report["recipe"]["snapshot"])
        self.assertEqual(result["collector_sha256"], self.report["collector_sha256"])
        self.assertEqual(result["native_sha256"], self.report["workers"]["nuvec"])
        targets = sum(n - 1 for n in manifest["lengths"])
        self.assertEqual((manifest["targets"], manifest["source_tokens"]), (targets, targets + 1))
        native, mlx = result["nuvec"], result["mlx"]
        self.assertEqual(native["targets"], targets)
        gaps = []
        for state, native_label in (("base", "base"), ("adapted", "adapter")):
            ref = mlx[state]
            self.assertEqual((ref["targets"], ref["file"]), (targets, "budget.rs"))
            self.assertEqual(ref["mean_nll"], ref["sum_nll"] / targets)
            mean = native[f"{native_label}_sum_nll"] / targets
            self.assertEqual(native[f"{native_label}_mean_nll"], mean)
            gaps.append(abs(mean - ref["mean_nll"]))
        self.assertEqual(result["max_gap"], max(gaps))
        self.assertLessEqual(max(gaps), quality.TOLERANCE)
        deltas = [
            native["adapter_mean_nll"] - native["base_mean_nll"],
            mlx["adapted"]["mean_nll"] - mlx["base"]["mean_nll"],
        ]
        self.assertEqual(native["delta_mean_nll"], deltas[0])
        self.assertEqual(result["signed_deltas"], deltas)
        self.assertLess(max(deltas), 0)
        self.assertEqual(result["outcome"], "improved")

    def test_window_seams_tail_and_leakage(self):
        for size in (2, 511, 512, 513, 1023, 1024):
            with self.subTest(size=size):
                ids = list(range(size))
                rows, _, excluded = quality.windows(ids, [-1])
                self.assertEqual(excluded, [])
                self.assertEqual([i for row in rows for i in row[1:]], ids[1:])
                self.assertTrue(all(2 <= len(row) <= 512 for row in rows))
        rows, starts, excluded = quality.windows(list(range(600)), list(range(32)))
        self.assertEqual((starts, excluded, rows), ([511], [0], [list(range(511, 600))]))
        with self.assertRaisesRegex(ValueError, "overlap"):
            quality.windows([1, 2, 3], [0, 1, 2, 3, 4])

    def test_rejects_mixed_inputs_and_incomplete_work(self):
        for field in ("worker", "batch_sha256", "adapter", "targets", "sum_nll", "mean_nll"):
            with self.subTest(field=field):
                bad = copy.deepcopy(self.report)
                bad["observations"][0][field] = {
                    "worker": "a" * 64,
                    "batch_sha256": "b" * 64,
                    "adapter": {"weights_sha256": "a" * 64},
                    "targets": True,
                    "sum_nll": float("nan"),
                    "mean_nll": -1.0,
                }[field]
                with self.assertRaises(ValueError):
                    quality.checked(bad)
        for key in ("targets_per_step", "updated_expert_rows", "losses"):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.report)
                bad["training"][key] = []
                with self.assertRaises(ValueError):
                    quality.checked(bad)
        for omit in (True, False):
            with self.subTest(omit=omit):
                bad = copy.deepcopy(self.report)
                bad["observations"].pop()
                if not omit:
                    bad["observations"].append(bad["observations"][0])
                with self.assertRaises(ValueError):
                    quality.checked(bad)

    def test_frozen_corpus_and_claim(self):
        bad = copy.deepcopy(self.report)
        bad["cohort"]["files"][0]["starts"][0] += 1
        with self.assertRaisesRegex(ValueError, "cohort"):
            quality.checked(bad)
        bad = copy.deepcopy(self.report)
        bad["summary"]["decision"] = "untested"
        with self.assertRaisesRegex(ValueError, "published result"):
            quality.checked(bad)

    def set_means(self, delta_by_file, mlx_base=3.0):
        for row in self.report["observations"]:
            base = mlx_base if row["engine"] == "mlx" else 3.0
            mean = base + (delta_by_file[row["file"]] if row["state"] == "adapted" else 0.0)
            row["sum_nll"] = mean * row["targets"]
            row["mean_nll"] = mean

    def test_decision_is_token_weighted_and_paired(self):
        self.set_means(dict(zip(quality.FILES, (-0.1, 0.22, -0.1), strict=True)))
        self.assertEqual(quality.summarize(self.report)["decision"], "improved")
        for delta, verdict in [(0.0, "inconclusive"), (0.2, "worse")]:
            self.set_means(dict.fromkeys(quality.FILES, delta))
            self.assertEqual(quality.summarize(self.report)["decision"], verdict)
        self.set_means(dict.fromkeys(quality.FILES, -0.1), mlx_base=3.02)
        result = quality.summarize(self.report)
        self.assertFalse(result["parity"])
        self.assertEqual(result["decision"], "inconclusive")
        self.set_means(dict.fromkeys(quality.FILES, -0.001))
        for row in self.report["observations"]:
            if row["engine"] == "mlx" and row["state"] == "adapted":
                row["mean_nll"] = 3.001
                row["sum_nll"] = row["targets"] * row["mean_nll"]
        result = quality.summarize(self.report)
        self.assertTrue(result["parity"])
        self.assertEqual(result["decision"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
