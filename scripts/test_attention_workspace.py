"""Recompute the published attention workspace trials on any host with Python."""

import hashlib
import itertools
import json
import math
import statistics
import unittest
from collections import defaultdict
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "site" / "static" / "experiments"


class AttentionWorkspaceTests(unittest.TestCase):
    def verify_matrix(self, trial, baseline):
        engines = (baseline, "candidate", "mlx")
        orders = list(itertools.permutations(engines))
        groups = defaultdict(dict)
        for row in trial["observations"]:
            self.assertIn(row["round"], range(1, 7))
            self.assertIn(row["position"], (1, 2, 3))
            self.assertEqual(row["engine"], orders[row["round"] - 1][row["position"] - 1])
            group = groups[(row["shape"], row["dtype"], row["engine"])]
            self.assertNotIn(row["round"], group)
            self.assertTrue(math.isfinite(row["us"]) and row["us"] > 0 and row["bytes"] > 0)
            group[row["round"]] = row
        cells = {
            (f"b4-h16-kv8-l{n}-d64-{m}", d)
            for n in (512, 2048)
            for m in ("causal", "full")
            for d in ("float16", "bfloat16")
        }
        self.assertCountEqual(((s["shape"], s["dtype"]) for s in trial["summary"]), cells)
        self.assertEqual(set(groups), {(*cell, engine) for cell in cells for engine in engines})
        for cell in trial["summary"]:
            data = {e: groups[(cell["shape"], cell["dtype"], e)] for e in engines}
            for engine, series in data.items():
                self.assertEqual(set(series), set(range(1, 7)))
                for raw, field in (("us", "median_us"), ("bytes", "median_peak_bytes")):
                    self.assertEqual(cell[engine][field], statistics.median(r[raw] for r in series.values()))
            tag, candidate = cell[baseline]["median_us"], cell["candidate"]["median_us"]
            self.assertAlmostEqual(cell["elapsed_change_percent"], 100 * (candidate / tag - 1), places=3)
        return groups

    def test_published_campaigns(self):
        report = json.loads((EXPERIMENTS / "attention-workspace-m4-pro.json").read_text())
        baseline = json.loads((EXPERIMENTS / report["historical_reference"]).read_text())
        chosen = [trial for trial in report["campaigns"] if trial["id"] == report["qualification_campaign"]]
        self.assertEqual(len(chosen), 1)
        for trial in report["campaigns"]:
            with self.subTest(campaign=trial["id"]):
                hashes = trial["binary_sha256"]
                self.assertEqual(hashes["corrected"], baseline["candidate"]["bench_sha256"])
                self.assertNotEqual(hashes["corrected"], hashes["candidate"])
                self.verify_matrix(trial, "corrected")
                for cell in trial["summary"]:
                    saved = cell["corrected"]["median_peak_bytes"] - cell["candidate"]["median_peak_bytes"]
                    self.assertEqual(cell["allocator_bytes_saved"], saved)
                    if trial is chosen[0] and cell["shape"].endswith("l2048-d64-full"):
                        self.assertLessEqual(cell["elapsed_change_percent"], 3)
                        self.assertGreaterEqual(saved, 64 << 20)

    def test_four_wide_promotion_gate(self):
        trial = json.loads((EXPERIMENTS / "attention-gradient-four-wide-m4-pro.json").read_text())
        self.verify_matrix(trial, "corrected")
        self.assertNotEqual(trial["binary_sha256"]["corrected"], trial["binary_sha256"]["candidate"])
        patch_digest = hashlib.sha256((EXPERIMENTS / trial["patch"]).read_bytes()).hexdigest()
        self.assertEqual(patch_digest, trial["patch_sha256"])
        fixture = "scripts/fixtures/qualification/first_token/candidate-v016.patch.gz"
        self.assertEqual(trial["control_source_patch"]["path"], fixture)
        fixture_digest = hashlib.sha256((EXPERIMENTS.parents[2] / fixture).read_bytes()).hexdigest()
        self.assertEqual(trial["control_source_patch"]["sha256"], fixture_digest)
        reference = json.loads((EXPERIMENTS / "attention-release-review-ac-m4-pro.json").read_bytes())
        self.assertEqual(trial["benchmark_source"]["sha256"], reference["benchmark_source_sha256"])
        gate = trial["gate"]
        self.assertEqual((gate["minimum_primary_improvement_percent"],
                          gate["maximum_cell_regression_percent"],
                          gate["maximum_peak_increase_bytes"]), (3, 3, 0))
        primary_key = (gate["primary_shape"], gate["primary_dtype"])
        self.assertEqual(primary_key, ("b4-h16-kv8-l2048-d64-full", "float16"))
        primary, = (c for c in trial["summary"] if (c["shape"], c["dtype"])
                    == primary_key)
        passes = (primary["elapsed_change_percent"] <= -3
                  and all(c["elapsed_change_percent"] <= 3
                          and c["candidate"]["median_peak_bytes"] <= c["corrected"]["median_peak_bytes"]
                          for c in trial["summary"]))
        self.assertEqual(trial["decision"], "adopt-four-wide" if passes else "retain-corrected-scalar")

    def test_compiled_forward_limits_and_dispatches(self):
        record = json.loads((EXPERIMENTS / "attention-forward-resources-m4-pro.json").read_bytes())
        limit = record["storage_limit_bytes"]
        self.assertEqual(limit, 32768)
        resources = record["compiled_pipelines"]
        self.assertEqual(len(resources), 9)
        self.assertTrue(all(p["normal"] <= limit for p in resources.values()))
        self.assertEqual(sum(p["validated"] > limit for p in resources.values()), 8)
        self.assertEqual(record["validated_row_pipeline"]["static_bytes"], 0)
        self.assertEqual(len(record["sessions"]), 2)
        for session in record["sessions"]:
            self.assertEqual(session["first_engine"], ["control", "integrated"] * 3)
            self.assertEqual(len(session["pairs"]), 6)
            for shape, dispatches in (("gqa", 216), ("tiled", 108)):
                ratios = []
                for pair in session["pairs"]:
                    for engine in ("control", "integrated"):
                        elapsed, count = pair[engine][shape]
                        self.assertGreater(elapsed, 0)
                        self.assertEqual(count, dispatches)
                    ratios.append(pair["integrated"][shape][0] / pair["control"][shape][0])
                self.assertEqual(statistics.median(ratios), session["median_paired_elapsed_ratio"][shape])

    def test_release_control_and_gate(self):
        reports = [
            json.loads((EXPERIMENTS / name).read_bytes())
            for name in ("attention-release-review-m4-pro.json", "attention-release-review-ac-m4-pro.json")
        ]
        for key in ("source_commit", "candidate_sources_sha256", "binary_sha256", "collector_sha256",
                    "benchmark_source_sha256", "baseline", "machine", "memory_bytes", "macos", "mlx"):
            self.assertEqual(reports[0][key], reports[1][key])
        historical = (EXPERIMENTS / "attention-numerics-m4-pro.json").read_bytes()
        original = json.loads(historical)["release"]
        for report in reports:
            self.assertEqual(
                report["baseline"], {**original, "archive_sha256": hashlib.sha256(historical).hexdigest()}
            )
            self.assertEqual(report["binary_sha256"]["tag"], original["bench_sha256"])
            self.assertNotEqual(report["binary_sha256"]["candidate"], original["bench_sha256"])
            groups = self.verify_matrix(report, "tag")
            for cell in report["summary"]:
                key = (cell["shape"], cell["dtype"])
                tags, candidates = groups[(*key, "tag")], groups[(*key, "candidate")]
                self.assertEqual(
                    cell["within_three_percent"],
                    cell["candidate"]["median_us"] <= 1.03 * cell["tag"]["median_us"],
                )
                self.assertEqual(
                    cell["rounds_over_three_percent"],
                    sum(candidates[r]["us"] > 1.03 * tags[r]["us"] for r in range(1, 7)),
                )

    def test_release_kernel_profile(self):
        campaign = json.loads((EXPERIMENTS / "attention-release-review-m4-pro.json").read_bytes())
        profile = json.loads((EXPERIMENTS / "attention-release-kernel-profile-m4-pro.json").read_bytes())
        self.assertEqual(campaign["candidate_sources_sha256"], profile["source"]["candidate_sources_sha256"])
        self.assertEqual(profile["shape"], "b4-h16-kv8-l2048-d64-full")
        self.assertCountEqual(
            [(case["engine"], case["dtype"]) for case in profile["cases"]],
            itertools.product(("tag", "candidate"), ("float16", "bfloat16")),
        )
        for case in profile["cases"]:
            self.assertEqual(case["binary_sha256"], campaign["binary_sha256"][case["engine"]])
            rows = case["kernels"]
            self.assertEqual(len(rows), len({r["kernel_grid"] for r in rows}))
            self.assertTrue(all(r["dispatches"] > 0 and r["gpu_us"] >= 0 for r in rows))
            self.assertEqual(sum(r["gpu_us"] for r in rows), case["total_gpu_us"])
            self.assertEqual(sum(r["dispatches"] for r in rows), case["dispatches"])
            self.assertGreater(case["total_gpu_us"], 0)



if __name__ == "__main__":
    unittest.main()
