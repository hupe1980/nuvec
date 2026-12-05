"""Recompute the routed-backward physical campaign and exercise its identity checks."""

import copy
import hashlib
import json
import math
import unittest
from pathlib import Path

import bench_routed_backward as bench

EXPERIMENTS = Path(__file__).resolve().parents[1] / "site/static/experiments"
ARCHIVE = EXPERIMENTS / "moe-training-capacity-m4-pro.json"
RESULT = EXPERIMENTS / "moe-routed-backward-m4-pro.json"


class RoutedBackwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = json.loads(ARCHIVE.read_bytes())
        cls.result = json.loads(RESULT.read_bytes())

    def test_published_campaign(self):
        self.assertEqual(self.result["archive_sha256"], bench.capacity.digest(ARCHIVE))
        build = self.result["build_context"]
        self.assertEqual(
            build["patch_sha256"], bench.capacity.digest(EXPERIMENTS / build["control_reverse_patch"])
        )
        self.assertNotEqual(
            build["sources"]["baseline"]["embedded_standard_metal_library_sha256"],
            build["sources"]["candidate"]["embedded_standard_metal_library_sha256"],
        )
        self.assertEqual(bench.validate(self.result, self.archive), self.result["summary"])

    def test_different_worker_incomplete_update_or_missing_expert_is_rejected(self):
        for corruption in ("copy", "tokens", "rows", "order", "confirmation"):
            with self.subTest(corruption):
                data = copy.deepcopy(self.result)
                trial = data["sessions"][0]["trials"][0]
                if corruption == "copy":
                    other = data["sessions"][0]["trials"][1]
                    data["sessions"][0]["trials"][0] = dict(other, peer=trial["peer"])
                elif corruption == "tokens":
                    trial["tokens_per_step"][-1] -= 1
                elif corruption == "rows":
                    trial["updated_expert_rows"].clear()
                elif corruption == "order":
                    data["sessions"][0] = copy.deepcopy(data["sessions"][-1])
                else:
                    data["confirmations"].pop()
                with self.assertRaises(ValueError):
                    bench.validate(data, self.archive)

    def test_allocation_observations(self):
        trace = json.loads((EXPERIMENTS / "moe-routed-allocations-m4-pro.json").read_bytes())
        self.assertEqual(trace["archive_sha256"], bench.capacity.digest(ARCHIVE))
        self.assertEqual(trace["initial_adapter_sha256"], self.archive["recipe"]["adapter_sha256"])
        self.assertEqual(trace["tokens_sha256"], self.archive["cells"][0]["tokens_sha256"])
        counts = []
        for run in trace["runs"]:
            raw = [e for e in run["events"] if isinstance(e, list)]
            callbacks = [e for e in run["events"] if isinstance(e, dict)]
            self.assertEqual(len(callbacks), 1)
            self.assertEqual(callbacks[0]["supervised_targets"], 508)
            grouped = []
            packed = []
            for name, dtype, inputs, shape, size, before, after, prior_peak, peak in raw:
                width = {"bfloat16": 2, "int32": 4, "uint32": 4, "float32": 4}[dtype]
                self.assertEqual(size, width * math.prod(shape))
                self.assertTrue(before <= prior_peak <= peak and after <= peak)
                if name == "take_along_axis" and shape in (
                    [4064, 768, 256],
                    [4064, 2048, 96],
                    [4064, 768, 32],
                    [4064, 2048, 12],
                ):
                    self.assertEqual(inputs[0][0], 128)
                    packed.append(size)
                if (
                    name == "gather_qmm"
                    and len(inputs) == 7
                    and inputs[1][0] == 128
                    and inputs[0][-1] == inputs[1][-2]
                    and shape[-1] == 8 * inputs[1][-1]
                ):
                    grouped.append(shape)
            counts.append((len(packed), sum(packed), len(grouped)))
            high = max(e[-1] for e in raw)
            if "completed update" in run["run"]:
                self.assertEqual(high, callbacks[0]["peak_bytes"])
            else:
                self.assertGreater(high, callbacks[0]["peak_bytes"])
        self.assertEqual(counts, [(9, 10786701312, 0)] * 3 + [(0, 0, 3)])

    def test_calibration_selects_the_predeclared_rotations(self):
        projected = json.loads((EXPERIMENTS / "moe-routed-training-capacity-m4-pro.json").read_bytes())
        cells = bench.capacity.checked_report(projected)
        origin = projected["projection"]
        self.assertEqual(origin["source"], RESULT.name)
        self.assertEqual(origin["sha256"], bench.capacity.digest(RESULT))
        self.assertEqual(origin["orders"], [1, 4, 5])
        self.assertEqual(projected["recipe"], self.result["recipe"])
        self.assertEqual(projected["host"]["binary_sha256"], self.result["workers"]["candidate"])
        fields = {
            "updated_expert_rows",
            "workload",
            "status",
            "peak_bytes",
            "rss_bytes",
            "losses",
            "tokens_per_step",
            "seconds",
            "engine",
        }
        for cell in cells:
            peer = "candidate" if cell["engine"] == "nuvec" else "mlx"
            raw = {
                s["number"]: s
                for group in self.result["sessions"]
                if group["checkpoint"] is cell["checkpoint"]
                for s in group["trials"]
                if s["peer"] == peer
            }
            self.assertIsNotNone(bench.capacity.assess(cell))
            self.assertEqual([s["source_number"] for s in cell["trials"]], origin["orders"])
            for sample in cell["trials"]:
                self.assertEqual(
                    {k: sample[k] for k in fields}, {k: raw[sample["source_number"]][k] for k in fields}
                )
        budget = projected["budget_bytes"]
        for engine in ("nuvec", "mlx"):
            self.assertEqual(bench.capacity.select(cells, budget, engine), projected["selection"][engine])
        c = projected["confirmation"]
        raw = next(x for x in self.result["confirmations"] if x["checkpoint"] is c["checkpoint"])
        self.assertEqual({k: c[k] for k in fields}, {k: raw[k] for k in fields})
        selected = next(x for x in cells if x["engine"] == "nuvec" and x["checkpoint"] is c["checkpoint"])
        self.assertTrue(bench.capacity.confirmed(c, selected, budget))

    def test_grouped_comparison_and_exact_projection(self):
        archive_path = EXPERIMENTS / "moe-training-lengths-m4-pro.json"
        raw_path = EXPERIMENTS / "moe-grouped-adapter-backward-m4-pro.json"
        archive = json.loads(archive_path.read_bytes())
        raw = json.loads(raw_path.read_bytes())
        projected = json.loads((EXPERIMENTS / "moe-grouped-training-capacity-m4-pro.json").read_bytes())
        self.assertEqual(raw["archive_sha256"], bench.capacity.digest(archive_path))
        self.assertEqual(raw["workers"]["baseline"], self.result["workers"]["candidate"])
        build = raw["build_context"]
        self.assertEqual(build["patch_sha256"], bench.capacity.digest(EXPERIMENTS / build["control_reverse_patch"]))
        self.assertEqual(build["sources"]["baseline"]["embedded_standard_metal_library_sha256"],
                         build["sources"]["candidate"]["embedded_standard_metal_library_sha256"])
        restore = build["source_reconstruction"]
        self.assertEqual(restore["native_delta_sha256"], bench.capacity.digest(EXPERIMENTS.parents[2] / restore["native_delta"]))
        self.assertEqual(restore["trainer_delta_sha256"], bench.capacity.digest(EXPERIMENTS / restore["trainer_delta"]))
        self.assertEqual(bench.validate(raw, archive), raw["summary"])
        self.assertEqual(bench.project_capacity(raw, archive, raw_path), projected)
        for group in raw["sessions"]:
            for trial in group["trials"]:
                self.assertEqual(trial["tokens_per_step"], [1020] * 6)
        for name in ("length", "budget_bytes"):
            corrupted = copy.deepcopy(raw)
            corrupted[name] += 1
            with self.assertRaises(ValueError):
                bench.validate(corrupted, archive)
        for corner in ("candidate", "confirmation"):
            corrupted = copy.deepcopy(raw)
            if corner == "candidate":
                samples = next(g["trials"] for g in corrupted["sessions"] if not g["checkpoint"])
                sample = next(t for t in samples if t["peer"] == "candidate")
            else:
                sample = next(t for t in corrupted["confirmations"] if not t["checkpoint"])
            sample["peak_bytes"] = bench.BUDGET + 1
            self.assertFalse(bench.validate(corrupted, archive)[0]["qualified"])

    def test_integrated_recipe_replays(self):
        evidence = json.loads((EXPERIMENTS / "moe-grouped-adapter-replay-m4-pro.json").read_bytes())
        self.assertNotEqual(evidence["integrated_worker_sha256"], evidence["frozen_candidate_sha256"])
        expected = []
        for source in ("moe-grouped-training-capacity-m4-pro.json", "moe-grouped-training-512-m4-pro.json"):
            report = json.loads((EXPERIMENTS / source).read_bytes())
            if report["selection"]["nuvec"]:
                expected.append(source)
        self.assertEqual([r["source"] for r in evidence["replays"]], expected)
        for replay in evidence["replays"]:
            p = EXPERIMENTS / replay["source"]
            self.assertEqual(bench.capacity.digest(p), replay["source_sha256"])
            saved = json.loads(p.read_bytes())
            output = replay["output"]
            self.assertEqual(output["recipe"], saved["recipe"])
            self.assertEqual(output["budget_bytes"], bench.BUDGET)
            self.assertEqual(output["host"]["binary_sha256"], evidence["integrated_worker_sha256"])
            self.assertEqual(saved["host"]["binary_sha256"], evidence["frozen_candidate_sha256"])
            for k in bench.HOST_FIELDS + ("driver_sha256",):
                self.assertEqual(output["host"][k], saved["host"][k])
            choice = saved["selection"]["nuvec"]
            cell = next(c for c in saved["cells"] if c["engine"] == "nuvec" and c["checkpoint"] is choice["checkpoint"])
            run = bench.capacity.identity([output["host"], output["recipe"]])
            self.assertTrue(bench.capacity.confirmed(output["confirmation"], dict(cell, run=run), bench.BUDGET))
            peer = next(c for c in saved["cells"] if c["workload"] == cell["workload"] and c["engine"] == "mlx")
            losses = output["confirmation"]["losses"]
            errors = [abs(a - b) / abs(b) for a, b in zip(losses, peer["trials"][0]["losses"])]
            self.assertLessEqual(max(errors), .02)
            self.assertLessEqual(sum(errors) / len(errors), .01)

    def test_grouped_stretch_independent_confirmations(self):
        raw = json.loads((EXPERIMENTS / "moe-grouped-adapter-backward-m4-pro.json").read_bytes())
        path = EXPERIMENTS / "moe-grouped-training-512-m4-pro.json"
        report = json.loads(path.read_bytes())
        cells = bench.capacity.checked_report(report)
        reference = report["reference"]
        for key in ("frozen_workers", "historical_capacity"):
            self.assertEqual(reference[key + "_sha256"], bench.capacity.digest(EXPERIMENTS / reference[key]))
        self.assertEqual(report["host"]["binary_sha256"], raw["workers"]["candidate"])
        self.assertEqual(report["host"]["driver_sha256"], raw["workers"]["mlx"])
        self.assertEqual(report["recipe"], raw["recipe"])
        self.assertEqual(report["lengths"], [512])
        self.assertEqual(report["budget_bytes"], bench.BUDGET)
        self.assertEqual(len(cells), 4)
        self.assertEqual(bench.capacity.loss_gate(cells), {"matched_pairs": 2, "qualified": True})
        self.assertEqual(report["selection"], {
            p: bench.capacity.select(cells, bench.BUDGET, p) for p in ("nuvec", "mlx")
        })
        checks = report["mode_confirmations"]
        self.assertEqual([c["checkpoint"] for c in checks], [False, True])
        for check in checks:
            cell = next(c for c in cells if c["engine"] == "nuvec" and c["checkpoint"] is check["checkpoint"])
            reference = next(c for c in cells if c["engine"] == "mlx" and c["checkpoint"] is check["checkpoint"])
            self.assertTrue(bench.capacity.valid_trial(check, cell))
            self.assertEqual(check["number"], 4)
            self.assertEqual(check["length"], 512)
            self.assertEqual(check["fits"], check["peak_bytes"] <= bench.BUDGET)
            self.assertEqual(check["tokens_per_step"], [2044] * 6)
            errors = [abs(a - b) / abs(b) for a, b in zip(check["losses"], reference["trials"][0]["losses"])]
            self.assertLessEqual(max(errors), .02)
            self.assertLessEqual(sum(errors) / len(errors), .01)
        if choice := report["selection"]["nuvec"]:
            self.assertEqual(report["confirmation"], next(c for c in checks if c["checkpoint"] is choice["checkpoint"]))
            self.assertTrue(report["confirmation"]["fits"])

    def test_grouped_allocation_observations(self):
        archive = EXPERIMENTS / "moe-training-lengths-m4-pro.json"
        trace = json.loads((EXPERIMENTS / "moe-grouped-adapter-allocations-m4-pro.json").read_bytes())
        original = json.loads(archive.read_bytes())
        self.assertEqual(trace["archive_sha256"], bench.capacity.digest(archive))
        self.assertEqual(trace["initial_adapter_sha256"], original["recipe"]["adapter_sha256"])
        self.assertEqual(trace["tokens_sha256"], next(c for c in original["cells"] if c["length"] == 256)["tokens_sha256"])
        self.assertEqual([r["role"] for r in trace["runs"]], ["baseline", "candidate"])
        for run in trace["runs"]:
            patch = trace["observer_patches"][run["role"]]
            self.assertEqual(hashlib.sha256(patch.encode()).hexdigest(), run["observer_patch_sha256"])
            observed = []
            callbacks = []
            for event in run["events"]:
                if isinstance(event, list):
                    op, dtype, inputs, shape, size, before, after, prior_peak, peak = event
                    width = {"bfloat16": 2, "int32": 4, "uint32": 4, "float32": 4}[dtype]
                    self.assertEqual(size, width * math.prod(shape))
                    self.assertTrue(before <= prior_peak <= peak and after <= peak)
                    observed.append(event)
                    continue
                callback = event["training_callback"]
                callbacks.append(callback)
                self.assertEqual(callback["peak_bytes"], max(e[-1] for e in observed))
                large = [e for e in observed if e[1] == "float32" and e[3][0] == 8160 and e[4] >= 100 << 20]
                direct = [e for e in observed if e[0] == "segmented_mm"]
                if run["role"] == "baseline":
                    for name in ("matmul", "take_along_axis"):
                        self.assertEqual(sorted(e[4] for e in large if e[0] == name), [200540160] * 3 + [534773760] * 3)
                    self.assertFalse(direct)
                else:
                    self.assertFalse(large)
                    self.assertEqual(len(direct), 6)
                    for e in direct:
                        lhs, rhs, segments = e[2]
                        self.assertEqual((lhs[1], rhs[0], segments, e[3]), (8160, 8160, [128, 2], [128, lhs[0], rhs[1]]))
                observed.clear()
            self.assertFalse(observed)
            self.assertEqual([(c["iteration"], c["trained_tokens"]) for c in callbacks], [(1, 1020), (2, 2040)])

    def test_bad_confirmation_memory_does_not_qualify(self):
        data = copy.deepcopy(self.result)
        for confirmation in data["confirmations"]:
            baseline = next(row for row in data["summary"] if row["checkpoint"] is confirmation["checkpoint"])
            confirmation["peak_bytes"] = baseline["peak_bytes"]["baseline"]
        self.assertTrue(all(not row["qualified"] for row in bench.validate(data, self.archive)))


if __name__ == "__main__":
    unittest.main()
