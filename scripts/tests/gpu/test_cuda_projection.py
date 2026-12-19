"""Offline checks for the hardware comparison."""

import io
import itertools
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cuda_projection as projection


class ProjectionTests(unittest.TestCase):
    def test_phases_must_reconcile_every_sample(self):
        record = {
            "ms": [6.0] * 36,
            "peak_bytes": None,
            "phases_ms": [[1.0, 2.0, 3.0]] * 36,
        }
        summary = projection.summarize(record, phases=True)
        self.assertEqual(
            summary["phase_medians_ms"],
            {"placement": 1.0, "execution": 2.0, "readback": 3.0},
        )
        with self.assertRaises(ValueError):
            projection.summarize(record)
        for bad in (
            [2.0, 2.0, 3.0],
            [-1.0, 4.0, 3.0],
            [True, 2.0, 3.0],
            [1.0, 2.0],
            [float("nan"), 2.0, 3.0],
            [float("inf"), 2.0, 3.0],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                projection.summarize(
                    {**record, "phases_ms": [bad] + record["phases_ms"][1:]},
                    phases=True,
                )
        with self.assertRaises(ValueError):
            projection.summarize({**record, "phases_ms": []}, phases=True)

    def test_worker_limit(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            projection.worker(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.stdout.buffer.write(b'x' * 2000000)",
                ]
            )

    def test_diagnostic_order(self):
        with TemporaryDirectory() as root, patch.object(projection, "run") as run:
            binary = Path(root) / "candidate"
            binary.write_bytes(b"one")
            run.return_value = {
                "median_ms": 6.0,
                "phase_medians_ms": {
                    "placement": 1.0,
                    "execution": 2.0,
                    "readback": 3.0,
                },
            }
            with patch("sys.stderr"):
                projection.diagnose("cuda", binary)
            calls = run.call_args_list
            self.assertEqual(
                [x.args[2] for x in calls],
                ["inclusive", "streaming", "streaming", "inclusive"] * 2,
            )
            self.assertEqual(
                [x.kwargs["pair"] for x in calls], [0, 0, 1, 1, 2, 2, 3, 3]
            )
            self.assertTrue(all(x.kwargs["phases"] for x in calls))

    def test_changed_binary_has_no_summary(self):
        with (
            patch.object(projection, "fingerprint", side_effect=["old", "new"]),
            patch.object(projection, "run"),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            with self.assertRaisesRegex(ValueError, "executable changed"):
                projection.diagnose("cuda")
            self.assertEqual(stderr.getvalue(), "")

    def test_spread_warning_only_at_twofold(self):
        samples = [
            {
                "median_ms": total,
                "phase_medians_ms": {
                    "placement": 1.0,
                    "execution": total - 2.0,
                    "readback": 1.0,
                },
            }
            for total in (6.0, 6.0, 6.0, 10.0, 6.0, 6.0, 6.0, 6.0)
        ]
        with (
            patch.object(projection, "fingerprint", return_value="hash"),
            patch.object(projection, "run", side_effect=samples),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            projection.diagnose("cuda")
        warnings = [line for line in stderr.getvalue().splitlines() if "spread" in line]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].split()[:2], ["inclusive", "execution"])

    def test_summary_excludes_cold_and_warmup(self):
        record = {"peak_bytes": 64, "ms": [101] * 6 + list(range(30, 0, -1))}
        self.assertEqual(
            projection.summarize(record),
            {"first_ms": 101, "median_ms": 15.5, "p95_ms": 29},
        )
        for bad in ([1] * 35, [1] * 35 + [float("nan")], [0] * 36):
            with self.assertRaises(ValueError):
                projection.summarize({**record, "ms": bad})

    def test_rejects_bad_records(self):
        valid = {"ms": [1] * 36, "peak_bytes": 64}
        for change in (
            {"engine": "cuda"},
            {"rss_bytes": 1},
            {"ms": [True] * 36},
            {"ms": "1" * 36},
            {"peak_bytes": -1},
            {"peak_bytes": True},
            {"peak_bytes": 1.5},
            {"ms": [float("inf")] * 36},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                projection.summarize({**valid, **change})

    def test_rejects_stale_response(self):
        expected = [1.0, -2.0]
        projection.verify(expected, expected)
        for actual in ([-1.0, 2.0], [1.0], [1.0, float("nan")]):
            with self.assertRaises(ValueError):
                projection.verify(actual, expected)

    def test_alternates_and_requires_distinct_inputs(self):
        with TemporaryDirectory() as root, patch.object(projection, "run") as run:
            a = Path(root) / "baseline"
            b = Path(root) / "candidate"
            a.write_bytes(b"one")
            b.write_bytes(b"one")
            with self.assertRaises(ValueError):
                projection.compare(a, b)
            run.assert_not_called()
            b.write_bytes(b"two")
            projection.compare(a, b)
            self.assertEqual(len(run.call_args_list), 16)
            for i in range(0, 16, 4):
                calls = run.call_args_list[i : i + 4]
                self.assertEqual(
                    [x.kwargs["variant"] for x in calls],
                    ["before", "after", "after", "before"],
                )
                self.assertEqual(len({x.kwargs["sha256"] for x in calls}), 2)
                self.assertEqual([x.kwargs["pair"] for x in calls], [0, 0, 1, 1])

            run.reset_mock()
            projection.compare(a, b, modes=("streaming",))
            self.assertEqual(len(run.call_args_list), 8)
            self.assertEqual({x.args[2] for x in run.call_args_list}, {"streaming"})


class GatedTests(unittest.TestCase):
    def setUp(self):
        self.digest = "a" * 64
        self.records = []
        for shape, pair, position, mode in projection.gated_order():
            placement = int(mode == "fresh")
            samples = [
                {
                    "index": i,
                    "placement_ns": placement,
                    "execution_ns": 4,
                    "export_ns": 1,
                    "total_ns": placement + 5,
                    "max_abs_error": 0,
                    "correct": True,
                }
                for i in range(19)
            ]
            self.records.append(
                {
                    "version": 1,
                    "revision": "test",
                    "hardware": "fixture",
                    "driver": None,
                    "python": "3.11",
                    "system": "Linux",
                    "device": "cpu",
                    "precision": "f32",
                    "seed": 72,
                    "mode": mode,
                    "fixture": shape,
                    "shape": projection.GATED[shape],
                    "pair": pair,
                    "position": position,
                    "wheel_sha256": self.digest,
                    "rss_before_reference_bytes": 50,
                    "peak_rss_bytes": 100,
                    "passed": True,
                    "cold": samples[0],
                    "warmups": samples[1:4],
                    "samples": samples[4:],
                }
            )

    def test_wheel_digest(self):
        for archive in [
            {"hashes": {"sha256": self.digest}},
            {"hash": "sha256=" + self.digest},
        ]:
            self.assertEqual(
                projection.wheel_digest(json.dumps({"archive_info": archive})),
                self.digest,
            )
        for origin in [
            None,
            '{"archive_info":{}}',
            '{"archive_info":{"hash":"sha256=abc"}}',
            '{"dir_info":{}}',
        ]:
            with self.assertRaisesRegex(ValueError, "reinstall"):
                projection.wheel_digest(origin)

    def test_gated_replay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "run.jsonl"

            def replay(records):
                p.write_text("".join(json.dumps(row) + "\n" for row in records))
                return list(projection.replay_gated(p, self.digest))

            summary = replay(self.records)
            self.assertEqual([r["dominant"] for r in summary], ["execution"] * 4)
            self.assertEqual(
                summary[0]["phase_median_ns"],
                {"placement": 0, "execution": 4, "export": 1},
            )
            self.assertEqual(summary[1]["phase_median_ns"]["placement"], 1)
            for records in [
                self.records[:-1],
                [self.records[0], *self.records],
                self.records[::-1],
            ]:
                with self.assertRaises(ValueError):
                    replay(records)
            p.write_bytes(b" " * 1048577)
            with self.assertRaises(ValueError):
                list(projection.replay_gated(p, self.digest))

    def test_invalid_gated_record(self):
        row = self.records[0]
        for field, bad in [
            ("samples", []),
            ("shape", [10**12]),
            ("wheel_sha256", "b" * 64),
            ("version", 2),
            ("passed", False),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                projection.check_gated(
                    {**row, field: bad}, next(projection.gated_order()), self.digest
                )
        for field, bad in [
            ("index", 2),
            ("execution_ns", -1),
            ("total_ns", 8),
            ("correct", False),
            ("max_abs_error", float("nan")),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                projection.check_gated(
                    {**row, "cold": {**row["cold"], field: bad}},
                    next(projection.gated_order()),
                    self.digest,
                )


class MatchedProjectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name, name) for name in ("before", "after with spaces")]
        for path in self.paths:
            path.write_text(path.name)
        self.row = {
            "inclusive": [5000] * 6 + list(range(1000, 1030)),
            "resident": [800] * 36,
            "readback": [100] * 36,
            "peak_bytes": 64,
        }
        self.device = "nuvec gpu " + "a" * 64
        self.commands = []

        def run(cmd, **kwargs):
            self.commands.append(cmd)
            self.assertFalse(kwargs.get("shell"))
            self.assertLessEqual(kwargs["timeout"], 120)
            self.assertEqual(kwargs["env"]["MLX_ENABLE_TF32"], "0")
            if cmd[-1] == "--identity":
                return "b" * 64
            gpu = self.device
            if len(self.commands) == 19 and getattr(self, "mismatch", False):
                gpu = "nuvec gpu " + "c" * 64
            row = self.row
            if cmd[0] == str(self.paths[1].resolve()) and getattr(self, "slow", False):
                row = {**row, "resident": [832] * 36}
            return gpu + "\n" + json.dumps(row)

        mock = patch.object(projection.subprocess, "check_output", side_effect=run)
        mock.start()
        self.addCleanup(mock.stop)

    def test_orders_and_warmup(self):
        result = projection.compare_qualified("A40", *self.paths)
        self.assertEqual(len(self.commands), 19)
        self.assertEqual(len({tuple(order["order"]) for order in result["orders"]}), 6)
        for order in result["orders"]:
            self.assertEqual(set(order["order"]), {"before", "after", "mlx"})
            self.assertAlmostEqual(order["after"]["inclusive"]["median_us"], 1.0145)
            self.assertEqual(order["after"]["inclusive"]["p95_us"], 1.028)
        self.assertFalse(result["regressions"])
        self.assertIn(str(self.paths[1].resolve()), self.commands[2])

    def test_interleaved_builds_and_offline_review(self):
        control = self.paths[0].with_name("control")
        control.write_text("control")
        self.slow = True
        report = projection.compare_qualified("A40", *self.paths, control)
        self.assertEqual(len(self.commands), 108)
        self.assertTrue(all(c[1] == "--bench" for c in self.commands))
        orders = [tuple(row["order"]) for row in report["orders"]]
        expected = set(itertools.permutations(("before", "after", "control")))
        for start in range(0, 36, 6):
            self.assertEqual(set(orders[start : start + 6]), expected)
        self.assertNotEqual(orders[:6], orders[6:12])
        self.assertEqual(report["regressions"], ["resident"])
        self.assertEqual(report["paired_ratios"]["resident"]["median"]["control"], 1.04)
        path = control.with_suffix(".json")
        path.write_text(json.dumps(report, sort_keys=True))
        self.commands.clear()
        text = projection.review_comparison(path)
        self.assertIn("Control", text)
        self.assertNotIn("MLX", text)
        report["orders"][20] = report["orders"][21]
        path.write_text(json.dumps(report))
        with self.assertRaises(ValueError):
            projection.review_comparison(path)
        self.assertFalse(self.commands)

    def test_matched_control_does_not_change_release_warning(self):
        control = self.paths[0].with_name("control")
        control.write_text("control")

        def run(cmd, **kwargs):
            ns = 400 if cmd[0] == str(control.resolve()) else 800
            return self.device + "\n" + json.dumps({**self.row, "resident": [ns] * 36})

        with patch.object(projection.subprocess, "check_output", side_effect=run):
            report = projection.compare_qualified("L4", *self.paths, control)
        self.assertEqual(
            report["paired_ratios"]["resident"]["median"],
            {"before": 1.0, "control": 2.0},
        )
        self.assertFalse(report["regressions"])
        path = control.with_suffix(".json")
        report["sha256"]["control"] = report["sha256"]["before"]
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            projection.review_comparison(path)

    def test_build_comparison_requires_distinct_stable_binaries(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            projection.compare_qualified("A40", *self.paths, self.paths[0])
        self.assertFalse(self.commands)
        control = self.paths[0].with_name("control")
        control.write_text("control")
        hashes = [projection.fingerprint(path) for path in (*self.paths, control)]
        with (
            patch.object(
                projection, "fingerprint", side_effect=[*hashes, *hashes[:2], "changed"]
            ),
            self.assertRaisesRegex(ValueError, "executable changed"),
        ):
            projection.compare_qualified("A40", *self.paths, control)
        self.commands.clear()
        self.mismatch = True
        with self.assertRaisesRegex(ValueError, "GPU"):
            projection.compare_qualified("A40", *self.paths, control)

    def test_changed_gpu_on_last_run(self):
        self.mismatch = True
        with self.assertRaisesRegex(ValueError, "GPU"):
            projection.compare_qualified("L4", *self.paths)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            projection.compare_qualified("A40", self.paths[0], self.paths[0])
        with self.assertRaises(ValueError):
            projection.compare_qualified("A40;exit", *self.paths)
        with (
            patch.dict("os.environ", NUVEC_CUDA_TF32="1"),
            self.assertRaises(ValueError),
        ):
            projection.compare_qualified("L4", *self.paths)
        self.assertFalse(self.commands)

    def test_invalid_series(self):
        for key, bad in [
            ("resident", [1] * 35),
            ("inclusive", [True] * 36),
            ("readback", [6000] * 36),
            ("peak_bytes", 0),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(self.row, {key: bad}),
                self.assertRaises(ValueError),
            ):
                projection.compare_qualified("A40", *self.paths)

    def test_only_resident_regresses(self):
        self.slow = True
        report = projection.compare_qualified("L4", *self.paths)
        self.assertEqual(report["regressions"], ["resident"])

    def test_failed_worker_stops_run(self):
        with (
            patch.object(projection.subprocess, "check_output", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            projection.compare_qualified("A40", *self.paths)

    def test_duplicate_fields_and_duplicate_identity(self):
        payload = json.dumps(self.row)
        for text in [
            self.device + "\n" + self.device + "\n" + payload,
            self.device + "\n  " + self.device + "\n" + payload,
            self.device + "\n" + payload + "\n  " + payload,
            self.device + '\n{"peak_bytes":1,' + payload[1:],
        ]:
            with self.assertRaises(ValueError):
                projection.qualified_sample(text)

    def test_review_paired_ratios_and_tail(self):
        self.slow = True
        report = projection.compare_qualified("L4", *self.paths)
        self.assertEqual(
            report["orders"][0]["mlx"]["samples_ns"],
            {key: self.row[key] for key in ("resident", "inclusive", "readback")},
        )
        path = self.paths[0].with_suffix(".json")
        path.write_text(json.dumps(report, sort_keys=True))
        self.commands.clear()
        text = projection.review_comparison(path)
        self.assertIn("13.2/L4/595.112.07/full", text)
        self.assertIn("1.040", text)
        self.assertIn("resident", text)
        self.assertIn("MLX", text)
        self.assertFalse(self.commands)

    def test_readback_is_paired_and_diagnostic_only(self):
        report = projection.compare_qualified("A40", *self.paths)
        orders = []
        for i, row in enumerate(report["orders"]):
            observed = {}
            values = {"before": 100 if i < 3 else 400, "after": 200, "mlx": 500}
            for engine in row["order"]:
                value = values[engine]
                tail = 800 if engine == "after" else 600
                observed[engine] = projection.qualified_stats(
                    {**self.row, "readback": [1] * 6 + [value] * 28 + [tail] * 2}
                )
            orders.append(observed)
        report = projection.comparison_report(report["cell"], report["sha256"], orders)
        self.assertNotIn("readback", report["paired_ratios"])
        path = self.paths[0].with_suffix(".json")
        path.write_text(json.dumps(report))
        text = projection.review_comparison(path)
        # Within-order median ratios are 2 and 0.5. Pooled medians give 0.8.
        self.assertIn("readback median 0.200 1.250 0.400", " ".join(text.split()))
        self.assertIn("readback p95 0.800 1.333 1.333", " ".join(text.split()))
        self.assertNotIn("slower", text)

    def test_review_cli_rejects_excessive_inputs(self):
        path = self.paths[0].with_suffix(".json")
        for raw in (b"[" * 10000, b" " * (2**20 + 1)):
            path.write_bytes(raw)
            result = subprocess.run(
                [sys.executable, "-I", "-S", projection.__file__, "--review", path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn("Traceback", result.stderr)

    def test_review_cli_uses_only_standard_library(self):
        path = self.paths[1].with_suffix(".json")
        report = projection.compare_qualified("A40", *self.paths)
        path.write_text(json.dumps(report))
        cmd = [sys.executable, "-I", "-S", projection.__file__, "--review", path]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("A40", result.stdout)
        self.assertNotIn("slower", result.stdout)
        del report["orders"][-1]["mlx"]["samples_ns"]
        path.write_text(json.dumps(report))
        failed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(failed.returncode, 2)
        self.assertEqual(failed.stdout, "")
        self.assertIn("missing raw timings", failed.stderr)

    def test_unequal_controls_and_p95(self):
        # The median of paired ratios differs from the ratio of pooled medians.
        rows = []
        for before, after in zip(
            [100, 100, 100, 200, 200, 200], [100, 100, 100, 100, 100, 200]
        ):
            record = {}
            for engine, value in (("before", before), ("after", after), ("mlx", 400)):
                record[engine] = projection.qualified_stats(
                    {
                        **self.row,
                        "resident": [1] * 6
                        + [value] * 28
                        + [800 if engine == "after" else 400] * 2,
                    }
                )
            rows.append(record)
        ratios = projection.paired_ratios(rows)["resident"]
        self.assertEqual(ratios["median"]["before"], 1)
        self.assertEqual(ratios["median"]["mlx"], 0.25)
        self.assertEqual(ratios["p95"]["before"], 2)

    def test_invalid_reviews(self):
        report = projection.compare_qualified("A40", *self.paths)
        path = self.paths[0].with_suffix(".json")
        text = json.dumps(report)
        self.commands.clear()
        for bad in [
            " " * (2**20 + 1),
            '{"cell":"duplicate",' + text[1:],
            text.replace("13.2/A40", "13.2/L4x"),
            text.replace('"before": 1.0', '"before": 1.2', 1),
            json.dumps({**report, "orders": report["orders"][::-1]}),
            text.replace('"regressions": []', '"regressions": ["resident"]'),
            text.replace('"median_us": 1.0145', '"median_us": 2.0', 1),
            text.replace('"peak_bytes": 64', '"peak_bytes": true', 1),
            text.replace('"p95_us": 1.028', '"p95_us": NaN', 1),
            text.replace('"median_us": 1.0145', '"median_us": 1e999', 1),
            text.replace('"resident": [800', '"resident": [0', 1),
            json.dumps({**report, "orders": report["orders"][:-1]}),
            json.dumps({**report, "orders": [report["orders"][0]] * 6}),
            json.dumps({**report, "sha256": dict.fromkeys(report["sha256"], "a" * 64)}),
            json.dumps({**report, "orders": [None] * 6}),
            "[]",
        ]:
            with self.subTest(case=bad[:65]), self.assertRaises(ValueError):
                path.write_text(bad)
                projection.review_comparison(path)
        self.assertFalse(self.commands)

    def test_exact_three_percent_is_not_a_regression(self):
        def measured(ns):
            return projection.qualified_stats({**self.row, "resident": [ns] * 36})

        for candidate in (2368, 2369, 2370):
            rows = [
                {
                    "before": measured(2300),
                    "after": measured(candidate),
                    "mlx": measured(3000),
                }
                for _ in range(6)
            ]
            report = projection.comparison_report("cell", {}, rows)
            self.assertEqual(
                report["regressions"], ["resident"] if candidate > 2369 else []
            )
