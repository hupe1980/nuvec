"""Offline checks for the hardware comparison."""

import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __package__:
    from . import cuda_projection as projection
else:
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
        import json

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
        import json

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


if __name__ == "__main__":
    unittest.main()
