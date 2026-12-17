"""Offline forecast evidence tests. No weights or inference dependencies."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chronos2 as forecast
import numpy as np


class Evidence(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for case in forecast.CASES:
            raw = np.zeros((2, 1, 21, 152), dtype=np.float32)
            if case == "group":
                raw[1] = 2
            if case == "weather":
                raw[0] = 0.1
            np.save(self.out / f"official-{case}.npy", raw)
            raw[0, 0, 1, 55] += 5e-5
            raw[0, 0, 19, 56] += 2e-5
            name = "cpu.npy" if case == "baseline" else f"cpu.{case}.npy"
            np.save(self.out / name, raw)
        self.record = {
            "schema": 1,
            "workload": copy.deepcopy(forecast.WORKLOAD),
            "devices": ["cpu"],
            "iterations": 10,
            "timing": {key: forecast.timing(10, 300) for key in ("official", "cpu")},
            "comparison": forecast.evaluate(self.out, ["cpu"]),
        }

    def check(self):
        (self.out / "report.json").write_text(json.dumps(self.record))
        forecast.check(self.out)

    def test_wheel_replay(self):
        for path in self.out.glob("cpu*.npy"):
            path.rename(self.out / ("wheel-cuda" + path.name[3:]))
        self.record["devices"] = ["wheel-cuda"]
        self.record["timing"]["wheel-cuda"] = self.record["timing"].pop("cpu")
        self.record["comparison"] = forecast.evaluate(self.out, ["wheel-cuda"])
        self.check()
        for bad in ["../cpu", "wheel-../cpu", "cuda", "wheel-gpu"]:
            self.record["devices"] = [bad]
            with self.assertRaisesRegex(ValueError, "device"):
                self.check()
        self.record["devices"] = ["wheel-cuda"]
        self.record["iterations"] = 1001
        with self.assertRaisesRegex(ValueError, "timing"):
            self.check()

    def test_forecast_requires_full_checkpoint(self):
        import chronos_forecast

        path = self.out / "bad.safetensors"
        path.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, forecast.REVISION):
            chronos_forecast.verify_checkpoint(path)

    def test_invalid_wheel_configuration(self):
        for args in (
            ["--devices", "cuda"],
            ["--wheel-python", str(self.out / "missing")],
            ["--wheel-python", "python", "--accelerate"],
            ["--wheel-python", "python", "--check", str(self.out)],
            ["--wheel-python", "python", "--iterations", "0"],
        ):
            with (
                patch("sys.argv", ["chronos2", *args]),
                patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                forecast.main()
            self.assertEqual(error.exception.code, 2)

    def test_delivery(self):
        self.check()
        levels = self.record["comparison"]["errors"]["cpu"]["levels"]
        self.assertEqual(len(levels), 21)
        self.assertEqual(levels[1]["q"], 0.05)
        self.assertEqual(levels[19]["q"], 0.95)
        self.assertGreater(levels[1]["max_all"], 0)
        self.assertEqual(levels[1]["max_delivery"], 0)
        self.assertAlmostEqual(levels[19]["mae_delivery"], 2e-5 / 192, places=13)

    def test_modified_record(self):
        original = copy.deepcopy(self.record)
        for key in ("gap", "release_utc", "levels", "revision"):
            self.record = copy.deepcopy(original)
            self.record["workload"].pop(key)
            with self.assertRaisesRegex(ValueError, "workload"):
                self.check()
        self.record = copy.deepcopy(original)
        self.record["comparison"]["errors"]["cpu"]["levels"].pop()
        with self.assertRaisesRegex(ValueError, "recorded errors"):
            self.check()
        self.record = original
        self.record["timing"]["cpu"]["series_per_second"] = 10
        with self.assertRaisesRegex(ValueError, "throughput"):
            self.check()

    def test_modified_predictions(self):
        original = (self.out / "cpu.npy").read_bytes()
        with (self.out / "cpu.npy").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "raw predictions"):
            self.check()
        (self.out / "cpu.npy").write_bytes(original)
        for bad in [
            np.zeros((2, 1, 21, 152), dtype=np.float16),
            np.full((2, 1, 21, 152), np.nan, dtype=np.float32),
            np.zeros((2, 1, 20, 152), dtype=np.float32),
        ]:
            np.save(self.out / "official-baseline.npy", bad)
            with self.assertRaisesRegex(ValueError, "finite FP32"):
                self.check()

    def test_cross_group_leak(self):
        path = self.out / "cpu.group.npy"
        raw = np.load(path)
        raw[0, 0, 0, 0] = 2e-5
        np.save(path, raw)
        with self.assertRaisesRegex(ValueError, "isolation"):
            self.check()


class StrictReplay(unittest.TestCase):
    def setUp(self):
        fixture = Evidence()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.out = fixture.out

    def bundle(self, cuda=False):
        import chronos_evidence as ev

        label = "wheel-cuda" if cuda else "cpu"
        if cuda:
            for path in self.out.glob("cpu*.npy"):
                path.rename(self.out / ("wheel-cuda" + path.name[3:]))
        for role in ("official", label):
            record = ev.identity(role, Path(__file__), {"runtime": "test"})
            if role == "wheel-cuda":
                record.update(hardware="L4", driver="test")
                before = {
                    "active_bytes": 5,
                    "cached_bytes": 1,
                    "peak_bytes": 10,
                    "kernel_launches": 1,
                    "system_allocations": 2,
                }
                ev.save(
                    self.out / "wheel-cuda.stats.json",
                    {
                        "run_id": record["run_id"],
                        "iterations": 10,
                        "before": before,
                        "after": dict(before, kernel_launches=51),
                    },
                )
            ev.finish(
                self.out, record, 10, 100_000_000, 300_000_000, 1000, forecast.WORKLOAD
            )
        forecast.assemble(self.out, [label], 10)
        forecast.check(self.out, True)

    def test_strict_cuda(self):
        self.bundle(True)
        path = self.out / "wheel-cuda.stats.json"
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        with self.assertRaisesRegex(ValueError, "stats"):
            forecast.check(self.out)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "stats"):
            forecast.check(self.out)

    def test_strict_cpu(self):
        self.bundle()
        path = self.out / "cpu.process.json"
        old = json.loads(path.read_bytes())
        for key, value in (
            ("role", "official"),
            ("elapsed_ns", 1),
            ("binary_sha256", ""),
            ("iterations", 1001),
            ("hardware", ""),
        ):
            path.write_text(json.dumps({**old, key: value}))
            with self.assertRaises(ValueError):
                forecast.check(self.out)
        path.write_bytes((self.out / "official.process.json").read_bytes())
        with self.assertRaises(ValueError):
            forecast.check(self.out)
        path.write_text(json.dumps(old))
        with (self.out / "cpu.npy").open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            forecast.check(self.out)

    def test_counters(self):
        import chronos_evidence as ev

        self.bundle(True)
        path = self.out / "wheel-cuda.stats.json"
        process = ev.parse(ev.read(self.out / "wheel-cuda.process.json"))
        baseline = ev.parse(ev.read(path))
        self.assertEqual(ev.counters(self.out, process)["launches_per_batch"], 5)
        for key, bad in (
            ("kernel_launches", 0),
            ("active_bytes", 11),
            ("peak_bytes", 8),
            ("system_allocations", True),
            ("cached_bytes", -1),
        ):
            data = copy.deepcopy(baseline)
            data["after"][key] = bad
            path.write_text(json.dumps(data))
            process["stats_sha256"] = ev.digest(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "counter"):
                ev.counters(self.out, process)

    def test_legacy_requires_opt_in_to_numeric_only(self):
        self.out.joinpath("report.json").write_text(
            json.dumps({"schema": 1, "workload": forecast.WORKLOAD})
        )
        with self.assertRaisesRegex(ValueError, "numerical replay only"):
            forecast.check(self.out, True)

    def test_bounds(self):
        path = self.out / "report.json"
        for data in ('{"schema":1,"schema":1}', " " * 1048577, '{"a":NaN}'):
            path.write_text(data)
            with self.assertRaises(ValueError):
                forecast.check(self.out)
        path.unlink()
        path.symlink_to(self.out / "cpu.npy")
        with self.assertRaises(ValueError):
            forecast.check(self.out)


if __name__ == "__main__":
    unittest.main()
