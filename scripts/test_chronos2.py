"""Offline forecast evidence tests. No weights or inference dependencies."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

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
        with (self.out / "cpu.npy").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "raw predictions"):
            self.check()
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


if __name__ == "__main__":
    unittest.main()
