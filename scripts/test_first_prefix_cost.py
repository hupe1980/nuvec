"""Portable controls for the frozen first-prefix probe."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import first_prefix_cost as cost


class PrefixCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = cost.PARENT.parent / "qwen30b-first-prefix-cost-m4-pro.json"
        cls.raw = path.read_bytes()
        cls.original = json.loads(cls.raw)

    def test_published_campaign(self):
        self.assertEqual(
            hashlib.sha256(self.raw).hexdigest(),
            "e988cb98c4d6b29c6ff07d18b03e749591fb9632eafbf8b38eb4d998feda81a2",
        )
        cost.verify(self.original)
        tokens = [
            r[state]["token"] for trial in self.original["rounds"] for r in trial for state in cost.STATES
        ]
        self.assertEqual(tokens, [311] * 48)

    def test_rejects_mixed_or_invalid_evidence(self):
        def set_value(path, value):
            data = copy.deepcopy(self.original)
            parent = data
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
            return data

        # Round 0 starts with the baseline and candidate clock workers, then the detail peers.
        row = ["rounds", 0, 2, "fresh"]
        for path, value in [
            (["workload", "first_token_prompt_ids"], [1] * 16),
            (["builds", "candidate", "metallib_sha256"], "0" * 64),
            (["builds", "baseline", "native_sha256"], "0" * 64),
            (["driver_sha256"], "0" * 64),
            (["resource_columns"], []),
            (["rounds", 0, 0, "engine"], "candidate"),
            (row + ["token"], 312),
            (row + ["wall_ns"], True),
            (row + ["gpu_intervals_ns"], []),
            (row + ["before", 3], 8),
            (row + ["before", 0], 2**63),
            (row + ["call_counts", 3], 0),
            (["rounds", 0, 0, "fresh", "call_ns", 1], 500),
            (["summary", "detail", "fresh", "wall_ns", "candidate_median"], -1),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                cost.verify(set_value(path, value))

    def test_overlapping_gpu_intervals_are_counted_once(self):
        r = copy.deepcopy(self.original["rounds"][0][2]["fresh"])
        r.update(gpu_intervals_ns=[[0, 10], [4, 8], [8, 14], [18, 19]])
        r["call_counts"][3] = 4
        m = cost.metrics(r, True)
        self.assertEqual((m["gpu_active_ns"], m["gpu_span_ns"]), (15, 19))

    def test_cli_rejects_oversize_file_before_decode(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "oversize.json"
            with path.open("wb") as stream:
                stream.truncate(2 * 1024**2 + 1)
            p = subprocess.run(
                [sys.executable, cost.__file__, "check", path], capture_output=True, text=True, check=False
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("oversize diagnostic record", p.stderr)


if __name__ == "__main__":
    unittest.main()
