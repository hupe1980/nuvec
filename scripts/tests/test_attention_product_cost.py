"""Portable replay of the three product pairs and their precision controls."""

import copy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import attention_product_cost as product

PATH = product.EXPERIMENTS / "attention-product-cost-m4-pro.json"


class ProductCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json

        cls.report = json.loads(PATH.read_bytes())

    def test_published_pairs(self):
        self.assertEqual(
            product.digest(PATH), "b25a54a276e47e22199d3c549278971b5f276305adcd8feb865d14d12f704ce9"
        )
        summary = product.check(self.report)
        self.assertFalse(summary["combined_meets_gate"])
        self.assertTrue(all(not cell["meets_followup_gate"] for cell in summary["products"].values()))
        self.assertLess(summary["combined_product_projection"] + summary["historical_cast_upper_bound"], 0.03)
        self.assertGreater(product.reference("score", 0, 0, 0), 65504)
        self.assertNotEqual(product.reference("dk", 63, 1023, 63), 0)

    def test_corrupted_observations(self):
        changes = [
            (["raw", "trials", 4, "round"], 4),
            (["raw", "trials", 0, "us"], float("nan")),
            (["raw", "trials", 1, "us"], -1),
            (["raw", "checks", "dk", "equal_elements"], 8),
            (["raw", "checks", "dq", "probes", 0, "values"], [0, 0]),
            (["raw", "checks", "score", "probes", 7, "at"], [0, 0, 0]),
            (["sources", "products.metal"], "0" * 64),
            (["worker_sha256"], "missing"),
            (["summary", "combined_meets_gate"], True),
        ]
        for keys, value in changes:
            with self.subTest(keys=keys):
                report = copy.deepcopy(self.report)
                obj = report
                for field in keys[:-1]:
                    obj = obj[field]
                obj[keys[-1]] = value
                with self.assertRaises((ValueError, KeyError)):
                    product.check(report)
        truncated = copy.deepcopy(self.report)
        truncated["raw"]["trials"].pop()
        with self.assertRaises(ValueError):
            product.check(truncated)

    def test_bounded_report(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "oversize.json"
            path.write_bytes(b" " * 131073)
            cmd = subprocess.run(
                [sys.executable, "-S", product.__file__, "check", path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(cmd.returncode, 0)
            self.assertIn("128 KiB", cmd.stderr)


if __name__ == "__main__":
    unittest.main()
