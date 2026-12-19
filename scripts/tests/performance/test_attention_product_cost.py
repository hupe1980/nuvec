"""Portable replay of the three product pairs and their precision controls."""

import copy
import unittest

import attention_product_cost as product

from scripts.tests.reports import changed, check_oversize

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
                report = changed(self.report, keys, value)
                with self.assertRaises((ValueError, KeyError)):
                    product.check(report)
        truncated = copy.deepcopy(self.report)
        truncated["raw"]["trials"].pop()
        with self.assertRaises(ValueError):
            product.check(truncated)

    def test_bounded_report(self):
        result = check_oversize(product.__file__, 128 * 1024, "-S")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("128 KiB", result.stderr)
