"""Offline checks for the packed product benchmark."""

import unittest

import numpy as np
from benchmarks.packed import fixture, measure, validate


class PackedCost(unittest.TestCase):
    def test_reference(self):
        x, weights, codes, expected = fixture(3, 64, 5)
        shifts = np.arange(8, dtype=np.uint32) * 4
        unpacked = ((codes[:, :, None] >> shifts) & 15).reshape(5, 64)
        np.testing.assert_array_equal(weights, (unpacked.T.astype(float) - 8) / 8)
        np.testing.assert_array_equal(x @ weights, expected)

    def test_wrong_output(self):
        for result in [np.array([np.nan]), np.array([3]), np.array([[2]])]:
            with self.assertRaises(ValueError):
                validate(result, np.array([2]))

    def test_bad_samples(self):
        calls = []

        def run(route):
            calls.append(route)
            return np.array([2])

        with self.assertRaises(ValueError):
            measure(run, lambda y: y, np.array([2]), clock=lambda: 0)
        record = measure(
            run, lambda y: y, np.array([2]), clock=iter(range(1000)).__next__
        )
        self.assertEqual(calls[-4:], ["packed", "dense", "dense", "packed"])
        for route in ["packed", "dense"]:
            self.assertEqual(record[route]["warm_ns"], [1] * 40)
