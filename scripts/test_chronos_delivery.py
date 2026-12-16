"""Delivery validation must run before importing or calling the device runtime."""

import unittest
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import chronos_forecast as cf
import numpy as np
from chronos2 import inputs
from chronos_patch import prepare


class Delivery(unittest.TestCase):
    def setUp(self):
        self.b = cf.example_batch()

    def test_calendar(self):
        b = self.b
        for changes in (
            {"weather_issued": b.release + timedelta(seconds=1)},
            {"release": b.release.replace(tzinfo=None)},
            {"delivery_start": b.release},
            {"history_starts": b.history_starts[::-1]},
            {"future_starts": b.future_starts[1:]},
            {"ids": ("x", "x")},
            {"target": b.target.T},
        ):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                cf.forecast(None, replace(b, **changes))

    def test_masks_and_scale(self):
        for field in ("target", "past_temperature", "future_temperature"):
            for value in (np.nan, np.inf, 1.0, 0.1):
                if field == "future_temperature" and np.isfinite(value):
                    continue
                a = getattr(self.b, field).copy()
                a[1, : 16 if np.isnan(value) else None] = value
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaisesRegex(ValueError, field),
                ):
                    cf.forecast(None, replace(self.b, **{field: a}))
        for levels in ((), (0.05, 0.05), (0.111,), (0.5,) * 22):
            with self.assertRaisesRegex(ValueError, "levels"):
                cf.forecast(None, self.b, levels=levels)

    def test_order(self):
        raw = np.arange(6384, dtype="f").reshape(2, 1, 21, 152)
        with patch.object(cf, "_predict", return_value=raw):
            result = cf.forecast(None, self.b, levels=(0.95, 0.5, 0.05))
        np.testing.assert_array_equal(result.delivery, raw[:, 0, [19, 10, 1], 56:])
        self.assertEqual(result.delivery_starts[0], self.b.delivery_start)
        self.assertEqual(result.ids, self.b.ids)
        self.assertEqual(result.levels, (0.95, 0.5, 0.05))

    def test_reversed_groups(self):
        b = self.b
        rev = replace(
            b,
            ids=b.ids[::-1],
            target=b.target[::-1],
            past_temperature=b.past_temperature[::-1],
            future_temperature=b.future_temperature[::-1],
        )
        with patch.object(
            cf, "_predict", return_value=np.zeros((2, 1, 21, 152), dtype="f")
        ) as predict:
            cf.forecast(None, b)
            result = cf.forecast(None, rev)
        self.assertEqual(result.ids, rev.ids)
        original, swapped = [call.args[1] for call in predict.call_args_list]
        np.testing.assert_array_equal(
            original[0].reshape(2, 104, 48)[::-1], swapped[0].reshape(2, 104, 48)
        )
        for a, b in zip(original[1:], swapped[1:], strict=True):
            np.testing.assert_array_equal(a[::-1], b)


class Normalization(unittest.TestCase):
    def test_constant_weather(self):
        tasks = inputs("baseline")
        tasks[0]["past_covariates"]["temperature"] = np.ones(672, dtype="f")
        with self.assertRaisesRegex(ValueError, "past_temperature"):
            prepare(tasks)
