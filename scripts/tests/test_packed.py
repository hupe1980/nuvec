"""Offline checks for the packed product benchmark."""

import contextlib
import hashlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from benchmarks.packed import (
    block_inputs,
    fixture,
    load_one_minute,
    main,
    measure,
    native_digest,
    parse_args,
    row_counts,
    select_metal,
    select_mlx,
    validate,
)


class PackedCost(unittest.TestCase):
    def test_row_selection(self):
        self.assertEqual(parse_args(["cpu"])[1].rows, (1, 16))
        self.assertEqual(
            parse_args(["cpu", "--short-batches"])[1].rows, row_counts(True)
        )
        _, args = parse_args(["cpu", "--rows", "32", "9", "1", "--block"])
        self.assertEqual(tuple(args.rows), (32, 9, 1))
        self.assertTrue(args.block)

    def test_missing_engine(self):
        for backend, module, message in (
            ("cpu", "nuvec", "install a Nuvec wheel"),
            ("mlx-cpu", "mlx.core", "install MLX"),
        ):
            with (
                self.subTest(backend=backend),
                patch.dict("sys.modules", {module: None}),
                patch("sys.argv", ["packed.py", backend, "--rows", "1"]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(message, stderr.getvalue())

    def test_invalid_rows(self):
        for values in ("", "0", "33", "-1", "1.5", "2 2", "1 --short-batches"):
            with self.subTest(values=values), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_args(["cpu", "--rows", *values.split()])
                self.assertEqual(error.exception.code, 2)

    def test_cpu_scope(self):
        mx = SimpleNamespace(cpu=object(), stream=lambda device: device)
        self.assertIs(select_mlx(mx, "mlx-cpu"), mx.cpu)
        with self.assertRaises(ValueError):
            select_mlx(mx, "cpu")

    def test_block(self):
        x, weights, _, expected = fixture(4, 64, 5)
        residual, result = block_inputs(x, expected)
        self.assertTrue(residual.flags.c_contiguous)
        self.assertFalse(np.shares_memory(x, residual))
        np.testing.assert_array_equal(result, np.maximum(x @ weights + x[:, :5], 0))
        self.assertTrue(np.any(result == 0) and np.any(result > 0))

    def test_load(self):
        with patch("os.getloadavg", create=True, return_value=(2, 3, 4)):
            self.assertEqual(load_one_minute(), 2)
        with patch("os.getloadavg", create=True, side_effect=OSError):
            self.assertIsNone(load_one_minute())

    def test_identity(self):
        path = Path(__file__)
        self.assertEqual(
            native_digest(path), hashlib.sha256(path.read_bytes()).hexdigest()
        )

    def test_no_metal_reference(self):
        for metal in (None, SimpleNamespace(is_available=lambda: False)):
            with self.assertRaisesRegex(RuntimeError, "Metal"):
                select_metal(SimpleNamespace(metal=metal))

    def test_wrong_dtype(self):
        with self.assertRaises(ValueError):
            validate(np.array([1], dtype="f8"), np.array([1], dtype="f4"))

    def test_sweep(self):
        self.assertEqual(row_counts(False), (1, 16))
        self.assertEqual(row_counts(True), (*range(1, 9), 16, 17, 32))

    def test_summary(self):
        # Both routes receive 1..40 in warm pairs. The five startup pairs cost 99.
        ticks = iter(
            t for ns in [99] * 5 + list(range(1, 41)) for _ in range(2) for t in (0, ns)
        )
        record = measure(lambda _: 2, lambda y: y, 2, clock=ticks.__next__)
        for route in record.values():
            self.assertEqual(route["first_ns"], 99)
            self.assertEqual(route["warm_ns"], list(range(1, 41)))
            self.assertEqual(route["q1_ns"], 10.75)
            self.assertEqual(route["median_ns"], 20.5)
            self.assertEqual(route["q3_ns"], 30.25)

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
