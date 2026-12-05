"""Regression cases for the evidence used to accept a dense-product optimization."""
import itertools
import unittest

from gemm_trial import DTYPES, ENGINES, TRIAL_SHAPES, evaluate, parse


def samples(us):
    return [f"{shape}\t{dtype}\t{us}\t{us}\t{us + 1}\t{us + 2}"
            for shape in TRIAL_SHAPES for dtype in DTYPES]


class TrialTests(unittest.TestCase):
    def test_cells_and_bursts_are_required(self):
        rows = samples(100)
        for malformed in (rows[:-1], [*rows, rows[0]], [rows[0].replace("100", "nan"), *rows[1:]],
                          [rows[0].rsplit("\t", 1)[0], *rows[1:]]):
            with self.subTest(malformed=malformed[0]), self.assertRaises(ValueError):
                parse("\n".join(malformed))

    def test_pairs_within_blocks_and_checks_every_dtype(self):
        blocks = []
        for i, order in enumerate(itertools.permutations(ENGINES)):
            us = 100 * (1 + i)
            readings = {e: parse("\n".join(samples(us if e != "candidate" else us * .9))) for e in ENGINES}
            blocks.append({"order": order, "observations": readings})
        cells = evaluate(blocks)
        self.assertTrue(all(c["pass"] for c in cells.values()))
        self.assertAlmostEqual(cells["skinny14/float16"]["candidate_time_over"]["release"]["median"], .9)
        for block in blocks:
            block["observations"]["candidate"]["skinny14/bfloat16"]["timed_us"] = [9999] * 3
        self.assertFalse(evaluate(blocks)["skinny14/bfloat16"]["pass"])
        with self.assertRaises(ValueError):
            evaluate([blocks[0]] * 6)
        del blocks[1]["observations"]["mlx"]
        with self.assertRaises(ValueError):
            evaluate(blocks)


if __name__ == "__main__":
    unittest.main()
