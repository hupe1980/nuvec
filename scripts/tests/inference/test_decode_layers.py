"""Offline regression controls for the frozen gpt-oss hidden-state comparison."""

import base64
import copy
import json
import unittest

from trace_decode_layers import EXPERIMENTS, evaluate, round_bf16, verify


class LayerTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads((EXPERIMENTS / "gpt-oss-layer-trace-m4-pro.json").read_bytes())

    def test_published_trace_and_independent_head(self):
        verify(self.record)
        summary = self.record["summary"]
        self.assertEqual(len(summary["blocks"]), 24)
        self.assertEqual(summary["first_unequal_block"], 0)
        self.assertEqual(summary["blocks"][0]["unequal"], 1094)
        for engine in ("nuvec", "mlx_lm"):
            observed = dict(self.record["observations"][engine]["logits"])
            self.assertEqual(
                summary["binary64_rounded_to_bf16"][engine],
                [observed[token] for token in self.record["candidate_ids"]],
            )
            self.assertGreater(summary["binary64_margin_second_minus_first"][engine], 0)

    def test_rejects_mismatched_or_incomplete_capture(self):
        # 134-decode-layer-trace/SR-001
        def nonfinite(capture):
            data = bytearray(base64.b64decode(capture["observations"]["mlx_lm"]["head"]))
            data[:2] = b"\x80\x7f"
            capture["observations"]["mlx_lm"]["head"] = base64.b64encode(data).decode("ascii")

        mutations = (
            lambda r: r.update(shared_input_sha256="0" * 64),
            lambda r: r["mlx_token_ids"].pop(),
            lambda r: r["observations"]["nuvec"].update(blocks="AAAA"),
            lambda r: r["observations"]["mlx_lm"].update(logits=r["observations"]["nuvec"]["logits"]),
            lambda r: r.update(dimensions=[2**40, 2880]),
            lambda r: r["affine_rows"].reverse(),
            lambda r: r["summary"].update(first_unequal_block=23),
            nonfinite,
        )
        for mutate in mutations:
            with self.subTest(line=mutate.__code__.co_firstlineno):
                changed = copy.deepcopy(self.record)
                mutate(changed)
                with self.assertRaises(ValueError):
                    verify(changed)

    def test_zero_and_round_to_even(self):
        self.assertEqual(round_bf16(0), 0)
        self.assertEqual(round_bf16(16.0625), 16.0)
        self.assertEqual(round_bf16(16.1875), 16.25)
        record = copy.deepcopy(self.record)
        record["observations"]["nuvec"]["blocks"] = record["observations"]["mlx_lm"]["blocks"]
        self.assertIsNone(evaluate(record)["first_unequal_block"])
