"""Offline regression controls for the focused decode confirmation."""

import copy
import itertools
import json
import unittest
from pathlib import Path

from confirm_decode import ENGINES, HOST_FIELDS, PROTOCOL, evaluate, token_hash
from release_evidence import digest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    ROOT
    / "site/static/benchmarks/0.16.0/087cd59fb9634ed7bda8563f8c90b57b3de9f46350061c0461a0f4d59abe70c1.json"
)
PUBLISHED = ROOT / "site/static/experiments/gpt-oss-decode-m4-pro.json"


def example():
    test_ids = [25, 82]
    hashed = token_hash(test_ids)
    env = dict.fromkeys(HOST_FIELDS, "test")
    env.update(
        nuvec={"dirty": False, "version": "0.16.0", "commit": "f" * 40, "binary_sha256": "a" * 64},
        driver_sha256="b" * 64,
        probe_sha256="d" * 64,
        build_flags={},
    )
    cell = {
        "repeats": 1,
        "prompt_tokens": {"nuvec": 2, "mlx_lm": 2},
        "prompt_sha256": {"nuvec": hashed, "mlx_lm": hashed},
    }
    quick = {
        "environment": env,
        "models": [{"id": "test/model", "snapshot": "9" * 40, "status": "ok", "decode": [cell]}],
        "settings": {
            "tier": "quick",
            "decode_eos": "ignored",
            "baseline": {"ref": "v0.16.0", "commit": "f" * 40},
            "max_tokens": 2,
            "runs_per_pass": 2,
            "legacy_repeats": [1],
            "gates": {"gate": 0.98},
        },
    }
    builds = {
        "tag": {"commit": "f" * 40, "binary_sha256": "a" * 64, "archive_binary_sha256": "a" * 64},
        "working": {"commit": "f" * 40, "source_sha256": "f" * 64, "binary_sha256": "c" * 64},
    }
    data = {
        "protocol": PROTOCOL,
        "model": "test/model",
        "snapshot": "9" * 40,
        "repeats": 1,
        "prefix": [{"repeats": 1, "prompt_tokens": 2, "sha256": hashed}],
        "environment": env,
        "build_flags": {},
        "driver_sha256": "b" * 64,
        "probe_sha256": "d" * 64,
        "confirmation_sha256": "e" * 64,
        "builds": builds,
        "prompt_ids": {e: [list(test_ids)] for e in ENGINES},
        "trials": [],
        "continuations": {"tag": [4, 5], "working": [4, 5], "mlx_lm": [4, 6]},
    }
    for i, order in enumerate(itertools.permutations(ENGINES), 1):
        trial = []
        for e in order:
            rate = 90 if e == "tag" else 100
            row = {"repeats": 1, "prompt_tokens": 2, "tokens": 2, "decode_s": 1 / rate, "decode": rate}
            trial.append(
                {
                    "engine": e,
                    "triplet": i,
                    "worker_sha256": env["driver_sha256"] if e == "mlx_lm" else builds[e]["binary_sha256"],
                    "samples": [row.copy(), row.copy()],
                }
            )
        data["trials"].append(trial)
    return quick, data


class ConfirmDecodeTests(unittest.TestCase):
    def test_balanced_reproduction_and_first_divergence(self):
        quick, data = example()
        summary = evaluate(quick, data)
        self.assertTrue(summary["vs_mlx_lm"]["tag"]["reproduced_miss"])
        self.assertFalse(summary["vs_mlx_lm"]["working"]["reproduced_miss"])
        self.assertEqual(summary["vs_mlx_lm"]["tag"]["first_divergence_from_mlx"], 1)
        self.assertIsNone(summary["working_tag_first_divergence"])
        for trial in data["trials"][:2]:
            for t in trial:
                if t["engine"] == "tag":
                    for r in t["samples"]:
                        r.update(decode=100, decode_s=0.01)
        mixed = evaluate(quick, data)["vs_mlx_lm"]["tag"]
        self.assertLess(mixed["median_ratio"], 0.98)
        self.assertFalse(mixed["reproduced_miss"])

    def test_unmatched_work_never_produces_a_verdict(self):
        # 130-confirm-decode/SR-001
        quick, template = example()
        for change in (
            lambda d: d["prompt_ids"]["tag"][0].reverse(),
            lambda d: d["builds"]["working"].update(commit="a" * 40),
            lambda d: d["trials"].pop(),
            lambda d: d["trials"].__setitem__(2, copy.deepcopy(d["trials"][1])),
            lambda d: d["trials"][1].__setitem__(0, copy.deepcopy(d["trials"][1][1])),
            lambda d: d["trials"][1][0].update(worker_sha256="0" * 64),
            lambda d: d["trials"][1][0]["samples"][0].update(tokens=1),
            lambda d: d["trials"][1][0]["samples"][0].update(decode_s=float("nan")),
            lambda d: d["trials"][1][0]["samples"][0].update(decode_s=2),
            lambda d: d["continuations"]["tag"].pop(),
        ):
            data = copy.deepcopy(template)
            change(data)
            with self.assertRaises(ValueError):
                evaluate(quick, data)

    def test_published_results(self):
        quick = json.loads(ARCHIVE.read_bytes())
        for record in (PUBLISHED, PUBLISHED.with_name("gpt-oss-integrated-decode-m4-pro.json")):
            with self.subTest(record=record.name):
                data = json.loads(record.read_bytes())
                self.assertEqual(data["quick_sha256"], digest(ARCHIVE))
                self.assertEqual(evaluate(quick, data), data["summary"])

    def test_published_shared_prefix_scores(self):
        data = json.loads(PUBLISHED.read_bytes())
        trace = json.loads(PUBLISHED.with_name("gpt-oss-greedy-prefix-m4-pro.json").read_bytes())
        self.assertEqual(trace["confirmation_sha256"], digest(PUBLISHED))
        self.assertEqual(trace["release_commit"], data["builds"]["tag"]["commit"])
        self.assertEqual(trace["snapshot"], data["snapshot"])
        self.assertEqual(trace["prompt_sha256"], token_hash(data["prompt_ids"]["tag"][-1]))
        verdict = trace["verdict"]
        step = verdict["step"]
        self.assertEqual(step, data["summary"]["vs_mlx_lm"]["tag"]["first_divergence_from_mlx"])
        self.assertEqual(verdict["status"], "diverged")
        self.assertEqual(verdict["matched_tokens"], step)
        self.assertEqual(verdict["prompt_tokens"], trace["prompt_tokens"])
        for side, engine, result, margin in (
            ("nuvec", "tag", "observed", "nuvec_margin"),
            ("mlx_reference", "mlx_lm", "expected", "mlx_margin"),
        ):
            self.assertEqual(trace["shared_generated_prefix_ids"], data["continuations"][engine][:step])
            score = trace[side]
            self.assertEqual(score["step"], step)
            self.assertEqual(verdict[result], data["continuations"][engine][step])
            for kind in ("logprobs", "logits"):
                self.assertEqual(score[kind + "_dtype"].split(".")[-1], "bfloat16")
                winner, second = score[kind]
                self.assertEqual(winner[0], verdict[result])
                self.assertEqual({winner[0], second[0]}, {verdict["expected"], verdict["observed"]})
                self.assertEqual(winner[1] - second[1], verdict[margin])


if __name__ == "__main__":
    unittest.main()
