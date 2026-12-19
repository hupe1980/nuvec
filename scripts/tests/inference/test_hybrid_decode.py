"""Offline checks for the two-session Qwen replay."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import hybrid_decode as h

from scripts.tests import ROOT


def fixture():
    archive = ROOT / "site/static/benchmarks/0.16.0"
    quick = json.loads(next(archive.glob("087cd*.json")).read_bytes())
    env, settings = quick["environment"], quick["settings"]
    env["nuvec"].update(commit=h.TAG, version="0.17.0")
    settings["baseline"].update(commit=h.TAG, ref="v0.17.0")
    settings["regression_baseline"].update(commit=h.PREV, ref="v0.16.0")
    prompts = [[i] * n for i, n in enumerate(h.LENGTHS)]
    for row, sha in zip(
        next(m for m in quick["models"] if m["id"] == h.MODEL)["decode"], h.PROMPTS
    ):
        row["prompt_sha256"].update(nuvec=sha, mlx_lm=sha)
    record = {
        "schema": 2,
        "complete": True,
        "quick": quick,
        "sessions": [],
        "host": copy.deepcopy(env),
        "prompt_ids": {
            k: copy.deepcopy(prompts) for k in ("nuvec", "previous", "mlx_lm")
        },
        "collector_sha256": h.digest(Path(h.__file__)),
    }
    cohort = h.cohort_hash(record)
    builds = h.identities(quick)
    for orders in (h.ORDERS, reversed(h.ORDERS)):
        session = []
        for order in orders:
            trial = []
            for index in order:
                engine = tuple(builds)[index]
                samples = []
                for n in h.LENGTHS:
                    rate = 96 if engine == "nuvec" and n == 3841 else 100
                    samples.append(
                        {
                            "length": n,
                            "prompt_sha256": h.PROMPTS[h.LENGTHS.index(n)],
                            "decode": rate,
                            "decode_s": 127 / rate,
                            "ids": [42] * 128,
                        }
                    )
                trial.append(
                    {
                        "cohort_sha256": cohort,
                        "engine": engine,
                        "sha256": builds[engine],
                        "samples": samples,
                        "rss_bytes": 100,
                        "peak_bytes": 99,
                        "load_s": 1,
                        "swap_bytes": 0,
                    }
                )
            session.append(trial)
        record["sessions"].append(session)
    return record


class Hybrid(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(
                h,
                "PROMPTS",
                tuple(h.token_hash([i] * n) for i, n in enumerate(h.LENGTHS)),
            )
        )

    def test_decision(self):
        r = fixture()
        long = h.check(r)[3841]
        self.assertEqual(long["decision"], "repeated miss")
        self.assertEqual(long["attribution"], "profile")
        self.assertEqual(long["sessions"][0]["vs_previous"], 0.96)
        for session in r["sessions"]:
            for trial in session:
                for peer in trial:
                    if peer["engine"] == "mlx_lm":
                        peer["samples"][-1]["ids"][0] = 99
        long = h.check(r)[3841]
        self.assertEqual(long["first_difference"]["mlx_lm"], 0)
        self.assertEqual(long["attribution"], "teacher-forced replay")
        for session in r["sessions"]:
            for trial in session:
                for peer in trial:
                    if peer["engine"] == "nuvec":
                        peer["samples"][-1].update(decode=98, decode_s=127 / 98)
            expected = "inconclusive" if session is r["sessions"][0] else "pass"
            long = h.check(r)[3841]
            self.assertEqual(long["decision"], expected)
            self.assertEqual(long["attribution"], "skip")

    def test_schedule_and_quick_coverage(self):
        r = fixture()
        r["sessions"][1] = copy.deepcopy(r["sessions"][0])
        with self.assertRaisesRegex(ValueError, "trial order"):
            h.check(r)
        r = fixture()
        cell = r["quick"]["models"][0]["decode"][0]["tok_s"]
        cell["baseline"]["samples"] = [2 * max(cell["nuvec"]["samples"])] * 4
        cell["vs_baseline"] = 0.5
        with self.assertRaisesRegex(ValueError, "samples"):
            h.identities(r["quick"])
        for side in ("nuvec", "mlx_lm", "baseline"):
            cell[side]["samples"].extend(cell[side]["samples"][:2])
        self.assertIn("nuvec", h.identities(r["quick"]))
        cell["baseline"]["samples"].clear()
        with self.assertRaisesRegex(ValueError, "baseline"):
            h.identities(r["quick"])

    def test_reject(self):
        for mutate in [
            lambda r: r["quick"]["environment"]["nuvec"].update(dirty=True),
            lambda r: r["quick"]["settings"]["baseline"].update(commit=h.PREV),
            lambda r: r["sessions"][0][0][0]["samples"][0].update(
                prompt_sha256=h.PROMPTS[-1]
            ),
            lambda r: r["sessions"].pop(),
            lambda r: r.update(complete=False),
            lambda r: r.update(failure="failed"),
            lambda r: r["host"].update(sdk="changed"),
            lambda r: r["prompt_ids"]["previous"][1].__setitem__(1, 45),
            lambda r: r["sessions"][0][0][0].update(cohort_sha256="0" * 64),
            lambda r: r["sessions"][0][0][0].update(rss_bytes=0),
            lambda r: r["sessions"][0].pop(),
            lambda r: r["sessions"][0].__setitem__(1, r["sessions"][0][0]),
            lambda r: r["sessions"][0][0][0].update(sha256="0" * 64),
            lambda r: r["sessions"][0][0][0]["samples"][0]["ids"].pop(),
            lambda r: r["sessions"][0][0][0]["samples"][0]["ids"].__setitem__(0, 0),
        ]:
            r = fixture()
            mutate(r)
            with self.assertRaises(ValueError):
                h.check(r)

    def test_preflight(self):
        """hybrid-decode/SR-001 and hybrid-decode/SR-002, using an isolated cache."""
        import os

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, HF_HUB_CACHE=tmp),
        ):
            repo = Path(tmp) / ("models--" + h.MODEL.replace("/", "--"))
            (repo / "refs").mkdir(parents=True)
            (repo / "refs/main").write_text("different")
            pinned = repo / "snapshots" / h.SNAPSHOT
            pinned.mkdir(parents=True)
            files = {}
            for name in h.FILES:
                path = pinned / name
                path.write_text(name)
                files[name] = h.digest(path)
            record = fixture()["quick"]
            candidate, previous = Path(tmp) / "tag", Path(tmp) / "previous"
            candidate.write_text("tag")
            previous.write_text("control")
            record["environment"]["nuvec"]["binary_sha256"] = h.digest(candidate)
            record["environment"]["driver_sha256"] = h.digest(
                Path(h.__file__).with_name("bench_parity.py")
            )
            record["settings"]["regression_baseline"]["binary_sha256"] = h.digest(
                previous
            )
            with patch.object(h, "FILES", files):
                self.assertEqual(
                    h.preflight(record, candidate, previous)["snapshot"], h.SNAPSHOT
                )
                (pinned / "config.json").write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed checkpoint"):
                    h.preflight(record, candidate, previous)
                candidate.write_text("changed")
                with self.assertRaisesRegex(ValueError, "unexpected worker"):
                    h.preflight(record, candidate, previous)

    def test_battery_scope(self):
        r = fixture()
        r["quick"]["environment"]["power"]["source"] = "battery"
        with self.assertRaisesRegex(ValueError, "power"):
            h.check(r)
        r["host"]["power"]["source"] = "battery"
        for session in r["sessions"]:
            for order in session:
                for peer in order:
                    peer["cohort_sha256"] = h.cohort_hash(r)
        result = h.check(r)[3841]
        self.assertEqual(result["scope"], "battery diagnostic")
        self.assertEqual(result["attribution"], "skip")
        with (
            patch.object(h.parity, "sh", return_value="AC Power"),
            self.assertRaisesRegex(ValueError, "power changed"),
        ):
            h.check_power("battery")

    def test_collection(self):
        r = fixture()
        peers = {peer["engine"]: peer for peer in r["sessions"][0][0]}
        stage = r["host"], r["prompt_ids"], dict.fromkeys(peers)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(h, "stage", return_value=stage),
            patch.object(h, "pinned_snapshot"),
            patch.object(
                h,
                "measure",
                side_effect=lambda engine, *_: copy.deepcopy(peers[engine]),
            ) as run,
            patch("sys.stderr"),
        ):
            out = Path(tmp) / "trial.json"
            result = h.collect(r["quick"], out)
            self.assertEqual(run.call_count, 36)
            self.assertEqual(h.check(json.loads(out.read_bytes())), result)
            with self.assertRaisesRegex(ValueError, "new output"):
                h.collect(r["quick"], out)
            run.side_effect = [peers["nuvec"], ValueError("early exit")]
            partial = out.with_name("partial.json")
            with self.assertRaisesRegex(ValueError, "early exit"):
                h.collect(r["quick"], partial)
            saved = json.loads(partial.read_bytes())
            self.assertEqual(len(saved["sessions"][0][0]), 1)
            self.assertEqual(saved["failure"], "early exit")
            with self.assertRaises(ValueError):
                h.check(saved)

    def test_measure(self):
        path = Path(h.__file__)
        sha = h.digest(path)
        rows = [
            {
                "repeats": r,
                "prompt_tokens": n,
                "ids": [5] * 128,
                "tokens": 128,
                "decode": 100,
                "decode_s": 1.27,
                "peak_bytes": n,
            }
            for r, n in zip((1, 40, 160), h.LENGTHS)
        ]
        with (
            patch.object(
                h.parity.Runner,
                "child",
                side_effect=[([{"model_ready_s": 0.1}], 200, None), (rows, 250, None)],
            ) as child,
            patch.object(
                h.parity,
                "sh",
                side_effect=["used = 2.5M", *(["AC Power", "lowpowermode 0"] * 2)],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "worker changed"):
                h.measure("nuvec", ([path], [path]), "0" * 64, sha)
            child.assert_not_called()
            observed = h.measure("nuvec", ([path], [path]), sha, sha)
            self.assertEqual(observed["peak_bytes"], 3841)
            self.assertEqual(observed["rss_bytes"], 250)
            self.assertEqual(observed["swap_bytes"], 2621440)

    def test_build_cache(self):
        quick = fixture()["quick"]
        env = quick["environment"]
        env["probe_sha256"] = h.digest(
            h.parity.ROOT / "crates/nuvec-lm/examples/bench_prompt_ids.rs"
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(h.parity, "WORK", Path(tmp).resolve()),
            patch.object(h.parity, "sh", return_value="sdk"),
            patch(
                "release_evidence.release_commit",
                side_effect=lambda tag: h.TAG if tag == "v0.17.0" else h.PREV,
            ),
        ):
            for sha in (h.TAG, h.PREV):
                root = h.parity.WORK / "builds" / sha
                path = root / "release/examples/bench"
                path.parent.mkdir(parents=True)
                probe = path.with_name("bench_prompt_ids")
                path.write_text(sha)
                probe.write_text("tokenizer")
                meta = {
                    "inputs": {
                        "commit": sha,
                        "flags": env["build_flags"],
                        "rust": env["rust"],
                        "probe": env["probe_sha256"],
                        "sdk": "sdk",
                    },
                    "bench": h.digest(path),
                    "probe": h.digest(probe),
                }
                file = root / "measurement-build.json"
                file.write_text(json.dumps(meta))
            self.assertEqual(h.tagged_workers(quick)["previous"], path)
            probe.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed executable"):
                h.tagged_workers(quick)
            meta["inputs"]["commit"] = h.TAG
            file.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "build inputs"):
                h.tagged_workers(quick)
