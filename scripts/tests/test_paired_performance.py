"""Offline diagnostic controls. Never start a model or change release evidence."""

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_parity as bench
from bench_parity import PAIR_ORDER
from validate_parity import check_paired_source, paired_verdict


def fixture():
    hashes = {"A": "a" * 64, "B": "b" * 64}
    return {
        "schema": "nuvec-qwen-decode-replay-v1",
        "floor": 0.98,
        "prompt": "f" * 64,
        "model": bench.PAIR_MODEL,
        "revision": "c" * 40,
        "precision": "4bit",
        "phase": "warm",
        "probe_binary_sha256": "e" * 64,
        "driver": "d" * 64,
        "nuvec": {"binary_sha256": hashes["B"]},
        "artifacts": hashes,
        "prompt_tokens": 3841,
        "source": "d" * 64,
        "original": {"gate_pass": False, "ratio": 0.8},
        "sessions": [
            [
                {
                    "order": order,
                    "before": "ac",
                    "after": "ac",
                    "samples": [
                        {
                            "engine": key,
                            "artifact": hashes[key],
                            "prompt": "f" * 64,
                            "repeats": 160,
                            "prompt_tokens": 3841,
                            "tokens": 128,
                            "decode": 100.0,
                            "decode_s": 1.27,
                            "rss_bytes": 1000,
                            "peak_bytes": 100,
                        }
                        for key in order
                    ],
                }
                for order in PAIR_ORDER
            ]
            for _ in range(2)
        ],
    }


class PairedTests(unittest.TestCase):
    def test_power_names(self):
        for mode, expected in [
            ("powermode 0", "ac"),
            ("lowpowermode 0", "ac"),
            ("powermode 1", "unknown"),
            ("", "unknown"),
        ]:
            with patch.object(bench, "sh", side_effect=["AC Power", mode]):
                self.assertEqual(bench.paired_power(), expected)

    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.store = Path(cache.name) / "replay"
        self.enterContext(patch.object(bench, "REPLAY_HOME", self.store))

    def test_legacy_record_stops_before_execution(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / "source.json"
            source.write_text(json.dumps({"environment": {"probe_sha256": "a" * 64}}))
            with (
                patch.object(bench, "prompt_hashes") as probe,
                patch.object(bench.Runner, "child") as worker,
            ):
                with self.assertRaisesRegex(ValueError, "probe_binary_sha256"):
                    bench.paired_decode(source, root / "out")
                probe.assert_not_called()
                worker.assert_not_called()
            self.assertFalse((root / "out").exists())

    def test_archive_failure_and_collision(self):
        with tempfile.TemporaryDirectory() as work:
            session = Path(work)
            for name in ("bench", "bench_prompt_ids"):
                (session / name).write_text(name)
                (session / name).chmod(0o700)
            base = {
                "environment": {
                    "nuvec": {"binary_sha256": bench.digest(session / "bench")},
                    "probe_sha256": "a" * 64,
                    "probe_binary_sha256": bench.digest(session / "bench_prompt_ids"),
                },
                "models": [
                    {
                        "id": bench.PAIR_MODEL,
                        "snapshot": "c" * 40,
                        "decode": [
                            {
                                "repeats": 160,
                                "tok_s": {"gate_pass": False},
                                "prompt_tokens": {"nuvec": 3841, "mlx_lm": 3841},
                                "prompt_sha256": {
                                    "nuvec": "f" * 64,
                                    "mlx_lm": "f" * 64,
                                },
                            }
                        ],
                    }
                ],
            }
            with (
                patch.object(bench.shutil, "copy2", side_effect=OSError("disk full")),
                self.assertRaises(OSError),
            ):
                bench.save_replay(base, session)
            self.assertEqual(list(self.store.iterdir()), [])
            directory = bench.save_replay(base, session)
            self.assertEqual(bench.save_replay(base, session), directory)
            self.assertEqual(directory.stat().st_mode & 0o077, 0)
            raw = (directory / "record.json").read_bytes()
            probe = directory / "bench_prompt_ids"
            probe.unlink()
            probe.symlink_to(session / "bench_prompt_ids")
            with self.assertRaises(ValueError):
                bench.replay_files(raw)
            probe.unlink()
            probe.write_text("changed")
            with self.assertRaises(ValueError):
                bench.save_replay(base, session)
            self.assertEqual(probe.read_text(), "changed")
            base["models"] = []
            self.assertIsNone(bench.save_replay(base, session))

    def test_collection(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            a, b = root / "mlx", root / "bench"
            a.write_bytes(b"mlx")
            b.write_bytes(b"nuvec")
            probe = root / "bench_prompt_ids"
            probe.write_bytes(b"compiled probe")
            for path in (b, probe):
                path.chmod(0o700)
            env = dict.fromkeys(
                (
                    "machine",
                    "chip",
                    "cpu_cores",
                    "gpu_cores",
                    "memory_bytes",
                    "macos",
                    "sdk",
                    "power",
                    "python",
                    "rust",
                    "mlx",
                    "mlx_lm",
                ),
                "test",
            )
            env["nuvec"] = {}
            cell = {
                "repeats": 160,
                "prompt_tokens": {"nuvec": 3841, "mlx_lm": 3841},
                "tok_s": {"gate_pass": False},
                "prompt_sha256": {"nuvec": "f" * 64, "mlx_lm": "f" * 64},
            }
            model = {"id": bench.PAIR_MODEL, "snapshot": "c" * 40, "decode": [cell]}
            src = root / "source.json"
            with (
                patch(
                    "sys.argv",
                    [
                        "bench_parity.py",
                        "--no-baseline",
                        "--sections",
                        "decode",
                        "--out",
                        str(src),
                        bench.PAIR_MODEL,
                    ],
                ),
                patch.object(bench, "WORK", root / "target"),
                patch.object(bench, "build", return_value=(b, "")),
                patch.object(bench, "commit", return_value="c" * 40),
                patch.object(bench, "source_identity", return_value="d" * 64),
                patch.object(bench, "environment", return_value=env),
                patch.object(bench, "build_flags", return_value={}),
                patch.object(bench, "snapshot", return_value=root),
                patch.object(bench, "run_model", return_value=model),
                patch.object(bench, "suspects", return_value=[]),
                patch.object(bench, "summary", return_value={}),
                patch.object(bench, "validate"),
                patch.object(bench, "markdown", return_value=""),
            ):
                self.assertEqual(bench.main(), 0)
            folder = bench.replay_directory(src.read_bytes())
            self.assertEqual(env["probe_binary_sha256"], bench.digest(probe))
            self.assertNotEqual(env["probe_binary_sha256"], env["probe_sha256"])
            b.unlink()
            probe.unlink()
            shutil.rmtree(root / "target")
            self.assertEqual((folder / "record.json").read_bytes(), src.read_bytes())
            with (
                patch("sys.argv", ["bench_parity.py", "--check-replay", str(src)]),
                patch("subprocess.run") as child,
            ):
                self.assertEqual(bench.main(), 0)
                child.assert_not_called()
            original = src.read_bytes()
            row = fixture()["sessions"][0][0]["samples"][0]
            with (
                patch.object(bench, "snapshot", return_value=root),
                patch.object(bench, "environment", return_value=env),
                patch.object(bench, "prompt_hashes", return_value=["f" * 64] * 3),
                patch.object(bench, "paired_power", return_value="ac"),
                patch.object(bench, "compiler_activity", return_value="clear") as probe,
                patch(
                    "importlib.util.find_spec",
                    return_value=SimpleNamespace(origin=str(a)),
                ),
                patch.object(
                    bench.Runner, "child", return_value=([row], 1000, None)
                ) as run,
            ):
                bench.paired_decode(src, root / "out")
                self.assertEqual(probe.call_count, 48)
                self.assertEqual(run.call_count, 24)
                with self.assertRaises(FileExistsError):
                    bench.paired_decode(src, root / "out")
                self.assertEqual(run.call_count, 24)
                result = json.loads((root / "out/paired.json").read_bytes())
                self.assertEqual(paired_verdict(result)["status"], "stable")
                check_paired_source(result, src)
                with self.assertRaises(ValueError):
                    check_paired_source(
                        {**result, "probe_binary_sha256": env["probe_sha256"]}, src
                    )
                result["original"]["gate_pass"] = True
                with self.assertRaises(ValueError):
                    check_paired_source(result, src)
                self.assertEqual(src.read_bytes(), original)
                run.return_value = ([], 0, "failed")
                with self.assertRaises(ValueError):
                    bench.paired_decode(src, root / "partial")
                partial = json.loads((root / "partial/paired.json").read_bytes())
                self.assertEqual(paired_verdict(partial)["status"], "inconclusive")

    def test_compiler_probe(self):
        import subprocess

        for code, expected in [(0, "detected"), (1, "clear"), (2, "unknown")]:
            with patch.object(
                bench.subprocess, "run", return_value=SimpleNamespace(returncode=code)
            ) as run:
                self.assertEqual(bench.compiler_activity(), expected)
                self.assertEqual(run.call_args.kwargs["timeout"], 1)
                self.assertEqual(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
                self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)
        for error in (OSError(), subprocess.TimeoutExpired("pgrep", 1)):
            with patch.object(bench.subprocess, "run", side_effect=error):
                self.assertEqual(bench.compiler_activity(), "unknown")

    def test_compiler_conditions(self):
        record = fixture()
        self.assertEqual(paired_verdict(record)["compilers"], "unobserved")
        record["schema"] = "nuvec-qwen-decode-replay-v2"
        self.assertEqual(paired_verdict(record)["status"], "inconclusive")
        for session in record["sessions"]:
            for pair in session:
                for sample in pair["samples"]:
                    sample["compilers"] = ["clear", "clear"]
        self.assertEqual(paired_verdict(record)["status"], "stable")
        for j, session in enumerate(record["sessions"], 1):
            for pair in session:
                for row in pair["samples"]:
                    for k in (0, 1):
                        for flag in ("detected", "unknown"):
                            row["compilers"][k] = flag
                            verdict = paired_verdict(record)
                            self.assertEqual(verdict["status"], "inconclusive")
                            self.assertEqual(verdict["medians"], [1, 1])
                            self.assertEqual(verdict["affected_sessions"], [j])
                        row["compilers"][k] = "clear"
        for bad in (None, [], ["clear"], ["clear", "quiet"], [0, 1]):
            row["compilers"] = bad
            self.assertEqual(paired_verdict(record)["status"], "inconclusive")
        record["schema"] = "nuvec-qwen-decode-replay-v1"
        self.assertEqual(paired_verdict(record)["status"], "inconclusive")

    def test_decisions(self):
        record = fixture()
        frozen = copy.deepcopy(record)
        self.assertEqual(paired_verdict(record)["status"], "stable")
        self.assertEqual(record, frozen)
        for i, session in enumerate(record["sessions"]):
            for pair in session:
                for sample in pair["samples"]:
                    if sample["engine"] == "B":
                        sample.update(decode=90, decode_s=127 / 90)
            expected = "inconclusive" if i == 0 else "repeated_miss"
            self.assertEqual(paired_verdict(record)["status"], expected)
        self.assertEqual(record["original"], frozen["original"])

    def test_invalid_pairs(self):
        for key, bad in [
            ("artifact", "b" * 64),
            ("prompt", "0" * 64),
            ("decode", float("nan")),
            ("decode", 0),
            ("decode", True),
            ("tokens", 127),
            ("prompt_tokens", 100),
            ("rss_bytes", None),
        ]:
            with self.subTest(key=key):
                record = fixture()
                record["sessions"][0][0]["samples"][0][key] = bad
                self.assertEqual(paired_verdict(record)["status"], "inconclusive")

    def test_bounded_order_and_power(self):
        for mutate in [
            lambda s: s.append(s[0]),
            lambda s: s.pop(),
            lambda s: s[0].append(s[0][0]),
            lambda s: s[0][0]["samples"].pop(),
            lambda s: s[0][1]["samples"].reverse(),
            lambda s: s[1][2].update(after="battery"),
        ]:
            record = fixture()
            mutate(record["sessions"])
            self.assertEqual(paired_verdict(record)["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
