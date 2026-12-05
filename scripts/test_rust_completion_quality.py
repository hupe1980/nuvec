"""Portable checks of the Rust completion experiment and its bounded execution path."""

import copy
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import rust_completion_quality as quality


def wasm_available():
    if not all(shutil.which(exe) for exe in ("rustc", "node")):
        return False
    try:
        libdir = subprocess.run(
            ["rustc", "--print", "target-libdir", "--target=wasm32-unknown-unknown"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return libdir.returncode == 0 and any(Path(libdir.stdout.strip()).glob("libcore-*.rlib"))


class RustCompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = quality.cohort()

    def test_frozen_protocol(self):
        manifest = self.manifest
        ids = [task["id"] for task in manifest["cases"]]
        self.assertEqual(len(set(ids)), 6)
        self.assertEqual(sum(len(task["vectors"]) for task in manifest["cases"]), 48)
        self.assertEqual(manifest["max_tokens"], 128)
        self.assertEqual(len(list(quality.entries(manifest))), 12)
        for task in manifest["cases"]:
            self.assertNotIn(task["control"], quality.prompt(task, manifest))
            for vec in task["vectors"]:
                self.assertEqual(len(vec), len(task["arguments"]) + 1)
                self.assertTrue(all(0 <= n <= quality.U64_MAX for n in vec))

    def test_rejects_non_expression_and_declarations(self):
        task = self.manifest["cases"][0]
        self.assertEqual(quality.expression("```rust\n(physical / 8)\n```", task), "(physical / 8)")
        for output in (
            "",
            "analysis: use physical",
            "physical; 1",
            "loop {}",
            "#[cfg(test)]",
            "fn solve(){}",
            "unknown(1)",
            'include!("x")',
            "physical } { physical",
            "1 // trailing comment",
            "0\x00",
            "{" * 25 + "1" + "}" * 25,
            "0" * 2049,
            "```rust\n1\n```\ntrailer",
        ):
            with self.subTest(output=output):
                self.assertIsNone(quality.expression(output, task))

    @unittest.skipUnless(wasm_available(), "requires Node and the Rust wasm32-unknown-unknown target")
    def test_real_wasm_distinguishes_format_compile_trap_and_wrong_result(self):
        task = self.manifest["cases"][0]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            quality.verify_controls(self.manifest, path)
            alternative = "(physical / 8).max(2147483648).min(6442450944)"
            self.assertNotEqual(alternative, task["control"])
            self.assertEqual(quality.score(alternative, task, path)["status"], "pass")
            for text, expected in (
                ("128", "wrong-result"),
                ("physical / physical", "trap"),
                ("physical +", "compile-error"),
                ("let answer = 4;", "unsupported"),
            ):
                self.assertEqual(quality.score(text, task, path)["status"], expected)

    def test_published_comparison(self):
        self.assertEqual(
            quality.study.capacity.digest(quality.PUBLIC),
            "997dfc1901120398a37340f2b46003df4e7eb54a1a649dcefa8c869f422000b9",
        )
        report = quality.study.load_report(quality.PUBLIC)
        result = quality.check(report, self.manifest)
        self.assertEqual(result["passed"], report["summary"]["passed"])
        self.assertEqual(sum(map(len, result["paired"].values())), 6)

    def test_integrity_of_published_comparison(self):
        report = quality.study.load_report(quality.PUBLIC)
        mutations = [
            lambda r: r["observations"].pop(),
            lambda r: r["observations"].reverse(),
            lambda r: r["observations"][0].update(state="adapter"),
            lambda r: r["observations"][0]["generation"].update(generated_tokens=129),
            lambda r: r["observations"][0].update(process_seconds=float("nan")),
            lambda r: r["observations"][0].update(peak_rss_bytes=-1),
            lambda r: r["observations"][0].update(score={"status": "pass", "actual": []}),
            lambda r: r["observations"][0].update(prompt_sha256="b" * 64),
            lambda r: r["adapter"].update(weights_sha256="a" * 64),
            lambda r: r["prompt_files"].update(extra="1"),
            lambda r: r["summary"].update(outcome="unknown"),
        ]
        for n, mutate in enumerate(mutations):
            modified = copy.deepcopy(report)
            mutate(modified)
            with self.subTest(case=n), self.assertRaises(ValueError):
                quality.check(modified, self.manifest)

    def test_signed_changes_count_paired_tasks(self):
        obs = [
            {"id": t["id"], "state": state, "score": {"status": "wrong-result"}}
            for t, state in quality.entries(self.manifest)
        ]
        for row in obs:
            if row["state"] == "adapter" and row["id"] in ("memory-margin", "shard-end"):
                row["score"]["status"] = "pass"
            if row["state"] == "base" and row["id"] == "draft-room":
                row["score"]["status"] = "pass"
        change = quality.summary(self.manifest, obs)
        self.assertEqual(change["delta_tasks"], 1)
        self.assertEqual(change["paired"]["lost"], ["draft-room"])
        self.assertEqual(change["paired"]["gained"], ["memory-margin", "shard-end"])


if __name__ == "__main__":
    unittest.main()
