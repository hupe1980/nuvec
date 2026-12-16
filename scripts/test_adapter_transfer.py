"""Small exact controls for the paired adapter comparison."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adapter_transfer import (
    compare,
    controls,
    exact,
    outcome,
    power,
    prepare,
    read_pinned,
    replay,
    verified_counts,
)
from rust_completion_quality import expression
from test_rust_completion_quality import wasm_available


class Paired(unittest.TestCase):
    def test_pilot(self):
        from adapter_transfer import pilot

        report = pilot()
        self.assertEqual(report["cases"], 60)
        for counts in report["outcomes"].values():
            self.assertEqual(sum(counts.values()), 60)
        for pair in report["task_vs_control"].values():
            self.assertEqual(pair["wins"] + pair["losses"] + pair["ties"], 60)

    def test_exact(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(exact(4, 4), 1)
        self.assertEqual(exact(0, 7), 2 / 128)
        self.assertEqual(exact(8, 1), 20 / 512)
        self.assertAlmostEqual(power(7, 0.1), 0.1**7)
        self.assertEqual(power(6, 0.2), 0)

    def test_disjoint(self):
        rows = [
            {
                "id": str(i),
                "family": i % 6,
                "task": True,
                "source": False,
                "base": False,
            }
            for i in range(60)
        ]
        result = compare(rows)
        self.assertEqual(result["base"]["gain"], 1)
        self.assertEqual(result["base"]["adjusted_p"], 4 / 2**60)
        rows[0].pop("base")
        with self.assertRaises(ValueError):
            compare(rows)
        with self.assertRaises(ValueError):
            compare(rows[1:] + rows[1:])
        with self.assertRaises(ValueError):
            compare(rows[1:], {"5"})

    def test_tamper_and_unsupported(self):
        rows = [
            {"id": str(i), "family": i, "task": False, "source": False, "base": False}
            for i in range(2)
        ]
        self.assertIsNone(expression("Here is a program instead", {"arguments": ["x"]}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.json"
            path.write_text(json.dumps({"rows": rows, "excluded": []}))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(verified_counts(path, sha)["base"]["ties"], 2)
            rows[0]["id"] = "memory-margin"
            path.write_text(json.dumps({"rows": rows, "excluded": []}))
            with self.assertRaisesRegex(ValueError, "digest"):
                verified_counts(path, sha)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                verified_counts(path, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_family(self):
        rows = [
            {
                "id": str(i),
                "family": i % 6,
                "task": i % 6 == 0,
                "source": False,
                "base": False,
            }
            for i in range(60)
        ]
        self.assertEqual(compare(rows)["source"]["min_excluding_family"], 0)


class Audit(unittest.TestCase):
    def setUp(self):
        import rust_completion_quality as scorer

        self.training = [
            {
                "id": "train",
                "group": "train",
                "requirement": "training example",
                "license": "synthetic",
                "author": "test",
                "source": "fixture",
            }
        ]
        cases = [
            dict(
                self.training[0],
                id=str(i),
                group=f"group{i}",
                family=f"family{i % 6}",
                requirement=f"Add {i} to x",
                arguments=["x"],
                control=f"x + {i}",
                wrong="0",
            )
            for i in range(60)
        ]
        self.manifest = {
            "cases": cases,
            "scorer_sha256": hashlib.sha256(
                Path(scorer.__file__).read_bytes()
            ).hexdigest(),
        }
        self.vectors = {str(i): [[1, i + 1], [2, i + 2]] for i in range(60)}

    def test_public_examples(self):
        from adapter_examples import examples

        tasks = examples()
        self.assertEqual(len(tasks), 60)
        self.assertEqual(len({t["requirement"] for t in tasks.values()}), 60)
        self.assertEqual(len({t["control"] for t in tasks.values()}), 60)
        self.assertEqual(len({t["family"] for t in tasks.values()}), 6)
        self.assertEqual(
            len({tuple(row[-1] for row in t["vectors"]) for t in tasks.values()}), 60
        )
        for task in tasks.values():
            self.assertNotEqual(task["control"], task["wrong"])
            self.assertEqual(len(task["vectors"]), 20)
            self.assertTrue(any(row[-1] for row in task["vectors"]))
            self.assertTrue(expression(task["control"], task))
            self.assertTrue(
                all(
                    type(x) is int and 0 <= x < 2**64
                    for row in task["vectors"]
                    for x in row
                )
            )

    def test_public_overlap(self):
        from adapter_examples import examples

        key, example = next(iter(examples().items()))
        cases = self.manifest["cases"]
        for field, value in [("id", key), ("requirement", example["requirement"])]:
            changed = dict(cases[0], **{field: "  " + value.upper()})
            with self.assertRaisesRegex(ValueError, "overlap"):
                prepare(
                    dict(self.manifest, cases=[changed, *cases[1:]]),
                    self.training,
                    self.vectors,
                )
        rows = [
            {"id": k, "family": f, "base": True, "source": False, "task": True}
            for k, f in [(key, "one"), ("other", "two")]
        ]
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare(rows)

    def test_renamed_public_vectors(self):
        from adapter_examples import examples

        example = next(iter(examples().values()))
        self.manifest["cases"][0]["arguments"] = example["arguments"]
        self.vectors["0"] = list(reversed(example["vectors"]))
        with self.assertRaisesRegex(ValueError, "public vectors"):
            prepare(self.manifest, self.training, self.vectors)

    def test_family_aliases(self):
        for first, second in [(1, "1"), ("Bits", " bits  ")]:
            rows = [
                {"id": str(i), "family": f, "base": True, "source": False, "task": True}
                for i, f in enumerate([first, second])
            ]
            with self.assertRaisesRegex(ValueError, "ungrouped"):
                compare(rows)

    def test_missing_tools(self):
        for name in ("rustc", "node"):
            with (
                patch(
                    "adapter_transfer.outcome",
                    side_effect=FileNotFoundError(2, "missing", name),
                ),
                self.assertRaisesRegex(RuntimeError, f"Missing {name}.*PATH"),
            ):
                controls({"probe": {"control": "1", "wrong": "0"}})

    def test_control_diagnostic(self):
        with (
            patch("adapter_transfer.outcome", return_value="unsupported"),
            self.assertRaisesRegex(ValueError, "wasm32-unknown-unknown"),
        ):
            controls({"probe": {"control": "1", "wrong": "0"}})

    def test_split(self):
        cases = self.manifest["cases"]
        self.assertEqual(len(prepare(self.manifest, self.training, self.vectors)), 60)
        for key, bad in [
            ("id", "memory-margin"),
            ("group", " Train "),
            ("author", ""),
            ("requirement", "TRAINING  example"),
            ("license", None),
            ("arguments", ["x: u64)"]),
            ("family", " "),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare(
                    dict(
                        self.manifest, cases=[dict(cases[0], **{key: bad}), *cases[1:]]
                    ),
                    self.training,
                    self.vectors,
                )
        for bad in ([], [[1, True]], [[-1, 2]], [[1, 2], [1, 3]], [[1, 2**64]]):
            with self.assertRaises(ValueError):
                prepare(self.manifest, self.training, {**self.vectors, "0": bad})

    def test_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "data"
            file.write_bytes(b'{"x":0,"x":1}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_pinned(file, hashlib.sha256(file.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, "digest"):
                read_pinned(file, "0" * 64)

    @unittest.skipUnless(wasm_available(), "requires wasm target and node")
    def test_replay(self):
        tasks = dict(
            list(prepare(self.manifest, self.training, self.vectors).items())[:2]
        )
        controls(tasks)
        answers = [
            {"id": k, "arm": arm, "text": text, "status": status}
            for k, t in tasks.items()
            for arm, text, status in [
                ("task", t["control"], "correct"),
                ("base", "0", "wrong-result"),
                ("source", "x / (x - x)", "trap"),
            ]
        ]
        result = replay(tasks, answers)
        self.assertEqual(result["outcomes"]["source"]["trap"], 2)
        self.assertEqual(
            result["comparisons"]["base"]["families"]["family0"]["wins"], 1
        )
        for bad in (
            answers[:-1],
            answers + answers,
            [dict(answers[0], status="empty"), *answers[1:]],
        ):
            with self.assertRaises(ValueError):
                replay(tasks, bad)
        with self.assertRaisesRegex(ValueError, "controls"):
            controls({"0": dict(tasks["0"], wrong="x")})

    def test_failures(self):
        task = self.manifest["cases"][0]
        self.assertEqual(outcome("", task), "empty")
        self.assertEqual(outcome("loop {}", task), "unsupported")
        with patch(
            "rust_completion_quality.score",
            side_effect=subprocess.TimeoutExpired("node", 5),
        ):
            self.assertEqual(outcome("x", task), "timeout")
        with (
            patch("rust_completion_quality.score", side_effect=FileNotFoundError),
            self.assertRaises(FileNotFoundError),
        ):
            outcome("x", task)

    def test_preflight_chain(self):
        from argparse import Namespace

        from adapter_transfer import audit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(
                command="preflight",
                manifest=root / "manifest",
                training=root / "training",
                vectors=root / "vectors",
            )

            def write(path, obj):
                path.write_text(json.dumps(obj))
                return hashlib.sha256(path.read_bytes()).hexdigest()

            self.manifest["training_sha256"] = write(args.training, self.training)
            self.manifest["vectors_sha256"] = write(args.vectors, self.vectors)
            args.sha256 = write(args.manifest, self.manifest)
            with patch("adapter_transfer.controls") as run:
                self.assertEqual(audit(args)["cases"], 60)
                run.assert_called_once()
                run.reset_mock()
                case = self.manifest["cases"][0]
                for key in ("id", "requirement"):
                    row = {
                        "id": "other",
                        "requirement": "other",
                        key: " " + case[key].upper(),
                    }
                    with (
                        patch(
                            "adapter_transfer.pilot_record",
                            return_value={"rows": [row]},
                        ),
                        self.assertRaisesRegex(ValueError, "public pilot"),
                    ):
                        audit(args)
                run.assert_not_called()
                write(args.vectors, {})
                with self.assertRaisesRegex(ValueError, "vectors digest"):
                    audit(args)
                write(args.vectors, self.vectors)
                args.command = "check"
                args.answers = root / "answers"
                args.answers_sha256 = write(args.answers, {"manifest_sha256": "0" * 64})
                with self.assertRaisesRegex(ValueError, "different cohort"):
                    audit(args)
                run.assert_not_called()
