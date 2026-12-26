"""The ranking of model types publishes only plain names from the Hub's answers."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.checks import model_ranking


class Ranking(unittest.TestCase):
    def run_with(self, kind):
        """The snapshot after ranking one model of type `kind`, and the script's error."""
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            snapshot = root / "models.toml"
            snapshot.write_text("before")
            answer = [{"id": "owner/model", "downloads": 3, "config": {"model_type": kind}}]
            for tag in model_ranking.TAGS:
                (root / f"{tag}.json").write_text(json.dumps(answer))
            error = None
            with (
                mock.patch.object(model_ranking, "SNAPSHOT", snapshot),
                mock.patch("sys.argv", ["model_ranking.py", "--from", str(root)]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                try:
                    model_ranking.main()
                except SystemExit as e:
                    error = str(e)
            return snapshot.read_text(), error

    def test_a_plain_type_is_ranked_once(self):
        text, error = self.run_with("qwen3_5")
        self.assertIsNone(error)
        self.assertIn('{ name = "qwen3_5", downloads = 3, models = 1 }', text)

    def test_markup_is_refused_and_nothing_is_written(self):
        for kind in ("<script>", "a|b", 'x"', "a b", "a\n", ""):
            with self.subTest(kind=kind):
                text, error = self.run_with(kind)
                if kind == "":
                    self.assertIn('"unknown"', text)
                    continue
                self.assertEqual(text, "before")
                self.assertIn("owner/model", error)


if __name__ == "__main__":
    unittest.main()
