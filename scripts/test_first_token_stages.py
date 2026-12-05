"""Offline regression controls for the Qwen3 first-token diagnosis."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from first_token_stages import ENGINES, ROOT, summarize, verify


class FirstTokenStagesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        artifact = ROOT / "site/static/experiments/qwen30b-first-token-stages-m4-pro.json"
        cls.record = json.loads(artifact.read_bytes())

    def test_published_measurements(self):
        verify(self.record)
        self.assertEqual(len(self.record["trials"]), 6)
        for engine in ENGINES:
            self.assertEqual(sum(pair[0]["engine"] == engine for pair in self.record["trials"]), 3)

    def test_rejects_mixed_or_modified_record(self):
        # threatspec: verifies 137-first-token-stages/SR-001
        for corrupt in (
            lambda r: r["workload"]["first_token_prompt_ids"].pop(),
            lambda r: r["builds"]["candidate"].update(native_sha256=r["builds"]["baseline"]["native_sha256"]),
            lambda r: r["builds"]["candidate"].update(binary_sha256=r["builds"]["baseline"]["binary_sha256"]),
            lambda r: r["trials"].pop(),
            lambda r: r["trials"][0].reverse(),
            lambda r: r["trials"][0][0]["reuse"].update(token=2**32),
            lambda r: r["trials"][0][1]["fresh"].update(token=1+r["trials"][0][0]["fresh"]["token"]),
            lambda r: r["trials"][0][0]["fresh"]["stage_ns"].pop("setup"),
            lambda r: r["trials"][2][0]["fresh"]["stage_ns"].update(setup=-1),
            lambda r: r["trials"][0][0]["reuse"].update(total_ns=0),
            lambda r: r["summary"]["fresh"]["prefix_eval"].update(candidate_slower_pairs=7),
        ):
            changed = copy.deepcopy(self.record)
            corrupt(changed)
            with self.assertRaises(ValueError):
                verify(changed)

    def test_equal_timelines_are_reported_as_ties(self):
        pairs = copy.deepcopy(self.record["trials"])
        for pair in pairs:
            pair[1]["fresh"] = pair[0]["fresh"]
        for stage in summarize(pairs)["fresh"].values():
            self.assertEqual(stage["paired_delta_median_ns"], 0)
            self.assertEqual(stage["candidate_slower_pairs"], 0)

    def test_oversize_file_is_rejected_before_decoding(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "oversize.json"
            with path.open("wb") as stream:
                stream.truncate(1024 * 1024 + 1)
            child = subprocess.run([sys.executable, ROOT / "scripts/first_token_stages.py", "check", path],
                                   text=True, capture_output=True)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("oversize timing report", child.stderr)


if __name__ == "__main__":
    unittest.main()
