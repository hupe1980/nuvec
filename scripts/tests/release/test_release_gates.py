"""Release workflow gates that need no runner: GitHub-hosted runners only and pinned
third-party actions."""

import re
import unittest
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


class Runners(unittest.TestCase):
    def test_every_job_runs_on_a_github_hosted_runner(self):
        for path in sorted(WORKFLOWS.glob("*.yml")):
            with self.subTest(workflow=path.name):
                self.assertNotIn("self-hosted", path.read_text())


class PinnedActions(unittest.TestCase):
    def test_third_party_actions_use_commit_digests(self):
        for path in sorted(WORKFLOWS.glob("*.yml")):
            for ref in re.findall(r"uses:\s*([^\s#]+)", path.read_text()):
                if ref.startswith("./"):
                    continue
                with self.subTest(workflow=path.name, action=ref):
                    self.assertRegex(ref, r"@[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
