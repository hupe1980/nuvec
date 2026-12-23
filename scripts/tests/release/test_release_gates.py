"""The release gates that need no runner: physical-GPU qualification, self-hosted runner
isolation and pinned third-party actions."""

import re
import subprocess
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"
RELEASE = (WORKFLOWS / "release.yml").read_text()
HARDWARE = (WORKFLOWS / "hardware.yml").read_text()


def gate_script():
    job = RELEASE.split("\n  qualified:\n", 1)[1].split("\n\n  ", 1)[0]
    return textwrap.dedent(job.split("        run: |\n", 1)[1])


class Qualification(unittest.TestCase):
    def run_gate(self, result, metal, cuda, cuda_required):
        env = {"PATH": "/usr/bin:/bin", "RESULT": result, "METAL": metal, "CUDA": cuda,
               "CUDA_REQUIRED": cuda_required}
        return subprocess.run(["bash", "-eo", "pipefail", "-c", gate_script()], env=env,
                              capture_output=True, text=True, check=False)

    def test_skipped_or_missing_hardware_blocks(self):
        mac = "Apple M4 Pro (macOS 27.2)"
        for result, metal, cuda, required, ok in [
            ("success", mac, "", "false", True),
            ("success", mac, "A40", "true", True),
            ("skipped", mac, "", "false", False),
            ("failure", mac, "", "false", False),
            ("success", "", "", "false", False),
            ("success", mac, "", "true", False),
        ]:
            with self.subTest(result=result, metal=metal, cuda=cuda, required=required):
                done = self.run_gate(result, metal, cuda, required)
                self.assertEqual(done.returncode == 0, ok, done.stderr)
                if not ok:
                    self.assertTrue(done.stderr.strip(), "a blocked release names what is missing")

    def test_publication_needs_the_gate(self):
        needs, job = {}, None
        for line in RELEASE.split("\njobs:\n", 1)[1].splitlines():
            if header := re.fullmatch(r"  ([a-z][\w-]*):", line):
                job = header.group(1)
                needs[job] = []
            elif job and (found := re.fullmatch(r"    needs: (.*)", line)):
                needs[job] = re.findall(r"[\w-]+", found.group(1))

        def upstream(job):
            seen, todo = set(), [job]
            while todo:
                for n in needs.get(todo.pop(), []):
                    if n not in seen:
                        seen.add(n)
                        todo.append(n)
            return seen

        for job in ("crates", "pypi", "npm", "github-release"):
            with self.subTest(job=job):
                self.assertIn(job, needs)
                self.assertIn("qualified", upstream(job))


class SelfHosted(unittest.TestCase):
    def test_forks_never_reach_self_hosted_runners(self):
        code = "\n".join(line.split("#", 1)[0] for line in HARDWARE.splitlines())
        triggers = code.split("\non:\n", 1)[1].split("\njobs:", 1)[0]
        self.assertNotRegex(triggers, r"\bpull_request(_target)?\b")
        jobs = HARDWARE.split("\njobs:\n", 1)[1]
        for job in re.split(r"\n  (?=[a-z][\w-]*:\n)", jobs):
            if "self-hosted" in job:
                self.assertIn("if: github.repository == 'hupe1980/nuvec'", job)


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
