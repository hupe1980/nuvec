"""Regression checks for the npm job boundary, independent of registry access."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts.tests import ROOT

FLOW = (ROOT / ".github/workflows/release.yml").read_text()


class NpmRelease(unittest.TestCase):
    def test_shared_version(self):
        checker = ROOT / "scripts/checks/version.py"
        with tempfile.TemporaryDirectory() as work:
            for name in (
                "Cargo.toml",
                "python/Cargo.toml",
                "python/pyproject.toml",
                "javascript/package.json",
                "javascript/rust/native/Cargo.toml",
                "javascript/rust/wasm/Cargo.toml",
            ):
                target = Path(work, name)
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(ROOT / name, target)

            def run(*args):
                return subprocess.run(
                    [sys.executable, checker, *args],
                    cwd=work,
                    check=False,
                    text=True,
                    capture_output=True,
                )

            self.assertEqual(run("--set", "99.1.2").stdout.strip(), "99.1.2")
            self.assertEqual(run().stdout.strip(), "99.1.2")
            self.assertNotEqual(run("--set", "01.2.3").returncode, 0)
            for name, old, new in [
                (
                    "Cargo.toml",
                    'nuvec", version = "99.1.2"',
                    'nuvec", version = "99.1.3"',
                ),
                ("javascript/package.json", "99.1.2", "99.1.3"),
                ("javascript/rust/native/Cargo.toml", "99.1.2", "99.1.3"),
                ("javascript/rust/wasm/Cargo.toml", "99.1.2", "99.1.3"),
                ("python/Cargo.toml", "version.workspace = true", 'version = "1.2.3"'),
                ("python/pyproject.toml", '"version", ', ""),
            ]:
                with self.subTest(name=name):
                    path = Path(work, name)
                    original = path.read_text()
                    path.write_text(original.replace(old, new, 1))
                    self.assertNotEqual(run().returncode, 0)
                    path.write_text(original)

    def check_boundary(self, workflow):
        jobs = workflow.split("\n  npm-package:\n", 1)[1].split("\n  check:\n", 1)[0]
        build, rest = jobs.split("\n  npm-verify:\n", 1)
        verify, publish = rest.split("\n  npm:\n", 1)
        self.assertIn("npm_publish_sha256:", workflow)
        self.assertIn(
            'default: ""',
            workflow.split("npm_publish_sha256:", 1)[1].split("  push:", 1)[0],
        )
        self.assertEqual(
            [line.strip() for line in build.splitlines() if line.startswith("    if:")],
            [
                "if: github.repository == 'hupe1980/nuvec' && github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'"
            ],
        )
        self.assertIn("permissions:\n      contents: read\n    outputs:", build)
        self.assertIn('bash javascript/scripts/pack.sh "$VERSION" dist', build)
        self.assertTrue((ROOT / "javascript/scripts/pack.sh").is_file())
        self.assertNotIn("id-token", build)
        self.assertNotIn("npm publish", build)
        self.assertIn("needs: npm-package\n", verify)
        self.assertNotIn("id-token", verify)
        self.assertNotIn("npm publish", verify)
        self.assertNotIn("actions/checkout", verify)
        self.assertIn("needs: [npm-package, npm-verify]\n", publish)
        self.assertIn("    if: inputs.npm_publish_sha256 != ''\n", publish)
        self.assertIn("      - *download-npm\n      - *verify-npm\n", publish)
        self.assertIn("environment: npm\n", publish)
        self.assertIn(
            "permissions:\n      id-token: write\n      contents: read\n    steps:",
            publish,
        )
        self.assertNotIn("actions/checkout", publish)
        self.assertIn("artifact-ids: ${{ needs.npm-package.outputs.artifact }}", verify)
        self.assertIn("EXPECTED: ${{ needs.npm-package.outputs.digest }}", verify)
        self.assertIn("APPROVED: ${{ inputs.npm_publish_sha256 }}", verify)
        self.assertEqual(publish.count("npm publish "), 1)
        self.assertLess(
            publish.index("*verify-npm"),
            publish.find('npm publish "./approved/nuvec-$VERSION.tgz"'),
        )
        self.assertIn("--tag latest", publish)
        self.assertIn("--ignore-scripts --provenance", publish)

    def test_trust_boundary(self):
        self.check_boundary(FLOW)

    def test_reject_weaker_workflows(self):
        for old, new in [
            ("if: inputs.npm_publish_sha256 != ''", "if: always()"),
            ('npm publish "./approved/', 'npm publish "approved/'),
            ("*verify-npm", "*download-npm"),
            ("APPROVED: ${{ inputs.npm_publish_sha256 }}", "APPROVED: ''"),
            ("github.ref == 'refs/heads/main'", "true"),
            ("github.repository == 'hupe1980/nuvec'", "true"),
            ("environment: npm", "environment: staging"),
            ("contents: read\n    outputs:", "id-token: write\n    outputs:"),
            ("needs.npm-package.outputs.artifact", "inputs.artifact"),
            ("needs.npm-package.outputs.digest", "inputs.digest"),
            ("--ignore-scripts --provenance", "--ignore-scripts"),
        ]:
            with self.subTest(field=old), self.assertRaises(AssertionError):
                self.check_boundary(FLOW.replace(old, new))

    def test_digest_check(self):
        # Exercise only the read-only verification step, with an isolated archive.
        check = FLOW.split("      - &verify-npm\n", 1)[1].split("\n  npm:\n", 1)[0]
        script = textwrap.dedent(check.split("        run: |\n", 1)[1])
        digest = hashlib.sha256(b"reviewed").hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "approved/nuvec-1.0.0.tgz"
            archive.parent.mkdir()
            for data, expected, approved, ok in [
                (b"reviewed", digest, "", True),
                (b"reviewed", digest, digest, True),
                (b"reviewed", digest, "0" * 64, False),
                (b"reviewed", digest, "true", False),
                (b"reviewed", "", digest, False),
                (b"changed", digest, digest, False),
                (None, digest, digest, False),
            ]:
                with self.subTest(data=data, expected=expected, approved=approved):
                    archive.unlink(missing_ok=True)
                    if data is not None:
                        archive.write_bytes(data)
                    result = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", script],
                        cwd=tmp,
                        env={
                            "VERSION": "1.0.0",
                            "EXPECTED": expected,
                            "APPROVED": approved,
                            "ARTIFACT": "123",
                            "GITHUB_STEP_SUMMARY": str(Path(tmp) / "summary"),
                        },
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, ok, result.stderr)
                    if ok:
                        self.assertIn(digest, result.stdout)
