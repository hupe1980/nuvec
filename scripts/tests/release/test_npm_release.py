"""Regression checks for the npm job boundary, independent of registry access."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from scripts.checks import version
from scripts.tests import ROOT

FLOW = (ROOT / ".github/workflows/release.yml").read_text()


class NpmRelease(unittest.TestCase):
    def test_shared_version(self):
        checker = ROOT / "scripts/checks/version.py"
        with tempfile.TemporaryDirectory() as work:
            for name in (
                "Cargo.toml",
                "Cargo.lock",
                "examples/yolo/Cargo.toml",
                "examples/yolo/Cargo.lock",
                "javascript/rust/native/Cargo.lock",
                "javascript/rust/wasm/Cargo.lock",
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

            current = run()
            self.assertEqual(current.returncode, 0, current.stderr)
            version = current.stdout.strip()
            for name, old, new in [
                (
                    "Cargo.toml",
                    f'nuvec", version = "{version}"',
                    'nuvec", version = "99.1.3"',
                ),
                ("javascript/package.json", version, "99.1.3"),
                ("examples/yolo/Cargo.toml", version, "99.1.3"),
                (
                    "examples/yolo/Cargo.lock",
                    f'name = "nuvec-yolo"\nversion = "{version}"',
                    'name = "nuvec-yolo"\nversion = "99.1.3"',
                ),
                ("javascript/rust/native/Cargo.toml", version, "99.1.3"),
                ("javascript/rust/wasm/Cargo.toml", version, "99.1.3"),
                (
                    "Cargo.lock",
                    f'name = "nuvec"\nversion = "{version}"',
                    'name = "nuvec"\nversion = "99.1.3"',
                ),
                ("python/Cargo.toml", "version.workspace = true", 'version = "1.2.3"'),
                ("python/pyproject.toml", '"version", ', ""),
                (
                    "python/Cargo.toml",
                    "nuvec-lm.workspace = true",
                    'nuvec-lm = { path = "../crates/nuvec-lm" }',
                ),
            ]:
                with self.subTest(name=name):
                    path = Path(work, name)
                    original = path.read_text()
                    self.assertIn(old, original)
                    path.write_text(original.replace(old, new, 1))
                    self.assertNotEqual(run().returncode, 0)
                    path.write_text(original)

    def test_prepare_release(self):
        # Four dependency-free workspaces make Cargo failure reproducible offline.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)

            def write(name, text):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
                return path

            def run(version):
                return subprocess.run(
                    [
                        sys.executable,
                        ROOT / "scripts/checks/version.py",
                        "--set",
                        version,
                    ],
                    cwd=root,
                    check=False,
                    text=True,
                    capture_output=True,
                )

            def snapshot():
                return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

            write(
                "Cargo.toml",
                '[workspace]\nmembers = ["python"]\n[workspace.package]\nversion = "1.9.0"\n[workspace.dependencies]\n',
            )
            write(
                "python/Cargo.toml",
                '[package]\nname = "nuvec-python"\nversion.workspace = true\n',
            )
            write("python/pyproject.toml", '[project]\ndynamic = ["version"]\n')
            write("python/src/lib.rs", "")
            write("javascript/package.json", '{\n  "version": "1.9.0"\n}\n')
            for base, package in (
                ("javascript/rust/native", "node"),
                ("javascript/rust/wasm", "wasm"),
                ("examples/yolo", "yolo"),
            ):
                write(
                    f"{base}/Cargo.toml",
                    f'[workspace]\n[package]\nname = "nuvec-{package}"\nversion = "1.9.0"\n',
                )
                write(f"{base}/src/lib.rs", "")
            for directory in (
                root,
                root / "javascript/rust/native",
                root / "javascript/rust/wasm",
                root / "examples/yolo",
            ):
                subprocess.run(
                    ["cargo", "generate-lockfile", "--offline"],
                    cwd=directory,
                    check=True,
                )

            notes = "## [Unreleased]\n\n- Test\n\n## [1.9.0] - 2026-01-01\n\n[Unreleased]: https://example.org/compare/v1.9.0...HEAD\n"
            for target, content in [
                ("1.9.0", notes),
                ("1.8.9", notes),
                ("01.2.3", notes),
                ("1.10.0-rc.1", notes),
                ("1.10.0", notes + notes),
                ("1.10.0", notes.replace("- Test", "")),
                ("1.10.0", notes.replace("v1.9.0", "v1.8.0")),
                ("1.10.0", notes + "## [1.10.0]\n"),
            ]:
                with self.subTest(target=target, notes=content):
                    write("CHANGELOG.md", content)
                    before = snapshot()
                    self.assertNotEqual(run(target).returncode, 0)
                    self.assertEqual(snapshot(), before)

            changelog = write("CHANGELOG.md", notes)
            last = root / "javascript/rust/wasm/src/lib.rs"
            last.unlink()
            before = snapshot()
            failed = run("1.10.0")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("wasm", failed.stderr)
            self.assertNotIn("Traceback", failed.stderr)
            self.assertEqual(snapshot(), before)
            last.touch()
            before = snapshot()
            with (
                chdir(root),
                patch.object(subprocess, "run", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                version.prepare("1.9.0", "1.10.0")
            self.assertEqual(snapshot(), before)
            result = run("1.10.0")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("compare/v1.9.0...v1.10.0", changelog.read_text())
            self.assertIn("## [1.10.0] - ", changelog.read_text())
            for path in root.rglob("Cargo.lock"):
                self.assertIn('version = "1.10.0"', path.read_text())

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
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        install = next(line for line in ci.splitlines() if "typescript@" in line)
        self.assertIn(install.split("run: ")[1], build)
        self.assertIn(
            'NUVEC_TSC="$RUNNER_TEMP/nuvec-types/node_modules/.bin/tsc"', build
        )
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
