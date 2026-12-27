"""Regression checks for the npm job boundary, independent of registry access."""

import hashlib
import os
import re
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

ADDONS = ("-darwin-arm64", "-linux-arm64", "-linux-x64")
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
                "site/config.toml",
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
                ("site/config.toml", f'version = "{version}"', 'version = "99.1.3"'),
                (
                    "Cargo.lock",
                    f'name = "nuvec"\nversion = "{version}"',
                    'name = "nuvec"\nversion = "99.1.3"',
                ),
                ("python/Cargo.toml", "version.workspace = true", 'version = "1.2.3"'),
                ("python/pyproject.toml", '"version", ', ""),
                (
                    "python/Cargo.toml",
                    'nuvec = { workspace = true, features = ["accelerate", "cuda", "metal", "lm"] }',
                    'nuvec = { path = "../crates/nuvec", features = ["lm"] }',
                ),
            ]:
                with self.subTest(name=name):
                    path = Path(work, name)
                    original = path.read_text()
                    self.assertIn(old, original)
                    path.write_text(original.replace(old, new, 1))
                    self.assertNotEqual(run().returncode, 0)
                    path.write_text(original)

    def test_renamed_member_dependencies_follow_the_version(self):
        # `nuvec-nn` and `nuvec-lm` name `nuvec-core` `nuvec`; the bump must move those too.
        manifest = 'nuvec = { package = "nuvec-core", path = "../nuvec-core", version = "1.9.0", default-features = false }\n'
        bumped = re.sub(f'{version.RENAMED}"1.9.0"', r'\g<1>"1.10.0"', manifest, flags=re.MULTILINE)
        self.assertIn('version = "1.10.0"', bumped)
        with chdir(ROOT):
            renamed = [p for p in version.members() if re.search(version.RENAMED, p.read_text(), re.MULTILINE)]
        self.assertEqual(
            sorted(p.parent.name for p in renamed), ["nuvec-lm", "nuvec-nn"]
        )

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
            site = write("site/config.toml", '[extra]\nversion = "1.9.0"\n')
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
            self.assertIn('version = "1.10.0"', site.read_text())

    @staticmethod
    def job(workflow, name):
        body = workflow.split(f"\n  {name}:\n", 1)[1]
        return re.split(r"\n  [a-z][a-z-]*:\n", body, maxsplit=1)[0]

    def check_boundary(self, workflow):
        self.assertNotIn("workflow_dispatch", workflow.split("\njobs:\n", 1)[0])
        self.assertIn('on:\n  push:\n    tags: ["v*"]\n', workflow)
        self.assertIn("permissions:\n  contents: read\n\nconcurrency", workflow)
        build = self.job(workflow, "npm-package")
        publish = self.job(workflow, "npm")
        ci = (ROOT / ".github/workflows/ci.yml").read_text()
        install = next(line for line in ci.splitlines() if "typescript@" in line)
        self.assertIn(install.split("run: ")[1], build)
        self.assertIn('NUVEC_TSC="$RUNNER_TEMP/nuvec-types/node_modules/.bin/tsc"', build)
        self.assertIn('bash javascript/scripts/pack.sh "$VERSION" dist', build)
        self.assertTrue((ROOT / "javascript/scripts/pack.sh").is_file())
        self.assertNotIn("permissions:", build)
        self.assertNotIn("npm publish", build)
        self.assertIn("needs: [check, npm-addons]\n", build)
        # Only the publish jobs may request OIDC tokens.
        for name in re.findall(r"\n  ([a-z][a-z-]*):\n", workflow.split("\njobs:\n", 1)[1]):
            if name not in ("crates", "pypi", "npm", "manifest"):
                self.assertNotIn("id-token", self.job(workflow, name), name)
        self.assertIn("needs: [check, npm-package, crates]\n", publish)
        self.assertIn("    if: needs.check.outputs.prerelease == 'false'\n", publish)
        self.assertIn("    environment: npm\n", publish)
        self.assertIn(
            "permissions:\n      contents: read\n      id-token: write\n    steps:", publish
        )
        self.assertNotIn("actions/checkout", publish)
        self.assertIn("artifact-ids: ${{ needs.npm-package.outputs.artifact }}", publish)
        self.assertIn("EXPECTED: ${{ needs.npm-package.outputs.digest }}", publish)
        self.assertEqual(publish.count("npm publish "), 1)
        self.assertIn("name: Check the archives against the package job", publish)
        self.assertLess(
            publish.index("name: Check the archives against the package job"),
            publish.index("npm publish "),
        )
        self.assertIn("--ignore-scripts --provenance", publish)
        # crates.io (which npm follows) needs every release gate.
        crates = self.job(workflow, "crates")
        self.assertIn("needs: [check, api, distributions, manifest]\n", crates)
        self.assertIn("    if: needs.check.outputs.prerelease == 'false'\n", crates)

    def test_trust_boundary(self):
        self.check_boundary(FLOW)

    def test_reject_weaker_workflows(self):
        for old, new in [
            ("    if: needs.check.outputs.prerelease == 'false'\n    runs-on: ubuntu-latest\n    timeout-minutes: 30\n    environment: npm", "    runs-on: ubuntu-latest\n    timeout-minutes: 30\n    environment: npm"),
            ("needs: [check, npm-addons]", "needs: check"),
            ("name: Check the archives against the package job", "name: Skip"),
            ("EXPECTED: ${{ needs.npm-package.outputs.digest }}", "EXPECTED: ''"),
            ("needs: [check, npm-package, crates]", "needs: [check, npm-package]"),
            ("needs: [check, api, distributions, manifest]", "needs: [check, api, distributions]"),
            ("environment: npm", "environment: staging"),
            ("needs.npm-package.outputs.artifact", "inputs.artifact"),
            ("--ignore-scripts --provenance", "--ignore-scripts"),
            ("on:\n  push:", "on:\n  workflow_dispatch:\n  push:"),
            ("timeout-minutes: 20\n    outputs:", "timeout-minutes: 20\n    permissions:\n      id-token: write\n    outputs:"),
            ("permissions:\n  contents: read\n\nconcurrency", "permissions:\n  contents: write\n\nconcurrency"),
        ]:
            with self.subTest(field=old):
                self.assertIn(old, FLOW)
                with self.assertRaises(AssertionError):
                    self.check_boundary(FLOW.replace(old, new))

    def test_digest_check(self):
        # Exercise only the read-only verification step, with an isolated archive.
        check = FLOW.split("name: Check the archives against the package job\n", 1)[1]
        check = check.split("\n      - name:", 1)[0]
        script = textwrap.dedent(check.split("        run: |\n", 1)[1])
        names = [f"nuvec-1.0.0{suffix}.tgz" for suffix in ("", *ADDONS)]
        line = hashlib.sha256(b"tested").hexdigest()
        sums = "".join(f"{line}  {name}\n" for name in names)
        digest = hashlib.sha256(sums.encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            approved = Path(tmp) / "approved"
            approved.mkdir()
            for data, expected, ok in [
                (b"tested", digest, True),
                (b"tested", "", False),
                (b"tested", "0" * 64, False),
                (b"tested", "true", False),
                (b"changed", digest, False),
                (None, digest, False),
            ]:
                with self.subTest(data=data, expected=expected):
                    for name in names:
                        (approved / name).write_bytes(b"tested")
                    # One differing add-on is enough to stop the release.
                    (approved / names[-1]).unlink()
                    if data is not None:
                        (approved / names[-1]).write_bytes(data)
                    result = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", script],
                        cwd=tmp,
                        env={
                            "PATH": os.environ["PATH"],
                            "VERSION": "1.0.0",
                            "EXPECTED": expected,
                            "GITHUB_STEP_SUMMARY": str(Path(tmp) / "summary"),
                        },
                        text=True,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode == 0, ok, result.stderr)
                    if ok:
                        self.assertIn(line, result.stdout)

    def test_publish_order(self):
        # With a stub npm: the add-ons come first, nuvec only once npm serves them, and a rerun
        # skips what is published.
        step = FLOW.split("name: Publish the tested archives with provenance\n", 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n\n", 1)[0])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "approved").mkdir()
            for suffix in ("", *ADDONS):
                (Path(tmp) / f"approved/nuvec-1.0.0{suffix}.tgz").write_text(suffix)
            npm = Path(tmp) / "npm"
            npm.write_text(
                "#!/bin/bash\n"
                "if [[ $1 == view && $3 == version ]]; then echo 1.0.0; exit; fi\n"
                'if [[ $1 == view ]]; then [[ $2 == "$PUBLISHED" ]] && echo "$SHASUM"; exit; fi\n'
                'echo "$2 $4"\n'
            )
            npm.chmod(0o755)
            # An archive is served from the second request on, unless it is $MISSING.
            curl = Path(tmp) / "curl"
            curl.write_text(
                "#!/bin/bash\n"
                'url="${!#}"; [[ $url == *"?"* ]] || exit 2\n'
                'file="${url##*/}"; file="${file%%\\?*}"\n'
                'echo "$file" >> requests\n'
                '[[ $file != "$MISSING" && $(grep -cxF "$file" requests) -ge 2 ]]\n'
            )
            curl.chmod(0o755)
            sleep = Path(tmp) / "sleep"
            sleep.write_text("#!/bin/bash\n")
            sleep.chmod(0o755)
            order = [f"./approved/nuvec-1.0.0{s}.tgz {s[1:]}" for s in ADDONS]
            order.append("./approved/nuvec-1.0.0.tgz latest")
            shasum = hashlib.sha1(ADDONS[0].encode()).hexdigest()
            for published, digest, missing, expected in [
                ("", "", "", order),
                (f"nuvec@1.0.0{ADDONS[0]}", shasum, "", order[1:]),
                (f"nuvec@1.0.0{ADDONS[0]}", "0" * 40, "", order),
                ("", "", f"nuvec-1.0.0{ADDONS[1]}.tgz", order[:-1]),
            ]:
                with self.subTest(published=published, digest=digest, missing=missing):
                    (Path(tmp) / "requests").unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", script],
                        cwd=tmp,
                        env={
                            "PATH": f"{tmp}:{os.environ['PATH']}",
                            "VERSION": "1.0.0",
                            "PUBLISHED": published,
                            "SHASUM": digest,
                            "MISSING": missing,
                            "GITHUB_RUN_ID": "1",
                        },
                        text=True,
                        capture_output=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(result.returncode == 0, not missing, result.stderr)
                    self.assertEqual(result.stdout.splitlines(), expected)

    def test_addons_are_the_optional_dependencies(self):
        packer = (ROOT / "javascript/scripts/pack.sh").read_text()
        loader = (ROOT / "javascript/src/addon.js").read_text()
        # Exact versions of nuvec itself: no other package name can be claimed.
        self.assertIn("`npm:nuvec@${pkg.version}-${target}`", packer)
        for name in ADDONS:
            self.assertIn(f'"{name[1:]}"', packer)
            self.assertIn(f'"{name[1:]}"', loader)
