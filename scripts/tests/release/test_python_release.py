"""Offline release rehearsal. Run with the dependencies of python_release.py."""

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import python_release as release

from scripts.tests import ROOT

FLOW = (ROOT / ".github/workflows/release.yml").read_text()
NAME = "nuvec-0.18.0"
CONFIG = (ROOT / "python/pyproject.toml").read_bytes()
REQUIREMENTS = """Requires-Python: >=3.11
Requires-Dist: ml-dtypes>=0.5 ; extra == 'bf16'
Provides-Extra: bf16
"""


def wheel(
    path,
    version="0.18.0",
    tags=None,
    extra="",
    member=None,
    requirements=REQUIREMENTS,
    edit_record=lambda raw: raw,
    native=b"module",
):
    with ZipFile(path, "w") as archive:
        archive.writestr(
            f"{NAME}.dist-info/METADATA",
            f"Name: nuvec\nVersion: {version}\n{requirements}{extra}",
        )
        tag = tags or path.name[len(NAME) + 1 : -4]
        archive.writestr(f"{NAME}.dist-info/WHEEL", f"Tag: {tag}\n")
        if member:
            archive.writestr(member, "x")
        archive.writestr("nuvec/__init__.py", b"pass")
        if native is not None:
            suffix = "abi3"
            if tag.startswith("cp315-"):
                machine = "aarch64" if tag.endswith("aarch64") else "x86_64"
                target = "darwin" if "macosx" in tag else f"{machine}-linux-gnu"
                suffix = f"cpython-315t-{target}"
            archive.writestr(f"nuvec/_native.{suffix}.so", native)
        record = f"{NAME}.dist-info/RECORD"
        rows = []
        for name in archive.namelist():
            data = archive.read(name)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(
                b"="
            )
            rows.append(f"{name},sha256={digest.decode()},{len(data)}\n")
        raw = edit_record(("".join(rows) + f"{record},,\n").encode())
        if raw is not None:
            archive.writestr(record, raw)


def source(path, extra=None, config=CONFIG, requirements=REQUIREMENTS):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in [
            ("PKG-INFO", f"Name: nuvec\nVersion: 0.18.0\n{requirements}".encode()),
            ("pyproject.toml", config),
        ]:
            entry = tarfile.TarInfo(f"{NAME}/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        if extra:
            archive.addfile(extra)


class Inventory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = self.root / "inputs"
        for abi in ("cp311-abi3", "cp315-cp315t"):
            for platform in (
                "macosx_15_0_arm64",
                "manylinux_2_28_x86_64",
                "manylinux_2_35_aarch64",
            ):
                tag = f"{abi}-{platform}"
                self.path = self.inputs / tag / f"{NAME}-{tag}.whl"
                self.path.parent.mkdir(parents=True)
                wheel(self.path)
        self.sdist = self.inputs / "source" / f"{NAME}.tar.gz"
        self.sdist.parent.mkdir()
        source(self.sdist)

    def verify(self):
        return release.inventory("v0.18.0", self.inputs)

    def test_apple_build_default(self):
        config = tomllib.loads((ROOT / "python/pyproject.toml").read_text())
        apple = config["tool"]["maturin"]["target"]["aarch64-apple-darwin"]
        self.assertEqual(apple["macos-deployment-target"], "15.0")

    def test_old_apple_platform(self):
        supported = next(self.inputs.glob("*/*-cp311-abi3-macosx_15_0_arm64.whl"))
        supported.unlink()
        wheel(supported.with_name(supported.name.replace("15_0", "11_0")))
        with self.assertRaisesRegex(ValueError, "macosx_15_0_arm64"):
            self.verify()

    def test_inventory(self):
        expected = self.verify()
        self.assertEqual(len(expected["files"]), 7)
        self.path.parent.rename(self.inputs / "0")
        self.assertEqual(expected, self.verify())
        for path in self.inputs.glob("*/*"):
            backup = self.root / path.name
            path.rename(backup)
            with self.assertRaises(ValueError):
                self.verify()
            backup.rename(path)

    def test_identity(self):
        for kwargs in (
            {"version": "0.18.0+cu13"},
            {"tags": "cp311-abi3-linux_x86_64"},
            {"extra": "Version: 0.18.0\n"},
            {"member": "../bad"},
            {"member": "another.dist-info/METADATA"},
        ):
            wheel(self.path, **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.verify()

    def test_record(self):
        for edit in (
            lambda r: None,
            lambda r: r + r,
            lambda r: r.split(b"\n", 1)[1],
            lambda r: r.rsplit(b"\n", 2)[0],
            lambda r: r.replace(b"RECORD,,", b"RECORD,,0"),
            lambda r: r.replace(b",4\n", b",5\n"),
            lambda r: r.replace(b"sha256=", b"md5="),
            lambda r: r.replace(b"nuvec/__init__", b"nuvec/__other__"),
            lambda r: r + b"extra,,\n",
            lambda r: b'"incomplete',
            lambda r: b"\xff",
            lambda r: b"a" * (release.MAX_METADATA + 1),
        ):
            wheel(self.path, edit_record=edit)
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "RECORD"):
                self.verify()

    def test_native_payload(self):
        for kwargs in (
            {"native": None},
            {"native": b""},
            {"member": "nuvec/_native.abi3.so"},
        ):
            wheel(self.path, **kwargs)
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, "native"),
            ):
                self.verify()

    def test_changed_payload(self):
        wheel(self.path)
        with ZipFile(self.path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        files["nuvec/__init__.py"] = b"oops"
        with ZipFile(self.path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        with self.assertRaisesRegex(ValueError, "RECORD"):
            self.verify()

    def test_retry(self):
        bundle = self.root / "approved"
        original = self.sdist.read_bytes()
        self.sdist.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            release.inventory("v0.18.0", self.inputs, bundle)
        self.assertEqual(list(self.root.iterdir()), [self.inputs])
        self.sdist.write_bytes(original)
        report = release.inventory("v0.18.0", self.inputs, bundle)
        saved = bundle / "inventory.json"
        self.assertEqual(json.loads(saved.read_text()), report)
        with self.assertRaises(FileExistsError):
            release.inventory("v0.18.0", self.inputs, bundle)
        self.assertEqual(json.loads(saved.read_text()), report)

    def test_dependencies(self):
        for bad in (
            "",
            REQUIREMENTS.replace(" ; extra == 'bf16'", ""),
            REQUIREMENTS.replace(">=3.11", ">=3.10"),
            REQUIREMENTS.replace("ml-dtypes>=0.5", "ml-dtypes"),
            REQUIREMENTS.replace(
                "ml-dtypes>=0.5", "ml-dtypes @ https://example.invalid/x"
            ),
            REQUIREMENTS.replace("bf16", "other"),
            REQUIREMENTS.replace("ml-dtypes", "x" * 512),
            REQUIREMENTS + "Requires-Dist: numpy>=1.26\n",
            REQUIREMENTS + "Provides-Extra: bf16\n",
            REQUIREMENTS + "Dynamic: Requires-Dist\n",
            REQUIREMENTS + "broken header\n",
        ):
            wheel(self.path, requirements=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify()

    def test_source_dependencies(self):
        source(self.sdist, requirements=REQUIREMENTS.replace("ml-dtypes", "other"))
        with self.assertRaises(ValueError):
            self.verify()
        for config in (
            CONFIG.replace(b"ml-dtypes", b"other"),
            CONFIG.replace(b"maturin>=1.16", b"other>=1.16"),
            b"bad toml",
            CONFIG + b" " * release.MAX_METADATA,
        ):
            source(self.sdist, config=config)
            with self.subTest(size=len(config)), self.assertRaises(ValueError):
                self.verify()

    def test_archives(self):
        with patch.object(release, "MAX_METADATA", 5), self.assertRaises(ValueError):
            self.verify()
        with patch.object(release, "MAX_MEMBERS", 1), self.assertRaises(ValueError):
            self.verify()
        with patch.object(release, "MAX_BYTES", 10), self.assertRaises(ValueError):
            self.verify()
        for name in ("../extra", f"{NAME}/PKG-INFO", f"{NAME}/link"):
            extra = tarfile.TarInfo(name)
            if name.endswith("/link"):
                extra.type = tarfile.SYMTYPE
            source(self.sdist, extra)
            with self.assertRaises(ValueError):
                self.verify()
        self.sdist.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.verify()

    def test_slots(self):
        dupe = self.inputs / "second" / self.path.name
        dupe.parent.mkdir()
        dupe.write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):
            self.verify()
        dupe.unlink()
        dupe.parent.rmdir()
        for replacement in (
            "linux",
            "manylinux_BAD",
            "manylinux_2_17_x86_64.manylinux_2_17",
        ):
            other = self.path.with_name(
                self.path.name.replace("manylinux_2_35", replacement)
            )
            self.path.rename(other)
            wheel(other)
            with self.assertRaises(ValueError):
                self.verify()
            other.rename(self.path)
        (self.inputs / "extra").touch()
        with self.assertRaises(ValueError):
            self.verify()

    def test_tag_and_producer(self):
        for tag in ("v0.18.1", "v0.18.0-rc.1", "v0.18.0+cu13", "0.18.0"):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                release.inventory(tag, self.inputs)
        extra = self.path.parent / "private.whl"
        extra.touch()
        with self.assertRaises(ValueError):
            self.verify()
        extra.unlink()
        p = self.path.rename(self.root / "original")
        self.path.symlink_to(p)
        with self.assertRaises(ValueError):
            self.verify()

    def test_publisher(self):
        bundle = self.root / "approved"
        result = subprocess.run(
            [
                sys.executable,
                release.__file__,
                "--tag",
                "v0.18.0",
                "--artifacts",
                self.inputs,
                "--bundle",
                bundle,
            ],
            check=True,
            text=True,
            capture_output=True,
        )
        self.assertEqual(json.loads(result.stdout), self.verify())

        digest = hashlib.sha256(result.stdout.encode()).hexdigest()
        code = (
            FLOW.split("name: Verify approved bytes")[1]
            .split("python3 - <<'PYTHON'\n")[1]
            .split("\n          PYTHON")[0]
        )

        def check():
            return subprocess.run(
                [sys.executable, "-c", textwrap.dedent(code)],
                check=False,
                cwd=self.root,
                capture_output=True,
                text=True,
                env={**os.environ, "EXPECTED": digest, "GITHUB_REF_NAME": "v0.18.0"},
            )

        self.assertEqual(check().returncode, 0)
        changed = bundle / "dist" / self.path.name
        original = changed.read_bytes()
        changed.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        self.assertIn(changed.name, check().stderr)
        changed.write_bytes(original)
        extra = bundle / "dist" / "unexpected.whl"
        extra.touch()
        self.assertIn(extra.name, check().stderr)
        extra.unlink()
        changed.write_bytes(b"changed")
        self.assertIn(changed.name, check().stderr)
        (bundle / "inventory.json").write_text("{}")
        self.assertNotEqual(check().returncode, 0)

    def test_release_tags(self):
        step = FLOW.split("id: version\n        run: |\n", 1)[1].split("\n\n", 1)[0]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            checker = root / "scripts/checks/version.py"
            checker.parent.mkdir(parents=True)
            checker.write_text('print("1.2.3")')
            output = root / "output"
            for tag, expected in [
                ("v1.2.3", "false"),
                ("v1.2.3-rc.1", "true"),
                ("v1.2.4", None),
                ("v1.2.3-rc.", None),
                ("v1.2.3-rc.1-extra", None),
                ("v1.2.3-rc.01", None),
            ]:
                for notes in ["## [1.2.3]", "## [1x2x3]", "## [1.2.3]\n## [1.2.3]"]:
                    (root / "CHANGELOG.md").write_text(notes + "\n")
                    output.write_text("")
                    result = subprocess.run(
                        ["bash", "-ec", step],
                        check=False,
                        cwd=root,
                        capture_output=True,
                        env=dict(
                            os.environ, GITHUB_REF_NAME=tag, GITHUB_OUTPUT=str(output)
                        ),
                    )
                    if expected and notes == "## [1.2.3]":
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(
                            output.read_text(),
                            f"version=1.2.3\nprerelease={expected}\n",
                        )
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertEqual(output.read_text(), "")

    @staticmethod
    def job(name):
        body = FLOW.split(f"\n  {name}:\n", 1)[1]
        return re.split(r"\n  [a-z][a-z-]*:\n", body, maxsplit=1)[0]

    def test_job_order(self):
        cargo = self.job("crates")
        self.assertIn("    if: needs.check.outputs.prerelease == 'false'\n", cargo)
        self.assertIn("needs: [check, api, qualified, distributions, manifest]\n", cargo)
        self.assertIn("rust-lang/crates-io-auth-action@", cargo)
        self.assertNotIn("secrets.", FLOW)
        github = self.job("github-release")
        for job in ("check", "api", "qualified", "distributions", "manifest"):
            self.assertIn(f"needs.{job}.result == 'success'", github)
        for job in ("crates", "pypi", "npm"):
            self.assertIn(f"needs.{job}.result", github)
        self.assertIn("--draft", github)

        gate = self.job("distributions")
        self.assertNotIn("write", gate)
        self.assertIn("needs.check.outputs.prerelease", gate)
        publisher = self.job("pypi")
        self.assertIn("needs: [check, python, crates]\n", publisher)
        self.assertIn("prerelease == 'false'", publisher)
        self.assertIn("environment:\n      name: pypi\n", publisher)
        self.assertIn("permissions:\n      id-token: write\n    steps:", publisher)
        self.assertIn("artifact-ids:", publisher)
        self.assertNotIn("actions/checkout", publisher)
        self.assertLess(
            publisher.index("Verify approved bytes"),
            publisher.index("gh-action-pypi-publish"),
        )

    def test_rehearsal(self):
        workflow = (ROOT / ".github/workflows/python.yml").read_text()
        job = workflow.split("\n  distributions:\n")[1]
        self.assertIn("needs: [check, wheel, sdist]", job)
        self.assertIn("jobs.distributions.outputs.artifact", workflow)
        self.assertIn("jobs.distributions.outputs.digest", workflow)
        self.assertIn("if: inputs.release_tag != ''", job)
        self.assertIn("!contains(inputs.release_tag, '-rc.')", job)
        self.assertNotIn("merge-multiple", job)
        self.assertNotIn("id-token", workflow)
        self.assertNotIn("secrets.", workflow)
        self.assertNotIn("publish@", workflow)
        self.assertEqual((FLOW + workflow).count("scripts/python_release.py --tag"), 1)

    def test_approval(self):
        gate = self.job("distributions")
        code = textwrap.dedent(gate.split("run: |")[-1])
        for rc, artifact, digest, ok in (
            ("false", "123", "a" * 64, True),
            ("false", "", "a" * 64, False),
            ("false", "1", "", False),
            ("false", "0", "b" * 64, False),
            ("false", "1", "g" * 64, False),
            ("true", "", "", True),
        ):
            with self.subTest(rc=rc, artifact=artifact, digest=digest):
                result = subprocess.run(
                    ["bash", "-e", "-c", code],
                    capture_output=True,
                    check=False,
                    env={"PRERELEASE": rc, "ARTIFACT": artifact, "DIGEST": digest},
                )
                self.assertEqual(result.returncode == 0, ok)
