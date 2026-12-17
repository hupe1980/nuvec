"""Offline release rehearsal. Run with the dependencies of python_release.py."""

import hashlib
import io
import json
import os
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

ROOT = Path(__file__).resolve().parents[2]
FLOW = (ROOT / ".github/workflows/release.yml").read_text()
NAME = "nuvec-0.18.0"


def wheel(path, version="0.18.0", tags=None, extra="", member=None):
    with ZipFile(path, "w") as archive:
        archive.writestr(
            f"{NAME}.dist-info/METADATA", f"Name: nuvec\nVersion: {version}\n{extra}"
        )
        tag = tags or path.name[len(NAME) + 1 : -4]
        archive.writestr(f"{NAME}.dist-info/WHEEL", f"Tag: {tag}\n")
        if member:
            archive.writestr(member, "x")


def source(path, extra=None):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in [
            ("PKG-INFO", b"Name: nuvec\nVersion: 0.18.0\n"),
            ("pyproject.toml", b""),
        ]:
            entry = tarfile.TarInfo(f"{NAME}/{name}")
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
        if extra:
            archive.addfile(extra)


class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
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

    def test_job_order(self):
        gate = FLOW.split("\n  distributions:\n")[1].split("\n  publish:\n")[0]
        self.assertNotIn("write", gate)
        self.assertIn("needs.check.outputs.prerelease", gate)
        self.assertIn("needs: [check, api, python, distributions]", FLOW)
        publisher = FLOW.split("\n  pypi:\n")[1].split("\n  github-release:\n")[0]
        self.assertIn("prerelease == 'false'", publisher)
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
        gate = FLOW.split("\n  distributions:\n")[1].split("\n  publish:\n")[0]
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
