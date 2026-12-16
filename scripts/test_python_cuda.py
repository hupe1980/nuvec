"""Offline rejection tests for CUDA artifact qualification."""

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class WheelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wheel = (
            self.root / "nuvec-0.18.0+cu13-cp311-abi3-manylinux_2_28_x86_64.whl"
        )
        self.wheel.write_bytes(b"fixture")
        self.digest = hashlib.sha256(b"fixture").hexdigest()
        self.work = self.root / "work"
        self.work.mkdir()
        for name in ("python3", "nvidia-smi"):
            self.stub(name)

    def stub(self, name):
        path = self.root / name
        path.write_text("#!/bin/sh\necho unexpected-execution >&2\nexit 42\n")
        path.chmod(0o755)

    def reject(self, reason, *args):
        process = subprocess.run(
            [
                "bash",
                Path(__file__).resolve().parents[1] / "python/check-cuda.sh",
                *args,
            ],
            env={
                **os.environ,
                "PATH": f"{self.root}:{os.environ['PATH']}",
                "TMPDIR": str(self.work),
            },
            cwd=self.root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertNotIn("unexpected-execution", process.stderr)
        self.assertIn(reason, process.stderr)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_private_stage(self):
        import tomllib

        repo = Path(__file__).resolve().parents[1]
        stage = self.root / "build"
        sources = [Path(p) for p in ("Cargo.toml", "Cargo.lock", "python/Cargo.toml")]
        before = [(repo / p).read_bytes() for p in sources]
        subprocess.run(
            ["bash", repo / "python/stage-cuda.sh", stage],
            cwd=self.root,
            check=True,
            timeout=10,
        )
        self.assertEqual(before, [(repo / p).read_bytes() for p in sources])
        version = tomllib.loads(before[0].decode())["workspace"]["package"]["version"]
        package = tomllib.loads((stage / sources[2]).read_text())["package"]
        self.assertEqual(package["version"], version + "+cu13")
        lock = tomllib.loads(before[1].decode())
        (entry,) = [p for p in lock["package"] if p["name"] == "nuvec-python"]
        entry["version"] = version + "+cu13"
        self.assertEqual(tomllib.loads((stage / sources[1]).read_text()), lock)

    def test_private_label(self):
        for label in ("", "+cu12", "+cu13.extra", "+cu130", "+cpu"):
            path = self.root / self.wheel.name.replace("+cu13", label)
            path.write_bytes(b"fixture")
            self.reject("+cu13", "--driver-only", path, self.digest)

    def test_digest(self):
        for bad in ("0" * 64, "", self.digest + "\nextra"):
            self.reject("SHA-256", "--driver-only", self.wheel.name, bad)

    def test_native_tag(self):
        native = self.wheel.rename(
            self.root / self.wheel.name.replace("manylinux_2_28", "linux")
        )
        self.reject("manylinux", "--driver-only", native, self.digest)

    def test_newer_glibc(self):
        newer = self.wheel.rename(self.root / self.wheel.name.replace("2_28", "2_39"))
        self.reject("manylinux_2_28", "--driver-only", newer, self.digest)

    def test_toolkit(self):
        self.stub("tileiras")
        self.reject("toolkit", "--driver-only", self.wheel.name, self.digest)

    def test_missing_arguments(self):
        self.reject("usage", "--driver-only")

    def test_existing_destination(self):
        self.reject("new output directory", "--output", self.root)
        self.assertEqual(self.wheel.read_bytes(), b"fixture")

    def test_symlink(self):
        alias = self.root / self.wheel.name.replace("0.18.0", "0.19.0")
        alias.symlink_to(self.wheel)
        self.reject("regular wheel file", "--driver-only", alias, self.digest)

    def test_environment_failure_cleanup(self):
        (self.root / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n")
        (self.root / "python3").write_text(
            "#!/bin/sh\necho 'venv creation failed' >&2\nexit 1\n"
        )
        self.reject("venv creation failed", "--output", "new-output")
        self.assertFalse((self.root / "new-output").exists())

    def test_no_driver_requires_verified_bytes(self):
        self.reject("usage", "--no-driver", self.wheel)
        self.reject("SHA-256", "--no-driver", self.wheel, "0" * 64)

    def test_no_driver_does_not_run_nvidia_smi(self):
        (self.root / "python3").write_text(
            "#!/bin/sh\necho 'creating venv' >&2\nexit 1\n"
        )
        self.reject("creating venv", "--no-driver", self.wheel, self.digest)
