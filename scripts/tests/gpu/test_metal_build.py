"""Run the Metal build script without needing an Apple compiler."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.tests import ROOT

KERNELS = ROOT / "crates/nuvec-kernels"


@unittest.skipUnless(shutil.which("cargo") and shutil.which("rustc"), "requires Rust")
class BuildInputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.pkg = self.root / "current package"
        self.shaders = self.pkg / "src/metal"
        self.shaders.mkdir(parents=True)
        for file in ("build.rs", "src/contracted.rs"):
            shutil.copyfile(KERNELS / file, self.pkg / file)
        (self.shaders / "common.h").write_text("// original")
        self.env = {
            **os.environ,
            "NUVEC_METALLIB": "off",
            "NUVEC_REQUIRE_METALLIB": "0",
        }
        self.env.pop("DOCS_RS", None)

    def run_script(self, *, metal):
        origin = str(self.root / "other")
        binary = self.root / "build-script"
        features = ["--cfg", 'feature="metal"'] if metal else []
        subprocess.run(
            ["rustc", "--edition=2024", *features, self.pkg / "build.rs", "-o", binary],
            env={**self.env, "CARGO_MANIFEST_DIR": origin},
            check=True,
            timeout=60,
        )
        return subprocess.check_output(
            [binary],
            cwd=self.pkg,
            text=True,
            timeout=10,
            env={
                **self.env,
                "CARGO_MANIFEST_DIR": str(self.pkg),
                "CARGO_CFG_TARGET_OS": "macos",
                "OUT_DIR": str(self.root),
            },
        )

    def test_disabled_skips_shaders(self):
        shutil.rmtree(self.shaders)
        output = self.run_script(metal=False)
        self.assertIn('nuvec_metallib="unavailable"', output)
        for name in ("sources.rs", "nax_sources.rs"):
            self.assertEqual((self.root / name).read_text(), "&[]")

    def test_reused_script(self):
        output = self.run_script(metal=True)
        for path in ("src/metal", "src/contracted.rs"):
            self.assertIn(f"cargo::rerun-if-changed={path}", output.splitlines())
        self.assertIn("separate target directories", output)
        self.assertNotIn(str(self.root), output)
        self.assertIn(
            str(self.shaders / "common.h"), (self.root / "sources.rs").read_text()
        )

    def test_incremental_header(self):
        manifest = self.pkg / "Cargo.toml"
        manifest.write_text(
            '[package]\nname="shader-test"\nversion="0.0.1"\nedition="2024"\n[features]\ndefault=["metal"]\nmetal=[]\n'
        )
        (self.pkg / "src/lib.rs").touch()

        def fresh():
            output = subprocess.check_output(
                [
                    "cargo",
                    "check",
                    "--offline",
                    "--message-format=json",
                    "--manifest-path",
                    manifest,
                    "--target-dir",
                    self.root / "target",
                ],
                text=True,
                env=self.env,
                timeout=60,
                stderr=subprocess.STDOUT,
            )
            self.assertNotIn("separate target directories", output)
            return next(
                row["fresh"]
                for line in output.splitlines()
                if line.startswith("{")
                and (row := json.loads(line)).get("reason") == "compiler-artifact"
                and "lib" in row["target"]["kind"]
            )

        self.assertFalse(fresh())
        self.assertTrue(fresh())
        (self.shaders / "common.h").write_text("// edited")
        self.assertFalse(fresh())
        self.assertTrue(fresh())
