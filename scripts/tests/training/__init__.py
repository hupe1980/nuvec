import os
import shutil
import subprocess
from functools import cache
from pathlib import Path


@cache
def wasm_available():
    if not all(shutil.which(exe) for exe in ("rustc", "node")):
        return False
    try:
        libdir = subprocess.run(
            ["rustc", "--print", "target-libdir", "--target=wasm32-unknown-unknown"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            env={**os.environ, "RUSTUP_AUTO_INSTALL": "0"},
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return libdir.returncode == 0 and any(Path(libdir.stdout.strip()).glob("libcore-*.rlib"))
