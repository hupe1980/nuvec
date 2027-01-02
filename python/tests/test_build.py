"""`build_id` names the installed code, not its place or version."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import nuvec as mx


def of(place: Path) -> str:
    """The id of the copy of the package in `place`, from a process of its own."""
    code = "import sys; sys.path.insert(0, sys.argv[1]); import nuvec; "
    code += "assert nuvec.__file__.startswith(sys.argv[1]); print(nuvec.build_id())"
    run = [sys.executable, "-I", "-B", "-c", code, str(place)]
    return subprocess.run(run, check=True, capture_output=True, text=True).stdout.strip()


def test_the_id_follows_the_code(tmp_path: Path) -> None:
    own = mx.build_id()
    assert len(own) == 64 and own == mx.build_id()
    package = tmp_path.resolve() / "nuvec"
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(Path(mx.__file__).parent, package, ignore=ignore)
    assert of(package.parent) == own
    lm = package / "lm.py"
    text = lm.read_text()
    lm.write_text(text + "\n# edited\n")
    assert of(package.parent) != own
    lm.write_text(text)
    assert of(package.parent) == own


@pytest.mark.parametrize(
    "use",
    [
        "",
        "nuvec.build_id()",
        "nuvec.eval(nuvec.random.state)",
        "nuvec.eval(nuvec.random.uniform(shape=(8,)), nuvec.array([1.0]) * 2)",
    ],
)
def test_a_process_ends_cleanly(use: str) -> None:
    run = [sys.executable, "-c", f"import nuvec; {use}"]
    done = subprocess.run(run, check=False, capture_output=True, text=True)
    assert (done.returncode, done.stderr) == (0, "")
