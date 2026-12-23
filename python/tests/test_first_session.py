"""Simulated first sessions against an installed wheel, with a fresh process per command."""

import json
import subprocess
import sys

import pytest

import nuvec as nv
from nuvec import _native

# Keep the calculation identical to the Python quickstart.
CALCULATION = """import nuvec as nv

with nv.stream(nv.cpu):
    step = nv.value_and_grad(lambda x, y: x * y, argnums=(0, 1))
    value, (dx, dy) = step(nv.array(2.0), nv.array(3.0))
    nv.eval(value, dx, dy)
    print(value.item(), dx.item(), dy.item())  # 6.0 3.0 2.0
"""


@pytest.mark.parametrize("start", ["discover", "unavailable", "missing", "optional", "json"])
def test_first_session(start, tmp_path):
    def run(*args, code=0):
        proc = subprocess.run(
            [sys.executable, "-I", *args],
            check=False,
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert proc.returncode == code, (proc.stdout, proc.stderr)
        return proc.stderr if code == 2 else proc.stdout

    cli = ("-m", "nuvec")
    packed = ("--workload", "packed")
    retry = "python -m nuvec --check cpu --workload packed"
    if start == "discover":
        report = run(*cli)
        backend = _native._current_backend()
        assert f"python -m nuvec --check {backend}" in report
        assert "FP32 matmul passed" in run(*cli, "--check", backend)
    elif start == "unavailable":
        absent = next(r.backend for r in nv.device_report() if not r.is_ready)
        report = run(*cli, "--check", absent, *packed, code=1)
        assert "unavailable" in report and retry in report and "passed" not in report
    elif start == "missing":
        assert retry in run(*cli, *packed, code=2)
    elif start == "optional":
        args = (*cli, "--check", "cpu", "--workload", "bf16")
        assert "BF16 cast passed" in run(*args)
    else:
        info = json.loads(run(*cli, "--json"))
        assert info["check"] is None
        assert [r["backend"] for r in info["devices"] if r["selected"]] == [
            _native._current_backend()
        ]
        check = json.loads(run(*cli, "--check", "cpu", *packed, "--json"))
        assert check["devices"] == info["devices"]
        assert check["check"] == {"backend": "cpu", "status": "passed", "workload": "packed"}

    # Use fixed arguments even when the CLI suggests the command.
    success = run(*cli, "--check", "cpu", *packed)
    assert "packed 4-bit product passed" in success and "model" in success
    script = "import nuvec as nv\nbefore = nv.default_device()\n" + CALCULATION
    script += "assert nv.default_device() == before\n"
    assert run("-c", script).strip() == "6.0 3.0 2.0"
