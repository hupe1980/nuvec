import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

import nuvec as nv


def run(*args):
    return subprocess.run(
        [sys.executable, "-m", "nuvec", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_installed_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = run()
    report = run("--json")
    assert text.returncode == report.returncode == 0
    data = json.loads(report.stdout)
    assert data["version"] == nv.__version__ and data["check"] is None
    assert data["devices"] == [r._asdict() for r in nv.device_report()]
    for row in data["devices"]:
        assert row["backend"] in text.stdout and row["status"] in text.stdout
        if row["action"]:
            assert row["action"] in text.stdout


def test_installed_check():
    cpu = run("--check", "cpu", "--json")
    assert cpu.returncode == 0
    assert json.loads(cpu.stdout)["check"] == {"backend": "cpu", "status": "passed"}
    for report in nv.device_report():
        if not report.is_ready:
            result = run("--check", report.backend, "--json")
            assert result.returncode == 1
            assert json.loads(result.stdout)["check"]["status"] == "unavailable"
            assert report.action in result.stdout


@pytest.mark.parametrize("args", [("--check", "gpu"), ("--ch", "cpu"), ("--check",)])
def test_invalid_selector(args):
    result = run(*args)
    assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize(
    "device,value",
    [
        ("metal", 11),
        ("cpu", 0),
        *[
            ("cpu", exc("private"))
            for exc in (RuntimeError, ValueError, MemoryError, OSError, TypeError)
        ],
    ],
)
def test_execution_failure(monkeypatch, capsys, device, value):
    from nuvec.__main__ import main

    previous = nv.current_device()
    output = Mock(device=device)
    if isinstance(value, Exception):
        output.item.side_effect = value
    else:
        output.item.return_value = value
    monkeypatch.setattr(nv.Array, "__matmul__", lambda *_: output)
    assert main(["--check", "cpu", "--json"]) == 1
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert json.loads(raw)["check"]["status"] == "failed"
    assert nv.current_device() == previous


def test_packed_check():
    for report in nv.device_report():
        result = run("--check", report.backend, "--workload", "packed", "--json")
        assert result.returncode == (0 if report.is_ready else 1)
        assert json.loads(result.stdout)["check"] == {
            "backend": report.backend,
            "workload": "packed",
            "status": "passed" if report.is_ready else "unavailable",
        }
    assert "packed" in run("--check", "cpu", "--workload", "packed").stdout


@pytest.mark.parametrize(
    "args", [("--workload", "packed"), ("--check", "cpu", "--workload", "bad")]
)
def test_bad_workload(args):
    result = run(*args)
    assert result.returncode == 2 and not result.stdout


def test_packed_failure(monkeypatch, capsys):
    import nuvec.__main__ as cli

    previous = nv.current_device()
    monkeypatch.setattr(cli, "quantized_matmul", Mock(side_effect=RuntimeError("private")))
    assert cli.main(["--check", "cpu", "--workload", "packed", "--json"]) == 1
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert json.loads(raw)["check"]["status"] == "failed"
    assert nv.current_device() == previous
