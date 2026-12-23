import json
import subprocess
import sys
from unittest.mock import MagicMock, Mock

import pytest

import nuvec as nv
from nuvec import _native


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
        ("int", 11),
        ("cpu", 0),
        *[
            ("cpu", exc("private"))
            for exc in (RuntimeError, ValueError, MemoryError, OSError, TypeError)
        ],
    ],
)
def test_execution_failure(monkeypatch, capsys, device, value):
    from nuvec.__main__ import main

    previous = _native._current_backend()
    output = Mock(shape=(1, 1), dtype=nv.float32 if device == "cpu" else nv.int32)
    if isinstance(value, Exception):
        output.item.side_effect = value
    else:
        output.item.return_value = value
    operand = MagicMock()
    operand.__matmul__.return_value = output
    monkeypatch.setattr("nuvec.__main__.array", lambda *_, **__: operand)
    assert main(["--check", "cpu", "--json"]) == 1
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert json.loads(raw)["check"]["status"] == "failed"
    assert _native._current_backend() == previous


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

    previous = _native._current_backend()
    monkeypatch.setattr(cli, "quantized_matmul", Mock(side_effect=RuntimeError("private")))
    assert cli.main(["--check", "cpu", "--workload", "packed", "--json"]) == 1
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert json.loads(raw)["check"]["status"] == "failed"
    assert _native._current_backend() == previous


@pytest.mark.parametrize("mutation", ["reversed", "groups", "words"])
def test_layout_failure(monkeypatch, capsys, mutation):
    import nuvec.__main__ as cli

    def corrupt(x, w, scales, biases):
        words = w.tolist()[0]
        if mutation == "reversed":
            words = [int(f"{w:08x}"[::-1], 16) for w in words]
        elif mutation == "groups":
            words = words[8:] + words[:8]
        else:
            words[0], words[1] = words[1], words[0]
        return nv.quantized_matmul(x, nv.array([words], dtype=nv.uint32), scales, biases)

    monkeypatch.setattr(cli, "quantized_matmul", corrupt)
    assert cli.main(["--check", "cpu", "--workload", "packed", "--json"]) == 1
    check = json.loads(capsys.readouterr().out)["check"]
    assert check["reason"] == "value"
    assert "--check cpu" in check["action"] and "--workload packed" not in check["action"]


@pytest.mark.parametrize("reason", ["shape", "dtype", "execution"])
def test_packed_reason(monkeypatch, capsys, reason):
    import nuvec.__main__ as cli

    output = Mock(shape=(1, 1), dtype=nv.float32)
    output.item.return_value = 29932
    if reason == "execution":
        output.item.side_effect = RuntimeError("private")
    else:
        setattr(output, reason, "private")
    monkeypatch.setattr(cli, "quantized_matmul", lambda *_: output)
    assert cli.main(["--check", "cpu", "--workload", "packed"]) == 1
    text = capsys.readouterr().out
    assert reason in text and "private" not in text


def test_unavailable_never_runs_fallback(monkeypatch, capsys):
    import nuvec.__main__ as cli

    verify = Mock(side_effect=AssertionError("unexpected computation"))
    monkeypatch.setattr(cli, "_verify", verify)
    cpu, metal, cuda = nv.device_report()
    cuda = cuda._replace(status="not_built", selected=False)
    monkeypatch.setattr(cli, "device_report", lambda: (cpu, metal, cuda))
    for workload in ("matmul", "packed", "bf16"):
        args = ["--check", "cuda", "--workload", workload]
        assert cli.main(args) == 1
        assert f"Try python -m nuvec --check cpu --workload {workload}" in capsys.readouterr().out
        assert cli.main([*args, "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["check"] == {
            "backend": "cuda",
            "workload": workload,
            "status": "unavailable",
        }
    cpu = cpu._replace(status="unsupported", selected=False)
    metal = metal._replace(status="not_built", selected=False)
    assert cli.main(["--check", "cuda"]) == 1
    assert "Try python" not in capsys.readouterr().out
    assert cli.main([]) == 0
    assert "Try python" not in capsys.readouterr().out
    verify.assert_not_called()


def test_model_requires_device_and_excludes_other_workloads():
    for args in [(), ("--check", "cpu", "--workload", "packed")]:
        result = run("--model", "unused", *args)
        assert result.returncode == 2 and not result.stdout


def test_model_check_redacts_source(tmp_path):
    result = run("--check", "cpu", "--model", str(tmp_path / "secret-path"), "--json")
    assert result.returncode == 1
    assert "secret-path" not in result.stdout + result.stderr
    check = json.loads(result.stdout)["check"]
    assert check["reason"] == "checkpoint" and check["status"] == "failed"


def test_model_metadata_does_not_prove_generation(monkeypatch, capsys):
    from nuvec import __main__ as cli

    model = Mock()
    model.generate.side_effect = ValueError("private payload")
    monkeypatch.setattr(nv.lm, "LocalModel", Mock(return_value=model))
    monkeypatch.setattr(nv.lm, "inspect", Mock(return_value=Mock(text="Ready")))
    previous = _native._current_backend()
    assert cli.main(["--check", "cpu", "--model", "private", "--json"]) == 1
    output = capsys.readouterr().out
    assert "private" not in output
    assert json.loads(output)["check"]["reason"] == "generation"
    assert _native._current_backend() == previous
