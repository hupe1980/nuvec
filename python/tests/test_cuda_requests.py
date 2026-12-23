"""Check the CUDA benchmark's timing model without requiring hardware."""

from pathlib import Path
from runpy import run_path

import pytest

bench = run_path(str(Path(__file__).parents[1] / "benchmarks" / "cuda_requests.py"))


@pytest.mark.parametrize("cap", [1, 4])
def test_backlog_keeps_original_deadlines(cap):
    now = 0
    batches = []

    def serve(first, end):
        nonlocal now
        batches.append((first, end))
        now += 1000

    def wake(seconds):
        nonlocal now
        now += round(seconds * 1e9) + 10

    result = bench["replay"](
        [0, 100, 1000, 1000, 1000, 1000, 9000], cap, 1, serve, lambda: now, wake
    )
    assert result["requests"] == 7
    assert result["wakes"] == 1
    assert result["wake_p95_us"] == 0.01
    assert result["misses"] == (6 if cap == 1 else 3)
    assert result["batches"] == (7 if cap == 1 else 4)
    if cap == 4:
        assert batches == [(0, 1), (1, 5), (5, 6), (6, 7)]
        assert result["p50_us"] == 1
        assert result["wait_p50_us"] == 0
        assert result["service_p95_us"] == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--rate", "99"],
        ["--rate", "1000001"],
        ["--rate", "100", "--deadline-us", "0"],
        ["--rate", "100", "--deadline-us", "1000001"],
        ["--deadline-us", "100"],
    ],
)
def test_invalid_load(args):
    with pytest.raises(SystemExit) as exc:
        bench["options"](args)
    assert exc.value.code == 2


def test_reproducible_schedule():
    arrivals = bench["schedule"](8000)
    assert len(arrivals) == 1000
    assert arrivals == sorted(arrivals) == bench["schedule"](8000)
    assert arrivals != bench["schedule"](4000)


def test_replay_stops_on_failed_request():
    def fail(first, end):
        raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        bench["replay"]([0, 1000], 4, 1, fail, lambda: 0)


def test_device_checks(monkeypatch):
    from types import SimpleNamespace

    initial = SimpleNamespace(active_bytes=42, kernel_launches=1)
    monkeypatch.setattr(bench["nv"], "cuda_stats", lambda: initial)
    with pytest.raises(RuntimeError, match="No CUDA launches"):
        bench["check_device"](initial)
    with pytest.raises(RuntimeError, match="storage changed"):
        bench["check_device"](SimpleNamespace(active_bytes=41, kernel_launches=0))


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"1",
        b"0\n\n",
        b"0\n-1",
        b"0\n1.5",
        b"0\n+1",
        b"0\n 1",
        b"0\n\xff",
        b"0\n10000001",
        b"0\n10000000\n1",
        b"0\n" * 4097,
        b"0" * 65537,
    ],
)
def test_bad_intervals(data, tmp_path, capsys):
    path = tmp_path / "private.txt"
    path.write_bytes(data)
    with pytest.raises(SystemExit) as exc:
        bench["options"](["--intervals-us", str(path)])
    assert exc.value.code == 2
    assert str(path) not in capsys.readouterr().err


def test_interval_limits(tmp_path):
    path = tmp_path / "gaps"
    args = ["--intervals-us", str(path)]
    with pytest.raises(SystemExit):
        bench["options"](args)
    path.write_bytes(b"0")
    for invalid in [args + ["--rate", "500"], ["--input-mode", "host"]]:
        with pytest.raises(SystemExit):
            bench["options"](invalid)
    path.write_bytes(b"0" * 65536)
    assert bench["options"](args).arrivals == [0]
    path.write_bytes(b"0\r\n" * 4095 + b"10000000")
    assert bench["options"](args).arrivals == [0] * 4095 + [10**10]


def test_timed_preparation():
    now = 0

    def serve(first, end):
        nonlocal now
        now += 1000
        return 250

    report = bench["replay"]([0] * 5, 4, 1, serve, lambda: now)
    assert report["misses"] == 1
    assert report["preparation_p50_us"] == 0.25
    assert report["service_p95_us"] == 0.75
    assert report["p95_us"] == 1.8


@pytest.mark.parametrize("count", [1, 5])
def test_same_synthetic_outputs_for_both_modes(monkeypatch, count):
    from itertools import count as counter
    from types import SimpleNamespace

    launches = counter()
    monkeypatch.setattr(
        bench["nv"],
        "cuda_stats",
        lambda: SimpleNamespace(active_bytes=0, kernel_launches=next(launches)),
    )
    with bench["_use"]("cpu"):
        for mode in ("host", "resident"):
            rows = list(bench["compare"]([0] * count, 500, mode))
            assert [r["cap"] for r in rows] == [1, 4, 4, 1]
            assert all(r["requests"] == count and r["input_mode"] == mode for r in rows)
            assert all(r["schedule"] == "supplied" for r in rows)
            assert rows[1]["batches"] == (count + 3) // 4
        monkeypatch.setattr(bench["nv"], "maximum", lambda x, _: x)
        with pytest.raises(AssertionError):
            next(bench["compare"]([0], 500, "host"))
