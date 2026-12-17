"""Negative controls for comparison of completed calls."""

import runpy
from pathlib import Path

import numpy as np
import pytest

probe = runpy.run_path(str(Path(__file__).parents[1] / "benchmarks" / "gradient_cost.py"))
compare = probe["compare"]


def trials():
    return [
        {
            "session": "local",
            "device": "cpu",
            "host": "test",
            "driver": "fixture",
            "length": 4096,
            "contrast": "candidate-mode",
            "arm": arm,
            "pair": pair,
            "position": "A" if ns == 10 else "B",
            "order": "AB" if pair % 2 else "BA",
            "version": "test",
            "build": "test",
            "checked": True,
            "samples": [100] + [ns] * (probe["COUNT"] - 1),
        }
        for pair in range(1, 7)
        for arm, ns in zip(probe["CONTRASTS"]["candidate-mode"], (10, 5), strict=True)
    ]


def test_prefix_and_order():
    rows = trials()
    report = compare(rows)
    assert report[1]["winner"] is None
    assert report[10]["pairs"][0] == [190, 145]
    assert report["warm"]["winner"] == "candidate-compiled-flat"
    for r in rows:
        if r["order"] == "BA":
            r["samples"] = [5] * len(r["samples"])
    assert compare(rows)["warm"]["winner"] is None


def test_reject_invalid_trials(tmp_path):
    p = tmp_path / "big"
    p.write_bytes(b" " * 131073)
    with pytest.raises(ValueError, match="oversized"):
        probe["load"](p)
    rows = trials()
    with pytest.raises(ValueError, match="six pairs"):
        compare(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        compare([*rows[:-1], rows[0]])
    for field, value in [
        ("device", "metal"),
        ("build", "other"),
        ("samples", [1]),
        ("samples", [0] * probe["COUNT"]),
        ("checked", False),
    ]:
        with pytest.raises(ValueError):
            compare([*rows[:-1], {**rows[-1], field: value}])


def test_wrong_gradient():
    with pytest.raises(ValueError, match="output 1 at 0"):
        probe["check"]([np.array(2, np.float32), np.zeros(1, np.float32)], 1, False)


def test_no_advice_at_threshold():
    rows = trials()
    for r in rows:
        r["samples"] = [100 if r["position"] == "A" else 97] * probe["COUNT"]
    assert compare(rows)["warm"]["winner"] is None
    rows[0]["position"] = "B"
    with pytest.raises(ValueError, match="position"):
        compare(rows)
