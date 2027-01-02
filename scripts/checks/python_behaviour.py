"""Evaluate the same expressions in MLX (pinned: mlx==0.33.0) and nuvec and compare them.

`python_behaviour.txt` holds one expression per line; `;;` separates statements before it.
`mx`, `nn`, `opt` and `ut` are the library's modules. Values, types and shapes must agree, and
an error must be caught by what catches MLX's. A line that may differ ends with `## reason`; it fails when it no
longer differs, so the list stays true.

Usage: `python scripts/checks/python_behaviour.py [--cpu] [text]` in an environment with
both packages; `text` selects the lines that contain it.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import math
import os
import pickle
import sys
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

LINES = Path(__file__).with_suffix(".txt").resolve()


def modules(library: str) -> dict[str, Any]:
    names = {"mx": ".core" if library == "mlx" else "", "nn": ".nn"}
    names |= {"opt": ".optimizers", "ut": ".utils"}
    found = {name: import_module(library + path) for name, path in names.items()}
    return found | {"np": np, "pickle": pickle, "copy": copy}


def describe(value: Any, mx: Any) -> Any:
    """`value` in types both libraries share."""
    if isinstance(value, mx.array):
        host = np.array(
            value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
        )
        return ("array", str(value.dtype).split(".")[-1], host)
    if isinstance(value, dict):
        return {key: describe(item, mx) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, *(describe(item, mx) for item in value))
    if isinstance(value, (bool, int, float, complex, np.ndarray)):
        return value
    return (
        type(value).__name__,
        repr(value).replace("mlx.core.", "").replace("nuvec.", ""),
    )


@dataclass
class Failure:
    """An error: its class and what that inherits from."""

    classes: list[str]


def evaluate(line: str, library: dict[str, Any]) -> Any:
    *statements, last = line.split(";;")
    scope = dict(library)
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        try:
            library["mx"].random.seed(0)
            for statement in statements:
                exec(statement.strip(), scope)  # noqa: S102
            value = describe(eval(last.strip(), scope), library["mx"])
        except Exception as error:  # noqa: BLE001
            return Failure([c.__name__ for c in type(error).__mro__[:-2]])
    return (value, printed.getvalue())


def same(a: Any, b: Any) -> bool:
    """Whether nuvec's `b` stands for MLX's `a`."""
    if isinstance(a, Failure) and isinstance(b, Failure):
        return a.classes[0] in b.classes
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype.kind not in "fc":
            return bool(np.array_equal(a, b))
        loose = a.dtype == np.float16
        return bool(
            np.allclose(a, b, rtol=2e-3 if loose else 1e-4, atol=1e-5, equal_nan=True)
        )
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-5) or (
            math.isnan(a) and math.isnan(b)
        )
    return bool(a == b)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("text", nargs="?", default="")
    args = parser.parse_args()
    libraries = [modules("mlx"), modules("nuvec")]
    if args.cpu:
        for library in libraries:
            library["mx"].set_default_device(library["mx"].cpu)
    lines = [line for line in LINES.read_text().splitlines() if line and line[0] != "#"]
    wrong = known = 0
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        for line in lines:
            if args.text not in line:
                continue
            source, _, reason = line.partition(" ## ")
            mlx, nuvec = (evaluate(source, library) for library in libraries)
            if same(mlx, nuvec) != bool(reason):
                known += bool(reason)
                continue
            wrong += 1
            print(f"{source}\n  mlx    {mlx}\n  nuvec  {nuvec}")
            if reason:
                print(f"  no longer differs: {reason}")
        os.chdir("/")
    print(f"{len(lines)} expressions, {known} known differences, {wrong} failed")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main())
