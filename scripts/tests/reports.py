"""Fixtures for testing report validators."""

import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path


def changed(record, keys, value):
    """Replace one nested field in a private copy of a JSON record."""
    result = parent = deepcopy(record)
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = value
    return result


def check_oversize(script, limit, *flags):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "oversize.json"
        with path.open("wb") as stream:
            stream.truncate(limit + 1)
        return subprocess.run(
            [sys.executable, *flags, script, "check", path],
            check=False, capture_output=True, text=True, timeout=30,
        )
