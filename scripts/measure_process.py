"""Measure one benchmark child without including its compiler or previous runs."""

import json
import os
import subprocess
import sys
import tempfile


def build(package, kind, name, *options):
    """Ask Cargo for the release executable, respecting CARGO_TARGET_DIR."""
    command = [
        "cargo",
        "build",
        "--release",
        "-p",
        package,
        kind,
        name,
        "--message-format=json-render-diagnostics",
        *options,
    ]
    result = subprocess.check_output(command, text=True)
    return next(
        obj["executable"]
        for obj in map(json.loads, result.splitlines())
        if obj.get("executable") and obj["target"]["name"] == name
    )


def measure(command, **env):
    """Return stdout and peak resident size in decimal MB on macOS and Linux."""
    with (
        tempfile.TemporaryFile("w+") as output,
        subprocess.Popen(command, stdout=output, env={**os.environ, **env}) as child,
    ):
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        output.seek(0)
        return output.read().strip(), usage.ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        ) / 1e6
