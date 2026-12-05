"""Git and host identity shared by nuvec's offline measurement tools."""

from __future__ import annotations

import gzip
import hashlib
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_driver(expected: str, temporary: Path) -> Path:
    """Resolve the exact benchmark worker used in a stored reference measurement."""
    live = ROOT / "scripts/bench_parity.py"
    if digest(live) == expected:
        return live
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("invalid benchmark driver SHA-256")
    archive = ROOT / "scripts/fixtures/qualification" / f"bench_parity-{expected}.py.gz"
    if not archive.is_file():
        raise ValueError(f"original benchmark driver {expected} unavailable")
    source = gzip.decompress(archive.read_bytes())
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("archived benchmark driver digest differs")
    worker = temporary / "bench_parity.py"
    worker.write_bytes(source)
    (temporary / "release_evidence.py").symlink_to(Path(__file__).resolve())
    return worker


def commit(ref: str, root: Path = ROOT) -> str:
    result = subprocess.run(["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
                            cwd=root, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"unavailable Git revision: {ref}")
    return result.stdout.strip()


def release_commit(tag: str, root: Path = ROOT) -> str:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError(f"expected a release tag such as v0.16.0, got {tag!r}")
    return commit("refs/tags/" + tag, root)


def previous_release(candidate: str, root: Path = ROOT) -> str:
    parent = commit(candidate, root) + "^1"
    result = subprocess.run(["git", "describe", "--first-parent", "--abbrev=0", "--tags",
                             "--match", "v[0-9]*", parent], cwd=root, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"no prior release for {candidate}, pass --baseline or --no-baseline")
    return result.stdout.strip()


@contextmanager
def checkout(ref: str | None, root: Path = ROOT):
    """Use a private clean tree for an explicitly selected revision."""
    if not ref:
        yield root
        return
    sha = commit(ref, root)
    with tempfile.TemporaryDirectory(prefix="nuvec-revision-") as directory:
        tree = Path(directory) / "src"
        subprocess.run(["git", "worktree", "add", "--quiet", "--detach", tree, sha],
                       cwd=root, check=True)
        try:
            yield tree
        finally:
            subprocess.run(["git", "worktree", "remove", "--force", tree], cwd=root, check=True)
