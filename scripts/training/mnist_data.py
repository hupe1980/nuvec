"""The four uncompressed MNIST files shared by the Rust and MLX examples."""

import gzip
import hashlib
import io
import tempfile
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "target/mnist"
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
CHECKS = {
    "train-images-idx3-ubyte": (
        47040016,
        "ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db",
    ),
    "train-labels-idx1-ubyte": (
        60008,
        "65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5",
    ),
    "t10k-images-idx3-ubyte": (
        7840016,
        "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    ),
    "t10k-labels-idx1-ubyte": (
        10008,
        "ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2",
    ),
}
FILES = tuple(CHECKS)


def ensure(target: Path, size: int, digest: str) -> None:
    if target.exists():
        if target.is_file() and target.stat().st_size == size:
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                    return
        raise ValueError(f"invalid MNIST cache file, remove {target} and retry")

    with urllib.request.urlopen(MIRROR + target.name + ".gz", timeout=30) as response:
        compressed = response.read(size + 1)
    if len(compressed) > size:
        raise ValueError(f"oversized MNIST download for {target.name}")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as archive:
        raw = archive.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"invalid MNIST download for {target.name}")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.write_bytes(raw)
        staged.replace(target)


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, check in CHECKS.items():
        ensure(DATA / name, *check)
