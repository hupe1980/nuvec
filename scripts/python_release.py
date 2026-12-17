# /// script
# requires-python = ">=3.11"
# dependencies = ["packaging==26.4"]
# ///
"""Verify one public Python release from unmerged CI artifacts, without installing it."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import shutil
import stat
import tarfile
import tempfile
import tomllib
import zipfile
import zlib
from email.parser import BytesHeaderParser
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.tags import parse_tag
from packaging.utils import parse_wheel_filename

MAX_METADATA = 1 << 20
MAX_MEMBERS = 100_000
MAX_BYTES = 2 << 30
SLOTS = {
    (abi, platform)
    for abi in ("cp311-abi3", "cp315-cp315t")
    for platform in ("macosx_15_0_arm64", "x86_64", "aarch64")
} | {("sdist", "source")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def member(seen, name, size, total):
    name = name.removesuffix("/")
    require(
        name
        and ":" not in name
        and "\\" not in name
        and not set(name.split("/")) & {"", ".", ".."},
        "unsafe path",
    )
    require(name not in seen, "duplicate member")
    seen.add(name)
    require(
        len(seen) <= MAX_MEMBERS and 0 <= size <= MAX_BYTES - total,
        "archive exceeds limits",
    )
    return total + size


def identity(data, version):
    headers = BytesHeaderParser().parsebytes(data)
    require(
        not headers.defects and "Dynamic" not in headers, "invalid or dynamic metadata"
    )
    for key, value in (
        ("Name", "nuvec"),
        ("Version", version),
        ("Requires-Python", ">=3.11"),
        ("Provides-Extra", "bf16"),
    ):
        require(headers.get_all(key) == [value], f"expected one {key} equal to {value}")

    requirements = headers.get_all("Requires-Dist", [])
    require(
        len(requirements) == 2
        and all(isinstance(r, str) and len(r) <= 256 for r in requirements),
        "expected two short runtime requirements",
    )
    try:
        actual = {Requirement(r) for r in requirements}
    except InvalidRequirement:
        raise ValueError("invalid runtime requirement") from None
    require(
        actual
        == {Requirement("numpy>=1.26"), Requirement("ml-dtypes>=0.5; extra == 'bf16'")},
        "expected NumPy and optional ml-dtypes for bf16",
    )


def source_config(data):
    with (Path(__file__).resolve().parents[1] / "python/pyproject.toml").open(
        "rb"
    ) as stream:
        expected = tomllib.load(stream)
    try:
        config = tomllib.loads(data.decode())
    except (ValueError, RecursionError):
        raise ValueError("invalid source pyproject.toml") from None
    for key in ("project", "build-system"):
        require(config.get(key) == expected[key], f"source {key} differs from checkout")


def verify_payload(archive, prefix, abi, platform):
    record = f"{prefix}.dist-info/RECORD"
    pending = {item.filename: item for item in archive.infolist() if not item.is_dir()}
    target = "darwin" if platform.startswith("macosx_") else f"{platform}-linux-gnu"
    suffix = "abi3" if abi == "cp311-abi3" else f"cpython-315t-{target}"
    native = f"nuvec/_native.{suffix}.so"
    modules = [
        name
        for name in pending
        if name.startswith("nuvec/_native.") and name.endswith(".so")
    ]
    require(
        modules == [native] and pending[native].file_size,
        "expected one nonempty native extension for this slot",
    )
    require(
        "nuvec/__init__.py" in pending and pending["nuvec/__init__.py"].file_size,
        "missing or empty package initializer",
    )
    require(record in pending, "missing wheel RECORD")
    require(pending[record].file_size <= MAX_METADATA, "oversized wheel RECORD")
    try:
        rows = io.StringIO(archive.read(record).decode("utf-8"), newline="")
        for row in csv.reader(rows, strict=True):
            require(len(row) == 3, "invalid RECORD row")
            name, digest, size = row
            item = pending.pop(name, None)
            require(item is not None, "duplicate or unknown RECORD entry")
            if name == record:
                require(not digest and not size, "invalid RECORD self entry")
                continue
            require(size == str(item.file_size), "RECORD size mismatch")
            with archive.open(item) as stream:
                raw = hashlib.file_digest(stream, "sha256").digest()
            encoded = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
            require(digest == "sha256=" + encoded, "RECORD hash mismatch")
    except (UnicodeDecodeError, csv.Error):
        raise ValueError("invalid RECORD encoding or CSV") from None
    require(not pending, "incomplete wheel RECORD")


def wheel(path, version):
    _, _, build, tags = parse_wheel_filename(path.name)
    prefix = f"nuvec-{version}"
    require(
        not build and path.name.startswith(prefix + "-"), "unexpected build or version"
    )
    abi, platform = path.name[len(prefix) + 1 : -4].rsplit("-", 1)
    if platform.startswith("macosx_"):
        require(platform == "macosx_15_0_arm64", "expected macosx_15_0_arm64")
    else:
        arch = None
        for tag in platform.split("."):
            match = re.fullmatch(
                r"manylinux(?:2014|_2_(?:1[7-9]|[2-9][0-9]))_(x86_64|aarch64)", tag
            )
            require(
                match and arch in (None, match[1]),
                "expected manylinux tags for one architecture",
            )
            arch = match[1]
        platform = arch
    require((abi, platform) in SLOTS, "unsupported Python ABI or platform")
    seen = set()
    total = 0
    fields = {}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            total = member(seen, item.filename, item.file_size, total)
            require(not stat.S_ISLNK(item.external_attr >> 16), "wheel contains a link")
            if item.filename.endswith((".dist-info/METADATA", ".dist-info/WHEEL")):
                key = item.filename.split("/")[-1]
                require(
                    item.filename == f"{prefix}.dist-info/{key}" and not item.is_dir(),
                    "unexpected dist-info",
                )
                require(item.file_size <= MAX_METADATA, "oversized wheel metadata")
                fields[key] = archive.read(item)
        verify_payload(archive, prefix, abi, platform)
    require(set(fields) == {"METADATA", "WHEEL"}, "missing wheel metadata")
    identity(fields["METADATA"], version)
    actual = set()
    for value in BytesHeaderParser().parsebytes(fields["WHEEL"]).get_all("Tag", []):
        expanded = parse_tag(value)
        require(not actual.intersection(expanded), "duplicate wheel tag")
        actual.update(expanded)
    require(actual == tags, "embedded tags differ from filename")
    return abi, platform


def source(path, version):
    root = f"nuvec-{version}"
    require(path.name == root + ".tar.gz", "wrong source filename")
    seen = set()
    total = 0
    files = set()
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            total = member(seen, item.name, item.size, total)
            require(item.isdir() or item.isreg(), "unexpected source member type")
            require(
                item.name.startswith(root + "/")
                or (item.name == root and item.isdir()),
                "unexpected source root",
            )
            if item.isreg():
                files.add(item.name)
                if item.name in (root + "/PKG-INFO", root + "/pyproject.toml"):
                    require(item.size <= MAX_METADATA, "oversized source metadata")
                    data = archive.extractfile(item).read(MAX_METADATA + 1)
                    if item.name.endswith("/PKG-INFO"):
                        identity(data, version)
                    else:
                        source_config(data)
    require(
        {root + "/PKG-INFO", root + "/pyproject.toml"} <= files,
        "missing PKG-INFO or pyproject.toml",
    )
    return "sdist", "source"


def collect(tag, artifacts, dist=None):
    require(
        re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", tag),
        "expected stable tag vX.Y.Z",
    )
    remaining = SLOTS.copy()
    files = {}
    for producer in sorted(artifacts.iterdir()):
        require(
            not producer.is_symlink() and producer.is_dir(),
            f"{producer.name}: expected a producer directory",
        )
        paths = list(producer.iterdir())
        require(len(paths) == 1, f"{producer.name}: expected one artifact")
        path = paths[0]
        try:
            require(not path.is_symlink() and path.is_file(), "expected a regular file")
            require(path.name not in files, "duplicate artifact")
            require(path.stat().st_size <= MAX_BYTES, "oversized distribution")
            if dist:
                path = Path(shutil.copyfile(path, dist / path.name))
            slot = (wheel if path.suffix == ".whl" else source)(path, tag[1:])
            require(slot in remaining, "duplicate release slot")
            remaining.remove(slot)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[path.name] = {"size": path.stat().st_size, "sha256": digest}
        except (
            ValueError,
            EOFError,
            zlib.error,
            tarfile.TarError,
            zipfile.BadZipFile,
            RuntimeError,
        ) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    require(not remaining, f"missing slots {sorted(remaining)}")
    return {"tag": tag, "files": dict(sorted(files.items()))}


def render(report):
    return json.dumps(report, sort_keys=True, indent=2) + "\n"


def inventory(tag, artifacts, bundle=None):
    if bundle is None:
        return collect(tag, artifacts)
    if bundle.exists() or bundle.is_symlink():
        raise FileExistsError(f"bundle already exists: {bundle}")
    with tempfile.TemporaryDirectory(dir=bundle.parent) as tmp:
        staged = Path(tmp) / "bundle"
        dist = staged / "dist"
        dist.mkdir(parents=True)
        report = collect(tag, artifacts, dist)
        (staged / "inventory.json").write_bytes(render(report).encode())
        staged.rename(bundle)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument(
        "--bundle", type=Path, help="stage verified bytes in a new directory"
    )
    args = parser.parse_args()
    try:
        print(render(inventory(args.tag, args.artifacts, args.bundle)), end="")
    except (OSError, ValueError) as exc:
        parser.error(
            f"{exc}. Restore separate producer directories and retry with a fresh bundle."
        )
