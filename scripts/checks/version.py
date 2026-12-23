"""Check the shared version or prepare manifests, Cargo locks and release notes."""

import argparse
import json
import re
import subprocess
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path("Cargo.toml")
NPM = Path("javascript/package.json")
NOTES = Path("CHANGELOG.md")
SITE = Path("site/config.toml")
MANIFESTS = (
    ROOT,
    Path("javascript/rust/native/Cargo.toml"),
    Path("javascript/rust/wasm/Cargo.toml"),
    Path("examples/yolo/Cargo.toml"),
)
LOCKS = tuple(path.with_suffix(".lock") for path in MANIFESTS)
# Member crates whose renamed path dependencies (`nuvec = { package = "nuvec-core", … }`)
# cannot inherit the workspace entry and carry the version themselves.
def members():
    return sorted(Path("crates").glob("*/Cargo.toml"))


RENAMED = r'^(nuvec[\w-]* = \{ package = "nuvec[\w-]*", path = "[^"]+", version = )'


def number(version):
    if not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", version, re.ASCII):
        raise SystemExit("expected X.Y.Z")
    return tuple(map(int, version.split(".")))


def check():
    workspace = tomllib.loads(ROOT.read_text())["workspace"]
    version = workspace["package"]["version"]
    number(version)
    for name, dependency in workspace["dependencies"].items():
        if (
            isinstance(dependency, dict)
            and "path" in dependency
            and dependency.get("version") != version
        ):
            raise SystemExit(f"{name} must use workspace version {version}")
    for path in members():
        manifest = tomllib.loads(path.read_text())
        for name, dependency in manifest.get("dependencies", {}).items():
            if (
                isinstance(dependency, dict)
                and "path" in dependency
                and "version" in dependency
                and dependency["version"] != version
            ):
                raise SystemExit(f"{path}: {name} must use workspace version {version}")
    versions = {
        NPM: json.loads(NPM.read_text())["version"],
        SITE: tomllib.loads(SITE.read_text())["extra"]["version"],
    }
    for path in MANIFESTS[1:]:
        versions[path] = tomllib.loads(path.read_text())["package"]["version"]
    for path, actual in versions.items():
        if actual != version:
            raise SystemExit(
                f"{path} has version {actual}, expected workspace version {version}"
            )
    python = tomllib.loads(Path("python/Cargo.toml").read_text())
    project = tomllib.loads(Path("python/pyproject.toml").read_text())["project"]
    if (
        python["package"]["version"] != {"workspace": True}
        or "version" not in project["dynamic"]
        or "version" in project
    ):
        raise SystemExit("Python must inherit the Cargo workspace version")
    for name, dep in python.get("dependencies", {}).items():
        if isinstance(dep, dict) and "path" in dep and dep.get("version") != version:
            raise SystemExit(
                f"Python dependency {name} needs a version or workspace inheritance"
            )
    for path, root in zip(
        LOCKS, ("nuvec-python", "nuvec-node", "nuvec-wasm", "nuvec-yolo"), strict=True
    ):
        local = {
            p["name"]: p["version"]
            for p in tomllib.loads(path.read_text())["package"]
            if "source" not in p and p["name"].startswith("nuvec")
        }
        if local.get(root) != version or any(v != version for v in local.values()):
            raise SystemExit(f"{path} must lock local Nuvec packages at {version}")
    return version


def release_notes(current, target):
    text = NOTES.read_text()
    heading = "## [Unreleased]\n"
    section = text.partition(heading)[2].partition("\n## ")[0]
    if text.count(heading) != 1 or not re.search(r"^- \S", section, re.MULTILINE):
        raise SystemExit("expected one Unreleased section with release notes")
    if f"## [{target}]" in text or f"[{target}]:" in text:
        raise SystemExit(f"duplicate changelog entry for {target}")
    links = re.findall(r"^\[Unreleased\]: (.*)$", text, re.MULTILINE)
    suffix = f"v{current}...HEAD"
    if len(links) != 1 or not links[0].endswith("/compare/" + suffix):
        raise SystemExit(
            f"expected a single Unreleased link ending in /compare/{suffix}"
        )
    base = links[0].removesuffix(suffix)
    text = text.replace(heading, f"{heading}\n## [{target}] - {date.today()}\n")
    return text.replace(
        f"[Unreleased]: {links[0]}",
        f"[Unreleased]: {base}v{target}...HEAD\n[{target}]: {base}v{current}...v{target}",
    )


def prepare(current, target):
    if number(target) <= number(current):
        raise SystemExit(f"release version must be newer than {current}")
    updates = {NOTES: release_notes(current, target)}
    for path in (*MANIFESTS, NPM, SITE):
        prefix = (
            r'^  "version": '
            if path == NPM
            else r"^version = "
            if path == SITE
            else r'^(?:version = |nuvec[\w-]* = \{ path = "crates/[^"]+", version = )'
        )
        updates[path] = re.sub(
            f'({prefix})"{re.escape(current)}"',
            rf'\g<1>"{target}"',
            path.read_text(),
            flags=re.MULTILINE,
        )
    for path in members():
        text = path.read_text()
        renamed = re.sub(f'{RENAMED}"{re.escape(current)}"', rf'\g<1>"{target}"', text, flags=re.MULTILINE)
        if renamed != text:
            updates[path] = renamed
    originals = {path: path.read_bytes() for path in (*updates, *LOCKS)}
    try:
        for path, text in updates.items():
            path.write_text(text)
        for path in MANIFESTS:
            subprocess.run(
                ["cargo", "update", "--workspace", "--quiet", "--manifest-path", path],
                check=True,
            )
        if check() != target:
            raise SystemExit("failed to update workspace version")
    except BaseException:
        # Cargo can replace a lock before a later workspace fails or is interrupted.
        for path, data in originals.items():
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="target")
    target = parser.parse_args().target
    current = check()
    if target is not None:
        try:
            prepare(current, target)
        except subprocess.CalledProcessError as error:
            raise SystemExit(
                f"Cargo failed for {error.cmd[-1]}. Release files restored."
            ) from None
    print(target or current)


if __name__ == "__main__":
    main()
