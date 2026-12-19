"""Check the shared release version, or update all manifests before packaging."""

import argparse
import json
import re
import tomllib
from pathlib import Path


def check():
    workspace = tomllib.loads(Path("Cargo.toml").read_text())["workspace"]
    version = workspace["package"]["version"]
    for name, dependency in workspace["dependencies"].items():
        if (
            isinstance(dependency, dict)
            and "path" in dependency
            and dependency.get("version") != version
        ):
            raise SystemExit(f"{name} must use workspace version {version}")
    versions = {
        "javascript/package.json": json.loads(
            Path("javascript/package.json").read_text()
        )["version"]
    }
    for target in ("native", "wasm"):
        path = Path(f"javascript/rust/{target}/Cargo.toml")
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
    ):
        raise SystemExit("Python must inherit the Cargo workspace version")
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", dest="target")
    target = parser.parse_args().target
    current = check()
    if target is not None:
        if not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", target, re.ASCII):
            parser.error("expected X.Y.Z")
        for path in [
            Path("Cargo.toml"),
            Path("javascript/package.json"),
            Path("javascript/rust/native/Cargo.toml"),
            Path("javascript/rust/wasm/Cargo.toml"),
        ]:
            text = path.read_text()
            prefix = (
                r'^  "version": '
                if path.suffix == ".json"
                else r'^(?:version = |nuvec[\w-]* = \{ path = "crates/[^"]+", version = )'
            )
            path.write_text(
                re.sub(
                    f'({prefix})"{re.escape(current)}"',
                    rf'\g<1>"{target}"',
                    text,
                    flags=re.MULTILINE,
                )
            )
        if check() != target:
            raise SystemExit("failed to update workspace version")
    print(check())


if __name__ == "__main__":
    main()
