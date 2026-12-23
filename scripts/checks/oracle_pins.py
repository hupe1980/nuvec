# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check, or move, every MLX and mlx-lm pin under scripts/ against scripts/oracle.toml.

A pin is a requirement such as `mlx==X`, `mlx[cuda13]==X`, `mlx-metal==X` or `mlx-lm==X`,
or a quoted version on a line ending in `# oracle: mlx` or `# oracle: mlx-lm`. A line ending
in `# recorded` keeps the versions a published study was recorded with.

    python3 scripts/checks/oracle_pins.py                    # fail on any differing pin
    python3 scripts/checks/oracle_pins.py --set 0.33.0 0.32.2  # rewrite the pin and every script
"""

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "scripts/oracle.toml"
FILES = ("scripts/**/*.py", "scripts/**/*.sh", "scripts/**/*.toml", "scripts/**/*.txt", "justfile")
VERSION = r"\d+(?:\.\d+)*(?:(?:a|b|rc|\.post|\.dev)\d+)?"
REQUIREMENT = re.compile(rf"(?<![\w.-])(mlx(?:-lm|-metal|-cuda(?:-\d+)?)?)(\[[\w,-]+\])?(\s*==\s*)({VERSION})")
MARKED = re.compile(rf"([\"'])({VERSION})\1(?=.*#\s*oracle:\s*(mlx(?:-lm)?)\s*$)")


def package(name):
    return "mlx-lm" if name == "mlx-lm" else "mlx"


def pins(line):
    """(start, end, package, version) for every pin on a line."""
    if line.rstrip().endswith("# recorded"):
        return
    for m in REQUIREMENT.finditer(line):
        yield m.start(4), m.end(4), package(m[1]), m[4]
    for m in MARKED.finditer(line):
        yield m.start(2), m.end(2), m[3], m[2]


def paths():
    seen = set()
    for pattern in FILES:
        for path in sorted(ROOT.glob(pattern)):
            if path != ORACLE and "__pycache__" not in path.parts and path not in seen:
                seen.add(path)
                yield path


def scan(oracle, fix=False):
    wrong = []
    for path in paths():
        lines = path.read_text().splitlines(keepends=True)
        changed = False
        for number, line in enumerate(lines, 1):
            for start, end, name, found in sorted(pins(line), reverse=True):
                if found != oracle[name]:
                    wrong.append(f"{path.relative_to(ROOT)}:{number}: {name} {found}, pin {oracle[name]}")
                    line = line[:start] + oracle[name] + line[end:]
                    changed = True
            lines[number - 1] = line
        if fix and changed:
            path.write_text("".join(lines))
    return wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", nargs=2, metavar=("MLX", "MLX_LM"))
    args = parser.parse_args()
    if args.set:
        for value in args.set:
            if not re.fullmatch(VERSION, value):
                parser.error(f"not a version: {value}")
        mlx, mlx_lm = args.set
        text = ORACLE.read_text()
        text = re.sub(r'(?m)^mlx = ".*"$', f'mlx = "{mlx}"', text)
        text = re.sub(r'(?m)^mlx-lm = ".*"$', f'mlx-lm = "{mlx_lm}"', text)
        ORACLE.write_text(text)
    oracle = tomllib.loads(ORACLE.read_text())
    if args.set:
        moved = scan(oracle, fix=True)
        print(f"pinned mlx {oracle['mlx']}, mlx-lm {oracle['mlx-lm']}; moved {len(moved)} pins")
    wrong = scan(oracle)
    if wrong:
        print("\n".join(wrong), file=sys.stderr)
        sys.exit(f"✗ {len(wrong)} MLX pins differ from scripts/oracle.toml")
    print(f"✓ MLX pins: mlx {oracle['mlx']}, mlx-lm {oracle['mlx-lm']}")


if __name__ == "__main__":
    main()
