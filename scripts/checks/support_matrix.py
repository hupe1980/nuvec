"""Writes the support matrix from the tests that prove each cell, and the model ranking.

`site/data/support.toml` maps capabilities to tests. A name that no longer exists is an error,
so a deleted or renamed test cannot leave a claim behind. `site/data/models.toml` (written by
`model_ranking.py`) ranks model types; the loader's source says which it reads. `--write` updates the page; without
it the page must be current.
"""

import re
import sys
import tomllib
from pathlib import Path

import model_ranking

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "site/content/docs/support.md"
BEGIN, END = "<!-- support:begin -->", "<!-- support:end -->"
MODELS_BEGIN, MODELS_END = "<!-- models:begin -->", "<!-- models:end -->"


def exists(test: str) -> bool:
    file, _, name = test.partition("::")
    path = ROOT / file
    if not path.is_file():
        return False
    text = path.read_text()
    if not name:
        return bool(re.search(r"#\[test\]|^def test|^export|^import", text, re.M))
    if path.suffix == ".py":
        return bool(re.search(rf"^def {name}\(", text, re.M))
    # A test attribute above the function, or one of a macro's named cases.
    return bool(re.search(rf"#\[test\]\s*(?:#\[[^\n]*\]\s*)*fn {name}\(", text))


def table(data: dict) -> tuple[str, list[str]]:
    columns, missing = data["columns"], []
    lines = [
        "| Capability | " + " | ".join(columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for row in data["row"]:
        unknown = set(row) - set(columns) - {"name", "link"}
        if unknown:
            sys.exit(f"{row['name']}: unknown columns {sorted(unknown)}")
        cells = []
        for column in columns:
            cell = row.get(column)
            if cell is None:
                cells.append("—")
                continue
            tests = cell if isinstance(cell, list) else cell["tests"]
            missing += [t for t in tests if not exists(t)] or ([] if tests else [column])
            cells.append("Yes" if isinstance(cell, list) else cell["limit"])
        lines.append(f"| [{row['name']}]({row['link']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines), missing


def models(data: dict, names: set[str]) -> str:
    """The ranking: every type with at least 0.5 % of the downloads."""
    total = data["downloads"]
    have = sum(t["downloads"] for t in data["types"] if t["name"] in names)
    lines = [
        f"On {data['date']}, nuvec loads the model types behind {have / total:.0%} of the 30-day "
        f"downloads of the {data['models']} most downloaded mlx-community language models.",
        "",
        "| `model_type` | Share of downloads | Loads |",
        "|---|---|---|",
    ]
    for t in data["types"]:
        if t["downloads"] >= total / 200:
            loads = "Yes" if t["name"] in names else "No"
            lines.append(f"| `{t['name']}` | {t['downloads'] / total:.1%} | {loads} |")
    return "\n".join(lines)


def between(page: str, begin: str, end: str, text: str) -> str:
    head, rest = page.split(begin)
    return f"{head}{begin}\n{text}\n{end}{rest.split(end)[1]}"


def main() -> None:
    rows, missing = table(tomllib.loads((ROOT / "site/data/support.toml").read_text()))
    if missing:
        sys.exit("no such test:\n  " + "\n  ".join(missing))
    page = PAGE.read_text()
    ranking = tomllib.loads((ROOT / "site/data/models.toml").read_text())
    current = between(page, BEGIN, END, rows)
    current = between(
        current, MODELS_BEGIN, MODELS_END, models(ranking, model_ranking.supported())
    )
    if "--write" in sys.argv:
        PAGE.write_text(current)
    elif page != current:
        sys.exit("support.md is stale: run `just support-matrix --write`")
    print("✓ support matrix")


if __name__ == "__main__":
    main()
