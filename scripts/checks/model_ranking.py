"""Ranks the model types of mlx-community's language models by downloads.

`python3 scripts/checks/model_ranking.py` reads the most downloaded models of both language
tags from the Hub and writes `site/data/models.toml`. `support_matrix.py --write` then
publishes the ranking with what nuvec loads. `--from DIR` reads saved answers
(`text-generation.json`, `image-text-to-text.json`) in place of the Hub.
"""

import argparse
import datetime
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "site/data/models.toml"
CONFIG = ROOT / "crates/nuvec-lm/src/config.rs"
TAGS = ("text-generation", "image-text-to-text")
LIMIT = 150
URL = (
    "https://huggingface.co/api/models?author=mlx-community&pipeline_tag={tag}"
    "&sort=downloads&direction=-1&limit={limit}&expand[]=config&expand[]=downloads"
)


def supported() -> set[str]:
    """The `model_type`s the loader reads: the literals of its `match model_type`."""
    text = CONFIG.read_text()
    start = text.index("let model_type = match model_type {")
    arms = text[start : text.index("unsupported model type", start)]
    names = set()
    for arm in re.findall(r'^\s*((?:"[\w-]+"\s*\|?\s*)+)=>', arms, re.M):
        names |= set(re.findall(r'"([\w-]+)"', arm))
    return names


def rank(answers: list[list[dict]]) -> list[tuple[str, int, int]]:
    """(model type, downloads, models), most downloaded first; a model counts once."""
    models = {m["id"]: m for answer in answers for m in answer}
    types: dict[str, list[int]] = {}
    for m in models.values():
        kind = (m.get("config") or {}).get("model_type") or "unknown"
        if not re.fullmatch(r"[\w.-]+", kind):
            raise SystemExit(f"{m['id']}: unexpected model type {kind!r}")
        types.setdefault(kind, []).append(int(m.get("downloads") or 0))
    rows = [(kind, sum(d), len(d)) for kind, d in types.items()]
    return sorted(rows, key=lambda r: (-r[1], r[0]))


def fetch(tag: str) -> list[dict]:
    with urllib.request.urlopen(URL.format(tag=tag, limit=LIMIT), timeout=60) as answer:
        return json.load(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="saved", type=Path)
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args()
    answers = [
        json.loads((args.saved / f"{tag}.json").read_text()) if args.saved else fetch(tag)
        for tag in TAGS
    ]
    rows = rank(answers)
    lines = [
        "# Written by scripts/checks/model_ranking.py: 30-day downloads per model type of the",
        f"# {LIMIT} most downloaded mlx-community models of each language tag.",
        f'date = "{args.date}"',
        f"models = {sum(r[2] for r in rows)}",
        f"downloads = {sum(r[1] for r in rows)}",
        "types = [",
        *(f'  {{ name = "{k}", downloads = {d}, models = {n} }},' for k, d, n in rows),
        "]",
    ]
    SNAPSHOT.write_text("\n".join(lines) + "\n")
    names = supported()
    total = sum(r[1] for r in rows)
    have = sum(r[1] for r in rows if r[0] in names)
    print(f"{have / total:.1%} of {total:,} downloads are of supported types; largest missing:")
    for kind, downloads, models in [r for r in rows if r[0] not in names][:10]:
        print(f"  {kind:20} {downloads / total:5.1%}  {models} models")


if __name__ == "__main__":
    main()
