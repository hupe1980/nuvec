# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "safetensors==0.8.0", "numpy==2.5.5"]
# ///
"""Reproduce the prospective mrun budget.rs check using the feature 139 adapter."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import heldout_adapter as study

COMMIT = "c45cfb34b6becb131bc5f3eafc87cf3035055ef0"
PATH = "crates/mrun-engine/src/budget.rs"
URL = f"https://raw.githubusercontent.com/hupe1980/mrun/{COMMIT}/{PATH}"
SOURCE_SHA = "497167478c55988b2a0f7d20c67537319f2ff0282b72e70836dd2f1575592fbe"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--binary", type=Path, default=study.ROOT / "target/release/examples/lora")
    parser.add_argument("--out", type=Path, help="score the frozen rows and write a new result")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    source = args.work / "budget.rs"
    study.require(study.capacity.digest(source) == SOURCE_SHA, "unexpected budget.rs")
    primary = json.loads(
        (study.ROOT / "site/static/experiments/moe-heldout-adapter-m4-pro.json").read_bytes()
    )
    recipe = primary["recipe"]
    from tokenizers import Tokenizer

    tokenizer_file = args.model / "tokenizer.json"
    study.require(
        study.capacity.digest(tokenizer_file) == recipe["corpus"]["tokenizer_sha256"], "unexpected tokenizer"
    )
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    training = study.source("mtp.rs")
    study.require(study.sha(training) == recipe["corpus"]["sha256"], "unexpected training text")
    ids = tokenizer.encode(source.read_text(), add_special_tokens=False).ids
    rows, starts, excluded = study.windows(
        ids, tokenizer.encode(training.decode(), add_special_tokens=False).ids
    )
    batch = (args.work / "budget.rs.json").resolve()
    encoded = json.dumps(rows).encode()
    manifest = {
        "url": URL,
        "source_sha256": SOURCE_SHA,
        "source_tokens": len(ids),
        "starts": starts,
        "lengths": list(map(len, rows)),
        "excluded_starts": excluded,
        "batch_sha256": study.sha(encoded),
        "targets": sum(len(row) - 1 for row in rows),
    }
    study.require(
        manifest["batch_sha256"] == "a4bdc6aabb3fa54813536833ede2237c7d0251f5ee1c90e7eadfc37dcb6aeb92",
        "unexpected downstream tokens",
    )
    if args.out is None:
        if (args.work / "manifest.json").exists():
            study.require(
                json.loads((args.work / "manifest.json").read_bytes()) == manifest
                and batch.read_bytes() == encoded,
                "existing manifest or batch differs",
            )
        else:
            batch.write_bytes(encoded)
            study.write_once(args.work / "manifest.json", manifest)
        print(json.dumps(manifest))
        return
    study.require(
        json.loads((args.work / "manifest.json").read_bytes()) == manifest and batch.read_bytes() == encoded,
        "manifest or tokens changed",
    )
    study.require(
        args.adapter and study.adapter_identity(args.adapter) == primary["training"]["adapted"],
        "unexpected adapter",
    )
    study.require(
        args.model.name == recipe["snapshot"]
        and study.capacity.digest(args.model / "config.json") == recipe["config_sha256"]
        and {p.name: study.capacity.digest(p) for p in args.model.glob("*.safetensors")} == recipe["shards"],
        "unexpected base model",
    )
    args.adapter = args.adapter.resolve()
    shared = ["--model", args.model.resolve()]
    (native,) = study.outputs(
        [
            args.binary.resolve(),
            *shared,
            "--test",
            "--compare-base",
            "--adapter-path",
            args.adapter,
            "--token-batch",
            batch,
            "--batch-size",
            "1",
            "--max-seq-length",
            "512",
        ],
        "COMPARE ",
    )
    study.require(native["targets"] == manifest["targets"], "native target mismatch")
    mlx = {}
    for state, extra in (("base", []), ("adapted", ["--adapter-path", args.adapter])):
        (obs,) = study.outputs([sys.executable, study.__file__, "_mlx", *shared, *extra, batch], "EVAL ")
        study.require(obs["targets"] == native["targets"], "MLX target mismatch")
        mlx[state] = obs
    gaps = [
        abs(mlx[state]["mean_nll"] - native[key])
        for state, key in (("base", "base_mean_nll"), ("adapted", "adapter_mean_nll"))
    ]
    study.require(max(gaps) <= study.TOLERANCE, "engines disagree")
    deltas = [native["delta_mean_nll"], mlx["adapted"]["mean_nll"] - mlx["base"]["mean_nll"]]
    result = "improved" if max(deltas) < 0 else "worse" if min(deltas) > 0 else "inconclusive"
    report = {
        "manifest": manifest,
        "snapshot": recipe["snapshot"],
        "adapter": primary["training"]["adapted"],
        "native_sha256": study.capacity.digest(args.binary),
        "collector_sha256": study.capacity.digest(Path(study.__file__)),
        "nuvec": native,
        "mlx": mlx,
        "max_gap": max(gaps),
        "signed_deltas": deltas,
        "outcome": result,
    }
    study.write_once(args.out, report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
