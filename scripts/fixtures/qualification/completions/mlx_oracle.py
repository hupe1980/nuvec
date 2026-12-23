# /// script
# requires-python = ">=3.13"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "transformers==5.26.0", "tokenizers==0.23.3"]  # recorded
# ///
"""Independently replay the six paired Nuvec completion tasks through mlx-lm."""

import argparse
import gc
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "training"))
import rust_completion_quality as quality

study = quality.study
digest = study.capacity.digest
# Captured independently with nuvec_lm::chat::prompt_ids and enable_thinking=false.
NATIVE_IDS = {
    "memory-margin": "f28debfd1b5c16b06c23cb77f76b2fb75c7c8bc6c2a60b659ce4833056940953",
    "binding-limit": "f660864271cf742fb1cff34b71f6ef19537e065357ff0636c3d807d13b06d9b2",
    "upper-midpoint": "b0f025f39e23badcf952171600abda5f13ba318acce6ebf0ad5254487244b774",
    "cache-pages": "a18bfdbcb4221e37b0a6dbd84a51d55c3fe9a9c5d02504621fb779c75e83151c",
    "shard-end": "7089b19d8e90087b58958037c34e2950b799e5d629d81db80f595b996993bb59",
    "draft-room": "65ac230cc2770a738c9354051ea904c581b7cb74eff67ec35f6ad169e01a8dd1",
}
VERSIONS = {"mlx": "0.32.5", "mlx-lm": "0.32.2", "transformers": "5.26.0", "tokenizers": "0.23.3"}


def ids_digest(ids):
    return study.sha(json.dumps(ids, separators=(",", ":")).encode())


def compare(report, native, manifest, *, execute=False):
    expected = {(r["id"], r["state"]): r for r in native["observations"]}
    rows = report["observations"]
    study.require(
        report["versions"] == VERSIONS
        and report["native_sha256"] == digest(quality.PUBLIC)
        and report["scorer_sha256"] == native["scorer_sha256"] == digest(Path(quality.__file__))
        and report["adapter"] == native["adapter"]
        and report["snapshot"] == native["snapshot"]
        and report["cohort_sha256"] == quality.TASKS_SHA,
        "different reference inputs or scorer",
    )
    study.require(
        set(report["prompts"]) == set(NATIVE_IDS) and report["eos_tokens"] == [151645],
        "different prompt set or EOS",
    )
    ordered = [(task["id"], state) for state in ("base", "adapter") for task in manifest["cases"]]
    study.require([(r["id"], r["state"]) for r in rows] == ordered, "incomplete oracle cases")
    equal_text = equal_behavior = 0
    with tempfile.TemporaryDirectory() as name:
        for i, row in enumerate(rows):
            task = manifest["cases"][i % len(manifest["cases"])]
            peer = expected[row["id"], row["state"]]
            ids = report["prompts"][row["id"]]
            study.require(
                ids_digest(ids) == NATIVE_IDS[row["id"]]
                and len(ids) == peer["generation"]["prompt_tokens"]
                and peer["prompt_sha256"] == study.sha(quality.prompt(task, manifest).encode()),
                "native prompt token mismatch",
            )
            generated = row["token_ids"]
            study.require(
                0 < len(generated) <= manifest["max_tokens"]
                and all(type(t) is int and 0 <= t < 151936 for t in generated)
                and not any(t in report["eos_tokens"] for t in generated[:-1]),
                "invalid generation length or token",
            )
            terminal = generated[-1] in report["eos_tokens"]
            study.require(
                row["finish_reason"] == ("stop" if terminal else "length")
                and (terminal or len(generated) == manifest["max_tokens"]),
                "invalid stopping reason",
            )
            text, outcome = row["completion"], row["score"]
            study.require(isinstance(text, str) and len(text.encode()) <= 8192, "invalid response")
            valid = quality.expression(text, task) is not None
            label, actual = outcome["status"], outcome["actual"]
            study.require((label == "unsupported") == (not valid), "response language mismatch")
            if label in ("unsupported", "compile-error"):
                study.require(actual == [], "unexecuted expression has results")
            else:
                study.require(
                    len(actual) == len(task["vectors"])
                    and all(v is None or type(v) is int and 0 <= v < 2**64 for v in actual),
                    "invalid executable results",
                )
                verdict = (
                    "trap"
                    if None in actual
                    else "pass"
                    if actual == [v[-1] for v in task["vectors"]]
                    else "wrong-result"
                )
                study.require(label == verdict, "recorded score disagrees with vectors")
            if execute:
                study.require(
                    quality.score(row["completion"], task, Path(name)) == row["score"], "execution differs"
                )
            equal_text += row["completion"] == peer["completion"]
            equal_behavior += row["score"] == peer["score"]
    return {"same_text": equal_text, "same_behavior": equal_behavior, **quality.summary(manifest, rows)}


def collect(model_dir, adapter, native, manifest):
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    recipe = json.loads(quality.PRIMARY.read_bytes())["recipe"]
    quality.verify_model(model_dir, recipe)
    versions = {k: version(k) for k in VERSIONS}
    study.require(
        versions == VERSIONS and study.adapter_identity(adapter) == native["adapter"], "wrong MLX or weights"
    )
    rows, prompts = [], {}
    report = {
        "schema": 1,
        "versions": versions,
        "cohort_sha256": quality.TASKS_SHA,
        "native_sha256": digest(quality.PUBLIC),
        "scorer_sha256": digest(Path(quality.__file__)),
        "snapshot": recipe["snapshot"],
        "adapter": native["adapter"],
        "prompts": prompts,
        "observations": rows,
    }
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        quality.verify_controls(manifest, work)
        for state in ("base", "adapter"):
            lm, tok = load(str(model_dir), adapter_path=str(adapter) if state == "adapter" else None)
            lm.eval()
            eos = sorted(tok.eos_token_ids)
            study.require(report.setdefault("eos_tokens", eos) == eos, "different stop IDs")
            for task in manifest["cases"]:
                ident = task["id"]
                messages = [{"role": "user", "content": quality.prompt(task, manifest)}]
                ids = tok.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
                study.require(
                    ids_digest(ids) == NATIVE_IDS[ident] and prompts.setdefault(ident, ids) == ids,
                    f"{ident}: different rendered token IDs",
                )
                text, tokens = [], []
                for item in stream_generate(
                    lm, tok, ids, max_tokens=manifest["max_tokens"], sampler=make_sampler(temp=0.0)
                ):
                    text.append(item.text)
                    tokens.append(int(item.token))
                completion = "".join(text)
                rows.append(
                    {
                        "id": ident,
                        "state": state,
                        "completion": completion,
                        "token_ids": tokens,
                        "finish_reason": item.finish_reason,
                        "score": quality.score(completion, task, work),
                    }
                )
                print(ident, state, rows[-1]["score"]["status"], flush=True)
            del lm, tok, item
            gc.collect()
            mx.clear_cache()
    study.require(study.adapter_identity(adapter) == report["adapter"], "adapter changed")
    report["summary"] = compare(report, native, manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--rescore", action="store_true", help="compile and rerun all retained responses")
    args = parser.parse_args()
    native = study.load_report(quality.PUBLIC)
    manifest = quality.cohort()
    quality.check(native, manifest)
    if args.model is not None or args.adapter is not None:
        study.require(
            args.model and args.adapter and not args.report.exists(),
            "supply model, adapter and a fresh output",
        )
        study.write_once(args.report, collect(args.model, args.adapter, native, manifest))
    if args.report.resolve() == quality.PUBLIC.with_name("moe-rust-completions-mlx-m4-pro.json"):
        study.require(
            digest(args.report) == "2492d224bc5d3383cd7a8faafb02d6f614ab87758f72105ab0c4aaceaf1d0999",
            "published oracle bytes differ",
        )
    report = study.load_report(args.report)
    study.require(
        report["schema"] == 1
        and compare(report, native, manifest, execute=args.rescore) == report["summary"],
        "wrong decision",
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
