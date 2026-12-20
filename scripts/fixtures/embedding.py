# /// script
# requires-python = ">=3.13"
# dependencies = ["torch==2.16.0", "transformers==5.27.1", "numpy"]
# ///
"""Regenerate the offline retrieval oracle with a local Qwen3-Embedding-0.6B snapshot.

Use revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3, including tokenizer_config.json.
The fixture has one correct passage per question. Append a duplicate for stable ties.
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/embedding"
PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "


@torch.inference_mode()
def generate(snapshot: Path) -> None:
    pairs = [
        row.split("\t")
        for row in (ROOT / "pairs.tsv").read_text(encoding="utf-8").splitlines()
    ]
    queries, docs = zip(*pairs, strict=True)
    texts = [PREFIX + query for query in queries] + list(docs) + [docs[0]]
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32
    ).eval()
    tokens = [tokenizer(text, return_tensors="pt").input_ids for text in texts]
    vectors = torch.stack(
        [
            torch.nn.functional.normalize(
                model(input_ids=ids, use_cache=False).last_hidden_state[0, -1], dim=0
            )
            for ids in tokens
        ]
    )
    if vectors.shape != (41, 1024) or not torch.isfinite(vectors).all():
        raise ValueError("invalid reference vectors")
    scores = vectors[:20] @ vectors[20:40].T
    if scores.argmax(1).tolist() != list(range(20)):
        raise ValueError("check the snapshot, preprocessing and labels")
    (ROOT / "ids.txt").write_text(
        "".join(" ".join(map(str, ids[0].tolist())) + "\n" for ids in tokens)
    )
    vectors.numpy().astype("<f4").tofile(ROOT / "vectors.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    generate(parser.parse_args().snapshot)
