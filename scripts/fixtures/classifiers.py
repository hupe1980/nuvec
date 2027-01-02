"""Reference data for the sequence classifiers, from Hugging Face's implementations.

    python scripts/fixtures/classifiers.py crates/nuvec-lm/tests/fixtures
    python scripts/fixtures/classifiers.py --checkpoint DIR reference.safetensors

The first form writes two small random models with their inputs and logits. The second runs a
checkpoint's own `onnx/model.onnx` over pairs of texts, for the test
`checkpoints_have_the_logits_of_their_onnx_export`. Needs torch, transformers and safetensors;
the second form onnxruntime and tokenizers.
"""

import argparse
import pathlib

import numpy as np
from safetensors.numpy import save_file

PAIRS = [
    ("Who lives in Hamburg?", "Anna moved to Hamburg in March."),
    ("Anna moved from Berlin to Hamburg in March.", "Anna lives in Berlin."),
    ("Anna lives in Berlin.", "Anna moved from Berlin to Hamburg in March."),
    ("A man is eating pizza", "A man eats something"),
    ("A man is eating pizza", "Nobody is eating"),
    ("A man is eating pizza", "The weather was cold in Oslo"),
    ("How many people live in Berlin?", "Berlin has 3,520,031 registered inhabitants."),
    ("How many people live in Berlin?", "New York City is famous for its museums."),
    ("", "An empty first text."),
]


def arrays(rows, width, pad=0):
    ids = np.full((len(rows), width), pad, np.int64)
    mask, segments = np.zeros_like(ids), np.zeros_like(ids)
    for i, (words, kinds) in enumerate(rows):
        ids[i, : len(words)] = words
        mask[i, : len(words)] = 1
        segments[i, : len(words)] = kinds
    return {"input_ids": ids, "attention_mask": mask, "token_type_ids": segments}


def small(out: pathlib.Path) -> None:
    import torch
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
    )
    from transformers.models.deberta_v2.modeling_deberta_v2 import (
        make_log_bucket_position,
    )

    sizes = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 48,
        "max_position_embeddings": 64,
        "initializer_range": 0.3,
    }
    bert = BertConfig(**sizes, num_labels=1)
    deberta = DebertaV2Config(
        **sizes,
        type_vocab_size=0,
        relative_attention=True,
        position_buckets=16,
        max_relative_positions=-1,
        norm_rel_ebd="layer_norm",
        share_att_key=True,
        pos_att_type=["p2c", "c2p"],
        position_biased_input=False,
        pooler_hidden_size=32,
        pooler_hidden_act="gelu",
        layer_norm_eps=1e-7,
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
    )
    rng = np.random.default_rng(7)
    lengths = [64, 50, 17, 2, 33, 64, 9]
    rows = [(rng.integers(1, 64, n), np.arange(n) * 2 // n) for n in lengths]
    rows.append(rows[2])
    inputs = arrays(rows, 64)
    inputs["attention_mask"][1, 5] = 0
    for name, config, kind in [
        ("bert_classifier", bert, BertForSequenceClassification),
        ("deberta_classifier", deberta, DebertaV2ForSequenceClassification),
    ]:
        torch.manual_seed(0)
        model = kind(config).eval()
        given = {k: torch.from_numpy(v) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**given).logits.numpy()
        model.save_pretrained(out / name)
        save_file({**inputs, "logits": logits}, out / name / "reference.safetensors")
    far = torch.arange(-511, 512)
    buckets = make_log_bucket_position(far, 256, 512).long().numpy()
    save_file({"buckets": buckets}, out / "deberta_classifier" / "buckets.safetensors")


def checkpoint(directory: pathlib.Path, out: pathlib.Path) -> None:
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_padding()
    session = onnxruntime.InferenceSession(str(directory / "onnx/model.onnx"))
    takes = {i.name for i in session.get_inputs()}
    longest = 256 if "token_type_ids" not in takes else 512
    tokenizer.enable_truncation(longest)
    story = " ".join(f"{a} {b}" for a, b in PAIRS)
    pairs = (
        PAIRS + [(PAIRS[0][0], " ".join([story] * n)) for n in (1, 2, 8)] + PAIRS[3:5]
    )
    encoded = [tokenizer.encode(a, b) for a, b in pairs]
    inputs = arrays([(e.ids, e.type_ids) for e in encoded], longest)
    given = {k: v for k, v in inputs.items() if k in takes}
    (logits,) = session.run(None, given)
    save_file({**inputs, "logits": logits}, out)
    print(logits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    given = parser.parse_args()
    if given.checkpoint:
        checkpoint(given.checkpoint, given.out)
    else:
        small(given.out)
