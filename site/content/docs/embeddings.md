+++
title = "Embeddings, reranking and classification"
description = "Search your own texts with Qwen3-Embedding, rank passages with Qwen3-Reranker, BERT or DeBERTa, and classify text with a chat model, all on your machine."
weight = 92
[extra]
group = "Libraries"
+++

`embed` turns texts into vectors for search, and `score` rates answers without generating text. Both are on `LocalModel` in Rust and Python and on the model in Node.js.

## How do I search my own texts?

Embed them with an embedding checkpoint. Each text becomes a vector of length 1, and the product of two vectors says how close the texts are.

```python
import nuvec as mx

model, _ = mx.lm.load("mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ")
passages = ["Gravity pulls objects toward the Earth.", "Beijing is the capital of China."]
index = model.embed(passages)
ask = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
scores = index @ model.embed([ask + "What is the capital of China?"])[0]
print(passages[scores.argmax().item()])
```

- **Instructions:** Qwen3-Embedding wants an instruction in front of the question and none in front of passages. Checkpoints with a `config_sentence_transformers.json`, such as `Qwen/Qwen3-Embedding-0.6B`, name theirs: pass `prompt="query"`. Many conversions leave that file out; write the instruction into the text as above.
- **Smaller vectors:** `dimensions` keeps the first features and scales the vector again. Qwen3-Embedding is trained for it from 32 features on.
- **Many texts:** pass them in one call. Texts of similar length run together. On an M4 Pro, 256 texts of 263 tokens on average take 10 s with the checkpoint above; mlx-embeddings 0.1.0 takes 13 s in batches of 16 sorted by length and 38 s in batches of 32 as they come.
- **Limits:** a text longer than the model reads is an error, and nothing is cut off. Checkpoints that attend in both directions, pool all tokens or add layers (EmbeddingGemma, ModernBERT) are refused.

In Rust, the [`embed` example](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/examples/embed.rs) ranks passages:

```sh
hf download Qwen/Qwen3-Embedding-0.6B
cargo run --release -p nuvec --example embed -- Qwen/Qwen3-Embedding-0.6B \
  "What is the capital of China?" \
  "Gravity pulls objects toward the Earth." "Beijing is the capital of China."
```

## How do I rerank passages?

Search finds candidates; a reranker such as Qwen3-Reranker reads each one together with the question. `score` gives the logits of its two answers, "yes" and "no", for all passages in one call:

```python
import nuvec as mx

model, _ = mx.lm.load("Qwen/Qwen3-Reranker-0.6B")
question = "What is the capital of China?"
passages = ["Gravity pulls objects toward the Earth.", "Beijing is the capital of China."]
prompts = [
    [{"role": "query", "content": question}, {"role": "document", "content": p}]
    for p in passages
]
relevance = mx.softmax(model.score(prompts, ["yes", "no"]), axis=-1)[:, 0]
print(passages[relevance.argmax().item()])
```

The checkpoint's chat template writes the prompt; a `system` message in front replaces its instruction. The text of a message cannot spell a control token. The [`rerank` example](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/examples/rerank.rs) does the same in Rust.

## How do I run a BERT or DeBERTa cross-encoder?

Cross-encoders are small models trained for one judgment about a pair of texts: how well a passage answers a question, or whether a claim follows from a premise. `SequenceClassifier` runs `BertForSequenceClassification` and `DebertaV2ForSequenceClassification` (DeBERTa v3) checkpoints and returns their raw logits. Your tokenizer makes the pairs:

```python
import nuvec as mx
from transformers import AutoTokenizer

source = "cross-encoder/nli-deberta-v3-small"  # after `hf download` of the same name
tokenizer = AutoTokenizer.from_pretrained(source)
model = mx.lm.SequenceClassifier(source)
premises = ["Anna moved from Berlin to Hamburg in March."] * 2
claims = ["Anna lives in Berlin.", "Anna left Berlin."]
pairs = tokenizer(premises, claims, padding=True, truncation=True, return_tensors="np")
for claim, logits in zip(claims, model.logits(**pairs)):
    print(claim, model.labels[logits.argmax().item()])
```

- **Scores:** logits are float32, before any sigmoid or softmax, one row per pair in your order and one column per entry of `labels`. Rankers such as `cross-encoder/ms-marco-MiniLM-L6-v2` have one column. Equal pairs get equal scores.
- **Batches:** pass all pairs in one call, padded behind the tokens to any length. Pairs of similar length run together, cut to their tokens.
- **Accuracy:** within 0.0001 of the checkpoints' float32 ONNX exports.
- **Errors:** a pair longer than `max_tokens`, padding in front, and an architecture or setting that nuvec does not compute. Nothing is cut off.

In Rust, `SequenceClassifier::load(source)?.logits(&ids, &mask, Some(&segments))?` takes the same arrays.

## How do I classify text with a language model?

Ask a chat model and `score` the possible answers instead of generating one. Every answer gets a number, so nothing has to be parsed, and the share of the best one says how sure the model is.

```python
import nuvec as mx

model, _ = mx.lm.load("mlx-community/Qwen3-8B-4bit")
task = "Is this message A) a complaint, B) a question or C) praise? Answer with one letter.\n\n"
messages = ["Where is my invoice?", "The new release is great!"]
prompts = [[{"role": "user", "content": task + m}] for m in messages]
shares = mx.softmax(model.score(prompts, ["A", "B", "C"], template={"enable_thinking": False}), axis=-1)
print(["ABC"[i] for i in shares.argmax(axis=-1).tolist()])
```

- **Answers** are one token each; any other is an error. Single letters and short common words are one token in most vocabularies.
- **Prompts** are messages, text or token IDs. Pass all in one call: prompts of similar length run together, and what all of them begin with is read once. On an M4 Pro, ten rerank prompts of about 95 tokens take 88 ms with Qwen3-Reranker-0.6B in 4 bits, and 211 ms one after another.
- **Same scores in every batch:** in bfloat16, rounding makes a score depend on the prompts beside it, by up to about 0.3, as in mlx-lm. That can swap passages that are almost equally good. `load(..., float32=True)` computes in float32: the difference falls below 0.001, for about a quarter more time.
- **Where:** `LocalModel::score` in Rust, with `chat_ids` for messages and `model_mut().to_float32()`; `await model.score(prompts, answers)` and `load(source, { float32: true })` in Node.js.
