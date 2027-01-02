+++
title = "Fine-tune an LLM with LoRA"
description = "Train LoRA and DoRA adapters or full layers on your own text, chat or completion data with nuvec lora, then run them in Rust, Python, Node.js or mlx-lm."
weight = 94
[extra]
group = "Libraries"
+++

`nuvec lora` trains a LoRA or DoRA adapter, or the last layers in full, on your own examples. Adapters use mlx-lm's format in both directions.

```sh
nuvec lora --model mlx-community/Qwen3-0.6B-4bit --data data --train --iters 1000
nuvec run mlx-community/Qwen3-0.6B-4bit --adapter-path adapters "Hello"
```

`nuvec lora` (also the Python wheel's `nuvec` command) takes `mlx_lm.lora`'s options and defaults, and its YAML files (`--config`, with `lora_parameters`, `optimizer_config` and `lr_schedule`):

- `--fine-tune-type`: `lora`, `dora` or `full` (every parameter of the last `--num-layers` blocks, on a full-precision model);
- `--optimizer`: `adam`, `adamw`, `muon`, `sgd` or `adafactor`;
- `--grad-checkpoint`: each block recomputes its activations in the backward pass;
- `--resume-adapter-file`, `--test` and `--test-batches`, `--grad-accumulation-steps`.

## What does the training data look like?

`--model` is a Hub id or a local directory; the directory `--data` holds `train.jsonl` and, optionally, `valid.jsonl` and `test.jsonl`, in one of mlx-lm's formats (the first row decides):

- `{"text": ...}`: the text, ended with the tokenizer's EOS;
- `{"messages": [...], "tools": [...]}`: the conversation rendered by the checkpoint's chat template;
- `{"prompt": ..., "completion": ...}`: a user message and the assistant's answer.

With `--mask-prompt`, the loss counts only the last message of a chat row, or the completion. The keys can be renamed (`text_feature`, `chat_feature`, `prompt_feature`, `completion_feature` in the `--config` file). Rows, offsets and the batches' order (numpy's permutation from `--seed`) equal mlx-lm's (`Dataset::from_rows`, `Dataset::rows`). On chat rows with `--mask-prompt` (Qwen3-0.6B-4bit), the losses agree with `mlx_lm.lora`'s within 2.2e-3.

## How do I use an adapter?

Every way to run the model takes the directory that training wrote:

| Where | How |
|---|---|
| Command line | `nuvec run <model> --adapter-path adapters` (also `generate` and `bench`) |
| Rust | `model.load_adapter("adapters")?` |
| Python | `LocalModel(source, adapter_path="adapters")` or `lm.load(source, adapter_path="adapters")` |
| Node.js | `load(source, { adapterPath: "adapters" })` |
| mlx-lm | `mlx_lm.generate --adapter-path adapters` |

[Compare an adapter with its base](@/docs/neural-networks.md#compare-an-adapter-with-its-base) before you keep it.

## Can I adapt a mixture-of-experts model?

LoRA on a routed expert learns one pair of factors per expert and keeps the original weights frozen. Default LoRA targets include the last selected blocks’ attention, router and expert projections where present. To adapt only Qwen3 MoE’s routed gate, set `lora_parameters.keys` to `["mlp.switch_mlp.gate_proj"]` in the training config. The independent training fixtures cover full-precision and affine four-bit experts. For attention-only DoRA, select ordinary attention projections explicitly. Expert DoRA and tensor-parallel sharding of attached routed adapters are unsupported. [mlx-lm adapter layout](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py)

## How fast is it?

The loss is computed over row chunks of the output head (`Model::token_losses`), so the `[tokens, vocab]` logits never exist, and each LoRA layer keeps only its input for the backward pass. Against `mlx_lm.lora` on an M4 Pro (batch 4): Qwen3-0.6B-4bit trains at 1.13× its speed at 0.42× its peak memory, Llama-3.2-3B-Instruct-4bit at 1.02× and 0.60×, and with rows of about 2,000 tokens and `--grad-checkpoint` in both, Qwen3-0.6B at 1.03× and 0.28× (`scripts/training/bench_lora.py`).

A row of N real tokens supplies at most N−1 next-token targets. Padding and prompt-masked targets do not contribute to the loss. A batch that loses all supervised targets through masking or truncation fails before training.

## How do I train from Rust?

Call `lora::apply(&mut model, &AdapterConfig::new(16, params).fine_tune_type(..))`, then `tuner::train(&mut model, &mut optimizer, ..)`; `tuner::build_optimizer` and `tuner::build_schedule` take mlx-lm's names, and the loop reports the loss, speed and peak memory as `Event`s.
