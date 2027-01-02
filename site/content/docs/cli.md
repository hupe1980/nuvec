+++
title = "Run local LLMs from the command line"
description = "Chat with local language models, download and check checkpoints, benchmark, fine-tune and transcribe speech from the terminal. All commands and options."
weight = 14
[extra]
group = "Start"
+++

```sh
cargo install nuvec        # or: pip install nuvec, or without installing: uvx nuvec
nuvec run mlx-community/Qwen3-0.6B-4bit
```

| Command | What it does |
|---|---|
| `nuvec run <model> [prompt]` | Chats, or answers one prompt. `/clear` starts over, `/bye` leaves |
| `nuvec generate <model> <prompt>` | Continues a text without the chat template |
| `nuvec pull <model>` | Downloads a model and prints its directory |
| `nuvec inspect <model>` | Checks a downloaded model without loading it |
| `nuvec bench <model> -p 2048 -g 128` | Measures prompt and generation speed as `mlx_lm.benchmark` does |
| `nuvec lora` | [Trains an adapter](@/docs/fine-tuning.md) with `mlx_lm.lora`'s options |
| `nuvec transcribe <file.wav> [model]` | [Turns speech into text](@/docs/speech.md) |
| `nuvec doctor` | Shows the version and which devices work |

`<model>` is a Hugging Face id or a local directory. A flag that has no effect on a command is an error.

## How do I shape the answer?

```sh
nuvec run mlx-community/Qwen3-8B-4bit "Name a color" --schema '{"enum": ["red", "green"]}'
git diff | nuvec run mlx-community/Qwen3-8B-4bit - --system-prompt "Write a commit message"
```

| Option | Effect |
|---|---|
| `--system-prompt TEXT` | Instructions for the whole conversation |
| `--chat-template-config JSON` | Variables of the chat template, such as `{"enable_thinking": false}` |
| `--max-tokens N` | Longest answer, reasoning included (default 2,048) |
| `--stop TEXT` | Ends before this text. Repeatable; `--stop=--x` for text that starts with a dash |
| `--schema`, `--regex`, `--grammar` | [Constrains the output](@/docs/llm.md#how-do-i-get-output-that-fits-a-schema): JSON or a file with it, an expression, a Lark file |
| `--temp`, `--top-p`, `--top-k`, `--min-p`, `--xtc-probability`, `--xtc-threshold`, `--seed` | Sampling as in mlx-lm. Without them the likeliest token is taken |
| `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty` | Penalties over the last 20 tokens |
| `--adapter-path DIR` | Applies a [LoRA or DoRA adapter](@/docs/fine-tuning.md#how-do-i-use-an-adapter) |
| `--kv-bits N` | [Quantizes the KV cache](@/docs/llm.md#quantized-kv-caches) |
| `--device metal`, `cuda` or `cpu` | Picks the device. It fails if the device is not available |

`-` as the prompt reads standard input. After `--`, everything is prompt.

## How do I use it in scripts?

The answer goes to standard output. Reasoning, speeds and progress appear only on a terminal, on standard error. `--json` prints one record instead: text, reasoning, token counts, `prompt_tps`, `generation_tps`, `peak_memory_gb` and `finish_reason` (`eos`, `length` or `stop`). The exit code is 1 for an error, and 2 if `inspect` finds a problem.

## Where do downloads go?

Into the Hugging Face cache that mlx-lm and transformers use. `HF_HOME`, `HF_HUB_CACHE`, `HF_TOKEN`, `HF_ENDPOINT` and `HF_HUB_OFFLINE` apply. Large files arrive in parallel ranges, resume after a break and are checked by SHA-256. `--revision` pins a branch, tag or commit. Downloads need `curl`, which macOS and most Linux systems have; in Rust, pass your own `hub::Transport`.

## How do I check a model before loading it?

`nuvec inspect` reads only metadata and tensor headers:

```sh
nuvec inspect mlx-community/Qwen3.5-9B-4bit
```

`model` and `text` say whether the weights alone, and with the tokenizer, can be used: `ready`, `missing`, `unsupported`, `invalid`, or `unknown` when shards have no index to check against. Each problem names the file and what to do. `nuvec::lm::inspect` and Python's `nuvec.lm.inspect` return the same report, and `--json` prints it with these sizes:

| Field | Bytes |
|---|---|
| `bytes` | of the tensors the model uses |
| `mapped`, `copied` | mapped from the files, or read into memory because a file is not aligned |
| `on_demand` | that stay in the files and are read as tokens need them (Qwen 4's n-gram tables) |

The KV cache and work buffers come on top. The report does not check the values of the weights.
