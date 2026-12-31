+++
title = "Run and fine-tune LLMs in Rust"
description = "Load MLX and Hugging Face checkpoints, stream text, get tool calls, JSON, embeddings and reranking, and train LoRA adapters in Rust on Metal, CUDA and CPU."
weight = 90
[extra]
group = "Libraries"
+++

`nuvec::lm` (default feature `lm` of the `nuvec` crate) runs mlx-lm's models in Rust on CPU, Metal or CUDA: `LocalModel` for text, `generate` for token IDs, `Batch` for many requests and `tuner` for LoRA. The `nuvec` command wraps it (`nuvec run`, `nuvec lora`; see [Command line](#command-line)). On Linux it [uses an NVIDIA GPU](#run-a-model-on-cuda) when one is ready.

From JavaScript, [run the same models in Node.js](@/docs/javascript.md#how-do-i-run-a-language-model-in-node-js) or [run four-bit Qwen3-0.6B or Qwen3-0.6B-Base on WebGPU](@/docs/javascript.md#run-qwen3-in-a-browser) in the browser. The model list below applies to Rust, Python and Node.js.

## Which models are supported?

| Family | `model_type` | Notes |
|---|---|---|
| Llama, Mistral | `llama`, `mistral` | Llama 3 RoPE scaling, tied embeddings |
| Mistral 3, Ministral 3 | `mistral3`, `ministral3` | YaRN, attention scaled by position; `mistral3` around a `ministral3`, `mistral` or `llama` text model |
| Qwen 2, 2.5, 2-VL, 2.5-VL | `qwen2`, `qwen2_vl`, `qwen2_5_vl` | q/k/v biases |
| Qwen 3, 3-VL | `qwen3`, `qwen3_vl` | per-head q/k norms |
| Qwen 3 MoE, 3-VL MoE | `qwen3_moe`, `qwen3_vl_moe` | sparse layers per `decoder_sparse_step`, dense `mlp_only_layers` |
| Qwen 3.5 / 3.6 | `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text` | hybrid Gated DeltaNet and gated attention, partial RoPE, dense or mixture-of-experts |
| Qwen 4 | `qwen4_moe`, `qwen4_moe_text` | Gated DeltaNet and attention over the best 2,048 keys, four residual streams, n-gram embeddings read from the checkpoint's files; no prompt files, pipeline or tensor parallelism |
| gpt-oss | `gpt_oss` | sliding and full layers, attention sinks, YaRN, biased router and experts with the clamped SwiGLU; MXFP4 and affine checkpoints, Hugging Face's MXFP4 originals converted at load |
| Gemma 2 | `gemma2` | sandwich norms, the attention and logit soft caps; no pipeline or tensor parallelism |
| Gemma 3 | `gemma3`, `gemma3_text` | sliding and full layers with their own RoPE, q/k norms; no pipeline or tensor parallelism |
| Gemma 4 | `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text` | sliding and full layers with their own head sizes and RoPE, per-layer inputs, KV-shared layers, K = V, the experts branch, the logit soft cap; no pipeline or tensor parallelism |
| Granite 4 | `granitemoehybrid` | Mamba-2 and attention layers (RoPE or none), experts with a shared MLP or dense MLPs, embedding, residual, attention and logit multipliers; no tensor parallelism |
| LFM2 | `lfm2`, `lfm2_vl`, `lfm2_moe` | gated short convolutions and attention with q/k norms; LFM2-MoE's dense first layers and sigmoid-routed experts (a bias chooses them); no tensor parallelism |

Vision-language checkpoints load their text model: they answer text, not images. The [support matrix](@/docs/support.md#which-mlx-community-models-load) ranks these types by downloads.

`load` accepts a directory or a Hugging Face repository ID and works offline. For an ID, `resolve` prefers the cached `refs/main` snapshot if it contains `config.json`. Otherwise it selects the most recently modified snapshot with that file. A partial snapshot can still lack the tokenizer or weights. Pass a snapshot's directory to pin a revision.

- **mlx-community checkpoints:** affine, MXFP4, MXFP8 and NVFP4, with per-layer modes.
- **Original Hugging Face checkpoints:** fused or per-expert MoE weights and multimodal wrappers; AutoAWQ (4-bit) and GPTQ (4- and 8-bit) are converted at load to MLX's affine layout.
- **Not loaded directly:** Hugging Face MXFP4 (except gpt-oss's originals), FP8, compressed-tensors and ModelOpt checkpoints; convert them with `mlx_lm.convert` first.
- **Memory** depends on file alignment. The loader maps aligned files and by default copies selected tensors from misaligned files. It filters vision and audio weights before loading. Multi-token prediction weights can be read even when the model later discards them. The loader builds the prediction head when the configuration enables it and the checkpoint has its weights, and generation then [drafts with it](@/docs/speculative-decoding.md).
- **Aligned cache:** with `NUVEC_ALIGNED_CACHE=<dir>`, a misaligned checkpoint is copied once into `<dir>` with every tensor at a 256-byte boundary (`nuvec::io::align_safetensors`). Every later load maps that copy without a copy, at the cost of a second copy on disk. The copy is rebuilt when the source's size or modification time changes, and nuvec does not evict copies.
- Loading runs nothing through the model; `Model::warm_up` builds its kernels ahead of a first request.

### Mixture-of-experts checkpoints

Nuvec routes each token to the selected experts and uses their packed weights directly when the checkpoint is quantized. Size the checkpoint budget for all expert weights. On an M4 Pro with 48 GB, nuvec decodes 95.62 tokens/s for Qwen3-30B-A3B-4bit after a 25-token prompt and 75.32 tokens/s for gpt-oss-20b-MXFP4-Q8 after 24 tokens. mlx-lm 0.32.2 decodes 94.38 and 74.04 tokens/s on the same snapshots and prompts. [Machine record](../../benchmarks/qualification/m4-pro-mlx-0.32.5-quick.json)

LoRA on a routed expert learns one pair of factors per expert and keeps the original weights frozen. Default LoRA targets include the last selected blocks’ attention, router and expert projections where present. To adapt only Qwen3 MoE’s routed gate, set `lora_parameters.keys` to `["mlp.switch_mlp.gate_proj"]` in the training config. The independent training fixtures cover full-precision and affine four-bit experts. For attention-only DoRA, select ordinary attention projections explicitly. Expert DoRA and tensor-parallel sharding of attached routed adapters are unsupported. [mlx-lm adapter layout](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py)

### Qwen 4 on a 48 GB Mac

Qwen 4 looks up hashed n-grams in tables that are a third of the checkpoint. Nuvec leaves them in the files and reads the rows a token needs, so keep the checkpoint on a local SSD. `mlx-community/Qwen4-35B-A3B-4bit-text` (31 GB) runs in 22 GB:

| M4 Pro, 32,761-token prompt, alternating runs | Prompt tokens/s | Decoded tokens/s | Peak memory |
|---|---|---|---|
| nuvec | 760 | 48 | 22.5 GB |
| mlx-lm (tables cut down to fit in memory) | 735 | 38 | 23.1 GB |

The first tokens after a restart are slower, until the pages in use are cached.

The `-mtp` checkpoints, such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, include the model's prediction head and decode faster with it, [without a setting](@/docs/speculative-decoding.md). They also open without "trust remote code": nuvec reads their `tiktoken.model` and has the chat format built in.

## Inspect a local checkpoint

```sh
nuvec inspect mlx-community/Qwen3.5-9B-4bit --json
```

`--json` writes one versioned object to stdout, and `--revision` picks a cached branch, tag or commit. Exit code 0 means the model and tokenizer passed structural checks, 2 that the report contains findings, 1 an execution or I/O error.

For example, a partial cache with a missing `tokenizer.json` can report `model: Ready` and `text: Missing`. Restore the matching tokenizer or pass the complete revision directory. A missing indexed shard names the file to restore. For unindexed shards, `Unknown` means completeness cannot be determined. If two fallback snapshots have the same modification time, the lexicographically first revision wins.

In Rust, `nuvec::lm::inspect(source)?` and `inspect_revision` return the same report. It reads local metadata and tensor headers, skips unrelated adapters and never builds an aligned cache. The inspector accepts refs up to 4 KiB, configurations up to 4 MiB, and index and tokenizer metadata up to 64 MiB each. Use a stable snapshot. A report cannot authenticate payloads, validate every layer shape or guarantee that a request fits.

| Field | Interpretation |
|---|---|
| `bytes` | Selected logical tensor bytes in the original files |
| `mapped` | Original-layout page ranges mapped for selected tensors |
| `copied` | Original-layout bytes copied by the ordinary reader |
| `on_demand` | Bytes that stay in the files and are read as tokens need them (Qwen 4's n-gram tables) |
| `files`, `issues`, `warnings` | Per-shard breakdown, suggested repairs and conversion caveats |

Totals cover successfully inspected files. Runtime conversion, KV state and workspaces can change memory use. Inspection is optional. Opening a model does not repeat the inspection.

## How do I search my own texts?

Embed them with an embedding checkpoint. Each text becomes a vector of length 1, and the product of two vectors says how close the texts are. `embed` is on `LocalModel` in Rust and Python and on the model in Node.js.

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

## How do I classify text with a language model?

Ask a chat model and `score` the possible answers instead of generating one. Every answer gets a number, so nothing has to be parsed, and the share of the best one says how sure the model is.

```python
import nuvec as mx

model, _ = mx.lm.load("mlx-community/Qwen3-8B-4bit")
task = "Is this message A) a complaint, B) a question or C) praise? Answer with one letter.\n\n"
messages = ["Where is my invoice?", "The new release is great!"]
prompts = [[{"role": "user", "content": task + m}] for m in messages]
shares = mx.softmax(model.score(prompts, ["A", "B", "C"], enable_thinking=False), axis=-1)
print(["ABC"[i] for i in shares.argmax(axis=-1).tolist()])
```

- **Answers** are one token each; any other is an error. Single letters and short common words are one token in most vocabularies.
- **Prompts** are messages, text or token IDs. Pass all in one call: prompts of similar length run together, and what all of them begin with is read once. On an M4 Pro, ten rerank prompts of about 95 tokens take 88 ms with Qwen3-Reranker-0.6B in 4 bits, and 211 ms one after another.
- **Same scores in every batch:** in bfloat16, rounding makes a score depend on the prompts beside it, by up to about 0.3, as in mlx-lm. That can swap passages that are almost equally good. `load(..., float32=True)` computes in float32: the difference falls below 0.001, for about a quarter more time.
- **Where:** `LocalModel::score` in Rust, with `chat_ids` for messages and `model_mut().to_float32()`; `await model.score(prompts, answers)` and `load(source, { float32: true })` in Node.js.

## Run a model on CUDA

On a [supported NVIDIA host](@/docs/gpu.md#does-nuvec-support-cuda) the GPU is the default device, so every command and example on this page uses it:

```sh
nuvec run mlx-community/Qwen3-8B-4bit "Write a haiku about Rust"
```

To choose a device in the source checkout's example, pass `--device cuda`, `metal` or `cpu`. An explicit request fails if that backend is unavailable.

## First GPU request

Check `nuvec::metal::METALLIB_MODE` without initializing the device. `MetallibMode::RuntimeSource` means the first GPU operation can spend considerable time compiling shaders. `Precompiled` means the binary contains the compiled library. `Unavailable` means the target has no Metal support. Inspecting local metadata does not require shader compilation.

For frequent short-lived commands on macOS, install the Metal toolchain and require the compiled library when building. The environment flag turns fallback into a build error.

```sh
xcodebuild -downloadComponent MetalToolchain
xcrun metal --version
NUVEC_REQUIRE_METALLIB=1 cargo build --release -p nuvec --example generate
```

Measure first use separately from warmed throughput. Keep a loaded `LocalModel` around across requests.

## How do I generate text?

```rust,no_run
use nuvec::lm::{GenerateOptions, LocalModel, OutputEvent, Stop, chat::message};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let options = GenerateOptions {
        max_tokens: 96,
        stop: Stop::strings(model.tokenizer(), ["<END>", "###"])?,
        ..Default::default()
    };
    let messages = [message("user", "What is unified memory?")];
    let mut answer = model.stream_chat(&messages, Default::default(), options)?;
    for event in answer.by_ref() {
        if let OutputEvent::Text(text) = event? {
            print!("{text}");
        }
    }
    let run = answer.generation();
    eprintln!("{:?} after {} tokens", run.finish_reason(), run.generated_tokens());
    Ok(())
}
```

`stream_chat` and `chat` answer messages through the checkpoint's template and need the default `chat` feature. `stream_text` and `generate_text` complete a text as it is, and `stream_ids` continues token IDs. `nuvec run` and the `generate` example apply the checkpoint's template when present; the example rejects chat options with `--ignore-chat-template` or a missing template.

### How do I get reasoning and tool calls?

An answer to messages arrives in parts: `Text`, `Reasoning`, and for each call of a tool `CallStart`, the pieces of its JSON arguments, and `CallEnd` with the whole call. `chat` collects them. The checkpoint decides the format: Qwen, Hermes, Mistral, Gemma, gpt-oss, GLM, LongCat, Kimi, MiniMax, MiniCPM and LFM2 models each write calls in their own way. Calls in any other format stay in the text.

```rust,no_run
use nuvec::io::json;
use nuvec::lm::{LocalModel, RenderOptions, chat::message};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let tools = json::parse(
        br#"[{"type": "function", "function": {"name": "weather", "parameters":
            {"type": "object", "properties": {"city": {"type": "string"}}}}}]"#,
    )?;
    let mut messages = vec![message("user", "What is the weather in Oslo?")];
    let render = RenderOptions::new().tools(tools);
    let answer = model.chat(&messages, render.clone(), Default::default())?;
    messages.push(answer.output.message());
    for call in &answer.output.calls {
        println!("{}({})", call.name, call.arguments);
        messages.push(message("tool", "4 °C, rain"));
    }
    let answer = model.chat(&messages, render, Default::default())?;
    println!("{}", answer.output.text);
    Ok(())
}
```

A call's `valid` says that its arguments are a complete JSON object. Tools for a checkpoint whose chat template takes none are an error. Unless [the call was constrained](#how-do-i-get-output-that-fits-a-schema), check them against the tool's schema before you act on them: the model can name a tool that does not exist. To parse tokens from your own loop or a `Batcher`, take an `OutputParser` from `model.output_parser(&ids, &tools)`.

### How do I get output that fits a schema?

Compile a `Grammar` for the model and pass it as `GenerateOptions::constraint`. Every token is then chosen among those the grammar allows, so output that ends by itself fits. Only `max_tokens` or a stop can cut it short.

```rust,no_run
use nuvec::lm::{GenerateOptions, Grammar, LocalModel, chat::message};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let schema = r#"{"type": "object", "required": ["city", "population"], "properties":
        {"city": {"type": "string"}, "population": {"type": "integer"}}}"#;
    let options = GenerateOptions {
        max_tokens: 2048,
        constraint: Some(model.constraint(&Grammar::json_schema(schema)?)?),
        ..Default::default()
    };
    let messages = [message("user", "What is the largest city of Norway?")];
    let answer = model.chat(&messages, Default::default(), options)?;
    println!("{}", answer.output.text); // {"city": "Oslo", "population": 709037}
    Ok(())
}
```

- **Grammars:** a JSON schema, a regular expression (Rust's syntax), a [Lark grammar](https://github.com/guidance-ai/llguidance/blob/main/docs/syntax.md), or tool calls. A schema that cannot be enforced exactly, such as one with `uniqueItems`, is refused with the construct's name before anything runs. Of the 9,558 real-world schemas of [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench), 89% are accepted, mostly in a few milliseconds.
- **Tool calls:** with `model.tool_calls(&tools, ToolChoice::Auto)?` the model writes what it wants, but a call it starts fits the tool's schema. `ToolChoice::Required` makes it call one or more of the tools, `ToolChoice::Tool("weather")` that one. Calls are in the model's own format. gpt-oss and Kimi K3 start a call without a token of its own, so for them calls can only be required.
- **Reasoning:** in answers to messages the model still reasons freely; the grammar applies to what follows. Allow for the reasoning in `max_tokens`.
- **Cost:** the mask is computed on the CPU while the GPU runs the next forward pass. On an M4 Pro, a JSON schema adds 0.3% to the time per token of Qwen3-8B-4bit and 1.3% to that of Qwen3-0.6B-4bit. A model's first grammar takes up to half a second to read the vocabulary; later ones compile in under a millisecond for small schemas.
- **Your own loop:** `Constraint::mask` gives the allowed tokens as bits, `accept` takes the chosen one, and a clone continues by itself. `constrain::GrammarCompiler` needs only a tokenizer or a list of token bytes.
- **Limits:** a constrained request runs without drafts. `speculative_generate` and `min_tokens` refuse a constraint.

The engine is [llguidance](https://github.com/guidance-ai/llguidance), in Rust as well.

### What do text streams yield?

Chunks contain nonempty UTF-8 text. A stop sequence can span tokens. The stream withholds possible prefixes and counts emitted IDs even if a string stop hides their text. Exhaust the iterator for the final reason. Dropping it abandons the request and leaves the model reusable. For a buffered result, `model.generate_text(text, options)?` returns `text`, `prompt_tokens`, `generated_tokens` and `finish_reason`. Use `nuvec::lm::generate` directly for individual IDs or cache access.

### Stop strings and streaming latency

Repeat the `generate` example's `--stop` to end a response at any of several literal delimiters. Backslashes are kept literally. Use `--stop=--marker` for option-like text.

```sh
cargo run --release -p nuvec --example generate -- \
  --model "$MODEL" --prompt "Name one planet" --stop "." --stop "<END>" --raw-output
```

Supply up to 64 strings of 1–1024 UTF-8 bytes each. If several matches complete in one token, the earliest starting position wins, then list order. The matched text and any trailing bytes in that token stay hidden. [Stops](#stops) covers the Rust API.

`output.first_token_time()` measures the first token readback. `output.first_text_time()` measures when the iterator returns its first visible fragment, even if it arrives during the final flush. Both start after prompt encoding and include time between polls. A stop at byte zero can yield a token count of one and `None` for first text.

### Generation options

- **End of sequence:** generation stops at the model's end-of-sequence ids (those of `config.json` and `generation_config.json`, as mlx-lm) without yielding them, or at `max_tokens`. `Generation::finish_reason()` says which ended it. With `ignore_eos`, they are ordinary tokens, as in vLLM, and generation runs to `max_tokens` or a stop.
- **Samplers:** greedy (temperature 0, the default), temperature, top-p, min-p, XTC and top-k, with mlx-lm's filters chained in mlx-lm's order. Settings are checked when generation starts (`Sampler::validate`). With `GenerateOptions::seed`, sampled tokens are reproducible, also when batched with other requests.
- **Penalties:** `GenerateOptions::penalties` holds mlx-lm's logits processors: logit bias, and repetition, presence and frequency penalties over the last tokens (20 by default, the prompt included). Speculative and batched generation apply them too; speculative decoding then verifies chains, not trees.
- **Tokenizer:** BPE read from `tokenizer.json`, or from `tiktoken.model` where a checkpoint has only that, special tokens included: byte-level (GPT-2, Llama 3, Qwen 2/3/3.5 and o200k's gpt-oss split patterns), Tekken's (Mistral NeMo, Ministral, Mistral Small 3), and SentencePiece-style with byte fallback (Gemma, Llama 2, Mistral v0.1–v0.3); `encode` adds the tokens the tokenizer's post-processor adds (Llama's `<|begin_of_text|>`), as mlx-lm does; `encode_text` does not. `StreamDecoder` turns token ids into text without splitting multi-byte characters.
- **Cache:** `Generation::cache()` exposes the KV cache (and Gated DeltaNet state) for inspection.

### Generate with a saved adapter

Point `--adapter-path` at a directory containing `adapter_config.json` and `adapters.safetensors`. The generator loads the base checkpoint, attaches the saved factors and uses inference mode. To pipe exact output to a file, use `--raw-output`. It preserves trailing whitespace and sends one `GENERATE` JSON record to stderr.

```sh
cargo run --quiet --release -p nuvec --example generate -- \
  --model "$model" --adapter-path "$adapter" --prompt "Return a Rust integer expression for 2 GiB." \
  --max-tokens 64 --raw-output > answer.txt
```

The record includes prompt and generated token counts, generation time in seconds and peak allocator bytes when available. Generation time includes decoding and writing the response. Model loading and tokenization precede that timer. The allocator peak excludes mapped weights. Omit `--adapter-path` for the base model. [Retain a scored adapter](@/docs/neural-networks.md#compare-an-adapter-with-its-base)

## Chat templates

`nuvec::lm::chat` renders a checkpoint's own chat template exactly as transformers' `apply_chat_template` does (feature `chat`, on by default; pure-Rust `minijinja` in transformers' environment):

```rust,no_run
use nuvec::io::json;
use nuvec::lm::chat::{ChatTemplate, RenderOptions};

fn main() -> nuvec::Result<()> {
    let dir = nuvec::lm::resolve("mlx-community/Qwen3-8B-4bit")?;
    let template = ChatTemplate::from_dir(&dir)?;
    let tokenizer = nuvec::lm::Tokenizer::from_dir(dir)?;
    let messages = json::parse(
        br#"[{"role": "system", "content": "Be brief."},
                                {"role": "user", "content": "Hi!"}]"#,
    )?;
    let options = RenderOptions::new()
        .generation_prompt(true)
        .arg("enable_thinking", json::Json::Bool(false));
    let text = template.render(messages.as_array().unwrap(), &options)?;
    let ids = template.encode(&tokenizer, messages.as_array().unwrap(), &options)?;
    Ok(())
}
```

- **Sources:** `tokenizer_config.json`'s `chat_template` (one, or a named list), `chat_template.jinja` and `additional_chat_templates/*.jinja`, in transformers' precedence. Qwen 4 checkpoints that define their chat format only in Python code get nuvec's own template: nuvec never runs a checkpoint's code. With tools, `tool_use` is chosen when it exists. `TokenizerConfig` holds the special tokens the templates read (`bos_token`, `eos_token`, …).
- **Options:** tools, documents, a generation prompt or a continued final message, template arguments (`enable_thinking`, …), and the time `strftime_now` reads (UTC when unset; transformers uses the local time).
- **Exactness:** text and, for messages that spell no control token, ids equal transformers 5.22.1's for 38 mlx-community checkpoints (Qwen 2.5 to 3.6 and Qwen-VL, Llama 3.x, Mistral, Ministral, Gemma 2 to 4, gpt-oss) over 42 cases each, including tools, tool calls, reasoning and Python's number and `json.dumps` spelling (`scripts/fixtures/chat_fixtures.py`).
- **Control tokens in messages:** `encode` keeps them text, so a web page that a tool returns cannot end the turn with `<|im_end|>` and start one of its own. In system messages, tool definitions and what the assistant said, words of the output format such as `<think>` still count. `RenderOptions::control_tokens(true)` gives transformers' ids. For your own prompts, `Tokenizer::encode_spans` takes the ranges to keep as text and returns each token's bytes.
- **Errors:** a template's `raise_exception` (for example "roles must alternate") is an error carrying its message.

## Stops

`GenerateOptions::stop` ends generation at stop tokens or stop strings, as vLLM's `stop_token_ids` and `stop`; `min_tokens` delays every ending:

```rust,no_run
use nuvec::lm::{FinishReason, GenerateOptions, Stop, TextStream, generate, load};

fn main() -> nuvec::Result<()> {
    let (model, tokenizer) = load("mlx-community/Qwen3-8B-4bit")?;
    let prompt = tokenizer.encode("Q: Name three planets.\nA:");
    let options = GenerateOptions {
        stop: Stop::strings(&tokenizer, ["\nQ:", "\n\n"])?
            .with_tokens(tokenizer.token_id("<|im_end|>")),
        min_tokens: 4,
        ..Default::default()
    };
    let mut text = TextStream::new(&tokenizer, &options);
    let mut generation = generate(&model, &prompt, options)?;
    for id in generation.by_ref() {
        print!("{}", text.push(id?));
    }
    print!("{}", text.finish());
    if let Some(FinishReason::Stop(stopped)) = generation.finish_reason() {
        eprintln!("\nstopped at {stopped:?}");
    }
    Ok(())
}
```

- **Stop tokens** end generation like end-of-sequence, and are not yielded.
- **Stop strings** are matched on the bytes of the generated text as the tokenizer decodes it, so a stop string still matches when it spans tokens or splits a character. Generation ends at the token that completes the earliest match. That token is yielded, since tokens are atomic, and `Stopped::String { index, cut }` says which string matched and how many bytes to cut from the end of the decoded output. `TextStream` applies the cut and holds back any text that could begin a stop string, so streamed text never shows one, even in part. A request may have up to 64 stop strings of at most 1 KB each. `Stop::strings` reads every token's bytes once, so build it once and clone it for each request.
- **`min_tokens`:** the first `min_tokens` tokens are never end-of-sequence or stop tokens (their probability is zero), and no stop string ends generation before then.
- **The same everywhere:** `generate`, `Model::generate`, `Batcher` and `speculative_generate` end alike, with the same finish reasons. A stop inside an accepted draft ends speculative decoding at that token.

## How do I keep a conversation fast?

Give every request of a conversation the same `Session`. The model then reads only what is new.

```rust,no_run
use nuvec::lm::{GenerateOptions, LocalModel, Session, chat::message};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let session = Session::new();
    let mut messages = Vec::new();
    for question in ["What is a monad?", "Show one in Rust."] {
        messages.push(message("user", question));
        let options = GenerateOptions { session: Some(session.clone()), ..Default::default() };
        let answer = model.chat(&messages, Default::default(), options)?;
        println!("{} ({} tokens reused)", answer.output.text, answer.cached_tokens);
        messages.push(answer.output.message());
    }
    session.save("monads.safetensors", model.model())
}
```

- **First token:** on an M4 Pro, the second question about a 3,200-token document gets its first token after 0.06 s instead of 6.8 s (Qwen3-8B-4bit).
- **Prompts stay whole.** Each one is compared with what was read, and the session goes back to where they part, also after you edit or drop messages. Models with recurrent layers or sliding windows go back to one of four checkpoints instead.
- **Files:** `Session::load(path, model)` continues where `save` stopped. A saved 4,000-token session reaches the first token of the next turn in 63 ms (mlx-lm's prompt cache: 65 ms). A file of another model, quantization or adapter is refused. The file holds the conversation, readable to whoever can open it.
- **Limits:** a session belongs to one model and answers one request at a time. [Batches](@/docs/serving.md) take sessions too. An answer can differ in low bits from one that read everything at once, as with mlx-lm's prompt cache.

`nuvec run` keeps a session while you chat. Python and Node.js have `model.session()`.

`Context` is the layer below, for programs that decide themselves what to keep: `read` and `logits` run the model, `checkpoint` and `rewind` go back, `detach` and `attach` take a range of tokens out and put it back, and `nbytes` says what it costs.

## Prompt caches

`save_prompt_cache(path, &model, &cache, &metadata)` writes a cache after a prompt (a system prompt, a document) and `load_prompt_cache(path, &model)` reads it back, so a later run continues without recomputing the prompt. The files are mlx-lm's (`save_prompt_cache`, `load_prompt_cache`, `mlx_lm.cache_prompt`): each loads in the other.

## Quantized KV caches

`GenerateOptions::kv_quant` quantizes attention caches as mlx-lm's `kv_bits`, `kv_group_size` and `quantized_kv_start` do. It is off by default; `Some(KvQuant::default())` (8 bits, groups of 64, from 5,000 positions) quantizes each layer's cache once it holds 5,000 positions, then every later write. `KvQuant::bits` takes 2–6 or 8 and `group_size` 32, 64 or 128. The `generate` example exposes it as `--kv-bits`, `--kv-group-size`, `--quantized-kv-start` and `--kv-rotate`. Decoding runs `fast::quantized_attention`, which dequantizes the codes in registers; prompts and verification dequantize the cache into the fused attention, so no score matrix is built. On Qwen3-8B 4-bit at 38K tokens (M4 Pro) an 8-bit cache decodes 1.56× as fast as mlx-lm and prefills 1.3× as fast. With `row_exact` every step runs mlx-lm's composition, so verified rows equal decoded ones. An 8-bit cache in groups of 64 takes 0.53× the memory of a bfloat16 one, 4 bits 0.28×. Sliding-window layers and attention sinks (gpt-oss, Gemma 4) are quantized too; mlx-lm refuses them.

`KvQuant { rotate: true, .. }` rotates keys and queries by the Hadamard transform, which spreads outlier features over the head and lowers the quantization error. On Qwen3-8B 4-bit (8,192 tokens of English, perplexity; the `perplexity` example):

| Cache | Perplexity | Passkey at 19K tokens (3 depths) |
|---|---:|---:|
| bfloat16 | 12.65 | 3 of 3 |
| 8 bits | 12.65 | 3 of 3 |
| 4 bits | 14.13 | 3 of 3 |
| 4 bits, rotated keys | 13.10 | 3 of 3 |
| 3 bits | 23.63 | 0 of 3 |
| 3 bits, rotated keys | 14.69 | 3 of 3 |

Rotating keys preserves the cache size. Head dimensions must be multiples of the group size. Unrotated quantized prompt caches save and load in mlx-lm’s `QuantizedKVCache` format. In a `Batcher`, each request chooses for itself.

## How generation is fast

- **Chunked prefill** (2,048 tokens at a time, as mlx-lm) with the cache written once per position.
- **A pipelined decode loop:** step *n + 1* is built and submitted while the GPU still runs step *n*; token *n* is read afterwards. The KV cache is updated in place, even while the previous step is still in flight.
- **MLX's kernels** for every hot operation, mlx-lm's compiled activations, and fused kernels that shorten each layer's chain of dependent dispatches (residual add + norm; q/k norm + RoPE + cache write; mixture-of-experts routing and weighting).
- **Wired memory** while generating (`WiredLimit`), as mlx-lm does, so weights are not paged out between steps. The allocator's cache is emptied where mlx-lm empties it: after each prefill chunk, after the first generated token and every 256 after it, and every 512 `Batcher` steps.

See [benchmarks](@/docs/benchmarks.md) for the numbers and [speculative decoding](@/docs/speculative-decoding.md) for going beyond them.

To answer several people at once, [serve many requests](@/docs/serving.md) with a `Batch`.

## Several Macs: pipeline parallelism

A model too large for one Mac runs across several, one pipeline stage per Mac, as mlx-lm's `--pipeline`. Each rank runs a contiguous range of the layers: rank 0 the last, the highest rank the first.
- **Stages:** the stages pass each token's hidden state on with `send`/`recv`, a few kilobytes per token per link, so an ordinary Ethernet or Wi-Fi network is enough.
- **Loading:** each rank reads only its stage's tensors. The embeddings are read on the first stage only, the final norm and head on the last only (and the embeddings there too when they are tied).
- **Sampling:** only rank 0 computes the head and samples. Every rank receives its tokens, so `generate` and `Batcher` yield the same events on every rank, even on Macs of different GPU generations.

Start one process per Mac with MLX's launcher (the ring over TCP, or JACCL over Thunderbolt 5), each running the same program:

```rust,no_run
use nuvec::lm::{GenerateOptions, Split, generate, load_model_pipelined};

fn main() -> nuvec::Result<()> {
    let group = nuvec::distributed::init(true)?;
    let model =
        load_model_pipelined("/models/Qwen3-32B-4bit", &group, Split::memory())?;
    let options = GenerateOptions {
        seed: Some(0),
        ..GenerateOptions::default()
    };
    for token in generate(&model, &[9707, 11], options)? {
        let _token = token?; // the same on every rank
    }
    Ok(())
}
```

**Split:**
- `Split::Even` is mlx-lm's even split (the extra layers go to the low ranks).
- `Split::Layers(vec![..])` gives the layers per rank, rank 0 first.
- `Split::memory()` sizes each stage by the Mac's free GPU memory, keeping 15% free for the KV cache. A group too small for the model fails on every rank before loading, naming the bytes.
- `Model::pipeline(&group, split)` does the same on a model already loaded whole.

**Serving:** a `Batcher` over a pipelined model splits the running requests into one micro-batch per stage and keeps them all in flight, so every Mac works on a different one. One request decodes at about one stage's speed plus the network hops; concurrent requests fill the pipeline. `BatcherOptions { micro_batches: Some(1), .. }` steps them as one batch.

**Limits:**
- Gemma models are not supported; mlx-lm does not pipeline them either.
- Speculative decoding on a pipelined model is an error.
- A Mac that leaves fails every rank's pending step, naming it, within the distributed timeout.

### Tensor parallelism

To decode one request faster across Macs cabled with Thunderbolt 5 (JACCL), split every layer instead, as mlx-lm's `model.shard(group)`. Each Mac keeps a slice of every attention, MLP, expert and Gated DeltaNet projection, and each layer's two outputs are summed over the group. An untied output head is split by vocabulary when the vocabulary divides. With greedy or seeded sampling every rank samples the same token from its own logits, as mlx-lm; otherwise rank 0 samples and shares its token.

```rust,no_run
use nuvec::lm::{GenerateOptions, generate, load_model_sharded};

fn main() -> nuvec::Result<()> {
    let group = nuvec::distributed::init(true)?;
    let model = load_model_sharded("/models/Qwen3-30B-A3B-4bit", &group)?;
    for token in generate(&model, &[9707, 11], GenerateOptions::default())? {
        let _token = token?;
    }
    Ok(())
}
```

- `Model::shard(&group)` does the same on a loaded model.
- Sizes that do not divide (heads, hidden units, whole quantization groups) are an error naming the layer, and the model is left as it was. With fewer key/value heads than ranks, the ranks share them.
- Every rank adds its partial sums in its own order, so logits match the single-process ones to within rounding, not bit for bit.
- Gemma models are not supported, and a model is either pipelined or sharded, not both.

Two ranks over Ethernet are slower than one Mac (an all-reduce per layer per token), so tensor parallelism is for JACCL.

[`crates/nuvec/examples/pipeline_generate.rs`](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/examples/pipeline_generate.rs) (`--tensor` for tensor parallelism) is a ready-made program for `mlx.launch`.

## Fine-tuning

`nuvec::lm::tuner` supports mlx-lm's JSONL datasets, sorted padded batches, the masked next-token loss, a compiled step over the model and any optimizer (gradient accumulation included), validation, and the trained weights saved in mlx-lm's layout (`mlx_lm.generate --adapter-path` loads them).

```sh
nuvec lora \
    --model models/Qwen3-0.6B-4bit --data data --train --iters 1000 --batch-size 4
```

`nuvec lora` (also the Python wheel's `nuvec` command) takes `mlx_lm.lora`'s options and defaults, and its YAML files (`--config`, with `lora_parameters`, `optimizer_config` and `lr_schedule`):

- `--fine-tune-type`: `lora`, `dora` or `full` (every parameter of the last `--num-layers` blocks, on a full-precision model);
- `--optimizer`: `adam`, `adamw`, `muon`, `sgd` or `adafactor`;
- `--grad-checkpoint`: each block recomputes its activations in the backward pass;
- `--resume-adapter-file`, `--test` and `--test-batches`, `--grad-accumulation-steps`.

`--model` is a local model directory; `--data` holds `train.jsonl` and, optionally, `valid.jsonl` and `test.jsonl`, in one of mlx-lm's formats (the first row decides):

- `{"text": ...}`: the text, ended with the tokenizer's EOS;
- `{"messages": [...], "tools": [...]}`: the conversation rendered by the checkpoint's chat template;
- `{"prompt": ..., "completion": ...}`: a user message and the assistant's answer.

With `--mask-prompt`, the loss counts only the last message of a chat row, or the completion. The keys can be renamed (`text_feature`, `chat_feature`, `prompt_feature`, `completion_feature` in the `--config` file). Rows, offsets and the batches' order (numpy's permutation from `--seed`) equal mlx-lm's (`Dataset::from_rows`, `Dataset::rows`). On chat rows with `--mask-prompt` (Qwen3-0.6B-4bit), the losses agree with `mlx_lm.lora`'s within 2.2e-3.

The loss is computed over row chunks of the output head (`Model::token_losses`), so the `[tokens, vocab]` logits never exist, and each LoRA layer keeps only its input for the backward pass. Against `mlx_lm.lora` on an M4 Pro (batch 4): Qwen3-0.6B-4bit trains at 1.13× its speed at 0.42× its peak memory, Llama-3.2-3B-Instruct-4bit at 1.02× and 0.60×, and with rows of about 2,000 tokens and `--grad-checkpoint` in both, Qwen3-0.6B at 1.03× and 0.28× (`scripts/training/bench_lora.py`).

A row of N real tokens supplies at most N−1 next-token targets. Padding and prompt-masked targets do not contribute to the loss. A batch that loses all supervised targets through masking or truncation fails before training. The [training capacity guide](@/docs/neural-networks.md#find-a-training-workload-that-fits) gives commands for measuring actual sequence-length and memory limits.

From your own code: `lora::apply(&mut model, &AdapterConfig::new(16, params).fine_tune_type(..))`, then `tuner::train(&mut model, &mut optimizer, ..)`; `tuner::build_optimizer` and `tuner::build_schedule` take mlx-lm's names, and the loop reports the loss, speed and peak memory as `Event`s.

## Command line

```sh
cargo install nuvec                           # or: pip install nuvec
nuvec pull mlx-community/Qwen3-8B-4bit            # download once
nuvec run mlx-community/Qwen3-8B-4bit             # chat; /clear and /bye, reasoning dimmed
nuvec run mlx-community/Qwen3-8B-4bit "Explain borrow checking" --temp 0.7 --top-p 0.9
nuvec run mlx-community/Qwen3-8B-4bit "Name a color" --schema '{"enum": ["red", "green"]}'
nuvec generate mlx-community/Qwen3-8B-4bit "fn main() {"   # raw prompt, no template
nuvec bench mlx-community/Qwen3-8B-4bit -p 2048 -g 128    # as mlx_lm.benchmark
nuvec lora --model mlx-community/Qwen3-0.6B-4bit --data data --train   # as mlx_lm.lora
nuvec inspect mlx-community/Qwen3-8B-4bit
nuvec transcribe meeting.wav                  # speech to text (Parakeet-TDT, or name a Whisper model)
nuvec doctor
```

`<model>` is a Hub id or a local directory. Downloads go into the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME`), honour `HF_TOKEN`, `HF_ENDPOINT` and `HF_HUB_OFFLINE`, split large files into parallel ranges, resume and check SHA-256. They use the system `curl`; in Rust, pass your own `hub::Transport`. `--revision` pins a branch, tag or commit. An answer has at most 2,048 tokens; `--max-tokens` changes that. A flag that has no effect on the command is an error, and what follows `--` is no flag. Sampling flags follow mlx-lm: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--xtc-probability`, `--xtc-threshold`, `--repetition-penalty`, `--presence-penalty` and `--frequency-penalty`. `--schema` (JSON or a file), `--regex` and `--grammar` (a file) [constrain the output](#how-do-i-get-output-that-fits-a-schema). `--json` prints one record with the text, reasoning, token counts, `prompt_tps`, `generation_tps` and peak memory.

The bundled example exposes every generation option:

```sh
cargo run --release -p nuvec --example generate -- \
    --model mlx-community/Qwen3-8B-4bit --prompt "Explain borrow checking" \
    --max-tokens 256 --temp 0.7 --top-p 0.9
```

As `mlx_lm.generate`, the prompt goes through the checkpoint's chat template: `--system-prompt`, `--prefill-response` (the start of the answer), `--chat-template-config '{"enable_thinking": false}'` (template arguments) and `--ignore-chat-template` (the raw prompt). `--min-p` and `--top-k` set the other samplers.
