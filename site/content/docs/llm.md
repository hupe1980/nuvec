+++
title = "Run LLMs in Rust"
description = "Load MLX and Hugging Face checkpoints in Rust, stream answers, get reasoning, tool calls and JSON, and keep conversations fast on Metal, CUDA and CPU."
weight = 90
[extra]
group = "Libraries"
+++

`nuvec::lm` runs the models of mlx-lm in Rust, on Metal, CUDA or the CPU. Try one from the terminal:

```sh
nuvec run mlx-community/Qwen3-0.6B-4bit "Write a haiku about Rust"
```

The GPU is the default device. This page is about Rust; [the command line](@/docs/cli.md), [Python](@/docs/python.md#generate-text-as-with-mlx-lm) and [Node.js](@/docs/javascript.md#how-do-i-run-a-language-model-in-node-js) run the same models.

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

`stream_chat` and `chat` answer messages through the checkpoint's template and need the default `chat` feature. `stream_text` and `generate_text` complete a text as it is, and `stream_ids` continues token IDs.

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

### Generation options

- **End of sequence:** generation stops at the model's end-of-sequence ids (those of `config.json` and `generation_config.json`, as mlx-lm) without yielding them, or at `max_tokens`. `Generation::finish_reason()` says which ended it. With `ignore_eos`, they are ordinary tokens, as in vLLM, and generation runs to `max_tokens` or a stop.
- **Samplers:** greedy (temperature 0, the default), temperature, top-p, min-p, XTC and top-k, with mlx-lm's filters chained in mlx-lm's order. Settings are checked when generation starts (`Sampler::validate`). With `GenerateOptions::seed`, sampled tokens are reproducible, also when batched with other requests.
- **Penalties:** `GenerateOptions::penalties` holds mlx-lm's logits processors: logit bias, and repetition, presence and frequency penalties over the last tokens (20 by default, the prompt included). Speculative and batched generation apply them too; speculative decoding then verifies chains, not trees.
- **Tokenizer:** BPE read from `tokenizer.json`, or from `tiktoken.model` where a checkpoint has only that, special tokens included: byte-level (GPT-2, Llama 3, Qwen 2/3/3.5 and o200k's gpt-oss split patterns), Tekken's (Mistral NeMo, Ministral, Mistral Small 3), and SentencePiece-style with byte fallback (Gemma, Llama 2, Mistral v0.1–v0.3); `encode` adds the tokens the tokenizer's post-processor adds (Llama's `<|begin_of_text|>`), as mlx-lm does; `encode_text` does not. `StreamDecoder` turns token ids into text without splitting multi-byte characters.
- **Cache:** `Generation::cache()` exposes the KV cache (and Gated DeltaNet state) for inspection.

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

### Qwen 4 on a 48 GB Mac

Qwen 4 looks up hashed n-grams in tables that are a third of the checkpoint. Nuvec leaves them in the files and reads the rows a token needs, so keep the checkpoint on a local SSD. `mlx-community/Qwen4-35B-A3B-4bit-text` (31 GB) runs in 22 GB:

| M4 Pro, 32,761-token prompt, alternating runs | Prompt tokens/s | Decoded tokens/s | Peak memory |
|---|---|---|---|
| nuvec | 760 | 48 | 22.5 GB |
| mlx-lm (tables cut down to fit in memory) | 735 | 38 | 23.1 GB |

The first tokens after a restart are slower, until the pages in use are cached.

The `-mtp` checkpoints, such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, include the model's prediction head and decode faster with it, [without a setting](@/docs/speculative-decoding.md). They also open without "trust remote code": nuvec reads their `tiktoken.model` and has the chat format built in.

## How do I stop generation early?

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
- **Times:** `first_token_time()` is when the first token arrived, `first_text_time()` when the first text did, which a possible stop string holds back. Both count from the end of prompt encoding.
- **Leaving early:** drop the iterator. The model stays usable.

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

`Context` is the layer below, for programs that decide themselves what to keep: `read` and `logits` run the model, `checkpoint` and `rewind` go back, `detach` and `attach` take a range of tokens out and put it back, and `nbytes` says what it costs. `read_bytes` says so in advance, and `reserve` [takes the memory first](@/docs/serving.md#how-do-i-write-my-own-scheduler).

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

## Prompt caches

`save_prompt_cache(path, &model, &cache, &metadata)` writes a cache after a prompt (a system prompt, a document) and `load_prompt_cache(path, &model)` reads it back, so a later run continues without recomputing the prompt. The files are mlx-lm's (`save_prompt_cache`, `load_prompt_cache`, `mlx_lm.cache_prompt`): each loads in the other.

## Quantized KV caches

`GenerateOptions::kv_quant` quantizes attention caches as mlx-lm's `kv_bits`, `kv_group_size` and `quantized_kv_start` do. It is off by default; `Some(KvQuant::default())` (8 bits, groups of 64, from 5,000 positions) quantizes each layer's cache once it holds 5,000 positions, then every later write. `KvQuant::bits` takes 2–6 or 8 and `group_size` 32, 64 or 128. `nuvec run --kv-bits 4` sets the bits from the command line. Decoding runs `fast::quantized_attention`, which dequantizes the codes in registers; prompts and verification dequantize the cache into the fused attention, so no score matrix is built. On Qwen3-8B 4-bit at 38K tokens (M4 Pro) an 8-bit cache decodes 1.56× as fast as mlx-lm and prefills 1.3× as fast. With `row_exact` every step runs mlx-lm's composition, so verified rows equal decoded ones. An 8-bit cache in groups of 64 takes 0.53× the memory of a bfloat16 one, 4 bits 0.28×. Sliding-window layers and attention sinks (gpt-oss, Gemma 4) are quantized too; mlx-lm refuses them.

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
