+++
title = "Run and fine-tune LLMs in Rust"
description = "How to load MLX and Hugging Face checkpoints, stream text, serve batched requests, split models across Macs and train LoRA adapters with nuvec::lm and the nuvec command."
weight = 90
[extra]
group = "Libraries"
+++

`nuvec::lm` (default feature `lm` of the `nuvec` crate) runs mlx-lm's models in Rust on CPU, Metal or CUDA: `LocalModel` for text, `generate` for token IDs, `Batcher` for many requests and `tuner` for LoRA. The `nuvec` command wraps it (`nuvec run`, `nuvec lora`; see [Command line](#command-line)). [Check CUDA support](#run-qwen3-on-cuda) before choosing a model for NVIDIA hardware.

For browser inference, [run four-bit Qwen3-0.6B or Qwen3-0.6B-Base on WebGPU](@/docs/javascript.md#run-qwen3-in-a-browser) with two local files. The model list below covers the Rust runtime.

## Which models are supported?

| Family | `model_type` | Notes |
|---|---|---|
| Llama, Mistral | `llama`, `mistral` | Llama 3 RoPE scaling, tied embeddings |
| Qwen 2 | `qwen2` | q/k/v biases |
| Qwen 3 | `qwen3` | per-head q/k norms |
| Qwen 3 MoE | `qwen3_moe` | sparse layers per `decoder_sparse_step`, dense `mlp_only_layers` |
| Qwen 3.5 / 3.6 | `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text` | hybrid Gated DeltaNet and gated attention, partial RoPE, dense or mixture-of-experts |
| gpt-oss | `gpt_oss` | sliding and full layers, attention sinks, YaRN, biased router and experts with the clamped SwiGLU; MXFP4 and affine checkpoints, Hugging Face's MXFP4 originals converted at load |
| Gemma 4 | `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text` | sliding and full layers with their own head sizes and RoPE, per-layer inputs, KV-shared layers, K = V, the experts branch, the logit soft cap; vision and audio weights are skipped |
| Granite 4 | `granitemoehybrid` | Mamba-2 and attention layers (RoPE or none), experts with a shared MLP or dense MLPs, embedding, residual, attention and logit multipliers; no paged `Batcher` or tensor parallelism |
| LFM2 | `lfm2`, `lfm2_moe` | gated short convolutions and attention with q/k norms; LFM2-MoE's dense first layers and sigmoid-routed experts (a bias chooses them); no paged `Batcher` or tensor parallelism |

`load` accepts a directory or a Hugging Face repository ID and works offline. For an ID, `resolve` prefers the cached `refs/main` snapshot if it contains `config.json`. Otherwise it selects the most recently modified snapshot with that file. A partial snapshot can still lack the tokenizer or weights. Pass an explicit snapshot directory to pin a revision.

- **mlx-community checkpoints:** affine, MXFP4, MXFP8 and NVFP4, with per-layer modes.
- **Original Hugging Face checkpoints:** fused or per-expert MoE weights and multimodal wrappers; AutoAWQ (4-bit) and GPTQ (4- and 8-bit) are converted at load to MLX's affine layout.
- **Not loaded directly:** Hugging Face MXFP4 (except gpt-oss's originals), FP8, compressed-tensors and ModelOpt checkpoints; convert them with `mlx_lm.convert` first.
- **Memory** depends on file alignment. The loader maps aligned files and by default copies selected tensors from misaligned files. It filters vision and audio weights before loading. Multi-token prediction weights can be read even when the model later discards them. The loader builds the prediction head when the configuration enables it and `mtp.fc.weight` is present.
- **Aligned cache:** with `NUVEC_ALIGNED_CACHE=<dir>`, a misaligned checkpoint is copied once into `<dir>` with every tensor at a 256-byte boundary (`nuvec::io::align_safetensors`). Every later load maps that copy without a copy, at the cost of a second copy on disk. The copy is rebuilt when the source's size or modification time changes, and nuvec does not evict copies.
- Loading runs nothing through the model; `Model::warm_up` builds its kernels ahead of a first request.

### Mixture-of-experts checkpoints

Nuvec routes each token to the selected experts and uses their packed weights directly when the checkpoint is quantized. Size the checkpoint budget for all expert weights. On an M4 Pro with 48 GB, nuvec decodes 95.62 tokens/s for Qwen3-30B-A3B-4bit after a 25-token prompt and 75.32 tokens/s for gpt-oss-20b-MXFP4-Q8 after 24 tokens. mlx-lm 0.32.2 decodes 94.38 and 74.04 tokens/s on the same snapshots and prompts. [Machine record](../../benchmarks/qualification/m4-pro-mlx-0.32.5-quick.json)

LoRA on a routed expert learns one pair of factors per expert and keeps the original weights frozen. Default LoRA targets include the last selected blocks’ attention, router and expert projections where present. To adapt only Qwen3 MoE’s routed gate, set `lora_parameters.keys` to `["mlp.switch_mlp.gate_proj"]` in the training config. The independent training fixtures cover full-precision and affine four-bit experts. For attention-only DoRA, select ordinary attention projections explicitly. Expert DoRA and tensor-parallel sharding of attached routed adapters are unsupported. [mlx-lm adapter layout](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/tuner/lora.py)

## Inspect a local checkpoint

```sh
cargo run --quiet --release -p nuvec --example generate -- \
  --model mlx-community/Qwen3.5-9B-4bit --inspect
```

The example writes one versioned JSON object to stdout. Exit 0 means the model and tokenizer passed structural checks. Exit 2 means the report contains findings. Exit 1 indicates an execution or I/O error. Combine `--inspect` only with `--model`.

For example, a partial cache with a missing `tokenizer.json` can report `model: Ready` and `text: Missing`. Restore the matching tokenizer or pass the complete revision directory to `--model`. A missing indexed shard names the file to restore. For unindexed shards, `Unknown` means completeness cannot be determined. If two fallback snapshots have the same modification time, the lexicographically first revision wins.

In Rust, `nuvec::lm::inspect(source)?` returns the same report. It reads local metadata and tensor headers, skips unrelated adapters and never builds an aligned cache. The inspector accepts refs up to 4 KiB, configurations up to 4 MiB, and index and tokenizer metadata up to 64 MiB each. Use a stable snapshot. A report cannot authenticate payloads, validate every layer shape or guarantee that a request fits.

| Field | Interpretation |
|---|---|
| `bytes` | Selected logical tensor bytes in the original files |
| `mapped` | Original-layout page ranges mapped for selected tensors |
| `copied` | Original-layout bytes copied by the ordinary reader |
| `files`, `issues`, `warnings` | Per-shard breakdown, suggested repairs and conversion caveats |

Totals cover successfully inspected files. Runtime conversion, KV state and workspaces can change memory use. Inspection is optional. Opening a model does not repeat the inspection.

## How do I rank local passages?

Use the Rust `embed` example from a Nuvec checkout. Download the three original files once. The example verifies this exact [Qwen3-Embedding-0.6B revision](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) and runs offline.

```sh
hf download Qwen/Qwen3-Embedding-0.6B config.json tokenizer.json model.safetensors \
  --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --local-dir ./qwen-embed
```

Put the query on the first line and each passage on its own line. Use `metal` on Apple Silicon or `cpu` for native CPU inference.

```sh
cargo run --release -p nuvec --example embed -- ./qwen-embed metal <<'TEXT'
What is the capital of China?
Gravity pulls objects toward the Earth.
Beijing is the capital of China.
TEXT
```

Each output line contains a zero-based passage index and a cosine similarity. Passage `1` ranks first. Larger values mean a closer match. Exact ties keep input order.

The example adds a retrieval instruction to the query only. It embeds each text separately, normalizes the final token's 1,024 features and compares them with the query. Use 1–32 nonblank passages. Each line allows 16 KiB of UTF-8 and 512 tokens including instructions and special tokens. Shorten text that exceeds either limit.

For this model, prefer Metal on Apple Silicon. Metal keeps the original bfloat16 weights. CPU converts them once to float32 for inference. Allow room for the original 1.19 GB snapshot, the 2.38 GB CPU weights during conversion and temporary arrays.

## Run Qwen3 on CUDA

From a source checkout on a [supported NVIDIA host](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda), download the checkpoint once. The example reads the downloaded directory.

```sh
hf download mlx-community/Qwen3-0.6B-4bit --revision 73e3e38d981303bc594367cd910ea6eb48349da8 --local-dir ./qwen3
cargo run --release --locked -p nuvec --features cuda --example generate -- \
  --device cuda --model ./qwen3 --ignore-chat-template \
  --prompt "The capital of France is" --max-tokens 16
```

Choose `--device cpu` or `--device metal` to run the same prompt elsewhere. Omit the CUDA feature on a Mac. An explicit device request fails if that backend is unavailable.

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
use nuvec::lm::{GenerateOptions, LocalModel, Prompt, Stop};

fn main() -> nuvec::Result<()> {
    let model = LocalModel::open("mlx-community/Qwen3-8B-4bit")?;
    let options = GenerateOptions {
        max_tokens: 96,
        stop: Stop::strings(model.tokenizer(), ["<END>", "###"])?,
        ..Default::default()
    };
    let mut output =
        model.stream_text(Prompt::Chat("What is unified memory?"), options)?;
    eprintln!("{} input tokens", output.prompt_tokens());
    for chunk in output.by_ref() {
        print!("{}", chunk?);
    }
    eprintln!(
        "{:?} after {} tokens",
        output.finish_reason(),
        output.generated_tokens()
    );
    Ok(())
}
```

`Prompt::Chat` requires the default `chat` feature and a usable template. `Prompt::Raw` works without default features. `nuvec run` and the `generate` example apply the checkpoint's template when present; the example rejects chat options with `--ignore-chat-template` or a missing template. Use `stream_ids` for a pre-tokenized conversation.

Chunks contain nonempty UTF-8 text. A stop sequence can span tokens. The stream withholds possible prefixes and counts emitted IDs even if a string stop hides their text. Exhaust the iterator for the final reason. Dropping it abandons the request and leaves the model reusable. For a buffered result, `model.generate_text(prompt, options)?` returns `text`, `prompt_tokens`, `generated_tokens` and `finish_reason`. The prompt count includes chat formatting. Use `nuvec::lm::generate` directly for individual IDs or cache access.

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
- **Tokenizer:** BPE read from `tokenizer.json`, special tokens included: byte-level (GPT-2, Llama 3, Qwen 2/3/3.5 and o200k's gpt-oss split patterns), Tekken's (Mistral NeMo, Ministral, Mistral Small 3), and SentencePiece-style with byte fallback (Gemma, Llama 2, Mistral v0.1–v0.3); `encode` adds the tokens the tokenizer's post-processor adds (Llama's `<|begin_of_text|>`), as mlx-lm does; `encode_text` does not. `StreamDecoder` turns token ids into text without splitting multi-byte characters.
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
    let tokenizer = nuvec::lm::Tokenizer::from_file(dir.join("tokenizer.json"))?;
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

- **Sources:** `tokenizer_config.json`'s `chat_template` (one, or a named list), `chat_template.jinja` and `additional_chat_templates/*.jinja`, in transformers' precedence; with tools, `tool_use` is chosen when it exists. `TokenizerConfig` holds the special tokens the templates read (`bos_token`, `eos_token`, …).
- **Options:** tools, documents, a generation prompt or a continued final message, template arguments (`enable_thinking`, …), and the time `strftime_now` reads (UTC when unset; transformers uses the local time).
- **Exactness:** text and ids equal transformers 5.22.1's for 33 mlx-community checkpoints (Qwen 2.5 to 3.6, Llama 3.x, Mistral, Ministral, Gemma 4, gpt-oss) over 42 cases each, including tools, tool calls, reasoning and Python's number and `json.dumps` spelling (`scripts/fixtures/chat_fixtures.py`).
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
- **The same everywhere:** `generate`, `Batcher` and `speculative_generate` end alike, with the same finish reasons. A stop inside an accepted draft ends speculative decoding at that token.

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

Rotating keys preserves the cache size. Head dimensions must be multiples of the group size. Unrotated quantized prompt caches save and load in mlx-lm’s `QuantizedKVCache` format. For paged serving, select the eight-bit format when constructing the batcher, as described below.

## How generation is fast

- **Chunked prefill** (2,048 tokens at a time, as mlx-lm) with the cache written once per position.
- **A pipelined decode loop:** step *n + 1* is built and submitted while the GPU still runs step *n*; token *n* is read afterwards. The KV cache is updated in place, even while the previous step is still in flight.
- **MLX's kernels** for every hot operation, mlx-lm's compiled activations, and fused kernels that shorten each layer's chain of dependent dispatches (residual add + norm; q/k norm + RoPE + cache write; mixture-of-experts routing and weighting).
- **Wired memory** while generating (`WiredLimit`), as mlx-lm does, so weights are not paged out between steps. The allocator's cache is emptied where mlx-lm empties it: after each prefill chunk, after the first generated token and every 256 after it, and every 512 `Batcher` steps.

See [benchmarks](@/docs/benchmarks.md) for the numbers and [speculative decoding](@/docs/speculative-decoding.md) for going beyond them.

## Batched decoding

For long-running batches, `Batcher::new_quantized(&model, options)` selects eight-bit affine pages with one scale and bias per 64 components. This supports single-device full-attention Qwen3 with head widths 64/128 and query-to-KV head ratios 1/2/4/8. Every request inherits the pool format from its first position. Leave `GenerateOptions::kv_quant` at its default when submitting. `Batcher::new` selects dense pages.

For bf16 activations the packed KV arrays require 68 bytes per 64 components, compared with 128 bytes in dense storage. `batcher.kv_capacity_bytes()` reports the configured array payload across its layers. Weights, temporaries and allocator overhead also contribute to whole-run peak. Quantization can change tokens. `row_exact` compares the same quantized format and prompt chunk schedule. With `PagedCache::new_quantized`, insert an empty sequence or import a cache with matching codes, scales and biases. Call `KvCache::to_quantized` before the first forward for the same quantization schedule.

For four Qwen3-8B requests with roughly 8K prompt tokens each, eight-bit pages reduced configured KV capacity from 4.54 to 2.41 GiB on the M4 Pro. Shorter contexts can be slower with quantized pages. Measure your workload with `just bench-paged-quantized-kv` and use `--quality` to compare perplexity on the fixed text and code corpora. [Raw timings and quality results](../../experiments/paged-kv-m4-pro.json)

`PagedCache` holds the keys and values of many sequences in fixed-size blocks; `decode_batch` advances several of them, each at its own length, in one forward pass. Prefill each sequence as usual, then move it into the paged cache:

```rust,no_run
use nuvec::prelude::*;
use nuvec::lm::{PagedCache, decode_batch, load};

fn main() -> Result<()> {
    let (model, _tokenizer) = load("mlx-community/Qwen3-0.6B-4bit")?;
    let prompt_without_last_token = Array::from_slice(&[9707u32, 11], [1, 2]);
    let last_token = 1879u32;
    let mut paged = PagedCache::new(&model, 4096, 32, 8)?; // 32-position blocks, 8 sequences
    let mut kv = model.new_cache();
    model.forward(&prompt_without_last_token, &mut kv).eval()?; // [1, L] token ids
    let id = paged.insert(&kv)?;
    let logits = decode_batch(&model, &[last_token], &[id], &mut paged)?; // [B, vocab]
    let next = logits.argmax(-1); // the next token of each sequence
    paged.remove(id)?; // its blocks are free again
    Ok(())
}
```

Run under `nuvec::with_row_exact`, each sequence gets exactly the tokens it would get decoding alone. Hybrid models keep each sequence's Gated DeltaNet state in a slot of a state pool, updated in place.

## Serving many requests

`Batcher` queues requests, admits them while there is room, prefills them (on quantized models, prompts of the same length over 64 tokens admitted together are prefilled in one batch) and decodes them together. Each finishes as it would alone: at an end-of-sequence token, a stop, or its `max_tokens`. Decoding is pipelined as in `generate`: each `step` submits the next step before reading the previous one's tokens, so one step can be in flight between calls; a request that ends meanwhile emits nothing more.

Products route as MLX routes them, so a request's output can differ in its low bits depending on what it is batched with, as with mlx-lm's `BatchGenerator`. A request with `GenerateOptions::row_exact` gets exactly the tokens it gets alone: while it is queued or running, every step runs row-exact, at some cost in throughput (up to about 20% on mixture-of-experts models at 8 requests). The same option makes speculative decoding's output plain decoding's.

```rust,no_run
use nuvec::lm::{Batcher, BatcherOptions, Event, GenerateOptions, load};

fn main() -> nuvec::Result<()> {
    let (model, _tokenizer) = load("mlx-community/Qwen3-0.6B-4bit")?;
    let prompts: Vec<Vec<u32>> = vec![vec![9707, 11], vec![785, 6722, 315]];
    let mut batcher = Batcher::new(
        &model,
        BatcherOptions {
            max_batch: 8,
            ..Default::default()
        },
    )?;
    for prompt in prompts {
        batcher.submit(prompt, GenerateOptions::default())?;
    }
    while batcher.is_busy() {
        for event in batcher.step()? {
            match event {
                Event::Token { id, token } => { /* stream it */ }
                Event::Finished { id, reason } => { /* done */ }
            }
        }
    }
    Ok(())
}
```

`BatcherOptions` names every setting:
- `max_batch` is 32 by default, as mlx-lm's `BatchGenerator`.
- `block_size` is 16 by default.
- `blocks` is sized from memory by default: 90% (`memory_fraction`) of what the GPU's recommended working set leaves after the weights, at most room for `max_batch` sequences of 131,072 positions each. `Model::kv_bytes_per_position()` gives a position's size.
- `micro_batches` applies to pipelined models (below).

Invalid options are refused with an error naming the field.

When the cache runs out of blocks, the most recently admitted request is preempted and later prefilled again with the tokens it has produced; its later tokens can then differ in low bits from an uninterrupted run.

`submit` rejects empty prompts, prompts that could never fit in the cache and invalid options (`GenerateOptions::validate`). `cancel(id)` finishes a waiting or running request with `FinishReason::Cancelled` at the next step. A request that outgrows the whole cache finishes with `CacheFull`; one whose prefill or decoding step fails finishes with `Error`, which holds the `nuvec::Error` (`is_oom()` tells out-of-memory apart), while the others go on (a step commits its cache positions only after its forward pass succeeded).

## Several Macs: pipeline parallelism

A model too large for one Mac runs across several, one pipeline stage per Mac, as mlx-lm's `--pipeline`. Each rank runs a contiguous range of the layers: rank 0 the last, the highest rank the first.
- **Stages:** the stages pass each token's hidden state on with `send`/`recv`, a few kilobytes per token per link, so an ordinary Ethernet or Wi-Fi network is enough.
- **Loading:** each rank reads only its stage's tensors. The embeddings are read on the first stage only, the final norm and head on the last only (and the embeddings there too when they are tied).
- **Sampling:** only rank 0 computes the head and samples. Every rank receives its tokens, so `generate`, `decode_batch` and `Batcher` yield the same events on every rank, even on Macs of different GPU generations.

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
- Gemma 4 is not supported: its per-layer inputs and shared KV layers would cross stages, and mlx-lm does not pipeline it either.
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
- Gemma 4 is not supported, and a model is either pipelined or sharded, not both.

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

## DeepSeek-V3.2 attention layer

A model porter can load one floating-point attention layer from converted mlx-lm weights. Use names relative to the attention module such as `q_a_proj.weight` and `indexer.wk.weight`. The caller supplies the hidden states, one sequence at a time.

```rust,no_run
use nuvec::{Array, Result, io};
use nuvec::lm::sparse_mla::{SparseMla, SparseMlaConfig};

fn attend(hidden: &Array) -> Result<Array> {
    let weights = io::load_safetensors("attention.safetensors")?.tensors;
    let layer = SparseMla::new(SparseMlaConfig::default(), weights)?;
    let (output, next) = layer.append(hidden, &layer.new_session())?;
    output.eval()?;
    // Pass &next on the next append, or trim a suffix to try another continuation.
    assert_eq!(next.offset(), hidden.shape()[1]);
    Ok(output)
}
```

The session retains one compressed latent, a positional key and an index key per position. At checkpoint dimensions these occupy 1,408 logical bytes per position per layer in bfloat16. `append_with_selection` exposes the selected absolute positions for an oracle comparison. The full checkpoint's experts and language-model head are outside this layer's API.

Run `just bench-sparse-mla` to compare one layer on 1K, 4K and 16K prefixes with one or 64 appended queries. [Paired timings and peak memory](../../experiments/sparse-mla-m4-pro.json)

## DeepSeek-V4.1 layer porting

`nuvec::lm::deepseek_v41` exposes four-stream residual mixing (mHC) and Engram address and read operations for layer tests. Keep a separate `EngramHistory` for each request. End-to-end V4.1 generation is unsupported. Run the CPU and Metal reference tests with `cargo test -p nuvec-lm --test v41_layers`. [Checkpoint reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference)

## Command line

```sh
cargo install nuvec                           # or: pip install nuvec
nuvec pull mlx-community/Qwen3-8B-4bit            # download once
nuvec run mlx-community/Qwen3-8B-4bit             # chat; /clear and /bye
nuvec run mlx-community/Qwen3-8B-4bit "Explain borrow checking" --temp 0.7 --top-p 0.9
nuvec generate mlx-community/Qwen3-8B-4bit "fn main() {"   # raw prompt, no template
nuvec bench mlx-community/Qwen3-8B-4bit -p 2048 -g 128    # as mlx_lm.benchmark
nuvec lora --model mlx-community/Qwen3-0.6B-4bit --data data --train   # as mlx_lm.lora
nuvec inspect mlx-community/Qwen3-8B-4bit
nuvec doctor
```

`<model>` is a Hub id or a local directory. Downloads go into the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME`), honour `HF_TOKEN`, `HF_ENDPOINT` and `HF_HUB_OFFLINE`, split large files into parallel ranges, resume and check SHA-256. They use the system `curl`; in Rust, pass your own `hub::Transport`. `--revision` pins a branch, tag or commit. Sampling flags follow mlx-lm: `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--xtc-probability`, `--xtc-threshold`, `--repetition-penalty`, `--presence-penalty` and `--frequency-penalty`. `--json` prints one record with the text, token counts, `prompt_tps`, `generation_tps` and peak memory.

The bundled example exposes every generation option:

```sh
cargo run --release -p nuvec --example generate -- \
    --model mlx-community/Qwen3-8B-4bit --prompt "Explain borrow checking" \
    --max-tokens 256 --temp 0.7 --top-p 0.9
```

As `mlx_lm.generate`, the prompt goes through the checkpoint's chat template: `--system-prompt`, `--prefill-response` (the start of the answer), `--chat-template-config '{"enable_thinking": false}'` (template arguments) and `--ignore-chat-template` (the raw prompt). `--min-p` and `--top-k` set the other samplers.
