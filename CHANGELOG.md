# Changelog

All notable changes to nuvec are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, minor versions may break the API).

## [Unreleased]

## [0.34.0] - 2027-01-02

### Added

- `SequenceClassifier` in `nuvec::lm` and Python's `nuvec.lm`: BERT and DeBERTa-v3 cross-encoders that rank passages or tell whether a claim follows from a text. It takes a tokenizer's padded arrays and gives raw logits, within 0.0001 of the checkpoints' ONNX exports.
- `Context::read_bytes` and `verify_bytes`: the most memory that a read or a verification will add, before it runs. `Context::reserve` takes the room first; if memory runs out, the context goes on as before.
- `nuvec.build_id()` in Python: a hash of the installed code, which changes with a rebuilt extension or an edited file even if the version stays.
- Adapters everywhere: `--adapter-path` in the `nuvec` command, `adapter_path=` in Python, `adapterPath` in Node.js and `LocalModel::load_adapter` in Rust.
- `nuvec run` takes `--stop`, `--system-prompt`, `--chat-template-config`, `--kv-bits` and `--device`, reads the prompt from standard input for `-`, and accepts `--flag=value`.
- `tool_choice="none"` in Python and `toolChoice: "none"` in Node.js.
- Python: `random.state`, `lm` tokenizers with `eos_token`, `bos_token`, their ids, `chat_template` and `decode(..., skip_special_tokens=True)`, `f"{x:.2f}"` for scalars, and `arange(stop=5)`.
- `linalg::lu` and `lu_factor` of rectangular matrices.
- `mx.distributed` in Python over the TCP ring, with MLX's sharded layers, `average_gradients` and `fully_shard`.
- Complex arrays take the trigonometric and hyperbolic functions and their inverses, `exp`, `log`, `log1p`, `pow`, `sqrt`, `sign`, `logaddexp`, and comparisons, with gradients.
- `processor_name`: the CPU's name.
- `code()` on `FinishReason`, `Readiness` and `Selection`: the names that the command line, Python and Node.js print.

### Changed

- **Breaking:** in Python, the chat template's variables are `template={"enable_thinking": False}` instead of keyword arguments, so a misspelled option is an error.
- **Breaking:** `nuvec inspect --json`, `nuvec doctor --json` and Python's `lm.inspect` write `ready`, `missing` or `not_built` in lower case, and a finish reason is `eos`, `length` or `stop`.
- **Breaking:** `inv` and `tri_inv` of a singular matrix are errors when evaluated.
- `as_strided` is a view without a copy. Strides that leave the array are an error.
- **Breaking:** in Python, `revision` of `lm.load` and the options of `lm.batch_generate` are keyword-only, as mlx-lm has other arguments in their places.
- **Breaking:** `Sampler::probabilities` takes the key of XTC's coin.
- **Breaking:** the hub's `Options` take a `cache_dir` in place of a `Store`.
- `make_sampler` and the XTC options default to a threshold of 0.1, as mlx-lm's.
- `nuvec inspect` prints a few plain lines.
- Seeded `categorical` draws of one distribution follow MLX 0.33, which inverts the cumulative distribution.
- A shapeless compiled function that reshapes or slices is traced once per shape instead of failing.
- Indexing with one index array is 2 to 3 times as fast.
- Attention over heads of 32 features, as in MiniLM, has a fused kernel on Metal.
- `Context::attach` copies only the segment's rows if there is room for them, not the rows before them.
- `Context::nbytes` counts the states that `verify` keeps to go back to.

### Fixed

- Shapeless compiled functions with means, variances, norms, Hadamard transforms, `zeros_like` or their gradients used the first call's sizes for every later one, also under `vmap`. So did a `reshape` to the shape the first call already had. Axes of length 1 are now traced apart from longer ones.
- YaRN and LongRoPE models with norms on queries and keys scale them after the norm, as mlx-lm does, and read `max_position_embeddings` from the top level of their configuration.
- NumPy operands take the array's dtype, as in MLX: a half-precision model no longer becomes float32 by a `np.float32` factor.
- `mx.grad` takes Python numbers, comparing an array with an unrelated object gives `False`, and file errors are a `RuntimeError` as well as an `OSError`.
- A single message passed without its list is an error instead of a nonsense answer.
- `var` and `std` of complex arrays are real numbers.
- Arrays print as MLX's: axes longer than 6 are cut, floats have 6 significant digits, and `{a:.3}` in Rust asks for 3. Printing a large array reads only what it shows.
- Python: an integer that does not fit `int32`, `uint32` or `uint64` is an error instead of another number, `None` in place of an array is a `TypeError`, `jvp` and `vjp` take single arrays, and `meshgrid` gives a tuple.
- `linalg::pinv` of an empty matrix, and a safetensors file with an axis of 2³¹ or more.
- An axis given twice is a `ValueError` in Python.
- `flatten` takes axes beyond the first and the last one as those, as MLX does.
- `device_info` of the CPU names the processor in Python, also where the GPU has another name, as in a virtual machine.
- `imag` of numbers with an infinite part, and gradients through views between float32 and complex64.
- `nuvec run` says so if the model was still reasoning when its tokens ran out.
- `rope` with a negative offset on Metal, `addmm` with `beta=0` and a NaN in `c`, `split` at negative positions, and the singular vectors of empty matrices.
- Downloads retry after a timeout and give up on a connection that stays silent for a minute.
- A debug build on Metal no longer aborts when a thread ends that keeps an array in a thread-local, as Python does at exit.
- After `Context::shrink`, the next token no longer allocates the room of an earlier, longer prompt.
- `Context::shrink` no longer copies state that a checkpoint keeps, which added memory instead of freeing it.

### Removed

- `DraftPolicy::Adaptive`, `linear_to_dora_layers`, and the `diagnostics` feature with `record_routes`.

## [0.33.0] - 2027-01-01

### Changed

- **Breaking:** `Primitive::QuantizedMatmul` has no `row_exact` field. `graph::row_exact` tells whether an array was recorded inside `with_row_exact`.

### Fixed

- Everything recorded inside `with_row_exact` is row-exact wherever it is evaluated: attention and gathered products on CUDA too, not only quantized products.
- The mode a compiled function is called in decides, not the one it was traced in: traced outside `with_row_exact` and called inside, it was not row-exact.
- A tool call cut off after a parameter's closing tag no longer has that tag in its arguments.
- Python's `tokenizer.apply_chat_template` gives the ids that the model reads for the same messages: `<|im_end|>` in a message stays text. mlx-lm makes it a control token; for that, encode the text of `tokenize=False`.
- `tools` and `documents` given as template variables reach the template: in Python's `apply_chat_template` and `score`, in Node.js' `score` and in Rust's `RenderOptions::arg`.

## [0.32.0] - 2026-12-31

### Added

- `score` on `LocalModel` in Rust and Python and on Node.js models: the logits of given answers after each prompt, for reranking with Qwen3-Reranker, classification and multiple choice. Ten prompts of about 95 tokens take 88 ms on an M4 Pro, 211 ms with a context each. `Model::next_logits` takes token IDs, `LocalModel::chat_ids` gives a conversation's prompt, and the `rerank` example uses both.
- `Model::to_float32`, `load(..., float32=True)` in Python and `load(source, { float32: true })` in Node.js: scores and embeddings that hardly depend on what runs together.

### Changed

- `embed` reads what all texts begin with, such as an instruction, once.

## [0.31.0] - 2026-12-28

### Added

- Batches that do what a single request does. `Batch` in Rust and `model.batch()` in Python and Node.js have the methods of `LocalModel`: they answer the requests of all threads and tasks together, each with its own chat template, tool calls, schema and session. A schema costs a batch of eight about nothing. `poll_next` reads an answer from async Rust.
- A batch reads prompts that start alike once: the second request with the same 2,000 tokens starts after 0.1 s instead of 4 s (Qwen3-8B-4bit, M4 Pro). `BatcherOptions::shared_prefixes` bounds or stops it.
- A batch reads long prompts between the tokens of the others, a few layers at a time. Beside a prompt of 8,000 tokens, Qwen3-8B-4bit goes on with a token every 52 ms (19 ms alone) on an M4 Pro.
- `BatcherOptions::max_waiting` bounds the queue, with `Error::Busy` when it is full, and `Batcher::stats` counts requests, bytes and tokens.
- Python has mlx-lm's `batch_generate`.
- `embed` on `LocalModel` in Rust and Python and on Node.js models: one vector per text with Qwen3-Embedding, from the original checkpoint or a conversion. 256 texts take 10 s on an M4 Pro, 13 s with mlx-embeddings at its best batch size.
- `just bench-browser` compares with Transformers.js too: Qwen3-0.6B decodes 1.4 times as fast as with it and 1.6 to 2.5 times as fast as with WebLLM (Chrome, M4 Pro).
- In the browser, a request whose cache does not fit in GPU memory rejects with `code: "memory"`, and the model stays loaded.
- `CudaDeviceInfo::integrated`, and `integrated` in Python's `device_info()`: whether the GPU shares the system's memory, as on DGX Spark and Jetson.
- `distributed::Options::connect_timeout` and `jaccl::Options::connect_timeout`: a time limit for connecting, apart from that of transfers.
- `LayerNorm` runs on CUDA in Node.js.

### Changed

- **Breaking:** a `Batcher` takes sessions, which replace `take` and `submit_from`, and shares prompts by itself. `stats()` replaces `running()`, `preemptions()`, `memory_limit()` and `nbytes()`, `step()` returns the events without a `Result`, and `Event::Finished` has `cached_tokens`.
- CUDA has kernels for `gated_delta`, `gated_delta_steps`, `causal_conv1d` and `layer_norm`. Qwen3.5-4B-4bit reads a prompt of 2,048 tokens 18 times as fast as before and decodes 2.7 times as fast (RTX 3090).
- On CUDA, attention spreads its keys over idle processors, and long contexts take the tensor cores from two queries on. After 16,384 tokens, Qwen3-8B-4bit decodes 1.4 times as fast, and eight bf16 queries over 8,192 keys take a third of the time or less (RTX 3090). Under `row_exact` the split does not depend on the other rows.
- Attention caches grow by up to an eighth of their length instead of 256 positions, and a prompt read in chunks allocates its cache once.
- On CUDA, attention over heads of 256 features uses the kernels of 64 and 128: up to eight queries in every type, more in half types.
- On CUDA, a stack of matrix products is one launch, whatever the size of its matrices.
- When CUDA's cache exceeds its limit, the blocks unused longest leave, at least a quarter at once. A cache full of blocks nobody asks for no longer makes every step wait for the GPU.

## [0.30.0] - 2026-12-26

### Added

- Output that fits a JSON schema, a regular expression, a Lark grammar or the tools' schemas: `GenerateOptions::constraint` with `LocalModel::constraint` and `tool_calls` in Rust, `schema`, `regex`, `grammar`, `tool_choice` and `strict` in Python and Node.js, and `--schema`, `--regex` and `--grammar` in the `nuvec` command. Reasoning stays free. On an M4 Pro a schema adds 0.3% to the time per token of Qwen3-8B-4bit. The engine is llguidance.
- Answers come in parts: text, reasoning and tool calls, whatever format the model writes them in (Qwen, Mistral, Gemma, gpt-oss, GLM, Kimi, MiniMax, LFM2 and others). `LocalModel::chat` and `stream_chat` take messages, tools and template variables, `Output::message` continues the conversation, and `OutputParser` parses the tokens of any loop. Python (`LocalModel.generate(messages, tools=…)`, `stream`), Node.js (`tools`, `toolCalls`, `reasoning`) and the `nuvec` command use it.
- Sessions: a conversation reads only what is new. `Session` in Rust, `model.session()` in Python and Node.js, and in `nuvec run`. On an M4 Pro the second question about a 3,200-token document gets its first token after 0.06 s instead of 6.8 s with Qwen3-8B-4bit. Models with a prediction head keep drafting in a session. Sessions save to files that mlx-lm reads as prompt caches. `Context` is the layer below: checkpoints, going back, taking tokens out and in, and what it costs in bytes.
- `Context` is what a model has read, for programs with a scheduler of their own: `begin` reads a prompt a few layers at a time and can be cancelled, `decode` steps several contexts in one pass (3 times the throughput of taking turns with four and 5.8 times with eight, Qwen3-8B-4bit on an M4 Pro), `verify` checks a draft, and `rewind`, `snapshot`, `detach` and `save` go back, keep and move state.
- `Batcher` serves every model, Qwen 4, Granite 4 and LFM2 included, each request with a cache of its own. A request can choose its own `kv_quant`, `take` gives a finished request's `Context`, and `submit_from` goes on from one, so a follow-up question reads only what is new.
- `fast::causal_conv1d`: one step of a causal depthwise convolution with its state, in one kernel on Metal.
- `fast::attention_step`: one decoding step of attention for sequences with contiguous caches of their own, in one kernel for all of them on Metal and CUDA. The Metal kernel finds the caches by address, which `nuvec-gpu` offers as `Buffer::gpu_address`, `Arg::Reach` and `Arg::ReachMut`.
- `io::LazyFile` and `io::LazySafetensors`: arrays that are read from a file when they are evaluated, with room behind them if wanted.
- `Tokenizer::encode_spans` returns each token's bytes in the text and takes the ranges that must stay text. `ChatTemplate::render_literal` gives both for a conversation.
- `hub`: revisions such as `refs/pr/3`, templates in `additional_chat_templates/`, and the token that `hf auth login` stored.
- `nuvec lora --num-layers -1` trains every layer, as in mlx-lm.
- Gemma 2, Gemma 3 and Ministral 3 run with mlx-lm's tokens, from Rust, Python, Node.js and the `nuvec` command. On an M4 Pro a 2,048-token prompt runs about 1.05× as fast as mlx-lm with Gemma 2 2B and Ministral 3 3B and 1.1× with Gemma 3 4B, with 0.5 GB less memory.
- Qwen 4 (`qwen4_moe`) runs with mlx-lm's tokens. Its n-gram tables, a third of the checkpoint, stay in the files and are read by row, so the 31 GB `Qwen4-35B-A3B-4bit-text` runs in 22 GB on a 48 GB Mac. Attention over the best blocks of a long prompt has its own Metal kernel. Prompt files, pipeline and tensor parallelism refuse the model by name.
- `Model::generate` yields a model's tokens the fastest way it has: a checkpoint with a multi-token-prediction head drafts with it as long as that is faster. On an M4 Pro, `Qwen4-35B-A3B-oQ4e-mtp` decodes about 1.3 times as fast on prose and 1.7 times on code. `LocalModel`, the `nuvec` command, Python and Node.js use it. Requests with a seed and a temperature, or with `row_exact`, never draft, so they repeat. `draft_stats` counts the drafts.
- Checkpoints with a `tiktoken.model` instead of a `tokenizer.json` load, with tiktoken's tokens, and Qwen 4's chat format is built in. The most downloaded Qwen 4 checkpoints (`Qwen4-35B-A3B-oQ4e-mtp` and its siblings) otherwise need Python code from the checkpoint; nuvec runs none. `Tokenizer::from_dir` finds the file.
- `io::FileRows`: a table that stays in its files and is read a few rows at a time.
- `nuvec inspect` reports the bytes a model reads on demand (`on_demand`).
- Vision-language checkpoints of Qwen2-VL, Qwen2.5-VL, Qwen3-VL (dense and mixture-of-experts), Mistral 3 and LFM2-VL load their text model.
- Python's `LocalModel` takes `top_p`, `top_k`, `min_p`, `min_tokens`, XTC, the penalties and `logit_bias`, as Node.js does.
- `inspect_revision` in Rust, `revision=` of Python's `inspect` and `nuvec inspect --revision` check a cached branch, tag or commit. `nuvec inspect` exits with 2 if it finds a checkpoint unusable.
- `ChatTemplate::variables` names what a chat template reads.
- The [support matrix](https://hupe1980.github.io/nuvec/docs/support/) ranks mlx-community's model types by downloads and says which ones load.

### Changed

- **Breaking:** `BatcherOptions::memory` limits a batcher's state in bytes, instead of `blocks` and `block_size`. `Batcher::new_quantized`, `PagedCache`, `decode_batch`, `fast::paged_attention`, `fast::paged_write`, `fast::gated_delta_slots` and `fast::causal_conv1d_slots` are gone: use `kv_quant` per request, `Context::decode` and `fast::attention_step`. `fast::norm_rope_at` takes no pool.
- **Breaking:** a chat message cannot spell a control token any more: `<|im_end|>` in a tool's result is encoded as text. `RenderOptions::control_tokens` brings transformers' behaviour back.
- **Breaking:** a generation has at most 2,048 tokens by default, from Rust, Python's `LocalModel`, Node.js and the command (256 or 512 before). `stream_generate` keeps mlx-lm's 256.
- **Breaking:** the `nuvec` command refuses flags that have no effect on a subcommand, and takes what follows `--` as it is.
- **Breaking:** in Node.js, `stream()` refuses `onText`, which it ignored; `generate()` calls it.
- **Breaking:** tools for a model whose chat template leaves them out are an error; the model never saw them.
- **Breaking:** `lm::sparse_mla` and `lm::deepseek_v41` are gone: single layers of models that nuvec does not run.
- **Breaking:** `lm::Prompt` is gone. `stream_text` and `generate_text` complete a text; `stream_chat` and `chat` answer messages.
- **Breaking:** in Python, `LocalModel.generate` takes messages or a text instead of `chat=`, and `LocalModel.stream` replaces `on_text=`.
- **Breaking:** `median` of no elements is an error, integer `arange` steps by whole numbers, and the gradient of `power` with respect to the exponent is `-inf` or NaN where MLX's is.
- **Breaking:** `lm::Gemma4` and `Config::gemma4` are `lm::Gemma` and `Config::gemma`: the settings of every Gemma, with the parts of each generation.
- **Breaking:** a multi-token-prediction head's logits come from `Model::mtp_logits`, and `Model::forward_hidden` returns Qwen 4's four residual streams, `[batch, length, 4 × hidden]`.
- On CUDA, small arrays from the host travel with the kernel's parameters instead of as copies. Decoding 8 sequences of Qwen3-0.6B-4bit together is up to 21% faster on an A40.
- In Python, a keyword that the chat template does not read, such as `max_token=50`, gives a warning.
- XTC through `LocalModel` spares the line break and the end-of-sequence tokens unless `xtc_special_tokens` names others.
- `Batcher` keeps the weights in memory between requests, as mlx-lm's `BatchGenerator`.
- `LocalModel::open`, `load`, `resolve` and `inspect` take paths as well as strings.
- `round` with negative decimals rounds integers, `searchsorted` sorts NaN last and searches in steps instead of comparing every pair, `roll` adds up several shifts of one axis, `einsum` takes uppercase letters, and updates (`x.at(i).set(v)`) drop leading axes of size 1, as in MLX.
- `load_prompt_cache` reads each layer when it is needed, to where it stays. A 4,000-token cache of Qwen3-8B-4bit reaches the next token in 63 ms on an M4 Pro (mlx-lm: 65).
- Several requests decode faster together on Metal: 8, 16 and 32 at once with Qwen3-0.6B-4bit take 4.1, 6.7 and 14.0 ms a step on an M4 Pro (6.3, 11.3 and 23.2 before; mlx-lm: 4.8, 7.7 and 14.6). Quantized products take MLX 0.33's kernel for a few rows, also with weights that a checkpoint aligns to 4 bytes only.
- `async_eval` of a view of running work returns at once instead of waiting for that work.
- A prompt runs in one pass, last token included, instead of two. On an M4 Pro the first token of Qwen3 0.6B, 8B and 30B-A3B comes 1.4 to 1.7 times sooner after 8 tokens and 1.15 to 1.25 times sooner after 128. `row_exact` keeps two passes.
- `diagonal` and `trace` read a view, so planes of more than 2³¹ elements work.
- `cross_entropy` on the CPU and CUDA no longer builds a one-hot matrix.
- `generation_config.json`'s end-of-sequence tokens replace the config's, and the tokenizer's own is added, as in mlx-lm.
- `Batcher::submit` refuses tokens outside the vocabulary.
- `speculative_generate` refuses prompt tokens outside the vocabulary, as `generate` does.
- On CUDA, `rope` with a position per sequence is one kernel, with the bits of each sequence alone.
- On CUDA, operations that run on the CPU (linear algebra, Fourier transforms) wait only for their inputs, not for all queued GPU work.

### Fixed

- A model with a prediction head often stopped drafting after a long prompt: the first draft pays for the whole prompt, and that counted as slow drafting. Qwen3.5-9B-4bit now decodes at 61 to 72 tokens per second after a 2,800-token prompt (plain decoding: 49, M4 Pro), and its first token no longer waits for the head.
- `use nuvec::lm::*` no longer makes the name `nuvec` ambiguous.
- `save_safetensors` no longer builds the whole file in memory, and `save_npy` replaces its file only once the new one is complete.
- Prompt files of Gemma 4 E models save and load, as mlx-lm's.
- Metal: `gather_mm`, `gather_qmm` and `cross_entropy` read outside their buffers with indices past the end. Such indices now take the last matrix or class, as on the CPU and CUDA.
- Metal, `nuvec-gpu` only: memory could be handed out while the GPU still wrote it, if its later owner's command buffer was dropped without a commit.
- CUDA: after a launch failed, every later read reports it. Only the first one did, and others returned memory that was never written.
- `unique` and the gradients of `cummax` and `cummin` are right above 2²⁴ elements.
- Metal: matrix products with few rows and columns and a long inner size gave one partition most of the work. A 32 × 32 product over 1,008 takes 5.3 µs instead of 12.4 (MLX 0.33.0: 13.1).
- Tokenizers honour `lstrip`, `rstrip` and `single_word` of added tokens.
- A quantized layer that the config does not name takes its bits and group size from its tensors, as in mlx-lm.
- `load_prompt_cache` checks layers, shapes and offsets against the model instead of panicking or loading a cache that cannot be right.
- With XTC every row draws its own coin, so speculative decoding samples as plain decoding does.
- Browser: an answer that takes longer than two minutes no longer ends the model. Only a worker that stays silent does.
- `count_nonzero` and `minmax` over an empty list of axes reduce nothing.
- `contiguous` copies strided views, and `softmax` over an empty axis returns it.
- `tril`, `triu`, `eye` and slices accept the most extreme offsets and steps.
- Distributed: the TCP ring reduced segments of odd length wrongly.
- A Hub download that fails its checksum starts over instead of resuming the bad file, and `config.json` arrives last, so an interrupted download is not taken for a whole model.
- Llama and Mistral checkpoints whose `layer_types` name sliding windows use them.
- `align_safetensors` of an aligned file changes nothing.
- Metal: an operation between two broadcast scalars gave wrong values from 65,536 elements on. The gradient of `x.power(n)` contains one, so gradients of `gelu_approx`, and with them fine-tuning Gemma 4 on more than about 1,000 tokens at a time, were wrong or NaN.
- `grad_checkpoint` recomputes Gemma's layers; it had no effect on them.
- A Gemma soft cap of 0 or below is an error that names the setting instead of NaN logits.
- A vision-language checkpoint's own end-of-sequence tokens are read before its text model's, so a chat ends where it should.
- RoPE scaling given only in `rope_parameters` is applied.
- A cached model with a single `model.safetensors` beside an index of other shards counts as complete, and `nuvec inspect` warns about the index.
- Chat templates: `length` and `count` of an undefined value are 0, as in Jinja.

## [0.29.0] - 2026-12-25

### Added

- `nuvec::fft` and Python's `nuvec.fft`: the 20 functions of `mlx.core.fft` with gradients and `vmap`, for any length and axis. One Metal kernel runs them without intermediate copies. On an M4 Pro `stft` takes 0.37–0.47× the time of MLX, one-dimensional transforms take 0.75–1.1×, and the error is 2–4× smaller.
- `fft::spectrogram` (`nuvec.fft.spectrogram`): the power of each window's spectrum, written by one kernel without storing the complex spectrum.
- `nuvec::speech` and Python's `nuvec.speech`: speech recognition on Metal, CUDA and the CPU, for recordings of any length, with segments, words and their times. `nuvec transcribe recording.wav [model] [--language CODE]` runs it from a shell and `nuvec/speech` in Node.js.
  - `Parakeet` runs NVIDIA's Parakeet-TDT with parakeet-mlx's word error rate (LibriSpeech test-clean: 2.17 % against 2.14 %) at 1.9 to 3.7 times its speed: 211 times real time on an M4 Pro and 387 on an A40 for recordings of several minutes.
  - `Whisper` runs OpenAI's models with language detection and mlx-whisper's word error rate (2.00 % against 1.99 %) at twice its speed with word times on an M4 Pro (41 times real time) and four times on an A40 (118; faster-whisper: 99). Recordings of several minutes do not start repeating loops.
  - `Transcriber` (`nuvec.speech.load`) opens either kind of checkpoint.
- `nuvec/lm` runs language models in Node.js on Metal, CUDA and the CPU: `load` takes every checkpoint the Rust loader does, `stream` yields text as it is generated, `generate` returns the whole answer, with chat templates, mlx-lm's sampling options, stop strings and `AbortSignal`. It decodes as fast as Rust. `onProgress` reports a download, also in `nuvec/speech`.
- `TextGeneration::into_owned` gives a stream that outlives its `LocalModel` and moves between threads; `token_ids` returns the IDs generated so far.
- `speech::read_wav` and `speech::resample`: WAV files and samples of any rate as 16 kHz mono samples.
- `nuvec::speech::LogMel` and Python's `nuvec.speech.LogMel`: the log-mel features of Whisper and of NeMo models such as Parakeet, on Metal, CUDA and the CPU, with `speech::mel_filters` (librosa's Slaney filters, bit for bit). On an M4 Pro, 30 s of sound take 0.29 ms for Whisper (mlx-whisper: 0.34) and 0.35 ms for Parakeet (parakeet-mlx: 0.46).

### Changed

- Language models on CUDA decode up to 1.5× faster and read prompts up to 2.5× faster. A read waits only for the work it needs, so the next token is computed while the host reads the last. Half-precision constants no longer wait for the GPU, and a prompt's memory stays mapped for the next one. On an A40, a 512-token prompt takes 19 ms with Qwen3-0.6B-4bit (mlx-lm: 28) and 119 ms with Qwen3-8B-4bit (mlx-lm: 195).
- Half-precision matrix products on the CPU convert whole rows at once: up to 15× faster in float16 and 7× in bfloat16.
- `abs` of complex64 runs on Metal: 0.11 ms for 3,000 × 201 values on an M4 Pro (before, on the CPU: 0.62; MLX: 0.12).
- `ops::pad` with the edge, reflect and symmetric modes copies the array and gathers only the ends: 0.26 ms instead of 2.0 for 8 × 480,000 samples on an M4 Pro.
- **Breaking:** `GatherQmm::groups` also takes the quantization and the dtype of the activations.
- Short prompts on mixture-of-experts models reach the first token up to 1.9× sooner on Metal. On an M4 Pro, 32 tokens take 78 ms with gpt-oss-20b (mlx-lm: 156) and 84 ms with Qwen3-30B-A3B-4bit (mlx-lm: 116). An expert's rows run in tiles of 64, 16 and 8 rows, and rows are grouped by expert from one row per expert instead of four.
- Prompts of 128 to 961 tokens run 4–11% faster on M4: quantized products in float16 and bfloat16 use tiles of 64 rows from 64 rows on, at every bit width from 2.

## [0.28.0] - 2026-12-24

### Added

- Every Linux build includes CUDA: `pip install nuvec`, `cargo add nuvec` and `npm install nuvec` need only the NVIDIA driver (535 or later), neither a toolkit nor headers.
- CUDA runs every basic operation and gradient, and every language model family, in the dtype of the checkpoint. Before, it ran float32 arithmetic, reductions and a four-bit Qwen3 decoder. Packed products cover all affine widths and groups, MXFP4, MXFP8 and mixtures of experts.
- `Batcher` serves on CUDA with paged keys and values. Four requests at once decode 1,214 tokens per second with Qwen3-0.6B-4bit on an A40 (mlx-lm: 443) and 267 with Qwen3-8B-4bit (mlx-lm: 103).
- `npm install nuvec` adds a Metal or CUDA add-on for Node.js on Apple Silicon and Linux x64 and arm64 as an optional dependency.
- `loadDecoder` in `nuvec/lm` accepts URLs: it downloads a model once, keeps it in the browser's private file system and verifies it on every load. `onProgress` reports the download; `listModels` and `deleteModel` manage stored models.
- Python shares arrays, without a copy except from CUDA: the buffer protocol (`np.asarray(x)`, `memoryview(x)`), DLPack 1.x (`x.__dlpack__()`, `nv.from_dlpack`, and `nv.array` of a tensor from another library) and the Array API hook (`x.__array_namespace__()`, `nv.__array_namespace_info__()`).
- `set_tf32` (Rust and Python) lets float32 matrix products, packed products and attention round their factors to TF32 on CUDA and on M5, as MLX does by default.
- `Array::host_view` borrows an evaluated array's memory with its strides. `nuvec_cpu::affine_matmul` multiplies by packed affine weights of 1 to 6 or 8 bits. `memory::available_memory` reports the bytes left, and `CudaDeviceInfo` has `uuid` and `free_bytes`.

### Changed

- **Breaking:** on Linux, CUDA is the default device when it is ready, as in MLX. `CUDA_VISIBLE_DEVICES=""` or `with_stream(Device::cpu(), ..)` selects the CPU.
- **Breaking:** the `cuda` feature is on by default. The `+cu13` wheels, `DeviceReport::array_support`, `BackendStatus::KernelOnly` and the variables `NUVEC_CUDA_TF32` and `NUVEC_CUDA_GEMM_TILES` are gone.
- **Breaking:** `CudaProfile`, `CudaSupport`, `eval_qualified_cuda`, `fast::plan_cuda_attention` and Python's `cuda_profile`, `cuda_support` and `eval_qualified_cuda` are gone. `validate` reports the errors recorded in a graph.
- **Breaking:** `Error::OutOfMemory` and `OpErrorKind::OutOfMemory` have the fields `bytes` and `free`, the bytes left under the memory limit.
- **Breaking:** `np.asarray(x)` returns a read-only view. Use `np.array(x)` for a writable copy.
- **Breaking:** quantized products on the CPU keep a row's bits independent of the row count only under `with_row_exact`, as on the GPU.
- **Breaking:** `nuvec_cpu::affine_row` and its variants are replaced by `affine_matmul`, and `graph::Primitive::Broadcast` holds a `Shape`.
- **Breaking:** browser generation accepts 4,096 positions and prompts of 32,768 bytes, up from 512 positions.
- CPU and CUDA operations take each other's arrays. On a CUDA host, the CPU runs what has no CUDA kernel (float64, complex64, `linalg`, collectives), as beside Metal. Before, both were refused.
- The memory functions (`memory::active_memory`, `nv.set_cache_limit`, …), `nv.device_info` and the batcher's and pipeline's memory budgets work on CUDA.
- CUDA language models: on an A40, a 512-token prompt takes 11.8 ms with Qwen3-0.6B-4bit (MLX 0.33: 15.2) and 102 ms with Qwen3-8B-4bit (MLX: 103). After a 128-token prompt, a token takes 2.8 ms (MLX: 4.5) and 10.6 ms (MLX: 15.7).
- CUDA matrix products, packed products and attention run on hand-written tensor-core kernels. Bfloat16 products reach 112 TFLOP/s at 4,096 and 110 at 8,192 on an A40 (MLX 0.33: 107 and 110). Float32 attention over 32 heads × 2,048² takes 2.0 ms (MLX with TF32 off: 9.0).
- CUDA fuses element-wise chains into one kernel, with and without `compile`, and replays repeated kernel sequences as graphs in which independent kernels overlap. It waits only when the host reads a value, at the end of an evaluation and before memory returns to the driver.
- Quantized CPU products of several rows are 4 to 15× faster, and x86-64 picks AVX2 and FMA at run time.
- Python calls take 0.93× the time of MLX's on average.
- Browser generation is faster at every length (Qwen3-0.6B, Chrome, M4 Pro): 5 ms per token instead of 7.1, and a 512-token prompt takes 137 ms. With `shader-f16` the key and value cache takes half the memory.
- Strided element-wise, cast and copy Metal kernels are 2–3× faster on four-dimensional attention layouts. Masked attention backward goes from 0.91× to 1.03× MLX, a transformer training step from 0.94× to 0.97–0.99×.
- `just bench-browser` compares the browser decoder with WebLLM.

### Fixed

- Python on CUDA: `nv.maximum(x, 0)` and other operations with a number no longer fail with "mixed devices" after the same number was used on the CPU.
- Loading a model larger than the memory limit fails before it reads the weights on CUDA too.

## [0.27.0] - 2026-12-23

### Added

- `nuvec` command line (`cargo install nuvec` or the Python wheel): `run` (chat), `generate`, `pull`, `inspect`, `bench` (`mlx_lm.benchmark`'s flags and output), `lora` and `doctor`, each with `--json`.
- Hugging Face Hub downloads (`nuvec_lm::hub`, `LocalModel::from_hub`) into the cache shared with `huggingface_hub` and mlx-lm: parallel resumable ranges, SHA-256 or git blob checks, disk-space checks, offline use and a pluggable transport.
- `nuvec_lm::footprint` reports a model's peak memory (weights, KV cache, recurrent state, prefill scratch) for a context length before loading it.
- mlx-lm's logits processors and XTC sampling: `GenerateOptions::penalties` and `Sampler::xtc_*`, in plain, speculative and batched generation.
- `TextGeneration::prompt_tps` and `generation_tps`, `Generation::into_owned`, and input token counts in Rust, Python and browser completions; browser completions tell end of sequence from the output limit.
- `nuvec_lm` re-exports `nuvec`, so one dependency is enough.
- Python `nuvec.lm` with mlx-lm's `load` (Hub ids), `generate`, `stream_generate`, `make_sampler` and `make_logits_processors`; the tokenizer has `encode`, `decode` and `apply_chat_template`.
- GGUF load and save as MLX's (`io::load_gguf`, `save_gguf`, Python `nv.load` and `nv.save_gguf`): `Q4_0`, `Q4_1` and `Q8_0` load affine-quantized, `BF16`, `Q2_K`, `Q4_K` and `Q6_K` as float16.
- MLX 0.33 operations: `ops::arange_as` (Python `arange(..., dtype=)` rounds once to the dtype), `signbit`, `diff_with`, `scatter_along_axis` with product, max and min, `At::subtract`, `multiply`, `divide`, `maximum` and `minimum`, and derivatives through `linalg::lu` and `lu_factor`.
- `fast::gated_delta_update` (Rust and Python) and `fast::gated_delta_at`, as MLX's: per-key-dimension gates, a step mask, a default zero state and every step's state.
- `linalg::svd`, `eigh`, `eigvalsh`, `eig` and `eigvals` take complex64; `det` and `slogdet` take integers, float16 and bfloat16.
- Rust `nuvec_nn` layers from `mlx.nn` 0.33 with MLX's initialisation and weight names: `GroupNorm`, `BatchNorm`, `InstanceNorm`, `MultiHeadAttention`, `Transformer` (encoder, decoder), `Upsample`, `Bilinear`, `Identity`, `Dropout2d`, `Dropout3d`, `SinusoidalPositionalEncoding`, `Alibi`, `Rnn`, `Gru` and `Lstm`.
- Rust `nuvec_nn::losses`: 12 more MLX losses, and `cross_entropy` with probability targets, class weights, a class axis and label smoothing (`cross_entropy_with`).
- Rust `nuvec_nn::optim`: `RmsProp`, `Adagrad`, `AdaDelta` and `Adamax`; `Linear::from_state` loads a dense layer by name from a tensor map.
- Python training as MLX: `nuvec.nn`, `nuvec.optimizers` and `nuvec.utils` ported from MLX 0.33; models, weight files and compiled training steps match MLX step by step (no distributed layers).
- Python `nuvec.random` (MLX's key semantics), `nuvec.fast` and `nuvec.linalg` (all 28 functions of `mlx.core.linalg`).
- Python `custom_function` (`vjp`, `jvp` and `vmap` rules) and `checkpoint`, which replays the same random draws in the backward pass.
- Python boolean-mask assignment `x[mask] = v`.
- Python `nuvec.fast.metal_kernel` and `nuvec.metal` (device info, GPU capture, memory controls, per-kernel `profile_report`); Rust `MetalKernel::math_mode`, `KernelConfig::verbose` and `DeviceInfo::max_buffer_length`.
- Python type stubs and `just python-parity`, which compares names, signatures and call overhead with MLX.
- npm `doctor()` reports the runtime and the CPU and GPU backends with a status and next action.
- Native Node.js returns class probabilities directly from Metal or CUDA with `softmax()` or `nn.Softmax`.

### Changed

- **Breaking:** one crate for Rust users: `nuvec` re-exports `nn`, `optimizers` and `lm` (feature `lm`, on by default) and installs the `nuvec` command; examples run with `cargo run -p nuvec --example …`.
- **Breaking:** Python is `mlx.core`'s API: a native `nuvec.array`, MLX's dtypes, names, signatures, defaults, type promotion and errors; `stream` and `set_default_device` replace `nv.device`, and `quantize` returns a tuple.
- **Breaking:** Python `nuvec.nn` is MLX's: layers take MLX's constructors (`nn.Linear(in, out)`) and load weights with `load_weights`.
- **Breaking:** `nn::losses::mse_loss` takes MLX's `reduction` and returns an array like every loss.
- **Breaking:** `ops::outer` takes 1-D arrays only, as MLX 0.33.
- **Breaking:** `Sampler` is `Clone`, no longer `Copy`.
- Results follow MLX 0.33.0: half-type Hadamard transforms round once, Metal attention keeps half-precision partial sums as block means, and NVFP4 global scales apply to float32 sums.
- `save_safetensors` writes MLX 0.33's bytes (tensors ordered by element size, then name; header padded to 8 bytes).
- `nuvec` enables `accelerate` by default: CPU float32 products match MLX's (4.5× faster at 1024; Apple targets only).
- Python calls run natively: `a + b` is 1.7× faster, `a[1:3]` 5× and `array([...])` 10×, within 1.3× of MLX across 24 common calls; `import nuvec` takes about 20 ms and NumPy is optional.
- Errors read as MLX's (`[matmul] Shapes (2,3) and (4,5) are incompatible.`) followed by the caller's location.
- Loading and generation errors name the next step: `nuvec pull` for an uncached id, the files a model directory holds, the supported families, or the malformed JSON file.
- Attention cache and browser context errors report requested and available tokens in Rust, Python and JavaScript, with recovery steps in JavaScript.
- CPU float32 `exp` uses MLX 0.33's polynomial and range reduction (about 3× faster).
- CPU `max` and `min` reductions are 6.7× faster over 1M elements, and transposed element-wise operations 4× faster (0.61× MLX's time).
- GPU products of 9–32 rows use MLX 0.33's 32 × 32 tiles.
- Gradients of transposed matrix operands (`x @ W.T`) are contiguous, halving the share of optimizer updates in an MNIST MLP step (8.9% of GPU time instead of 17.6%).
- Metal command buffers track each buffer once: a 10,000-op GPU chain takes 1.8 µs per op instead of 2.5 (MLX 1.6–1.8 µs).
- Large `arange` ranges fill on the stream's device: 1M values on the GPU take 112 µs instead of 165 (0.87× MLX).
- Attention with a broadcast mask skips one pass over the scores forward and backward; compiled multi-output Metal operations speed up large Adam updates.
- Browser Qwen3 aligns long prompts to four-row GPU tiles, skips unused final-layer work, and overlaps file reads, verification and GPU uploads while loading.
- Native Node sends GPU graphs to Rust in one typed array, and WebGPU and native Node keep frequently used attention and SwiGLU plans resident.
- WebGPU reports an output bounds failure separately from an incompatible worker.
- Rust and Python packed layer loaders reject empty components in dotted prefixes.
- Releases publish crates through Trusted Publishing and attach `SHA256SUMS`, a CycloneDX SBOM and build provenance.

### Removed

- **Breaking:** Python helpers outside MLX's API: `relu`, `swiglu`, `masked_select`, `Quantized`, `guard_host_reads`, `numpy(out=)`, `nv.device`, `Linear.from_weights` and `QuantizedLinear.from_weights`.
- **Breaking:** the `nuvec-lm` and `nuvec-nn` examples; they live in `nuvec`, and `lora` is the `nuvec lora` command.

### Fixed

- Python `Device` compares equal to its `DeviceType` as in MLX, so `default_device() == gpu` holds and `nn.losses.cross_entropy` uses the fused GPU kernel (3.5× faster loss).
- `linalg::solve` and `solve_triangular` treat only a 1-D right-hand side as a vector, as MLX and NumPy 2.
- Out-of-range axes in `moveaxis`, `swapaxes`, `diagonal`, `trace`, `vecdot`, `diff`, `unflatten`, `unstack` and the norms raise `InvalidAxis` (Python `IndexError`).
- Python `x.at[...].multiply`, `divide`, `maximum` and `minimum` accumulate repeated indices, as MLX.
- Python `tensordot` accepts `axes` as a list of two lists.
- Python `compile` accepts `inputs`/`outputs` state whose structure changes on the first step.
- CPU float16 and bfloat16 affine quantized products round once, as MLX's CPU (up to half the outputs differed).
- `clip_grad_norm` computes bfloat16 norms in float32, as MLX 0.33.
- Fused Metal kernels process the last partial group beyond the 32-bit index range.
- The `Batcher` no longer holds back end-of-sequence one token too long under `min_tokens`.
- Chat templates no longer panic on `{%}`, reject `tojson` indents above 64, and bound rendering time.
- Release builds on macOS 27 no longer fail with `E0463` in proc-macro dependencies.

## [0.26.0] - 2026-12-21

### Added

- Rust, Python and JavaScript support reusable causal attention caches with rollback. JavaScript can run projected attention, residuals and SwiGLU with one GPU readback.
- Python and JavaScript add `nv.rope`. JavaScript adds `nv.swiglu` with CPU gradients.
- Rust and Python can inspect pending CUDA graphs and run float32 softmax on up to 1,024 columns. JavaScript supports a final softmax for dense and four-bit classifiers on Wasm and WebGPU.
- Python adds `inspect_safetensors` and selective loading with `load_safetensors(path, names=...)`. Rust adds `io::load_safetensors_owned`.
- Rust adds packed `QuantizedLinear` constructors and a digit classifier example for CPU, Metal and CUDA. Rust and Python can inspect packed layer widths without evaluating weights.

### Changed

- Rust enables Metal by default on macOS. Disable default features on all Nuvec dependencies for a CPU-only build.
- CUDA supports adjacent rotary pairs, float32 division and faster single-token attention for 64-wide heads. Compiled calls reuse output offsets.
- JavaScript reuses packed attention and SwiGLU weights. Apple WebGPU uses smaller tiles for short projections. Reading a materialized tensor with `eval()` skips CPU worker startup.

### Fixed

- Browser generation handles cancellation between prompt chunks and keeps weights loaded after a stop. The Qwen3 example preserves oversized prompts for editing and can unload the model.
- WebGPU retries a missing adapter once. JavaScript cancellation works even when another event listener blocks propagation.
- Python affine layers reject unexpected global scales. DFlash reports unreadable biases during loading.

## [0.25.0] - 2026-12-20

### Added

- The Rust `mnist` example can resume Adam training at a batch boundary and export inference weights.
- The Rust `embed` example ranks local passages with Qwen3-Embedding-0.6B on CPU or Metal.
- Rust can check CUDA attention shapes without a GPU using `fast::plan_cuda_attention`.

### Fixed

- Metal propagates errors to dependent computations when evaluations overlap or reuse a buffer.
- Node reports the backend compiled into its native add-on. Metal builds preserve the symbol table to avoid a macOS loader error.
- JavaScript identifies invalid shapes, tensor fields, losses and unsupported GPU graphs by code. WebGPU rejects unexpected worker errors without echoing their contents.

## [0.24.0] - 2026-12-20

### Added

- Stream four-bit Qwen3-0.6B and Qwen3-0.6B-Base completions in the browser with `nuvec/lm` and WebGPU. The decoder supports up to 512 evaluated positions.
- Generate text with four-bit Qwen3-0.6B on CUDA in Rust and Python. Check a local model with `python -m nuvec --check DEVICE --model SOURCE`.
- Load named four-bit layers from one Safetensors file with JavaScript `nn.QuantizedLinear.loadMany` or Python `nn.QuantizedLinear.from_weights`.
- Run YOLOv8n detection and pose on CPU or Metal with the standalone Rust example.
- Reuse NumPy output buffers with `array.numpy(out=dst)`.
- Multiply matching float16 or bfloat16 matrices on CUDA with float32 accumulation. This requires `tileiras`. CUDA also supports int32 storage, contiguous slices and readback.
- Replay CUDA request intervals and measure preparation, queue delay and service time separately.

### Performance

- WebGPU reuses model bindings and fuses rotary normalization and SwiGLU projections. Dense and packed networks reuse weights across batch sizes and activations in one device scope.
- CUDA specializes float32 projections with one to four rows on SM 8.6 and 8.9, caches pointwise kernels and avoids repeated scalar zero uploads.
- Python reads scalar values and truth tests directly from Rust.

### Fixed

- Single-row CPU generation avoids expanding contiguous four-bit, group-64 bfloat16 weights at every step.
- WebGPU rejects attempts to reuse startup weights. Invalid packed parameters identify the layer and the affected tensor.

## [0.23.0] - 2026-12-19

### Added

- Rust `Array::copy_to_slice` fills an existing slice in row-major order. `safetensors_prefix` reports the declared file size before loading weights.
- JavaScript can stream Safetensors from a fetch response and restore named layers with `nn.Linear.fromWeights`.
- JavaScript `nn.QuantizedLinear` runs four-bit Rust weights on Wasm and WebGPU. Chain layers with ReLU or GELU and read the result once. Use affine groups of 64 with an optional bias.
- CUDA benchmarks support MLX comparisons, compiler comparisons and offline review of median and p95 latency.

### Changed

- Lowered the minimum Rust version to 1.97.
- Reading a completed Rust array skips scheduling. Scalar `item` reads avoid a temporary vector.
- Browser WebGPU reduces eligible small-batch float32 projections in parallel. The A40 kernel processes four queries per warp for unmasked self-attention at shape `[1, 20, 1500, 64]`.

### Fixed

- Metal attention plans account for overlapping query and softmax buffers in small blocks with attention sinks.
- Generic ARM64 Linux builds avoid an unused half-precision assembly dependency.

## [0.22.0] - 2026-12-19

### Added

- Rust, Python and JavaScript share one release version. All three support explicit dense weights, mean squared error and Safetensors byte round trips.
- JavaScript supports lazy float32 arrays, multi-argument gradients and neural networks through Rust compiled to WebAssembly. Use `materialize()` to keep CPU values and release the graph.
- Run dense networks and attention on WebGPU with reusable weights and one final readback. Import `nuvec/lazy` to defer the CPU evaluator. Serve the CPU binary as `application/wasm`.
- Native Node.js builds support Metal and CUDA. Both support RMSNorm. LayerNorm requires Metal or WebGPU for GPU execution.
- Python adds callable layers, LayerNorm and RMSNorm.
- Rust and Python can inspect pending CUDA operations with `cuda_profile` and require a qualified device with `eval_qualified_cuda`. Rust supports float32 projections on NVIDIA A40 and L4 with driver 595.112.07 on Linux x86-64.
- Rust adds checked Safetensors loading, CUDA float32 `erf` and standalone SIMD128 CPU matrix kernels for Wasm.

### Changed

- On generation 16 Apple GPUs, large bfloat16 prompt projections reuse four-bit weights across 64 rows for groups of 64.
- Single-row contiguous float32 products in the standalone CPU kernels avoid heap scratch space.
- CUDA uses 64 × 64 tiles for eligible tall float32 products with partial final rows on compute capability 8.6.

### Fixed

- The Nuvec and MLX quantization benchmarks now wait for the final measured product without launching an extra one.
- Fully masked leading rows in causal attention now return zero and contribute no gradient when queries outnumber keys.
- CUDA benchmarks record TF32 settings. The Rust benchmark waits for the first matrix product to finish before reporting its time.
- Cross-entropy dispatch and generation memory limits now follow the active stream inside `with_stream`.

## [0.21.0] - 2026-12-17

### Added

- Rust `nuvec::data::Batches` keeps training arrays aligned during shuffling and streams NumPy rows with row and byte limits. The MNIST and regression examples demonstrate both paths.
- Python `Quantized.concat_rows` joins compatible packed weights without requantizing them.
- Install `nuvec[bf16]` for NumPy bfloat16 conversion. Check a device with `python -m nuvec --check cpu --workload bf16`.
- The Python CLI suggests a device check and gives a retry command when an accelerator is unavailable.
- The packed benchmark supports selected row counts, residual blocks and MLX CPU and Metal comparisons. `just bench-packed` measures Rust caller and worker latency.

### Changed

- NPY readers require one array with a valid shape, explicit layout and exact payload length. Headers are limited to 10,000 bytes and ranks to 64.
- Python release checks verify wheel contents and dependency metadata before publication. RunPod sessions accept hourly price and time limits.

### Fixed

- Metal rounds float32 subnormals consistently with the CPU during bfloat16 casts, including fused casts. Metal builds track shader changes across checkouts.
- Packed diagnostics detect reversed codes and swapped groups. Private CUDA wheel checks reject mismatched versions and oversized copies.
- The language model benchmark separates model load time and excludes the first token from decode throughput. Smoke and quick gates compare unrounded ratios and reject incomplete repeats.

## [0.20.0] - 2026-12-17

### Added

- Pack, inspect and multiply affine weights in Python with `nv.quantize`, `nv.Quantized` and `nv.quantized_matmul`. Check a four-bit product with `python -m nuvec --check cpu --workload packed`.
- Pass packed weights and nested gradient tuples to `nv.validate` and `nv.eval`. Inspect logical weight bytes with Python `packed.nbytes` or Rust `packed.nbytes()?`.
- Enable causal attention in Python with `causal=True`.
- Select a Rust worker device with `Device::from_backend`. Inspect Metal kernel packaging with `metal::NAX_MODE` and CUDA device capacity with `memory::cuda_device_info()`.
- Experimental CUDA adds grouped and causal float32 attention, float32 slice updates, four-bit affine projections and bfloat16 conversion.

### Changed

- Single-token CPU projections read contiguous four-bit affine weights directly for float32 inputs and groups of 64. Leading singleton dimensions are supported.
- Apple Accelerate handles large float32 projections with either contiguous or transposed weights.

### Fixed

- Local Apple Silicon wheels now target macOS 15, matching published wheels.

## [0.19.0] - 2026-12-16

### Breaking changes

- Python uses `"metal"` for Apple GPUs. Replace `"gpu"` in `nv.device()` calls and comparisons with `nv.current_device()` or `Array.device`.

### Added

- Compile Python functions that return nested tuples, including `nv.value_and_grad`. Set `cache_capacity` and inspect `cache_info()`. Rust exposes `FlatProgram` and `CacheInfo`.
- Check device readiness with `device_report()` or `python -m nuvec --check metal`. Inspect pending graphs with Rust `Scheduled::validate()` or Python `nv.validate()`. Use `nv.guard_host_reads()` to catch implicit transfers.
- Experimental Linux CUDA builds support float32 projections, activations, RMS normalization and unmasked attention. Inspect memory and launches with `cuda_stats()`. Private Python wheels use the `+cu13` suffix. PyPI Linux wheels run on CPU.
- Python adds ReLU, SiLU, SwiGLU, RMS normalization and scaled dot-product attention.
- Compare all 12 Chronos-2 blocks with the official pipeline on CPU, Metal or experimental CUDA. The Python example accepts grouped observations and weather forecasts, checks UTC release times and rejects constant history.

### Fixed

- CUDA checks buffer bounds and strides before dispatch and synchronizes managed host writes. Contiguous transfers avoid intermediate CPU buffers.
- File range reads reject overflowing offsets and clear gaps in reused buffers.
- Failed Python device selection identifies the backend that remains active.

## [0.18.0] - 2026-12-15

### Added

- Typed Python package for CPython 3.11+ with lazy arrays, NumPy interoperability, autodiff, graph compilation and local language models.
- Rank-aware and weighted least squares for one or more responses in Rust and Python. Inspect rank, singular values and residuals or reject deficient fits.
- Exact and fixed-size mask selection with parallel scans on Metal. Fixed-size results work inside compiled functions.
- Inspect local checkpoints with `nuvec_lm::inspect` or `generate --inspect`. Stream or collect text with `LocalModel`, use multiple stop strings and measure time to first visible text.
- `nuvec::metal::METALLIB_MODE` reports how shaders were built without initializing the device.
- Chronos-2 example with raw CPU and Metal quantiles checked against the official pipeline.

### Changed

- Accelerate QR reuses the packed design for Q. Large dense CPU projections with transposed weights can use Accelerate.
- Numerical and decode checks preserve partial results and verify model, prompt and executable identities.

### Fixed

- `topk` returns ascending values when selecting the entire axis.
- Least squares preserves small residuals at extreme scales. Portable SVD uses bidiagonal QR for dependent columns, which can cost more on large matrices.

## [0.17.0] - 2026-12-05

### Added

- Routed-expert LoRA on float and quantized projections, with mlx-lm adapter interchange. The training-capacity tool can select and replay measured workloads for an allocator budget.
- Base-versus-adapter loss evaluation with `lora --test --compare-base`. The generation example accepts saved adapters and supports raw text output with metrics on stderr.
- Layer-level DeepSeek-V4.1 mHC and Engram operations with CPU and Metal reference tests.

### Fixed

- Warm-load benchmarks measure every engine order so startup comparisons account for run-order effects.
- Grouped expert gradients avoid per-route weight copies. Four 512-token rows fit within an 18 GiB training budget on the measured four-bit Qwen3-30B-A3B adapter workload.
- Evaluation includes partial minibatches, excludes padding targets and disables dropout during scoring. The adapter-quality recipe forwards subcommands and output paths.
- Fully masked attention rows return zero. Half-precision backward preserves small FP16 gradients and large BF16 scores. The more accurate arithmetic costs time on some workloads: on M4 Pro, unrestricted FP16 at 2,048 tokens took 56.32 ms versus 47.53 ms on v0.16.0.
- Metal in-place kernels use a single binding for donated storage. Forward attention respects compiled threadgroup memory limits, and switching source checkouts invalidates stale Metal libraries.

## [0.16.0] - 2026-11-27

### Added

- `just qualify-mlx` for CPU and Metal fixtures and 16 frozen greedy prompts on two checkpoints.
- Opt-in affine eight-bit paged KV for full-attention Qwen3 and a single-sequence DeepSeek-V3.2 attention layer with resumable sessions.

### Changed

- Numerical fixtures and release benchmarks use MLX 0.32.5 and mlx-lm 0.32.2.

### Fixed

- Metal matches MLX's reduction order for eligible 9–15-row transposed FP16 and BF16 products on M3 and newer. This fixes prompt-logit differences in AutoAWQ and GPTQ checkpoints. On M4 Pro, two short FP16 projections ran 1.6–2.7× faster, while the 14 × 4096 × 4096 product took 20% longer.
- Convolution applies negative padding to the dilated input, including overpadded transposed convolutions.
- CPU and Metal low-precision quantization preserve E4M3 NaNs and decode the E8M0 scale byte `0xff` as NaN.
- CPU sigmoid and log-add-exp now match MLX's recorded f16 and bf16 results on the profiled M4 Pro.
- Metal gated-delta updates with mixed query and key dtypes now use the compositional implementation.
- Benchmark comparisons reject mismatched cells. Quick-tier validation checks raw samples and the previous-release ratio. Concurrency fixtures verify the advertised prompt length.

## [0.15.0] - 2026-11-17

### Added

- `just parity-tokens MODEL` and the `greedy_parity` example: greedy tokens against mlx-lm's
  on a cached checkpoint, with the first differing step and both margins.
- `softmax_precise` (MLX's `precise=True`).

### Changed

- `softmax` is MLX's default: float16 and bfloat16 accumulate in their own type.
- The GPU's `expm1` and `erf` are MLX's (one-step reduction), no longer faithfully rounded.

### Fixed

- GPU numerics equal MLX's bit for bit over every half-precision value (`sigmoid`,
  `logaddexp`, contraction in norms, `rope` and convolutions, half-precision sums, head-256
  attention routing). Qwen3.5-9B's greedy tokens equal mlx-lm's on 22 of 22 prompts (was 4).

## [0.14.0] - 2026-11-16

### Added

- Draft trees (DDTree) for DFlash drafters on attention-only models: the most likely
  prefixes verified in one pass, the accepted path kept (`DraftPolicy::Tree`).
- DSpark drafters (`Qwen3DSparkModel`, e.g. `deepseek-ai/dspark_qwen3_8b_block7`) through
  `DFlashDrafter`, with their confidences (`last_confidence`).
- `fast::quantized_attention`: decoding over a quantized KV cache in one kernel, 1.56×
  mlx-lm's decode speed on Qwen3-8B at 38K tokens with an 8-bit cache.
- Prompts over quantized KV caches run the fused attention: 8-bit peak memory at 19K
  tokens 8.6 → 6.3 GB.
- `KvQuant::rotate`: Hadamard-rotated keys; 3-bit caches at 1.16× bf16's perplexity
  (unrotated 1.87×). The `perplexity` example scores a text through a cache format.

### Changed

- `DraftPolicy::Auto` with DFlash and MTP drafters times plain decoding, chains and trees
  and keeps the fastest.
- Row-exact affine products read each weight once for up to four rows (4-bit 3 rows
  1.24× → 1.02× MLX's time).
- `qqmm` without global scales routes as `quantized_matmul` (MLX `main` #4796): 256 rows
  0.46× MLX 0.32.4's time.
- M1 and M2 Ultra run the affine `qmv_mma` from 4 rows (ml-explore/mlx#4890).
- MXFP4, MXFP8 and NVFP4 products of 6–16 rows run MLX `main`'s `fp_qmv_mma`: 8 rows
  0.39–0.45× MLX 0.32.4's time.
- `KvCache::quantize` is `KvCache::to_quantized` (mlx-lm's name; not `Array::quantize`).

### Fixed

- GPU sorts of several rows that each need more than 1,024 blocks (MLX `main` #4807: merge
  partitions per row, 64-bit row offsets).

## [0.13.0] - 2026-11-15

### Added

- DFlash speculative decoding (`DFlashDrafter`): z-lab's DFlash and DFlash 2 block
  drafters, bfloat16 or quantized on load, on Qwen 3–3.8, Gemma 4 and gpt-oss targets
  (YaRN, attention biases, logit soft caps), each equal to z-lab's reference. On an M4 Pro
  (4-bit): 2.16× plain decoding on Qwen3-8B (1.75× dflash-mlx), 2.05× on Qwen3.5-9B, 2.8×
  with DFlash 2 on Qwen3.8-27B.
- `GenerateOptions::row_exact`: speculative and batched tokens equal `generate`'s, bit for
  bit.
- NVFP4 global scales as MLX's: `ops::quantize_scaled`, `Quantized::global_scale` (used by
  `dequantize`, `quantized_matmul` and `gather_qmm`), and `global_scale_x` with the
  weight's scale in `qqmm` and `gather_qqmm` (`QqmmWeight::Scaled`), with MLX's kernels,
  routing and backward; bit for bit with MLX's GPU.
- `Model::forward_layers`: the logits and the outputs of chosen decoder layers.

### Changed

- Speculative decoding and the `Batcher` route products as MLX's by default (as mlx-lm);
  `row_exact` opts in to exactness. `BatcherOptions::batch_invariant` is removed;
  `verify_rows` takes the mode (16 rows, or 8 row-exact).
- Affine 4- and 8-bit products of 3–16 rows over large matrices run MLX `main`'s
  `qmv_mma`: an 8-row Qwen3-8B 4-bit forward pass costs about one decode step, from 2×.
- `qqmm` and `gather_qqmm` take `global_scale_x: Option<&Array>`; `GatherQmm` lost
  `global_scale` and its lifetime (the weight carries the scale); `Quantized` has
  `global_scale`.
- Loading a DFlash drafter directory as a model is an error naming `DFlashDrafter::load`.

### Fixed

- Multi-process distributed tests retry when a picked port is taken before a rank binds it.

## [0.12.0] - 2026-11-15

### Added

- LFM2-MoE (`lfm2_moe`) in nuvec-lm, with mlx-lm's results, in mlx-community and Hugging
  Face layouts.
- Speculative decoding on Granite 4 and LFM2: Mamba-2 and short-convolution states roll
  back rejected drafts; the tokens equal plain decoding's.
- `graph::is_released` and `Error::Released`: a sibling whose handles were all dropped
  after evaluation has released its data, as MLX detaches siblings.

### Changed

- Row-exact affine products of 3–8 rows (lanes, verification) take three rows per weight
  read where that is cheaper: 8-bit at 0.68–0.98× MLX's time at every count (3 rows from
  1.11×), 3-bit 3 and 6 rows at parity. Each row keeps its one-row bits.
- `block_masked_mm` runs MLX's masked GEMM: 1.01× MLX's time, from 1.94×.
- `nuvec_lm::Lfm2` has `expert_bias` and `routed_scaling_factor`, and is no longer `Eq`.

### Fixed

- An evaluated output no longer keeps its siblings' data (mrun's B7): keeping
  `fast::gated_delta`'s state and dropping its output frees the output at once.

## [0.11.0] - 2026-11-15

### Added

- Granite 4 (`granitemoehybrid`: Mamba-2 and attention layers, experts with a shared MLP
  or dense) and LFM2 (`lfm2`: gated short convolutions and attention) in nuvec-lm, with
  mlx-lm's parameter names and results, in mlx-community and Hugging Face layouts; prompt
  caches and quantized KV caches work with them. Speculative decoding, the paged `Batcher`
  and tensor parallelism refuse them.
- Quantized KV caches, as mlx-lm's `kv_bits`, `kv_group_size` and `quantized_kv_start`:
  `GenerateOptions::kv_quant` (`KvQuant`), `KvCache::quantize`, `quantize_at`,
  `is_quantized` and `nbytes`. The attention equals mlx-lm's bit for bit; sliding-window
  layers and sinks are supported too. Prompt-cache files read and write `QuantizedKVCache`
  layers. The `generate` example takes `--kv-bits`, `--kv-group-size` and
  `--quantized-kv-start`.

### Changed

- `nuvec_lm::LayerType` has `Mamba` and `ShortConv` (breaking for exhaustive matches);
  `Config` has `granite` and `lfm2`.

### Fixed

- Affine quantized products with K of 64 or 128 run MLX's `qmv_quad` kernel, as MLX routes
  them, and equal MLX's results bit for bit (float32 differed by up to 1.2e-6).

## [0.10.0] - 2026-11-14

### Changed

- `graph::Primitive::QuantizedMatmul` has a `row_exact` field: whether the product was built
  inside `with_row_exact` (breaking for code that constructs or matches the variant without
  `..`).
- `NUVEC_NAX=auto` runs the Neural Accelerator kernels on M5-class GPUs (MLX's rule); other
  GPUs keep them off. `NaxReason::Unmeasured` is removed.

### Fixed

- A quantized product built inside `with_row_exact` is row-exact wherever it is evaluated.
  Before, only gathered products kept the mode; a lane step built inside and evaluated
  outside could give a lane other bits than its solo decode.

## [0.9.0] - 2026-11-14

### Added

- `fast::ssm_update` and `fast::ssm_scan`: Mamba-2's one-token update and prompt pass (Granite
  4's SSM layers), mlx-lm's kernel and `ssm_attn`, with its bits on the GPU.
- `nuvec_lm::save_prompt_cache` and `load_prompt_cache`: prompt caches in mlx-lm's file
  format (plain, hybrid and sliding-window models), interchangeable with mlx-lm's.

### Changed

- Row-exact affine quantized products of 2 and 3 rows read each weight once per pair of rows
  (from 4 rows before): two lanes under `with_row_exact` cost 1.0× one lane with weights read
  from memory (0.89× MLX's time). `just bench-rows` measures the row-exact mode and weights
  read from memory.

### Fixed

- CPU products of up to 16 rows give each row the bits of the row alone: dense, quantized
  and gathered products, and the attention fallback's serial rule, so a verification under
  `with_row_exact` decodes on the CPU exactly as serial decoding (it differed by up to
  2.6e-5 in float32). One kernel reduces each element in an order fixed by K alone (NEON on
  aarch64) and reads the weights once per 8 rows.
- Two ranks of one group in one process fail their GPU collectives at once, naming the
  ranks, instead of waiting for each other until the timeout; on the CPU stream they work.

## [0.8.0] - 2026-11-09

### Added

- The rest of `mlx.core`: `hadamard_transform` (MLX's kernels, its bits on the GPU),
  `segmented_mm` (MLX's segmented GEMM), `block_masked_mm`, `qqmm` and `gather_qqmm`
  (activations and weights quantized in MXFP4, MXFP8 or NVFP4; `QqmmWeight` takes a dense
  or a quantized weight; MLX's quantized backward) and `einsum_path`. Every `mlx.core` and
  `mx.linalg` function now has a nuvec counterpart.
- MLX's convolutions: `conv2d`, `conv3d`, `conv_general` (`ConvOptions`: asymmetric and
  negative padding, kernel and input dilation, groups, flip), `conv_transpose1d`, `2d`, `3d`
  and `convolve` (`ConvolveMode`); `ConvArg` takes one value or one per axis. The GPU routes
  as MLX: implicit GEMM (2-D, 3-D), the general 2-D kernel, Winograd F(6×6, 3×3), the
  depthwise 2-D kernel, otherwise unfold and GEMM; nuvec's depthwise kernel covers 1-D, 3-D
  and depth multipliers. Winograd keeps float32 tiles for half-precision inputs
  (`NUVEC_CONV_WINOGRAD=fast`: MLX's half tiles, `0`: off). Differentiable, batched under
  `vmap`.
- nuvec-nn: `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose1d`, `ConvTranspose2d`,
  `ConvTranspose3d`, `MaxPool1d`, `MaxPool2d`, `MaxPool3d`, `AvgPool1d`, `AvgPool2d` and
  `AvgPool3d`, as MLX's `nn` (initialisation, padding values, names).
- The `conv` and `special` benchmarks against MLX's GPU (`just bench-conv`, `just bench-special`).
- `just release X.Y.Z` (version, changelog, every gate, commit and tag) and
  `just bench-parity --tier smoke` (two models, about 10 minutes): releases no longer wait
  for the long benchmarks.
- `nuvec::linalg`, MLX's `mx.linalg`: `qr`, `svd` (and `svd_values`), `eigh`, `eigvalsh`,
  `eig`, `eigvals`, `lu`, `lu_factor`, `cholesky`, `inv`, `tri_inv`, `cholesky_inv`, `pinv`,
  `solve`, `solve_triangular`, `det`, `slogdet`, `cross` and `norm`, in float32 and float64,
  batched, with MLX's conventions (LU pivots included). The decompositions run on the CPU
  (pure-Rust `faer`, or Accelerate's LAPACK with the feature `accelerate`), also on a GPU
  stream, without a copy. Unlike MLX's, they are differentiable: `inv`, `solve`,
  `solve_triangular`, `tri_inv`, `cholesky`, `cholesky_inv`, `qr`, `eigh`, `eigvalsh`,
  `svd`, `pinv`, `det` and `slogdet`.
- `matrix_norm`: the 2, −2 and nuclear orders.
- The feature `accelerate` (`nuvec`, `nuvec-core`, `nuvec-cpu`): Accelerate's LAPACK for
  `linalg` on Apple targets.
- MLX's missing element-wise functions as primitives, with CPU and Metal kernels, MLX's
  derivatives, vmap and fusion under `compile`: `erf`, `expm1`, `log1p`, `log2`, `log10`,
  `tan`, `sinh`, `cosh`, `arccos`, `arccosh`, `arcsin`, `arcsinh`, `arctan`, `arctanh`,
  `rsqrt`, `floor`, `ceil`, `round` (with decimals), `arctan2`, `remainder`, `bitwise_and`,
  `bitwise_or`, `bitwise_xor`, `bitwise_invert`, `left_shift`, `right_shift`, with MLX's
  NumPy-style aliases (`acos`, `atan2`, …).
- MLX's compositions: `square`, `reciprocal`, `trunc`, `degrees`, `radians`, `positive`,
  `real`, `imag`, `conj`, `divmod`, the logical operations, `isnan`, `isinf`, `isfinite`,
  `isposinf`, `isneginf`, `nan_to_num`, `isclose`, `allclose`, `array_equal`, `clip`,
  `count_nonzero`, `minmax`.
- MLX's shape, creation and linear-algebra functions: `flip`, `roll`, `tile`, `pad` (four
  modes), `moveaxis`, `swapaxes`, `matrix_transpose`, `flatten`, `unflatten`, `unstack`,
  `atleast_1d`/`2d`/`3d`, `broadcast_arrays`, `tri`, `tril`, `triu`, `eye`, `identity`,
  `diag`, `diagonal`, `trace`, `linspace`, `meshgrid`, the windows, `tensordot`, `inner`,
  `outer`, `kron`, `vecdot`, `einsum`, `diff`, `median`, `searchsorted`, `unique`,
  `as_strided`, `empty`, `empty_like`, `matrix_norm` (without the SVD-based orders), and the
  dtype predicates `issubdtype`, `isdtype`, `can_cast`, `result_type`.
- nuvec-nn: MLX's activations `gelu`, `relu2`, `relu6`, `leaky_relu`, `prelu`, `elu`,
  `selu`, `celu`, `softplus`, `softsign`, `softshrink`, `hard_shrink`, `hard_tanh`,
  `hardswish`, `mish`, `log_sigmoid`, `log_softmax`, `softmin`, `glu`, `step`.
- `scripts/op_coverage.py`: `mlx.core`'s functions against nuvec's.
- `fast::linear_cross_entropy` and `nuvec_nn::losses::linear_cross_entropy`: the cross
  entropy of an output head computed in row chunks, so the `[N, vocab]` logits never exist.
  Under a gradient transform each chunk's hidden-state gradient comes from the same logits
  (no extra product); a trainable head's gradient is computed only when used.
- `Model::token_losses` (the chunked loss over a model's head: dense, quantized, tied, or
  Gemma 4's soft-capped) and `Model::forward_hidden_uncached`.
- Fine-tuning options of `mlx_lm.lora`, in `nuvec_lm::tuner` and the `lora` example:
  `--fine-tune-type` (`lora`, `dora`, `full`), `--optimizer` (`adam`, `adamw`, `muon`,
  `sgd`, `adafactor`), `--grad-checkpoint`, `--resume-adapter-file`, `--test` and
  `--test-batches`, and `--config` YAML files with `lora_parameters`, `optimizer_config`
  and `lr_schedule`. `tuner::build_optimizer`, `tuner::build_schedule`, `tuner::read_config`
  and `lora::apply` are the library side.
- `Model::set_grad_checkpoint`: blocks recompute their activations in the backward pass.
- DoRA: `LoraLinear::dora` (mlx-lm's `DoRALinear`) and `lora::linear_to_dora_layers`;
  DoRA and full fine-tuning adapter directories load in mlx-lm and nuvec-lm.
- `nuvec_nn::optim::Adafactor`, as MLX's `optimizers.Adafactor`.
- `lora::save_weights` and `lora::load_weights` (trained weights, mlx-lm's numbered
  checkpoints and `resume_adapter_file`).
- Chat templates (`nuvec_lm::chat`, feature `chat`, on by default): `ChatTemplate` renders a
  checkpoint's templates as transformers' `apply_chat_template` (its environment, template
  selection, special tokens, tools, reasoning fields and `continue_final_message`), with
  `minijinja`. Text and ids equal transformers 5.22.1's for 33 mlx-community checkpoints.
  `chat::prompt_ids` builds `mlx_lm.generate`'s prompt.
- `TokenizerConfig`: `tokenizer_config.json`'s special tokens and chat templates.
- mlx-lm's chat (`{"messages", "tools"}`) and completion (`{"prompt", "completion"}`)
  training data and `--mask-prompt` (`tuner::DataOptions`, `Dataset::from_rows`,
  `Dataset::load_with`, `Dataset::rows`), with the `*_feature` keys of the `--config` file.
- Tekken's split pattern (Mistral NeMo, Ministral, Mistral Small 3): these tokenizers load.
- The `generate` example takes `mlx_lm.generate`'s template options: `--system-prompt`,
  `--prefill-response`, `--chat-template-config` and `--ignore-chat-template`.

### Changed

- `einsum` contracts three operands or more in MLX's greedy order (opt_einsum's), as
  `einsum_path` reports, instead of left to right.
- `conv1d` runs MLX's convolution kernels on the GPU (its depthwise kernel stays nuvec's).
  `graph::FastOp::DepthwiseConv1d` is now `graph::FastOp::Conv`, every convolution's fused
  operation.
- Adafactor, Adam and the fast operations' fallbacks use `square` and `rsqrt`.
- The `generate` example renders the prompt with the checkpoint's chat template by default,
  as `mlx_lm.generate` (`--chat` and its hard-coded ChatML are gone).
- Batches come in `mlx_lm.lora`'s order: a loaded dataset is sorted by its raw rows' number
  of keys (mlx-lm's `CacheDataset`; tokenized datasets stay sorted by length), and batches
  are visited in numpy's `np.random.permutation` order, from one `np.random.seed(seed)`
  state shared by training and validation. `TrainingArgs::seed` and `iterate_batches`'s
  seed are `u32`, as numpy's.
- The `lora` and `generate` examples need the `chat` feature.
- LoRA training: `default_loss` uses the chunked loss; a LoRA layer's backward pass keeps
  only its input (not its float32 copy) and frees its cotangent before the layer below;
  `swiglu` keeps only its two inputs. Against `mlx_lm.lora` (batch 4, 50 iterations):
  Qwen3-0.6B-4bit trains at 1.13× its speed at 0.42× its peak memory (from 0.98× and
  0.86×), Llama-3.2-3B-Instruct-4bit at 1.02× and 0.60×, and Qwen3-0.6B with rows of
  about 2,000 tokens and gradient checkpointing in both at 1.03× and 0.28×.

### Fixed

- `just bench-parity --release` runs again after a release run: its own records no longer
  count as uncommitted changes.
- The `lora` example seeds the generator with `--seed` before drawing the adapters, as
  mlx-lm; its losses no longer change from run to run.
- Text training rows end with the tokenizer's EOS (`tokenizer_config.json`), as mlx-lm's,
  not `config.json`'s first: Llama 3.x rows ended with `<|end_of_text|>` instead of
  `<|eot_id|>` (`tuner::eos_token_id`).
- A gradient checkpoint differentiates only the inputs whose gradients are used, so a
  checkpointed block over frozen quantized weights no longer fails.
- `tuner::train` takes any optimizer, compiles the accumulated steps too (as mlx-lm), saves
  the trainable weights (mlx-lm's `trainable_parameters`) and numbered checkpoints.
- The `lora` example trains only with `--train`, as `mlx_lm.lora`.
- `AdapterConfig` has a `fine_tune_type`; `adapter_config.json` records it.
- `Model::forward_hidden` and `Model::logits` work for Gemma 4 (the soft-capped head).

## [0.7.0] - 2026-11-06

### Added

- Encrypted ring traffic: with a key, every connection derives a key per direction
  (HKDF-SHA256) and seals every frame with ChaCha20-Poly1305. A changed, replayed or
  reordered frame, or a rank that does not encrypt, fails with an error naming the peer.
  Results are bit-identical to an unencrypted ring's. An encrypted 32 MB hop runs at about
  1.7 GB/s over loopback. `Options::encrypt(false)` or `NUVEC_DISTRIBUTED_ENCRYPT=0` keeps
  authentication only.
- A test of a peer that stops mid-transfer without closing its connections (a sleeping Mac):
  the waiting transfer fails within the timeout on the GPU stream, and the others re-form.
- `scripts/bench_distributed.py` measures encrypted rings and a 32 MB pipeline hop.
- LoRA training as mlx-lm's tuner (`nuvec_lm::tuner`): `text` JSONL datasets, mlx-lm's
  length-sorted padded batches and masked loss, a compiled training step, gradient
  accumulation, validation, reports and adapters in mlx-lm's layout; the `lora` example
  takes `mlx_lm.lora`'s options. Qwen3-0.6B-4bit trains at 0.96× `mlx_lm.lora`'s speed at
  0.86× its peak memory (`scripts/bench_lora.py`).
- `Model::forward_uncached`: logits without a cache, as mlx-lm's `model(inputs)`.
- The `ttft_parts` example (nuvec-lm) and `scripts/ttft_parts.py` time a short prompt's
  first token part by part, in both engines; `scripts/bench_creation.py` times creation ops.

### Changed

- The ring's handshake carries the mode (authenticated or encrypted), so keyed ranks of
  earlier versions cannot join a keyed group of this one.
- Attention gradients follow MLX's backward: under a gradient transform the tiled
  attention kernel keeps each row's log-sum-exp, and the backward is one operation over
  tiles of 1,024 × 1,024 that reuses one set of tile buffers and accumulates in float32
  (no softmax recomputed). Forward plus backward takes 1.00–1.02× MLX's time at 2,048 and
  4,096 keys (from up to 2.3×), with peak memory 0.78–0.87× MLX's (from up to 6.1×).
- `zeros`, `ones` and `full` of 64 KB and more are filled when they are evaluated, on the
  evaluating stream's device, as MLX's: creating one takes about 1 µs and allocates nothing
  until it is evaluated (256 MB `full`: 16.8 ms on the host, now 1.4 ms on the GPU, MLX
  1.6 ms). Smaller ones are filled at once on the host. An allocation that fails is
  reported when the array is evaluated.
- A copy of one element broadcast fills 16 bytes per GPU thread, as MLX's scalar copy.
- nuvec-lm's KV cache grows with zeros written on the GPU, as mlx-lm's lazy `mx.zeros`,
  instead of zeroing fresh memory on the host: the first token of a 25-token prompt on
  Qwen3-0.6B after mlx-lm's cache clears 16.5 → 14.5 ms (mlx-lm 15.2 ms).

## [0.6.1] - 2026-11-03

### Fixed

- A collective on a GPU stream that waits more than a few seconds for its peers (a peer in a
  long prefill, or starting late) no longer fails with `GPU Timeout Error`: the GPU work
  that reads its result is committed once it is done, so the GPU never waits for the
  network (MLX's communication stream waits on the GPU). Tensor-parallel decode on one Mac
  is up to 7% slower than in 0.6.0 (Qwen3-0.6B, 2 ranks), about 3% on Qwen3-8B.

## [0.6.0] - 2026-11-03

### Added

- Distributed backends as MLX's: `distributed::init_backend(strict, Backend::{Any, Ring, Jaccl})`
  and `distributed::is_available(backend)`; a second `init` of a backend returns its group.
- Experimental JACCL backend (feature `jaccl`): MLX's collectives over Thunderbolt 5 RDMA,
  mesh or ring, started by `mlx.launch --backend jaccl|jaccl-ring`; `jaccl::devices()` lists
  RDMA devices. Not yet verified on Thunderbolt 5 hardware.
- `distributed::sum_scatter`, on every backend, with gradient, forward-mode and `vmap` rules.
- `Group::close` and `Group::health`; TCP keepalive on every connection. `init` never returns
  a failed or closed group, so a group can re-form in the same process.
- Pre-shared-key authentication of distributed connections (`NUVEC_DISTRIBUTED_KEY`,
  `Options::key`, HMAC-SHA256).
- Tensor parallelism (nuvec-lm), as mlx-lm's `model.shard(group)`: `Model::shard` and
  `load_model_sharded`.
- Pipeline parallelism (nuvec-lm), as mlx-lm's `--pipeline`: `load_model_pipelined(dir,
  group, Split)` and `Model::pipeline`. Each rank reads only its stage's tensors; the `Batcher`
  keeps one micro-batch per stage in flight. Gemma 4 is not supported.
- Generation controls (nuvec-lm): `GenerateOptions::stop` (`Stop::tokens`, `Stop::strings`),
  `ignore_eos` and `min_tokens` in `generate`, `Batcher` and `speculative_generate`;
  `TextStream` streams text without stop strings; `finish_reason` on `Generation` and
  `SpeculativeGeneration`.
- `nuvec::memory` (MLX's memory functions: `active_memory`, `peak_memory`, `set_memory_limit`,
  `set_wired_limit`, `clear_cache`, `physical_memory`, …) and `nuvec::metal` (`is_available`,
  `device_info`, `nax`, `profile`, `start_capture`/`stop_capture`), with or without a GPU.
- `ops::depends`, `Error::is_oom`, `Model::kv_bytes_per_position`, `Quantized::affine` and
  `Quantized::fp`.
- `io::safetensors_tensors`, `io::align_safetensors` and `io::load_safetensors_cached`;
  nuvec-lm keeps aligned copies under `NUVEC_ALIGNED_CACHE`, so mlx-community checkpoints map
  without a copy after the first load. Filtered loads of aligned files map only kept tensors.
- Fused kernels, bit-identical to their compositions: `fast::norm_rope_at`,
  `fast::moe_route`, `fast::weighted_sum`, `fast::residual_rms_norm` and
  `fast::causal_conv1d_slots`; `PagedCache::insert_many`.
- `MLX_GDN_PACKED=0` keeps Gated DeltaNet off mlx-lm's packed kernel, as in mlx-lm.
- nuvec-gpu: an experimental CUDA runtime (feature `cuda`, Linux); arrays do not use it.
- `just bench-parity` records speculative decoding against mlx-lm's plain decode.

### Changed

- Fewer dispatches per layer, tokens unchanged: the `Batcher`'s decode step, batched prefill
  into the paged cache, Qwen 3 MoE, gpt-oss and Gemma 4 expert routing, Gemma 4 norm chains,
  and Gated DeltaNet convolution in a `Batcher` step.
- Decode attention at head size 512 (and 256 in float32) reads one key per step: 5–7× faster
  in bfloat16 from 1K to 32K keys; Gemma 4 26B decodes 1.2–1.4× mlx-lm's speed at 3.7K–7.4K
  tokens of context.
- Wired memory uses residency sets of at most 5% of the working set each, as MLX 0.32
  (`MLX_RESIDENCY_SET_MAX_PCT`, `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS`);
  `MemoryStats::residency_sets` counts them.
- `fast::paged_write` takes several sequences (`[B, T, H, D]`, slots `[B, T]`) and strided
  sources.
- `distributed::init(strict)` tries every backend (the ring, then JACCL when built in).
- `send`/`recv` frame an array as two messages; ranks must run the same nuvec version.
- Collectives on a GPU stream run on the group's thread without ending the command buffer,
  as MLX's communication stream, and reduce a donated input in place.
- The TCP ring follows MLX's ring algorithm (both directions, pipelined, in place), with one
  poll(2) thread per transfer, no copy of row-contiguous inputs and 3.7× faster bfloat16 sums:
  all_sum takes 0.24–0.87× MLX's time on 2 ranks and 0.32–0.83× on 4 (4 KB–256 MB).
  Two-rank tensor-parallel Qwen3-0.6B on one Mac: decode 1.36× mlx-lm, prefill 1.03×.
- Flat element-wise kernels of 2^16 elements and more compute 8 bytes' worth per thread, as
  MLX's: a bfloat16 `[2048, 1024]` times a scalar 31.7 → 20.8 µs (MLX 19.6 µs).
- Prefill attention writes the layout the heads' transpose needs, so the transpose no longer
  copies.
- A command buffer that makes new buffers commits after 50 dispatches, as MLX's: first token
  of a 4-token prompt on Qwen3-0.6B after `clear_cache` 9.6 → 8.8 ms.
- Tensor-parallel generation samples on every rank when sampling is greedy or seeded, as
  mlx-lm (`Model::share_sampled`).
- The `pipeline_generate` example runs as `mlx_lm.benchmark` (`--random-prompt`,
  `--ignore-eos`, `--trials`).

### Fixed

- The TCP ring retries transient send failures (`ENOBUFS`, would-block, interrupted) instead
  of failing the group, giving up after 10 s without progress.
- nuvec-lm empties the allocator's cache where mlx-lm does (after each prefill chunk, after
  the first token and every 256 after it, and every 512 `Batcher` steps); two pipeline ranks
  of Qwen3-30B-A3B on one Mac no longer swap (0.1–1.4 → 104–131 tok/s).
- Casts to bfloat16 on the CPU round to nearest even, as MLX's (through float32); about one
  float32 value in 20,000 was rounded down.

### Breaking

| Before | Now |
|---|---|
| `nuvec::gpu::Device::shared()…memory()`, `.set_memory_limit(..)`, … | `nuvec::memory::{stats, set_memory_limit, …}` |
| `nuvec::gpu::Device::shared()…info()`, `.nax()` | `nuvec::metal::{device_info, nax}` |
| `nuvec::gpu::profile` | `nuvec::metal::profile` |
| `nuvec::gpu`, `nuvec::cpu` (the backend crates) | removed from the facade |
| `Error::Op { at: &Location, .. }` | `at: Option<&Location>` (none for an unlocated op error) |
| `Batcher::new(&model, blocks, block_size, max_batch)` | `Batcher::new(&model, BatcherOptions { blocks: Some(blocks), block_size, max_batch, ..Default::default() })` |
| `Batcher::batch_invariant(on)`, `Batcher::micro_batches(n)` | `BatcherOptions::batch_invariant`, `BatcherOptions::micro_batches` |
| `FinishReason::Error(String)` | `FinishReason::Error(nuvec::Error)` |
| `GenerateOptions: Copy` | `Clone` only (it holds stop lists) |

## [0.5.0] - 2026-10-31

### Added

- Floating-point quantization: MXFP4, MXFP8 and NVFP4 (MLX's `mode`) via `QuantMode` /
  `Quant`, equal to MLX's Metal quantizer, products and gathers. NVFP4 experts take a
  per-expert global scale (`GatherQmm::global_scale`).
- Neural Accelerator (NAX) kernels for M5-class GPUs on Metal 4 TensorOps (macOS 26.2;
  the baseline stays macOS 15): dense GEMM, affine 2/4/8-bit products, split-K and sorted
  MoE gathers. `NUVEC_NAX=auto|on|off`, `gpu::Device::nax()`; `auto` stays off until
  measured on an M5.
- Speculative decoding (nuvec-lm): `MtpDrafter` with the model's multi-token-prediction head
  (Qwen 3.5–3.8; from the checkpoint's `mtp.*` weights or `Model::attach_mtp`), `SuffixDecoding`, `DraftPolicy::Auto` and sampled
  verification (temperature, top-p, min-p, top-k). Greedy output is identical to plain
  decoding. New: `Model::{forward_hidden, logits, mtp_forward, new_mtp_cache}`, `verify_rows`,
  `nuvec::speculative::{accept_greedy, accept_sampled}`.
- `nuvec::distributed` (MLX's `mx.distributed`): `Group`, `all_sum`, `all_max`, `all_min`,
  `all_gather`, `send`, `recv`, `recv_like`, `sum_gradients`, lazy and differentiable. New
  `nuvec-distributed` crate with MLX's TCP ring (`MLX_HOSTFILE`, `MLX_RANK`). nuvec-nn:
  `sharded::{AllToShardedLinear, ShardedToAllLinear}`.
- Shapeless compile (MLX's `shapeless=True`): `compile::Options::shapeless(true)`;
  `compile::compile_flat_with` takes options.
- Sliding-window attention: `AttentionOptions::window(W)` (causal); `paged_attention` takes
  window, sinks and head size 512. Head-512 causal prefill runs MLX's blocked kernel.
- Ops: `view` (bit reinterpretation), `to_fp8` / `from_fp8`, `floor_divide`, `power`,
  `Squeeze` and `ExpandDims` primitives, `fast::norm_rope_kv`, `fast::gated_delta_steps_with`.
- Introspection: `Array::buffer_id`, `io::safetensors_footprint_filtered`,
  `DeviceInfo::physical_memory`, `gpu::Device::kernel_names`.
- nuvec-nn: quantized layers in any mode (`from_linear_with`, `from_embedding_with`,
  `quantized()`, `dequantized_weight`); `RopeScaling` (linear, Llama 3, YaRN, LongRoPE,
  proportional) with `Rope::scaled`; `swiglu_oai`, `geglu`, `logit_softcap`.
- nuvec-lm models: gpt-oss and Gemma 4 (text; vision and audio weights skipped).
- nuvec-lm checkpoints: MXFP4, MXFP8 and NVFP4; AutoAWQ and GPTQ (4-bit, 8-bit GPTQ),
  converted at load (`PackedFormat`, `quant::convert_packed`);
  `quant::mxfp4_from_hf_blocks` for gpt-oss's Hugging Face originals. Unsupported `quantization_config` formats are
  refused with a message. nuvec-io loads `F8_E4M3` and `F8_E8M0` tensors as `uint8`.
- nuvec-lm tokenizers: o200k (gpt-oss) and SentencePiece-style BPE with byte fallback
  (Gemma, Llama 2, Mistral), matching Hugging Face `tokenizers`.

### Changed

- **Breaking:** quantization takes a `Quant` and returns a `Quantized`
  (`w.quantize(Quant::affine(64, 4))`, `q.dequantize(dtype)`, `x.quantized_matmul(&q, t)`,
  `x.gather_qmm(&q, …)`) instead of `(group_size, bits)` and separate scales and biases.
  nuvec-nn's `QuantizedLinear` / `QuantizedEmbedding` hold `quant: Quant` and
  `biases: Option<Array>`; nuvec-lm's `Quantization` is `{ default, layers: Vec<LayerQuant> }`.
- **Breaking:** quantized and MoE products from 2 rows route as MLX's (`qmv_wide`,
  `qvm_split_k`), so a row's low bits can differ from its one-row product.
  `nuvec::with_row_exact` restores per-row results; `Batcher::batch_invariant(true)` serves
  each request its solo tokens. Batched Gemma 4 26B-A4B and gpt-oss-20b match mlx-lm
  (were 0.82–0.98×).
- **Breaking (nuvec-lm):** `Drafter::draft` takes the model and returns a `Draft` (`Draft::new`;
  new `observe`, `needs_hidden`, `auto`; implemented for `&mut D` and `Box<D>`);
  `speculative_generate` takes a `DraftPolicy` instead of a draft length;
  `SuffixDecoding::with_min_match`; `PromptLookup`'s host draft is `lookup`.
- **Breaking:** `paged_attention` takes `&AttentionOptions`; nuvec-lm's
  `config::RopeScaling` is nuvec-nn's; `gpu::DeviceInfo` is `#[non_exhaustive]`.
- Attention with head size 192 or 256 composes up to 8 GiB of scores (was 4 GiB), then
  uses the tiled kernel. Qwen3.6-35B-A3B's first token at 64K tokens: 115 s (was 127).
- Qwen3 and Qwen 3.5/3.6 MoE layers weight experts as mlx-lm does (precise router softmax,
  sum in the activation dtype), using less memory.
- Batched prefill splits K only for a single batch item, as MLX: Qwen3-0.6B serves 8
  requests at mlx-lm's speed (was 0.93×).
- `compile` emits constants as literals and uses Metal's default math, as `mx.compile`.
  Compiled `geglu` runs 2× faster.
- Numerics match MLX: float16/bfloat16 `softmax` computes in float32 on every path; GPU
  affine dequantize is one fused multiply-add; `gelu_approx` cubes with `power`.
- CPU updates (`slice_update`, `at(..).set`) write in place when nothing else holds the base.

### Fixed

- Tensors from unaligned (mlx-community) checkpoints are 256-byte aligned on the GPU;
  quantized products ran up to 4% slower depending on placement.
- Arrays of 2^32 elements or more: element-wise ops, row softmax, log-sum-exp and tiled
  matmuls run on the GPU with 64-bit indexing (they fell back to the CPU, e.g. 40 s instead of
  0.8 s).
- Batch-invariant `Batcher` gave Gemma 4 26B-A4B tokens that differed from solo decoding.
- Sliding-window decode depended on key placement in the cache, so gpt-oss's batched tokens
  drifted from solo decoding.
- Sorted MoE gathers gave wrong results for sliced or broadcast operands.
- A NAX load or kernel failure disabled every later NAX product; it now falls back to the
  standard kernels.
- Attention with no queries failed, and causal attention with no keys panicked.
- `compile` merged identical collectives and treated `stop_gradient` as an identity.
- `checkpoint_flat` drew new random numbers when recomputing.
- A custom batching rule returning the wrong outputs or batch axis gave wrong shapes; it is
  now an error.
- `distributed`: a failed transfer left the ring misaligned (later operations now fail with
  the first error); a mismatched `recv` drains the payload; invalid
  `NUVEC_DISTRIBUTED_TIMEOUT` values panicked.
- nuvec-lm: `attach_mtp` left a half-built head on failure; `load_adapters` refused
  `"num_layers": -1`; `linear_to_lora_layers` without keys failed on MoE models;
  SuffixDecoding eviction scanned the whole store; model-free drafters drafted twice per
  token; `resolve` ignored `HF_HUB_CACHE`; qwen2, gpt-oss and Qwen 3.5 configs without
  `rope_theta` used the wrong default.
- nuvec-nn: `MultiOptimizer` panicked on an optimizer returning too few parameters.
- GPU memory: the allocator could evict buffers still in use, fence waits could be skipped
  for reused addresses, and reuse of just-committed memory serialized command buffers
  (decode attention up to 1.2× MLX's time). Some in-place updates copied needlessly.
- Windowless attention kernels carried sliding-window code (about 8% slower).
- `softmax` on the CPU and the attention composition computed float64 in float32.
- Runtime-compiled kernels (`NUVEC_METALLIB=off`) used fast math instead of precise math.

## [0.4.1] - 2026-10-24

### Added

- Indexes for a rank known only at run time: a slice or `Vec` of ranges, one per leading axis, for `i`, `at` and `slice_update`.

## [0.4.0] - 2026-10-23

A new array API (operations are methods that return arrays; errors are sticky and located),
transforms over structured values and derived modules, and an engine surface for inference
servers: attention plans, memory accounting comparable with MLX, row-independent products.

### Added
- Indexing as MLX's `x[...]`: `x.i(..)` with integers, ranges, `..`, `Ellipsis`, `NewAxis`,
  `.step(n)`, index arrays and tuples (basic indices are views); functional updates
  `x.at(..).set(v)` / `.add(v)`.
- `array![...]`, `From` for Rust numbers, arrays, `Vec`s, slices and iterators,
  `Array::from_slice(&data, shape)`, `zeros_like`/`ones_like`/`full_like`, `var`/`std`,
  `split_n::<N>`, `m.select(a, b)`, `with_stream`, `Array::failure`; `Display` prints values
  as MLX; compiler hints for wrong axes, shapes and indices.
- Trees: `Tree`, `Param`, `Static` and `#[derive(Tree)]`, `#[derive(Static)]`,
  `#[derive(Module)]` (new crate `nuvec-macros`); `nuvec::save` and `nuvec::load_into` for
  any tree (a model and its optimizer in two lines).
- `compile_mut`: a compiled training step over `(model, optimizer)`; `compile::Options`.
- nuvec-nn: `num_params`, `summary()`, `display()`, freezing by path, `train`/`training`,
  `save_weights`/`save_trainable`, `map_modules`, `Dropout`, LoRA dropout and rsLoRA,
  `MultiOptimizer`, `AdamW`. nuvec-lm: LoRA adapters (`lora::linear_to_lora_layers`,
  `save_adapters`, `load_adapters`, mlx-lm's directory format).
- `fast::AttentionOptions` (mask, sinks, sliding `window`, `max_score_bytes` cap on score
  memory) and `fast::plan_attention` / `AttentionPlan` / `AttentionKernel` (which kernel a call
  runs and its scratch memory, from shapes).
- `MemoryStats::active_with_mapped` and `peak_with_mapped` (comparable with MLX's
  `get_peak_memory`); `io::safetensors_footprint` / `Footprint` (mapped, copied and transient
  bytes, from headers only); `io::save_safetensors_async` / `SaveHandle`; `ops::copy`.
- Row independence: each row of a product with at most `ROW_INDEPENDENT_ROWS` (8) rows has
  the bits of its one-row product; the crate docs state the determinism contract.
- `THIRD_PARTY_NOTICES` (MLX and mlx-lm, MIT) in the packages with ported code.
- docs.rs builds every crate for `aarch64-apple-darwin` without the Metal toolchain.
- Versioned benchmark records against mlx-lm (decode, time to first token up to 256K
  tokens, peak memory, load time, concurrency), published with the documentation.
- `nuvec::io::load_safetensors_filtered(path, keep)`: loads only the tensors `keep` accepts.

### Changed
- **Breaking:** every array-producing operation (methods, `ops::*`, operators, `fast::*`,
  `random::*`, nuvec-nn layers and losses, nuvec-lm `forward`) returns `Array`, not
  `Result`. Invalid input gives a failed array carrying `Error::Op { op, at, kind }` with
  the caller's location; errors surface at `check()`, `eval()`, `item()`, `to_vec()`, I/O
  and transforms. `ShapeMismatch` and similar variants are now `OpErrorKind`s.
- **Breaking:** operations are methods; the free functions are in `nuvec::ops` only.
  `nuvec::prelude` imports the everyday names.
- **Breaking:** shapes and axes are `i32` (`shape() -> &[i32]`, `shape_n::<N>()`); one
  `Axes` trait (`-1`, `[0, 2]`, `..`; an empty list means no axes, as MLX C++), `*_keepdims`
  twins and option structs instead of `bool` arguments.
- **Breaking:** graph internals (`Primitive`, `SliceArg`, `from_primitive`, …) moved to
  `nuvec::graph`.
- **Breaking:** transforms (`grad`, `value_and_grad`, `vjp`, `jvp`, `vmap`, `checkpoint`,
  `custom_function`, `compile`) take and return trees; gradients have the model's type. The
  positional forms are `*_flat`. `eval`/`async_eval` take any tree.
- **Breaking:** nuvec-nn modules derive `Module`; parameters are `Param`; constructors are
  builders without `bool`s or `Result`; optimizers update with a gradient tree and keep
  their state as a tree; learning rates are 0-D arrays; `load_weights` is strict
  (`load_weights_partial` is MLX's `strict=False`).
- **Breaking:** `fast::scaled_dot_product_attention(q, k, v, scale, &AttentionOptions)`.
- **Breaking:** the memory limit bounds `active + mapped`; mapping or loading past it fails
  with `OutOfMemory`, before mapping. `MemoryStats` is `#[non_exhaustive]`.
- **Breaking:** products with 2–8 rows use row-grouped kernels in which every row has the
  bits of its one-row product, so they differ in the low bits from 0.3.0's tiled products.
- **Breaking:** `FinishReason` is `#[non_exhaustive]` (adds `CacheFull`, `Cancelled`,
  `Error`); `nuvec_cpu::matmul` returns `Result`; the raw `nuvec-gpu` dispatch functions are
  `unsafe`; nuvec-lm `Projection` is `#[non_exhaustive]`.
- `compile` keeps at most 64 traced signatures per function; `Sampler` settings are
  validated; Metal shaders compile in parallel, and a missing Metal toolchain falls back to
  runtime compilation.
- `gather_mm` with one row per output batch uses MLX's gathered matrix-vector kernels.
- Quantized split-K products count their partitions per batch item (`[B, L, K]`), so each
  item has the bits of its product alone (MLX counts all rows; bits differ from MLX's for
  `B > 1`).
- nuvec-lm `Batcher`: decoding is pipelined (the next step is submitted before the
  previous tokens are read; one host read per step); same-length prompts admitted together
  (quantized models, over 64 tokens) are prefilled in one batch, each with its solo tokens.
- Misaligned safetensors files (mlx-community checkpoints) are read in parallel instead of
  mapped and copied; `nuvec_lm::load_model` skips vision and MTP weights and no longer runs
  `Model::warm_up`; `safetensors_footprint`'s `transient` is `mapped + copied`.
- **Breaking:** `MappedFile::section` is replaced by `MappedFile::read_ranges`.

### Removed
- **Breaking:** `Array::scalar`, `Array::full`, `random::split_pair`, root
  `slice`/`slice_update`, `dim()`, `pub use nuvec_core as core`, nuvec-nn's hand-written
  `visit`, `Parameters`, `Frozen`, `update_trainable` and `nuvec_nn::value_and_grad`.
- **Breaking:** the empty `nuvec-distributed` crate and `nuvec::distributed`;
  `nuvec_kernels::kernel_names`.

### Fixed
- Two threads evaluating clones of one GPU graph no longer deadlock; a failed GPU command
  fails only the evaluations that depend on it; long-running threads no longer leak
  Objective-C objects.
- `compile` keeps compiling after the first optimizer step; `checkpoint` saves memory
  inside `compile`; `grad` through a compiled function that captured its input is correct
  on the CPU.
- Malformed safetensors, npy, IDX, JSON and `tokenizer.json` input returns errors instead
  of crashing; paged attention and cache writes stay inside the cache.
- CPU matrix products check sizes, and f16 products accumulate in f32.
- A panic in a `commit_then` completion handler is reported instead of aborting the process.
- Vector and paged attention kernels declare their 1,024-thread limit, so they also dispatch under Metal shader validation on M1.
- Long prefills no longer fail with a GPU out-of-memory error (Qwen3-30B-A3B at 32K tokens):
  the allocator counts mapped weights when it releases cached buffers.
- `Batcher`: one-token prompts, prompts that never fit (rejected at `submit`), requests
  that outgrow the cache, failing steps and cancellation.
- Generation stops at the end-of-sequence ids of `generation_config.json`; tokenizer
  encoding is no longer quadratic on long inputs.
- Threads that never call `random::seed` draw different numbers; optimizer state follows
  each parameter by name.
- Loading mlx-community checkpoints no longer holds the file twice: it is faster than
  mlx-lm's, and its peak memory equals MLX's (it was twice as high).

### Migrating from 0.3

| 0.3 | 0.4 |
|---|---|
| `add(&a, &b)?`, `exp(&x)?` | `a.add(&b)` (or `&a + &b`), `x.exp()`; free: `ops::add(&a, &b)` |
| `sum(&x, &[], false)?`, `sum(&x, &[-1], true)?` | `x.sum(..)`, `x.sum_keepdims(-1)` |
| `argmax(&x, Some(-1), false)?` | `x.argmax(-1)` |
| `cumsum(&x, Some(-1), true, false)?` | `x.cumsum_with(-1, ScanOptions { reverse: true, exclusive: true })` |
| `transpose(&h.reshape(&[b, l, n as isize, -1])?, &[0, 2, 1, 3])?` | `h.reshape([b, l, n, -1]).transpose([0, 2, 1, 3])` |
| `let [b, l] = ...shape()...` | `let [b, l] = x.shape_n::<2>()?;` |
| `slice(&m, &[SliceArg::full(), SliceArg::from(1..2)])?` | `m.i((.., 1..2))` |
| `slice_update(&a, &u, &[..])?` | `a.at((.., 1..2)).set(&u)` |
| `split(&qg, 2, -1)?` | `let [q, g] = qg.split_n::<2>(-1);` |
| `Array::from_slice(&[1.0f32, 2.0], &[2])?`, `Array::scalar(2.0f32)` | `array![1.0, 2.0]`, `Array::from(2.0f32)` |
| `zeros(&[2, 3], DType::F32)?`, `Array::full(&[2], 0.5f32)?` | `ops::zeros([2, 3], DType::F32)`, `ops::full([2], 0.5)` |
| `random::split_pair(&k)?` | `let [k1, k2] = random::split_n::<2>(&k);` |
| `Array::from_primitive(p, inputs)?` | `graph::from_primitive(p, inputs)?` |
| `let y = op(..)?;` before a host decision | `let y = op(..).check()?;` |
| `grad(\|x: &Array\| Ok(..))`, `value_and_grad(f, &[0, 1])(&[w, b])?` | `grad(\|x: &Array\| ..)`, `value_and_grad(\|(w, b): &(Array, Array)\| ..)(&(w, b))?` |
| `vmap(f, &[None, Some(0)], &[])` | `vmap(f).in_axes((None, 0)).call(&(m, v))?` |
| `impl Module for M { fn visit(..) }` | `#[derive(Clone, Module)] struct M { .. }` |
| `nn::value_and_grad(&model, loss)?` | `value_and_grad(\|m: &M\| loss(m))(&model)?` (grads: `M`) |
| `Linear::new(i, o, true)?`, `model.load_weights(w, false)?` | `Linear::new(i, o)`, `model.load_weights_partial(w)?` |
| `sdpa(q, k, v, s, AttentionMask::Causal, Some(&sinks))` | `sdpa(q, k, v, s, &AttentionOptions::causal().sinks(&sinks))` |

## [0.3.0] - 2026-10-21

Batched decoding and serving over a paged KV cache, seeded sampling, and long-context
prefill on hybrid MoE models.

### Added
- `nuvec_lm::Batcher`: serves many requests at once (admission, batched decoding, end of
  sequence and token budgets, preemption when the cache is full); 16 requests on Qwen3-8B
  finish 2.1× faster than one after another, with the same tokens.
- `nuvec_lm::PagedCache` and `decode_batch`: sequences of different lengths decode in one
  forward pass, hybrid models included, each with the tokens it gets alone; at 8 sequences
  Qwen3-8B reaches 149 tok/s and Qwen3.6-35B-A3B 223 tok/s in total.
- `fast::paged_attention`, `fast::paged_write` and `fast::gated_delta_slots`: attention,
  cache writes and the gated delta rule over block tables and state pools.
- `GenerateOptions::seed`: a seeded generation gives the same tokens every time, alone or
  batched (`Sampler::sample_with` and `sample::categorical_with` take an explicit key).

### Changed
- **Breaking:** `GenerateOptions` has a new field, `seed`.
- Element-wise operations, softmax and `slice_update` write into inputs the evaluation
  owns, and large intermediates are released as soon as nothing refers to them (as MLX):
  Qwen3.6-35B-A3B prefill at 32K tokens needs 5 GB of activations instead of 12 GB.
- Strided element-wise and copy kernels use 32-bit offsets when they fit: a broadcast
  `where` over attention scores is 1.5× faster.
- Attention with head size 256 uses the tiled kernel for causal prefill chunks over up to
  8,192 keys: Qwen3.6-35B-A3B prefill at 32K tokens 0.89× → 0.96–0.97× mlx-lm.

### Fixed
- Attention with head size 192 or 256 over very long caches ran out of memory; it now uses
  the tiled kernel above 4 GiB of scores. Qwen3.6-35B-A3B prefills a 252K-token prompt.

## [0.2.0] - 2026-10-20

Faster decoding through fused kernels, speculative decoding on hybrid models, and MoE
prefill at mlx-lm's speed.

### Added
- `fast::add_rms_norm`: a residual addition and its RMS normalisation in one kernel.
- `fast::norm_rope` and `fast::Rotation`: per-head RMS norm, RoPE and an in-place KV cache
  write in one kernel.
- `fast::gated_delta_steps` and `KvCache::keep_steps`: speculative decoding on hybrid
  (Gated DeltaNet) models, which roll back rejected drafts.
- `MemoryStats::mapped` and `MemoryStats::wired_mapped`: memory-mapped checkpoints, which
  `active` and `peak` do not count.
- `random::next_key`, to pass the thread's key sequence into compiled functions.
- GPU kernels for depthwise `conv1d`, random bits and 4-bit products of a few rows.
- Run-to-run determinism tests on the GPU.

### Changed
- **Breaking:** `MemoryStats` has two new fields; `FastOp::GatedDelta` has a `steps` field.
- `nuvec-lm` fuses residual additions with the next norm and prepares queries and keys
  with `norm_rope`: Qwen3-0.6B decode 1.06–1.09× mlx-lm (was 1.00–1.04×), same tokens.
- Sorted `gather_qmm` groups rows only with enough rows per expert, as MLX:
  Qwen3.6-35B-A3B prefill 0.97–1.14× mlx-lm (was 0.92–0.96×).
- Speculative decoding on Qwen3-8B: 2.16× on repetitive text (was 1.98×), 1.02× on
  natural text (was 0.96×).
- Sampling with a temperature costs about 1% over greedy decoding (was 7–8% on small
  models): random bits run on the GPU and the categorical draw is compiled.

### Fixed
- Kernels compiled from embedded sources (no Metal toolchain at build time) gave slightly
  different results than the precompiled library; they now match, and the first launch
  takes about half as long.

## [0.1.0] - 2026-10-19

The first release: MLX's programming model in pure Rust, with an LLM runtime at mlx-lm's speed.

### Arrays and transforms
- Lazy arrays on unified memory with 14 dtypes, MLX type promotion, NumPy broadcasting,
  zero-copy views, indexing and joining, reductions, sorting, scans and matmul.
- Composable transforms: `grad`, `value_and_grad`, `vjp`, `jvp`, `vmap`, `custom_function`,
  `checkpoint`, also through complex numbers; `compile` with element-wise kernel fusion.
- Random numbers bit-identical to MLX's for a key (uniform, normal, Gumbel, categorical,
  integers, Bernoulli).

### GPU
- Metal backend through `objc2-metal`: asynchronous evaluation (`async_eval`, `schedule`),
  hazard-tracked command encoding, MLX's allocator rules, memory reuse while the GPU runs,
  in-place updates of buffers nothing else can see, wired memory (residency sets) and a
  per-kernel GPU profiler (`NUVEC_PROFILE`).
- MLX's kernels: GEMM (split-K, fused `addmm`), GEMV, gather GEMM, affine quantization
  (1–8 bits) with the mixture-of-experts gather kernels, attention (vector, two-pass,
  tiled), RMS and layer norm, RoPE, softmax, cross entropy, sort, scan; mlx-lm's Gated
  DeltaNet kernels; custom kernels from source (`fast::MetalKernel`).

### Neural networks and I/O
- `nuvec-nn`: modules as named parameter trees, Linear, quantized layers, embeddings,
  norms, RoPE, LoRA, activations, losses, SGD, Adam, AdamW, Lion and Muon with schedules
  and gradient clipping.
- `nuvec-io`: safetensors and npy, memory-mapped without a copy; IDX.

### LLM runtime
- `nuvec-lm`: Llama, Mistral, Qwen 2, Qwen 3, Qwen 3 MoE and Qwen 3.5 (hybrid Gated
  DeltaNet, dense or mixture-of-experts) from Hugging Face or mlx-community checkpoints, a
  byte-level BPE tokenizer, mlx-lm's samplers, a pipelined decode loop and speculative
  decoding with prompt-lookup drafts.
- Decode at 0.97–1.04× and prefill at a geometric mean of 1.04× of mlx-lm 0.32.2 across
  seven models on an Apple M4 Pro (`just bench-parity`).

[Unreleased]: https://github.com/hupe1980/nuvec/compare/v0.34.0...HEAD
[0.34.0]: https://github.com/hupe1980/nuvec/compare/v0.33.0...v0.34.0
[0.33.0]: https://github.com/hupe1980/nuvec/compare/v0.32.0...v0.33.0
[0.32.0]: https://github.com/hupe1980/nuvec/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/hupe1980/nuvec/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/hupe1980/nuvec/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/hupe1980/nuvec/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/hupe1980/nuvec/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/hupe1980/nuvec/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/hupe1980/nuvec/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/hupe1980/nuvec/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/hupe1980/nuvec/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/hupe1980/nuvec/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/hupe1980/nuvec/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/hupe1980/nuvec/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/hupe1980/nuvec/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/hupe1980/nuvec/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/hupe1980/nuvec/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/hupe1980/nuvec/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/hupe1980/nuvec/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/hupe1980/nuvec/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/hupe1980/nuvec/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/hupe1980/nuvec/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/hupe1980/nuvec/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/hupe1980/nuvec/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/hupe1980/nuvec/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/hupe1980/nuvec/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/hupe1980/nuvec/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hupe1980/nuvec/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/hupe1980/nuvec/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/hupe1980/nuvec/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hupe1980/nuvec/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/hupe1980/nuvec/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/hupe1980/nuvec/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hupe1980/nuvec/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hupe1980/nuvec/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hupe1980/nuvec/releases/tag/v0.1.0
