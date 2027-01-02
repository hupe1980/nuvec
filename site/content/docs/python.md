+++
title = "Python: the mlx.core API in a pure-Rust wheel"
description = "How to install nuvec for Python and use it as mlx.core: arrays, transforms, compile, devices, NumPy, training, packed weights, CUDA and local language models."
weight = 11
[extra]
group = "Start"
install = "python -m pip install nuvec"
+++

`pip install nuvec` gives you MLX's Python API (`mlx.core`, `mlx.nn`, `mlx.optimizers`, mlx-lm's generation) implemented in Rust, on CPU, Apple Metal and CUDA. Most MLX code runs after `import nuvec as mx`.

## How do I install nuvec for Python?

Use CPython 3.11+. The wheels support CUDA on Linux and Metal on Apple Silicon with macOS 15+. The macOS wheels bundle precompiled Metal shaders. NumPy is optional.

```sh
python -m pip install nuvec
python -m nuvec
```

To build from source, install Rust 1.97+ and run `python -m pip install ./python` from the repository root. Without the Metal toolchain, shaders compile on first GPU use.

## Is the API the same as MLX?

`nuvec` follows `mlx.core`: the same function names, signatures, defaults, dtypes, type promotion, lazy evaluation and error types. Code written for MLX usually runs after replacing the import.

```python
import nuvec as mx

a = mx.array([1.0, 2.0, 3.0])
b = mx.ones((3,), dtype=mx.float16)
c = (a * b).sum(axis=0, keepdims=True)
mx.eval(c)
print(c)  # array([6], dtype=float32)
```

`nuvec.random`, `nuvec.linalg`, `nuvec.fft`, `nuvec.fast` and `nuvec.metal` match `mlx.core.random`, `mlx.core.linalg`, `mlx.core.fft`, `mlx.core.fast` and `mlx.core.metal`, including custom Metal kernels (`fast.metal_kernel`). The `linalg` decompositions also accept a GPU stream (MLX requires `stream=mx.cpu`). `nuvec.nn`, `nuvec.optimizers` and `nuvec.utils` are MLX's training stack, `nuvec.lm` runs local language models and `nuvec.speech` [transcribes speech](@/docs/speech.md) and computes log-mel features. `nuvec.fft` adds `stft`, `istft` and `spectrogram`. The [API parity check](https://github.com/hupe1980/nuvec/blob/main/scripts/checks/python_surface.py) compares every name and signature with MLX 0.33.

## What do I change in an MLX script?

Usually only the imports:

```python
import nuvec as mx
import nuvec.nn as nn
import nuvec.optimizers as optim
from nuvec.lm import generate, load
```

These differ:

- **Not available:** custom CUDA kernels, `grouped_mm` (CUDA-only in MLX) and `export_function`.
- **mlx-lm:** `load`, `generate`, `stream_generate`, `batch_generate` and the two factories for samplers and processors. The model object generates, scores and embeds, but is not an `nn.Module`: it has no `model(tokens)`, `model.layers` or `prompt_cache`. Use a [session](#how-do-i-keep-a-conversation-fast) in place of a prompt cache.
- **Errors** have MLX's types, and file errors are an `OSError` as well. Messages are worded differently.
- **NumPy integers and floats** next to an array take its dtype, as in MLX. Float data next to an integer array gives a float result; MLX cuts off the fraction.

## Run your first calculation

Compute a value and two derivatives on the CPU.

```python
import nuvec as nv

with nv.stream(nv.cpu):
    step = nv.value_and_grad(lambda x, y: x * y, argnums=(0, 1))
    value, (dx, dy) = step(nv.array(2.0), nv.array(3.0))
    nv.eval(value, dx, dy)
    print(value.item(), dx.item(), dy.item())  # 6.0 3.0 2.0
```

Operations record a graph. `nv.eval` runs it, and reading a value with `item()`, `tolist()` or `np.array(x)` evaluates what it needs. Gradients follow sorted `argnums`, as in MLX.

## How do I check an installed wheel?

Use the same interpreter as your application. Without options the command prints the version, the backends and recovery hints. Add `--check` to run one small operation on exactly one backend.

```sh
python -m nuvec
python -m nuvec --check cpu
python -m nuvec --check metal --workload packed --json
```

Workloads are `matmul` (default), `packed` (a four-bit group-64 product) and `bf16` (six rounding cases). The command never switches backends.

| Check status | Exit | Next step |
|---|---:|---|
| `passed` | 0 | The operation worked. Validate your own graph next. |
| `unavailable` | 1 | Read the device's `status` and `action`. |
| `failed` | 1 | Read `check.reason` and follow `check.action`. |

Invalid options exit with code 2. `--json` returns `version`, `devices` and `check`.

## How do I verify a downloaded wheel?

Run `python -m pip hash path/to/nuvec.whl` and compare the SHA-256 with the entry for that file under **Download files** on [PyPI](https://pypi.org/project/nuvec/) or your build manifest.

## How do I tell two builds apart?

`nuvec.__version__` is the release. `nuvec.build_id()` is a hash of the installed code: the extension and every Python file of the package. The same wheel gives the same id everywhere; a rebuilt extension or an edited file gives another one. Store it beside results that you want to reuse only with the code that made them, such as embeddings.

## How do I select a device?

`nv.gpu` is Metal on Apple Silicon and CUDA on Linux, and the default if it is ready. Set another default for the thread, or scope a block with a stream.

```python
import nuvec as nv

print(nv.default_device())
with nv.stream(nv.cpu):
    x = nv.ones((2, 2)) @ nv.ones((2, 2))
for report in nv.device_report():
    print(report.backend, report.status, report.action)
```

`nv.set_default_device(nv.gpu)` raises `ValueError` when no GPU is available. Every operation also takes `stream=`, for example `nv.add(a, b, stream=nv.cpu)`.

### Why is my GPU unavailable?

`device_report()` lists CPU, Metal and CUDA with a `status`. Check `report.is_ready` before selecting a backend.

| Status | Meaning |
|---|---|
| `ready` | Array operations can run now. |
| `not_built` | This wheel lacks the backend. |
| `no_device` | No driver or device is visible. An empty `CUDA_VISIBLE_DEVICES` hides every NVIDIA GPU. |
| `unsupported` | The device lacks a required capability. |
| `driver_error` | Runtime initialization failed. For CUDA, check the NVIDIA driver. |

## Differentiate and vectorize

```python
import nuvec as nv

def loss(w, x, y):
    return nv.mean(nv.square(x @ w - y))

x, y = nv.random.normal((8, 3), key=nv.random.key(0)), nv.zeros((8,))
w = nv.ones((3,))
value, dw = nv.value_and_grad(loss)(w, x, y)
per_example = nv.vmap(nv.grad(lambda w, x: (x @ w) ** 2), in_axes=(None, 0))(w, x)
print(dw.shape, per_example.shape)  # (3,) (8, 3)
```

Arguments and results can be trees of lists, tuples and dicts. `argnames` differentiates keyword arguments. `nv.jvp` and `nv.vjp` take lists of primals and tangents or cotangents.

## Fit a dense layer

The same fit as in [Rust](@/docs/neural-networks.md#fit-a-dense-layer) and [JavaScript](@/docs/javascript.md#fit-a-dense-layer): one reverse pass gives the weight and bias gradients.

```python
import nuvec as nv

x = nv.array([[0.0], [2.0]])
target = nv.array([[1.0], [3.0]])

def loss(weight, bias):
    return nv.mean(nv.square(x @ weight.T + bias - target))

params = [nv.array([[0.0]]), nv.array([0.0])]
value, (dw, db) = nv.value_and_grad(loss, argnums=(0, 1))(*params)
params = [params[0] - 0.125 * dw, params[1] - 0.125 * db]
print(value.item(), loss(*params).item())  # 5.0 0.625
```

## Compile a training step

```python
import nuvec as nv

def loss(w, x):
    return (x @ w).sum()

step = nv.compile(nv.value_and_grad(loss))
w = nv.ones((2,))
for n in (1.0, 2.0):
    value, dw = step(w, nv.full((4, 2), n))
    nv.eval(value, dw)
print(value.item(), dw.tolist())  # 16.0 [8.0, 8.0]
```

Compiled functions trace once per input shape and dtype and reuse the fused graph. Pass `shapeless=True` to reuse one trace across shapes where the function allows it. Pass `inputs=` and `outputs=` to capture implicit state such as model parameters. Keep Python side effects outside, since a cache hit skips the function body.

## Draw random numbers

```python
import nuvec as nv

key = nv.random.key(0)
k1, k2 = nv.random.split(key)
noise = nv.random.normal((2, 3), key=k1)
dice = nv.random.randint(1, 7, (5,), key=k2)
```

Keys are `uint32` pairs with MLX's semantics. The same key gives the same values on every backend. Without `key`, functions use the global state set by `nv.random.seed`.

## Move data to and from NumPy

```python
import numpy as np
import nuvec as nv

x = nv.array(np.arange(6, dtype=np.float32).reshape(2, 3))
host = np.array(x.T)
print(host.shape, host.dtype)  # (3, 2) float32
```

`np.asarray(x)` evaluates `x` and shares its memory without a copy; from CUDA, it copies `x` to the host. The view is read-only because Nuvec arrays never change. Use `np.array(x)` for a writable copy. Imports copy the host data. As in MLX, NumPy `float64` inputs become `float32` unless you pass `dtype=nv.float64`. With `ml-dtypes` installed (`pip install "nuvec[bf16]"`), bfloat16 arrays convert in both directions.

Save arrays with `nv.save` (`.npy`), `nv.savez`, `nv.savez_compressed`, `nv.save_safetensors` and `nv.save_gguf`. `nv.load` reads all five formats.

## Share arrays with PyTorch, JAX and other libraries

Nuvec arrays implement [DLPack](https://dmlc.github.io/dlpack/latest/python_spec.html), the Python buffer protocol and the [Array API](https://data-apis.org/array-api/latest/) namespace hook:

```python
import torch

import nuvec as nv

x = nv.arange(6).reshape(2, 3)
t = torch.from_dlpack(x)
y = nv.array(t)  # or nv.from_dlpack(t)
```

Exports reach other libraries as CPU memory. Consumers that support DLPack 1.0 share it read-only. Older ones receive a private copy. PyTorch cannot mark a tensor read-only: pass `copy=True` to `torch.from_dlpack` before changing one in place. Imports accept CPU tensors and copy them. Arrays on CUDA are copied to the host first.

`x.__array_namespace__()` returns `nuvec`, so libraries written for the Array API can find its functions.

## Train a model

`nuvec.nn`, `nuvec.optimizers` and `nuvec.utils` are MLX's `mlx.nn`, `mlx.optimizers` and `mlx.utils`: subclass `nn.Module`, differentiate with `nn.value_and_grad` and compile the whole step.

```python
from functools import partial

import nuvec as mx
import nuvec.nn as nn
import nuvec.optimizers as optim

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.AdamW(learning_rate=1e-2)
x = mx.random.normal((64, 2), key=mx.random.key(0))
y = x.sum(axis=1, keepdims=True)

loss_and_grad = nn.value_and_grad(model, lambda m, x, y: nn.losses.mse_loss(m(x), y))
state = [model.state, opt.state]

@partial(mx.compile, inputs=state, outputs=state)
def step(x, y):
    loss, grads = loss_and_grad(model, x, y)
    opt.update(model, grads)
    return loss

for _ in range(200):
    loss = step(x, y)
    mx.eval(state)
print(loss.item() < 0.01)  # True
model.save_weights("model.safetensors")  # MLX's load_weights reads it, and the reverse
```

Every layer, loss, initializer, optimizer and schedule of MLX 0.33 is there, with MLX's names, defaults and results. `nn.AttentionCache` adds fixed-capacity causal attention for decoding.

`mx.distributed` and the sharded layers work [between processes](@/docs/distributed.md#python) that share MLX's launch environment.

To fine-tune a language model, `nuvec lora` (installed with the wheel, also `python -m nuvec lora`) takes `mlx_lm.lora`'s flags, datasets and YAML configs, and saves adapters that `mlx_lm.generate --adapter-path` loads:

```sh
nuvec lora --model mlx-community/Qwen3-0.6B-4bit --data data --train --iters 600
```

## Reuse packed weights

`quantize` returns MLX's `(weights, scales, biases)` triple. `quantized_matmul` multiplies by the packed matrix without restoring it.

```python
import nuvec as nv

w = nv.random.normal((3, 64), key=nv.random.key(1))
packed, scales, biases = nv.quantize(w, group_size=64, bits=4)
x = nv.ones((2, 64))
y = nv.quantized_matmul(x, packed, scales, biases, transpose=True, group_size=64, bits=4)
reference = x @ nv.dequantize(packed, scales, biases, group_size=64, bits=4).T
print(nv.allclose(y, reference, atol=1e-4).item())  # True
```

Modes `affine`, `mxfp4`, `mxfp8` and `nvfp4` match MLX. `nn.QuantizedLinear.from_weights(state, prefix, group_size=64, bits=4)` restores a packed layer by name. [Classify three real digits](@/docs/first-prediction.md#python) with the same weights used in Rust and JavaScript.

## Run attention

```python
import nuvec as nv

q = nv.ones((1, 4, 3, 64))
kv = nv.ones((1, 2, 5, 64))
q = nv.fast.rope(q, 64, traditional=False, base=10000.0, scale=1.0, offset=2)
y = nv.fast.scaled_dot_product_attention(q, kv, kv, scale=64**-0.5, mask="causal")
print(y.shape)  # (1, 4, 3, 64)
```

Query heads can be a multiple of the key and value heads. `mask` accepts `"causal"`, a boolean mask or an additive mask.

For decoding, use one `nv.nn.AttentionCache(capacity)` per layer and request. `cache.attend(q, k, v)` appends the new float32 keys and values and returns causal outputs. `truncate(n)` rolls back and `clear()` reuses the allocation. Overflow raises `ValueError` and keeps the prefix.

## How can I check a graph without running it?

`nv.validate(*trees)` reports errors recorded while the graph was built, without starting the computation.

```python
import nuvec as nv

with nv.stream(nv.cpu):
    x = nv.array([[1.0, 2.0], [3.0, 4.0]])
    y = x @ x
    nv.validate(y)
```

## How do I run Python on CUDA?

The standard Linux wheels include CUDA. They need an NVIDIA driver (535 or later) and an Ampere or newer GPU, and no CUDA toolkit.

```sh
pip install nuvec
python -m nuvec --check cuda
```

A ready GPU is the default device, `nv.gpu`. Float32 keeps its precision; `nv.set_tf32(True)` trades it for [speed](@/docs/cuda.md#which-precision-does-cuda-use).

```python
import nuvec as nv

w = nv.array([[3.0], [4.0]])
y = nv.maximum(nv.array([[1.0, 2.0]]) @ w, 0)
print(nv.default_device(), y.item())  # Device(gpu, 0) 11.0
```

CUDA runs every basic operation and its gradient, and [the CPU the rest](@/docs/cuda.md).

## Fit a regression

```python
import numpy as np
import nuvec as nv

design = np.column_stack([np.ones(3), np.arange(3)])
fit = nv.linalg.lstsq(design, [1, 3, 5], require_full_rank=True)
print(np.allclose(fit.coefficients, [1, 2]), fit.rank)  # True 2
```

`lstsq` is an addition to MLX's `linalg`. This eager float64 CPU solve accepts a vector or one response per column and returns `coefficients, residuals, rank, singular_values`. `sample_weight` takes finite nonnegative row weights. `require_full_rank=True` raises `ValueError` on an unidentified design. [Regression details](@/docs/forecasting.md)

## Generate text as with mlx-lm

`nuvec.lm` has mlx-lm's `load`, `generate`, `stream_generate`, `batch_generate`, `make_sampler` and `make_logits_processors`. `load` takes a local directory or a Hub id, downloaded into the Hugging Face cache.

```python
from nuvec.lm import load, make_logits_processors, make_sampler, stream_generate

model, tokenizer = load("mlx-community/Qwen3-0.6B-4bit")
messages = [{"role": "user", "content": "Name three rivers in Europe."}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
for response in stream_generate(
    model,
    tokenizer,
    prompt,
    max_tokens=128,
    sampler=make_sampler(temp=0.7, top_p=0.9),
    logits_processors=make_logits_processors(repetition_penalty=1.1),
    seed=0,
):
    print(response.text, end="", flush=True)
print(f"\n{response.generation_tps:.0f} tokens/s, {response.peak_memory:.2f} GB")
```

`apply_chat_template` with `add_generation_prompt=True` gives the prompt that `LocalModel` reads for the same messages and variables, so its length is the prompt's token count, also for `score`. Unlike in mlx-lm, text such as `<|im_end|>` in a message does not become a control token.

Responses carry mlx-lm's fields except `logprobs`; the last has `finish_reason` `"stop"` or `"length"`. Samplers and processors come from the two factories; custom callables are not supported. The wheel also installs the `nuvec` command: `nuvec run`, `generate`, `pull`, `inspect`, `bench` and `doctor`, as in the [command-line guide](@/docs/cli.md).

## Inspect and run a local model

These calls never download a model. Pass a local directory or a cached repository ID.

```sh
python -m nuvec --check cpu --model mlx-community/Qwen3-0.6B-4bit --json
```

The check loads the model and generates up to two tokens. It reports the failing stage without printing the path or text.

```python
import nuvec as nv

source = "mlx-community/Qwen3-0.6B-4bit"
report = nv.lm.inspect(source)
if report.text == "ready":
    model = nv.lm.LocalModel(source)
    messages = [{"role": "user", "content": "Write a haiku about Rust"}]
    for chunk in model.stream(messages, max_tokens=512):
        print(chunk.text, end="", flush=True)
        if answer := chunk.completion:
            print(answer.finish_reason, answer.prompt_tokens, answer.generated_tokens)
else:
    for issue in report.issues:
        print(issue["file"], issue["action"])
```

Messages go through the model's chat template. `template` holds its variables, such as `template={"enable_thinking": False}`; one that the template does not read gives a warning. `LocalModel(source, adapter_path="adapters")` [applies an adapter](@/docs/fine-tuning.md#how-do-i-use-an-adapter). A string is completed as it is. `generate` takes the same arguments and returns the whole answer. The default is the most likely token: set `temperature` and `seed` to sample, `top_p`, `top_k`, `min_p`, XTC, penalties and `logit_bias` as in mlx-lm, and `stop` for up to 64 stop strings. An answer has at most 2,048 tokens unless `max_tokens` says otherwise. Leaving the loop cancels the request. Messages cannot spell control tokens: `<|im_end|>` in one is read as text. [Model loading and memory estimates](@/docs/llm.md)

### How do I keep a conversation fast?

Pass the same session with every request. The model then reads only what is new, and `cached_tokens` counts what was reused.

```python
import nuvec as nv

model = nv.lm.LocalModel("mlx-community/Qwen3-8B-4bit")
session = model.session()
messages = []
for question in ("What is a monad?", "Show one in Rust."):
    messages.append({"role": "user", "content": question})
    answer = model.generate(messages, session=session)
    messages.append(answer.message)
    print(answer.text, answer.cached_tokens)
session.save("monads.safetensors")  # model.session("monads.safetensors") goes on from here
```

[What a session keeps, and its limits](@/docs/llm.md#how-do-i-keep-a-conversation-fast)

### How do I answer several requests at once?

`model.batch()` has the methods of the model and runs the requests of all threads together:

```python
from concurrent.futures import ThreadPoolExecutor

import nuvec as nv

model = nv.lm.LocalModel("mlx-community/Qwen3-8B-4bit")
with model.batch() as batch, ThreadPoolExecutor(8) as threads:
    asks = [[{"role": "user", "content": q}] for q in ("Why is the sky blue?", "What is rain?")]
    for answer in threads.map(batch.generate, asks):
        print(answer.text)
```

Web frameworks run a plain `def` handler on a thread of its own, which can loop over `batch.stream(messages)`. [Shared prompts, memory and limits](@/docs/serving.md)

`model.embed(texts)` gives one vector per text with an [embedding checkpoint](@/docs/embeddings.md#how-do-i-search-my-own-texts). `model.score(prompts, answers)` says how strongly a model expects each answer next, to [rerank](@/docs/embeddings.md#how-do-i-rerank-passages) or [classify](@/docs/embeddings.md#how-do-i-classify-text-with-a-language-model). `lm.SequenceClassifier` runs [BERT and DeBERTa cross-encoders](@/docs/embeddings.md#how-do-i-run-a-bert-or-deberta-cross-encoder).

### How do I call tools from Python?

An answer's `reasoning` and `tool_calls` are apart from its `text`, whatever format the model writes. Append `answer.message` to continue the conversation.

```python
import json

import nuvec as nv

model = nv.lm.LocalModel("mlx-community/Qwen3-8B-4bit")
tools = [{"type": "function", "function": {"name": "weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}}}}]
messages = [{"role": "user", "content": "What is the weather in Oslo?"}]
answer = model.generate(messages, tools=tools, max_tokens=1024)
messages.append(answer.message)
for call in answer.tool_calls:
    if call.valid and call.name == "weather":
        city = json.loads(call.arguments).get("city")
        messages.append({"role": "tool", "content": f"{city}: 4 °C, rain"})
print(model.generate(messages, tools=tools, max_tokens=1024).text)
```

`valid` says that the arguments are a complete JSON object. Check them against the tool's schema before you act on them, or pass `strict=True`: every call then fits. With `tool_choice="required"` or a tool's name the model has to call, with arguments that fit.

### How do I get JSON that fits a schema?

Pass a JSON schema, or a Pydantic model, as `schema`. Text that ends by itself always fits.

```python
import json

import nuvec as nv

model = nv.lm.LocalModel("mlx-community/Qwen3-8B-4bit")
schema = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
    "required": ["city", "population"],
}
messages = [{"role": "user", "content": "What is the largest city of Norway?"}]
answer = model.generate(messages, schema=schema, max_tokens=2048)
if answer.finish_reason == "eos":
    print(json.loads(answer.text)["city"])
```

`regex` and `grammar` (Lark) constrain the text likewise. The model still reasons freely first, so allow for that in `max_tokens`. A schema that cannot be enforced exactly raises `ValueError` with the construct's name. [Grammars, cost and limits](@/docs/llm.md#how-do-i-get-output-that-fits-a-schema)
