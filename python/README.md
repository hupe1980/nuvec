# nuvec for Python

The `mlx.core` Python API implemented in pure Rust: lazy arrays, automatic differentiation, compilation, language models and speech recognition on CPU, Apple Metal and CUDA.

Requires CPython 3.11+. Apple Silicon wheels include precompiled Metal shaders for macOS 15+. NumPy is optional. [Verify a downloaded wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-verify-a-downloaded-wheel) before installing it manually.

```sh
python -m pip install nuvec
python -m nuvec --check cpu
```

The Linux wheels include [CUDA](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda) and need only the NVIDIA driver. Install `nuvec[bf16]` to exchange bfloat16 arrays with NumPy.

## Use it like MLX

Names, signatures, defaults, dtypes, type promotion and errors follow MLX 0.33. Code written for `mlx.core` usually runs after replacing the import.

```python
import nuvec as mx


def loss(w, x, y):
    return mx.mean(mx.square(x @ w - y))


x = mx.random.normal((8, 3), key=mx.random.key(0))
y = mx.zeros((8,))
w = mx.ones((3,))
step = mx.compile(mx.value_and_grad(loss))
value, dw = step(w, x, y)
mx.eval(value, dw)
print(dw.shape)  # (3,)
```

`nuvec.random` and `nuvec.fast` match `mlx.core.random` and `mlx.core.fast`. Not available: distributed communication, custom CUDA kernels, `grouped_mm` (CUDA-only in MLX) and graph export.

## Choose a device

```python
import nuvec as nv

print(nv.default_device())  # Device(gpu, 0) with Metal or CUDA
with nv.stream(nv.cpu):
    z = nv.ones((2, 2)) @ nv.ones((2, 2))
for report in nv.device_report():
    print(report.backend, report.status, report.action)
```

`nv.gpu` is Metal on Apple Silicon and CUDA on Linux. `python -m nuvec` prints the same report, and `--check cpu|metal|cuda` runs one small operation on exactly that backend.

## Layers and packed weights

```python
import nuvec as nv

w = nv.random.normal((3, 64), key=nv.random.key(1))
packed, scales, biases = nv.quantize(w, group_size=64, bits=4)
layer = nv.nn.QuantizedLinear(64, 3, bias=False, group_size=64, bits=4)
layer.update({"weight": packed, "scales": scales, "biases": biases})
print(layer(nv.ones((2, 64))).shape)  # (2, 3)
```

`nuvec.nn`, `nuvec.optimizers` and `nuvec.utils` are MLX's `mlx.nn`, `mlx.optimizers` and `mlx.utils` (layers, losses, initializers, optimizers, schedules and tree functions); `nn.AttentionCache` adds fixed-capacity causal attention for decoding.

## Fit a regression

```python
import numpy as np
import nuvec as nv

design = np.column_stack([np.ones(3), np.arange(3)])
fit = nv.linalg.lstsq(design, [1, 3, 5], require_full_rank=True)
print(np.allclose(fit.coefficients, [1, 2]), fit.rank)  # True 2
```

## Run a local language model

```python
import nuvec as nv

model, _ = nv.lm.load("mlx-community/Qwen3-0.6B-4bit")
messages = [{"role": "user", "content": "Write a haiku about Rust"}]
print(model.generate(messages, enable_thinking=False).text)
```

`stream` yields the answer as it is generated. Reasoning and [tool calls](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-call-tools-from-python) arrive apart from the text, and a string is completed as it is. `session=model.session()` makes the model read only what is new in a [longer conversation](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-keep-a-conversation-fast), and `schema=` gives [JSON that fits a schema](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-get-json-that-fits-a-schema).

`load` downloads a model once into the Hugging Face cache. `LocalModel(source)` opens a directory or a cached model and never uses the network. mlx-lm's `generate`, `stream_generate` and `batch_generate` are in `nuvec.lm` too.

`model.batch()` answers the [requests of many threads](https://hupe1980.github.io/nuvec/docs/serving/) together, with the model's methods. `model.embed(texts)` gives one vector per text for [search](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-search-my-own-texts), and `model.score(prompts, answers)` [reranks](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-rerank-passages) or [classifies](https://hupe1980.github.io/nuvec/docs/llm/#how-do-i-classify-text-with-a-language-model) without generating.

[Python guide](https://hupe1980.github.io/nuvec/docs/python/) · [Chronos-2 forecasting](https://hupe1980.github.io/nuvec/docs/forecasting/) · [Source and issues](https://github.com/hupe1980/nuvec)
