# nuvec for Python

The `mlx.core` Python API implemented in pure Rust: lazy arrays, automatic differentiation, compilation, random keys and local inference on CPU, Apple Metal and CUDA.

Requires CPython 3.11+. Apple Silicon wheels include precompiled Metal shaders for macOS 15+. Standard Linux wheels use the CPU. NumPy is optional. [Verify a downloaded wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-verify-a-downloaded-wheel) before installing it manually.

```sh
python -m pip install nuvec
python -m nuvec --check cpu
```

For NVIDIA, [build a CUDA wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda). Install `nuvec[bf16]` to exchange bfloat16 arrays with NumPy.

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

`nuvec.random` and `nuvec.fast` match `mlx.core.random` and `mlx.core.fast`. Not available: distributed communication, custom CUDA kernels, `grouped_mm` (CUDA-only in MLX), DLPack and graph export.

## Choose a device

```python
import nuvec as nv

print(nv.default_device())  # Device(gpu, 0) on Apple Silicon
with nv.stream(nv.cpu):
    z = nv.ones((2, 2)) @ nv.ones((2, 2))
for report in nv.device_report():
    print(report.backend, report.status, report.action)
```

`nv.gpu` is Metal on Apple Silicon and CUDA in the CUDA wheel. `python -m nuvec` prints the same report, and `--check cpu|metal|cuda` runs one small operation on exactly that backend.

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

model = nv.lm.LocalModel("mlx-community/Qwen3-0.6B-4bit")
print(model.generate("The capital of France is", max_tokens=16).text)
```

Loading never downloads. Pass a local directory or a cached repository ID.

[Python guide](https://hupe1980.github.io/nuvec/docs/python/) · [Chronos-2 forecasting](https://hupe1980.github.io/nuvec/docs/forecasting/) · [Source and issues](https://github.com/hupe1980/nuvec)
