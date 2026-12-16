# nuvec for Python

Build lazy array programs with NumPy inputs, differentiate them, and run them on the CPU or Apple Metal. The Rust runtime also provides rank-aware least squares and offline language model inference.

Use CPython 3.11+ and NumPy 1.26+. Apple Silicon wheels support Metal on macOS 15+. Standard Linux wheels use the CPU.

```sh
python -m pip install "nuvec>=0.18"
```

For experimental NVIDIA support, [build a private `+cu13` wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda). Default projections require x86_64 Linux, glibc 2.28+ and the NVIDIA driver. [Switch variants by wheel path](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-switch-between-cpu-and-cuda-wheels) and keep using `import nuvec`.

```python
import nuvec as nv


def loss(x):
    return (x * x).sum()


x = nv.array([1.0, 2.0, 3.0])
value, gradient = nv.value_and_grad(loss)(x)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]
```

In source builds, `nv.validate(y)` checks recorded errors and CUDA constraints without starting work. Call `y.numpy()` once to share an independent snapshot across CPU operations. Use `with nv.guard_host_reads():` to catch implicit NumPy conversion and truth tests. [Examples](https://hupe1980.github.io/nuvec/docs/python/#how-can-i-check-a-graph-without-running-it)

For source builds, run [`python -m nuvec`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-check-an-installed-wheel) to see available devices and recovery hints. Use `python -m nuvec --check cuda --json` in CI to require a working CUDA matrix product. In Python, inspect `nv.device_report()` and [select a device](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-select-a-device) with `with nv.device("metal"):` or `with nv.device("cpu"):`.

`nv.vmap(nv.grad(loss))(batch)` computes one gradient per example. Source builds can [compile the loss and gradients together](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-compile-a-loss-and-its-gradients). Use `step = nv.compile(nv.value_and_grad(loss))`, then `value, gradient = step(x)`. Inspect `step.cache_info()` before changing the default capacity of 64 signatures.

## Check Chronos-2 forecasts

From a checkout, use an environment with the source wheel, NumPy and safetensors installed. Choose `cpu`, `metal` or `cuda` according to the build.

```sh
uv run scripts/chronos2.py --wheel-python .venv/bin/python --devices cpu --output .qualification/wheel-forecast
```

The [forecast comparison](https://hupe1980.github.io/nuvec/docs/forecasting/#how-do-i-check-a-python-wheel) runs a fixed two-target example and checks 21 raw quantiles, including 0.05 and 0.95. [Use your own observations and weather](https://hupe1980.github.io/nuvec/docs/forecasting/#how-do-i-forecast-my-own-delivery-window) to get 96 delivery intervals in the requested quantile order.

For repeated inputs, [compile a CUDA projection](https://hupe1980.github.io/nuvec/docs/python/#can-i-reuse-a-compiled-cuda-projection) and return its matrix and row totals together. The private wheel check runs the full CUDA test module on a visible GPU.

## Measure CUDA performance

Start with the [full forecast](https://hupe1980.github.io/nuvec/docs/benchmarks/#where-does-a-cuda-forecast-spend-time) to identify expensive operations. Keep the original batch size when timing individual products. The [Chronos-2 embedding benchmark](https://hupe1980.github.io/nuvec/docs/benchmarks/#chronos-2-input-embedding) measures a 208-row projection without padding. Add [`--block`](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-do-i-check-group-isolation) to measure the first encoder block and test group isolation.

In a CUDA source build, [`nv.cuda_stats()`](https://hupe1980.github.io/nuvec/docs/gpu/#how-much-cuda-memory-is-my-graph-using) reports live and cached bytes, peak allocation and kernel launches inside `nv.device("cuda")`.

For [bidirectional attention](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-bidirectional-attention), pass arrays in batch, head, sequence, feature order to `nv.scaled_dot_product_attention(q, k, v)`. Set `scale=1.0` for unscaled scores.

In source builds, [`nv.rms_norm(x, weight)`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-normalize-token-embeddings) normalizes each token across its final axis. Omit the weight for unit scaling.

Use `nv.relu(x)` for the positive part of each value or `nv.silu(x)` for the sigmoid linear unit. For [SwiGLU](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-use-swiglu), pass the gate first. A feed-forward block is `nv.swiglu(x @ gate, x @ up) @ down`.

## Fit a regression

```python
import numpy as np
import nuvec as nv

design = np.column_stack([np.ones(3), np.arange(3)])
fit = nv.linalg.lstsq(design, [1, 3, 5], require_full_rank=True)
np.testing.assert_allclose(fit.coefficients, [1, 2])
assert fit.rank == 2
```

## Weight observations

```python
import nuvec as nv

fit = nv.linalg.lstsq([[1], [1], [1]], [1, 3, 99], sample_weight=[1, 3, 0])
assert abs(fit.coefficients.item() - 2.5) < 1e-12
assert abs(fit.residuals.item() - 3.0) < 1e-12
```

Pass a finite nonnegative vector of shape `(m,)` with at least one positive entry. The solver minimizes the sum of weight times squared error for each response. It scales rows by the square root of the weight while copying inputs into the solver. Singular values and rank refer to that scaled design. Zero weights can make the design rank deficient. All rows must remain finite and count toward the default cutoff. Use `require_full_rank=True` to reject a deficient fit.

## Select values

`x[x > 0]` returns every match. Inside compiled code, `nv.masked_select(x, x > 0, size=8)` returns a fixed length and pads missing entries with zero.

[NumPy, indexing and local models](https://hupe1980.github.io/nuvec/docs/python/) · [Source and issues](https://github.com/hupe1980/nuvec)
