# nuvec for Python

Build lazy array programs with NumPy inputs, differentiate them, and run them on the CPU or Apple Metal. The Rust runtime also provides rank-aware least squares and offline language model inference.

Use CPython 3.11+ and NumPy 1.26+. Apple Silicon wheels support Metal on macOS 15+. Standard Linux wheels use the CPU.

```sh
python -m pip install "nuvec>=0.19"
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

Compile the loss and its gradient together with `step = nv.compile(nv.value_and_grad(loss))`. Call `value, gradient = step(x)` and inspect [trace reuse](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-compile-a-loss-and-its-gradients) with `step.cache_info()`.

## Check your device

Run `python -m nuvec` to see available devices. Use `python -m nuvec --check cpu --json` in CI to test a matrix product. Select a backend with [`nv.device("metal")`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-select-a-device) or `nv.device("cpu")`.

Use `nv.validate(gradient)` to check a pending graph and [`nv.guard_host_reads()`](https://hupe1980.github.io/nuvec/docs/python/#how-can-i-check-a-graph-without-running-it) to catch implicit NumPy conversions.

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

Use finite, nonnegative weights with at least one positive entry. A zero weight excludes a row from the objective. All inputs must remain finite. Use `require_full_rank=True` to reject a deficient fit.

## Select values

`x[x > 0]` returns every match. Inside compiled code, `nv.masked_select(x, x > 0, size=8)` returns a fixed length and pads missing entries with zero.

[Chronos-2 forecasting](https://hupe1980.github.io/nuvec/docs/forecasting/) · [NumPy, indexing and local models](https://hupe1980.github.io/nuvec/docs/python/) · [Source and issues](https://github.com/hupe1980/nuvec)
