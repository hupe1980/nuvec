# nuvec for Python

Build lazy array programs with NumPy inputs, differentiate them, and run them on the CPU or Apple Metal. The Rust runtime also provides rank-aware least squares and offline language model inference.

Install on CPython 3.11+ with NumPy 1.26+. Apple Silicon wheels support Metal on macOS 15+. Linux wheels use the CPU.

```sh
python -m pip install "nuvec>=0.18"
```

```python
import nuvec as nv


def loss(x):
    return (x * x).sum()


x = nv.array([1.0, 2.0, 3.0])
value, gradient = nv.value_and_grad(loss)(x)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]
```

`nv.vmap(nv.grad(loss))(batch)` computes one gradient per example. Use `@nv.compile` on pure functions to cache the traced graph. Use `x.numpy()` for an independent NumPy result.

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
