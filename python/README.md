# nuvec for Python

Build lazy array programs with NumPy inputs, differentiate them, and run them on the CPU or Apple Metal. The Rust runtime also provides rank-aware least squares and offline language model inference.

Use CPython 3.11+ and NumPy 1.26+. Apple Silicon wheels support Metal on macOS 15+. Standard Linux wheels use the CPU. [Verify a downloaded wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-verify-a-downloaded-wheel) before installing it manually.

```sh
python -m pip install "nuvec>=0.21"
```

Run `python -m nuvec` to see which device is selected. [Check a packed product and evaluate two gradients](https://hupe1980.github.io/nuvec/docs/python/#run-your-first-calculation) offline.

For [bfloat16 arrays](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-use-bfloat16-in-python), run `python -m pip install "nuvec[bf16]>=0.21"`. The extra provides NumPy interoperability through `ml-dtypes`.

For experimental NVIDIA support, [build a private `+cu13` wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda). Default projections require x86_64 Linux, glibc 2.28+ and the NVIDIA driver. [Switch variants by wheel path](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-switch-between-cpu-and-cuda-wheels) and keep using `import nuvec`.

## Compute a gradient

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

### Wait for a complete step

Keep the result together until you need the individual values.

```python
import nuvec as nv

step = nv.compile(nv.value_and_grad(lambda x, w: (x * w).sum(), argnums=(0, 1)))
x = nv.ones((4,))
result = step(x, x + 1)
nv.validate(result)
nv.eval(result)
loss, (dx, dw) = result
assert loss.item() == 8
```

For timing, start before the step and stop after evaluation. Measure host reads separately. [Compare eager and compiled runs](https://hupe1980.github.io/nuvec/docs/benchmarks/#when-does-compiling-a-gradient-help) over the number of steps you actually run.

## Check your device

Run `python -m nuvec` to see available devices. Use `python -m nuvec --check cpu --json` in CI to test a matrix product. Select a backend with [`nv.device("metal")`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-select-a-device) or `nv.device("cpu")`.

Run `python -m nuvec --check cpu --workload packed --json` to check four-bit packing order and group parameters offline. Substitute `metal` or `cuda` to test that device. The default check only covers dense multiplication.

Use `nv.validate(gradient)` to check a pending graph and [`nv.guard_host_reads()`](https://hupe1980.github.io/nuvec/docs/python/#how-can-i-check-a-graph-without-running-it) to catch implicit NumPy conversions.

## Reuse packed weights

[Join compatible projections](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-combine-packed-projections) once with `nv.Quantized.concat_rows([q, k, v])`.

[Compare batch sizes](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-does-batch-size-affect-packed-projections) for a projection alone or with residual addition and ReLU.

Pack a matrix once on CPU or Metal. A `Quantized` object keeps the group size and bit count with the codes, scales and biases. The default product transposes the weights.

```python
import numpy as np
import nuvec as nv

x = nv.ones((2, 64))
w = nv.array(np.linspace(-1, 1, 192, dtype=np.float32).reshape(3, 64))
packed = nv.quantize(w, group_size=64, bits=4)
assert packed.nbytes == 120  # 96 bytes of codes plus 24 for scales and biases
nv.validate(packed)  # Check component graphs without running them
nv.eval(packed)
y = nv.quantized_matmul(x, packed)
nv.validate(y)
assert y.shape == (2, 3)
reference = x @ nv.dequantize(packed).T
np.testing.assert_allclose(y.numpy(), reference.numpy(), atol=1e-4)
```

Pass `packed` directly to `nv.validate` or `nv.eval`, including alongside other results. Use `packed.arrays` to access the three components individually. For imported weights, validate a projection to check packing geometry.

Quantization is lossy. Compare against the original floating weights separately to measure the effect on your application. Reading `packed.nbytes` leaves pending work untouched. It counts the logical bytes of each component, including aliases. Temporary buffers and allocator overhead are separate.

On little-endian CPUs, a contiguous float32 vector or single row with contiguous two-dimensional group-64 four-bit affine weights uses the default transposed product directly. A token shaped `[1, 1, K]` keeps both leading axes and returns `[1, 1, N]` without a dense weight copy. For larger batches like the example above, the CPU restores the matrix each call. If it fits, compare against restoring once and reusing `x @ dense.T`.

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
