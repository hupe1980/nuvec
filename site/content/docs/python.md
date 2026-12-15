+++
title = "Python API and NumPy interoperability"
description = "Use lazy arrays, automatic differentiation, least squares and offline language models from Python."
weight = 11
[extra]
group = "Start"
+++

## How do I install nuvec for Python?

Use CPython 3.11+ and NumPy 1.26+. The Python package runs on the CPU on Linux and supports Metal on Apple Silicon with macOS 15+.

```sh
python -m pip install "nuvec>=0.18"
python -c 'import nuvec as nv; print(nv.__version__, nv.current_device())'
```

To build from source, install Rust 1.99+ and run `python -m pip install ./python` from the repository root. Without the Metal toolchain, shaders compile on first GPU use.

## Differentiate a function

```python
import nuvec as nv

def loss(x):
    return (x * x).sum()

x = nv.array([1.0, 2.0, 3.0])
value, gradient = nv.value_and_grad(loss)(x)
nv.eval(value, gradient)
assert value.item() == 14
assert gradient.tolist() == [2.0, 4.0, 6.0]

batch = nv.stack([x, x + 1])
per_example = nv.vmap(nv.grad(loss))(batch)
assert per_example.shape == (2, 3)
```

Python numbers in lists default to float32 or int32 when possible. Choose `dtype=nv.float64` for double precision. Arrays support broadcasting, arithmetic, `@`, comparisons, slicing, `None`, ellipsis, `.T`, `.transpose()`, `.reshape()` and reductions with negative axes and `keepdims`. Use `nv.where` for conditional values.

Functions passed to transforms take positional arrays and return one array. Use `argnums=(0, 1)` to differentiate two inputs, `in_axes=(0, None)` to share the second input across a batch, and `nv.jvp` or `nv.vjp` for directional derivatives. Use nuvec operations inside a transform. Converting a live tracer to NumPy raises an error.

```python
import nuvec as nv

@nv.compile
def predict(x, weights):
    return nv.sigmoid(x @ weights)

with nv.device("cpu"):
    data = nv.ones((3, 2))
    weights = nv.zeros((2, 1))
    assert predict(data, weights).tolist() == [[0.5], [0.5], [0.5]]
```

Compile pure functions. The runtime can reuse a traced graph for the same input signature and stream, so Python side effects may execute only once. Pass changing values as arguments. The default device is the GPU when Metal is available. The device context affects new operations on the current thread and restores the previous selection on exit.

## Move data across the NumPy boundary

```python
import numpy as np
import nuvec as nv

source = np.arange(12, dtype=np.float32).reshape(3, 4)
x = nv.asarray(source[:, ::-1])
source.fill(0)
assert x[0].tolist() == [3, 2, 1, 0]
result = np.asarray(x.mean(axis=1))
np.testing.assert_allclose(result, [1.5, 5.5, 9.5])
```

Imports snapshot host data. A noncontiguous, unaligned or non-native-endian source can require an extra packing step. Avoid mutating an input concurrently with import. Reuse an existing array with `nv.asarray(x)`. Supported NumPy types are bool, signed and unsigned 8/16/32/64-bit integers, float16/32/64 and complex64.

Printing an array shows shape, dtype, device and evaluation state without reading its values. Use `.eval()` to finish work, `.item()` for a single element and `.numpy()` for a writable independent snapshot. Export transfers ownership of a Rust readback vector to NumPy. Requests for a no-copy NumPy view fail explicitly.

## Fit one or more responses

```python
import numpy as np
import nuvec as nv

a = np.column_stack([np.ones(3), np.arange(3)])
fit = nv.linalg.lstsq(a, [1, 3, 5], require_full_rank=True)
assert fit.is_full_rank and fit.rank == 2
np.testing.assert_allclose(fit.coefficients, [1, 2])
```

This eager CPU solve uses real float64 inputs. Pass a vector or a matrix with one response per column. Unpack the result as `coefficients, residuals, rank, singular_values`. Each response has a residual sum of squares even when the design is rank deficient. The default fit has minimum norm in the retained subspace. Set `require_full_rank=True` to raise `ValueError` on an unidentified design. The cutoff is `rcond * largest_singular_value`, with default `rcond = max(a.shape) * float64_epsilon`. [Regression details](@/docs/forecasting.md)

### Weight observations

```python
import nuvec as nv

fit = nv.linalg.lstsq([[1], [1], [1]], [1, 3, 99], sample_weight=[1, 3, 0])
assert abs(fit.coefficients.item() - 2.5) < 1e-12
assert abs(fit.residuals.item() - 3.0) < 1e-12
```

Pass a finite nonnegative vector of shape `(m,)` with at least one positive entry. The solver minimizes the sum of weight times squared error for each response. It scales rows by the square root of the weight while copying inputs into the solver. Singular values and rank refer to that scaled design. Zero weights can make the design rank deficient. All rows must remain finite and count toward the default cutoff. Use `require_full_rank=True` to reject a deficient fit.

## Select every match

```python
import nuvec as nv

x = nv.array([[2, 0, 3], [0, 4, 0]])
mask = x > 0
assert x[mask].tolist() == [2, 3, 4]
assert mask.argwhere().tolist() == [[0, 0], [0, 2], [1, 1]]
rows, cols = nv.nonzero(mask)
assert rows.tolist() == [0, 0, 1]
assert cols.tolist() == [0, 2, 1]
```

Omit `size` for exactly as many entries as there are matches. This evaluates the mask to learn the result shape. On Metal, only the match count is read back for that step. On CPU, Rust collects positions directly. For a mask computed from a traced input, pass `size=` to keep the result shape fixed.

A single device mask in brackets must match the leading dimensions of the input. For example, a mask of length three selects rows of a three-row matrix. A mask matching the whole matrix selects individual elements in row-major order. Use host indices for combinations of masks, integer arrays and slices.

`nv.flatnonzero(x)` returns a vector of flattened positions. `nv.nonzero(x)` returns one vector per axis, and `nv.argwhere(x)` returns a matrix with one row per match. A scalar has no coordinate axes, so use `flatnonzero` or `argwhere` for scalar inputs. Pass `size=k` for a fixed number of positions or coordinate rows padded with -1. Use `x[mask]` directly when you need the values.

## Select a fixed number of values

```python
import nuvec as nv

x = nv.array([2., -3., 4., 5.])
mask = x > 0
values = nv.masked_select(x, mask, size=4, fill_value=-9)
indices = nv.flatnonzero(mask, size=4)
count = nv.count_nonzero(mask)
nv.eval(values, indices, count)
assert values.tolist() == [2., 4., 5., -9.]
assert indices.tolist() == [0, 2, 3, -1]
assert count.item() == 3
```

The output length is fixed, so a compiled function can use a different mask on every call. The first `size` matches are kept in row-major order. Missing values default to zero and missing positions to -1. Use the count to detect truncation or padding.

Choose `nv.where(mask, x, 0)` to keep the original shape. Choose `x.masked_select(mask, size=k)` to pack the matches into a vector. The boolean mask broadcasts to the shape of `x`. To count the same matches when the mask is smaller, use `nv.count_nonzero(nv.broadcast_to(mask, x.shape))`. The output keeps the dtype of `x`. Gradients flow through retained values only.

`nv.flatnonzero` accepts numeric arrays and returns int32 positions. Input length must fit int32 and `size` must be between 0 and 2,147,483,646. Padding positions are sentinels. Do not pass -1 directly to host indexing, where it selects the last element.

For one selection per row, use `nv.vmap(lambda row: row.masked_select(row > 0, size=4))(batch)`. The result shape is `(batch.shape[0], 4)`.

To measure the predicate, selection and readback together, run `python python/benchmarks/masked_select.py cpu` or replace `cpu` with `gpu` on Metal. The default keeps up to 4,096 matches. Compare `--mode exact` and `--mode host` for all matches. The latter transfers the whole mask to NumPy. Large masks on Metal use parallel block scans. To test a partial block or a sparse selection, add `--length 1048589 --threshold 3.5`. The fixed mode pads if fewer than 4,096 entries match. Each process checks the selected values against NumPy, discards two warm-ups and reports the median of ten calls and peak process memory.

## Pick pairs or a rectangular batch

```python
import numpy as np
import nuvec as nv

x = nv.arange(12).reshape(3, 4)
rows, cols = [2, 0], [1, 3]
assert x[rows, cols].tolist() == [9, 3]
assert x[np.ix_(rows, cols)].tolist() == [[9, 11], [1, 3]]
assert x[[True, False, True], -1].tolist() == [3, 11]
```

Bracket indexing snapshots host indices. Use `nv.where(x > 5, x, 0)` to mask values on the device while keeping the shape.

A boolean mask spans as many axes as it has dimensions. Several integer arrays broadcast together. Adjacent indices replace the selected axes with the broadcast shape. If a slice, ellipsis or new axis separates them, the broadcast dimensions move to the front. Repeated positions accumulate gradients.

Compiled functions capture host masks and coordinates at trace time. For indices that change between calls, pass a nuvec integer array to `take` with `mode="clip"`.

## Select rows and rank scores

```python
import nuvec as nv

scores = nv.array([[3., 1., 3.], [2., 4., 1.]])
assert scores[:, [-1, 0]].tolist() == [[3., 3.], [1., 2.]]
order = scores.argsort()
ranked = scores.take_along_axis(order, mode="clip")
assert ranked.tolist() == [[1., 3., 3.], [1., 2., 4.]]
```

Combine host index arrays with slices, `None` and ellipsis. Use `x.take(indices, axis=0)` to select whole rows. Omitting `axis` flattens the input. `x.take_along_axis(indices)` selects positions independently along the last axis. Its indices have the same rank as the input and can broadcast along the other axes.

The default mode checks host indices before building the gather. Negative positions count from the end. Invalid positions raise `IndexError`. For lazy indices, pass `mode="clip"` to a nuvec method or function. Negative positions then select the first element and oversized positions select the last. For strict validation of a device array, explicitly pass `indices.numpy()` outside transforms.

Both `sort` and `argsort` return new arrays. They sort ascending and place NaNs last. Equal values retain their original order. `argsort` returns uint32 positions. Pass `axis=None` to sort a flattened input.

## Reshape a batch without reading it back

```python
import numpy as np
import nuvec as nv

x = nv.arange(6.0) + 1
batch = np.reshape(x, (2, 3))
pair = np.stack([batch, batch + 1], axis=-1)
assert pair.shape == (2, 3, 2)
assert nv.moveaxis(pair, -1, 0).shape == (2, 2, 3)
assert not x.is_evaluated
```

Use the same shape operations as `nv` functions or array methods. For example, `x.expand_dims((0, -1))` inserts two singleton dimensions in the result. `x.squeeze()` removes singleton dimensions. `moveaxis` accepts several source and destination axes at once.

Reshape and ravel use C order and default copy semantics. Pass `axis=None` to concatenate flattened inputs. Host operands in a mixed join are copied at construction. Use the three-argument form of `np.where(condition, x, y)` to select elements.

## Use NumPy inside a gradient

```python
import numpy as np
import nuvec as nv

x = nv.array([1.0, 2.0, 3.0])
gradient = nv.grad(lambda a: np.sum(np.square(a)))(x)
assert gradient.tolist() == [2.0, 4.0, 6.0]
assert x.std(ddof=1).item() == 1.0
assert x.argmax().item() == 2
```

Supported NumPy calls build lazy graphs with nuvec's type promotion. For precise editor types, prefer the `nv` functions and array methods.

| Operation | Supported calls |
|---|---|
| Shape | reshape, ravel, transpose, swapaxes, moveaxis, squeeze, expand_dims, broadcast_to |
| Combining | stack, concatenate, three-argument where |
| Selection and ordering | take, take_along_axis with host indices, sort, argsort, flatnonzero, nonzero, argwhere, one-argument where |
| Metadata | shape, ndim, size |
| Unary | negative, absolute, square, sqrt, exp, log, log1p, sin, cos, tanh |
| Binary | add, subtract, multiply, divide, power, matmul, maximum, minimum and the six elementwise comparisons |
| Reductions | count_nonzero, sum, mean, min, max, prod, var, std, argmin, argmax |
| Ufunc `.reduce` | add, multiply, maximum, minimum |

Use `axis` and `keepdims` for reductions. Variance and standard deviation accept integer `ddof` (default 0). Argmin and argmax return uint32 indices along one axis or across the flattened input. Ties use the first occurrence.

Omit `out=`, masked ufunc writes and explicit reduction dtypes. Cast before reducing with `x.astype(nv.float64)`. Unsupported NumPy operations using either dispatch protocol raise `TypeError` on nuvec arrays. Calls such as `np.asarray(x)` explicitly request host conversion. Use `x.numpy()` outside transforms to request an independent writable array.

## Inspect and run a local model

Pass a local directory or a cached repository ID. These calls never download a model.

```python
import nuvec as nv

source = "mlx-community/Qwen3-0.6B-4bit"
report = nv.lm.inspect(source)
if report.text == "Ready":
    model = nv.lm.LocalModel(source)
    answer = model.generate(
        "Write a haiku about Rust",
        chat=True,
        max_tokens=96,
        stop="<END>",
        on_text=lambda chunk: print(chunk, end="", flush=True),
    )
    print(answer.finish_reason, answer.generated_tokens)
else:
    for issue in report.issues:
        print(issue["file"], issue["action"])
```

The default is raw, greedy generation. Set `chat=True` to apply the model's chat template. For sampling, provide `temperature` and `seed`. Supply a string or up to 64 stop strings of 1–1024 UTF-8 bytes each. A callback receives only visible text. Raising an exception in it cancels the request. The returned completion includes the full visible `text`, `first_token_time` and `first_text_time` in seconds. A hidden response has no first-text time. [Model loading and memory estimates](@/docs/llm.md)
