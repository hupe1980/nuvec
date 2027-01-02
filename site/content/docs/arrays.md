+++
title = "Arrays and lazy evaluation"
description = "How to create, index and evaluate lazy nuvec arrays in Rust: dtypes, promotion, broadcasting, views, reductions, linear algebra, convolutions and errors."
weight = 20
[extra]
group = "Core"
+++

An `Array` is a lazy n-dimensional array with MLX semantics: operations record a graph, and reading a result (`item`, `to_vec`, `eval`) runs it. Cloning an `Array` shares the graph node.

## Arrays and tensors

Nuvec calls an n-dimensional tensor an `Array`. Its shape gives the length of each axis and its dtype describes each element. To differentiate a computation, pass the function to `grad`.

| PyTorch | nuvec |
|---|---|
| `torch.tensor([[1., 2.]])` | `array![[1.0, 2.0]]` |
| `w.requires_grad_()`, `loss(w).backward()`, `w.grad` | `grad(loss)(&w)?`, or `value_and_grad` for both |
| `x.detach()` | `x.stop_gradient()` |
| `with torch.no_grad():` | not needed: only the function given to `grad` is differentiated |
| each operation runs at once | operations run at evaluation or readback |
| `x.to("mps")`, `x.cpu()` | choose the execution device with `with_stream(Device::cpu(), …)`. CPU and Metal share memory on Apple Silicon |
| `x.view(shape)`, `x.contiguous()` | `x.reshape(shape)` (a view when the layout allows), `x.contiguous()` |
| `x.item()`, `x.tolist()` | `x.item::<f32>()?`, `x.to_vec::<f32>()?` |
| `torch.func.vmap(f)`, `torch.compile(f)` | `vmap(f)`, `compile(f)` |

```rust
use nuvec::{Array, Result, array, grad};
fn main() -> Result<()> {
    let loss = |w: &Array| w.multiply(w).sum(..); // sum(w²)
    let w = array![1.0, 2.0];
    let g = grad(loss)(&w)?; // PyTorch: loss(w).backward(); w.grad
    assert_eq!(g.to_vec::<f32>()?, [2.0, 4.0]);
    Ok(())
}
```

## Creating arrays

```rust
use nuvec::prelude::*;
use nuvec::ops as mx;

let a = array![[1.0, 2.0], [3.0, 4.0]];                  // float32, [2, 2]
let b = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], [2, 2]); // data + shape
let c = mx::full([2, 2], 0.5);
let d = mx::zeros([3, 4], DType::BF16);
let e = mx::arange(0, 10, 2);                             // int32: [0, 2, 4, 6, 8]
let h = mx::arange_as(0, 4, 1, DType::F16);               // MLX's arange(..., dtype)
let f = Array::from(3u8);                                 // a 0-D uint8 scalar
let g: Array = (0..4).map(|i| i as f32).collect();        // from an iterator
```

`array!` takes nested literals (integers give `int32`, floats `float32`, a suffix such as `1u8` picks the type); `From` converts Rust numbers, arrays and `Vec`s; `x.zeros_like()`, `x.ones_like()` and `x.full_like(v)` copy another array's shape and dtype. MLX's other constructors are there too: `linspace`, `eye`, `identity`, `tri`, `meshgrid`, `empty`, and the windows `hanning`, `hamming`, `blackman`, `bartlett`. MLX's free functions are in `nuvec::ops`, best imported as `use nuvec::ops as mx;`. Shapes are `i32`, as in MLX.

## Data types

Fourteen dtypes, as in MLX: `bool`, `u8`–`u64`, `i8`–`i64`, `f16`, `bf16`, `f32`, `f64` and `complex64`. GPU kernels cover the types MLX's do; `f64` runs on the CPU.

Explicit `f32` to `bf16` casts on CPU and Metal round to nearest with ties to even, including subnormal inputs. Widening a finite `bf16` to `f32` is exact. Compare NaNs by classification because their bit patterns can differ. Metal arithmetic can still flush subnormals to zero before a cast.

Binary operations **promote** mixed types with MLX's table (`int32 × float16 → float16`, `bool + int8 → int8`) and **broadcast** shapes with NumPy's rules. Rust scalars are *weak*: `&x * 2.0` keeps `x`'s dtype instead of promoting to a 64-bit float.

```rust
use nuvec::prelude::*;
let x = array![1, 2, 3];
let y = array![0.5];
let h = y.astype(DType::F16);

assert_eq!((&x * &y).dtype(), DType::F32);  // int32 × float32, broadcast to [3]
assert_eq!((&x * 2).dtype(), DType::I32);   // an integer scalar keeps the integer type
assert_eq!((&x * 2.0).dtype(), DType::F32); // a float scalar makes integers floating point
assert_eq!((&h * 2.0).dtype(), DType::F16); // but never widens a float type
```

### Checking CPU activation results

The CPU reference profile covers 168 operation/dtype combinations on the M4 Pro running macOS build 26B131. The comparison canonicalizes NaNs and preserves signed zeros. To inspect the first differing input and result for an operation, run `uv run --python 3.13 scripts/fixtures/cpu_activation_fixtures.py --witness float32 expm1`. Replay the full profile with:

```sh
NUVEC_REQUIRE_CPU_PROFILE=1 cargo test --locked --release -p nuvec-core \
  --test elementwise cpu::qualified_cpu_ledger -- --exact
```

For half-precision sigmoid and log-add-exp, arrays of at least 512 elements can initialize a lookup table. Using both operations can retain up to 192 KiB per dtype.

## Views

`reshape`, `transpose` (and `.t()`), indexing with `i`, `broadcast_to`, `expand_dims` and `squeeze` return **views** that share their input's memory whenever the layout allows. Kernels accept arbitrary strides, so views are never copied just to be read.

```rust
use nuvec::prelude::*;
use nuvec::ops as mx;
let m = mx::arange(0.0, 12.0, 1.0).reshape([3, 4]);
let col = m.i((.., 1..2));        // m[:, 1:2], [3, 1], a view
let rev = m.i((..).step(-1));     // m[::-1], rows reversed
let row = m.i(-1);                // m[-1], [4]
assert_eq!(col.shape(), [3, 1]);
assert_eq!(rev.i((0, 0)).item::<f32>().unwrap(), 8.0);
assert_eq!(row.sum(..).item::<f32>().unwrap(), 38.0);
```

## Indexing and joining

`x.i(...)` is MLX's `x[...]`: integers (negative from the end), ranges (`1..3`, `..=2`, `1..`), `..` for a whole axis, stepped ranges (`(0..6).step(2)`), `Ellipsis`, `NewAxis` and integer arrays (gathers), combined in a tuple. When the rank is known only at run time, a slice or `Vec` of ranges indexes the leading axes, one range each (`x.i(&ranges)`, `x.slice_update(&u, &ranges)`). `x.at(...)` is MLX's `x.at[...]`: `set`, `add`, `subtract`, `multiply`, `divide`, `maximum` and `minimum` return the updated array. Repeated indices accumulate, except in `set`, where one value wins.

```rust
use nuvec::prelude::*;
let x = array![[1, 2, 3], [4, 5, 6]];
let picked = x.i((.., &array![2, 0]));   // x[:, [2, 0]]: [[3, 1], [6, 4]]
let x = x.at((.., 0)).set(0);            // x[:, 0] = 0
let x = x.at(1).add(10);                 // x[1] += 10
assert_eq!(picked.to_vec::<i32>().unwrap(), [3, 1, 6, 4]);
assert_eq!(x.to_vec::<i32>().unwrap(), [0, 2, 3, 10, 15, 16]);
```

`at` takes the array by value: when nothing else holds it (no other handle, view or pending consumer), the GPU writes the update **in place** — the reason a language model's KV cache costs one write per token. Keep a copy with `x.clone().at(...)`.

`take`, `take_along_axis`, `put_along_axis`, `scatter_add_along_axis`, `scatter_along_axis` (with a `ScatterReduce`), `split`, `split_at` and the free functions `ops::concatenate` and `ops::stack` cover the rest of indexing and joining.

Rearranging, as MLX: `flip`, `roll`, `tile`, `pad` (constant, edge, reflect or symmetric), `moveaxis`, `swapaxes`, `matrix_transpose`, `flatten`, `unflatten`, `unstack`, `atleast_1d`/`2d`/`3d`, `broadcast_arrays`, `tril`, `triu`, `diag`, `diagonal` and `as_strided` (a view without a copy; strides that leave the array are an error).

## Computation

- Element-wise, with MLX's kernels on the CPU and the GPU, gradients and fusion under `compile`:
  - arithmetic, comparisons, `select` (`ops::where_`), `logaddexp`, `floor_divide`, `remainder` (the divisor's sign), `divmod`, `power`, `square`, `reciprocal`, `clip`;
  - `exp`, `expm1`, `log`, `log1p`, `log2`, `log10`, `sqrt`, `rsqrt`, `sigmoid`, `erf`, `erfinv`;
  - `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh` and their inverses (`arcsin`, …, `arctan2`), `degrees`, `radians`;
  - `floor`, `ceil`, `round` (with decimals, ties to even), `trunc`;
  - `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_invert`, `left_shift`, `right_shift`, and `logical_and`, `logical_or`, `logical_xor`, `logical_not`;
  - `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`, `signbit`, `nan_to_num`, `isclose`, `allclose`, `array_equal`.

  On the GPU these give MLX's bits in every float dtype; the CPU meets MLX's tolerance.
- Reductions over any axes: `sum`, `prod`, `max`, `min`, `mean`, `argmax`, `argmin`, `all`, `any`, `logsumexp`, `softmax` and `softmax_precise` (MLX's `precise=True`). Axes are an index (`-1`), a list (`[0, 2]`) or `..` for all of them; `sum_keepdims` and the other `*_keepdims` twins keep the reduced axes.
- Sorting and scans with MLX's kernels: `sort`, `argsort`, `partition`, `argpartition`, `topk`, `cumsum`, `cumprod`, `cummax`, `cummin`, `logcumsumexp`. Rust `topk(k, axis)` returns the largest `k` values in ascending order, including when `k` spans the full axis.
- `ops::flatnonzero(&x, size, fill_value)` returns a lazy int32 array of row-major positions. It keeps the first `size` matches and pads the rest with `fill_value`. Use `ops::count_nonzero(&x, .., false)` to count all matches. Large Metal masks use parallel scans of independent blocks. Each block adds the total count from earlier blocks to preserve row-major order.
- Statistics and search: `median`, `diff` (`diff_with` adds `prepend` and `append`), `count_nonzero`, `minmax`, `searchsorted`, `unique` (a fixed output size, so nothing is evaluated early).
- Linear algebra: `matmul` (batched, broadcasting), `addmm`, `gather_mm`, `segmented_mm` (one product per segment of the inner axis), `block_masked_mm`, `tensordot`, `inner`, `outer` (1-D inputs), `kron`, `vecdot`, `einsum` (MLX's greedy contraction order; `einsum_path` reports it), `trace`, `matrix_norm` (every vector and matrix norm, the SVD-based ones included).
- Transforms: `hadamard_transform` (sizes `m · 2^k`, `m` in 1, 12, 20, 28) on MLX's kernels and bits.
- Quantized products: `quantized_matmul`, `gather_qmm`, and `qqmm` and `gather_qqmm`, which quantize the activations too (MXFP4, MXFP8, NVFP4; with a dense weight `qqmm`'s gradients are quantized products, as MLX's).
- Convolutions: `conv1d`, `conv2d`, `conv3d`, `conv_transpose1d`/`2d`/`3d`, `conv_general` and `convolve`. See [Convolutions](#convolutions).
- Decompositions (`nuvec::linalg`, MLX's `mx.linalg`): `qr`, `svd`, `eigh`, `eigvalsh`, `eig`, `eigvals`, `lu`, `lu_factor`, `cholesky`, `inv`, `tri_inv`, `cholesky_inv`, `pinv`, `solve`, `solve_triangular`, `det`, `slogdet`, `cross` and `norm`, in float32 and float64, batched; `svd`, `eigh`, `eigvalsh`, `eig` and `eigvals` also take complex64. See [Linear algebra](#linear-algebra).
- Fourier transforms (`nuvec::fft`, MLX's `mx.fft`): `fft`, `rfft`, `irfft` and the others along one or several axes, `stft`, `spectrogram` and `istft`. See [Fourier transforms](#fourier-transforms).
- Random numbers (`nuvec::random`): `uniform`, `normal`, `gumbel`, `categorical`, `randint`, `bernoulli`, bit-identical to MLX for the same key.

```rust
use nuvec::prelude::*;
let x = array![[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]];
let total = x.sum(..);                      // every axis: a 0-D array
let rows = x.max(-1);                       // [5, 6]
let centered = &x - x.mean_keepdims(-1);    // [2, 1] broadcasts over [2, 3]
let best = x.softmax(-1).argmax(-1);        // [1, 2]
assert_eq!(total.item::<f32>().unwrap(), 21.0);
assert_eq!(rows.to_vec::<f32>().unwrap(), [5.0, 6.0]);
assert_eq!(centered.sum(..).item::<f32>().unwrap(), 0.0);
assert_eq!(best.to_vec::<u32>().unwrap(), [1, 2]);
```

## Linear algebra

For a square or tall f64 design, [`linalg::lstsq`](@/docs/forecasting.md#fit-a-regression) returns coefficients, numerical rank, singular values and residual sums of squares. Call `fit.is_full_rank()` to check whether every column is identified. This diagnostic evaluates its inputs eagerly and rejects traced inputs.

Other decompositions in `nuvec::linalg` follow MLX's `mx.linalg`.

- **Any stream:** the decompositions run on the CPU, also inside a GPU computation. On unified memory the CPU kernels read and write the GPU graph's buffers, so no copy is made; MLX asks for a CPU stream instead.
- **Errors:** `inv` and `tri_inv` of a singular matrix fail. `solve` returns infinities or NaN, as in MLX.
- **Gradients:** `inv`, `solve`, `solve_triangular`, `tri_inv`, `cholesky`, `cholesky_inv`, `qr` (square and tall), `eigh`, `eigvalsh`, `svd`, `pinv`, `det`, `slogdet`, `lu`, `lu_factor` (square) and the SVD-based norms are differentiable (`grad`, `vjp`, `jvp`, `vmap`); MLX's `inv`, `solve`, `qr`, `svd`, `eigh` and `cholesky` are not. `eigh` and `cholesky` take their input as symmetric. `svd`'s vectors need distinct singular values. `eig`, complex inputs and the LU pivots have no derivative.

```rust
use nuvec::prelude::*;
use nuvec::linalg;

let a = array![[4.0f32, 1.0], [1.0, 3.0]];
let [w, v] = linalg::eigh(&a, false);                 // ascending eigenvalues
let g = nuvec::grad(|x: &Array| Ok(linalg::inv(x).sum(..)))(&a).unwrap();
let x = linalg::solve(&a, &array![1.0f32, 2.0]);
let _ = (w, v, g, x);
```

On Apple targets the `nuvec` crate's default `accelerate` feature uses Accelerate's LAPACK for decompositions and BLAS for large dense f32 projections. Elsewhere, or with default features off, the portable backend uses `faer`, with bidiagonal QR for SVD to keep small singular values on deficient designs. `uv run scripts/benchmarks/linalg.py [--accelerate]` compares either backend with MLX on the same host.

## Fourier transforms

`nuvec::fft` has the functions of MLX's `mx.fft`, plus `stft` and `spectrogram` for spectrograms and `istft` to get the signal back. They take float32 and complex64, any length and any axis, and support `grad`, `jvp` and `vmap`.

```rust
use nuvec::prelude::*;
use nuvec::fft::{self, Norm, Stft};

let x = array![1.0f32, 2.0, 3.0, 4.0];
let half = fft::rfft(&x, None, -1, Norm::Backward);         // 3 frequencies: 0, 1/4, 1/2
let back = fft::irfft(&half, Some(4), -1, Norm::Backward);  // 4 samples

// One second of sound at 16 kHz: 25 ms windows every 10 ms.
let sound = nuvec::ops::zeros([16_000], DType::F32);
let spectrum = fft::stft(&sound, &Stft::new(400).hop(160));
assert_eq!(spectrum.shape(), [201, 101]);                   // frequencies, frames
let power = fft::spectrogram(&sound, &Stft::new(400).hop(160)); // |stft|² in one pass, float32
let _ = (back, power);
```

- **Lengths:** products of 2, 3, 5, 7, 11 and 13 are the fastest. Other lengths cost two transforms of up to four times the length.
- **Precision:** the factors are computed in float64. The error is about 1e-7 of the result.
- **Real input of an odd length:** the GPU transforms two lanes at once, as MLX does, so a NaN in one lane also reaches its neighbour. `with_row_exact` keeps lanes apart.
- **Devices:** Metal and the CPU. On CUDA the CPU runs them. Lengths above 2²⁴ also run on the CPU.

## Convolutions

For `conv2d`, use channels-last images `[N, H, W, C]` and kernels `[out, height, width, in / groups]`. Convert NCHW images and OIHW kernels with the same permutation, `ops::transpose(&tensor, [0, 2, 3, 1])`. Convert fixed weights once at load time. A reshape alone leaves the channels in the wrong order.

Pass one stride or padding value for both axes, or a pair such as `[2, 1]` for height and width. `conv_general` also supports asymmetric padding, negative padding to crop a dilated input, input dilation and flipped kernels.

```rust
use nuvec::prelude::*;
use nuvec::ops::{self, ConvOptions};

let x = nuvec::random::normal([1, 8, 8, 3], DType::F32, 0.0, 1.0, None);
let w = nuvec::random::normal([16, 3, 3, 3], DType::F32, 0.0, 1.0, None);
let y = ops::conv2d(&x, &w, 1, 1, 1, 1);                     // [1, 8, 8, 16]
let down = ops::conv2d(&x, &w, [2, 1], [1, 0], 1, 1);        // per-axis stride and padding
let crop = ConvOptions::new().padding_lo_hi(&[-1, 0], &[0, 1]).flip(true);
let z = ops::conv_general(&x, &w, &crop);                    // [1, 5, 7, 16]
assert_eq!(y.shape(), [1, 8, 8, 16]);
assert_eq!(down.shape(), [1, 4, 6, 16]);
assert_eq!(z.shape(), [1, 5, 7, 16]);
```

On Metal, the runtime selects implicit GEMM, Winograd, depthwise or unfold plus GEMM according to shape. All convolutions support differentiation.

Two results differ from MLX's, in favour of accuracy:
- **Winograd keeps float32 tiles for half-precision inputs.** MLX rounds the transformed tiles to the input type and loses up to 2% (float16) and 13% (bfloat16) of the output's scale. nuvec's error is the direct convolution's (one rounding), at 1.2–1.6× MLX's time on the wide 3 × 3 layers where MLX takes Winograd. `NUVEC_CONV_WINOGRAD=fast` takes MLX's half-precision tiles instead (its bits, 1.04–1.14× its time); `NUVEC_CONV_WINOGRAD=0` turns Winograd off, as MLX's `MLX_CONV_WINOGRAD=0`.
- **Depthwise products are float32.** MLX's depthwise kernel rounds each product to the input type before the float32 sum.

## Errors

An invalid shape, axis or index can produce a **failed array**. Later operations preserve the first error, including the operation and source location.

- `x.check()?` reports a recorded failure without evaluating the graph.
- `x.eval()?`, `x.item::<T>()?`, `x.to_vec::<T>()?` and `x.copy_to_slice(&mut output)?` also report execution errors.
- I/O, model loading and transforms return `Result` directly.

```rust
use nuvec::prelude::*;
fn main() -> Result<()> {
    let x = array![[1.0, 2.0, 3.0]];
    let y = x.reshape([2, 2]).exp().sum(-1); // 3 elements cannot be [2, 2]
    let err = y.check().unwrap_err(); // the first error wins
    assert_eq!(err.op_name(), Some("reshape"));
    assert!(err.location().is_some()); // where `reshape` was called
    println!("{err}"); // "reshape at <file>:<line>:<column>: …"

    let ok = x.reshape([3, 1]).sum(..).check()?; // `?` belongs at the boundary
    assert_eq!(ok.item::<f32>()?, 6.0);
    Ok(())
}
```

A function that builds arrays and returns `Result<Array>` ends with `Ok(expr)`, or with `expr.check()` to fail early.

## Evaluation

Call `eval()?` to finish pending work without copying values to the host. Reading a result evaluates its dependencies and waits for completion.

### How do I reuse an output buffer?

Use `copy_to_slice` to fill an existing Rust slice in row-major order. Use `to_vec` when you need an independent vector for each result.

```rust
use nuvec::{Result, array};
fn main() -> Result<()> {
    let x = array![[1, 2], [3, 4]];
    let mut output = [0; 4];
    x.copy_to_slice(&mut output)?;
    assert_eq!(output, [1, 2, 3, 4]);

    x.t().copy_to_slice(&mut output)?;
    assert_eq!(output, [1, 3, 2, 4]);
    Ok(())
}
```

The slice must contain exactly `x.size()` elements of the same dtype. A mismatch returns an error before evaluation or writes. For a larger buffer, pass `&mut output[..x.size()]`. After a device transfer error, discard the destination contents.

### How can I overlap evaluation with other work?

`async_eval` submits work. A successful submission can still fail during execution. Call `eval()?` to wait without copying the output, or read the value when you need it.

```rust
use nuvec::async_eval;
use nuvec::prelude::*;
fn expensive_step(state: &Array) -> Array {
    state.exp().sum(..)
}
fn prepare_next_batch() -> Result<()> {
    Ok(())
}
fn main() -> Result<()> {
    let state = array![1.0, 2.0];

    let step = expensive_step(&state);
    async_eval(&step)?;
    prepare_next_batch()?;
    let value = step.item::<f32>()?;
    let _ = value;
    Ok(())
}
```

### When does computation finish?

On Metal you can use a pending result in another evaluation. The final read checks both steps, even if the second operation reused the first buffer.

```rust
use nuvec::{Array, async_eval};
fn main() -> nuvec::Result<()> {
    let x = Array::from_slice(&[1.0f32, 2.0], [2]);
    let pending = -&x;
    async_eval(&pending)?;
    let result = -pending;
    assert_eq!(result.to_vec::<f32>()?, [1.0, 2.0]);
    Ok(())
}
```

[Handling Metal errors](@/docs/gpu.md#how-does-work-reach-the-metal-gpu)
