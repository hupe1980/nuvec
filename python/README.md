# nuvec for Python

Use NumPy inputs to build lazy arrays, compute gradients and run local inference. Reading a value evaluates the operations it depends on.

Requires CPython 3.11+ and NumPy 1.26+. Apple Silicon wheels include precompiled Metal shaders for macOS 15+. Standard Linux wheels use the CPU. [Verify a downloaded wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-verify-a-downloaded-wheel) before installing it manually.

```sh
python -m pip install nuvec
```

Run `python -m nuvec --check cpu` to verify a float32 matrix product. [Choose a device and workload](https://hupe1980.github.io/nuvec/#workloads) for packed weights or bfloat16.

To test a local language model, run `python -m nuvec --check cpu --model /path/to/checkpoint`. Use `--check metal` on Apple Silicon or `--check cuda` for [four-bit Qwen3-0.6B](https://hupe1980.github.io/nuvec/docs/gpu/#can-i-run-a-quantized-decoder-on-cuda) on NVIDIA A40 and L4. The check loads weights and attempts a short greedy request. A matrix product alone cannot verify generation.

For [bfloat16 arrays](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-use-bfloat16-in-python), run `python -m pip install "nuvec[bf16]"`. The extra provides NumPy interoperability through `ml-dtypes`.

For NVIDIA support, [build a private `+cu13` wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-python-on-cuda). Default projections require x86_64 Linux, glibc 2.28+ and the NVIDIA driver. [Switch variants by wheel path](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-switch-between-cpu-and-cuda-wheels) and keep using `import nuvec`.

[Draw a digit and compare predictions before and after LoRA](https://hupe1980.github.io/nuvec/#adapter). Rust trains it on Metal. Python and the browser load the same fused weights.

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

Use `x.tolist()` for Python values or [copy CPU values into Nuvec](https://hupe1980.github.io/nuvec/docs/python/#can-i-import-a-cpu-tensor-through-dlpack) using NumPy and DLPack.

### Reuse a NumPy output

Use `result.numpy()` to keep a snapshot. To overwrite an existing host array, call [`result.numpy(out=dst)`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-reuse-a-numpy-output-buffer). Match the shape and dtype, and give the call exclusive access to the writable, aligned, C-contiguous destination.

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

For timing, start before the step and stop after evaluation. Measure host reads separately. Use `loss.item()` to read one scalar directly from Rust. The array must have exactly one element. Reading it waits for pending work. [Compare eager and compiled runs](https://hupe1980.github.io/nuvec/docs/benchmarks/#when-does-compiling-a-gradient-help) over the number of steps you actually run.

## Fit a dense layer

Fit `y = x + 1` with a weight matrix shaped `[outputs, inputs]` and one bias per output. Select both arguments with `argnums` to get their derivatives in one reverse pass.

```python
import nuvec as nv

x = nv.array([[0.0], [2.0]])
target = nv.array([[1.0], [3.0]])


def loss(weight, bias):
    return nv.nn.mse_loss(nv.nn.Linear(weight, bias)(x), target)


weight, bias = nv.zeros((1, 1)), nv.zeros((1,))
step = nv.value_and_grad(loss, argnums=(0, 1))
value, (dw, db) = step(weight, bias)
weight, bias = weight - 0.125 * dw, bias - 0.125 * db
print(value.item(), loss(weight, bias).item())  # 5.0 0.625
```

Mean squared error averages every element. Use floating-point arrays with identical, nonempty shapes. The learning rate here is specific to these two samples.

For a batch of sequences, pass `[batch, length, inputs]` directly to `nv.nn.Linear`. The output is `[batch, length, outputs]`. All positions share the same weights.

## How do I normalize a sequence?

Apply a normalization layer to each token before the projection. The residual connection adds the input back to the result.

```python
import nuvec as nv

x = nv.array([[[1.0, 3.0], [3.0, 1.0]]])
branch = nv.nn.Sequential(
    nv.nn.LayerNorm(),
    nv.nn.Linear(nv.array([[1.0, 0.0], [0.0, 1.0]])),
)
y = x + branch(x)
print(y.shape)  # (1, 2, 2)
```

`nv.nn.LayerNorm(weight, bias)` centers the last axis and uses population variance. `nv.nn.RMSNorm(weight)` uses the mean square without centering. Scale and bias are optional feature vectors. Both layers default to `eps=1e-5`. Pass `eps=1e-6` to match the default of the functional `nv.rms_norm`.

## Causal attention

Use `nv.scaled_dot_product_attention(q, k, v, causal=True)` with `[batch, heads, length, width]` inputs. Causal attention aligns the last query with the last key. A single query sees the entire prefix. Queries before the first key produce zeros.

For rotary attention, pass `nv.rope(q, offset=start)` and `nv.rope(k, offset=start)` to attention. Keep values unchanged. With a cache, rotate only the new queries and keys and set `start` to the number of preceding tokens. [Choose the checkpoint layout](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-apply-rotary-positions).

For multi-head projections, split features with `x.reshape(batch, tokens, heads, -1).transpose(0, 2, 1, 3)`. Exchange the middle axes again before merging heads.

For [incremental decoding](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-cache-attention-keys-and-values), create one `nv.nn.AttentionCache(capacity=2048)` per layer and request. Pass the queries, keys and values for new tokens to `cache.attend(q, k, v)`. Use `len(cache)` as the next rotary offset.

## Save and restore weights

Save a named weight and bias as Safetensors bytes. The file stores tensors without custom metadata.

```python
from pathlib import Path
import nuvec as nv

x = nv.array([[0.0], [2.0]])
weight, bias = nv.array([[0.75]]), nv.array([0.5])
path = Path("layer.safetensors")
path.write_bytes(nv.save_safetensors({"weight": weight, "bias": bias}))
restored = nv.nn.Linear(**nv.load_safetensors(path.read_bytes()))
print(restored(x).tolist())  # [[0.5], [2.0]]
```

With a source build, pass a local path to inspect the header or read only selected tensors. The dtype is a string, so inspecting bfloat16 needs no NumPy dtype extension.

```python
info = nv.inspect_safetensors(path)
print(info["weight"].shape, info["weight"].dtype)  # (1, 1) float32
weights = nv.load_safetensors(path, names=["weight"])
```

For browser use, keep weights in float32 and use the same names and shapes. For [four-bit projections](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-restore-a-packed-network), use `nv.nn.QuantizedLinear.from_weights`.

## Check your device

Run `python -m nuvec` to see available devices. Use `python -m nuvec --check cpu --json` in CI to test a matrix product. Select a backend with [`nv.device("metal")`](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-select-a-device) or `nv.device("cpu")`.

Run `python -m nuvec --check cpu --workload packed --json` to check four-bit packing order and group parameters offline. Use `metal` on Apple Silicon or `cuda` with the local CUDA wheel.

In a development CUDA build, use `nv.softmax(scores, axis=-1)` on a contiguous float32 matrix with 1–1,024 columns. Call `.numpy()` on the probabilities to transfer just the result.

For repeated [CUDA projections](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-a-cuda-matrix-product), keep weights on the device and use `nv.relu(x)` for the activation. Send a single ready row immediately. To [measure queue time and missed deadlines](https://hupe1980.github.io/nuvec/docs/gpu/#how-do-i-measure-cuda-request-latency-under-load) from a checkout, run `python python/benchmarks/cuda_requests.py --rate 8000 --deadline-us 500`. Add `--input-mode host` to include normalization and upload. Use `--intervals-us gaps.txt` in place of `--rate 8000` to replay a burst.

The [CUDA wheel](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-run-a-cuda-matrix-product) supports matching float16 or bfloat16 matrices with float32 accumulation. Keep `tileiras` on `PATH` for these products. Use `nv.cuda_profile(result)` to inspect pending operations offline and `nv.cuda_support(result)` to check the host. Strict `nv.eval_qualified_cuda(result)` requires a qualified float32 graph and host.

Use `nv.validate(gradient)` to check a pending graph and [`nv.guard_host_reads()`](https://hupe1980.github.io/nuvec/docs/python/#how-can-i-check-a-graph-without-running-it) to catch implicit NumPy conversions.

## Reuse packed weights

Use `nv.nn.QuantizedLinear(packed, bias)` with `nv.nn.Sequential`. For named Safetensors components, use [QuantizedLinear.from_weights](https://hupe1980.github.io/nuvec/docs/python/#how-do-i-restore-a-packed-network).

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

For a single float32 row, little-endian CPUs can read contiguous, two-dimensional group-64 four-bit affine weights directly. For larger batches, [compare packed and dense products](https://hupe1980.github.io/nuvec/docs/benchmarks/#how-does-batch-size-affect-packed-projections). Restoring the weights once can save time if the dense matrix fits in memory.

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
