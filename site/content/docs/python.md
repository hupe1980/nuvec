+++
title = "Python and NumPy"
description = "Work with NumPy arrays and bfloat16, compile gradients and check which devices your wheel supports."
weight = 11
[extra]
group = "Start"
+++

## How do I install nuvec for Python?

Use CPython 3.11+ and NumPy 1.26+. The standard Python package runs on the CPU on Linux and supports Metal on Apple Silicon with macOS 15+. The macOS wheels bundle precompiled Metal shaders. The driver can still prepare pipelines on first use.

```sh
python -m pip install nuvec
python -m nuvec
```

To build from source, install Rust 1.97+ and run `python -m pip install ./python` from the repository root. Without the Metal toolchain, shaders compile on first GPU use.

Apple Silicon builds target macOS 15.0 by default.

## Run your first calculation

The [workload guide](../../#workloads) lists the checks for dense matrices, packed weights and bfloat16. To try a four-bit product on CPU, run the following command even if Metal is selected.

```sh
python -m nuvec --check cpu --workload packed
```

Look for `cpu packed 4-bit product passed`. This checks the installed operation. Validate a full model separately. If a GPU check reports `unavailable`, replace its device name with `cpu` and keep the same workload. The CLI never switches backends automatically.

Compute a value and two derivatives without a model or optional packages.

```python
import nuvec as nv

with nv.device("cpu"):
    step = nv.value_and_grad(lambda x, y: x * y, argnums=(0, 1))
    result = step(nv.array(2.0), nv.array(3.0))
    nv.eval(result)
    value, (dx, dy) = result
    assert dx.is_evaluated and dy.is_evaluated
    print(value.device, value.item())  # cpu 6.0
```

`nv.eval` completes all three arrays. Only `value.item()` reads a numerical result into Python. It accepts any shape with one element and copies the scalar directly from Rust. A pending GPU result still requires synchronization. Empty and multi-element arrays raise an error before execution. Leaving the block restores the previous device.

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

Use distinct, exact names. Omit `names` to load all tensors. The arrays share one owned buffer containing the selected values and alignment padding. Keeping one array keeps that buffer alive. Keep the file unchanged while reading it. Header validation checks structure and byte ranges. Verify the file's origin separately.

For browser use, keep weights in float32 and use the same names and shapes.

### How do I combine layers?

`Sequential` passes the output of each callable to the next. Apply a linear layer followed by ReLU.

```python
import nuvec as nv

x = nv.array([[0.0], [2.0]])
weight, bias = nv.array([[0.75]]), nv.array([0.5])
model = nv.nn.Sequential(nv.nn.Linear(weight, bias), nv.nn.ReLU())
print(model(x).tolist())  # [[0.5], [2.0]]
```

Use `nv.nn.GELU()` for exact GELU or `nv.nn.Softmax(axis=-1)` to normalize scores. For repeated steps, compile the loss and its gradient together with `nv.compile(step)`.

## How do I verify a downloaded wheel?

Run `python -m pip hash path/to/nuvec.whl` with the actual filename. Compare the SHA-256 value with the entry for that exact file under **Download files** for your release on [PyPI](https://pypi.org/project/nuvec/) or your approved private build manifest. Stop if they differ. The wheel’s internal `RECORD` checks file consistency but cannot authenticate its publisher.

## How do I check an installed wheel?

Use the same Python interpreter as your application. Run the first command to see the version, selected device and recovery hints. Add `--check` to execute a small float32 matrix product on exactly one backend.

```sh
python -m nuvec
python -m nuvec --check cpu
python -m nuvec --check metal --json
```

Choose `cpu`, `metal` or `cuda`. The default check requires an answer of 11 from the requested backend. It does not test your entire model. See [graph validation](#how-can-i-check-a-graph-without-running-it) for operation support.

For CI, `--json` returns `version`, `devices` and `check`. The device list describes the original selection. Without `--check`, the check is null and reporting exits successfully even if a GPU is missing.

| Check status | Exit | Next step |
|---|---:|---|
| `passed` | 0 | The selected example worked. Validate your own graph next. |
| `unavailable` | 1 | Read the matching device’s `status` and `action`. [Diagnose GPU errors](#why-is-my-gpu-unavailable). |
| `failed` | 1 | Read `check.reason` and follow `check.action` to isolate the failure. |

Invalid options exit with code 2. If the interpreter cannot find `nuvec.__main__`, check `python -m pip show nuvec` and upgrade with `python -m pip install -U nuvec`.

## How do I select a device?

Use `nv.current_device()` for the current thread and `x.device` for an existing array. The same names work in `nv.device()`. This example runs on every ready backend.

```python
import nuvec as nv

for report in nv.device_report():
    if report.is_ready:
        with nv.device(report.backend):
            x = nv.array([1.0, 2.0])
            assert x.device == nv.current_device() == report.backend
    else:
        print(report.backend, report.status, report.action)
```

Use `with nv.device("metal"):` for Apple Metal or `with nv.device("cpu"):` for CPU. The context restores the previous selection even if an exception occurs. It affects new operations on the current thread. Existing arrays keep their device.

## How do I run Python on CUDA?

For CUDA projections, build an x86_64 Linux wheel on an NVIDIA host. From the repository root, use standard CPython 3.11+ with venv (the private wheel uses the GIL-enabled abi3 build), Rust 1.97+, libclang and CUDA Toolkit 13.2+ (13.3+ for Hopper). The check creates a fresh environment and saves the wheel after the GPU tests pass. It tests the base install first, then installs the BF16 extra to check conversion and a packed product. Choose a new output directory.

```sh
bash python/check-cuda.sh --output target/cuda-wheels
```

The private wheel targets x86_64 Linux with glibc 2.28+ (`getconf GNU_LIBC_VERSION`). GPU 0 needs compute capability 8.0+, concurrent managed access and a compatible NVIDIA driver. Default float32 projections run without Rust or the CUDA toolkit. Half-precision products, TF32 and explicit tile overrides need `tileiras` at runtime.

### How do I switch between CPU and CUDA wheels?

Both wheels install `nuvec`. Choose one per environment. The CUDA 13 wheel has a `+cu13` version suffix.

```sh
python -m pip install target/cuda-wheels/nuvec-*+cu13-*.whl
python -m nuvec --check cuda
```

To check BF16, set `wheel` to the exact private wheel path and use the same interpreter.

```sh
python -m pip install --only-binary=:all: "${wheel}[bf16]"
python -m nuvec --check cuda --workload bf16 --json
```

This checks six BF16 conversions. Validate your own graph separately.

For a CPU calculation, use `with nv.device("cpu"):`. To replace the CUDA build, install the standard Linux wheel by its exact path. A version pin without the local suffix can match both variants.

```sh
python -m pip install "$standard_wheel"
python -m nuvec --check cpu
```

If you rebuilt the **same variant and version**, pip may keep the existing file. With NumPy 1.26+ already installed, use `python -m pip install --force-reinstall --no-deps "$wheel"` with the exact replacement path.

### How do I run a CUDA matrix product?

CPU stays the default. Create all inputs in the CUDA scope. Reuse weights across calls and read back only the results you need.

Use `nv.relu(x @ w + b)` for a projection with ReLU. [Batch ready inputs](@/docs/gpu.md#should-i-batch-cuda-requests) along the first axis to share a single readback. CUDA can reuse the storage for float32 zero across calls. For other constants used in a loop, create the array once inside the CUDA scope.

```python
import nuvec as nv

with nv.device("cuda"):
    w = nv.array([[3.0], [4.0]])
    x = nv.array([[1.0, 2.0]])
    y = x @ w
    assert y.device == "cuda"
    assert y.numpy().tolist() == [[11.0]]
```

This path supports float32 matrix products, broadcast addition, multiplication, elementwise maximum, exponentials, sigmoid, row sums, concatenation, RMS normalization and [attention](#how-do-i-run-bidirectional-attention). NumPy inputs often need `.astype("float32")`. Unsupported graphs raise an error. See [CUDA precision and requirements](@/docs/gpu.md#which-precision-does-cuda-use).

For a **half-precision product**, keep the CUDA toolkit on `PATH`. Use matching two-dimensional inputs. The result retains their dtype. For bfloat16, install the wheel with the `bf16` extra and use `nv.bfloat16` for both matrices.

```python
import nuvec as nv

with nv.device("cuda"):
    x = nv.array([[1, 2]], dtype=nv.float16)
    w = nv.array([[3], [4]], dtype=nv.float16)
    y = x @ w
    assert y.dtype == nv.float16 and y.item() == 11
    scores = y.astype(nv.float32) + 1.0
    assert scores.item() == 12
```

To inspect live allocations and kernel counts inside the CUDA scope, call [`nv.cuda_stats()`](@/docs/gpu.md#how-much-cuda-memory-is-my-graph-using) before and after evaluation.

The [Chronos-2 example](@/docs/forecasting.md#how-do-i-check-a-python-wheel) checks the full forecast against the official CPU pipeline.

### Can I reuse a compiled CUDA projection?

With a private CUDA wheel, compile the projection once and pass changing values as arguments. The returned arrays stay lazy until evaluation.

```python
import nuvec as nv

@nv.compile
def project(x, weights):
    y = x @ weights
    return y, (y.sum(axis=1),)

with nv.device("cuda"):
    weights = nv.array([[1., 2.], [3., 4.]])
    for n in (1., 2.):
        y, (total,) = project(nv.array([[n, 1.]]), weights)
        nv.validate(y, total)
        nv.eval(y, total)
        assert total.item() == 3*n + 7

assert project.cache_info().hits == 1
```

A cache hit reuses the traced operations. It still computes the new values. Use float32 inputs on the same device. If validation rejects an operation, recreate the inputs and run the entire calculation inside `nv.device("cpu")`. See [cache limits](#why-does-my-function-trace-again).

## How do I reuse packed weights?

Check the device before loading weights.

```sh
python -m nuvec --check cpu --workload packed --json
```

Substitute `metal` or `cuda` for the target device. The check multiplies inputs 1 through 128 by two groups of 64 four-bit weights. A pass requires one float32 value equal to 29932 on that device. The check tests packing order and group parameters. It cannot predict model fit or speed.

For a failed check, read `check.reason` and follow `check.action`. If the packed CPU check fails, run `python -m nuvec --check cpu` to test dense multiplication separately. For an unavailable device, use its entry in `devices`.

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

In source builds, `packed.columns` validates the packing and returns the input width without evaluating the weights. For the matrix above it returns 64.

Pass `packed` directly to `nv.validate` or `nv.eval`, including alongside other results. Use `packed.arrays` to access the three components individually. For imported weights, validate a projection to check packing geometry.

Quantization is lossy. Compare against the original floating weights separately to measure the effect on your application. Inspect `packed.nbytes` before evaluation. Like Rust’s `packed.nbytes()?`, this counts the visible bytes of every component, even when two components share storage. It excludes scratch space and allocator overhead. Check the actual workload before deciding whether it fits.

### How do I restore a packed network?

Use `nv.nn.QuantizedLinear.from_weights` to select packed layers by name. [Classify three real digits](@/docs/first-prediction.md#python) with the same weights used in Rust and JavaScript.

Select `metal` or `cuda` before loading the file to run on a supported GPU. Reuse the model with new rows. Each prefix selects `weight`, `scales`, `biases` and an optional `bias`. The plural field holds the offsets for quantization groups. The singular field adds one value per output. Omit the prefix for a single root layer.

### How do I combine packed projections?

Use `Quantized.concat_rows` when several matrices project the same input. Join once, then split each result at the original output widths.

```python
import nuvec as nv

a = nv.quantize(nv.ones((3, 64)))
b = nv.quantize(nv.ones((2, 64)) * 2)
weights = nv.Quantized.concat_rows([a, b])
nv.eval(weights)

x = nv.ones((1, 64))
y = nv.quantized_matmul(x, weights)
left, right = y[:, :3], y[:, 3:]
nv.eval(left, right)
assert left.shape == (1, 3) and right.shape == (1, 2)
```

Use a nonempty sequence of 2D matrices with the same input width, device, component dtypes, group size and bit count. The join copies packed rows in order without requantizing them. It stays on the input device. Budget for both sets of buffers until you release the originals. Measure setup separately from repeated calls.

### Should I restore weights on CPU?

- **One vector or one row.** On little-endian CPUs, keep a contiguous float32 input of shape `[K]`, `[1, K]` or `[1, 1, K]` (any number of leading ones) and a contiguous two-dimensional affine matrix packed at four bits per value with groups of 64. Use the default `transpose=True`. The kernel reads codes directly and avoids a dense temporary. Scales and biases must also be contiguous float32 for this path.
- **Other CPU products.** Nuvec restores a dense matrix per call. For repeated inputs like the two-row example above, compare against `dense = nv.dequantize(packed)` and `nv.eval(dense)` once followed by `x @ dense.T`. Allow room for both representations during restoration.

To compare both routes on your machine, run `python scripts/benchmarks/packed.py cpu` from the checkout. The comparison uses resident dense weights and times through completion. Logical weight bytes exclude temporary memory.

If a checkpoint already contains compatible arrays, use `nv.Quantized(codes, scales, biases, group_size=64, bits=4)`. Supply unsigned 32-bit codes and matching floating parameters. Read both format settings from the checkpoint. Shapes alone can be ambiguous. Use `transpose=False` for an untransposed product on CPU or Metal.

For the [CUDA path](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda), create all components inside the same CUDA scope. The Python product accepts float32 activations and parameters. Packing, restoration and gradients require a supported backend such as CPU or Metal.

## How do I apply rotary positions?

Use `nv.rope` on queries and keys after splitting heads. It rotates the entire even feature width of `[batch, heads, tokens, width]`. Use the checkpoint’s frequency base and pairing. The default pairs the first half with the second. Set `traditional=True` for adjacent pairs.

```python
import nuvec as nv

def attend(q, k, v, start=0):
    q = nv.rope(q, offset=start, base=10000)
    k = nv.rope(k, offset=start, base=10000)
    return nv.scaled_dot_product_attention(q, k, v, causal=True)
```

This example attends within one block. For incremental decoding, rotate each new query and key at its absolute position, then append the rotated key and unchanged value to the cache. Attend to the whole cache. After five tokens, the next offset is 5.

Positions must be integers from 0 through 16,777,215 so float32 can distinguish neighboring tokens. Long sequences can still accumulate phase error. The base must be finite, representable in float32 and at least 1.

## How do I run causal attention?

Use `nv.scaled_dot_product_attention(q, k, v, causal=True)` for a decoder prefix. For three queries and seven keys, the queries see five, six and seven keys respectively. Queries before the first key produce zeros. Multiple consecutive query heads can share one key and value head. The default remains bidirectional. See [CUDA scope](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda) for device limits.

For a projection shaped `[batch, tokens, features]`, use `x.reshape(batch, tokens, heads, -1).transpose(0, 2, 1, 3)`. Merge the attention result with `y.transpose(0, 2, 1, 3).reshape(batch, tokens, -1)`.

## How do I cache attention keys and values?

Use one `nv.nn.AttentionCache` per layer and request. Feed only new float32 queries, keys and values shaped `[batch, heads, tokens, width]`. If the checkpoint uses rotary positions, rotate each new query and key exactly once.

```python
import nuvec as nv

cache = nv.nn.AttentionCache(capacity=2048)

def step(q, k, v):
    start = len(cache)
    return cache.attend(nv.rope(q, offset=start), nv.rope(k, offset=start), v)
```

The first call fixes the batch size, KV head count, head width and stream. CUDA supports widths 64, 128 and 256. Each call waits for the new causal outputs on the input device. Use ordinary attention for training.

Save `start = len(cache)` before a speculative chunk. To cancel between calls, use `cache.truncate(start)`. A full cache rejects further writes. Use `cache.clear()` to start over with the same allocation. Clearing does not erase memory. A backend failure during execution discards the prefix.

## How do I run bidirectional attention?

Pass queries, keys and values in `(batch, heads, length, features)` order. Each query attends to every key in its head. Keys and values must have the same length. The default score scale is `1 / sqrt(features)`. Pass `scale=1.0` for unscaled dot products.

```python
import numpy as np
import nuvec as nv

q = nv.array(np.ones((1, 2, 3, 64), dtype=np.float32))
kv = nv.array(np.ones((1, 2, 5, 64), dtype=np.float32))
y = nv.scaled_dot_product_attention(q, kv, kv)
assert y.shape == (1, 2, 3, 64)
```

CUDA supports float32 forward attention with 64, 128 or 256 features per head. The query head count must be a multiple of the key and value head count. Use CPU or Metal for gradients.

## How do I normalize token embeddings?

`nv.rms_norm` divides each row by `sqrt(mean(x²) + eps)` along the last axis. The optional weight scales each feature after normalization. Use a vector matching the last dimension on the same device.

```python
import nuvec as nv

x = nv.array([[3.0, 4.0], [0.0, 0.0]])
weight = nv.array([1.0, 0.5])
y = nv.rms_norm(x, weight, eps=1e-6)
assert y.shape == x.shape
```

The default epsilon is `1e-6`. CUDA supports float32 forward execution. Use CPU or Metal for gradients.

## How do I apply ReLU?

`nv.relu(x)` is shorthand for `nv.maximum(x, 0.0)`. It preserves NaNs. Use `nv.maximum(x, floor)` for a different threshold, including a broadcastable array.

```python
import nuvec as nv

x = nv.array([[-2.0, 3.0]])
assert nv.relu(x).numpy().tolist() == [[0.0, 3.0]]
```

CUDA supports float32 forward execution. Use CPU or Metal for gradients. The derivative with respect to the input at zero is zero.

## How do I use SwiGLU?

`nv.silu(x)` computes `x * nv.sigmoid(x)`. Pass the gate first to `nv.swiglu(gate, values)`. It multiplies `nv.silu(gate)` by the values and broadcasts compatible shapes.

```python
import nuvec as nv

def feed_forward(x, gate, up, down):
    return nv.swiglu(x @ gate, x @ up) @ down
```

For input width D and hidden width H, use two D × H weights for the gate and up projections and one H × D weight for the down projection. Create all four arrays on the same device. Use CPU or Metal for gradients. See [gated projection benchmarks](@/docs/benchmarks.md#gated-projections).

## Why is my GPU unavailable?

`report.compiled` describes the build. `report.array_support` means the backend includes array dispatch. Check `report.is_ready` before selecting it. If selection fails, `RuntimeError` names the active backend. No automatic switch occurs.

For example, if CUDA reports `not_built` on a Mac with Metal active, keep using Metal. Changing the driver cannot add CUDA to the wheel. If a CUDA build reports `driver_error`, check the NVIDIA driver on the host. To continue on CPU, create new arrays inside `with nv.device("cpu"):`.

| Status | Meaning |
|---|---|
| `not_built` | This package lacks the backend. |
| `kernel_only` | The build includes low-level kernels only. |
| `no_device` | No device is visible. An empty `CUDA_VISIBLE_DEVICES` hides every NVIDIA GPU. |
| `unsupported` | The device lacks a required capability. |
| `driver_error` | Runtime initialization failed. For CUDA, check the NVIDIA driver before changing the wheel. |
| `ready` | Supported array operations can run now. |

## How can I check a graph without running it?

Call `nv.validate(*outputs)`. It checks recorded errors and pending CUDA constraints without starting the computation. A ready CUDA device can still reject an operation, dtype or reduction axis. CPU and Metal check recorded errors only. Allocation and execution can still fail later.

```python
import numpy as np
import nuvec as nv

x = nv.array([1.0, 2.0])
with nv.guard_host_reads():
    y = np.add(x, x)
    nv.validate(y)
    assert not y.is_evaluated
    host = y.numpy()
np.testing.assert_array_equal(host, [2.0, 4.0])
```

The guard catches implicit conversions such as `np.asarray(y)` and scalar truth tests such as `if score:`. Use `y.numpy()` or `score.item()` when you intend to read values. The guard follows the current Python context and restores the previous setting on exit. Explicit reads and supported lazy NumPy operations still work. It does not intercept every internal data transfer.

### Can I check CUDA compatibility without an NVIDIA driver?

Development builds include `nv.cuda_profile`. Inspect the pending graph before reading the result.

```python
import nuvec as nv

with nv.device("cpu"):
    x = nv.array([[1, 2], [3, 4]], dtype=nv.float32)
    y = x @ x
    assert nv.cuda_profile(y).status == "candidate"
    report = nv.cuda_profile(nv.sin(y))
    assert report.code == "unsupported_operation"
    print(report.operation, report.remedy)
    assert not y.is_evaluated
```

The [three profile statuses](@/docs/gpu.md#can-i-inspect-cuda-operations-on-a-cpu-machine) describe the recorded operations under default settings. A CPU expression can expand differently on CUDA. Check the actual GPU with `python -m nuvec --check cuda`.

Use `nv.cuda_support(y)` to check the [host and release](@/docs/gpu.md#how-do-i-require-qualified-cuda-execution). To require qualification, call `nv.eval_qualified_cuda(y)`. It rechecks before dispatch and raises `RuntimeError` on refusal. A refusal leaves `y` pending.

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

Functions passed to differentiation and vectorization transforms take positional arrays and return one array. Use `argnums=(0, 1)` to differentiate two inputs, `in_axes=(0, None)` to share the second input across a batch, and `nv.jvp` or `nv.vjp` for directional derivatives. Use nuvec operations inside a transform. Converting a live tracer to NumPy raises an error.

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

Compile pure functions. The runtime can reuse a traced graph for the same input signature and stream, so Python side effects may execute only once. Pass changing values as arguments. The default device is Metal when available and CPU otherwise.

## How do I compile a loss and its gradients?

Wrap `nv.value_and_grad` in `nv.compile`. The compiled call returns lazy arrays. Evaluate the outputs together to share the graph.

```python
import nuvec as nv

def loss(x, weights):
    return (x * weights).sum()

step = nv.compile(nv.value_and_grad(loss, argnums=(0, 1)))
with nv.device("cpu"):
    x = nv.array([1., 2., 3.])
    w = nv.array([2., 3., 4.])
    value, (dx, dw) = step(x, w)
    nv.eval(value, dx, dw)
    assert value.item() == 20
    assert dx.tolist() == w.tolist()
    assert dw.tolist() == x.tolist()
```

Return an array or a nonempty plain tuple of arrays, nested up to 32 levels. If an error names `output[1][0]`, inspect the first element of the second result. Replace lists with tuples and move Python metadata outside the compiled function.

### How do I wait for all gradients?

Use `result = step(x, w)`, then `nv.validate(result)` to check and `nv.eval(result)` to wait. Both accept arrays, packed weights and nested nonempty plain tuples. The structure stays intact. Only read `result[0].item()` when you need the loss on the host.

An error at `args[1][0]` points to the first child of the second argument. Move unrelated metadata outside the result. The traversal accepts up to 32 tuple levels. Calls containing tuples or packed weights can expand to 65,536 arrays. Each packed weight counts as three arrays and adds no tuple depth. Structure errors occur before submission. A later execution failure can leave some work complete.

To [compare eager and compiled execution](@/docs/benchmarks.md#when-does-compiling-a-gradient-help), time a fresh step through completion. Keep input creation, the first trace, warmed calls and host export separate. Repeated evaluation of the same completed object measures a different operation.

## Why does my function trace again?

Call `cache_info()` on the compiled function. Changing a shape, dtype or default stream can require a new trace. Changing array values alone reuses a matching signature.

```python
import nuvec as nv

@nv.compile(cache_capacity=2)
def square(x):
    return x * x

for n in (1, 2, 1, 3):
    square(nv.ones(n)).eval()

info = square.cache_info()
assert (info.hits, info.misses, info.evictions) == (1, 3, 1)
assert info.currsize == info.maxsize == 2
```

The default keeps 64 signatures per function and evicts the least recently used. A capacity of zero disables retention. A miss counts even when tracing fails. Calls inside an active transform with tracer inputs bypass the cache. Reading the counters leaves pending work alone.

If misses and evictions rise together, compare the same inputs with a larger capacity and check process memory. Count entries separately from bytes. From a checkout with nuvec installed, run `python python/benchmarks/compile_cache.py --device cpu --shapes 65 --capacity 64` and repeat with capacity 65. The timer includes evaluation and excludes NumPy export.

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

Printing an array shows shape, dtype, device and evaluation state without reading its values. Use `.eval()` to finish work, `.item()` for a single element and `.numpy()` for a writable independent snapshot. NumPy takes ownership of the Rust buffer. Contiguous CUDA exports copy directly into that buffer and wait for completion. Requests for a no-copy NumPy view fail explicitly.

## Can I import a CPU tensor through DLPack?

Use NumPy as a bridge for a trusted CPU producer. NumPy can share the original storage. Nuvec copies the values when constructing the array, so later mutations stay with the producer.

```python
import numpy as np
import nuvec as nv

source = np.arange(6, dtype=np.float32)[::2]
x = nv.array(np.from_dlpack(source))
source[0] = 99
assert x.tolist() == [0, 2, 4]
```

This path requires a dtype supported by both libraries. For GPU tensors, explicitly copy to CPU with the producer first.

## How do I reuse a NumPy output buffer?

Pass `out=` when a loop writes successive results to the same host array. The call waits for completion and returns that array. Each write replaces its contents.

```python
import numpy as np
import nuvec as nv

w = nv.array([[2.0], [1.0]])
out = np.empty((1, 1), dtype=np.float32)
for row in ([[1.0, 2.0]], [[3.0, 4.0]]):
    scores = nv.array(row) @ w
    scores.numpy(out=out)
    print(out[0, 0])  # 4.0, then 10.0
```

Use a writable, aligned, C-contiguous array with the exact shape and native dtype. Give the call exclusive access to the destination and its views until it returns. If a device transfer fails, discard the contents. Use `scores.numpy()` when each result must survive the next iteration.

For contiguous CUDA results, exporting float16 or bfloat16 directly moves two bytes per element. Widening to float32 first doubles the transfer. Boolean and complex exports use a temporary snapshot.

## How do I use bfloat16 in Python?

Run `python -m pip install "nuvec[bf16]"`. For a local wheel, append `[bf16]` to the wheel path. The extra supplies [ml-dtypes](https://github.com/jax-ml/ml_dtypes) for NumPy interoperability. Nuvec stores BF16 values in two bytes and runs `astype` on the selected backend. Rust applications need no Python packages.

```python
import nuvec as nv

x = nv.array([1.0, 2.0, 3.0])
y = x.astype(nv.bfloat16)
assert y.nbytes == 6
assert y.numpy().dtype == nv.bfloat16
```

Use `x.astype("bfloat16")` for the same lazy conversion. On CPU and Metal, explicit float32 casts round to nearest with ties to even. Importing an existing BF16 NumPy array preserves the stored bits. The exported array is a writable copy with dtype `ml_dtypes.bfloat16`. Use `nv.bfloat16` to avoid relying on NumPy’s global dtype aliases. Numeric `uint16` arrays remain integers.

Check an installed wheel with `python -m nuvec --check cpu --workload bf16 --json`. Substitute `metal` on Apple Silicon. The check compares six stored results, including subnormal values and rounding ties. A `dependency` failure means the provider is missing or incompatible. Check for a local `ml_dtypes.py` shadowing the package and run `python -m pip check`. Use a trusted environment. The provider runs native code in your Python process.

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

To measure the predicate, selection and readback together, run `python python/benchmarks/masked_select.py cpu` or replace `cpu` with `metal` on macOS. The default keeps up to 4,096 matches. Compare `--mode exact` and `--mode host` for all matches. The latter transfers the whole mask to NumPy. Large masks on Metal use parallel block scans. To test a partial block or a sparse selection, add `--length 1048589 --threshold 3.5`. The fixed mode pads if fewer than 4,096 entries match. Each process checks the selected values against NumPy, discards two warm-ups and reports the median of ten calls and peak process memory.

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

NumPy operation dispatch does not support `out=`, masked ufunc writes or explicit reduction dtypes. Use [`array.numpy(out=dst)`](#how-do-i-reuse-a-numpy-output-buffer) for host export. Cast before reducing with `x.astype(nv.float64)`. Unsupported NumPy operations using either dispatch protocol raise `TypeError` on nuvec arrays. Calls such as `np.asarray(x)` explicitly request host conversion. Use `x.numpy()` outside transforms to request an independent writable array.

## Inspect and run a local model

Pass a local directory or a cached repository ID. These calls never download a model. To verify the selected device, run a short request first.

```sh
python -m nuvec --check cpu --model mlx-community/Qwen3-0.6B-4bit --json
```

The check loads the model and generates up to two tokens from the raw prompt `a`. It reports the failing stage without printing the source path or generated text. Exit codes are 0 for success, 1 for unavailable hardware or a failed check, and 2 for invalid arguments. Use `--check metal` on Apple Silicon. With the CUDA build, use `--check cuda` for [Qwen3-0.6B-4bit](@/docs/gpu.md#can-i-run-a-quantized-decoder-on-cuda). Keep loading and generation in the same scope.

```python
import nuvec as nv

with nv.device("cuda"):
    model = nv.lm.LocalModel("mlx-community/Qwen3-0.6B-4bit")
    print(model.generate("The capital of France is", max_tokens=16).text)
```

`inspect` reads metadata only. A `Ready` result describes the local files. Test chat templates and longer contexts with your application inputs.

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
