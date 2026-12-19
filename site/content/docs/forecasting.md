+++
title = "Regression and forecasting"
description = "Fit a least squares model, check its numerical rank and generate Chronos-2 quantile forecasts."
weight = 85
[extra]
group = "Libraries"
+++

Use least squares when you have a design matrix and want to inspect which coefficients the data identify. The independent Chronos-2 example predicts a distribution from masked history and known future weather.

## Fit a regression

Put observations in rows and features in columns. Pass a vector for one response or put several responses in columns to share one factorization.

```rust
use nuvec::{Array, Result, linalg};

fn main() -> Result<()> {
    let x = Array::from_slice(&[1.0f64, 0.0, 1.0, 1.0, 1.0, 2.0], [3, 2]);
    let y = Array::from_slice(&[1.0f64, 3.0, 3.0, 2.0, 5.0, 1.0], [3, 2]);
    let options = linalg::LeastSquaresOptions {
        require_full_rank: true,
        ..Default::default()
    };
    let fit = linalg::lstsq(&x, &y, options)?;
    assert!(fit.is_full_rank());
    let s = fit.singular_values.to_vec::<f64>()?;
    println!("condition number {}", s[0] / s[1]);
    // Columns of coefficients are [1, 2] and [3, -1].
    println!("{:?}", fit.coefficients.to_vec::<f64>()?);
    println!("{:?}", fit.residuals.to_vec::<f64>()?);
    Ok(())
}
```

| Input | Coefficients | Residual sums of squares |
|---|---|---|
| `[m, n]` and `[m]` | `[n]` | `[1]` |
| `[m, n]` and `[m, k]` | `[n, k]` | `[k]` |

Use `Array::from_slice` to preserve f64 values. The `array!` macro creates f32 arrays from floating literals. Both inputs must be finite f64 arrays with `m >= n > 0` and at least one response. This is an eager CPU call. Read its `Result` directly, outside differentiation, batching and compilation transforms. Use the `accelerate` feature on Apple targets or the portable Rust implementation elsewhere.

### Choose a rank policy

The rank counts singular values strictly above `rcond × largest singular value`. The default relative cutoff is `max(m, n) × f64::EPSILON`. Override it with `rcond: Some(1e-10)`, for example. Values must be finite and in [0, 1]. Feature units affect rank decisions, so choose comparable scales before adjusting the cutoff.

Inspect `fit.singular_values` to see the full spectrum, including discarded directions. This f64 vector of length n is sorted from largest to smallest in the original design units. The solver already needs these values to determine rank. For a full-rank design the ratio of the first to the last gives the 2-norm condition number. A large ratio warns that small input changes can move the coefficients substantially, even when strict mode accepts the fit. At `rcond: Some(1.0)`, every direction is discarded.

The default fit minimizes the coefficient norm in the retained subspace. Duplicating a column splits its coefficient equally. Use `fit.is_full_rank()` when you want to inspect a deficient fit. It compares rank with the number of columns without reading back any arrays. Set `require_full_rank: true` to return an error for a deficient design. Even for a deficient fit, each residual entry measures the squared norm of the corresponding column of `y − x @ coefficients`. A zero design gives zero coefficients and the squared norms of the responses.

At zero cutoff even a weak positive singular value contributes to the fit. For extremely large designs the solver restores the design scale in the divisor before forming each retained coefficient. This avoids an overflowing intermediate quotient when the original coefficient fits in f64.

The solver scales extreme responses independently and accumulates tiny residuals before rounding their squared sum. For example, with a single column [1, 0] and response [1e308, 1e-150], the residual sum is 1e-300. Computing it by subtracting the fitted sum of squares from the total would lose that information.

At extreme scales, floating-point limits still apply. A finite input can still produce a coefficient, singular value or residual sum outside f64 range. Near the upper limit even a small relative rounding error can overflow when squared. The fit returns an error for nonfinite outputs. Rescale your data and retry.

### How do I weight observations?

Pass a finite float64 vector of length `m` to `linalg::weighted_lstsq(&a, &b, &weights, options)`. Weights must be nonnegative and at least one must be positive. The solver scales rows by the square root of the weight as it packs them. Rank and singular values describe the scaled design. Each residual sum is weighted. Zero-weight rows still count toward the default cutoff and must contain finite values.

### Measure a tall fit

```sh
uv run scripts/forecasting/bench_lstsq.py --accelerate
uv run scripts/forecasting/bench_lstsq.py
```

The benchmark uses 34,888 quarter hours starting at 2025-01-01 00:00 UTC and ending at 2025-12-30 10:00 UTC, exclusive. The 285 columns comprise 168 weekday-hour indicators, three temperature powers for each hour, a constant and three temperature powers for each month after January, and a linear trend. For zero-based interval i, temperature is (8 sin(0.117 i) + cos(0.031 i)) / 10 and the response is 20 + sin(0.07 i).

The solver applies QR reflectors to the responses and factors only the small triangular matrix by SVD. This avoids building Q. The benchmark checks the fit against independent SVD residual sums before measuring five forced solves. Each case runs in a fresh process. Peak resident memory includes input creation, library startup and validation.

## Forecast with Chronos-2

For CPU projections on Apple Silicon with Accelerate, keep the input contiguous. Both `x @ w` with contiguous `[K, N]` weights and `x @ w.T` with contiguous `[N, K]` weights can use Accelerate directly. Choose the orientation that matches your checkpoint. This applies to float32 products with more than 16 rows and both K and N at least 128. Smaller row counts keep their existing reduction order. Compare floating forecasts within tolerance when changing kernels.

The fixed example runs all 12 encoder blocks and predicts 21 quantiles. Use Rust for CPU or Metal, or the standard Python wheel for CPU or Metal. Experimental CUDA requires a private wheel.

From a checkout, run the comparison with [uv](https://docs.astral.sh/uv/). The first run downloads the official [amazon/chronos-2 checkpoint](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c) and Python reference dependencies. The Rust example itself reads local safetensors weights and uses no Python.

```sh
uv run scripts/forecasting/chronos2.py --accelerate --output .qualification/forecast
uv run --offline scripts/forecasting/chronos2.py --check .qualification/forecast
```

With `--output`, keep `report.json` alongside the nine raw arrays for a two-device run. It records the release and delivery times, 21 levels, checkpoint and file hashes, FP32 errors, control maxima, warmed timings and peak RSS. The second command rechecks each file, group isolation, response to weather, per-level errors and throughput arithmetic. It uses no model weights. Timings and peak memory remain observations from the original machine. To verify with only NumPy installed, run `python3.12 scripts/forecasting/chronos2.py --check .qualification/forecast`.

On Apple targets, `--accelerate` enables CPU BLAS for dense linear projections. Omit it to measure the portable CPU path. Choose a new output directory to keep the raw arrays, or omit `--output` to use temporary files. Use `--devices cpu` on a machine without Metal. To run just the Rust model with a local copy of the pinned weights, choose a fresh output filename.

```sh
cargo run --release -p nuvec-nn --example chronos2 -- model.safetensors metal predictions.npy
```

### How do I check a Python wheel?

Install NumPy and safetensors alongside [nuvec](@/docs/python.md#how-do-i-install-nuvec-for-python). Pass that environment’s Python interpreter to the comparison. The official pipeline runs separately on CPU. Use a fresh output directory.

```sh
uv run scripts/forecasting/chronos2.py --wheel-python .venv/bin/python --devices cuda --output .qualification/wheel-forecast
uv run --offline scripts/forecasting/chronos2.py --check .qualification/wheel-forecast
```

On Apple Silicon, use `--devices cpu metal`. The wheel determines the build features. Reserve `--accelerate` for Rust builds. A CUDA run writes `wheel-cuda.npy`, two control arrays and `wheel-cuda.stats.json`. The counters bracket the timed requests after warmup. Keep the process records and CUDA stats with the raw files. Schema 2 binds each worker’s raw files, timing boundary, binary digest and hardware to its own run ID. The checker recomputes launch and allocation deltas. Use one visible GPU and ensure `nvidia-smi` is available.

```sh
python scripts/forecasting/chronos2.py --check .qualification/wheel-forecast --require-evidence
```

This offline check needs NumPy. It verifies internal consistency. It cannot authenticate the recorded machine or prove the origin of the files. Omit `--require-evidence` to replay schema 1 numerical results.

To inspect hidden states with a local checkpoint, run the wheel directly. The optional trace exports each block in a separate pass after timing.

```sh
mkdir -p .qualification/trace
.venv/bin/python scripts/forecasting/chronos_forecast.py cuda model.safetensors .qualification/trace --trace
```

The [stage benchmark](@/docs/benchmarks.md#how-do-i-check-group-isolation) isolates embedding, attention and the first block.

### How do I forecast my own delivery window?

Run from the checkout with `PYTHONPATH=scripts`, an installed wheel, NumPy, safetensors and the pinned local checkpoint. This example keeps weights on the selected device across calls.

```python
from pathlib import Path
import nuvec as nv
from chronos_forecast import example_batch, forecast, load

batch = example_batch()
with nv.device("cpu"), nv.guard_host_reads():
    model = load(nv, Path("model.safetensors"))
    result = forecast(model, batch, levels=(0.95, 0.50, 0.05))

print(result.ids, result.delivery_starts[0])
print(result.delivery.shape)  # (2, 3, 96)
upper = result.delivery[0, 0]  # first group, requested 0.95
```

Replace `example_batch()` with a `Batch` from the same module. Keep both rows in `ids` order and supply UTC interval starts at 15-minute spacing.

| Field | Contract |
|---|---|
| `ids`, `release`, `delivery_start` | Two distinct names, the cutoff and a start exactly 14 hours later |
| `history_starts`, `target`, `past_temperature` | 672 starts ending 15 minutes before release and two float32 arrays shaped (2, 672) |
| `future_starts`, `future_temperature`, `weather_issued` | 152 starts from release, a float32 array shaped (2, 152) and an issue time no later than release |

Only target history may contain NaNs. Each 16-step history patch needs an observation. A zero-scale error means a history channel is constant. Check the feed before retrying. The example never substitutes new weather or fills missing targets.

`result.raw` preserves all 21 levels and 152 intervals. `result.delivery` skips the first 56 intervals and follows the requested level order. Use `result.raw_levels` and `result.levels` to identify each axis.

### Which intervals and quantiles are checked?

The [Rust example](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec-nn/examples/chronos2.rs) and wheel use one fixed FP32 workload. Each of two independent groups contains one target and its temperature series. The last 672 history intervals end at the December 30 cutoff. Six consecutive target samples are masked inside a patch. The synthetic weather path uses the unscaled temperature (10 × t) and is assumed known at release. The second target adds one radian to the phase of the sine wave. No future target is visible.

Predict the entire 152-step horizon before selecting delivery. The first 56 intervals bridge the gap to midnight. The last 96 cover December 31. The raw shape is `[2, 1, 21, 152]` in group, target, level and time order.

```python
import numpy as np

raw = np.load(".qualification/forecast/cpu.npy")
delivery = raw[:, 0, :, 56:]
low, median, high = delivery[0, [1, 10, 19]]  # 0.05, 0.50 and 0.95
```

The checker compares all 6,384 raw values with the [official pipeline](https://github.com/amazon-science/chronos-forecasting) on CPU, before any sorting, interpolation or gap removal. It rejects absolute errors above 0.0001. Two extra runs negate the second target or zero the first group's future weather. Each change must affect its own group and leave the other unchanged.

## Reference run

These are observations from December 15, 2026 on an Apple M4 Pro running macOS 27.2.1 and Rust 1.99 release builds on a shared host. Concurrent builds caused substantial timing variation. Use the commands above to measure your own machine. Each peak is the process high-water resident size in decimal MB. It includes setup and mapped pages and cannot isolate Metal memory.

### Tall regression

| Method | Rank | Median ms | Peak MB |
|---|---:|---:|---:|
| Explicit QR and triangular solve, Accelerate | — | 183.75 | 341.74 |
| Least squares, Accelerate | 285 | 107.18 | 265.99 |
| Trend replaced by a duplicate column, Accelerate | 284 | 105.68 | 266.13 |
| Constant temperature of 0.4, Accelerate | 180 | 105.06 | 265.16 |
| MLX 0.32.5 CPU, explicit QR and triangular solve | — | 147.84 | 386.02 |
| Explicit QR and triangular solve, portable | — | 224.75 | 459.08 |
| Least squares, portable | 285 | 197.28 | 266.91 |
| Trend replaced by a duplicate column, portable | 284 | 211.96 | 266.45 |
| Constant temperature of 0.4, portable | 180 | 199.79 | 265.55 |

These measurements include input packing and coefficient readback. The Accelerate full-rank solve ranged from 105.51 to 108.05 ms. The portable solver uses pivoted QR and bidiagonal SVD to preserve rank information. An earlier run under heavy contention reversed the portable timing order. Recheck on your own workload.

The original fit has squared residual sum 17431.0560162. With constant weather the temperature terms collapse into the 168 indicators and 11 month offsets. The trend supplies the remaining independent column.

### Raw forecasts

The run used `chronos-forecasting` 2.3.2 and PyTorch 2.15.0 on CPU with four Torch threads. After one warm-up, each process timed ten batches of two series through FP32 readback. The Rust timing includes generating the synthetic fixture and constructing the graph. The official pipeline starts with prepared inputs. The nuvec wheel includes fixture generation and host preprocessing. Both exclude model loading, output files and the two extra validation runs.

| Engine | Mean ms per batch | Series/s | Peak MB |
|---|---:|---:|---:|
| Official CPU | 115.68 | 17.29 | 858.26 |
| nuvec CPU with Accelerate | 137.88 | 14.50 | 525.86 |
| nuvec Metal | 17.54 | 114.05 | 288.01 |

The largest absolute difference from the official CPU output was 3.815e-6 for the baseline and below 1e-5 across the two perturbations. The maxima below include the gap. Mean absolute errors (MAE) cover delivery only.

| Quantile | CPU max | CPU delivery MAE | Metal max | Metal delivery MAE |
|---:|---:|---:|---:|---:|
| 0.01 | 3.815e-06 | 8.742e-07 | 3.815e-06 | 7.947e-07 |
| 0.05 | 3.815e-06 | 8.643e-07 | 3.815e-06 | 8.047e-07 |
| 0.10 | 3.815e-06 | 8.841e-07 | 3.815e-06 | 8.146e-07 |
| 0.15 | 3.815e-06 | 7.848e-07 | 3.815e-06 | 8.047e-07 |
| 0.20 | 3.815e-06 | 7.848e-07 | 3.815e-06 | 8.444e-07 |
| 0.25 | 3.815e-06 | 7.550e-07 | 3.815e-06 | 7.649e-07 |
| 0.30 | 3.815e-06 | 7.451e-07 | 3.815e-06 | 6.855e-07 |
| 0.35 | 3.815e-06 | 8.543e-07 | 3.815e-06 | 7.749e-07 |
| 0.40 | 3.815e-06 | 7.451e-07 | 3.815e-06 | 7.451e-07 |
| 0.45 | 3.815e-06 | 6.457e-07 | 3.815e-06 | 6.755e-07 |
| 0.50 | 3.815e-06 | 6.954e-07 | 3.815e-06 | 6.457e-07 |
| 0.55 | 3.815e-06 | 7.053e-07 | 3.815e-06 | 7.649e-07 |
| 0.60 | 3.815e-06 | 8.047e-07 | 3.815e-06 | 7.451e-07 |
| 0.65 | 3.815e-06 | 6.755e-07 | 3.815e-06 | 7.153e-07 |
| 0.70 | 3.815e-06 | 7.649e-07 | 3.815e-06 | 7.749e-07 |
| 0.75 | 3.815e-06 | 8.841e-07 | 3.815e-06 | 8.345e-07 |
| 0.80 | 3.815e-06 | 8.742e-07 | 3.815e-06 | 9.040e-07 |
| 0.85 | 1.907e-06 | 9.139e-07 | 1.907e-06 | 8.146e-07 |
| 0.90 | 3.815e-06 | 7.351e-07 | 3.815e-06 | 7.649e-07 |
| 0.95 | 3.815e-06 | 6.755e-07 | 3.815e-06 | 7.947e-07 |
| 0.99 | 3.815e-06 | 7.947e-07 | 3.815e-06 | 8.047e-07 |
