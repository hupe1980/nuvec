+++
title = "Neural networks"
description = "How to define, train, compile, checkpoint and fine-tune neural networks in Rust with nuvec::nn and nuvec::optimizers, MLX's mlx.nn and mlx.optimizers."
weight = 80
[extra]
group = "Libraries"
+++

`nuvec::nn` and `nuvec::optimizers` follow MLX's `mlx.nn` and `mlx.optimizers`. A model is a plain Rust struct of layers with `#[derive(Module)]`: its parameters are named by the field names, as MLX's (`layers.0.weight`), and the core transforms differentiate it directly, returning gradients of the model's own type.

The [Chronos-2 example](@/docs/forecasting.md#forecast-with-chronos-2) combines linear layers, rotary embeddings and attention over time and related series.

## Modules

```rust
use nuvec::{Array, Result, random, value_and_grad};
use nuvec::optimizers::{Adam, Optimizer};
use nuvec::nn::{Linear, Module, losses, relu};

#[derive(Clone, Module)]
struct Mlp {
    hidden: Linear,
    out: Linear,
}

impl Mlp {
    fn forward(&self, x: &Array) -> Array {
        self.out.forward(&relu(&self.hidden.forward(x)))
    }
}

fn train(x: &Array, y: &Array) -> Result<()> {
    random::seed(0);
    let mut model = Mlp {
        hidden: Linear::new(784, 512),
        out: Linear::new(512, 10),
    };
    let mut opt = Adam::new(1e-3);
    let loss =
        |m: &Mlp| losses::cross_entropy(&m.forward(x), y, losses::Reduction::Mean);
    for _ in 0..100 {
        let (_value, grads) = value_and_grad(loss)(&model)?; // grads: Mlp
        opt.update(&mut model, &grads)?;
    }
    println!("{}", model.display()); // Mlp (407,050 params, 407,050 trainable) ...
    Ok(())
}
fn main() -> Result<()> {
    let x = random::normal([8, 784], nuvec::DType::F32, 0.0, 1.0, None);
    train(&x, &nuvec::array![0u32, 1, 2, 3, 4, 5, 6, 7])
}
```

Write the closure's parameter type (`|m: &Mlp|`): the transforms are generic, so Rust cannot infer it (E0282 otherwise).

## How do I load a named dense layer?

Load the checkpoint once. Each layer shares its arrays with the tensor map. Use an empty prefix for root keys or a dotted path without a trailing dot.

| Language | Read `encoder.fc.weight` and optional `encoder.fc.bias` |
|---|---|
| Rust | `Linear::from_state(&state, "encoder.fc")?` |
| Python | `model.load_weights("model.safetensors")` (MLX's names, such as `encoder.fc.weight`) |
| JavaScript | `nv.nn.Linear.fromWeights(state, "encoder.fc")` |

In Rust, `state` is the `.tensors` field of the result from `nuvec::io::load_safetensors`. A missing weight reports its full name. A missing bias leaves the layer unbiased, even if the file contains a root `bias`.

## Fit a dense layer

`Linear::forward` applies the same weights along the last axis. An input shaped `[batch, length, inputs]` produces `[batch, length, outputs]`. Gradients for shared weights accumulate across all positions.

Use `Linear::from_weights` for explicit parameters. The weight shape is `[outputs, inputs]` and an optional bias has one entry per output. The same example is available in [Python](@/docs/python.md#fit-a-dense-layer) and [JavaScript](@/docs/javascript.md#fit-a-dense-layer).

```rust
use nuvec::{Array, Result, array, value_and_grad_flat};
use nuvec::nn::Linear;
use nuvec::nn::losses::{Reduction, mse_loss};

fn main() -> Result<()> {
    let x = array![[0.], [2.]];
    let target = array![[1.], [3.]];
    let loss = |args: &[Array]| {
        let layer = Linear::from_weights(args[0].clone(), Some(args[1].clone()))?;
        mse_loss(&layer.forward(&x), &target, Reduction::Mean).check()
    };
    let params = [array![[0.]], array![0.]];
    let (value, g) = value_and_grad_flat(loss, &[0, 1])(&params)?;
    let next = [&params[0] - &g[0] * 0.125, &params[1] - &g[1] * 0.125];
    assert_eq!(value.item::<f32>()?, 5.);
    assert_eq!(loss(&next)?.item::<f32>()?, 0.625);
    Ok(())
}
```

`mse_loss` takes equal shapes and a `Reduction` (MLX's default is the mean); like every loss it returns an array, and `check()` turns a shape mismatch into an error.

## Load packed layers by name

Run the four-bit classifier from the repository root. Choose one device.

```sh
cargo run -p nuvec --example digits -- cpu
cargo run -p nuvec --example digits -- metal
cargo run -p nuvec --features cuda --example digits -- cuda
```

The example reads the bundled weights and 1,797 labelled digits. Expect **1,701 correct**. It prints the first three predictions, including a two mistaken for an eight. Metal requires Apple Silicon. The CUDA example ran on NVIDIA A40 and L4. See [CUDA setup](@/docs/gpu.md#does-nuvec-support-cuda) for Linux.

To use the [checkpoint](@/docs/first-prediction.md#rust) in your own program, load it once and share its arrays across layers.

```rust,no_run
use nuvec::{Array, Quant, Result, io::load_safetensors};
use nuvec::nn::{QuantizedLinear, relu};

fn main() -> Result<()> {
    let state = load_safetensors("classifier.safetensors")?.tensors;
    let quant = Quant::affine(64, 4);
    let hidden = QuantizedLinear::from_state(&state, "hidden", quant)?;
    let digits = QuantizedLinear::from_state(&state, "digits", quant)?;
    let x = Array::from_slice(&[0.0f32; 64], [1, 64]);
    let scores = digits.forward(&relu(&hidden.forward(&x)));
    println!("{:?}", scores.to_vec::<f32>()?);
    Ok(())
}
```

Use the checkpoint’s group size and bit width. The prefix selects exact keys such as `hidden.weight`. Pass `""` for root keys. Affine `biases` are per-group offsets. The optional `bias` has one value per output. If you already have a `Quantized` value, use `QuantizedLinear::from_weights(packed, bias)`.

## How do I normalize a sequence?

`LayerNorm::new(features)` centers each token and scales it using the population variance. `RmsNorm::new(features)` uses the mean square without centering. Both normalize the last axis and default to `eps = 1e-5`.

For checkpoint parameters, use `nuvec::fast::layer_norm(&x, &weight, &bias, eps)` or `nuvec::fast::rms_norm(&x, &weight, eps)`. Keep one scale and optional shift per feature. See the residual examples in [Python](@/docs/python.md#fit-a-dense-layer) and [JavaScript](@/docs/javascript.md#how-do-i-normalize-a-sequence).

## How do I share attention heads?

Use `[batch, heads, length, width]` tensors. Four query heads and two key/value heads give each consecutive pair of queries a shared key/value head. With causal masking, the last query sees every key. An empty row contributes zero to the output and gradients.

Use `nuvec::fast::scaled_dot_product_attention` with `AttentionOptions::causal()` in Rust, `nv.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")` in Python or [JavaScript attention](@/docs/javascript.md#how-do-i-run-causal-attention).

To [split and merge heads](@/docs/javascript.md#how-do-i-split-and-merge-attention-heads), reshape each projection from `[batch, tokens, features]` to `[batch, tokens, heads, width]`, then exchange the middle axes. Undo the exchange before flattening the features. Reshaping alone would mix tokens. For JavaScript self-attention, pass the same input tensor to all three projections. Use equal head widths. The number of key and value heads must divide the query head count. Finish the block with a [GELU layer](@/docs/javascript.md#how-do-i-add-a-transformer-feed-forward-layer) or a [SwiGLU layer](@/docs/javascript.md#how-do-i-use-swiglu) before evaluating it.

## How do I cache attention keys and values?

Create one `AttentionCache` per layer and request. Pass only the projections for new tokens. With zero queries and keys, attention averages the visible values. Here the second token sees both 2 and 6.

```rust
use nuvec::{Array, DType, Result, ops};
use nuvec::nn::AttentionCache;

fn main() -> Result<()> {
    let mut cache = AttentionCache::new(8)?;
    let q = ops::zeros([1, 4, 1, 64], DType::F32);
    let k = ops::zeros([1, 2, 1, 64], DType::F32);
    for value in [2.0_f32, 6.0] {
        let v = Array::from_slice(&[value; 128], [1, 2, 1, 64]);
        let y = cache.attend(&q, &k, &v)?;
        println!("{}", y.to_vec::<f32>()?[0]); // 2, then 4
    }
    cache.truncate(1)?;
    assert_eq!(cache.len(), 1);
    Ok(())
}
```

Inputs are float32 `[batch, heads, new_tokens, width]` on one stream. Rotate new queries and keys at `cache.len()` before calling `attend` when the model uses RoPE. The call evaluates causal attention synchronously with a scale of `1 / sqrt(width)`. It returns only the new rows on the input device.

The first append allocates two buffers totaling `8 × batch × KV heads × capacity × width` bytes. Clearing resets the length and retains the storage. Drop the cache to release its buffers. [Python example](@/docs/python.md#run-attention)

## Fields and attributes

```rust
use nuvec::{Array, Param};
use nuvec::nn::{Linear, Module, RmsNorm};

#[derive(Clone, Module)]
struct Attention {
    q_proj: Linear,                        // a submodule: q_proj.weight, q_proj.bias
    #[tree(rename = "q_norm")] qn: Option<RmsNorm>, // `None` contributes nothing
    #[tree(skip)] heads: i32,              // configuration, hashed into the structure
    #[tree(skip)] freqs: Array,            // a computed constant: not saved, not loaded
    #[tree(buffer)] running_mean: Array,   // saved and loaded, never trained
    gate: Param,                           // a raw parameter
}
```

- A field typed `Array` needs a role: `Param` (a parameter), `#[tree(buffer)]` or `#[tree(skip)]`; the derive rejects a bare one. The check is syntactic (a type alias of `Array` is not caught).
- A `#[tree(skip)]` field must be `Static` (numbers, strings, `#[derive(Static)]` types): its value is part of the model's structure, so a compiled step retraces when it changes. `#[tree(skip, static_unchecked)]` opts out (the value is then baked into compiled traces).
- Enums work as modules: a newtype variant is transparent (`Dense(Linear)` names `weight`), `#[tree(rename = "self_attn")]` adds a segment. There are no trait-object fields: use an enum of the concrete layers.
- Generated code names only `::nuvec::__derive`; a crate that depends on `nuvec_core` alone writes `#[tree(crate = "nuvec_core")]`.

## Using a model

- Names and counts: `parameters()`, `trainable_parameters()`, `num_params()`, `num_trainable()`, `summary()` (a table of path, shape, dtype, trainable, bytes) and `display()` (the nested modules with their counts).
- Freezing by path: `model.freeze(|_| true)`, then `model.unfreeze(|p| p.contains("lora_"))`; both return how many parameters changed. Quantized weights are buffers and never become trainable.
- `model.train(false)` switches every dropout and batch-norm layer to evaluation mode (`train(true)` back; `training()` reads it).
- Weights by name: `load_weights(path_or_named_arrays)` is strict and reports every missing, unknown and mismatched name in one error, leaving the model unchanged; `load_weights_partial` ignores unknown names; `save_weights(path)` writes MLX-compatible safetensors (`save_trainable` only the trainable leaves).
- `map_modules::<T>(filter, f)` edits or replaces every submodule of type `T` whose path matches (applying LoRA, say).

## Layers

Constructors take no `bool` and return no `Result`; initialisation draws MLX's values for a seed.

- `Linear::new(i, o)` (`.without_bias()`), `QuantizedLinear::from_linear(&l)` (MLX's affine 64/4; `from_linear_with(&l, Quant::affine(32, 8))` or `QuantMode::Mxfp4`), `Embedding::new(n, d)`, `QuantizedEmbedding::from_embedding(&e)`;
- `RmsNorm::new(d).eps(e)`, `LayerNorm::new(d).eps(e).affine(false)` / `.without_bias()` and `Rope::new(d).traditional().base(b).scale(s)` on the fused kernels;
- `LoraLinear::from_base(base, rank)` over a full-precision or quantized base layer (LoRA and QLoRA), with `.scale(s)`, `.dropout(p)`, `.rslora()` and `.dora()` (DoRA, mlx-lm's `DoRALinear`). Its backward pass keeps the input in its own dtype and computes the adapters' gradients before moving on, so a LoRA layer keeps only its input;
- `Conv1d`, `Conv2d` and `Conv3d` (`::new(in, out, kernel)` or `::grouped(…, groups)`, then `.stride(s)`, `.padding(p)`, `.dilation(d)`, `.without_bias()`), and `ConvTranspose1d`/`2d`/`3d` (also `.output_padding(p)`), as MLX's `nn.Conv*` and `nn.ConvTranspose*`, channels last;
- `MaxPool1d`/`2d`/`3d` and `AvgPool1d`/`2d`/`3d` (`::new(kernel)`, `.stride(s)`, `.padding(p)`), as MLX's: max pooling pads with `-∞`, average pooling with zeros that count;
- `GroupNorm::new(groups, d)` (`.pytorch_compatible()`), `InstanceNorm::new(d)` (`.affine(true)`) and `BatchNorm::new(d)` (`.momentum(m)`, `.without_running_stats()`), as MLX's. `BatchNorm::forward(&mut self, x)` updates the running statistics in training mode; `normalize(&self, x)` leaves them alone, for use inside a gradient function;
- `MultiHeadAttention::new(dims, heads)` (`with_options` for other input sizes and biases; `create_additive_causal_mask(n, dtype)`) on the fused attention kernel, and `TransformerEncoderLayer`, `TransformerEncoder`, `TransformerDecoderLayer`, `TransformerDecoder` and `Transformer` with `TransformerOptions` (`mlp_dims`, `dropout`, `activation`, `norm_first`, `checkpoint`);
- `Rnn::new(input, hidden)` (`.nonlinearity(relu)`), `Gru` and `Lstm` (`.without_bias()`), with MLX's weight names (`Wxh`, `Wx`, `bhn`, …);
- `Upsample::new(scale, UpsampleMode::Linear)` (or `per_axis(&[sh, sw], mode)`, `.align_corners()`, `.antialias()`), and the functions `upsample_nearest`, `upsample_linear` and `upsample_cubic`;
- `Bilinear::new(in1, in2, out)`, `Identity`, `SinusoidalPositionalEncoding::new(d)` and `Alibi` (`slopes`, `matrix`);
- `Dropout::new(p)`, `Dropout2d::new(p)` and `Dropout3d::new(p)` (whole channels), as MLX's;
- activations, as MLX's `nn` (its formulas, bit for bit): `relu`, `relu2`, `relu6`, `leaky_relu`, `prelu`, `elu`, `selu`, `celu`, `silu`, `gelu`, `gelu_approx`, `gelu_fast_approx`, `softplus`, `softsign`, `softshrink`, `hard_shrink`, `hard_tanh`, `hardswish`, `mish`, `log_sigmoid`, `log_softmax`, `softmin`, `glu`, `step`, and the fused `swiglu` (its backward pass keeps only its two inputs).

## Losses and optimizers

- `losses::cross_entropy` with mean, sum or no reduction, on the fused kernel for class indices on the GPU. Targets are class indices or probabilities; `cross_entropy_with` adds class weights, the class axis and label smoothing (`CrossEntropyOptions`).
- MLX's other losses: `binary_cross_entropy` (logits or probabilities, optional weights), `l1_loss`, `nll_loss`, `gaussian_nll_loss`, `kl_div_loss`, `smooth_l1_loss`, `triplet_loss` (`TripletOptions`), `hinge_loss`, `huber_loss`, `log_cosh_loss`, `cosine_similarity_loss` and `margin_ranking_loss`. Each takes a `Reduction`; mismatched shapes give a failed array.
- `losses::linear_cross_entropy(h, targets, weights, head, reduction)`: the cross entropy of an output head without its `[N, vocab]` logits ([`fast::linear_cross_entropy`](@/docs/kernels.md), row chunks whose hidden-state gradient comes from the same pass).
- `optim`: `Sgd` (momentum, `.nesterov()`, weight decay), `Adam` (`.betas`, `.eps`, `.bias_correction()`), `AdamW` (MLX's default decay 0.01), `Lion`, `Muon`, `Adafactor` (MLX's: factored second moments, relative step, update clipping), `RmsProp`, `Adagrad`, `AdaDelta` and `Adamax`. `opt.update(&mut model, &grads)` updates the trainable leaves from a gradient tree of the model's type.
- The optimizer's state is a tree: `step`, `learning_rate` (0-D arrays, as MLX's `optimizer.state`) and the slots by parameter path (`slots.layers.0.weight.m`). Freezing or unfreezing never moves or resets state. `opt.init(&model)` creates it up front; `set_learning_rate(lr)` writes the rate. `Box<dyn Optimizer>` works.
- Parameter groups (MLX's `MultiOptimizer`): `MultiOptimizer::new(Sgd::new(1e-2)).group(|p| p.contains("lora_a"), Adam::new(1e-3))`; the first matching group wins.
- Learning-rate schedules: exponential, step and cosine decay, linear warm-up, and joined schedules, as float32 functions of the step array.
- `clip_grad_norm(&grads, max_norm)` returns the clipped gradient tree and the total norm, both computed in float32.

## A compiled training step

`compile_mut` compiles the whole step (forward, gradients, update) with the model and the optimizer as its state, as MLX's `mx.compile(step, inputs=state, outputs=state)`:

```rust
use nuvec::{Array, Result, array, compile_mut, random, value_and_grad};
use nuvec::nn::losses::{Reduction, cross_entropy};
use nuvec::optimizers::{Optimizer, Sgd};
use nuvec::nn::{Linear, Module};

#[derive(Clone, Module)]
struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    fn forward(&self, x: &Array) -> Array {
        let mut h = x.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h);
            if i + 1 < self.layers.len() {
                h = nuvec::nn::relu(&h);
            }
        }
        h
    }
}

fn main() -> Result<()> {
    random::seed(0);
    let mut state = (
        Mlp {
            layers: vec![Linear::new(4, 8), Linear::new(8, 3)],
        },
        Sgd::new(0.1),
    );
    state.1.init(&state.0);
    let step = compile_mut(|(model, opt): &mut (Mlp, Sgd), (x, y): &(Array, Array)| {
        let loss_fn = |m: &Mlp| cross_entropy(&m.forward(x), y, Reduction::Mean);
        let (loss, grads) = value_and_grad(loss_fn)(model)?;
        opt.update(model, &grads)?;
        Ok(loss)
    });
    let x = random::normal([4, 4], nuvec::DType::F32, 0.0, 1.0, None);
    let batch = (x, array![0u32, 1, 2, 0]);
    for _ in 0..10 {
        let _loss = step(&mut state, &batch)?; // traces once, then replays
    }
    Ok(())
}
```

The step traces once: the learning rate and step counter are arrays in the optimizer's state, and dropout inside draws fresh masks every call (the random key is threaded through). Switching `train(false)`, freezing a layer or changing a hyperparameter retraces once.

## Checkpoints

A whole run, model and optimizer, saves and resumes by path in two lines:

```rust,no_run
use nuvec::Result;
use nuvec::optimizers::{Adam, Optimizer};
use nuvec::nn::{Linear, Module};
fn main() -> Result<()> {
    let mut state = (Linear::new(4, 2), Adam::new(1e-3));
    nuvec::save("run.safetensors", &state)?;
    // ... later, in a fresh process:
    state.1.init(&state.0);
    nuvec::load_into("run.safetensors", &mut state)?;
    Ok(())
}
```

`save_weights` writes only the model (MLX's `save_weights`; MLX loads it), `save_trainable` only what is trained (an adapter). For LoRA on LLMs, `nuvec::lm::lora::linear_to_lora_layers` replaces projections by path and `save_adapters`/`load_adapters` read and write mlx-lm's adapter directories.

Results match MLX's layers, losses (values and gradients), optimizers and dropout masks on recorded fixtures.

## How do I train on MNIST?

On Apple Silicon, run `just mnist --epochs 3` from the checkout. The command downloads four IDX files into `target/mnist`, checks their SHA-256 values and compares eager and compiled training with MLX. Each run uses the epoch number as the shuffle seed. Validation covers all 10,000 test images. The reported median excludes the first epoch when more than one epoch runs.

To train with local uncompressed IDX files on CPU, use the [Rust example](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/examples/mnist.rs).

```sh
cargo run --release -p nuvec --example mnist -- target/mnist --cpu --epochs 3
```

The example normalizes the images once, then [batches images and labels together](@/docs/io.md#how-do-i-batch-training-arrays). A batch size of 256 gives 234 full steps and one final step with 96 images.

## How do I resume MNIST training?

Use the same IDX files, build, device and execution mode. This example stops one batch before the end of the first epoch. The next process trains on the last 96 images, completes epoch two and exports the model.

```sh
cargo build --release -p nuvec --example mnist
mnist=target/release/examples/mnist
"$mnist" --cpu --compile --epochs 2 --stop-after 234 --checkpoint run.safetensors
"$mnist" --cpu --compile --epochs 2 --resume run.safetensors --export weights.safetensors
"$mnist" --cpu --evaluate weights.safetensors
```

Compare the final two `predictions` hashes. Each covers all 10,000 test decisions. For Metal on Apple Silicon, omit `--cpu` from all three calls.

The default optimizer is SGD. Use `--adam` for an uninterrupted Adam run. Checkpoint, resume and export also select Adam with synchronous shuffled inputs. Both `--stop-after` and `--epochs` count from the start of training.

- `--checkpoint` saves once at the requested stop or end of training. Include it again on resume to update the save.
- `--resume` restores the weights, Adam moments, step and next batch. It checks the dataset digest and run settings before applying the state.
- `--export` writes only model weights. Choose a separate file for inference.

## How do I stream MNIST from NumPy?

Use `--input npy` to read images and labels in file order. Add one batch of read-ahead with `--input npy-prefetch`. Both modes keep the test set in memory.

After `just mnist` verifies the IDX files, run this once from the checkout with NumPy installed. It creates two C-order uint8 files without overwriting existing files.

```python
from pathlib import Path
import numpy as np

data = Path("target/mnist")
images = np.fromfile(data / "train-images-idx3-ubyte", dtype="u1", offset=16)
labels = np.fromfile(data / "train-labels-idx1-ubyte", dtype="u1", offset=8)
with (data / "train-images.npy").open("xb") as x, (data / "train-labels.npy").open("xb") as y:
    np.save(x, images.reshape(-1, 28, 28))
    np.save(y, labels)
```

Compare the same row order across all three runs. The ordered control uses resident IDX arrays.

```sh
for mode in ordered npy npy-prefetch; do
    cargo run --release -p nuvec --example mnist -- target/mnist --input "$mode" --compile --async --epochs 5
done
```

Each full batch contains 200,960 raw bytes. Prefetch allows one more batch while the current step runs. Device work and model state consume additional memory. Compare `epoch_seconds` for completed training and validation. `input_seconds` measures time the training thread spends obtaining and preparing batches, including any wait for the reader.

## How do I train on NumPy files larger than RAM?

The `stream_regression` example fits a linear model in one pass. Supply C-order float32 features shaped `[N, D]` and targets shaped `[N, 1]` in the same row order. Standardize the features and center the targets. The example uses a fixed learning rate of 0.125 and no intercept.

```sh
cargo run --release -p nuvec --example stream_regression -- features.npy targets.npy
```

[Adaptive batches](@/docs/io.md#how-do-i-read-numpy-files-larger-than-memory) cap each step at 4,096 rows and 16 MiB of raw input across both files. With 1,024 features and one target, each full step uses 4,092 rows. The last update uses the actual remaining row count. The command prints completed rows, steps and coefficients.

## Find a training workload that fits

Look up a measured batch size and sequence length before loading the model. The report shows the allocator peak, spare bytes, supervised tokens per second and loss for the selected setting.

```sh
just training-capacity --select site/static/experiments/training-capacity-m4-pro.json --budget 6GiB
```

To calibrate the cached Qwen3-0.6B-4bit checkpoint on your Mac, run `just training-capacity --budget 6GiB --out target/capacity.json`. Use `--replay target/capacity.json --budget 6GiB` to repeat the selected workload.

## Calibrate a routed adapter on your own text

Pass a local UTF-8 file with at least four times the longest requested row length in tokens. This command adapts the last transformer block of a four-bit Qwen3-30B-A3B checkpoint.

```sh
just training-capacity --model mlx-community/Qwen3-30B-A3B-4bit \
  --corpus corpus.txt --num-layers 1 --lengths 128,256,512 --budget 18GiB --out target/moe.json
just training-capacity --select target/moe.json --budget 18GiB
just training-capacity --replay target/moe.json --corpus corpus.txt --budget 18GiB
```

On a 48 GiB M4 Pro, four 512-token rows with checkpointing off used 17.16 GiB and reached 660 supervised tokens/s. This measurement includes mapped weights in the training budget. Other models, layer counts and sequence lengths need their own calibration. [Measured recipe](../../experiments/moe-grouped-training-512-m4-pro.json)

## Compare an adapter with its base

Put one JSON object per line in `data/test.jsonl`, such as `{"text":"fn main() {}"}`. Point `model` at the local checkpoint and `adapter` at its saved adapter directory.

```sh
nuvec lora \
  --model "$model" --test --data data --adapter-path "$adapter" --compare-base --test-batches -1
```

The `COMPARE` record gives the target count, both losses and the signed change in nats per target. A negative change favors the adapter. To score exact token IDs, replace `--data data --test-batches -1` with `--token-batch rows.json --max-seq-length 512`. Each row needs at least two IDs.

From a checkout, `just adapter-quality` displays the recorded comparison. To repeat it with the pinned checkpoint cached locally and keep the trained factors, use a fresh output directory.

```sh
just adapter-quality collect --bundle target/my-adapter
just adapter-quality check target/my-adapter/report.json
```

Pass `target/my-adapter` directly to the [generation example](@/docs/llm.md#generate-with-a-saved-adapter).

### How do I score Rust completions?

`just rust-completions` shows the six-task Rust evaluation; `just adapter-transfer` checks Rust-expression answers against private test vectors. Both need Node.js and the `wasm32-unknown-unknown` target.

```sh
rustup target add wasm32-unknown-unknown
just rust-completions check --rescore        # re-execute the recorded answers
just adapter-transfer self-test              # 60 public expressions, offline, no model
just adapter-transfer power 60               # paired-comparison power for 60 tasks
just adapter-transfer preflight manifest.json --sha256 "$MANIFEST_SHA" \
  --training training.json --vectors private.json
just adapter-transfer check manifest.json --sha256 "$MANIFEST_SHA" \
  --training training.json --vectors private.json \
  --answers answers.json --answers-sha256 "$ANSWERS_SHA"
```

The manifest pins the SHA-256 of the training inventory, the private vectors and `scripts/training/rust_completion_quality.py`; `scripts/tests/training/test_adapter_transfer.py` shows every JSON field. The answer file has one `observations` record (`id`, `arm`, `text`, `status`) per case and arm (`base`, `source`, `task`); the checker re-runs each status before pairing results. Preflight rejects public self-test cases and prompts that match them after normalization. [Recorded pilot](../../experiments/moe-adapter-transfer-pilot-m4-pro.json): `just adapter-transfer pilot`.
