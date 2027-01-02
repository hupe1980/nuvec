+++
title = "Graph compilation and kernel fusion"
description = "How nuvec's compile traces a Rust function once per input signature, replays the graph and fuses element-wise chains into GPU kernels."
weight = 40
[extra]
group = "Core"
+++

`compile` (MLX's `mx.compile`) speeds up a function you call repeatedly: the first call traces it, later calls with the same input signature replay the simplified graph, and on a GPU element-wise chains fuse into one kernel. The signature includes tree paths, node kinds, static fields, shapes, dtypes, the default stream and `with_row_exact`.

The compiler removes redundant views and conversions, merges equal scalar constants and computes repeated expressions once.

Each replay creates fresh lazy outputs, so you can keep a previous prediction while running the next batch.

To measure a cache hit, warm up once with the same signature. Time the call alone for graph construction. Include `nuvec::eval(&outputs)?` for completed execution. A host read also includes the cost of transferring results.

On Metal and CUDA, eligible element-wise chains **fuse** into one generated kernel, which can return several outputs. Scalar constants become literals. On Metal, fused kernels use fast math, as in MLX: `power` can differ in the low bits, and `remainder` and `arctan2` at infinities and negative zero. CUDA also [fuses chains outside `compile`](@/docs/cuda.md#does-nuvec-fuse-kernels-on-cuda).

```rust
use nuvec::compile;
use nuvec::prelude::*;

fn main() -> Result<()> {
    let (x, x2) = (array![1.0, 2.0], array![3.0, 4.0]);
    let f = compile(|x: &Array| x.multiply(x) + 1.0); // one kernel
    let y = f(&x)?; // traced on first use
    let z = f(&x2)?; // same signature: replayed
    assert_eq!(y.to_vec::<f32>()?, [2.0, 5.0]);
    assert_eq!(z.to_vec::<f32>()?, [10.0, 17.0]);
    Ok(())
}
```

The function takes and returns a tree (an array, a tuple, a struct), directly or as a `Result`, and may borrow locals. Annotate its parameter (`|x: &Array|`). `compile_flat` is the positional form over `&[Array]`.

## Compiled training steps

`compile_mut` compiles a stateful step, as MLX's `mx.compile(step, inputs=state, outputs=state)`: the state (typically `(model, optimizer)`) is a tree whose leaves are inputs and outputs of the trace.

```rust
use nuvec::{Array, Result, array, compile_mut, value_and_grad};

fn main() -> Result<()> {
    let step = compile_mut(|w: &mut Array, (x, y): &(Array, Array)| {
        let loss = |w: &Array| {
            let r = w.multiply(x).subtract(y);
            r.multiply(&r).sum(..)
        };
        let (l, g) = value_and_grad(loss)(w)?;
        *w = w.subtract(g.multiply(0.1));
        Ok(l)
    });
    let mut w = array![0.0];
    for _ in 0..50 {
        let _loss = step(&mut w, &(array![1.0], array![2.0]))?;
    }
    assert!((w.item::<f32>()? - 2.0).abs() < 1e-3);
    Ok(())
}
```

With `nuvec::nn`, the step over `(model, optimizer)` is the whole training step (see the neural-network page). The step traces once: the optimizer's step counter and learning rate are arrays in its state, and random draws inside (dropout) advance the thread's key sequence as an uncompiled call would. Call `opt.init(&model)` before the loop, so the optimizer's state exists before the first trace.

## Static fields and retracing

A tree's structure includes its static fields: `#[tree(skip)]` fields of a `Static` type (a layer's `eps`, an optimizer's betas), the train/eval mode, frozen flags and the active enum variants. Changing any of them retraces once, instead of replaying a stale constant. A step that changes its state's structure on every call (a host counter in a `#[tree(skip)]` field) is an error; make such values arrays, or mark the field `#[tree(skip, static_unchecked)]`, whose value is then baked into the trace.

## Why does my function trace again?

A compiled function keeps 64 signatures by default. If you cycle through four shapes with room for two, every call can evict the trace you need next. Use `FlatProgram` to see which calls reuse a trace.

```rust
use nuvec::{
    Array, DType,
    compile::{FlatProgram, Options},
    ops,
};

fn main() -> nuvec::Result<()> {
    let square =
        FlatProgram::new(Options::default().cache_capacity(2), |xs: &[Array]| {
            Ok((vec![&xs[0] * &xs[0]], ()))
        });
    for n in [1, 2, 1, 3] {
        let (outputs, _) = square.call(&[ops::ones([n], DType::F32)])?;
        outputs[0].eval()?;
    }
    let info = square.cache_info();
    assert_eq!((info.hits, info.misses, info.evictions), (1, 3, 1));
    assert_eq!(info.currsize, 2);
    Ok(())
}
```

If misses and evictions rise together, try a capacity that fits the shapes you reuse. Measure completed calls and [check live memory](@/docs/testing.md#how-do-i-check-memory-after-repeated-requests). A capacity of zero disables retention.

## Shapeless compile

`compile::Options::default().shapeless(true)` (MLX's `shapeless=True`) traces once per input structure, dtypes and ranks, and replays for any shapes of those ranks: an activation compiled this way traces once for every prefill chunk length. Each replay infers the shapes again, and element-wise operations broadcast their operands as the uncompiled ones do, so results equal the shaped compile's bit for bit. `compile::compile_flat_with` takes the same options; `compile_mut` keys its state exactly and its inputs shapelessly.

```rust
use nuvec::compile::Options;
use nuvec::prelude::*;

fn main() -> Result<()> {
    let swiglu = Options::default()
        .shapeless(true)
        .compile(|(g, u): &(Array, Array)| g.multiply(g.sigmoid()).multiply(u));
    for rows in [7, 512, 2048] {
        let g = nuvec::ops::ones([rows, 64], DType::F32);
        swiglu(&(g.clone(), g))?.eval()?;
    }
    Ok(())
}
```

Means, variances and norms count the elements of each call. An axis of length 1 broadcasts, so it is traced apart from longer ones. A function that reshapes, slices, broadcasts to a literal shape, draws random numbers, or uses a custom Metal kernel or attention is traced once per shape, as without the option. As in MLX, Rust code that reads a shape while tracing bakes the first call's value in.

## When it helps

Fusion saves memory traffic when several operations process the same arrays. For example, an Adam step can return the updated parameters and both moments from one kernel. Evaluate the three outputs together to measure the complete update. The first call also pays for tracing and kernel compilation.

[Compare eager and compiled Adam](@/docs/benchmarks.md#which-command-measures-what) at your input size and precision. A lower dispatch count alone cannot predict latency.

## Limits

- The function must not evaluate arrays while it is traced.
- Keep shapes stable in hot loops or use shapeless compilation when the graph supports it.
- Arrays a pure `compile`d function captures, and random numbers drawn inside it, are constants frozen at the trace; `compile_mut` threads the random key instead.
- Products, reductions and attention are not fused; they run as their own kernels.
