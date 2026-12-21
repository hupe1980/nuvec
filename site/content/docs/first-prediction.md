+++
title = "Your first prediction"
description = "Run a four-bit digit classifier in Rust, Python or JavaScript. Load one Safetensors model, normalize pixels and check predictions against known scores."
weight = 13
[extra]
group = "Start"
+++

Use one small model to classify three handwritten digits on CPU. Choose [Rust](#rust), [Python](#python) or [JavaScript](#javascript). All three should print **0, 1, 8**.

Download [classifier.safetensors](../../adapter/classifier.safetensors) and [test.bin](../../adapter/test.bin) into the directory where you run the program. The code loads the weights once. Each 65-byte record contains an 8 × 8 image followed by its label. Divide the first 64 bytes by 16 to get pixels in [0, 1]. Keep the label out of the model.

| Row | Label | Prediction | Highest score |
|---|---:|---:|---:|
| 0 | 0 | 0 | 20.67557 |
| 1 | 1 | 1 | 10.93365 |
| 2 | 2 | 8 | 4.63806 |

The classifier applies two four-bit projections with a ReLU between them. The ten scores correspond to digits 0 through 9. The highest wins. The third prediction is a real model error. [Inspect more mistakes](@/docs/javascript.md#run-a-four-bit-digit-classifier).

## Rust

In a [Rust project](@/docs/getting-started.md), run `cargo add nuvec`, save this as `src/main.rs` and run `cargo run`.

```rust
use nuvec::{Array, Device, Quantized, io::load_safetensors, with_stream};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    with_stream(Device::cpu(), predict)
}

fn predict() -> Result<(), Box<dyn Error>> {
    let state = load_safetensors("classifier.safetensors")?.tensors;
    let layer = |name: &str| -> Result<_, String> {
        let field = |key| {
            let path = format!("{name}.{key}");
            state.get(&path).cloned().ok_or_else(|| format!("Missing {path}"))
        };
        let q = Quantized::affine(field("weight")?, field("scales")?, field("biases")?, 64, 4);
        let bias = field("bias")?;
        Ok(move |x: &Array| x.quantized_matmul(&q, true).add(&bias))
    };
    let hidden = layer("hidden")?;
    let digits = layer("digits")?;
    let rows = std::fs::read("test.bin")?;
    for index in 0..3 {
        let row = rows.get(65 * index..65 * (index + 1)).ok_or("Short record")?;
        let pixels: &[u8; 64] = row[..64].try_into()?;
        if pixels.iter().any(|&v| v > 16) {
            return Err("Pixel outside 0..16".into());
        }
        let x = Array::from_slice(&pixels.map(|v| f32::from(v) / 16.0), [1, 64]);
        let scores = digits(&hidden(&x).maximum(0.0)).to_vec::<f32>()?;
        let class = (0..10).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
        println!("{class} {scores:?}");
    }
    Ok(())
}
```

## Python

Install with `python -m pip install nuvec`. Save this as `predict.py` and run `python predict.py`.

```python
from pathlib import Path
import numpy as np
import nuvec as nv

with nv.device("cpu"):
    state = nv.load_safetensors(Path("classifier.safetensors").read_bytes())
    layer = nv.nn.QuantizedLinear.from_weights
    model = nv.nn.Sequential(
        layer(state, "hidden", bits=4, group_size=64),
        nv.nn.ReLU(),
        layer(state, "digits", bits=4, group_size=64),
    )
    rows = Path("test.bin").read_bytes()
    for i in range(3):
        row = rows[i * 65:(i + 1) * 65]
        if len(row) != 65 or max(row[:64]) > 16:
            raise ValueError("Expected 64 pixels in 0..16 and one label")
        pixels = np.frombuffer(row, dtype=np.uint8, count=64)
        x = nv.array(pixels.astype(np.float32).reshape(1, 64) / 16)
        scores = model(x).numpy()[0]
        print(int(scores.argmax()), scores.tolist())
```

## JavaScript

Use Node.js 24 or newer. Run `npm install nuvec`, save this as `predict.mjs` and run `node predict.mjs`.

```js
import { readFile } from "node:fs/promises";
import * as nv from "nuvec/lazy";

const weights = await readFile("classifier.safetensors");
const layers = await nv.nn.QuantizedLinear.loadMany(new Response(weights), {
  bits: 4, groupSize: 64,
});
const hidden = layers.get("hidden");
const digits = layers.get("digits");
if (!hidden || !digits) throw Error("Expected hidden and digits layers");
const model = new nv.nn.Sequential(hidden, new nv.nn.ReLU(), digits);

const rows = await readFile("test.bin");
for (let i = 0; i < 3; i++) {
  const row = rows.subarray(i * 65, (i + 1) * 65);
  if (row.length !== 65) throw Error("Short record");
  const pixels = row.subarray(0, 64);
  if (pixels.some(v => v > 16)) throw Error("Pixel outside 0..16");
  const x = nv.array(Float32Array.from(pixels, v => v / 16), [1, 64]);
  const scores = await model.forward(x).eval({ device: "cpu" });
  console.log(scores.indexOf(Math.max(...scores)), JSON.stringify([...scores]));
}
```

## Why do my scores differ?

For row 0, compare all ten scores before looking at the winning digit. Allow an absolute difference of 0.00002 per score.

```text
20.675566  -9.109258  -7.027046  -10.424498  -12.465759
-2.768189  -11.363801 -12.517643  -0.607893   -4.699537
```

If the scores are much larger, check the division by 16. If a layer is missing, use the combined classifier file with both `hidden` and `digits`. Each layer has `weight`, `scales`, group offsets named `biases` and a separate output `bias`.

Images from [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak, UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
