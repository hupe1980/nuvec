# Handwriting recognition on Metal, Wasm and WebGPU

Run `just site-serve` from the repository root. Draw one large digit with a mouse, touch or the keyboard. Select **Read my digit** to compare both guesses. Use **Test 1,797 digits** for the separate benchmark. Both models see only the 64 pixels. The browser uses labels after inference to group mistakes.

Wasm CPU works without a GPU. If WebGPU reports that no compatible adapter is available, select **Wasm CPU** and retry. The demo keeps the selected device until you change it.

The baseline selects the nearest class mean. A rank-six LoRA update trains for 150 full-batch Adam steps on 3,823 images. On the 1,797 test images, the baseline recognized 1,606 and the adapted layer recognized 1,699. These results apply to the supplied split.

Sketches stay in the tab. The pad centers the ink, preserves its aspect ratio and fits it into a 24×32 region on a 32×32 grid. Each 4×4 block contributes one normalized pixel. The preview shows those 64 values. The test-set accuracy does not predict accuracy on freehand sketches.

[Run the same three predictions in Rust, Python and JavaScript](../content/docs/first-prediction.md) using the files in `site/static/adapter/`.

## Train a four-bit classifier on CPU

In this directory, run `cargo run --locked --example packed`. It trains a 64 → 64 → 10 network on the same training split, then packs the two projections with four-bit affine weights. The supplied model classifies 1,701 of 1,797 test images correctly. The browser loads both layers from `site/static/adapter/classifier.safetensors`.

Run `uv run verify.py --packed-device cpu` or substitute `metal` on Apple Silicon. The check compares the combined model with a NumPy reference that reads the separate layer files. With a CUDA build installed, use `python verify.py --packed-device cuda`.

Rebuild with `just site-serve` from the repository root. Open **JavaScript and TypeScript → Run a four-bit digit classifier**. Choose an image and a device for one prediction. Choose the full set and select **Next mistake** to inspect errors. Rebuilding refreshes the integrity hashes.

## Reproduce the Metal demo

From this directory, train on an Apple Silicon Mac with Metal and check both exported layers in Python.

```sh
cargo run --locked
uv run --python 3.13 verify.py
```

## Check both demos

Build the site and compare every browser score with Python. The four-bit check unpacks the saved words independently in NumPy. The full test requires Chrome with hardware WebGPU. It also checks Firefox, where a missing adapter allows an explicit CPU retry.

```sh
(cd ../.. && just site)
uv run --python 3.13 --with playwright playwright install firefox
uv run --python 3.13 test_browser.py
```

## Data

E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, 1998. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`python3 prepare.py` reproduces the included binary files from the original archive. Each 65-byte record stores 64 row-major pixel counts from 0 to 16 and one digit label. The original writer split and order are unchanged.
