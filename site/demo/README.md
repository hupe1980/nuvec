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

## Compare completed predictions

From the repository root, set `BASE` and `CANDIDATE` to Python executables in separate environments with NumPy and the wheels under comparison. Start with the same wheel in both environments to measure noise.

```sh
out=$(mktemp -d)
uv run --python 3.13 site/demo/verify.py --compare cpu 1797 "$BASE" "$CANDIDATE" > "$out/run.json"
uv run --python 3.13 site/demo/verify.py --compare cpu 1797 "$BASE" "$CANDIDATE" --reverse > "$out/repeat.json"
uv run scripts/validate_parity.py --classifier "$out/run.json" "$out/repeat.json"
```

Use `cpu` or `metal` with 1 or 1797 images. For `wasm` or `webgpu`, add `--with playwright` before the script path, use local Chrome and pass two unpacked npm package directories. Use trusted installations only. Keep the same argument order for the repeat.

The default schedule swaps the leading worker after every pair. To diagnose back-to-back calls, add `--schedule blocked` to **both** collection commands. This swaps the leader once, after 15 pairs. Keep `--reverse` on the second command. The validator rejects mixed schedules.

`AB` and `BA` are median candidate-to-baseline latency ratios grouped by which worker ran first. `order_gap` is their absolute difference. A small gap can still hide a slow candidate, so check both ratios.

Each worker checks every prediction, including five warmups. Compare 30 pairs in both starting orders. Times are nanoseconds. Peaks are process RSS high-water marks or sampled Chrome page heap in bytes, excluding separate GPU allocations. Only a pass exits zero. If the device disappears during the repeat, the report keeps the first run. Timing stays inconclusive. An extra GPU readback still fails the check.

## Data

E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, 1998. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`python3 prepare.py` reproduces the included binary files from the original archive. Each 65-byte record stores 64 row-major pixel counts from 0 to 16 and one digit label. The original writer split and order are unchanged.
