+++
title = "Checkpoints and training data"
description = "How to save, load and verify Safetensors, GGUF and NumPy files with nuvec, share weights across Rust, Python and JavaScript, and batch training data."
weight = 110
[extra]
group = "Libraries"
+++

`nuvec::io` reads and writes Safetensors, GGUF, NumPy `.npy` and IDX files; `nuvec::data` batches arrays and streams NumPy rows larger than memory. Safetensors files written by Rust, Python (`nv.save_safetensors`) and JavaScript (`nv.saveSafetensors`) load in all three and in MLX.

## How do I share weights across languages?

Safetensors stores named arrays. Rebuild the model with the same layer shapes and parameter names when loading. A dense weight uses `[outputs, inputs]` in all three languages.

| Interface | Save | Restore |
|---|---|---|
| Rust | `nuvec::io::encode_safetensors` | `nuvec::io::decode_safetensors` |
| [Python](@/docs/python.md#move-data-to-and-from-numpy) | `nv.save_safetensors` | `nv.load` |
| [JavaScript](@/docs/javascript.md#save-safetensors-weights) | `nv.saveSafetensors` | `nv.loadSafetensors` |

```rust
use nuvec::{array, io, Result};

fn main() -> Result<()> {
    let weight = array![[0.75]];
    let bias = array![0.5];
    let bytes = io::encode_safetensors(&[("weight", &weight), ("bias", &bias)], &[])?;
    let state = io::decode_safetensors(&bytes)?;
    assert_eq!(state.tensors["bias"].item::<f32>()?, 0.5);
    Ok(())
}
```

For interoperability use nonempty float32 tensors with zero to eight axes. JavaScript accepts up to 4,096 tensors, a 1 MiB header and 64 MiB total. Avoid the reserved name `__metadata__` and prefix `__nuvec_pad_`. Rust preserves metadata in the decoded state. Python and JavaScript return tensors only.

## Can I inspect a checkpoint without reading its tensors?

Rust `nuvec::io::safetensors_header(&prefix, file_len)` accepts the eight-byte size prefix and complete JSON header. It checks the tensor ranges against the full file length and returns names, shapes, dtypes, absolute offsets and byte counts.

For a stream of unknown length, `nuvec::io::safetensors_prefix(&prefix)?` returns the tensors, metadata and expected `file_len`. Check that size against your budget before allocating and compare it with the actual byte count at EOF.

JavaScript [loads Safetensors weights](@/docs/javascript.md#load-safetensors-weights) from a `Uint8Array` or an unread fetch `Response`. The response reader writes directly into tensor storage. The file limit applies per request. Budget separately for network buffers and concurrent downloads. Your application verifies authenticity.

For four-bit projections, export each Rust layer with `save_weights`. Use [QuantizedLinear.fromResponse](@/docs/javascript.md#chain-two-packed-layers) in the browser to load the packed files and run them as one network.

## How do I read GGUF files?

`nuvec::io::load_gguf` (Python `nv.load`) reads llama.cpp's GGUF as MLX does. `Q4_0`, `Q4_1` and `Q8_0` tensors become MLX's affine-quantized triple with group size 32: `name`, `prefix.scales` and `prefix.biases`, where `prefix` is `name` without `.weight`. `BF16`, `Q2_K`, `Q4_K` and `Q6_K` tensors become float16. Other quantized types are errors. Metadata arrives as arrays, strings and lists of strings. `nuvec::io::save_gguf` (Python `nv.save_gguf`) writes GGUF version 3.

## How do I batch training arrays?

Pass features and labels together so the same row indices select both. Columns can have different shapes and dtypes. They need the same row count and device.

```rust,no_run
use nuvec::{data::Batches, io::load_npy};

fn main() -> nuvec::Result<()> {
    let x = load_npy("features.npy")?;
    let y = load_npy("labels.npy")?;
    for epoch in 0..3 {
        for [features, labels] in Batches::new(64).shuffle(epoch).iter([&x, &y])? {
            assert_eq!(features.shape()[0], labels.shape()[0]);
        }
    }
    Ok(())
}
```

- Omit `shuffle` to get views in file order. Shuffling uses one 32-bit index per row and gathers each batch lazily. Reuse a seed to replay the same order.
- The last batch can be smaller. Add `.drop_last()` before `.iter(...)` for a fixed training shape. Keep every row for evaluation and weight batch means by their row counts.
- Use `nuvec::data::Shuffle` for custom samplers that need a continuing sequence of permutations.

See [training on MNIST](@/docs/neural-networks.md#how-do-i-train-on-mnist) for a complete optimizer loop.

## How do I read NumPy files larger than memory?

Use `NpyRows` for sequential reads from C-order arrays with matching row counts. Keep each file unchanged while reading. This example takes as many whole rows as fit in 8 MiB across both files. It keeps the final partial batch.

```rust,no_run
use nuvec::{data::Batches, io::NpyRows};

fn main() -> nuvec::Result<()> {
    let x = NpyRows::open("features.npy")?;
    let y = NpyRows::open("labels.npy")?;
    for batch in Batches::read_npy_by_bytes([&x, &y], 8 << 20)? {
        let [features, labels] = batch?;
        assert_eq!(features.shape()[0], labels.shape()[0]);
    }
    Ok(())
}
```

A 1,024-element float32 feature vector and one int32 label use 4,100 bytes per row. An 8 MiB budget fits 2,046 rows. If even one row exceeds the budget, the call fails before reading data.

Each batch owns its data. Complete the step and release its arrays before advancing. The byte limit excludes allocator overhead, device transfers and retained graphs.

| Goal | Batch selection |
|---|---|
| Fill the byte budget | `Batches::read_npy_by_bytes([&x, &y], limit)?` |
| Cap both rows and bytes | `Batches::new(256).read_npy_up_to([&x, &y], limit)?` |
| Require the requested size to fit | `Batches::new(256).read_npy([&x, &y], limit)?` |

Both row-based methods keep the tail by default. With `.drop_last()`, the adaptive method drops batches shorter than the adjusted size. If the budget fits 200 rows and the request allows 256, a 450-row file yields two batches of 200.

See [one-pass regression](@/docs/neural-networks.md#how-do-i-train-on-numpy-files-larger-than-ram) for a working example.

- For a known range, call `x.read(512..768)?`.
- For global shuffling, use the resident array example above.

## Loading without a copy

On supported Metal systems, aligned safetensors files are mapped read-only and wrapped as a Metal buffer (`newBufferWithBytesNoCopy`), so every tensor is a view of the file. Pages are read from disk when the CPU or GPU first touches them and are shared with every process that maps the same file.

```rust,no_run
use nuvec::io::{load_safetensors, save_safetensors};

fn main() -> nuvec::Result<()> {
    let file = load_safetensors("model.safetensors")?;
    let w = &file.tensors["model.layers.0.self_attn.q_proj.weight"]; // a view of the file when aligned
    println!("{:?} {:?}", w.shape(), w.dtype());

    save_safetensors("out.safetensors", &[("weight", w)], &[("format", "mlx")])?;
    Ok(())
}
```

`save_safetensors` writes MLX's bytes: tensors ordered by element size, then name, and the header padded to a multiple of 8 bytes, so every tensor of a saved file can be mapped.

Files whose tensors are not aligned to their element size are not mapped. mlx-community checkpoints are among them (MLX writes headers without padding). Their tensors are read once, with parallel positioned reads (up to 8 threads), into one buffer per file in which each tensor starts at a multiple of 256 bytes.

- `load_safetensors_filtered(path, keep)` returns only the tensors `keep` accepts: from aligned files it maps only their pages, from unaligned files it reads only them (`nuvec::lm` skips vision and multi-token-prediction weights this way).
- `align_safetensors(src, dst)` writes a copy of a file with every tensor at a multiple of 256 bytes, which then maps without a copy. `load_safetensors_cached(path, cache_dir, keep)` loads an unaligned file through such a copy in `cache_dir`, written on first use and rewritten when the source's size or modification time changes.
- `safetensors_tensors(path)` lists a file's tensors (name, dtype, shape, bytes) from its header alone.
- `safetensors_footprint(path)` reads only the headers of a file or a directory and reports what loading will hold: the bytes kept mapped, the bytes read into memory, and the transient peak (their sum). `safetensors_footprint_filtered(path, keep)` does the same for a filtered load. A load whose transient would pass the memory limit fails before mapping or reading anything.

## How do I keep selected weights after removing the file?

Use `nuvec::io::load_safetensors_owned(path, Some(&["weight", "bias"]))?`. Pass `None` to read every tensor. The loader validates the full header and copies only the requested ranges into one shared buffer. Each name must exist and appear once. Keep the file unchanged until the call returns. You can then remove it or replace it.

## How do I verify a checkpoint before loading it?

Use `load_safetensors_checked` when you have an expected length and digest from a trusted source. The loader checks the size, reads the file into owned memory and calls your verifier before parsing the header. Replacing the path later cannot change the loaded tensors.

```rust,no_run
use nuvec::io::{SafeTensors, load_safetensors_checked};
use sha2::{Digest, Sha256};

fn load_pinned(path: &str, bytes: usize, digest: [u8; 32]) -> nuvec::Result<SafeTensors> {
    load_safetensors_checked(path, bytes, |data| {
        let actual: [u8; 32] = Sha256::digest(data).into();
        actual == digest
    })
}
```

This example uses `sha2` 0.11. Budget memory for the whole file plus copies of misaligned tensors. For trusted immutable files where you only need some tensors, use `load_safetensors_filtered`.

## Saving

Files are written to `path.tmp` and renamed into place. `save_safetensors_async` writes in the background and returns a `SaveHandle` (`wait()` gives the result), for snapshots taken with `copy` while work continues.

`nuvec::save(path, &tree)` and `nuvec::load_into(path, &mut tree)` write and read any tree of arrays (a model, an optimizer, a tuple of both) as one safetensors file, keyed by path.

## Formats

- **safetensors:** every dtype, including MLX's `C64` complex type; validation as the reference implementation (header size, metadata, tensors tiling the data).
- **npy:** `load_npy` and `save_npy` for individual little-endian arrays. Read C or Fortran order and write C order. Headers are limited to 10,000 bytes and shapes to 64 axes. Object arrays and pickle are unsupported.
- **IDX:** `read_idx` for MNIST-style datasets.
