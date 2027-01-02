+++
title = "Distributed computing"
description = "How to run a nuvec program across processes or Macs with MLX's TCP ring or JACCL backend, use collectives, shard linear layers and secure the group."
weight = 115
[extra]
group = "Libraries"
+++

With `nuvec::distributed`, each process runs the same program and has a unique number called its rank. Collective operations combine arrays across ranks. Like other lazy operations, they run when you evaluate the result and work with `grad`, `vmap` and `compile`.

## Launching a group

Every process calls `init`, which reads MLX's launch environment and connects the first backend it describes: the TCP ring, then JACCL. `init_backend(strict, Backend::Ring)` (or `Backend::Jaccl`) names the backend, as MLX's `init(backend=...)`; a second call returns the same group, and `is_available(backend)` reports whether a backend can run on this machine.

The ring reads `MLX_HOSTFILE`, a JSON list with one entry per rank of `"host:port"` addresses, and `MLX_RANK`. The processes can share one Mac (over loopback) or run one per Mac (over Ethernet or Thunderbolt IP). Each rank is its own process, as in MLX: ranks of one group as threads of one process work on the CPU stream, but on the GPU (one command stream per GPU) their collectives fail at once with an error naming the ranks.

```json
[["10.0.0.1:5000"], ["10.0.0.2:5000"]]
```

Each address is one TCP connection to that rank's ring neighbour; list several per rank to spread large transfers over more connections. Without the environment, `init(false)` returns the group of this process alone, where every collective is the identity, so the same code runs on one machine unchanged.

```rust
use nuvec::distributed;
use nuvec::prelude::*;

fn main() -> Result<()> {
    let group = distributed::init(false)?;
    let x = array![1.0, 2.0, 3.0];
    let total = distributed::all_sum(&x, None); // the element-wise sum over every rank
    let all = distributed::all_gather(&x, None); // every rank's x, in rank order
    assert_eq!(total.shape(), [3]);
    assert_eq!(all.shape(), [3 * group.size() as i32]);
    Ok(())
}
```

### Python

`mx.distributed` has MLX's functions, and `nuvec.nn` its sharded layers, `average_gradients` and `fully_shard`:

```python
import nuvec as mx

group = mx.distributed.init()
x = mx.array([1.0, 2.0, 3.0])
total = mx.distributed.all_sum(x)
print(group.rank(), group.size(), total)
```

`mlx.launch` starts such programs. The backends are `"ring"` and `"any"`; `"mpi"`, `"nccl"` and `"jaccl"` are not in the wheel. `sum_scatter`, and with it `fully_shard`, runs on the ring, where MLX needs NCCL.

## How do I run a model across several Macs?

A model too large for one Mac runs across several, one pipeline stage per Mac, as mlx-lm's `--pipeline`. Each rank runs a contiguous range of the layers: rank 0 the last, the highest rank the first.

- **Stages:** the stages pass each token's hidden state on with `send`/`recv`, a few kilobytes per token per link, so an ordinary Ethernet or Wi-Fi network is enough.
- **Loading:** each rank reads only its stage's tensors. The embeddings are read on the first stage only, the final norm and head on the last only (and the embeddings there too when they are tied).
- **Sampling:** only rank 0 computes the head and samples. Every rank receives its tokens, so `generate` and `Batcher` yield the same events on every rank, even on Macs of different GPU generations.

Start one process per Mac with MLX's launcher (the ring over TCP, or JACCL over Thunderbolt 5), each running the same program:

```rust,no_run
use nuvec::lm::{GenerateOptions, Split, generate, load_model_pipelined};

fn main() -> nuvec::Result<()> {
    let group = nuvec::distributed::init(true)?;
    let model =
        load_model_pipelined("/models/Qwen3-32B-4bit", &group, Split::memory())?;
    let options = GenerateOptions {
        seed: Some(0),
        ..GenerateOptions::default()
    };
    for token in generate(&model, &[9707, 11], options)? {
        let _token = token?; // the same on every rank
    }
    Ok(())
}
```

**Split:**
- `Split::Even` is mlx-lm's even split (the extra layers go to the low ranks).
- `Split::Layers(vec![..])` gives the layers per rank, rank 0 first.
- `Split::memory()` sizes each stage by the Mac's free GPU memory, keeping 15% free for the KV cache. A group too small for the model fails on every rank before loading, naming the bytes.
- `Model::pipeline(&group, split)` does the same on a model already loaded whole.

**Serving:** a `Batcher` over a pipelined model splits the running requests into one micro-batch per stage and keeps them all in flight, so every Mac works on a different one. One request decodes at about one stage's speed plus the network hops; concurrent requests fill the pipeline. `BatcherOptions { micro_batches: Some(1), .. }` steps them as one batch.

**Limits:**
- Gemma models are not supported; mlx-lm does not pipeline them either.
- Speculative decoding on a pipelined model is an error.
- A Mac that leaves fails every rank's pending step, naming it, within the distributed timeout.

### How do I decode faster with Thunderbolt 5?

To decode one request faster across Macs cabled with Thunderbolt 5 (JACCL), split every layer instead, as mlx-lm's `model.shard(group)`. Each Mac keeps a slice of every attention, MLP, expert and Gated DeltaNet projection, and each layer's two outputs are summed over the group. An untied output head is split by vocabulary when the vocabulary divides. With greedy or seeded sampling every rank samples the same token from its own logits, as mlx-lm; otherwise rank 0 samples and shares its token.

```rust,no_run
use nuvec::lm::{GenerateOptions, generate, load_model_sharded};

fn main() -> nuvec::Result<()> {
    let group = nuvec::distributed::init(true)?;
    let model = load_model_sharded("/models/Qwen3-30B-A3B-4bit", &group)?;
    for token in generate(&model, &[9707, 11], GenerateOptions::default())? {
        let _token = token?;
    }
    Ok(())
}
```

- `Model::shard(&group)` does the same on a loaded model.
- Sizes that do not divide (heads, hidden units, whole quantization groups) are an error naming the layer, and the model is left as it was. With fewer key/value heads than ranks, the ranks share them.
- Every rank adds its partial sums in its own order, so logits match the single-process ones to within rounding, not bit for bit.
- Gemma models are not supported, and a model is either pipelined or sharded, not both.

Two ranks over Ethernet are slower than one Mac (an all-reduce per layer per token), so tensor parallelism is for JACCL.

[`crates/nuvec/examples/pipeline_generate.rs`](https://github.com/hupe1980/nuvec/blob/main/crates/nuvec/examples/pipeline_generate.rs) (`--tensor` for tensor parallelism) is a ready-made program for `mlx.launch`.

## Collectives

| Operation | Result |
|---|---|
| `all_sum`, `all_max`, `all_min` | The element-wise reduction over the group; every rank gets the same bits, and reruns repeat them |
| `all_gather` | Every rank's array, concatenated along the first axis in rank order |
| `sum_scatter` | Rank `r`'s slice `r` of the first axis, summed over the group (the first axis must be divisible by the group size) |
| `send(x, dst)`, `recv(shape, dtype, src)`, `recv_like(x, src)` | Point to point (on the ring topologies, between neighbours); a receive of another dtype or shape is an error |
| `sum_gradients(x)` | `x`, with its gradient summed over the group |

Each takes the group as its last argument (`None`: the default group, which `init` sets). Collectives run on the CPU over the arrays' memory. On a GPU stream they run on the group's worker thread once their inputs are ready, and the GPU work that reads their results is committed by that thread once they are done (MLX's communication stream, without its GPU-side wait, which Metal fails after a few seconds). An input that nothing else holds is reduced or sent in place. `send` and `recv` frame each array, so every rank must run the same nuvec version.

## Gradients and compile

As in MLX, the gradient of `all_sum` passes the cotangent through (each rank's loss is its own), and the gradient of `all_gather` is this rank's rows. By the same rule, the gradient of `sum_scatter` is the cotangent in this rank's rows and zero elsewhere. A compiled function with collectives communicates on every call. For data-parallel training, average the gradients with `all_sum` before the optimizer step.

## Tensor-parallel layers

`nuvec::nn::sharded` splits a linear layer across a group as `mlx.nn` does: `AllToShardedLinear` keeps each rank's slice of the output features, and `ShardedToAllLinear` each rank's slice of the input features, summing the partial products with one `all_sum`. A pair of them splits an MLP (or attention's projections by heads) with one collective per pair. Both convert full-precision and quantized layers, and an uneven split is an error naming the layer. `nuvec::lm` shards whole models this way ([tensor parallelism](@/docs/distributed.md#how-do-i-decode-faster-with-thunderbolt-5)).

```rust
use nuvec::distributed::Group;
use nuvec::{array, random};
use nuvec::nn::Linear;
use nuvec::nn::sharded::{AllToShardedLinear, ShardedToAllLinear};

fn main() -> nuvec::Result<()> {
    random::seed(0);
    let group = Group::single();
    let up = AllToShardedLinear::from_linear(&Linear::new(4, 16), &group)?;
    let down = ShardedToAllLinear::from_linear(&Linear::new(16, 4), &group)?;
    let y = down.forward(&up.forward(&array![[1.0, 2.0, 3.0, 4.0]]));
    assert_eq!(y.shape(), [1, 4]);
    Ok(())
}
```

## JACCL: RDMA over Thunderbolt 5 (experimental)

The `jaccl` feature of `nuvec` (`cargo add nuvec --features jaccl`) adds MLX's JACCL backend: the collectives over RDMA between Macs cabled with Thunderbolt 5 (macOS 26.2 or later). It is experimental: it is tested on an emulated fabric, not on Thunderbolt 5 hardware.

- **Enable RDMA** once per Mac: start in recoveryOS, open Terminal, run `rdma_ctl enable`, reboot. `nuvec::distributed::jaccl::devices()` then lists the Mac's RDMA devices with their port state and address; a device without an IPv4 address needs a link-local one on its Thunderbolt interface.
- **Cable** every pair of Macs (the mesh, up to 8 Macs) or every Mac to its two neighbours (the ring), with up to four cables per pair; large transfers use every cable at once.
- **Launch** with MLX's hostfile and `mlx.launch --backend jaccl` (or `--backend jaccl-ring` to prefer the ring), which starts any program: `mlx.launch --backend jaccl --hostfile hosts.json -- ./my-program`. It writes the device file (`MLX_IBV_DEVICES`: per rank, per peer `null`, a device name or a list of names), the rank and rank 0's coordinator address, and `init` picks them up. `jaccl::Config` and `jaccl::init_with` take the same configuration in code, and `jaccl::Options::side_channel` replaces the coordinator with the caller's own all-gather.

Reductions add the ranks' values in rank order (the mesh) or once per chunk owner (the ring), so every rank gets the same bits and reruns repeat them. Every message carries a sequence number, so a frame lost on the link fails the operation instead of corrupting a later one.

## Failures and re-forming

A peer that never starts, exits or loses its link fails every pending operation with an error naming its rank within the timeout (`NUVEC_DISTRIBUTED_TIMEOUT`, in seconds, default 30). That includes a peer that stops answering without closing its connections, as a Mac that sleeps or loses its cable mid-transfer, on the CPU and GPU streams alike. `Options::connect_timeout` gives connecting a limit of its own, for a start that fails early beside long transfers. The group then refuses further work with that first error. Nothing hangs or panics.

- **Finding a lost peer while idle:** `group.health()` checks every connection without running a collective or sending data. A peer whose process ended is reported at once, naming its rank. Every connection uses TCP keepalive, so a Mac that went to sleep or lost its cable is reported within about 15 s.
- **Re-forming in the same process:** `group.close()` releases a group's connections, after which its operations fail. A new group over the remaining Macs then forms with `init_with`, or with `init` from a new hostfile: `init` never returns a failed or closed group.

## Authentication and encryption

Set the same secret on every Mac: `NUVEC_DISTRIBUTED_KEY` for `init`, or `Options::key` (`jaccl::Options::key` for JACCL's side channel). Generate it with `openssl rand -hex 32`; shorter than 16 bytes is refused.

Both ends prove that they hold the key (HMAC-SHA256 over the mode and fresh challenges from each side), so a host without it cannot join a group, and a recorded handshake cannot be replayed. A stray connection is dropped while the group forms. A key on some ranks only, or different keys, fail with an error saying so, and the key never appears in an error.

With a key, the ring also encrypts its traffic:
- Each connection derives one key per direction (HKDF-SHA256 over the secret, both challenges and the ranks).
- Every frame of up to 64 KB is sealed with ChaCha20-Poly1305. Frames are sealed and opened on several cores.
- A changed, replayed or reordered frame fails the transfer with an error naming the peer.
- A rank that does not encrypt is refused, naming it.
- The results are bit-identical to an unencrypted group's.
- Frame sizes and timing stay visible, and there is no forward secrecy: rotate the key if it leaks.

Over loopback on an M4 Pro, an encrypted 32 MB `send` runs at about 1.7 GB/s (9.4 GB/s unencrypted), above a 10 Gb/s Ethernet link. `NUVEC_DISTRIBUTED_ENCRYPT=0` or `Options::encrypt(false)` keeps a trusted link authenticated only. JACCL's RDMA traffic is not encrypted.

## Performance

`just bench-distributed` times `all_sum` against MLX's ring backend on the same Mac. On an M4 Pro over loopback (2026-11-03) nuvec takes 0.24–0.87× MLX's time with 2 ranks and 0.32–0.83× with 4, from 4 KB to 256 MB. `uv run scripts/benchmarks/distributed.py --hostfile hosts.json --backend jaccl` runs the same comparison on several Macs.
