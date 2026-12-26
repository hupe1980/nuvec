+++
title = "Serve many LLM requests: continuous batching in Rust"
description = "How to serve several people from one local LLM in Rust: continuous batching with a memory limit, follow-up questions that start at once, and your own scheduler."
weight = 95
[extra]
group = "Libraries"
+++

`Batcher` decodes many requests in one forward pass per step, and new ones join while others run. It takes every [supported model](@/docs/llm.md#which-models-are-supported) on Metal and CUDA. nuvec contains no HTTP server; connect the batcher to yours.

## How do I serve several requests at once?

Submit token IDs, then call `step` until nothing is left. Each step returns the new tokens and the requests that finished.

```rust,no_run
use nuvec::lm::{Batcher, BatcherOptions, Event, GenerateOptions, load};

fn main() -> nuvec::Result<()> {
    let (model, _tokenizer) = load("mlx-community/Qwen3-0.6B-4bit")?;
    let prompts: Vec<Vec<u32>> = vec![vec![9707, 11], vec![785, 6722, 315]];
    let mut batcher = Batcher::new(
        &model,
        BatcherOptions {
            max_batch: 8,
            ..Default::default()
        },
    )?;
    for prompt in prompts {
        batcher.submit(prompt, GenerateOptions::default())?;
    }
    while batcher.is_busy() {
        for event in batcher.step()? {
            match event {
                Event::Token { id, token } => { /* stream it */ }
                Event::Finished { id, reason } => { /* done */ }
            }
        }
    }
    Ok(())
}
```

Each request ends as it would alone: at an end-of-sequence token, a stop or its `max_tokens`. Each can have its own sampler, stops and [quantized cache](@/docs/llm.md#quantized-kv-caches).

- `submit` rejects empty prompts, prompts that could never fit and invalid options.
- `cancel(id)` ends a waiting or running request at the next step, with `FinishReason::Cancelled`.
- A request that fails finishes with `Error`, which holds the `nuvec::Error` (`is_oom()` tells out-of-memory apart). The others go on.

## How do I limit the memory?

`BatcherOptions` holds the limits:

| Option | Default | Meaning |
|---|---|---|
| `max_batch` | 32 | Requests decoded together at most |
| `memory` | from `memory_fraction` | Bytes for the state of all running requests: keys, values, recurrent states and the room caches grow by |
| `memory_fraction` | 0.9 | Share of the memory left once the model is loaded |
| `micro_batches` | one per stage | Steps in flight on a [pipelined model](@/docs/llm.md#several-macs-pipeline-parallelism) |

`memory_limit()` and `nbytes()` give the limit and what is in use. At the limit, the newest request goes back to the queue and is read again later, with the tokens it has produced. A request that no longer fits even alone finishes with `CacheFull`.

## How does a follow-up question start at once?

`take(id)` gives a finished request's `Context`: the tokens it has read and the state after them. `submit_from(context, prompt, options)` goes on from it, so only the tokens after their shared start are read.

```rust,no_run
use nuvec::lm::{Batcher, GenerateOptions, RequestId};

fn follow_up(
    batcher: &mut Batcher<'_>,
    finished: RequestId,
    conversation: Vec<u32>, // every token so far and the new question
) -> nuvec::Result<RequestId> {
    let options = GenerateOptions::default();
    match batcher.take(finished) {
        Some(context) => batcher.submit_from(context, conversation, options),
        None => batcher.submit(conversation, options),
    }
}
```

## Does batching change the answers?

It can change a request's low bits, and so now and then a token, as with mlx-lm's `BatchGenerator`: matrix products choose their kernel by the number of rows. Set `GenerateOptions::row_exact` for a request that must give exactly the tokens it gives alone. While it is queued or running, every step runs row-exact, which costs throughput.

## How do I write my own scheduler?

`Batcher` decides which request runs next. If your program decides, give each conversation a `Context`: the tokens a model has read and its state after them.

```rust,no_run
use nuvec::lm::{Context, Hidden, Model};

/// Decodes two conversations while a third one's prompt is read, a few layers at a time.
fn serve(
    model: &Model,
    (a, b): (&mut Context, &mut Context),
    waiting: &mut Context,
    prompt: &[u32],
) -> nuvec::Result<()> {
    let mut next = nuvec::array!([9707u32, 785]);
    let mut reading = waiting.begin(model, prompt, Hidden::None)?;
    while !reading.advance(4)? {
        let step = Context::decode(model, &mut [&mut *a, &mut *b], &next, Hidden::None)?;
        next = step.logits.argmax(-1).reshape([-1]);
    }
    *waiting = reading.finish()?.0;
    Ok(())
}
```

| Operation | What it does |
|---|---|
| `begin`, `advance(layers)` | Reads a prompt a few layers at a time. `cancel` gives the context back as it was. Yielding after every layer costs about 1% on an M4 Pro. |
| `decode` | Steps several contexts of any length in one pass. The tokens can still be on their way from the sampler, so the GPU never waits for your loop. |
| `verify` | Reads the last token and a draft, and gives the logits after each. `rewind` then keeps what you accept. |
| `rewind`, `checkpoint`, `snapshot` | Go back to an earlier position. A `snapshot` is yours to keep or drop. |
| `detach`, `attach`, `save`, `load` | Move rows out of the context and back, or to a file. |

- **Speed:** on an M4 Pro with Qwen3-8B-4bit, four contexts stepped together decode 3 times as many tokens per second as one after the other, eight 5.8 times. That is `Batcher`'s speed and at least mlx-lm's.
- **Exact:** within `nuvec::with_row_exact`, each context gets the bits it gets alone. Up to four contexts cost little more; eight cost twice as much with Qwen3-8B.
- **Limits:** pipelined models have no contexts.
