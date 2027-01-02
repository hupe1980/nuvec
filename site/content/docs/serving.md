+++
title = "Serve many LLM requests with continuous batching"
description = "Serve several people from one local LLM in Rust, Python or Node.js: continuous batching with shared prompts, JSON schemas, tool calls and a memory limit."
weight = 95
[extra]
group = "Libraries"
+++

A batch answers many requests with one forward pass per step, and new ones join while others run. It has the methods of a model, so chat templates, reasoning, tool calls, schemas and sessions work the same. It takes every [supported model](@/docs/llm.md#which-models-are-supported) on Metal and CUDA. nuvec contains no HTTP server; connect the batch to yours.

## How do I serve several requests at once?

Make one batch and call it from any number of threads or tasks.

```python
from concurrent.futures import ThreadPoolExecutor
import nuvec as nv

model = nv.lm.LocalModel("mlx-community/Qwen3-8B-4bit")
questions = ["What is a monad?", "Who was Ada Lovelace?", "Why is the sky blue?"]
with model.batch(max_batch=8) as batch, ThreadPoolExecutor(8) as threads:
    asks = [[{"role": "user", "content": q}] for q in questions]
    for answer in threads.map(batch.generate, asks):
        print(answer.text)
```

```js
import { load } from "nuvec/lm";

const model = await load("mlx-community/Qwen3-8B-4bit");
const batch = model.batch({ maxBatch: 8 });
const questions = ["What is a monad?", "Who was Ada Lovelace?", "Why is the sky blue?"];
const answers = await Promise.all(questions.map(content => batch.generate([{ role: "user", content }])));
for (const { text } of answers) console.log(text);
await batch.close();
```

```rust,no_run
use nuvec::lm::{Batch, BatcherOptions, LocalModel, chat::message};
use std::sync::Arc;

fn main() -> nuvec::Result<()> {
    let model = Arc::new(LocalModel::open("mlx-community/Qwen3-8B-4bit")?);
    let options = BatcherOptions { max_batch: 8, ..Default::default() };
    let batch = Batch::new(model, options)?;
    std::thread::scope(|threads| {
        for question in ["What is a monad?", "Who was Ada Lovelace?"] {
            let batch = &batch;
            threads.spawn(move || {
                let messages = [message("user", question)];
                match batch.chat(&messages, Default::default(), Default::default()) {
                    Ok(answer) => println!("{}", answer.output.text),
                    Err(e) => eprintln!("{e}"),
                }
            });
        }
    });
    Ok(())
}
```

- **Streams:** `stream` (Rust: `stream_chat`, `stream_text`) yields text, reasoning and tool calls of its own request as they come. In async Rust, poll it with `std::future::poll_fn(|cx| stream.poll_next(cx))`.
- **Cancelling:** leaving the loop over a stream, or dropping it, cancels the request and frees its memory and session.
- **Errors:** a wrong request fails at the call and disturbs no other one.
- **Too many requests:** `max_waiting` requests wait at most. The next one gets `Error::Busy` in Rust, `queue.Full` in Python and `code` `"QueueFull"` in Node.js, which a server answers with status 503.
- **Metrics:** `stats()` counts waiting, reading and running requests, the bytes of their state, and prompt, cached and generated tokens.

For a fixed list of prompts, Python has mlx-lm's `nv.lm.batch_generate(model, tokenizer, prompts, max_tokens=256)`.

## What happens when a long prompt arrives?

The others go on. A prompt is read a few layers at a time between their tokens, for about as long as a token takes. Turns alternate between the oldest prompt and the one with the least left, so short questions pass long documents and none waits forever.

On an M4 Pro with Qwen3-8B-4bit, a running answer gets a token every 52 ms while a prompt of 8,000 tokens is read beside it (19 ms without). That prompt takes 30 s to its first token instead of 18 s.

## Are shared prompts read once?

Yes. A request that starts like another one, running or finished, goes on from a copy of its state. This covers system prompts, tool definitions, documents and earlier turns, without any setting. With 2,000 shared tokens, the second request gets its first token after 0.1 s instead of 4 s (Qwen3-8B-4bit, M4 Pro). `cached_tokens` says how much was not read again.

The state of the last `shared_prefixes` finished requests is kept as long as nobody needs the memory. To keep one conversation for certain, give it a [session](@/docs/llm.md#how-do-i-keep-a-conversation-fast).

If your clients must not find out what others have sent, set `shared_prefixes` to 0: how fast an answer starts tells whether its prompt was known.

## How do I limit the memory?

| Option | Default | Meaning |
|---|---|---|
| `max_batch` | 32 | Requests that run at once |
| `max_waiting` | 1,024 | Requests that wait |
| `shared_prefixes` | 16 | Finished requests whose state is kept for others |
| `memory` | 90% of what is free once the model is loaded | Bytes for all state: keys, values, recurrent states and the room they grow by |

Node.js spells them `maxBatch`, `maxWaiting`, `sharedPrefixes` and `memory`. Rust also has `memory_fraction`, and `micro_batches` for a [pipelined model](@/docs/distributed.md#how-do-i-run-a-model-across-several-macs).

At the limit, kept state goes first. Then the newest request goes back to the queue and is read again later, with the tokens it has produced. One that no longer fits even alone ends with an error (`FinishReason::CacheFull`).

## Does batching change the answers?

It can change a request's low bits, and so now and then a token, as with mlx-lm's `BatchGenerator`: matrix products choose their kernel by the number of rows. In Rust, `GenerateOptions::row_exact` gives a request exactly the tokens it gets alone. While it is queued or running, every step runs row-exact, which costs throughput, and it shares no prompts.

A batch does not draft with a prediction head, as a single request may.

## How do I step a batch myself?

`Batcher` is the loop below `Batch`, for a program that owns its thread. It takes token IDs and the same options.

```rust,no_run
use nuvec::lm::{Batcher, BatcherOptions, Event, GenerateOptions, load};

fn main() -> nuvec::Result<()> {
    let (model, _tokenizer) = load("mlx-community/Qwen3-0.6B-4bit")?;
    let mut batcher = Batcher::new(&model, BatcherOptions::default())?;
    for prompt in [vec![9707, 11], vec![785, 6722, 315]] {
        batcher.submit(prompt, GenerateOptions::default())?;
    }
    while batcher.is_busy() {
        for event in batcher.step() {
            match event {
                Event::Token { id, token } => println!("{id}: {token}"),
                Event::Finished { id, reason, .. } => println!("{id}: {reason:?}"),
            }
        }
    }
    Ok(())
}
```

`cancel(id)` ends a request at the next step. One that fails finishes with `FinishReason::Error`, which holds the `nuvec::Error`; the others go on. A model split over several machines needs a `Batcher` on each, with the same requests between the same steps.

## How do I write my own scheduler?

A batch decides which request runs next. If your program decides, give each conversation a `Context`: the tokens a model has read and its state after them.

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
| `read_bytes`, `verify_bytes` | The most bytes a read or a verification will add to `nbytes`. Nothing is allocated. |
| `reserve` | Makes the room for a number of tokens now. |

- **Speed:** on an M4 Pro with Qwen3-8B-4bit, four contexts stepped together decode 3 times as many tokens per second as one after the other, eight 5.8 times. That is `Batcher`'s speed and at least mlx-lm's.
- **Exact:** within `nuvec::with_row_exact`, each context gets the bits it gets alone. Up to four contexts cost little more; eight cost twice as much with Qwen3-8B.
- **Memory:** ask `read_bytes` before you admit a request, and `reserve` its room before you read. If memory runs out, `reserve` fails with an error whose `is_oom()` is true, and the context goes on as before. An error while tokens are read empties the context. The pass itself needs scratch memory on top: measure `peak_memory` once per model and chunk size.
- **Limits:** pipelined models have no contexts. Sliding windows and recurrent layers replace their state as they read, so `reserve` has nothing to prepare for them; `read_bytes` counts them.
