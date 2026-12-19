# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""Measure one prefill chunk and the first completed token with MLX-LM."""

import argparse
import json
import time
from pathlib import Path


def prompt_ids(path: Path) -> list[int]:
    with path.open("rb") as file:
        data = file.read(32769)
    if len(data) > 32768 or len(data.splitlines()) != 1:
        raise ValueError("expected one prompt line up to 32 KiB")
    fields = [part.strip() for part in data.split(b",")]
    if not 2 <= len(fields) <= 2049:
        raise ValueError("expected 2 to 2049 tokens")
    if not all(part.isdigit() for part in fields):
        raise ValueError("expected decimal token IDs")
    ids = [int(part.lstrip(b"0") or b"0") for part in fields]
    if max(ids) > 0xFFFFFFFF:
        raise ValueError("invalid token ID")
    return ids


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("model")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--tokens", type=int, default=25)
    source.add_argument("--ids-file", type=Path)
    p.add_argument("--runs", type=int, default=20)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--no-clear", action="store_true")
    mode.add_argument("--generate", action="store_true")
    a = p.parse_args()
    if not 2 <= a.tokens <= 2049 or a.runs < 1:
        p.error("expected 2 to 2049 tokens and positive --runs")
    try:
        ids = (
            prompt_ids(a.ids_file) if a.ids_file else list(range(1000, 1000 + a.tokens))
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.generate import generation_stream
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = load(a.model)
    if max(ids) >= model.args.vocab_size:
        p.error("token ID outside model vocabulary")
    prompt = mx.array(ids)

    def step(y, cache):
        # mlx-lm's `_step` with the greedy sampler.
        with mx.stream(generation_stream):
            logits = model(y[None], cache=cache)[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            return mx.argmax(logprobs, axis=-1)

    def ms(start, end):
        return round((end - start) * 1000, 3)

    if a.generate:
        tok.eos_token_ids = []
        for run in range(a.runs + 1):
            t0 = time.perf_counter()
            output = stream_generate(model, tok, ids, max_tokens=1)
            token = next(output).token
            first = time.perf_counter()
            output.close()
            if run:
                print(
                    json.dumps(
                        {
                            "engine": "mlx",
                            "mode": "generate",
                            "tokens": len(ids),
                            "first_token_ms": ms(t0, first),
                            "token": token,
                        }
                    ),
                    flush=True,
                )
        return
    for run in range(a.runs + 1):
        cache = make_prompt_cache(model)
        start = mx.get_active_memory() + mx.get_cache_memory()
        t0 = time.perf_counter()
        with mx.stream(generation_stream):
            model(prompt[:-1][None], cache=cache)
        mx.async_eval([c.state for c in cache])
        encoded = time.perf_counter()
        mx.eval([c.state for c in cache])
        t1 = time.perf_counter()
        before = mx.get_cache_memory()
        chunk_new = mx.get_active_memory() + before - start
        if not a.no_clear:
            mx.clear_cache()
        after = mx.get_cache_memory()
        base = mx.get_active_memory() + after
        t2 = time.perf_counter()
        y = step(prompt[-1:], cache)
        mx.async_eval(y)
        t3 = time.perf_counter()
        mx.eval(y)
        token = y.item()
        t4 = time.perf_counter()
        grown = mx.get_active_memory() + mx.get_cache_memory() - base
        if run == 0:
            continue
        print(
            json.dumps(
                {
                    "engine": "mlx",
                    "tokens": len(ids),
                    "clear": not a.no_clear,
                    "chunk_ms": ms(t0, t1),
                    "encode_ms": ms(t0, encoded),
                    "clear_ms": ms(t1, t2),
                    "submit_ms": ms(t2, t3),
                    "wait_ms": ms(t3, t4),
                    "first_token_ms": ms(t0, t4),
                    "cache_before": before,
                    "cache_after": after,
                    "grown": grown,
                    "chunk_new_bytes": chunk_new,
                    "token": token,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
