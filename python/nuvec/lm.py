"""Load, inspect and run language models, with mlx-lm's `load`, `generate` and
`stream_generate`."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import _native


@dataclass(frozen=True, slots=True)
class Completion:
    """Generated text and token counts. Prompt tokens include chat formatting.

    A string stop can hide generated tokens. Times are seconds after encoding.
    """

    text: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str
    first_token_time: float | None
    first_text_time: float | None


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Local source selection, readiness and original weight layout in bytes."""

    directory: str
    revision: str | None
    family: str | None
    model: str
    text: str
    bytes: int
    mapped: int
    copied: int
    issues: tuple[dict[str, str], ...]
    warnings: tuple[str, ...]
    files: tuple[dict[str, Any], ...]
    selection: str
    quantization: str | None
    version: int


def inspect(source: str | os.PathLike[str]) -> Checkpoint:
    """Inspect metadata without loading weights or downloading a model."""
    report = json.loads(_native._inspect(os.fspath(source)))
    for key in ("issues", "warnings", "files"):
        report[key] = tuple(report[key])
    return Checkpoint(**report)


class LocalModel:
    """Load one local directory or cached repository ID for repeated requests."""

    def __init__(self, source: str | os.PathLike[str]):
        self._model = _native._Model(os.fspath(source))

    @classmethod
    def _wrap(cls, native: Any) -> LocalModel:
        model = cls.__new__(cls)
        model._model = native
        return model

    def generate(
        self,
        prompt: str,
        *,
        chat: bool = False,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int | None = None,
        stop: str | Iterable[str] = (),
        on_text: Callable[[str], object] | None = None,
    ) -> Completion:
        """Generate greedily by default. Set chat=True to render a user message.

        on_text receives each nonempty fragment synchronously. An exception in
        the callback cancels generation and propagates to the caller.
        """
        if max_tokens < 0:
            raise ValueError("max_tokens must be nonnegative")
        if on_text is not None and not callable(on_text):
            raise TypeError("on_text must be callable")
        stops: list[str] = []
        for s in (stop,) if isinstance(stop, str) else stop:
            if len(stops) == 64:
                raise ValueError("at most 64 stop strings")
            if not isinstance(s, str):
                raise TypeError("expected a string delimiter")
            if not 0 < len(s) <= 1024 or len(s.encode()) > 1024:
                raise ValueError("each stop must have 1 to 1024 UTF-8 bytes")
            stops.append(s)
        return Completion(
            *self._model.generate(prompt, chat, max_tokens, temperature, seed, stops, on_text)
        )


class Tokenizer:
    """The model's tokenizer and chat template, as mlx-lm's `TokenizerWrapper`."""

    def __init__(self, model: LocalModel):
        self._model = model._model

    @property
    def eos_token_ids(self) -> list[int]:
        return list(self._model.eos_token_ids)

    @property
    def vocab_size(self) -> int:
        return int(self._model.vocab_size)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Token ids; the special tokens the tokenizer adds (a BOS) unless `text` starts
        with them."""
        return list(self._model.encode(text, add_special_tokens))

    def decode(self, ids: Iterable[int]) -> str:
        return str(self._model.decode(list(ids)))

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        continue_final_message: bool = False,
        **kwargs: Any,
    ) -> list[int] | str:
        """Render `messages` with the checkpoint's template: ids, or text with
        `tokenize=False`. Extra keyword arguments are template variables
        (`enable_thinking=False`, `tools=[...]`)."""
        text = self._model.chat(
            json.dumps(list(messages)),
            add_generation_prompt,
            continue_final_message,
            json.dumps(kwargs),
        )
        return self.encode(text, add_special_tokens=False) if tokenize else str(text)


@dataclass(frozen=True, slots=True)
class Sampler:
    """Sampling settings from `make_sampler`."""

    temp: float = 0.0
    top_p: float = 0.0
    min_p: float = 0.0
    min_tokens_to_keep: int = 1
    top_k: int = 0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.0
    xtc_special_tokens: tuple[int, ...] = ()


def make_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: Iterable[int] = (),
) -> Sampler:
    """mlx-lm's `make_sampler`: greedy at `temp=0`, else top-p, min-p, XTC and top-k
    filtering in mlx-lm's order."""
    return Sampler(
        temp,
        top_p,
        min_p,
        min_tokens_to_keep,
        top_k,
        xtc_probability,
        xtc_threshold,
        tuple(xtc_special_tokens),
    )


@dataclass(frozen=True, slots=True)
class LogitsProcessors:
    """Logit bias and penalties from `make_logits_processors`."""

    logit_bias: dict[int, float] = field(default_factory=dict)
    repetition_penalty: float = 0.0
    repetition_context_size: int = 20
    presence_penalty: float = 0.0
    presence_context_size: int = 20
    frequency_penalty: float = 0.0
    frequency_context_size: int = 20


def make_logits_processors(
    logit_bias: dict[int, float] | None = None,
    repetition_penalty: float | None = None,
    repetition_context_size: int = 20,
    presence_penalty: float | None = None,
    presence_context_size: int = 20,
    frequency_penalty: float | None = None,
    frequency_context_size: int = 20,
) -> LogitsProcessors:
    """mlx-lm's `make_logits_processors`: bias, then repetition, presence and frequency
    penalties over the last tokens (the prompt included)."""
    return LogitsProcessors(
        dict(logit_bias or {}),
        repetition_penalty or 0.0,
        repetition_context_size,
        presence_penalty or 0.0,
        presence_context_size,
        frequency_penalty or 0.0,
        frequency_context_size,
    )


@dataclass(frozen=True, slots=True)
class GenerationResponse:
    """One generated token, as mlx-lm's. `peak_memory` is in GB; the last response has
    a `finish_reason` ("stop" or "length")."""

    text: str
    token: int
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: float
    finish_reason: str | None
    from_draft: bool = False


def load(
    path_or_hf_repo: str | os.PathLike[str], revision: str | None = None
) -> tuple[LocalModel, Tokenizer]:
    """mlx-lm's `load`: a local directory, or a Hub id downloaded into the Hugging Face
    cache (`HF_TOKEN`, `HF_HUB_OFFLINE` apply)."""
    model = LocalModel._wrap(_native._Model.load(os.fspath(path_or_hf_repo), revision))
    return model, Tokenizer(model)


def stream_generate(
    model: LocalModel,
    tokenizer: Tokenizer,
    prompt: str | Sequence[int],
    max_tokens: int = 256,
    *,
    sampler: Sampler | None = None,
    logits_processors: LogitsProcessors | None = None,
    seed: int | None = None,
) -> Iterator[GenerationResponse]:
    """mlx-lm's `stream_generate`: one response per token. `prompt` is text (encoded with
    the tokenizer's special tokens) or token ids."""
    if not isinstance(model, LocalModel) or not isinstance(tokenizer, Tokenizer):
        raise TypeError("pass the model and tokenizer from nuvec.lm.load")
    if sampler is not None and not isinstance(sampler, Sampler):
        raise TypeError(
            "sampler must come from make_sampler; custom sampling functions are not supported"
        )
    if logits_processors is not None and not isinstance(logits_processors, LogitsProcessors):
        raise TypeError("logits_processors must come from make_logits_processors")
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    ids = tokenizer.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
    s = sampler or Sampler()
    p = logits_processors or LogitsProcessors()
    stream = model._model.stream(
        ids,
        max_tokens,
        (
            s.temp,
            s.top_p,
            s.min_p,
            s.min_tokens_to_keep,
            s.top_k,
            s.xtc_probability,
            s.xtc_threshold,
            list(s.xtc_special_tokens),
        ),
        (
            list(p.logit_bias.items()),
            p.repetition_penalty,
            p.repetition_context_size,
            p.presence_penalty,
            p.presence_context_size,
            p.frequency_penalty,
            p.frequency_context_size,
        ),
        seed,
    )
    for response in stream:
        yield GenerationResponse(*response)


def generate(
    model: LocalModel,
    tokenizer: Tokenizer,
    prompt: str | Sequence[int],
    verbose: bool = False,
    **kwargs: Any,
) -> str:
    """mlx-lm's `generate`: the generated text. `verbose` prints it as it comes, then the
    token rates and peak memory."""
    text = ""
    response = None
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        if verbose:
            print(response.text, end="", flush=True)
        text += response.text
    if verbose and response is not None:
        print()
        print("=" * 10)
        print(f"Prompt: {response.prompt_tokens} tokens, {response.prompt_tps:.3f} tokens-per-sec")
        print(
            f"Generation: {response.generation_tokens} tokens, {response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {response.peak_memory:.3f} GB")
    return text
