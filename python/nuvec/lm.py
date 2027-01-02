"""Load, inspect and run language models, with mlx-lm's `load`, `generate`,
`stream_generate` and `batch_generate`."""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import astuple, dataclass, field
from typing import Any, Self

from . import _native


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A function the model wants called. `arguments` is JSON text; `valid` says that it is
    a complete object, not that it fits the tool's schema."""

    id: str | None
    name: str
    arguments: str
    valid: bool


@dataclass(frozen=True, slots=True)
class Completion:
    """An answer and its token counts. Prompt tokens include chat formatting;
    `cached_tokens` of them were read before, by the session or in the batch.

    `message` continues the conversation: append it to the messages. A string stop can
    hide generated tokens. Times are seconds after encoding.
    """

    text: str
    reasoning: str
    tool_calls: tuple[ToolCall, ...]
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    finish_reason: str
    first_token_time: float | None
    first_text_time: float | None
    message: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of an answer: text, reasoning or a whole tool call. The last one has the
    `completion`."""

    text: str = ""
    reasoning: str = ""
    tool_call: ToolCall | None = None
    completion: Completion | None = None


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """Local source selection, readiness and original weight layout in bytes.

    `on_demand` bytes stay in the files and are read as they are needed.
    """

    directory: str
    revision: str | None
    family: str | None
    model: str
    text: str
    bytes: int
    mapped: int
    copied: int
    on_demand: int
    issues: tuple[dict[str, str], ...]
    warnings: tuple[str, ...]
    files: tuple[dict[str, Any], ...]
    selection: str
    quantization: str | None
    version: int


def inspect(source: str | os.PathLike[str], revision: str | None = None) -> Checkpoint:
    """Inspect metadata without loading weights or downloading a model. `revision` is a
    branch, tag or commit in the local cache."""
    report = json.loads(_native._inspect(os.fspath(source), revision))
    for key in ("issues", "warnings", "files"):
        report[key] = tuple(report[key])
    return Checkpoint(**report)


def _caller() -> int:
    """The `stacklevel` at which a warning names the code that called this module."""
    level, frame = 1, sys._getframe(1)
    while frame.f_back and frame.f_code.co_filename == __file__:
        level, frame = level + 1, frame.f_back
    return level


def _messages(messages: Any) -> str:
    """Chat messages as JSON, checked: a template drops what it does not know."""
    if isinstance(messages, dict):
        raise TypeError("the prompt is one message; pass a list of messages")
    messages = list(messages)
    for message in messages:
        if not isinstance(message, dict):
            raise TypeError(f"a message is a dict, not {type(message).__name__}")
        if not isinstance(message.get("role"), str):
            raise ValueError('a message needs a role, such as "user"')  # noqa: TRY004
    return json.dumps(messages)


class _Answers:
    """What a `LocalModel` and a `Batch` answer."""

    _model: Any
    _batch: Any = None

    def stream(
        self,
        prompt: str | Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str = "auto",
        strict: bool = False,
        schema: Any = None,
        regex: str | None = None,
        grammar: str | None = None,
        max_tokens: int = 2048,
        min_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 0.0,
        top_k: int = 0,
        min_p: float = 0.0,
        xtc_probability: float = 0.0,
        xtc_threshold: float = 0.1,
        repetition_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        logit_bias: dict[int, float] | None = None,
        seed: int | None = None,
        stop: str | Iterable[str] = (),
        session: Session | None = None,
        template: dict[str, Any] | None = None,
    ) -> Iterator[Chunk]:
        """Answer messages, or complete a text. Greedy by default.

        Messages go through the checkpoint's chat template; reasoning and calls of `tools`
        arrive apart from the text. `template` holds the template's variables, such as
        `{"enable_thinking": False}`; one that it does not read gives a warning. Leaving the
        loop ends the generation.

        `schema` makes the text JSON that fits a JSON schema (a dict, or a Pydantic model);
        `regex` and `grammar` (Lark, in llguidance's dialect) constrain it likewise.
        `tool_choice="required"` makes the model call a tool, a tool's name that one, with
        arguments that fit its schema; `"none"` withholds the tools. `strict=True` holds calls
        to their schemas also when the model decides. Reasoning stays free.

        With a `session`, only the part of the prompt that it has not read yet runs.
        """
        if min(max_tokens, min_tokens, top_k) < 0:
            raise ValueError("max_tokens, min_tokens and top_k must be nonnegative")
        sampler = make_sampler(
            temperature,
            top_p,
            min_p,
            top_k=top_k,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
        )
        penalties = make_logits_processors(
            logit_bias,
            repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        template = dict(template or {})
        text = prompt if isinstance(prompt, str) else None
        messages = "" if isinstance(prompt, str) else _messages(prompt)
        if text is not None and (tools or template):
            names = " and ".join(["tools"] * bool(tools) + ["template"] * bool(template))
            raise TypeError(f"{names}: only messages have a chat template, and the prompt is text")
        stops: list[str] = []
        for s in (stop,) if isinstance(stop, str) else stop:
            if len(stops) == 64:
                raise ValueError("at most 64 stop strings")
            if not isinstance(s, str):
                raise TypeError("expected a string delimiter")
            if not 0 < len(s) <= 1024 or len(s.encode()) > 1024:
                raise ValueError("each stop must have 1 to 1024 UTF-8 bytes")
            stops.append(s)
        if tool_choice == "none":
            tools, tool_choice, strict = (), "auto", False
        calls = tool_choice if strict or tool_choice != "auto" else None
        constraint = _constraint(schema, regex, grammar, calls)
        if calls and not tools:
            raise TypeError(f"{'strict' if strict else 'tool_choice'} needs tools")
        if unread := template and self._model.unread(list(template), bool(tools)):
            warnings.warn(
                f"the chat template does not read {', '.join(unread)}",
                stacklevel=_caller(),
            )
        if tools:
            template["tools"] = list(tools)
        chunks = self._model.chunks(
            text,
            messages,
            json.dumps(template),
            max_tokens,
            min_tokens,
            sampler._native(),
            penalties._native(),
            seed,
            stops,
            constraint,
            None if session is None else session._session,
            self._batch,
        )
        return _collect(chunks)

    def generate(
        self,
        prompt: str | Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] = (),
        tool_choice: str = "auto",
        strict: bool = False,
        schema: Any = None,
        regex: str | None = None,
        grammar: str | None = None,
        max_tokens: int = 2048,
        min_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 0.0,
        top_k: int = 0,
        min_p: float = 0.0,
        xtc_probability: float = 0.0,
        xtc_threshold: float = 0.1,
        repetition_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        logit_bias: dict[int, float] | None = None,
        seed: int | None = None,
        stop: str | Iterable[str] = (),
        session: Session | None = None,
        template: dict[str, Any] | None = None,
    ) -> Completion:
        """The whole answer of `stream`, which describes the options."""
        for chunk in self.stream(
            prompt,
            tools=tools,
            tool_choice=tool_choice,
            strict=strict,
            schema=schema,
            regex=regex,
            grammar=grammar,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            logit_bias=logit_bias,
            seed=seed,
            stop=stop,
            session=session,
            template=template,
        ):
            if chunk.completion is not None:
                return chunk.completion
        raise RuntimeError("incomplete generation")


class LocalModel(_Answers):
    """Load one local directory or cached repository ID for repeated requests.

    `float32=True` computes in float32 instead of the checkpoint's bfloat16: slower, but
    `score` and `embed` then hardly depend on what runs together. `adapter_path` is a directory
    that `nuvec lora` or `mlx_lm.lora` wrote.
    """

    def __init__(
        self,
        source: str | os.PathLike[str],
        *,
        float32: bool = False,
        adapter_path: str | os.PathLike[str] | None = None,
    ):
        self._model = _native._Model(os.fspath(source), float32, adapter_path)

    @classmethod
    def _wrap(cls, native: Any) -> LocalModel:
        model = cls.__new__(cls)
        model._model = native
        return model

    def session(self, path: str | os.PathLike[str] | None = None) -> Session:
        """What this model has read of a conversation: nothing, or what `Session.save` wrote."""
        return Session(self, path)

    def embed(
        self, texts: Sequence[str], *, prompt: str | None = None, dimensions: int | None = None
    ) -> _native.array:
        """One float32 row of length 1 per text, from an embedding checkpoint such as
        `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`. The product of two rows is their
        cosine similarity.

        `prompt` names the checkpoint's instruction in front of every text: Qwen3-Embedding
        wants "query" for questions and none for passages. `dimensions` keeps the first
        features of a model trained for it.
        """
        vectors: _native.array = self._model.embed(texts, prompt, dimensions)
        return vectors

    def score(
        self,
        prompts: Sequence[str | Sequence[dict[str, Any]] | Sequence[int]],
        answers: Sequence[str],
        *,
        template: dict[str, Any] | None = None,
    ) -> _native.array:
        """How strongly the model expects each of `answers` next after each prompt, without
        generating: float32 logits, one row per prompt. The `softmax` of a row gives the
        answers' shares.

        A prompt is text, messages or token ids; an answer is one token, such as "yes" or
        "A". `template` holds variables of the messages' chat template.
        """
        if isinstance(prompts, str) or isinstance(answers, str):
            raise TypeError("score takes a list of prompts and a list of answers")
        variables = json.dumps(template or {})
        rows = []
        for prompt in prompts:
            if isinstance(prompt, str):
                rows.append(self._model.encode(prompt, True))
            elif len(prompt) and isinstance(prompt[0], dict):
                rows.append(self._model.chat_ids(_messages(prompt), variables))
            else:
                rows.append(list(prompt))
        scores: _native.array = self._model.score(rows, list(answers))
        return scores

    def batch(
        self,
        *,
        max_batch: int | None = None,
        max_waiting: int | None = None,
        shared_prefixes: int | None = None,
        memory: int | None = None,
    ) -> Batch:
        """Answers requests from many threads together, with this model's methods.

        `max_batch` (32) requests run at once, as far as `memory` bytes (90% of what is free)
        hold their state; `max_waiting` (1,024) more wait, and the next one raises `queue.Full`.
        A prompt that starts like one of the last `shared_prefixes` (16) reads only the rest;
        0 keeps requests from learning, by how fast they are, what others have sent.
        """
        return Batch(self, self._model.batch(max_batch, max_waiting, shared_prefixes, memory))


class SequenceClassifier:
    """A BERT or DeBERTa-v2 cross-encoder, which ranks passages for a question or tells whether
    one sentence follows from another: a local directory or a cached repository ID with
    `model.safetensors`, computed in float32.

    It takes what a tokenizer gives for pairs of texts, padded behind the tokens:

        model = SequenceClassifier("cross-encoder/nli-deberta-v3-small")
        logits = model.logits(**tokenizer(premises, claims, padding=True, return_tensors="np"))
    """

    def __init__(self, source: str | os.PathLike[str]):
        self._model = _native._SequenceClassifier(os.fspath(source))

    @property
    def labels(self) -> list[str]:
        """The names of the classes, in the order of the logits."""
        return self._model.labels

    @property
    def max_tokens(self) -> int:
        """The most tokens a row can have."""
        return self._model.max_tokens

    def logits(
        self, input_ids: Any, attention_mask: Any, token_type_ids: Any = None
    ) -> _native.array:
        """The raw logits of each row, `[batch, labels]` in float32, before any sigmoid or
        softmax. The arguments are integers `[batch, tokens]`; rows of similar length run
        together, whatever they are padded to."""
        return self._model.logits(input_ids, attention_mask, token_type_ids)


class Batch(_Answers):
    """Answers requests from many threads together: `LocalModel.batch`.

    `stream` and `generate` are the model's. Leaving the loop over a stream cancels its
    request. As a context manager it closes at the end.
    """

    def __init__(self, model: LocalModel, native: Any):
        self._model, self._batch = model._model, native

    def stats(self) -> dict[str, int]:
        """Requests `waiting`, `reading` their prompts and `running`, state `kept` for others,
        `nbytes` of all state and its `memory_limit`, and in total `preemptions`,
        `prompt_tokens`, `cached_tokens` that were not read again and `generated_tokens`."""
        return dict(self._batch.stats())

    def close(self) -> None:
        """Take no more requests. Running answers go on."""
        self._batch.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Session:
    """Keeps what a model has read, so that the next prompt runs only from where it differs.

    Pass it to every request of a conversation, with the whole conversation as the prompt.
    It answers one request at a time.
    """

    def __init__(self, model: LocalModel, path: str | os.PathLike[str] | None = None):
        self._session = _native._Session(model._model, path)

    @property
    def tokens(self) -> int:
        """How many tokens it holds."""
        return int(self._session.tokens)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write it to a file for `LocalModel.session(path)`."""
        self._session.save(path)


def _constraint(
    schema: Any, regex: str | None, grammar: str | None, calls: str | None
) -> tuple[str, str] | None:
    """The kind and the text of what the output must look like."""
    if schema is not None:
        if hasattr(schema, "model_json_schema"):
            schema = schema.model_json_schema()
        schema = json.dumps(schema)
    given = [
        (kind, text)
        for kind, text in (
            ("schema", schema),
            ("regex", regex),
            ("grammar", grammar),
            ("tools", calls),
        )
        if text is not None
    ]
    if len(given) > 1:
        raise TypeError(
            "only one of schema, regex, grammar and strict or forced tool calls can apply"
        )
    return given[0] if given else None


def _collect(chunks: Any) -> Iterator[Chunk]:
    text, reasoning, calls = [], [], []
    for piece, thought, call, end in chunks:
        text.append(piece)
        reasoning.append(thought)
        if call is not None:
            calls.append(ToolCall(*call))
        completion = None
        if end is not None:
            prompt_tokens, cached, generated_tokens, reason, first_token, first_text, message = end
            completion = Completion(
                "".join(text),
                "".join(reasoning),
                tuple(calls),
                prompt_tokens,
                cached,
                generated_tokens,
                reason,
                first_token,
                first_text,
                json.loads(message),
            )
        yield Chunk(piece, thought, calls[-1] if call else None, completion)


class Tokenizer:
    """The model's tokenizer and chat template, as mlx-lm's `TokenizerWrapper`."""

    def __init__(self, model: LocalModel):
        self._model = model._model

    @property
    def eos_token(self) -> str | None:
        return self._special("eos_token")[0]

    @property
    def eos_token_id(self) -> int | None:
        return self._special("eos_token")[1]

    @property
    def bos_token(self) -> str | None:
        return self._special("bos_token")[0]

    @property
    def bos_token_id(self) -> int | None:
        return self._special("bos_token")[1]

    @property
    def chat_template(self) -> str | None:
        source: str | None = self._model.chat_template
        return source

    def _special(self, name: str) -> tuple[str | None, int | None]:
        return self._model.special_token(name) or (None, None)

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

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        return str(self._model.decode(list(ids), skip_special_tokens))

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
        (`enable_thinking=False`, `tools=[...]`).

        With `add_generation_prompt=True` the ids are the prompt that `LocalModel` reads for
        these messages: `<|im_end|>` in a message is text there. Encoding the rendered text
        makes it a control token.
        """
        conversation, variables = _messages(messages), json.dumps(kwargs)
        if tokenize:
            return list(
                self._model.chat_ids(
                    conversation, variables, add_generation_prompt, continue_final_message
                )
            )
        return str(
            self._model.chat(conversation, add_generation_prompt, continue_final_message, variables)
        )


@dataclass(frozen=True, slots=True)
class Sampler:
    """Sampling settings from `make_sampler`."""

    temp: float = 0.0
    top_p: float = 0.0
    min_p: float = 0.0
    min_tokens_to_keep: int = 1
    top_k: int = 0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    xtc_special_tokens: tuple[int, ...] = ()

    def _native(self) -> tuple[Any, ...]:
        return astuple(self)


def make_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.1,
    xtc_special_tokens: Iterable[int] | None = None,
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
        tuple(xtc_special_tokens or ()),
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

    def _native(self) -> tuple[Any, ...]:
        return (list(self.logit_bias.items()), *astuple(self)[1:])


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
    """One generated token, as mlx-lm's without `logprobs`. `peak_memory` is in GB; the
    last response has a `finish_reason` ("stop" or "length")."""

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
    path_or_hf_repo: str | os.PathLike[str],
    *,
    revision: str | None = None,
    adapter_path: str | os.PathLike[str] | None = None,
    float32: bool = False,
) -> tuple[LocalModel, Tokenizer]:
    """mlx-lm's `load`: a local directory, or a Hub id downloaded into the Hugging Face
    cache (`HF_TOKEN`, `HF_HUB_OFFLINE` apply). `adapter_path` and `float32`: as
    `LocalModel`'s."""
    native = _native._Model.load(os.fspath(path_or_hf_repo), revision, float32, adapter_path)
    model = LocalModel._wrap(native)
    return model, Tokenizer(model)


def stream_generate(
    model: LocalModel,
    tokenizer: Tokenizer,
    prompt: str | Sequence[int],
    max_tokens: int = 256,
    *,
    sampler: Sampler | None = None,
    logits_processors: LogitsProcessors | Sequence[LogitsProcessors] | None = None,
    seed: int | None = None,
) -> Iterator[GenerationResponse]:
    """mlx-lm's `stream_generate`: one response per token. `prompt` is text (encoded with
    the tokenizer's special tokens) or token ids."""
    drawing, penalties = _checked(model, tokenizer, sampler, logits_processors)
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    ids = tokenizer.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
    stream = model._model.stream(
        ids,
        max_tokens,
        drawing,
        penalties,
        seed,
    )
    for response in stream:
        yield GenerationResponse(*response)


@dataclass(frozen=True, slots=True)
class BatchStats:
    """Of `batch_generate`, as mlx-lm's: tokens, seconds and tokens per second. Prompts read
    while others generate count as generation time. `peak_memory` is in GB."""

    prompt_tokens: int
    prompt_tps: float
    prompt_time: float
    generation_tokens: int
    generation_tps: float
    generation_time: float
    peak_memory: float


@dataclass(frozen=True, slots=True)
class BatchResponse:
    """The answers of `batch_generate`, in the order of the prompts."""

    texts: list[str]
    stats: BatchStats
    token_ids: list[list[int]] | None = None


def batch_generate(
    model: LocalModel,
    tokenizer: Tokenizer,
    prompts: Sequence[Sequence[int]],
    *,
    max_tokens: int | Sequence[int] = 128,
    verbose: bool = False,
    return_token_ids: bool = False,
    sampler: Sampler | None = None,
    logits_processors: LogitsProcessors | Sequence[LogitsProcessors] | None = None,
    completion_batch_size: int = 32,
    prefill_step_size: int = 2048,
) -> BatchResponse:
    """mlx-lm's `batch_generate`: the answers to prompts of token ids, computed together.
    `max_tokens` is one limit or one per prompt."""
    drawing, penalties = _checked(model, tokenizer, sampler, logits_processors)
    limits = [max_tokens] * len(prompts) if isinstance(max_tokens, int) else list(max_tokens)
    if len(limits) != len(prompts):
        raise ValueError(f"{len(limits)} max_tokens for {len(prompts)} prompts")
    done = 0

    def finished() -> None:
        nonlocal done
        done += 1
        if verbose:
            print(f"[batch_generate] Finished processing {done}/{len(prompts)}", end="\r")

    ids, prompt_time, generation_time = model._model.batch_generate(
        [[int(t) for t in p] for p in prompts],
        limits,
        drawing,
        penalties,
        completion_batch_size,
        prefill_step_size,
        finished,
    )
    read, made = sum(map(len, prompts)), sum(map(len, ids))
    stats = BatchStats(
        read,
        read / max(prompt_time, 1e-9),
        prompt_time,
        made,
        made / max(generation_time, 1e-9),
        generation_time,
        _native.get_peak_memory() / 1e9,
    )
    if verbose:
        print(f"\n[batch_generate] Prompt: {read} tokens, {stats.prompt_tps:.3f} tokens-per-sec")
        print(
            f"[batch_generate] Generation: {made} tokens, {stats.generation_tps:.3f} tokens-per-sec"
        )
        print(f"[batch_generate] Peak memory: {stats.peak_memory:.3f} GB")
    texts = [tokenizer.decode(t) for t in ids]
    return BatchResponse(texts, stats, ids if return_token_ids else None)


def _checked(
    model: LocalModel,
    tokenizer: Tokenizer,
    sampler: Sampler | None,
    logits_processors: LogitsProcessors | Sequence[LogitsProcessors] | None,
) -> tuple[Any, Any]:
    if not isinstance(model, LocalModel) or not isinstance(tokenizer, Tokenizer):
        raise TypeError("pass the model and tokenizer from nuvec.lm.load")
    if sampler is not None and not isinstance(sampler, Sampler):
        raise TypeError(
            "sampler must come from make_sampler; custom sampling functions are not supported"
        )
    processors = logits_processors or LogitsProcessors()
    if isinstance(processors, (list, tuple)) and len(processors) == 1:
        processors = processors[0]  # mlx-lm's type is a list
    if not isinstance(processors, LogitsProcessors):
        raise TypeError("logits_processors must come from one make_logits_processors")
    return (sampler or Sampler())._native(), processors._native()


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
