"""Inspect and run an offline language model."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from . import _native


@dataclass(frozen=True, slots=True)
class Completion:
    """Visible text and termination details. Times are seconds after prompt encoding."""

    text: str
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
    report = json.loads(_native.inspect(os.fspath(source)))
    for field in ("issues", "warnings", "files"):
        report[field] = tuple(report[field])
    return Checkpoint(**report)


class LocalModel:
    """Load one local directory or cached repository ID for repeated requests."""

    def __init__(self, source: str | os.PathLike[str]):
        self._model = _native.Model(os.fspath(source))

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
