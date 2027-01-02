"""``random.state``: the key that random functions called without one draw from."""

from collections.abc import Iterator
from typing import Any, SupportsIndex

from ._native import array, random


class _RandomState(list[array]):
    """A list of one key, always this thread's current one. As an input and an output of
    ``compile`` it gives every call new random numbers."""

    def __init__(self) -> None:
        super().__init__([random._state()])

    def __getitem__(self, i: Any) -> Any:
        return [random._state()][i]

    def __setitem__(self, i: Any, key: Any) -> None:
        now = [random._state()]
        now[i] = key
        (new,) = now
        random._set_state(new)

    def __iter__(self) -> Iterator[array]:
        return iter([random._state()])

    def __repr__(self) -> str:
        return repr([random._state()])

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:
        return list, ([random._state()],)


state = _RandomState()
