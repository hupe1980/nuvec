"""Fixed-capacity causal attention for inference (a nuvec addition to ``mlx.nn``)."""

from .. import _native
from .._native import array as Array


class AttentionCache:
    """Fixed-capacity causal attention for one inference layer and one request."""

    __slots__ = ("_cache",)

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool):
            raise TypeError("capacity must be an integer token count")
        self._cache = _native._AttentionCache(capacity)

    @property
    def capacity(self) -> int:
        """Maximum number of tokens per batch entry."""
        return self._cache.capacity

    def __len__(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        """Reset the length, keeping the allocation and its layout."""
        self._cache.clear()

    def truncate(self, length: int) -> None:
        """Roll back to an earlier length between calls."""
        if isinstance(length, bool):
            raise TypeError("length must be an integer token count")
        self._cache.truncate(length)

    def attend(self, q: Array, k: Array, v: Array) -> Array:
        """Append float32 heads and evaluate causal outputs on the input device.

        Overflow preserves the prefix. Append at most capacity - len(cache)
        tokens or replay the prefix in a larger cache. For a new request
        with the same layout, reuse the allocation with clear().
        """
        return self._cache.attend(q, k, v)
