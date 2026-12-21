"""Lazy neural network layers and losses backed by Nuvec's Rust graph."""

import math
from collections.abc import Callable, Mapping
from ctypes import c_float

from . import _native
from ._array import Array, asarray, rms_norm, softmax
from ._quantized import Quantized, quantized_matmul


class AttentionCache:
    """Fixed-capacity causal attention for one inference layer and one request."""

    __slots__ = ("_cache",)

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool):
            raise TypeError("capacity must be an integer token count")
        self._cache = _native.AttentionCache(capacity)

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
        """Append new float32 heads and evaluate new causal outputs on the input device."""
        return Array._wrap(self._cache.attend(q._tensor, k._tensor, v._tensor))


class Linear:
    """Apply x @ weight.T + bias on the last axis. Weight is [outputs, inputs]."""

    __slots__ = ("bias", "weight")

    def __init__(self, weight: Array, bias: Array | None = None) -> None:
        self.weight = asarray(weight)
        self.bias = None if bias is None else asarray(bias)
        if self.weight.ndim != 2 or not all(self.weight.shape):
            raise ValueError("Linear weight must have nonempty shape [outputs, inputs]")
        if self.bias is not None and self.bias.shape != (self.weight.shape[0],):
            raise ValueError("Linear expects one bias per output")

    def forward(self, x: Array) -> Array:
        bias = None if self.bias is None else self.bias._tensor
        return Array._wrap(x._tensor.linear(self.weight._tensor, bias))

    __call__ = forward


class QuantizedLinear:
    """Apply packed affine weights and an optional per-output bias lazily."""

    __slots__ = ("bias", "q")

    def __init__(self, q: Quantized, bias: Array | None = None) -> None:
        if not isinstance(q, Quantized):
            raise TypeError("expected Quantized weights")
        if q.weight.ndim != 2 or not all(q.weight.shape):
            raise ValueError("weight must be a nonempty matrix of packed words")
        if any(a.device != q.weight.device for a in (q.scales, q.biases)):
            raise ValueError("weight, scales and biases must share a device")
        if bias is not None:
            if not isinstance(bias, Array):
                raise TypeError("bias must be an array")
            if (
                bias.shape != (q.weight.shape[0],)
                or bias.device != q.weight.device
                or bias._tensor.dtype != q.scales._tensor.dtype
            ):
                raise ValueError(
                    "bias must match the scales dtype and device with one value per output"
                )
        _ = q.columns
        self.q = q
        self.bias = bias

    @classmethod
    def from_weights(
        cls, state: Mapping[str, Array], prefix: str = "", *, group_size: int, bits: int
    ) -> "QuantizedLinear":
        """Select weight, scales, biases and optional bias by exact dotted name."""
        if not isinstance(state, Mapping) or not isinstance(prefix, str):
            raise TypeError("expected a tensor mapping and a string prefix")
        base = f"{prefix}." if prefix else ""

        def field(name: str) -> Array:
            key = base + name
            if key not in state:
                raise KeyError(key)
            value = state[key]
            if not isinstance(value, Array):
                raise TypeError(f"{key} must be a nuvec array")
            return value

        if base + "global_scale" in state:
            raise ValueError(f"{base}global_scale is unsupported for affine layers")
        q = Quantized(
            field("weight"), field("scales"), field("biases"), group_size=group_size, bits=bits
        )
        bias = field("bias") if base + "bias" in state else None
        try:
            return cls(q, bias)
        except (ValueError, OverflowError) as exc:
            fields = ", ".join(base + k for k in ("weight", "scales", "biases"))
            if bias is not None:
                fields += f", {base}bias"
            raise ValueError(f"{fields}: {exc}") from exc

    def forward(self, x: Array) -> Array:
        out = quantized_matmul(x, self.q)
        return out if self.bias is None else out + self.bias

    __call__ = forward


def _epsilon(eps: float) -> float:
    value = c_float(eps).value
    if not math.isfinite(value) or value <= 0:
        raise ValueError("eps must be positive and finite in float32")
    return value


def _vector(value: Array | None) -> Array | None:
    if value is None:
        return None
    vector = asarray(value)
    if vector.ndim != 1 or not vector.shape[0]:
        raise ValueError("normalization expects nonempty feature vectors")
    return vector


class RMSNorm:
    """Scale features by their root mean square along the last axis."""

    def __init__(self, weight: Array | None = None, *, eps: float = 1e-5) -> None:
        self.weight = _vector(weight)
        self.eps = _epsilon(eps)

    def forward(self, x: Array) -> Array:
        return rms_norm(x, self.weight, eps=self.eps)

    __call__ = forward


class LayerNorm:
    """Center and normalize the last axis, then apply optional scale and shift."""

    def __init__(
        self, weight: Array | None = None, bias: Array | None = None, *, eps: float = 1e-5
    ) -> None:
        self.weight = _vector(weight)
        self.bias = _vector(bias)
        self.eps = _epsilon(eps)
        if (
            self.weight is not None
            and self.bias is not None
            and self.weight.shape != self.bias.shape
        ):
            raise ValueError("weight and bias must have equal feature widths")

    def forward(self, x: Array) -> Array:
        weight = None if self.weight is None else self.weight._tensor
        bias = None if self.bias is None else self.bias._tensor
        return Array._wrap(x._tensor.layer_norm(weight, bias, self.eps))

    __call__ = forward


class Sequential:
    """Apply one or more array-to-array callables in order."""

    def __init__(self, *layers: Callable[[Array], Array]) -> None:
        if not layers or not all(callable(layer) for layer in layers):
            raise TypeError("Sequential expects one or more callable layers")
        self.layers = layers

    def forward(self, x: Array) -> Array:
        for layer in self.layers:
            x = layer(x)
        return x

    __call__ = forward


class ReLU:
    """Replace negative values with zero."""

    def forward(self, x: Array) -> Array:
        return Array._wrap(x._tensor.unary("relu"))

    __call__ = forward


class GELU:
    """Exact Gaussian error linear unit."""

    def forward(self, x: Array) -> Array:
        return Array._wrap(x._tensor.unary("gelu"))

    __call__ = forward


class Softmax:
    """Normalize scores along the last axis by default."""

    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, x: Array) -> Array:
        return softmax(x, self.axis)

    __call__ = forward


def mse_loss(prediction: Array, target: Array) -> Array:
    """Average squared differences over all elements without broadcasting."""
    return Array._wrap(prediction._tensor.mse_loss(target._tensor))
