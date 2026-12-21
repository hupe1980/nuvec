"""Affine weights shared by packing, restoration and direct projection."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass

from ._array import Array, concatenate
from ._device import device


@dataclass(frozen=True, slots=True, eq=False)
class Quantized:
    """Packed uint32 codes and per-group floating scales and biases.

    Use explicit components for imported weights. The first operation checks
    their shapes and types using the same rules as the Rust API.
    """

    weight: Array
    scales: Array
    biases: Array
    _: KW_ONLY
    group_size: int = 64
    bits: int = 4

    def __post_init__(self) -> None:
        if not all(isinstance(a, Array) for a in self.arrays):
            raise TypeError("weight, scales and biases must be nuvec arrays")

    @staticmethod
    def concat_rows(weights: Sequence["Quantized"]) -> "Quantized":
        """Join compatible matrices along their output rows without repacking.

        Evaluate once before repeated projections. The result uses new storage
        when joining multiple matrices. It stays on the input device.
        """
        weights = tuple(weights)
        if not weights:
            raise ValueError("concat_rows requires at least one matrix")
        if not all(isinstance(q, Quantized) for q in weights):
            raise TypeError("concat_rows expects Quantized matrices")
        first = weights[0]
        with device(first.weight.device):
            for q in weights:
                if q.weight.ndim != 2:
                    raise ValueError("concat_rows requires two-dimensional weights")
                if (q.group_size, q.bits) != (first.group_size, first.bits):
                    raise ValueError("concat_rows requires matching group sizes and bit counts")
                for part, ref in zip(q.arrays, first.arrays, strict=True):
                    if part.device != first.weight.device:
                        raise ValueError("concat_rows requires all components on the same device")
                    if part._tensor.dtype != ref._tensor.dtype or part.shape[1:] != ref.shape[1:]:
                        raise ValueError(
                            "concat_rows requires matching component dtypes and widths"
                        )
                _ = q.columns  # Validate each layout before row counts can mask errors.
            if len(weights) == 1:
                return first
            return Quantized(
                concatenate([q.weight for q in weights]),
                concatenate([q.scales for q in weights]),
                concatenate([q.biases for q in weights]),
                group_size=first.group_size,
                bits=first.bits,
            )

    @property
    def columns(self) -> int:
        """Logical row width, checked from packed metadata without evaluation."""
        return self.weight._tensor.packed_columns(
            self.scales._tensor, self.biases._tensor, self.group_size, self.bits
        )

    @property
    def nbytes(self) -> int:
        """Logical bytes of codes, scales and biases without evaluating them.

        Shared components count once per role. This excludes temporary storage
        and allocator overhead and does not validate the packing format.
        """
        return sum(a.nbytes for a in self.arrays)

    @property
    def arrays(self) -> tuple[Array, Array, Array]:
        """Components in storage order, suitable for nv.eval or nv.validate."""
        return self.weight, self.scales, self.biases


def quantize(weight: Array, *, group_size: int = 64, bits: int = 4) -> Quantized:
    """Pack groups along the last axis using affine quantization."""
    w, s, b = weight._tensor.quantize(group_size, bits)
    return Quantized(
        Array._wrap(w), Array._wrap(s), Array._wrap(b), group_size=group_size, bits=bits
    )


def dequantize(q: Quantized) -> Array:
    """Restore the floating weights in the scales' dtype."""
    return Array._wrap(
        q.weight._tensor.dequantize(q.scales._tensor, q.biases._tensor, q.group_size, q.bits)
    )


def quantized_matmul(x: Array, q: Quantized, *, transpose: bool = True) -> Array:
    """Multiply x by packed weights, transposing the weights by default."""
    return Array._wrap(
        x._tensor.quantized_matmul(
            q.weight._tensor, q.scales._tensor, q.biases._tensor, q.group_size, q.bits, transpose
        )
    )
