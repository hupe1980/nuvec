"""Affine weights shared by packing, restoration and direct projection."""

from dataclasses import KW_ONLY, dataclass

from ._array import Array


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
