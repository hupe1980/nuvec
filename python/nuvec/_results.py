"""Bounded result trees for joint execution and compiled output layouts."""

from typing import NamedTuple

from . import _native
from ._array import Array
from ._quantized import Quantized

_Result = Array | Quantized | tuple["_Result", ...]


def _collect(
    value: object,
    leaves: list[_native.Tensor],
    layout: list[int] | None,
    operation: str,
    path: str,
    depth: int = 0,
) -> None:
    # Compiled output layouts only encode tuples and single arrays.
    if layout is None and type(value) is Quantized:
        if len(leaves) + 3 > 65536:
            raise TypeError(f"{operation} {path} exceeds 65536 result leaves")
        leaves.extend((value.weight._tensor, value.scales._tensor, value.biases._tensor))
        return
    if type(value) is not tuple or not value:
        expected = "a nuvec.Array" if layout is not None else "a nuvec.Array, nuvec.Quantized,"
        raise TypeError(
            f"{operation} {path} must be {expected} or a nonempty plain tuple, got {type(value).__name__}"
        )
    if depth >= 32:
        raise TypeError(f"{operation} {path} exceeds 32 tuple levels")
    # Shared subtrees can expand exponentially even at modest depth.
    if len(leaves) + len(value) > 65536:
        raise TypeError(f"{operation} {path} exceeds 65536 result leaves")
    if layout is not None:
        layout.append(len(value))
    for i, child in enumerate(value):
        if isinstance(child, Array):
            if len(leaves) >= 65536:
                raise TypeError(f"{operation} {path}[{i}] exceeds 65536 result leaves")
            if layout is not None:
                layout.append(0)
            leaves.append(child._tensor)
        else:
            _collect(child, leaves, layout, operation, f"{path}[{i}]", depth + 1)


def _flatten(result: object) -> tuple[list[_native.Tensor], list[int]]:
    if isinstance(result, Array):
        return [result._tensor], []
    leaves: list[_native.Tensor] = []
    layout: list[int] = []
    _collect(result, leaves, layout, "compile", "output")
    return leaves, layout


def _handles(arrays: tuple[_Result, ...], operation: str) -> list[_native.Tensor]:
    handles: list[_native.Tensor] = []
    expanded = False
    for i, value in enumerate(arrays):
        if isinstance(value, Array):
            if expanded and len(handles) >= 65536:
                raise TypeError(f"{operation} args[{i}] exceeds 65536 result leaves")
            handles.append(value._tensor)
        else:
            expanded = True
            _collect(value, handles, None, operation, f"args[{i}]")
    return handles


class CudaProfile(NamedTuple):
    """Static CUDA eligibility for pending operations under default settings."""

    status: str
    code: str
    operation: str
    remedy: str


def cuda_profile(*arrays: _Result) -> CudaProfile:
    """Inspect pending operations offline. Evaluated arrays count as inputs.

    Returns candidate, experimental or unsupported. Check device readiness separately.
    """
    return CudaProfile(*_native.cuda_profile(_handles(arrays, "cuda_profile")))


class CudaSupport(NamedTuple):
    """Current CUDA admission decision for a graph and host."""

    status: str
    code: str
    operation: str
    remedy: str


def cuda_support(*arrays: _Result) -> CudaSupport:
    """Check graph, host and release support without submitting work.

    May initialize CUDA. A compatible graph alone cannot establish qualification.
    """
    return CudaSupport(*_native.cuda_support(_handles(arrays, "cuda_support")))


def eval_qualified_cuda(*arrays: _Result) -> None:
    """Recheck CUDA support and raise RuntimeError before submission on refusal.

    No current build is qualified. Never changes the device or retries on CPU.
    """
    _native.eval_qualified_cuda(_handles(arrays, "eval_qualified_cuda"))


def validate(*arrays: _Result) -> None:
    """Check array and packed component graphs without executing pending work.

    Accepts nested plain tuples. Packing geometry is checked by the consuming operation.
    """
    _native.validate(_handles(arrays, "validate"))


def eval(*arrays: _Result) -> None:
    """Complete arrays, packed weights and nested result tuples together."""
    _native.evaluate(_handles(arrays, "eval"))
