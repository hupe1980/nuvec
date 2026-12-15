"""Plan advanced indexing from host keys without reading tensor values."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._array import Array, _host_indices, _validate_bounds


def advanced(x: Array, keys: tuple[Any, ...]) -> Array:
    """Apply basic slicing first, then gather a broadcast batch of coordinates."""
    parts = [
        k if k is None or k is Ellipsis or isinstance(k, slice) else _host_indices(k) for k in keys
    ]
    shape = x.shape
    missing = (
        len(shape)
        - sum(k.ndim if k.dtype.kind == "b" else 1 for k in parts if isinstance(k, np.ndarray))
        - sum(isinstance(k, slice) for k in parts)
    )
    if missing < 0:
        raise IndexError(f"too many indices for shape {shape}")

    # Positions in the original key matter even when an ellipsis spans no axes.
    positions = [i for i, k in enumerate(parts) if isinstance(k, np.ndarray)]
    separated = positions[-1] - positions[0] + 1 != len(positions)
    basic: list[slice | None] = []
    axes: list[int] = []
    coordinates: list[NDArray[Any]] = []
    src = 0
    for part in parts:
        if part is Ellipsis:
            basic.extend([slice(None)] * missing)
            src += missing
        elif part is None or isinstance(part, slice):
            basic.append(part)
            src += int(part is not None)
        elif part.dtype.kind == "b" and part.ndim == 0:
            # A scalar boolean contributes zero or one position on a new axis.
            axes.append(len(basic))
            basic.append(None)
            coordinates.append(np.flatnonzero(part.reshape(1)))
        else:
            if part.dtype.kind == "b":
                expected = shape[src : src + part.ndim]
                # NumPy permits empty mask dimensions even on a nonempty axis.
                if any(m not in (0, n) for m, n in zip(part.shape, expected, strict=True)):
                    raise IndexError(
                        f"boolean mask shape {part.shape} does not match {expected} at axis {src}"
                    )
                if len(positions) == 1:
                    coordinates.append(np.flatnonzero(part))
                    axes.extend(range(len(basic), len(basic) + part.ndim))
                    basic.extend([slice(None)] * part.ndim)
                    src += part.ndim
                    continue
                arrays = part.nonzero()
            else:
                _validate_bounds(part, shape[src])
                arrays = (part,)
            for index in arrays:
                axes.append(len(basic))
                basic.append(slice(None))
                coordinates.append(index)
                src += 1

    view = x if all(k == slice(None) for k in basic) else x[tuple(basic)]
    shape = view.shape
    dims = tuple(shape[i] for i in axes)
    length = math.prod(dims)
    dtype = np.int32 if length <= 2**31 else np.int64
    axis = axes[0]
    if len(axes) == 1:
        idx = Array(coordinates[0], dtype=dtype)
    else:
        if separated:
            view = view.moveaxis(axes, tuple(range(len(axes))))
            axis = 0
            shape = view.shape
        view = view.reshape((*shape[:axis], length, *shape[axis + len(axes) :]))
        if len(positions) == 1:
            # One mask can use flat positions directly, even across many axes.
            idx = Array(coordinates[0], dtype=dtype)
        else:
            idx = _offsets(coordinates, dims, dtype)
    return Array._wrap(view._tensor.gather(idx._tensor, axis, False))


def _offsets(
    coordinates: list[NDArray[Any]], dims: tuple[int, ...], dtype: type[np.int32 | np.int64]
) -> Array:
    """Compute row-major offsets. Broadcast on the device, never into a host grid."""
    shapes = [i.shape for i in coordinates]
    try:
        np.broadcast_shapes(*shapes)
    except ValueError as exc:
        raise IndexError(f"incompatible index shapes {shapes}") from exc

    result: Array | None = None
    for coordinate, size in zip(coordinates, dims, strict=True):
        # Normalize negatives after checking in the original integer width.
        values = coordinate.astype(dtype, copy=False)
        if coordinate.dtype.kind == "i" and values.size:
            np.add(values, size, where=np.less(values, 0), out=values)
        index = Array(values)
        result = index if result is None else result * size + index
    assert result is not None
    return result
