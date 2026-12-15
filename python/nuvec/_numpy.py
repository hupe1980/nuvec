"""NumPy argument order belongs here. Native graph operations live in _array."""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from . import _array as nv
from ._array import Array, Axis, Shape


def _reshape(
    a: Array,
    shape: Shape | None = None,
    order: str = "C",
    *,
    newshape: Shape | None = None,
    copy: bool | None = None,
) -> Array:
    if order != "C" or copy is not None:
        raise ValueError("nuvec reshape requires order='C' and default copy semantics")
    if shape is None:
        shape = newshape
    elif newshape is not None:
        raise TypeError("pass only one shape")
    if shape is None:
        raise TypeError("reshape requires a shape")
    return a.reshape(shape)


def _ravel(a: Array, order: str = "C") -> Array:
    if order != "C":
        raise ValueError("nuvec ravel requires order='C'")
    return a.ravel()


def _broadcast(array: Array, shape: Shape, subok: bool = False) -> Array:
    if subok:
        raise TypeError("nuvec broadcast_to does not support subok=True")
    return nv.broadcast_to(array, shape)


def _join(
    fn: Callable[..., Array],
    arrays: Sequence[object],
    axis: int | None = 0,
    out: object = None,
    *,
    dtype: DTypeLike | None = None,
    casting: str = "same_kind",
) -> Array:
    if out is not None or dtype is not None or casting != "same_kind":
        raise TypeError(
            "nuvec joins require default output, dtype and casting. Cast inputs before joining."
        )
    return fn(arrays, axis)


def _index(
    fn: Callable[..., Array],
    a: Array,
    axis: int | None = None,
    out: object = None,
    *,
    keepdims: bool = False,
) -> Array:
    nv._check_reduction(out)
    return fn(a, axis, keepdims)


def _reduce(
    op: str,
    a: Array,
    axis: Axis = None,
    dtype: DTypeLike | None = None,
    out: object = None,
    keepdims: bool = False,
) -> Array:
    nv._check_reduction(out, dtype)
    return a._reduce(op, axis, keepdims)


def _extreme(
    op: str, a: Array, axis: Axis = None, out: object = None, keepdims: bool = False
) -> Array:
    return _reduce(op, a, axis, None, out, keepdims)


def _spread(
    op: str,
    a: Array,
    axis: Axis = None,
    dtype: DTypeLike | None = None,
    out: object = None,
    ddof: int = 0,
    keepdims: bool = False,
) -> Array:
    nv._check_reduction(out, dtype)
    return a._reduce(op, axis, keepdims, ddof)


def _ordered(
    fn: Callable[..., Array],
    a: Array,
    axis: int | None = -1,
    kind: str | None = None,
    order: object = None,
    *,
    stable: bool | None = None,
) -> Array:
    if kind not in (None, "stable") or order is not None or stable is False:
        raise TypeError("nuvec supports stable ordering of numeric arrays only")
    return fn(a, axis)


def _take(
    a: Array, indices: object, axis: int | None = None, out: object = None, mode: str = "raise"
) -> Array:
    nv._check_reduction(out)
    return nv.take(nv.asarray(a), indices, axis, mode=mode)


HANDLERS: dict[Any, Callable[..., Any]] = {
    np.sort: partial(_ordered, nv.sort),
    np.argsort: partial(_ordered, nv.argsort),
    np.take: _take,
    np.take_along_axis: lambda arr, indices, axis=-1: nv.take_along_axis(
        nv.asarray(arr), indices, axis
    ),
    np.reshape: _reshape,
    np.ravel: _ravel,
    np.transpose: lambda a, axes=None: nv.transpose(a, axes),
    np.swapaxes: lambda a, axis1, axis2: a.swapaxes(axis1, axis2),
    np.moveaxis: lambda a, source, destination: a.moveaxis(source, destination),
    np.squeeze: lambda a, axis=None: a.squeeze(axis),
    np.expand_dims: lambda a, axis: a.expand_dims(axis),
    np.broadcast_to: _broadcast,
    np.flatnonzero: lambda a: nv.flatnonzero(a),
    np.nonzero: lambda a: nv.nonzero(a),
    np.argwhere: lambda a: nv.argwhere(a),
    np.where: lambda condition, *args: (
        nv.where(condition, *args) if args else nv.nonzero(condition)
    ),
    np.stack: partial(_join, nv.stack),
    np.concatenate: partial(_join, nv.concatenate),
    np.shape: lambda a: a.shape,
    np.ndim: lambda a: a.ndim,
    np.size: lambda a, axis=None: a.size if axis is None else a.shape[axis],
    np.count_nonzero: lambda a, axis=None, *, keepdims=False: nv.count_nonzero(a, axis, keepdims),
    np.sum: partial(_reduce, "sum"),
    np.prod: partial(_reduce, "prod"),
    np.mean: partial(_reduce, "mean"),
    np.min: partial(_extreme, "min"),
    np.max: partial(_extreme, "max"),
    np.amin: partial(_extreme, "min"),
    np.amax: partial(_extreme, "max"),
    np.var: partial(_spread, "var"),
    np.std: partial(_spread, "std"),
    np.argmax: partial(_index, nv.argmax),
    np.argmin: partial(_index, nv.argmin),
}
