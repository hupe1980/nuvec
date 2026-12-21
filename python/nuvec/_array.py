"""Lazy array operations and explicit host transfer."""

from __future__ import annotations

import builtins
import importlib
import math
import operator
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from typing import Any, NamedTuple, Self, TypeVar, overload

import numpy as np
from numpy.typing import DTypeLike, NDArray

from . import _native
from ._device import BackendName

Shape = int | Sequence[int]
Axis = int | Sequence[int] | None


_Destination = TypeVar("_Destination", bound=NDArray[Any])
_guard_reads = ContextVar("nuvec_guard_host_reads", default=False)


@contextmanager
def guard_host_reads() -> Iterator[None]:
    """Reject implicit NumPy conversion and scalar truth tests in this context."""
    token = _guard_reads.set(True)
    try:
        yield
    finally:
        _guard_reads.reset(token)


def _dims(shape: Shape) -> tuple[int, ...]:
    return (
        (operator.index(shape),)
        if isinstance(shape, (int, np.integer))
        else tuple(map(operator.index, shape))
    )


def _axes(axes: Shape, rank: int) -> tuple[int, ...]:
    values = _dims(axes)
    for axis in values:
        if not -rank <= axis < rank:
            raise ValueError(f"axis {axis} is out of bounds for an array of rank {rank}")
    result = tuple(axis % rank for axis in values)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate axes {values} for an array of rank {rank}")
    return result


@cache
def _bfloat16() -> type[np.generic]:
    try:
        scalar: type[np.generic] = importlib.import_module("ml_dtypes").bfloat16
        if not isinstance(scalar, type) or not issubclass(scalar, np.generic):
            raise TypeError("expected a NumPy scalar class")
        dt = np.dtype(scalar)
        if dt.type is not scalar or dt.name != "bfloat16" or dt.itemsize != 2 or not dt.isnative:
            raise TypeError("expected a native two-byte bfloat16 dtype")
    except (ImportError, AttributeError, OSError, TypeError, ValueError, RuntimeError) as exc:
        raise ImportError(
            "Cannot load bfloat16. Install nuvec[bf16] or check your ml-dtypes>=0.5 installation."
        ) from exc
    return scalar


def _dtype(value: DTypeLike) -> np.dtype[Any]:
    if isinstance(value, str) and value == "bfloat16":
        return np.dtype(_bfloat16())
    dt = np.dtype(value).newbyteorder("=")
    if dt.name == "bfloat16" and dt.type is _bfloat16():
        return dt
    if dt.name not in {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
    }:
        raise TypeError(f"nuvec does not support {dt}. Choose a numeric dtype such as float32.")
    return dt


_UNARY = {
    np.negative: "neg",
    np.absolute: "abs",
    np.exp: "exp",
    np.log: "log",
    np.sqrt: "sqrt",
    np.sin: "sin",
    np.cos: "cos",
    np.tanh: "tanh",
    np.log1p: "log1p",
}
_BINARY = {
    np.add: "add",
    np.subtract: "sub",
    np.multiply: "mul",
    np.divide: "div",
    np.power: "pow",
    np.maximum: "max",
    np.minimum: "min",
    np.matmul: "matmul",
    np.equal: "eq",
    np.not_equal: "ne",
    np.less: "lt",
    np.less_equal: "le",
    np.greater: "gt",
    np.greater_equal: "ge",
}
_REDUCE = {np.add: "sum", np.multiply: "prod", np.maximum: "max", np.minimum: "min"}


def _check_reduction(out: object, dtype: DTypeLike | None = None) -> None:
    if out is not None:
        # NumPy retries argmin/argmax on a host copy after TypeError.
        raise ValueError("nuvec arrays are immutable. Omit out= to return a new array.")
    if dtype is not None:
        raise TypeError("Cast the input with .astype(dtype) before reducing.")


class Array:
    """An immutable lazy tensor. Python floats default to float32, NumPy dtypes are preserved."""

    __slots__ = ("_tensor",)
    __array_priority__ = 1000
    _tensor: _native.Tensor

    def __init__(self, data: object, dtype: DTypeLike | None = None):
        if isinstance(data, Array):
            self._tensor = data._tensor if dtype is None else data.astype(dtype)._tensor
            return
        a = np.asarray(data, dtype=None if dtype is None else _dtype(dtype))
        dt = a.dtype
        if dtype is None and not isinstance(data, (np.ndarray, np.generic)):
            if dt.kind == "f":
                dt = np.dtype("float32")
            elif dt.kind == "c":
                dt = np.dtype("complex64")
            elif dt.kind == "i" and (not a.size or (-(2**31) <= a.min() and a.max() < 2**31)):
                dt = np.dtype("int32")
        dt = _dtype(dt)
        flat = np.require(a, dtype=dt, requirements=["C", "A"]).reshape(-1)
        if dt.name == "bfloat16":
            flat = flat.view(np.uint16)
        elif dt.kind == "b":
            flat = flat.view(np.uint8)
        elif dt.kind == "c":
            flat = flat.view(np.float32)
        self._tensor = _native.from_numpy(flat, a.shape, dt.name)

    @classmethod
    def _wrap(cls, tensor: _native.Tensor) -> Self:
        obj = cls.__new__(cls)
        obj._tensor = tensor
        return obj

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return self._tensor.size

    @property
    def dtype(self) -> np.dtype[Any]:
        name = self._tensor.dtype
        return np.dtype(_bfloat16() if name == "bfloat16" else name)

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    @property
    def device(self) -> BackendName:
        return self._tensor.device

    @property
    def is_evaluated(self) -> bool:
        return self._tensor.evaluated

    @property
    def T(self) -> Array:
        return self.transpose()

    def __repr__(self) -> str:
        state = "evaluated" if self.is_evaluated else "lazy"
        return (
            f"nuvec.Array(shape={self.shape}, dtype={self.dtype}, device={self.device!r}, {state})"
        )

    def __len__(self) -> int:
        if not self.ndim:
            raise TypeError("len() of a scalar array")
        return self.shape[0]

    def __bool__(self) -> bool:
        if self.size != 1:
            raise ValueError("truth value of an array with zero or multiple elements is ambiguous")
        if _guard_reads.get():
            raise RuntimeError("implicit truth test blocked. Use bool(x.item()) explicitly.")
        return bool(self._tensor.item())

    def eval(self) -> Self:
        """Evaluate this graph and return the same array."""
        self._tensor.eval()
        return self

    @overload
    def numpy(self, *, out: None = None) -> NDArray[Any]: ...

    @overload
    def numpy(self, *, out: _Destination) -> _Destination: ...

    def numpy(self, *, out: NDArray[Any] | None = None) -> NDArray[Any]:
        """Return a writable snapshot or synchronously fill an exclusive NumPy destination."""
        if out is None:
            return self._tensor.numpy().view(self.dtype).reshape(self.shape)
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a NumPy array")
        dst = np.asarray(out)
        if dst.dtype != self.dtype:
            raise TypeError(f"out must have dtype {self.dtype}, got {dst.dtype}")
        if dst.shape != self.shape:
            raise ValueError(f"out must have shape {self.shape}, got {dst.shape}")
        if not (dst.flags.writeable and dst.flags.c_contiguous and dst.flags.aligned):
            raise ValueError("out must be writable, C-contiguous and aligned")
        if dst.dtype.kind in "bc":
            np.copyto(dst, self.numpy(), casting="no")
        else:
            flat = dst.reshape(-1)
            if dst.dtype.name == "bfloat16":
                flat = flat.view(np.uint16)
            self._tensor.copy_to_numpy(flat)
        return out

    def __array__(self, dtype: DTypeLike | None = None, copy: bool | None = None) -> NDArray[Any]:
        if copy is False:
            raise ValueError("nuvec requires a copy for NumPy export. Use x.numpy().")
        if _guard_reads.get():
            raise RuntimeError("implicit NumPy conversion blocked. Use x.numpy() explicitly.")
        result = self.numpy()
        return result if dtype is None else result.astype(dtype, copy=False)

    def __array_function__(
        self, func: Any, types: tuple[type, ...], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        from ._numpy import HANDLERS

        handler = HANDLERS.get(func)
        if handler is None or any(t is not np.ndarray and not issubclass(t, Array) for t in types):
            return NotImplemented
        return handler(*args, **kwargs)

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        """Keep supported NumPy operations in the lazy graph, including during tracing."""
        if (
            method == "reduce"
            and ufunc in _REDUCE
            and inputs[0] is self
            and kwargs.keys() <= {"axis", "keepdims"}
        ):
            return self._reduce(
                _REDUCE[ufunc], kwargs.get("axis", 0), kwargs.get("keepdims", False)
            )
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc in _UNARY:
            return Array._wrap(self._tensor.unary(_UNARY[ufunc]))
        if ufunc is np.square:
            return self * self
        if ufunc in _BINARY:
            reverse = inputs[0] is not self
            other = inputs[0] if reverse else inputs[1]
            if (
                isinstance(other, (Array, np.generic, int, float, complex, list, tuple))
                or type(other) is np.ndarray
            ):
                return self._binary(_BINARY[ufunc], other, reverse)
        return NotImplemented

    def item(self) -> Any:
        """Read a single element as a Python scalar."""
        if self.size != 1:
            raise ValueError(f"item() needs one element, got shape {self.shape}")
        return self._tensor.item()

    def tolist(self) -> Any:
        return self.numpy().tolist()

    def astype(self, dtype: DTypeLike) -> Array:
        dt = _dtype(dtype)
        return self if dt == self.dtype else Array._wrap(self._tensor.astype(dt.name))

    def reshape(self, shape: Shape, *dims: int) -> Array:
        return Array._wrap(self._tensor.reshape(_dims(shape) + dims))

    def transpose(self, *axes: int | Sequence[int]) -> Array:
        if not axes:
            order = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1:
            order = _dims(axes[0])
        else:
            order = tuple(operator.index(a) for a in axes if isinstance(a, (int, np.integer)))
        if len(axes) > 1 and len(order) != len(axes):
            raise TypeError("pass one permutation or separate axes")
        return Array._wrap(self._tensor.transpose(order))

    def ravel(self) -> Array:
        """Flatten in row-major order."""
        return self.reshape(self.size)

    def squeeze(self, axis: Axis = None) -> Array:
        """Remove singleton dimensions, optionally only at the given axes."""
        shape = self.shape
        if not shape and isinstance(axis, (int, np.integer)) and axis in (0, -1):
            return self
        axes = (
            {i for i, n in enumerate(shape) if n == 1}
            if axis is None
            else set(_axes(axis, len(shape)))
        )
        if not axes:
            return self
        if any(shape[i] != 1 for i in axes):
            raise ValueError(f"cannot squeeze non-singleton axes {axis} of shape {shape}")
        return self.reshape(tuple(n for i, n in enumerate(shape) if i not in axes))

    def expand_dims(self, axis: Shape) -> Array:
        """Insert singleton dimensions at positions in the result."""
        positions = _dims(axis)
        shape = self.shape
        rank = len(shape) + len(positions)
        axes = set(_axes(positions, rank))
        sizes = iter(shape)
        return self.reshape(tuple(1 if i in axes else next(sizes) for i in range(rank)))

    def swapaxes(self, axis1: int, axis2: int) -> Array:
        """Exchange two dimensions."""
        rank = self.ndim
        (i,) = _axes(axis1, rank)
        (j,) = _axes(axis2, rank)
        order = list(range(rank))
        order[i], order[j] = order[j], order[i]
        return self.transpose(order)

    def moveaxis(self, source: Shape, destination: Shape) -> Array:
        """Move axes simultaneously, preserving the order of the remaining axes."""
        rank = self.ndim
        src, dst = _axes(source, rank), _axes(destination, rank)
        if len(src) != len(dst):
            raise ValueError("source and destination must have the same number of axes")
        order = [i for i in range(rank) if i not in src]
        for position, axis in sorted(zip(dst, src, strict=True)):
            order.insert(position, axis)
        return self.transpose(order)

    def count_nonzero(self, axis: Axis = None, keepdims: bool = False) -> Array:
        """Count nonzero elements without synchronizing with the host."""
        return count_nonzero(self, axis, keepdims)

    def nonzero(self, *, size: int | None = None) -> tuple[Array, ...]:
        """One vector per axis, padded with -1 when size exceeds the count."""
        return nonzero(self, size=size)

    def argwhere(self, *, size: int | None = None) -> Array:
        """One row per matching element, one column per input axis."""
        return argwhere(self, size=size)

    def flatnonzero(self, *, size: int | None = None, fill_value: int = -1) -> Array:
        """Return flat positions. Omit size to synchronize on the exact count."""
        return flatnonzero(self, size=size, fill_value=fill_value)

    def masked_select(
        self, mask: object, *, size: int | None = None, fill_value: complex = 0
    ) -> Array:
        """Select in row-major order. Pass size for a fully lazy result."""
        return masked_select(self, mask, size=size, fill_value=fill_value)

    def take(self, indices: object, axis: int | None = None, *, mode: str = "raise") -> Array:
        """Select positions from an axis or the flat array. Use clip for graph indices."""
        return take(self, indices, axis, mode=mode)

    def take_along_axis(
        self, indices: object, axis: int | None = -1, *, mode: str = "raise"
    ) -> Array:
        """Select positions per slice, broadcasting the remaining dimensions."""
        return take_along_axis(self, indices, axis, mode=mode)

    def sort(self, axis: int | None = -1) -> Array:
        """Return a stable ascending sort with NaNs last."""
        return sort(self, axis)

    def argsort(self, axis: int | None = -1) -> Array:
        """Return the uint32 permutation for a stable ascending sort."""
        return argsort(self, axis)

    def __getitem__(self, key: Any) -> Array:
        """Basic slicing, boolean masks and broadcast host integer coordinates."""
        keys = key if isinstance(key, tuple) else (key,)
        if builtins.sum(k is Ellipsis for k in keys) > 1:
            raise IndexError("only one ellipsis is allowed")
        if len(keys) == 1 and isinstance(keys[0], Array) and keys[0].dtype == np.bool_:
            mask = keys[0]
            prefix = self.shape[: mask.ndim]
            if mask.shape != prefix:
                raise IndexError(
                    f"boolean mask shape {mask.shape} does not match input shape {self.shape}"
                )
            ids = mask.flatnonzero()
            rows = self.reshape((mask.size, *self.shape[mask.ndim :]))
            return Array._wrap(rows._tensor.gather(ids._tensor, 0, False))
        if any(isinstance(k, (list, tuple, np.ndarray, bool, np.bool_, Array)) for k in keys):
            from ._indexing import advanced

            return advanced(self, keys)
        missing = self.ndim - builtins.sum(k is not None and k is not Ellipsis for k in keys)
        if missing < 0:
            raise IndexError(f"too many indices for shape {self.shape}")
        indices: list[tuple[int | None, int | None, int]] = []
        shape: list[int] = []
        for k in keys if any(k is Ellipsis for k in keys) else keys + (Ellipsis,):
            if k is None:
                shape.append(1)
            elif k is Ellipsis:
                shape.extend(self.shape[len(indices) : len(indices) + missing])
                indices.extend([(None, None, 1)] * missing)
            else:
                n = self.shape[len(indices)]
                if isinstance(k, slice):
                    start, stop, step = k.indices(n)
                    shape.append(len(range(start, stop, step)))
                    indices.append(
                        (0, 0, 1)
                        if not shape[-1]
                        else (start, None if step < 0 and stop == -1 else stop, step)
                    )
                elif isinstance(k, (int, np.integer)) and not isinstance(k, bool):
                    i = int(k)
                    if i < -n or i >= n:
                        raise IndexError(
                            f"index {i} is out of bounds for axis {len(indices)} of size {n}"
                        )
                    i = i % n
                    indices.append((i, i + 1, 1))
                else:
                    raise TypeError("use an integer, slice, None or ellipsis for indexing")
        out = Array._wrap(self._tensor.slice(indices))
        return out if tuple(shape) == out.shape else out.reshape(shape)

    def _binary(self, name: str, other: object, reverse: bool = False) -> Array:
        rhs = (
            other
            if name != "matmul" and type(other) in (bool, int, float)
            else asarray(other)._tensor
        )
        return Array._wrap(self._tensor.binary(name, rhs, reverse))

    def _reduce(self, name: str, axis: Axis, keepdims: bool, ddof: int = 0) -> Array:
        # NumPy permits scalar axis 0 or -1 for ufunc reductions only.
        if (
            self.ndim == 0
            and name in _REDUCE.values()
            and isinstance(axis, (int, np.integer))
            and axis in (0, -1)
        ):
            axis = None
        axes = tuple(range(self.ndim)) if axis is None else _dims(axis)
        return Array._wrap(self._tensor.reduce(name, axes, keepdims, ddof))

    def __add__(self, other: object) -> Array:
        return self._binary("add", other)

    def __radd__(self, other: object) -> Array:
        return self._binary("add", other, True)

    def __sub__(self, other: object) -> Array:
        return self._binary("sub", other)

    def __rsub__(self, other: object) -> Array:
        return self._binary("sub", other, True)

    def __mul__(self, other: object) -> Array:
        return self._binary("mul", other)

    def __rmul__(self, other: object) -> Array:
        return self._binary("mul", other, True)

    def __truediv__(self, other: object) -> Array:
        return self._binary("div", other)

    def __rtruediv__(self, other: object) -> Array:
        return self._binary("div", other, True)

    def __pow__(self, other: object) -> Array:
        return self._binary("pow", other)

    def __rpow__(self, other: object) -> Array:
        return self._binary("pow", other, True)

    def __matmul__(self, other: object) -> Array:
        return self._binary("matmul", other)

    def __rmatmul__(self, other: object) -> Array:
        return self._binary("matmul", other, True)

    def __lt__(self, other: object) -> Array:
        return self._binary("lt", other)

    def __le__(self, other: object) -> Array:
        return self._binary("le", other)

    def __gt__(self, other: object) -> Array:
        return self._binary("gt", other)

    def __ge__(self, other: object) -> Array:
        return self._binary("ge", other)

    def __eq__(self, other: object) -> Array:  # type: ignore[override]
        return self._binary("eq", other)

    def __ne__(self, other: object) -> Array:  # type: ignore[override]
        return self._binary("ne", other)

    def __neg__(self) -> Array:
        return Array._wrap(self._tensor.unary("neg"))

    def __abs__(self) -> Array:
        return Array._wrap(self._tensor.unary("abs"))

    def sum(
        self,
        axis: Axis = None,
        keepdims: bool = False,
        *,
        out: object = None,
        dtype: DTypeLike | None = None,
    ) -> Array:
        _check_reduction(out, dtype)
        return self._reduce("sum", axis, keepdims)

    def mean(
        self,
        axis: Axis = None,
        keepdims: bool = False,
        *,
        out: object = None,
        dtype: DTypeLike | None = None,
    ) -> Array:
        _check_reduction(out, dtype)
        return self._reduce("mean", axis, keepdims)

    def max(self, axis: Axis = None, keepdims: bool = False, *, out: object = None) -> Array:
        _check_reduction(out)
        return self._reduce("max", axis, keepdims)

    def min(self, axis: Axis = None, keepdims: bool = False, *, out: object = None) -> Array:
        _check_reduction(out)
        return self._reduce("min", axis, keepdims)

    def prod(
        self,
        axis: Axis = None,
        keepdims: bool = False,
        *,
        out: object = None,
        dtype: DTypeLike | None = None,
    ) -> Array:
        _check_reduction(out, dtype)
        return self._reduce("prod", axis, keepdims)

    def var(
        self,
        axis: Axis = None,
        keepdims: bool = False,
        *,
        ddof: int = 0,
        out: object = None,
        dtype: DTypeLike | None = None,
    ) -> Array:
        """Variance with divisor N - ddof. Pass ddof=1 for sample variance."""
        _check_reduction(out, dtype)
        return self._reduce("var", axis, keepdims, ddof)

    def std(
        self,
        axis: Axis = None,
        keepdims: bool = False,
        *,
        ddof: int = 0,
        out: object = None,
        dtype: DTypeLike | None = None,
    ) -> Array:
        """Standard deviation with divisor N - ddof."""
        _check_reduction(out, dtype)
        return self._reduce("std", axis, keepdims, ddof)

    def argmax(
        self, axis: int | None = None, keepdims: bool = False, *, out: object = None
    ) -> Array:
        """First maximum index along an axis or in flattened order."""
        _check_reduction(out)
        if self.ndim == 0 and axis in (0, -1):
            axis = None
        return Array._wrap(self._tensor.arg_reduce(True, keepdims, axis))

    def argmin(
        self, axis: int | None = None, keepdims: bool = False, *, out: object = None
    ) -> Array:
        """First minimum index along an axis or in flattened order."""
        _check_reduction(out)
        if self.ndim == 0 and axis in (0, -1):
            axis = None
        return Array._wrap(self._tensor.arg_reduce(False, keepdims, axis))


def asarray(data: object, dtype: DTypeLike | None = None) -> Array:
    """Reuse a nuvec array or snapshot array-like data into owned storage."""
    if isinstance(data, Array):
        return data if dtype is None else data.astype(dtype)
    return Array(data, dtype)


def zeros(shape: Shape, dtype: DTypeLike = np.float32) -> Array:
    return Array._wrap(_native.fill(_dims(shape), _dtype(dtype).name, False))


def ones(shape: Shape, dtype: DTypeLike = np.float32) -> Array:
    return Array._wrap(_native.fill(_dims(shape), _dtype(dtype).name, True))


def arange(
    start: float,
    stop: float | None = None,
    step: float = 1,
    *,
    dtype: DTypeLike | None = None,
) -> Array:
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        bounds = (start, stop, step)
        if any(isinstance(v, (float, np.floating)) for v in bounds):
            dtype = np.float32
        else:
            dtype = np.int32 if all(-(2**31) <= v < 2**31 for v in bounds) else np.int64
    if step == 0:
        raise ValueError("arange step must be nonzero")
    return Array(np.arange(start, stop, step, dtype=_dtype(dtype)))


def reshape(x: Array, shape: Shape) -> Array:
    return x.reshape(shape)


def transpose(x: Array, axes: Sequence[int] | None = None) -> Array:
    return x.T if axes is None else x.transpose(axes)


def ravel(x: Array) -> Array:
    return x.ravel()


def squeeze(x: Array, axis: Axis = None) -> Array:
    return x.squeeze(axis)


def expand_dims(x: Array, axis: Shape) -> Array:
    return x.expand_dims(axis)


def swapaxes(x: Array, axis1: int, axis2: int) -> Array:
    return x.swapaxes(axis1, axis2)


def moveaxis(x: Array, source: Shape, destination: Shape) -> Array:
    return x.moveaxis(source, destination)


def _axis_input(x: Array, axis: int | None) -> tuple[Array, int]:
    if axis is None:
        return x.ravel(), 0
    (i,) = _axes(operator.index(axis), x.ndim)
    return x, i


def _check_host(indices: object) -> None:
    if isinstance(indices, Array):
        raise TypeError(
            "indexing needs host indices. Use nv.masked_select(..., size=k) for device masks or take(..., mode='clip') for lazy integers."
        )
    if isinstance(indices, (tuple, list)):
        for item in indices:
            _check_host(item)


def _host_indices(indices: object) -> NDArray[Any]:
    _check_host(indices)
    host = np.array(indices, copy=True)
    if not host.size and isinstance(indices, (list, tuple)):
        host = host.astype(np.int32)
    if host.dtype.kind not in "iub":
        raise TypeError("use integer indices or a boolean mask")
    return host


def _validate_bounds(host: NDArray[Any], n: int) -> None:
    if host.size:
        low, high = int(host.min()), int(host.max())
        if low < -n or high >= n:
            raise IndexError(
                f"index {low if low < -n else high} is out of bounds for axis of size {n}"
            )


def _positions(indices: object, n: int, mode: str) -> Array:
    if mode not in ("raise", "clip"):
        raise ValueError("mode must be 'raise' or 'clip'")
    if isinstance(indices, Array):
        if mode != "clip":
            raise TypeError(
                "strict bounds need host indices. Use mode='clip' for lazy indices or pass indices.numpy() explicitly."
            )
        dt = indices.dtype
        if dt.kind not in "iu":
            raise TypeError("indices must be integers")
        if not n and indices.size:
            raise IndexError("cannot select from an empty axis")
        if not indices.size:
            return indices
        # Clip before narrowing, including for uint64 indices above i64::MAX.
        if dt.kind == "i":
            indices = maximum(indices, 0)
        if n - 1 < np.iinfo(dt).max:
            indices = minimum(indices, n - 1)
        return indices.astype(np.uint32)

    # Check and import the same snapshot even if the caller mutates its array.
    host = _host_indices(indices)
    if host.dtype.kind == "b":
        raise TypeError("take indices must be integers")
    if mode == "clip" and host.size:
        if not n:
            raise IndexError("cannot select from an empty axis")
        np.clip(host, 0, builtins.min(n - 1, int(np.iinfo(host.dtype).max)), out=host)
    else:
        _validate_bounds(host, n)
    return Array(host, dtype=np.int32 if n <= 2**31 else np.int64)


def take(x: Array, indices: object, axis: int | None = None, *, mode: str = "raise") -> Array:
    """Replace one axis by the index shape. Omit axis to flatten first."""
    a, i = _axis_input(x, axis)
    idx = _positions(indices, a.shape[i], mode)
    return Array._wrap(a._tensor.gather(idx._tensor, i, False))


def take_along_axis(
    x: Array, indices: object, axis: int | None = -1, *, mode: str = "raise"
) -> Array:
    """Gather per slice. Use mode='clip' to consume lazy integer tensors."""
    a, i = _axis_input(x, axis)
    idx = _positions(indices, a.shape[i], mode)
    return Array._wrap(a._tensor.gather(idx._tensor, i, True))


def sort(x: Array, axis: int | None = -1) -> Array:
    """Stable ascending sort, with NaNs last. Pass axis=None to flatten."""
    a, i = _axis_input(x, axis)
    return Array._wrap(a._tensor.ordered(i, False))


def argsort(x: Array, axis: int | None = -1) -> Array:
    """Return uint32 indices in stable ascending order."""
    a, i = _axis_input(x, axis)
    return Array._wrap(a._tensor.ordered(i, True))


def broadcast_to(x: Array, shape: Shape) -> Array:
    return Array._wrap(x._tensor.broadcast_to(_dims(shape)))


def stack(arrays: Sequence[object], axis: int = 0) -> Array:
    return Array._wrap(_native.join([asarray(a)._tensor for a in arrays], axis, True))


def concatenate(arrays: Sequence[object], axis: int | None = 0) -> Array:
    items = [asarray(a) for a in arrays]
    if axis is None:
        items = [a.ravel() for a in items]
        axis = 0
    return Array._wrap(_native.join([a._tensor for a in items], axis, False))


def count_nonzero(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    """Count all nonzero elements along the selected axes as int32."""
    return x._reduce("count_nonzero", axis, keepdims)


def _capacity(size: int) -> int:
    if isinstance(size, (bool, np.bool_)):
        raise TypeError("size must be an integer")
    size = operator.index(size)
    if not 0 <= size < 2**31 - 1:
        raise ValueError("size must be nonnegative and below 2147483647")
    return size


def flatnonzero(x: Array, *, size: int | None = None, fill_value: int = -1) -> Array:
    """Return int32 positions in row-major order. Omit size to read the exact count."""
    capacity = None if size is None else _capacity(size)
    return Array._wrap(x._tensor.flatnonzero(capacity, operator.index(fill_value)))


def nonzero(x: Array, *, size: int | None = None) -> tuple[Array, ...]:
    """One int32 index vector per axis. Use size to avoid synchronizing on the count."""
    if not x.ndim:
        raise ValueError("nonzero requires at least one axis. Use flatnonzero for a scalar.")
    ids = flatnonzero(x, size=size)
    return tuple(Array._wrap(t) for t in ids._tensor.coordinates(x.shape))


def argwhere(x: Array, *, size: int | None = None) -> Array:
    """Group coordinates by match. Fixed-size padding rows contain only -1."""
    if not x.ndim:
        rows = flatnonzero(x, size=size).size
        return zeros((rows, 0), dtype=np.int32)
    return stack(nonzero(x, size=size), axis=1)


def masked_select(
    x: Array, mask: object, *, size: int | None = None, fill_value: complex = 0
) -> Array:
    """Broadcast a boolean mask to x. Omit size for exact length or pass it for tracing."""
    if size is not None:
        size = _capacity(size)
    if not isinstance(mask, Array):
        _check_host(mask)
        mask = asarray(mask)
    if mask.dtype != np.bool_:
        raise TypeError("masked_select requires a boolean mask")
    if not isinstance(fill_value, (bool, int, float, complex, np.number, np.bool_)):
        raise TypeError("fill_value must be a scalar")
    mask = broadcast_to(mask, x.shape)
    if size is None:
        return x[mask]
    fill = Array(fill_value, dtype=x.dtype)
    if not x.size:
        return broadcast_to(fill, (size,))
    if not size:
        return x.ravel()[:0]
    ids = flatnonzero(mask, size=size)
    # Padding is -1, a valid gather position on nonempty inputs. The
    # condition removes both its value and its gradient.
    values = Array._wrap(x.ravel()._tensor.gather(ids._tensor, 0, False))
    return where(ids >= 0, values, fill)


def where(condition: object, x: object, y: object) -> Array:
    return Array._wrap(
        _native.select(asarray(condition)._tensor, asarray(x)._tensor, asarray(y)._tensor)
    )


def maximum(x: Array, y: object) -> Array:
    return x._binary("max", y)


def minimum(x: Array, y: object) -> Array:
    return x._binary("min", y)


def softmax(x: Array, axis: Axis = -1) -> Array:
    return x._reduce("softmax", axis, False)


def exp(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("exp"))


def log(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("log"))


def sqrt(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("sqrt"))


def sin(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("sin"))


def cos(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("cos"))


def tanh(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("tanh"))


def relu(x: Array) -> Array:
    """Return max(x, 0) elementwise, preserving NaNs."""
    return maximum(x, 0.0)


def sigmoid(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("sigmoid"))


def silu(x: Array) -> Array:
    """Apply the sigmoid linear unit, x * sigmoid(x)."""
    return x * sigmoid(x)


def swiglu(gate: Array, x: Array) -> Array:
    """Gate x with silu(gate), broadcasting compatible shapes."""
    return silu(gate) * x


def log1p(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("log1p"))


def scaled_dot_product_attention(
    q: Array, k: Array, v: Array, *, scale: float | None = None, causal: bool = False
) -> Array:
    """Attention on (batch, heads, length, features). Causal queries align to the last key."""
    if scale is None:
        if q.ndim != 4 or q.shape[-1] == 0:
            raise ValueError("attention requires 4-D queries with a positive head width")
        scale = 1.0 / math.sqrt(q.shape[-1])
    return Array._wrap(q._tensor.attention(k._tensor, v._tensor, scale, causal))


def rope(x: Array, *, offset: int = 0, traditional: bool = False, base: float = 10000.0) -> Array:
    """Rotate [batch, ..., tokens, width] heads, pairing halves or adjacent features."""
    if x.ndim < 3 or not x.shape[-1] or x.shape[-1] % 2:
        raise ValueError("rope expects [batch, ..., tokens, even positive width]")
    if isinstance(offset, bool) or not isinstance(traditional, bool) or isinstance(base, bool):
        raise TypeError("rope expects integer offset, boolean traditional and numeric base")
    offset = operator.index(offset)
    if not 0 <= offset < 2**24 or offset + x.shape[-2] > 2**24:
        raise ValueError("rope positions must be in [0, 2**24) for float32 precision")
    if not 1 <= base <= float(np.finfo(np.float32).max):
        raise ValueError("rope base must be a finite float32 value of at least one")
    return Array._wrap(x._tensor.rope(offset, traditional, base))


def rms_norm(x: Array, weight: Array | None = None, *, eps: float = 1e-6) -> Array:
    """Normalize the last axis by sqrt(mean(x²) + eps), then apply optional 1-D weights."""
    return Array._wrap(x._tensor.rms_norm(None if weight is None else weight._tensor, eps))


def rsqrt(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("rsqrt"))


def erf(x: Array) -> Array:
    return Array._wrap(x._tensor.unary("erf"))


def sum(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    return x.sum(axis, keepdims)


def mean(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    return x.mean(axis, keepdims)


def max(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    return x.max(axis, keepdims)


def min(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    return x.min(axis, keepdims)


def prod(x: Array, axis: Axis = None, keepdims: bool = False) -> Array:
    return x.prod(axis, keepdims)


def var(x: Array, axis: Axis = None, keepdims: bool = False, *, ddof: int = 0) -> Array:
    """Variance with divisor N - ddof. Pass ddof=1 for sample variance."""
    return x.var(axis, keepdims, ddof=ddof)


def std(x: Array, axis: Axis = None, keepdims: bool = False, *, ddof: int = 0) -> Array:
    """Standard deviation with divisor N - ddof."""
    return x.std(axis, keepdims, ddof=ddof)


def argmax(x: Array, axis: int | None = None, keepdims: bool = False) -> Array:
    """First maximum index along an axis or in flattened order."""
    return x.argmax(axis, keepdims)


def argmin(x: Array, axis: int | None = None, keepdims: bool = False) -> Array:
    """First minimum index along an axis or in flattened order."""
    return x.argmin(axis, keepdims)


def save_safetensors(tensors: dict[str, Array]) -> bytes:
    """Evaluate named arrays and return a Safetensors snapshot without metadata."""
    if not isinstance(tensors, dict) or not all(isinstance(t, Array) for t in tensors.values()):
        raise TypeError("expected a dictionary of named nuvec arrays")
    return _native.save_safetensors({key: value._tensor for key, value in tensors.items()})


class TensorInfo(NamedTuple):
    """Shape, canonical dtype name and payload size from a checkpoint header."""

    shape: tuple[int, ...]
    dtype: str
    nbytes: int


def inspect_safetensors(path: str | os.PathLike[str]) -> dict[str, TensorInfo]:
    """Validate a local header and list tensors in file order without reading their values."""
    return {
        name: TensorInfo(tuple(shape), dtype, size)
        for name, shape, dtype, size in _native.inspect_safetensors(os.fspath(path))
    }


def load_safetensors(
    data: bytes | str | os.PathLike[str], *, names: Sequence[str] | None = None
) -> dict[str, Array]:
    """Load owned arrays from bytes or a local path. Paths allow exact tensor selection."""
    if isinstance(data, bytes):
        if names is not None:
            raise TypeError("tensor selection requires a local path")
        state = _native.load_safetensors(data)
    else:
        if names is not None and (
            isinstance(names, (str, bytes, bytearray)) or not isinstance(names, Sequence)
        ):
            raise TypeError("expected a sequence of tensor names")
        state = _native.load_safetensors_path(os.fspath(data), names)
    return {key: Array._wrap(t) for key, t in state.items()}
