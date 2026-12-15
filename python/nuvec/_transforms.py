"""Composable transformations of Python functions over nuvec arrays."""

from collections.abc import Callable, Sequence
from functools import wraps
from typing import overload

from . import _native
from ._array import Array, asarray

Function = Callable[..., Array]


def _run(
    mode: str,
    fn: Function,
    inputs: Sequence[Array],
    axes: Sequence[int | None] = (),
    out_axis: int = 0,
    vectors: Sequence[Array] = (),
) -> list[Array]:
    def trace(args: list[_native.Tensor]) -> _native.Tensor:
        result = fn(*(Array._wrap(a) for a in args))
        if not isinstance(result, Array):
            raise TypeError(
                f"{mode} expects a function returning one nuvec.Array, got {type(result).__name__}"
            )
        return result._tensor

    results = _native.transform(
        mode,
        trace,
        [asarray(x)._tensor for x in inputs],
        axes,
        out_axis,
        [asarray(v)._tensor for v in vectors],
    )
    return [Array._wrap(t) for t in results]


@overload
def value_and_grad(fn: Function, argnums: int = 0) -> Callable[..., tuple[Array, Array]]: ...
@overload
def value_and_grad(
    fn: Function, argnums: Sequence[int]
) -> Callable[..., tuple[Array, tuple[Array, ...]]]: ...
def value_and_grad(
    fn: Function, argnums: int | Sequence[int] = 0
) -> Callable[..., tuple[Array, Array | tuple[Array, ...]]]:
    """Return a function computing the scalar value and gradients in one trace."""
    indices = (argnums,) if isinstance(argnums, int) else tuple(argnums)

    @wraps(fn)
    def wrapped(*args: Array) -> tuple[Array, Array | tuple[Array, ...]]:
        value, *grads = _run("grad", fn, args, indices)
        return value, grads[0] if isinstance(argnums, int) else tuple(grads)

    return wrapped


@overload
def grad(fn: Function, argnums: int = 0) -> Function: ...
@overload
def grad(fn: Function, argnums: Sequence[int]) -> Callable[..., tuple[Array, ...]]: ...
def grad(
    fn: Function, argnums: int | Sequence[int] = 0
) -> Callable[..., Array | tuple[Array, ...]]:
    """Differentiate a scalar-valued function over positional array arguments."""
    differentiated = value_and_grad(fn, argnums)

    @wraps(fn)
    def wrapped(*args: Array) -> Array | tuple[Array, ...]:
        return differentiated(*args)[1]

    return wrapped


def vmap(fn: Function, in_axes: int | Sequence[int | None] = 0, out_axis: int = 0) -> Function:
    """Map over an axis per argument. Use None for shared arguments."""

    @wraps(fn)
    def wrapped(*args: Array) -> Array:
        axes = (in_axes,) * len(args) if isinstance(in_axes, int) else tuple(in_axes)
        if len(axes) != len(args):
            raise ValueError("in_axes must have one entry per argument")
        return _run("vmap", fn, args, axes, out_axis)[0]

    return wrapped


def jvp(fn: Function, primals: Sequence[Array], tangents: Sequence[Array]) -> tuple[Array, Array]:
    """Return the function value and its directional derivative."""
    value, tangent = _run("jvp", fn, primals, vectors=tangents)
    return value, tangent


def vjp(
    fn: Function, primals: Sequence[Array], cotangent: Array
) -> tuple[Array, tuple[Array, ...]]:
    """Return the value and one vector-Jacobian product per input."""
    value, *grads = _run("vjp", fn, primals, vectors=[cotangent])
    return value, tuple(grads)


def compile(fn: Function) -> Function:
    """Cache a pure array function by input signature and stream.

    Python side effects occur at trace time. Pass changing values as arguments.
    """
    import weakref

    def trace(args: list[_native.Tensor]) -> _native.Tensor:
        result = fn(*(Array._wrap(a) for a in args))
        if not isinstance(result, Array):
            raise TypeError("compile expects a function returning one nuvec.Array")
        return result._tensor

    # Python owns the callback, so even recursive closures remain visible to GC.
    program = _native.Compiled(weakref.proxy(trace))

    @wraps(fn)
    def wrapped(*args: Array) -> Array:
        _ = trace
        return Array._wrap(program([asarray(a)._tensor for a in args]))

    return wrapped
