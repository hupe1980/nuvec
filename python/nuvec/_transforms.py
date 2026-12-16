"""Composable transformations of Python functions over nuvec arrays."""

from collections.abc import Callable, Sequence
from functools import wraps
from typing import NamedTuple, Protocol, TypeVar, cast, overload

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


class CacheInfo(NamedTuple):
    """Signature lookups, displacements and retained entries for one function."""

    hits: int
    misses: int
    evictions: int
    currsize: int
    maxsize: int


_R_co = TypeVar("_R_co", bound=Array | tuple[object, ...], covariant=True)


class Compiled(Protocol[_R_co]):
    """A compiled positional array function with an independent trace cache."""

    def __call__(self, *args: Array) -> _R_co: ...
    def cache_info(self) -> CacheInfo: ...


class _Decorator(Protocol):
    def __call__(self, fn: Callable[..., _R_co], /) -> Compiled[_R_co]: ...


def _flatten(result: object) -> tuple[list[_native.Tensor], list[int]]:
    if isinstance(result, Array):
        return [result._tensor], []
    leaves: list[_native.Tensor] = []
    layout: list[int] = []

    stack = [(result, "output", 0)]
    while stack:
        value, path, depth = stack.pop()
        if isinstance(value, Array):
            layout.append(0)
            leaves.append(value._tensor)
        elif type(value) is tuple and value:
            if depth >= 32:
                raise TypeError(f"compile {path} exceeds 32 tuple levels")
            layout.append(len(value))
            for i in reversed(range(len(value))):
                stack.append((value[i], f"{path}[{i}]", depth + 1))
        else:
            raise TypeError(
                f"compile {path} must be a nuvec.Array or a nonempty plain tuple, got {type(value).__name__}"
            )
    return leaves, layout


def _restore(outputs: list[_native.Tensor], layout: list[int]) -> object:
    # Reverse preorder builds children before their parent, without recursive closures.
    stack: list[object] = []
    for size in reversed(layout):
        if size == 0:
            stack.append(Array._wrap(outputs.pop()))
        else:
            stack.append(tuple(stack.pop() for _ in range(size)))
    return stack.pop()


@overload
def compile(fn: Callable[..., _R_co], *, cache_capacity: int = 64) -> Compiled[_R_co]: ...
@overload
def compile(fn: None = None, *, cache_capacity: int = 64) -> _Decorator: ...
def compile(
    fn: Callable[..., _R_co] | None = None, *, cache_capacity: int = 64
) -> Compiled[_R_co] | _Decorator:
    """Compile a pure function returning an array or nested nonempty tuples of arrays.

    Pass changing values as arguments. Python side effects occur at trace time.
    Set cache_capacity to zero to trace every call. Read cache_info() for reuse.
    """
    import sys
    import weakref

    if type(cache_capacity) is not int:
        raise TypeError("cache_capacity must be an integer")
    if not 0 <= cache_capacity <= sys.maxsize:
        raise ValueError(f"cache_capacity must be between 0 and {sys.maxsize}")
    if fn is None:
        return lambda func: compile(func, cache_capacity=cache_capacity)

    def trace(args: list[_native.Tensor]) -> tuple[list[_native.Tensor], list[int]]:
        return _flatten(fn(*(Array._wrap(a) for a in args)))

    # Python owns the callback, so even recursive closures remain visible to GC.
    program = _native.Compiled(weakref.proxy(trace), cache_capacity)

    @wraps(fn)
    def wrapped(*args: Array) -> _R_co:
        _ = trace
        result = program([asarray(a)._tensor for a in args])
        if isinstance(result, _native.Tensor):
            return cast(_R_co, Array._wrap(result))
        return cast(_R_co, _restore(*result))

    def cache_info() -> CacheInfo:
        return CacheInfo(*program.cache_info())

    wrapped.cache_info = cache_info  # type: ignore[attr-defined]
    return cast(Compiled[_R_co], wrapped)
