"""Function transforms with MLX's signatures: grad, value_and_grad, jvp, vjp, vmap, compile.

Arguments and results are trees of lists, tuples and dicts with array leaves; other leaves
pass through unchanged.
"""

from collections.abc import Callable, Iterator, Sequence
from functools import wraps
from typing import Any

from . import _native
from ._native import array

_COMPILE = True


def _leaves(tree: object, out: list[array] | None = None) -> list[array]:
    out = [] if out is None else out
    if isinstance(tree, array):
        out.append(tree)
    elif isinstance(tree, (list, tuple)):
        for x in tree:
            _leaves(x, out)
    elif isinstance(tree, dict):
        for x in tree.values():
            _leaves(x, out)
    return out


def _rebuild(tree: object, it: Iterator[array]) -> Any:
    if isinstance(tree, array):
        return next(it)
    if isinstance(tree, list):
        return [_rebuild(x, it) for x in tree]
    if isinstance(tree, tuple):
        items = [_rebuild(x, it) for x in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
    if isinstance(tree, dict):
        return {k: _rebuild(v, it) for k, v in tree.items()}
    return tree


def _argnums(
    fname: str, argnums: int | Sequence[int] | None, argnames: str | Sequence[str]
) -> tuple[bool, tuple[int, ...], list[str]]:
    if isinstance(argnames, str):
        argnames = [argnames]
    if argnums is None:
        argnums = 0 if not argnames else ()
    single = isinstance(argnums, int)
    # MLX differentiates each argument once, in order.
    nums = (argnums,) if isinstance(argnums, int) else tuple(sorted(set(argnums)))
    if any(n < 0 for n in nums):
        raise ValueError(f"[{fname}] Can't compute the gradient of negative argument index.")
    return single, nums, list(argnames)


def _differentiable(tree: Any, name: int | str) -> Any:
    """`tree` with its Python numbers as arrays; integers have no gradient."""
    if isinstance(tree, (int, float)) and not isinstance(tree, bool):
        return array(float(tree))
    if isinstance(tree, array):
        if not _native.issubdtype(tree.dtype, _native.DtypeCategory.inexact):
            raise ValueError(
                f"[grad] argument {name!r} holds an array of {tree.dtype}, and only "
                "floating-point and complex arrays have a gradient. Convert it with "
                "astype(float32), or leave it out of argnums."
            )
        return tree
    if isinstance(tree, tuple):
        items = [_differentiable(x, name) for x in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
    if isinstance(tree, list):
        return [_differentiable(x, name) for x in tree]
    if isinstance(tree, dict):
        return {k: _differentiable(v, name) for k, v in tree.items()}
    return tree


def value_and_grad(
    fun: Callable[..., Any],
    argnums: int | Sequence[int] | None = None,
    argnames: str | Sequence[str] = [],
) -> Callable[..., tuple[Any, Any]]:
    """A function returning ``fun``'s value and its gradient with respect to ``argnums``.

    ``fun`` returns a scalar array, or a list or tuple whose first element is the scalar
    loss (the rest are returned as values, without gradients).
    """
    if not callable(fun):
        raise TypeError(f"[value_and_grad] expected a function, not {type(fun).__name__}")
    single, nums, names = _argnums("value_and_grad", argnums, argnames)

    @wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        for n in nums:
            if n >= len(args):
                raise ValueError(
                    f"[value_and_grad] Can't compute the gradient of argument index {n} "
                    f"because the function is called with only {len(args)} positional arguments."
                )
        targets = [_differentiable(args[n], n) for n in nums]
        targets += [_differentiable(kwargs[k], k) for k in names]
        shape: list[Any] = []

        def call(xs: list[array]) -> list[array]:
            new = _rebuild(targets, iter(xs))
            a = list(args)
            for i, n in enumerate(nums):
                a[n] = new[i]
            kw = dict(kwargs)
            for j, k in enumerate(names):
                kw[k] = new[len(nums) + j]
            result = fun(*a, **kw)
            if isinstance(result, array):
                shape[:] = [None]
                return [result]
            if isinstance(result, (list, tuple)) and result and isinstance(result[0], array):
                shape[:] = [result]
                return _leaves(result)
            raise ValueError(
                "[value_and_grad] The return value of the function whose gradient we want to "
                "compute should be either a scalar array or a list with the first value being "
                "a scalar array."
            )

        leaves = _leaves(targets)
        results = _native._transform("grad", call, leaves, [], [], [])
        n_out = len(results) - len(leaves)
        outputs, grads = results[:n_out], results[n_out:]
        value = outputs[0] if shape[0] is None else _rebuild(shape[0], iter(outputs))
        tree = _rebuild(targets, iter(grads))
        if not nums:
            positional = None
        elif single:
            positional = tree[0]
        else:
            positional = tuple(tree[: len(nums)])
        if names:
            return value, (positional, dict(zip(names, tree[len(nums) :], strict=True)))
        return value, positional

    return wrapped


def grad(
    fun: Callable[..., Any],
    argnums: int | Sequence[int] | None = None,
    argnames: str | Sequence[str] = [],
) -> Callable[..., Any]:
    """A function returning the gradient of ``fun`` with respect to ``argnums``."""
    vg = value_and_grad(fun, argnums, argnames)

    @wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return vg(*args, **kwargs)[1]

    return wrapped


def _outputs(fun: Callable[..., Any], fname: str) -> Callable[[list[array]], list[array]]:
    def call(xs: list[array]) -> list[array]:
        result = fun(*xs)
        if isinstance(result, array):
            return [result]
        if isinstance(result, (list, tuple)) and all(isinstance(r, array) for r in result):
            return list(result)
        raise ValueError(f"[{fname}] Return value must be an array or a list of arrays.")

    return call


def _listed(arrays: array | list[array]) -> list[array]:
    return [arrays] if isinstance(arrays, array) else arrays


def jvp(
    fun: Callable[..., Any], primals: array | list[array], tangents: array | list[array]
) -> tuple[list[array], list[array]]:
    """``fun``'s outputs and its Jacobian-vector products with ``tangents``."""
    primals, tangents = _listed(primals), _listed(tangents)
    results = _native._transform("jvp", _outputs(fun, "jvp"), primals, [], [], tangents)
    n = len(results) // 2
    return results[:n], results[n:]


def vjp(
    fun: Callable[..., Any], primals: array | list[array], cotangents: array | list[array]
) -> tuple[list[array], list[array]]:
    """``fun``'s outputs and its vector-Jacobian products with ``cotangents``."""
    primals, cotangents = _listed(primals), _listed(cotangents)
    results = _native._transform("vjp", _outputs(fun, "vjp"), primals, [], [], cotangents)
    n = len(results) - len(primals)
    return results[:n], results[n:]


def vmap(
    fun: Callable[..., Any],
    in_axes: int | None | Sequence[Any] = 0,
    out_axes: int | None | Sequence[Any] = 0,
) -> Callable[..., Any]:
    """Map ``fun`` over an axis of its arguments (``None`` broadcasts an argument)."""

    @wraps(fun)
    def wrapped(*args: Any) -> Any:
        if isinstance(in_axes, (list, tuple)):
            if len(in_axes) != len(args):
                raise ValueError(
                    f"[vmap] The number of in axes ({len(in_axes)}) must match the number "
                    f"of arguments ({len(args)})."
                )
            per_arg = list(in_axes)
        else:
            per_arg = [in_axes] * len(args)
        axes: list[int | None] = []
        for a, ax in zip(args, per_arg, strict=True):
            axes.extend([ax] * len(_leaves(a)))
        shape: list[Any] = []

        def call(xs: list[array]) -> list[array]:
            result = fun(*_rebuild(list(args), iter(xs)))
            shape[:] = [result]
            return _leaves(result)

        leaves = _leaves(list(args))
        if out_axes is None or (
            isinstance(out_axes, (list, tuple)) and any(o is None for o in out_axes)
        ):
            raise ValueError("[vmap] out_axes of None are not supported.")
        per_out = list(out_axes) if isinstance(out_axes, (list, tuple)) else []
        results = _native._transform("vmap", call, leaves, axes, per_out, [])
        if isinstance(out_axes, int) and out_axes != 0:
            results = [_native.moveaxis(r, 0, out_axes) for r in results]
        return _rebuild(shape[0], iter(results))

    return wrapped


def _like(template: object, value: object, out: list[array]) -> list[array]:
    """The leaves of ``value`` at the array positions of ``template`` (``None`` is zero)."""
    if isinstance(template, array):
        out.append(_native.zeros_like(template) if value is None else value)  # type: ignore[arg-type]
    elif isinstance(template, (list, tuple)):
        values = [None] * len(template) if value is None else value
        for t, v in zip(template, values, strict=True):  # type: ignore[call-overload]
            _like(t, v, out)
    elif isinstance(template, dict):
        for k, t in template.items():
            _like(t, None if value is None else value[k], out)  # type: ignore[index]
    return out


class custom_function:
    """A function with its own ``vjp``, ``jvp`` and ``vmap`` rules, as MLX's.

    Decorate the rules with ``@f.vjp`` (``(primals, cotangents, outputs, **kwargs)`` → the
    primals' cotangents), ``@f.jvp`` (``(primals, tangents, **kwargs)`` → the outputs'
    tangents) and ``@f.vmap`` (``(inputs, axes, **kwargs)`` → ``(outputs, out_axes)``).
    One positional argument is passed as itself, several as a tuple; keyword arguments are
    constants. A transform without a rule recomputes ``fun``.
    """

    def __init__(self, fun: Callable[..., Any]) -> None:
        self._fun = fun
        self._vjp: Callable[..., Any] | None = None
        self._jvp: Callable[..., Any] | None = None
        self._vmap: Callable[..., Any] | None = None
        self.__wrapped__ = fun
        self.__doc__ = fun.__doc__
        self.__name__ = getattr(fun, "__name__", "custom_function")

    def vjp(self, rule: Callable[..., Any]) -> "custom_function":
        self._vjp = rule
        return self

    def jvp(self, rule: Callable[..., Any]) -> "custom_function":
        self._jvp = rule
        return self

    def vmap(self, rule: Callable[..., Any]) -> "custom_function":
        self._vmap = rule
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        leaves = _leaves(args)
        single = len(args) == 1
        layout: list[object] = []

        def primals(xs: list[array]) -> Any:
            rebuilt = _rebuild(args, iter(xs))
            return rebuilt[0] if single else rebuilt

        def flat(out: object) -> list[array]:
            if not layout:
                layout.append(out)
            return _leaves(out)

        def outputs(xs: list[array]) -> Any:
            return _rebuild(layout[0], iter(xs))

        def body(xs: list[array]) -> list[array]:
            return flat(self._fun(*_rebuild(args, iter(xs)), **kwargs))

        vjp = jvp = vmap = None
        if self._vjp is not None:
            rule = self._vjp

            def vjp(p: list[array], o: list[array], c: list[array]) -> list[array]:
                r = rule(primals(p), outputs(c), outputs(o), **kwargs)
                if single:
                    if isinstance(r, tuple) and len(r) == 1 and not isinstance(args[0], tuple):
                        r = r[0]
                    return _like(args[0], r, [])
                return _like(args, tuple(r), [])

        if self._jvp is not None:
            jrule = self._jvp

            def jvp(p: list[array], t: list[array]) -> list[array]:
                return _leaves(jrule(primals(p), primals(t), **kwargs))

        if self._vmap is not None:
            vrule = self._vmap

            def vmap(xs: list[array], axes: list[int | None]) -> tuple[list[array], int]:
                axes_tree = _rebuild(args, iter(axes))  # type: ignore[arg-type]
                out, out_axes = vrule(primals(xs), axes_tree[0] if single else axes_tree, **kwargs)
                outs = _leaves(out)
                per = _leaves_any(out_axes) if isinstance(out_axes, (list, tuple)) else [out_axes]
                if len(set(per)) > 1:  # one batch axis for all outputs
                    outs = [_native.moveaxis(o, a, 0) for o, a in zip(outs, per, strict=True)]
                    per = [0]
                return outs, per[0]

        results = _native._CustomFunction(body, vjp, jvp, vmap)(leaves)
        return _rebuild(layout[0], iter(results))


def _leaves_any(tree: object) -> list[Any]:
    if isinstance(tree, (list, tuple)):
        return [y for x in tree for y in _leaves_any(x)]
    return [tree]


def checkpoint(fun: Callable[..., Any]) -> Callable[..., Any]:
    """``fun`` with its intermediates recomputed in the backward pass instead of kept, as
    MLX's ``checkpoint``; random draws repeat the forward pass's."""

    @wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        layout: list[object] = []

        def body(xs: list[array]) -> list[array]:
            out = fun(*_rebuild(args, iter(xs)), **kwargs)
            if not layout:
                layout.append(out)
            return _leaves(out)

        results = _native._CustomFunction(body, checkpoint=True)(_leaves(args))
        return _rebuild(layout[0], iter(results))

    return wrapped


def disable_compile() -> None:
    """Make ``compile`` return functions unchanged."""
    global _COMPILE
    _COMPILE = False


def enable_compile() -> None:
    """Undo ``disable_compile``."""
    global _COMPILE
    _COMPILE = True


def _key(tree: object) -> object:
    if isinstance(tree, array):
        return 0
    if isinstance(tree, (list, tuple)):
        return (type(tree).__name__, tuple(_key(x) for x in tree))
    if isinstance(tree, dict):
        return ("dict", tuple((k, _key(v)) for k, v in tree.items()))
    try:
        hash(tree)
        return ("const", type(tree).__name__, tree)
    except TypeError:
        return ("id", id(tree))


def _assign(tree: object, new: object) -> None:
    # Write the leaves of implicit state back into its containers, in place. The structure
    # may have changed during the trace (an optimizer creating its state on the first
    # step): keys and items the new tree adds are added, those it lacks are removed.
    if isinstance(tree, dict) and isinstance(new, dict):
        for k in [k for k in tree if k not in new]:
            del tree[k]
        for k, x in new.items():
            old = tree.get(k)
            if isinstance(old, (dict, list, tuple)) and type(x) in (dict, list, tuple):
                _assign(old, x)
                if isinstance(old, tuple):
                    tree[k] = _rebuild(old, iter(_leaves(x)))
            else:
                tree[k] = x
    elif isinstance(tree, list) and isinstance(new, list):
        if len(tree) != len(new):
            tree[:] = new
            return
        for i, (old, x) in enumerate(zip(tree, new, strict=True)):
            if isinstance(old, (dict, list, tuple)) and type(x) in (dict, list, tuple):
                _assign(old, x)
            else:
                tree[i] = x
    elif isinstance(tree, tuple) and isinstance(new, tuple):
        for old, x in zip(tree, new, strict=True):
            _assign(old, x)


def compile(
    fun: Callable[..., Any],
    inputs: object | None = None,
    outputs: object | None = None,
    shapeless: bool = False,
) -> Callable[..., Any]:
    """``fun`` traced once per input signature and replayed as one fused graph.

    ``inputs`` and ``outputs`` are trees of state ``fun`` reads and updates implicitly
    (such as a model's parameters); non-array arguments are constants of the trace.
    """
    programs: dict[object, Any] = {}

    @wraps(fun)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if not _COMPILE:
            return fun(*args, **kwargs)
        state_in = [] if inputs is None else _leaves(inputs)
        tree = (args, kwargs)
        key = (_key(tree), len(state_in))
        program = programs.get(key)
        structures: list[Any]
        if program is None:
            structures = []

            def trace(xs: list[array]) -> tuple[list[array], list[int]]:
                n = len(xs) - len(state_in)
                a, kw = _rebuild(tree, iter(xs[:n]))
                if inputs is not None:
                    # The traced state replaces the captured state during the trace.
                    saved = _rebuild(inputs, iter(_leaves(inputs)))
                    _assign(inputs, _rebuild(inputs, iter(xs[n:])))
                try:
                    result = fun(*a, **kw)
                    state_out = (
                        None if outputs is None else _rebuild(outputs, iter(_leaves(outputs)))
                    )
                finally:
                    if inputs is not None:
                        _assign(inputs, saved)
                structures.append((result, state_out))
                return _leaves(result) + _leaves(state_out), [len(structures) - 1]

            program = (_native._Compiled(trace, 64, shapeless), structures)
            programs[key] = program
        native, structures = program
        leaves, layout = native(_leaves(tree) + state_in)
        result, state_out = structures[layout[0]]
        it = iter(leaves)
        value = _rebuild(result, it)
        if outputs is not None:
            _assign(outputs, _rebuild(state_out, it))
        return value

    return wrapped
