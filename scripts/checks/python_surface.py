"""Compare nuvec's Python API with the installed MLX (pinned: mlx==0.33.0).

For each module it lists the MLX names nuvec lacks, checks that every shared function has
MLX's parameters (names, kinds and defaults; MLX's from nanobind's ``__nb_signature__``,
nuvec's from ``inspect.signature``) and prints per-module coverage. Names nuvec leaves
out on purpose are listed in EXCLUDED with the reason; they do not count against coverage.

Fails when a shared function's signature differs or the coverage of a module drops below
its THRESHOLD. Usage: `python scripts/checks/python_surface.py [--verbose]` in an
environment with both packages installed.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import sys
from types import ModuleType

MLX_VERSION = "0.33.0"

# The coverage achieved so far: raise these as names land (the target is 95%).
THRESHOLD = {
    "core": 0.99,
    "random": 1.0,
    "linalg": 1.0,
    "fast": 0.85,
    "array": 1.0,
    "metal": 1.0,
    "nn": 1.0,
    "losses": 1.0,
    "init": 1.0,
    "optimizers": 1.0,
    "utils": 1.0,
}

EXCLUDED = {
    # Out of scope for nuvec's Python API.
    "core.distributed": "multi-process communication is not part of nuvec",
    "core.cuda": "CUDA device control lives in Rust (nuvec::cuda)",
    "core.export_function": "MLX's .mlxfn export format is not supported",
    "core.import_function": "MLX's .mlxfn export format is not supported",
    "core.exporter": "MLX's .mlxfn export format is not supported",
    "core.FunctionExporter": "MLX's .mlxfn export format is not supported",
    "core.export_to_dot": "graph export to DOT is not supported",
    "core.from_dlpack": "zero-copy DLPack needs unsafe code, which the binding forbids",
    "core.ThreadLocalStream": "nuvec streams are thread-local already",
    "core.ArrayLike": "nanobind's implicit-conversion helper type, not an API",
    "fast.cuda_kernel": "custom CUDA source kernels are not supported",
    "fast.precompiled_cuda_kernel": "custom CUDA source kernels are not supported",
    "nn.AllToShardedLinear": "distributed training is not part of nuvec's Python API",
    "nn.ShardedToAllLinear": "distributed training is not part of nuvec's Python API",
    "nn.QuantizedAllToShardedLinear": "distributed training is not part of nuvec's Python API",
    "nn.QuantizedShardedToAllLinear": "distributed training is not part of nuvec's Python API",
    "nn.FullyShardedModule": "distributed training is not part of nuvec's Python API",
    "nn.fully_shard": "distributed training is not part of nuvec's Python API",
    "nn.average_gradients": "distributed training is not part of nuvec's Python API",
}


def mlx_signatures(fn: object) -> list[list[tuple[str, str, str | None]]] | None:
    """MLX's overloads as (name, kind, default source) lists, or None if not a function."""
    sigs = getattr(fn, "__nb_signature__", None)
    if not sigs:
        return None
    out = []
    for entry in sigs:
        text, defaults = entry[0], entry[2] if len(entry) > 2 else ()
        for i in range(len(defaults or ()) - 1, -1, -1):
            text = text.replace(f"\\{i}", f"__d{i}")
        tree = ast.parse(text + ": pass")
        f = tree.body[0]
        assert isinstance(f, ast.FunctionDef)
        a = f.args

        def default(node: ast.expr | None) -> str | None:
            if node is None:
                return None
            if isinstance(node, ast.Name) and node.id.startswith("__d"):
                return repr(defaults[int(node.id[3:])])
            return ast.unparse(node)

        params: list[tuple[str, str, str | None]] = []
        positional = a.posonlyargs + a.args
        pos_defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
        for k, (arg, d) in enumerate(zip(positional, pos_defaults, strict=True)):
            kind = "positional" if k < len(a.posonlyargs) else "either"
            params.append((arg.arg, kind, default(d)))
        if a.vararg:
            params.append((a.vararg.arg, "*", None))
        for arg, d in zip(a.kwonlyargs, a.kw_defaults, strict=True):
            params.append((arg.arg, "keyword", default(d)))
        if a.kwarg:
            params.append((a.kwarg.arg, "**", None))
        out.append(params)
    return out


KINDS = {
    inspect.Parameter.POSITIONAL_ONLY: "positional",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "either",
    inspect.Parameter.VAR_POSITIONAL: "*",
    inspect.Parameter.KEYWORD_ONLY: "keyword",
    inspect.Parameter.VAR_KEYWORD: "**",
}


def nuvec_signature(fn: object) -> list[tuple[str, str, object]] | None:
    try:
        sig = inspect.signature(fn)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return [
        (p.name, KINDS[p.kind], inspect.Parameter.empty if p.default is p.empty else p.default)
        for p in sig.parameters.values()
    ]


def same_default(mlx: str | None, ours: object) -> bool:
    if mlx is None:
        return ours is inspect.Parameter.empty
    if ours is inspect.Parameter.empty:
        return False
    try:
        value = ast.literal_eval(mlx)
    except (ValueError, SyntaxError):
        # An identifier default such as `float32`: nuvec writes the dtype's name.
        return ours == mlx.rsplit(".", 1)[-1] or repr(ours) == mlx
    return value == ours or (isinstance(value, float) and value == ours)


def compare(name: str, mlx_fn: object, our_fn: object) -> str | None:
    theirs = mlx_signatures(mlx_fn)
    if theirs is None:
        return None
    ours = nuvec_signature(our_fn)
    if ours is None:
        return f"{name}: no signature"
    if len(theirs) > 1:
        # Overloads (arange): nuvec merges them into one signature with the longest names.
        longest = max(theirs, key=len)
        if [p[0] for p in longest] != [p[0] for p in ours]:
            return f"{name}: parameters {[p[0] for p in ours]} != {[p[0] for p in longest]}"
        return None
    expected = theirs[0]
    if expected[:1] and expected[0][0] == "self" and ours[:1] and ours[0][0] == "self":
        # Methods: nanobind declares `self` positional-or-keyword, CPython positional-only.
        expected, ours = expected[1:], ours[1:]
    problems = []
    if [p[0] for p in expected] != [p[0] for p in ours]:
        return f"{name}: parameters {[p[0] for p in ours]} != {[p[0] for p in expected]}"
    for (pname, kind, default), (_, our_kind, our_default) in zip(expected, ours, strict=True):
        if kind != our_kind:
            problems.append(f"{pname} is {our_kind}, MLX {kind}")
        elif not same_default(default, our_default):
            problems.append(f"{pname}={our_default!r}, MLX {default}")
    return f"{name}: " + "; ".join(problems) if problems else None


def public(module: object) -> list[str]:
    return sorted(n for n in dir(module) if not n.startswith("_"))


def check(label: str, mlx: object, ours: object, verbose: bool) -> tuple[float, list[str]]:
    names = [n for n in public(mlx) if f"{label}.{n}" not in EXCLUDED]
    names = [n for n in names if not isinstance(getattr(mlx, n), ModuleType)]
    if label != "core":
        # Python packages also expose their imports (typing names, `math`, `mx`).
        names = [n for n in names if getattr(getattr(mlx, n), "__module__", "mlx").startswith("mlx")]
    missing = [n for n in names if not hasattr(ours, n)]
    mismatches = []
    for n in names:
        if n in missing:
            continue
        problem = compare(f"{label}.{n}", getattr(mlx, n), getattr(ours, n))
        if problem:
            mismatches.append(problem)
    coverage = 1 - len(missing) / max(len(names), 1)
    print(f"{label:7} {len(names) - len(missing):4}/{len(names):<4} {coverage:7.1%}")
    if verbose and missing:
        print("  missing: " + ", ".join(missing))
    return coverage, mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verbose", action="store_true", help="list the missing names")
    args = parser.parse_args()

    import mlx.core as mx
    import mlx.nn as mnn
    import mlx.optimizers as moptim
    import mlx.utils as mutils

    import nuvec as nv
    import nuvec.nn as nn
    import nuvec.optimizers as optim
    import nuvec.utils as utils

    if mx.__version__ != MLX_VERSION:
        print(f"expected mlx=={MLX_VERSION}, found {mx.__version__}", file=sys.stderr)
        return 2
    print(f"{'module':7} {'names':>9} {'coverage':>8}")
    failures: list[str] = []
    modules = {
        "core": (mx, nv),
        "random": (mx.random, nv.random),
        "linalg": (mx.linalg, nv.linalg),
        "fast": (mx.fast, nv.fast),
        "array": (mx.array, nv.array),
        "metal": (mx.metal, nv.metal),
        "nn": (mnn, nn),
        "losses": (mnn.losses, nn.losses),
        "init": (mnn.init, nn.init),
        "optimizers": (moptim, optim),
        "utils": (mutils, utils),
    }
    for label, (theirs, ours) in modules.items():
        coverage, mismatches = check(label, theirs, ours, args.verbose)
        failures += mismatches
        if coverage + 1e-9 < THRESHOLD[label]:
            failures.append(f"{label}: coverage {coverage:.1%} < {THRESHOLD[label]:.1%}")
    for f in failures:
        print("FAIL " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
