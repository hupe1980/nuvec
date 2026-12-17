"""Measure completed gradients on an installed build. Compare one contrast per invocation."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

# Each arm names its environment, transform and completion boundary.
CONTRASTS = {
    "release-mode": ("release-eager-flat", "release-compiled-flat"),
    "candidate-mode": ("candidate-eager-flat", "candidate-compiled-flat"),
    "whole": ("candidate-compiled-flat", "candidate-compiled-whole"),
    **{mode: (f"release-{mode}-flat", f"candidate-{mode}-flat") for mode in ("eager", "compiled")},
    **{
        api: (f"release-compiled-{api}", f"candidate-compiled-{api}")
        for api in ("method", "module")
    },
    **{f"mlx-{m}": (f"mlx-{m}-flat", f"candidate-{m}-flat") for m in ("eager", "compiled")},
}
PREFIXES = (1, 10, 100, 1000)
COUNT = 2021


def check(values, n, single):
    import numpy as np

    expected = [(2, (n,))] if single else [(2 * n, ()), (2, (n,)), (1, (n,))]
    for i, (a, (target, shape)) in enumerate(zip(values, expected, strict=True)):
        if a.shape != shape or a.dtype != np.float32:
            raise ValueError(f"output {i} has wrong shape or dtype")
        if not (a == target).all():
            j = int(np.argmax(a != target))
            raise ValueError(f"output {i} at {j}: expected {target}, got {a.flat[j]}")


def trial(arm, device, n):
    import numpy as np

    build, mode, api = arm.split("-")
    reference = build == "mlx"
    if reference:
        import mlx.core as nv

        nv.set_default_device(nv.cpu if device == "cpu" else nv.gpu)
    else:
        import nuvec as nv

    root = Path(nv.__file__).parent
    digest = hashlib.sha256()
    for path in sorted([*root.glob("*.so"), *root.glob("*.py")]):
        digest.update(path.name.encode())
        with path.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    single = api in ("method", "module")
    start = now()
    x = nv.ones((n,), dtype=nv.float32)
    y = x + 1
    nv.eval(x, y)
    if single:

        def fn(a):
            return a * a + a
    else:
        fn = nv.value_and_grad(lambda a, b: (a * b).sum(), argnums=(0, 1))
    if mode == "compiled":
        fn = nv.compile(fn)
    prep = now() - start
    allocator = None
    if not reference and device == "metal":
        from nuvec import _native

        allocator = _native.metal_allocator
    initial = allocator()[0] if allocator else 0
    times = []
    for i in range(COUNT):
        start = now()
        if single:
            r = fn(x)
            if api == "method":
                r.eval()
            else:
                nv.eval(r)
        else:
            r = fn(x, y)
            if api == "whole":
                nv.eval(r)
            else:
                nv.eval(r[0], *r[1])
        times.append(now() - start)
        if i in (0, COUNT - 1):
            leaves = [r] if single else [r[0], *r[1]]
            start = now()
            values = [np.asarray(a) if reference else a.numpy() for a in leaves]
            export = now() - start
            check(values, n, single)
            del leaves, values
    return {
        "metal_allocations": allocator()[0] - initial if allocator else None,
        "arm": arm,
        "build": digest.hexdigest(),
        "version": nv.__version__,
        "checked": True,
        "samples": times,
        "prep_ns": prep,
        "export_ns": export,
        "rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "cache": fn.cache_info()._asdict() if hasattr(fn, "cache_info") else None,
    }


def load(path):
    with path.open("rb") as f:
        data = f.read(131073)
    if len(data) > 131072:
        raise ValueError("oversized trial")
    return json.loads(data)


def compare(rows):
    if len(rows) != 12:
        raise ValueError("need exactly six pairs")
    arms = CONTRASTS[rows[0]["contrast"]]
    cells, builds = {}, {}
    for row in rows:
        if any(
            row[k] != rows[0][k]
            for k in ("session", "contrast", "device", "length", "host", "driver")
        ):
            raise ValueError("mismatched trial identity")
        pair, arm = row["pair"], row["arm"]
        if type(pair) is not int or not 1 <= pair <= 6 or arm not in arms:
            raise ValueError("invalid arm or pair")
        if row["order"] != ("AB" if pair % 2 else "BA") or (pair, arm) in cells:
            raise ValueError("wrong order or duplicate arm")
        if row["position"] != "AB"[arms.index(arm)]:
            raise ValueError("wrong position")
        build = (row["build"], row["version"])
        if builds.setdefault(arm.split("-")[0], build) != build:
            raise ValueError("mismatched build")
        times = row["samples"]
        if (
            row["checked"] is not True
            or not isinstance(times, list)
            or len(times) != COUNT
            or any(type(t) is not int or t <= 0 for t in times)
        ):
            raise ValueError("invalid or unchecked samples")
        cells[pair, arm] = [sum(times[:n]) for n in PREFIXES] + [median(times[21:])]
    if "release" in builds and builds.get("candidate") == builds["release"]:
        raise ValueError("candidate equals release")
    result = {}
    for i, key in enumerate([*PREFIXES, "warm"]):
        pairs = [[cells[p, a][i] for a in arms] for p in range(1, 7)]
        ratios = [b / a for a, b in pairs]
        orders = [median(ratios[j::2]) for j in (0, 1)]
        winner = arms[1] if max(orders) < 0.97 else arms[0] if min(orders) > 1 / 0.97 else None
        result[key] = {
            "pairs": pairs,
            "ratios": ratios,
            "median": median(ratios),
            "by_order": orders,
            "winner": winner,
            "review": median(ratios) > 1.03,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("compare").add_argument("records", type=Path, nargs="+")
    run = commands.add_parser("run")
    run.add_argument("contrast", choices=CONTRASTS)
    run.add_argument("pair", type=int, choices=range(1, 7))
    run.add_argument("position", choices=("A", "B"))
    run.add_argument("--device", choices=("cpu", "metal"), required=True)
    run.add_argument("--length", type=int, choices=(4096, 262144), required=True)
    run.add_argument("--session", required=True)
    args = parser.parse_args()
    if args.cmd == "compare":
        try:
            if len(args.records) != 12:
                raise ValueError("need exactly six pairs")
            print(json.dumps(compare([load(p) for p in args.records])))
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OSError,
            RecursionError,
            OverflowError,
        ) as e:
            parser.error(f"incomplete comparison: {e}")
    else:
        from contextlib import nullcontext

        arm = CONTRASTS[args.contrast][args.position == "B"]
        scope = nullcontext()
        if not arm.startswith("mlx"):
            import nuvec

            scope = nuvec.device(args.device)
        host = [platform.platform(), platform.python_version(), platform.machine()]
        if sys.platform == "darwin":
            host += [
                subprocess.check_output(c, text=True).splitlines()[0]
                for c in (["sysctl", "-n", "machdep.cpu.brand_string"], ["pmset", "-g", "batt"])
            ]
        with scope:
            result = trial(arm, args.device, args.length)
        print(
            json.dumps(
                dict(
                    **vars(args),
                    **result,
                    host=host,
                    order="AB" if args.pair % 2 else "BA",
                    driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                )
            )
        )
