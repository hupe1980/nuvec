"""Release-paired evidence mode for bench_gemm.py."""
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

TRIAL_SHAPES = ("qk14", "skinny9", "skinny14", "skinny15")
ENGINES = ("release", "candidate", "mlx")
DTYPES = ("float16", "bfloat16")


def output(cmd, cwd=None):
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(tree, dest, target_dir):
    messages = output(["cargo", "build", "--locked", "--profile", "bench", "-p", "nuvec-core",
                       "--bench", "gemm", "--target-dir", str(target_dir), "--message-format=json-render-diagnostics"], tree)
    for line in messages.splitlines():
        artifact = json.loads(line)
        if artifact.get("target", {}).get("name") == "gemm" and artifact.get("executable"):
            shutil.copy2(artifact["executable"], dest)
            return
    raise ValueError(f"cargo did not return a gemm benchmark executable for {tree}")


def parse(text):
    cells = {}
    for line in text.splitlines():
        name, dtype, *values = line.split("\t")
        key = f"{name}/{dtype}"
        values = list(map(float, values))
        if key in cells or len(values) != 4 or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"invalid or duplicate samples for {key}")
        cells[key] = {"warm_us": values[0], "timed_us": values[1:]}
    expected = {f"{name}/{dtype}" for name in TRIAL_SHAPES for dtype in DTYPES}
    if set(cells) != expected:
        raise ValueError(f"incorrect timing cells: {sorted(set(cells) ^ expected)}")
    return cells


def evaluate(blocks):
    orders = set(itertools.permutations(ENGINES))
    if len(blocks) != 6 or {tuple(b["order"]) for b in blocks} != orders:
        raise ValueError("the six complete engine permutations are required")
    result = {}
    for name in TRIAL_SHAPES:
        for dtype in DTYPES:
            key = f"{name}/{dtype}"
            ratios = {}
            for peer in ("release", "mlx"):
                pairs = []
                for block in blocks:
                    members = block["observations"]
                    if set(members) != set(ENGINES):
                        raise ValueError("incomplete engine triplet")
                    pairs.append(min(members["candidate"][key]["timed_us"])
                                 / min(members[peer][key]["timed_us"]))
                ratios[peer] = {"paired": pairs, "median": statistics.median(pairs),
                                "range": [min(pairs), max(pairs)]}
            if name == "skinny14":
                passed = ratios["release"]["median"] <= .95 and ratios["mlx"]["median"] <= 1.02
            else:
                passed = ratios["release"]["median"] <= 1.03
            result[key] = {"candidate_time_over": ratios, "pass": passed}
    return result


def run_trial(root, baseline, destination, mx, shapes):
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": "nuvec-wide-gemv-trial-v1", "status": "incomplete", "blocks": []}

    def save():
        with tempfile.NamedTemporaryFile("w", dir=destination.parent, delete=False) as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
        Path(f.name).replace(destination)

    try:
        if os.environ.get("NUVEC_PROFILE", "0") != "0":
            raise ValueError("disable dispatch profiling for timed promotion runs")
        info = mx.device_info()
        if info.get("device_name") != "Apple M4 Pro" or info.get("architecture") != "applegpu_g16s":
            raise ValueError(f"the qualification device is Apple M4 Pro (applegpu_g16s), got {info}")
        release = output(["git", "rev-parse", "--verify", "--end-of-options", baseline + "^{commit}"], root)
        adapter = Path("crates/nuvec-core/benches/gemm.rs")
        record.update({
            "device": info["device_name"], "architecture": info["architecture"],
            "os": output(["sw_vers"]), "xcode": output(["xcodebuild", "-version"]),
            "rustc": output(["rustc", "-Vv"]), "mlx": mx.__version__, "release_ref": baseline,
            "release_revision": release, "candidate_revision": output(["git", "rev-parse", "HEAD"], root),
            "candidate_kernel_patch": output(["git", "diff", "HEAD", "--", "crates/nuvec-kernels/src",
                                                "crates/nuvec-core/src/gpu.rs"], root),
            "bench_sha256": sha256(root / adapter), "driver_sha256": sha256(root / "scripts/benchmarks/bench_gemm.py"),
            "trial_sha256": sha256(Path(__file__)), "seed": 1707, "dtypes": DTYPES,
            "shape_order": "batch, M, K, N", "shape_dims": {s[0]: s[1:5] for s in shapes if s[0] in TRIAL_SHAPES},
            "layout": "contiguous inputs, zero offsets, transposed right operand, no bias",
            "policy": "median paired best-of-three elapsed time after one warm-up per cell",
        })
        save()
        # Cargo's executable names can collide across checkouts of the same workspace.
        targets = Path(os.environ.get("CARGO_TARGET_DIR", root / "target")).resolve() / "gemm-trial"
        with tempfile.TemporaryDirectory(prefix="nuvec-gemm-trial-") as work:
            folder = Path(work)
            tree = folder / "release-tree"
            subprocess.run(["git", "worktree", "add", "--detach", str(tree), release], cwd=root, check=True)
            try:
                shutil.copy2(root / adapter, tree / adapter)
                build(tree, folder / "release", targets / release)
            finally:
                subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=root, check=True)
            build(root, folder / "candidate", targets / "candidate")
            record["binary_sha256"] = {name: sha256(folder / name) for name in ("release", "candidate")}
            if (record["candidate_kernel_patch"]
                    and record["binary_sha256"]["release"] == record["binary_sha256"]["candidate"]):
                raise ValueError("the candidate kernel patch produced identical executable hashes")
            for order in itertools.permutations(ENGINES):
                block = {"order": order, "observations": {}}
                record["blocks"].append(block)
                for engine in order:
                    cmd = ([sys.executable, str(root / "scripts/benchmarks/bench_gemm.py"), "--mlx-worker"]
                           if engine == "mlx" else [str(folder / engine), "--bench", "--raw"])
                    observations = parse(output([*cmd, *TRIAL_SHAPES], root))
                    block["observations"][engine] = observations
                    save()
        record["cells"] = evaluate(record["blocks"])
        passed = all(cell["pass"] for cell in record["cells"].values())
        record["status"] = "passed-timing" if passed else "failed-timing"
        save()
        return 0 if passed else 4
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        record["error"] = str(exc)
        save()
        print(f"incomplete trial: {exc}", file=sys.stderr)
        return 2
