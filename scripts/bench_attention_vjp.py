# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5"]
# ///
"""Attention forward and backward on the GPU, nuvec against MLX: `value_and_grad` of
`sum(attention(q, k, v) * w)` for q, k and v (B 4, 16 query heads, 8 key heads, L 512 /
2,048 / 4,096, D 64 / 128, causal and not, f16 and bf16), best of 5 after a warm-up, and
peak memory. Runs nuvec's `attention_vjp` bench, then MLX's same loop.

    uv run scripts/bench_attention_vjp.py [filter]
    uv run scripts/bench_attention_vjp.py --compare CORRECTED CANDIDATE --out evidence.json
"""

import argparse
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

from release_evidence import digest, release_commit

ROOT = Path(__file__).resolve().parent.parent
FILTER = sys.argv[1] if len(sys.argv) > 1 else ""


def mlx_rows(shape_filter=FILTER):
    rows = {}
    for dname, dt in [("float16", mx.float16), ("bfloat16", mx.bfloat16)]:
        for l in [512, 2048, 4096]:
            for d in [64, 128]:
                for causal in [True, False]:
                    name = f"b4-h16-kv8-l{l}-d{d}-{'causal' if causal else 'full'}"
                    if shape_filter not in name:
                        continue
                    u = lambda s: mx.random.uniform(-1, 1, s).astype(dt)
                    q, k, v, w = u((4, 16, l, d)), u((4, 8, l, d)), u((4, 8, l, d)), u((4, 16, l, d))
                    mx.eval(q, k, v, w)
                    scale = d ** -0.5
                    mask = "causal" if causal else None

                    def f(q, k, v):
                        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
                        return (o.astype(mx.float32) * w).sum()

                    g = mx.value_and_grad(f, argnums=(0, 1, 2))

                    def step():
                        t = time.perf_counter()
                        loss, grads = g(q, k, v)
                        mx.eval(loss, grads)
                        return (time.perf_counter() - t) * 1e6

                    step()
                    mx.reset_peak_memory()
                    best = min(step() for _ in range(5))
                    rows[(name, dname)] = (best, mx.get_peak_memory())
    return rows


def nuvec_rows(shape_filter):
    out = subprocess.run(["cargo", "bench", "-q", "-p", "nuvec-core", "--bench", "attention_vjp"],
                         cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, "BENCH_FILTER": shape_filter}).stdout
    rows = {}
    for line in out.splitlines():
        f = line.split("\t")
        if len(f) == 4:
            rows[(f[0], f[1])] = (float(f[2]), int(f[3]))
    return rows


def release_summary(observations):
    """Report each diagnostic cell against its paired historical tag and MLX."""
    cells = {}
    for row in observations:
        key = (row["shape"], row["dtype"])
        cells.setdefault(key, {}).setdefault(row["engine"], []).append(row)
    summary = []
    for (shape, dtype), rows in sorted(cells.items()):
        cell = {"shape": shape, "dtype": dtype}
        for engine, samples in rows.items():
            cell[engine] = {"median_us": statistics.median(s["us"] for s in samples),
                            "median_peak_bytes": statistics.median(s["bytes"] for s in samples)}
        change = 100 * (cell["candidate"]["median_us"] / cell["tag"]["median_us"] - 1)
        cell["elapsed_change_percent"] = change
        cell["rounds_over_three_percent"] = sum(
            new["us"] > 1.03 * tag["us"] for new, tag in zip(rows["candidate"], rows["tag"], strict=True))
        cell["within_three_percent"] = change <= 3
        summary.append(cell)
    return summary


def measure_comparison(paths, output, release_record=None):
    """Rotate all three engines through every position. Each shape starts a fresh process."""
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    baseline = "tag" if release_record else "corrected"
    binaries = dict(zip((baseline, "candidate"), (p.resolve() for p in paths), strict=True))
    hashes = {engine: digest(path)
              for engine, path in binaries.items()}
    if hashes[baseline] == hashes["candidate"]:
        raise ValueError("the baseline and candidate executables must differ")
    record = {
        "schema": "nuvec-attention-workspace-v1",
        "machine": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
        "macos": platform.mac_ver()[0],
        "mlx": mx.__version__,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "binary_sha256": hashes,
        "collector_sha256": digest(Path(__file__)),
        "method": "Each engine measures both half formats in a new process per shape, with one warmup, "
                  "then the fastest of five synchronized steps and allocator peak bytes after reset.",
        "observations": [],
    }
    if release_record:
        from bench_parity import source_identity

        record["schema"] = "nuvec-attention-release-comparison-v1"
        control = json.loads(release_record.read_bytes())["release"]
        if release_commit(control["tag"]) != control["commit"] or hashes["tag"] != control["bench_sha256"]:
            raise ValueError("the baseline tag or executable differs from the archived release control")
        record["baseline"] = {**control, "archive_sha256": digest(release_record)}
        record["candidate_sources_sha256"] = source_identity()
        record["benchmark_source_sha256"] = digest(ROOT / "crates/nuvec-core/benches/attention_vjp.rs")
    for round_id, order in enumerate(itertools.permutations((*binaries, "mlx")), 1):
        for length, mask in itertools.product((512, 2048), ("causal", "full")):
            shape = f"b4-h16-kv8-l{length}-d64-{mask}"
            for position, engine in enumerate(order, 1):
                command = ([binaries[engine], "--bench"] if engine in binaries else
                           [sys.executable, __file__, "--mlx-only", shape])
                raw = subprocess.check_output(command, cwd=ROOT, text=True,
                                              env={**os.environ, "BENCH_FILTER": shape})
                rows = [line.split("\t") for line in raw.splitlines() if "\t" in line]
                if (len(rows) != 2 or any(len(row) != 4 or row[0] != shape for row in rows)
                        or {row[1] for row in rows} != {"float16", "bfloat16"}):
                    raise ValueError(f"incomplete {engine} measurement for {shape}: {raw}")
                for _, dtype, elapsed, peak in rows:
                    elapsed, peak = float(elapsed), int(peak)
                    if not math.isfinite(elapsed) or elapsed <= 0 or peak <= 0:
                        raise ValueError(f"invalid {engine} observation for {shape}: {raw}")
                    record["observations"].append(dict(round=round_id, position=position, engine=engine,
                                                       shape=shape, dtype=dtype, us=elapsed, bytes=peak))
        print(f"completed round {round_id}/6", file=sys.stderr, flush=True)
    if hashes != {engine: digest(path) for engine, path in binaries.items()} or record["collector_sha256"] != digest(Path(__file__)):
        raise ValueError("the collector or a measured executable changed during the run")
    if release_record:
        if record["candidate_sources_sha256"] != source_identity():
            raise ValueError("candidate sources changed during measurements")
        record["summary"] = release_summary(record["observations"])
    with output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape_filter", nargs="?", default="")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--release-control", type=Path, help="verify the baseline against an archived attention numerics record")
    parser.add_argument("--out", type=Path, help="write the complete six-order comparison to a new file")
    parser.add_argument("--mlx-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare or args.out or args.release_control:
        if not (args.compare and args.out) or args.shape_filter or args.mlx_only:
            parser.error("--compare requires --out and uses the fixed comparison matrix")
        try:
            measure_comparison(args.compare, args.out, args.release_control)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"attention comparison: {error}\n")
        return
    if args.mlx_only:
        for (shape, dtype), (elapsed, peak) in mlx_rows(args.shape_filter).items():
            print(f"{shape}\t{dtype}\t{elapsed}\t{peak}")
        return
    nv, ml = nuvec_rows(args.shape_filter), mlx_rows(args.shape_filter)
    print(f"attention forward + backward, MLX {mx.__version__}; µs (best of 5), peak MB")
    print("| case | dtype | nuvec / MLX µs | ratio | peak nuvec / MLX MB | ratio |")
    print("|---|---|---:|---:|---:|---:|")
    for k in nv:
        a, b = nv[k], ml[k]
        print(f"| {k[0]} | {k[1]} | {a[0]:.0f} / {b[0]:.0f} | {a[0] / b[0]:.2f}× | "
              f"{a[1] / 1e6:.0f} / {b[1] / 1e6:.0f} | {a[1] / b[1]:.2f}× |")


if __name__ == "__main__":
    main()
