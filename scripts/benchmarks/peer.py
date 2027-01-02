"""Compare `nuvec bench` with `mlx_lm.benchmark` on cached models: a Markdown table.

    just bench-peer [OWNER/MODEL ...] [-p 2048 8192] [-g 128] [-n 3] [--rounds 2]

Each round runs every engine in a fresh process and reverses the order. The table holds
each engine's best round. Nothing is downloaded.
"""

import argparse
import json
import os
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MLX = ["uv", "run", "-q", "--no-project", "--python", "3.13", "--with", "mlx==0.33.0"]
MLX += ["--with", "mlx-lm==0.32.2", "mlx_lm.benchmark"]
MODELS = ["Qwen3-0.6B-4bit", "Qwen3-8B-4bit", "Qwen3.5-9B-4bit", "Qwen3-30B-A3B-4bit"]


def run(command):
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    return subprocess.run(
        command, cwd=ROOT, env=env, check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def nuvec(binary, model, sizes):
    row = json.loads(run([binary, "bench", model, *sizes, "--json"]))
    return row["prompt_tps"], row["generation_tps"], row["peak_memory_gb"]


def mlx(model, sizes):
    line = run([*MLX, "--model", model, *sizes]).split("Averages:")[1]
    found = dict(re.findall(r"(\w+)=([\d.]+)", line))
    return tuple(
        float(found[k]) for k in ("prompt_tps", "generation_tps", "peak_memory")
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default = [f"mlx-community/{m}" for m in MODELS]
    parser.add_argument("models", nargs="*", default=default)
    parser.add_argument("-p", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("-g", type=int, default=128)
    parser.add_argument("-n", type=int, default=3, help="trials per process")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    build = ["cargo", "build", "-q", "--release", "-p", "nuvec", "--bin", "nuvec"]
    subprocess.run(build, cwd=ROOT, check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    binary = str(target / "release/nuvec")
    version = run([binary, "--version"]).strip()
    print(f"{version} and {MLX[9]} on {MLX[7]}, {platform.platform()}\n")
    print("| Model | Prompt | Prompt tok/s: nuvec | mlx-lm | Ratio ", end="")
    print("| Decode tok/s: nuvec | mlx-lm | Ratio | Peak GB: nuvec | mlx-lm |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for model in args.models:
        for prompt in args.p:
            sizes = ["-p", str(prompt), "-g", str(args.g), "-n", str(args.n)]
            ours, theirs = [], []
            for turn in range(args.rounds):
                pair = [
                    lambda: ours.append(nuvec(binary, model, sizes)),
                    lambda: theirs.append(mlx(model, sizes)),
                ]
                for engine in pair[:: -1 if turn % 2 else 1]:
                    engine()
            (p, g, m), (q, h, k) = (
                (max(r[0] for r in rows), max(r[1] for r in rows), min(r[2] for r in rows))
                for rows in (ours, theirs)
            )
            print(
                f"| {model.split('/')[-1]} | {prompt:,} | {p:,.0f} | {q:,.0f} | {p / q:.2f} "
                f"| {g:,.1f} | {h:,.1f} | {g / h:.2f} | {m:.2f} | {k:.2f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
