"""Run each arm in its installed environment. Never overwrite an earlier session."""

import argparse
import json
import subprocess
from pathlib import Path

from gradient_cost import CONTRASTS, compare, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "candidate", "mlx"):
        parser.add_argument("--" + name, required=True, type=Path, help="Python interpreter")
    parser.add_argument("--contrast", choices=CONTRASTS, action="append")
    parser.add_argument("--length", choices=(4096, 262144), type=int)
    parser.add_argument("--device", choices=("cpu", "metal"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    script = Path(__file__).with_name("gradient_cost.py")
    for n in [args.length] if args.length else (4096, 262144):
        for device in [args.device] if args.device else ("cpu", "metal"):
            for contrast, arms in CONTRASTS.items():
                if args.contrast and contrast not in args.contrast:
                    continue
                dest = args.out / f"{device}-{n}-{contrast}"
                dest.mkdir()
                paths = []
                for pair in range(1, 7):
                    for position in "AB" if pair % 2 else "BA":
                        arm = arms[position == "B"]
                        path = dest / f"{pair}{position}.json"
                        cmd = [
                            getattr(args, arm.split("-")[0]),
                            script,
                            "run",
                            contrast,
                            str(pair),
                            position,
                            "--device",
                            device,
                            "--length",
                            str(n),
                            "--session",
                            args.out.name,
                        ]
                        with path.open("wb") as out:
                            result = subprocess.run(
                                cmd, check=False, stdout=out, stderr=subprocess.PIPE, timeout=180
                            )
                        if result.returncode:
                            path.with_suffix(".log").write_bytes(result.stderr)
                        paths.append(path)
                try:
                    report = compare([load(p) for p in paths])
                except ValueError as exc:
                    report = {"incomplete": str(exc)}
                (dest / "summary.json").write_text(json.dumps(report))
                print(
                    dest.name,
                    report.get("warm", {}).get("median", report.get("incomplete")),
                    flush=True,
                )


if __name__ == "__main__":
    main()
