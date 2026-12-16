"""Inspect the installed wheel and optionally verify one backend."""

import argparse
import json

from . import __version__, array, device, device_report, float32
from ._device import DeviceReport


def _check(report: DeviceReport) -> dict[str, str]:
    backend = report.backend
    if not report.is_ready:
        return {"backend": backend, "status": "unavailable"}
    try:
        with device(backend):
            result = array([[1, 2]], dtype=float32) @ array([[3], [4]], dtype=float32)
            if result.device == backend and result.item() == 11:
                return {"backend": backend, "status": "passed"}
    except (RuntimeError, ValueError, MemoryError, OSError, TypeError):
        pass
    return {
        "backend": backend,
        "status": "failed",
        "action": "Check the installation and run the FP32 matrix product interactively.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nuvec", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument(
        "--check", choices=("cpu", "metal", "cuda"), help="run a small FP32 matrix product"
    )
    args = parser.parse_args(argv)
    reports = device_report()
    check = _check(next(r for r in reports if r.backend == args.check)) if args.check else None
    if args.json:
        print(
            json.dumps(
                {
                    "version": __version__,
                    "devices": [r._asdict() for r in reports],
                    "check": check,
                }
            )
        )
    else:
        print(f"nuvec {__version__}")
        for row in reports:
            selected = " (selected)" if row.selected else ""
            hint = f"  {row.action}" if row.action else ""
            print(f"{row.backend:5}  {row.status}{selected}{hint}")
        if check:
            print(f"{args.check} FP32 matmul {check['status']}")
            if "action" in check:
                print(check["action"])
    return int(check is not None and check["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
