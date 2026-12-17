"""Inspect the installed wheel and optionally verify one backend."""

import argparse
import json

from . import (
    Quantized,
    __version__,
    array,
    device,
    device_report,
    float32,
    quantized_matmul,
    uint32,
)
from ._device import DeviceReport


def _check(report: DeviceReport, workload: str | None) -> dict[str, str]:
    backend = report.backend
    fields: dict[str, str] = {"backend": backend}
    if workload:
        fields["workload"] = workload
    if not report.is_ready:
        return {**fields, "status": "unavailable"}
    try:
        with device(backend):
            if workload == "packed":
                weights = Quantized(
                    array([[0x76543210] * 8], dtype=uint32),
                    array([[0.5]], dtype=float32),
                    array([[-1.0]], dtype=float32),
                )
                result = quantized_matmul(array([[1.0] * 64], dtype=float32), weights)
                expected = 48
            else:
                result = array([[1, 2]], dtype=float32) @ array([[3], [4]], dtype=float32)
                expected = 11
            if result.device == backend and result.item() == expected:
                return {**fields, "status": "passed"}
    except (RuntimeError, ValueError, MemoryError, OSError, TypeError):
        pass
    return {
        **fields,
        "status": "failed",
        "action": (
            "Check the four-bit group-64 product on CPU with --check cpu --workload packed."
            if workload == "packed"
            else "Check the installation and run the FP32 matrix product interactively."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nuvec", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument(
        "--check", choices=("cpu", "metal", "cuda"), help="run a small FP32 matrix product"
    )
    parser.add_argument(
        "--workload",
        choices=("matmul", "packed"),
        help="choose the --check product (default: matmul)",
    )
    args = parser.parse_args(argv)
    if args.workload and not args.check:
        parser.error("--workload requires --check")
    reports = device_report()
    check = (
        _check(next(r for r in reports if r.backend == args.check), args.workload)
        if args.check
        else None
    )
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
            label = "packed 4-bit product" if args.workload == "packed" else "FP32 matmul"
            print(f"{args.check} {label} {check['status']}")
            if "action" in check:
                print(check["action"])
    return int(check is not None and check["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
