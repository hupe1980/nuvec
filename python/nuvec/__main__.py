"""Inspect the installed wheel and optionally verify one backend."""

import argparse
import json

import numpy as np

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
from ._array import _bfloat16
from ._device import DeviceReport


def _verify(backend: str, workload: str | None) -> str | None:
    if workload == "bf16":
        # Both subnormal signs, negative zero, even and odd ties, then just above a tie.
        inputs = np.array(
            [0x8001, 0x80008001, 0x80000000, 0x3F808000, 0x3F818000, 0x41CA8003],
            dtype=np.uint32,
        )
        result = array(inputs.view(np.float32)).astype("bfloat16")
        if result.device != backend:
            return "device"
        if result.shape != inputs.shape:
            return "shape"
        if result.dtype != _bfloat16():
            return "dtype"
        expected_bits = [1, 0x8001, 0x8000, 0x3F80, 0x3F82, 0x41CB]
        return None if np.array_equal(result.numpy().view(np.uint16), expected_bits) else "value"

    if workload == "packed":
        # Distinct words and groups make packing order observable in the sum.
        codes = [(i + i // 8) % 16 for i in range(128)]
        words = [sum(codes[i + j] << (4 * j) for j in range(8)) for i in range(0, 128, 8)]
        weights = Quantized(
            array([words], dtype=uint32),
            array([[0.5, 0.25]], dtype=float32),
            array([[-1.0, 2.0]], dtype=float32),
        )
        result = quantized_matmul(array([list(range(1, 129))], dtype=float32), weights)
        expected = 29932
    else:
        result = array([[1, 2]], dtype=float32) @ array([[3], [4]], dtype=float32)
        expected = 11
    if result.device != backend:
        return "device"
    if result.shape != (1, 1):
        return "shape"
    if result.dtype != float32:
        return "dtype"
    return None if result.item() == expected else "value"


def _check_model(report: DeviceReport, source: str) -> dict[str, str]:
    from . import lm

    fields = {"backend": report.backend, "workload": "generation"}
    if not report.is_ready:
        return {**fields, "status": "unavailable"}
    stage = "checkpoint"
    try:
        if lm.inspect(source).text != "Ready":
            raise ValueError("incomplete checkpoint")
        with device(report.backend):
            stage = "load"
            model = lm.LocalModel(source)
            stage = "generation"
            reply = model.generate("a", max_tokens=2)
            if reply.generated_tokens == 2 or (
                reply.generated_tokens == 1 and reply.finish_reason == "eos"
            ):
                return {**fields, "status": "passed"}
    except (RuntimeError, ValueError, MemoryError, OSError, TypeError, OverflowError):
        # Paths, model data and generated text stay out of diagnostic reports.
        pass
    action = {
        "checkpoint": "Inspect the local snapshot with nuvec.lm.inspect(source).",
        "load": "Check the tokenizer, weights and available device memory.",
        "generation": "Run LocalModel.generate on CPU to isolate backend support.",
    }[stage]
    if stage == "generation" and report.backend == "cpu":
        action = "Check that the tokenizer encodes 'a' and the model supports raw generation."
    return {**fields, "status": "failed", "reason": stage, "action": action}


def _check(report: DeviceReport, workload: str | None) -> dict[str, str]:
    backend = report.backend
    fields: dict[str, str] = {"backend": backend}
    if workload:
        fields["workload"] = workload
    if not report.is_ready:
        return {**fields, "status": "unavailable"}
    try:
        with device(backend):
            reason = _verify(backend, workload)
    except ImportError:
        reason = "dependency" if workload == "bf16" else "execution"
    except (RuntimeError, ValueError, MemoryError, OSError, TypeError):
        reason = "execution"
    if reason is None:
        return {**fields, "status": "passed"}
    if reason == "dependency":
        action = (
            "Check for a local ml_dtypes.py or install with python -m pip install 'ml-dtypes>=0.5'."
        )
    elif workload == "bf16":
        action = (
            "Verify the installed wheel and NumPy dtype provider."
            if backend == "cpu"
            else "Compare the same cast with --check cpu --workload bf16."
        )
    elif workload == "packed":
        action = (
            "Run --check cpu to isolate the dense product, then verify the installed wheel."
            if backend == "cpu"
            else "Check the four-bit group-64 product on CPU with --check cpu --workload packed."
        )
    else:
        action = "Check the installation and run the FP32 matrix product interactively."
    return {**fields, "status": "failed", "reason": reason, "action": action}


def _command(backend: str, workload: str | None = None) -> str:
    suffix = f" --workload {workload}" if workload else ""
    return f"python -m nuvec --check {backend}{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nuvec", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument(
        "--check",
        choices=("cpu", "metal", "cuda"),
        help="verify a backend with a small offline check",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--model",
        metavar="SOURCE",
        help="load a local language model and generate up to two tokens",
    )
    mode.add_argument(
        "--workload",
        choices=("matmul", "packed", "bf16"),
        help="choose the --check workload (default: matmul)",
    )
    args = parser.parse_args(argv)
    if args.workload and not args.check:
        parser.error(f"--workload requires --check. Try {_command('cpu', args.workload)}")
    if args.model is not None and (not args.check or not args.model.strip()):
        parser.error("--model requires --check and a local source")
    reports = device_report()
    check = None
    if args.check:
        selected = next(r for r in reports if r.backend == args.check)
        check = (
            _check_model(selected, args.model)
            if args.model is not None
            else _check(selected, args.workload)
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
            marker = " (selected)" if row.selected else ""
            hint = f"  {row.action}" if row.action else ""
            print(f"{row.backend:5}  {row.status}{marker}{hint}")
        if check is None:
            ready = [r for r in reports if r.is_ready]
            if ready:
                target = next((r for r in ready if r.selected), ready[0])
                print(f"Try {_command(target.backend)}")
        else:
            label = {"packed": "packed 4-bit product", "bf16": "BF16 cast"}.get(
                args.workload, "FP32 matmul"
            )
            if args.model is not None:
                label = "local text generation"
            print(f"{args.check} {label} {check['status']}")
            if check["status"] == "passed":
                if args.model is not None:
                    print(
                        "Short greedy request completed. Test longer prompts and chat separately."
                    )
                else:
                    print("This verifies one operation. Check your model separately.")
            elif check["status"] == "unavailable":
                if args.check != "cpu" and any(r.backend == "cpu" and r.is_ready for r in reports):
                    if args.model is not None:
                        print("Retry with --check cpu and the same --model.")
                    else:
                        print(f"Try {_command('cpu', args.workload)}")
            elif "action" in check:
                print(f"{check['reason']}: {check['action']}")
    return int(check is not None and check["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
