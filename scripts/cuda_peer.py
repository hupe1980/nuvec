"""MLX worker for the CUDA projection comparison."""

import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time

MLX = "0.33.0"  # oracle: mlx


def identity():
    """Fingerprint installed MLX extension and backend bytes before importing MLX."""
    digest = hashlib.sha256()
    for package in ("mlx", "mlx-cuda-13"):
        dist = importlib.metadata.distribution(package)
        files = sorted(
            (f for f in dist.files or [] if ".so" in f.name),
            key=str,
        )
        if dist.version != MLX or not files:
            raise ValueError(f"expected {package} {MLX} Linux libraries")
        for file in files:
            with file.locate().open("rb") as stream:
                digest.update(
                    str(file).encode()
                    + b"\0"
                    + hashlib.file_digest(stream, "sha256").digest()
                )
    return digest.hexdigest()


def gpu_digest(value):
    """Match the raw 16 CUDA driver UUID bytes without retaining the UUID."""
    if not isinstance(value, str) or not re.fullmatch(
        r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}",
        value,
        re.ASCII | re.IGNORECASE,
    ):
        raise ValueError("missing or malformed CUDA GPU UUID")
    raw = bytes.fromhex(value[4:].replace("-", ""))
    if not any(raw):
        raise ValueError("empty CUDA GPU UUID")
    return hashlib.sha256(raw).hexdigest()


def benchmark(mx):
    import numpy as np

    def data(shape, salt):
        return (
            (((np.arange(np.prod(shape)) * 37 + salt) % 17) - 8)
            .astype(np.float32)
            .reshape(shape)
        )

    x, w, bias = data((257, 129), 1), data((129, 65), 7), data((65,), 13)
    expected = x @ w.sum(axis=1, dtype=np.float64)
    offset = bias.sum(dtype=np.float64)
    inclusive, readback, resident = [], [], []
    mx.synchronize()
    mx.reset_peak_memory()
    for i in range(36):
        start = time.perf_counter_ns()
        a, b, c = mx.array(x), mx.array(w), mx.array(bias)
        y = mx.sum(a @ b + c, axis=1)
        mx.eval(y)
        mx.synchronize()
        ready = time.perf_counter_ns()
        result = np.array(y)
        end = time.perf_counter_ns()
        inclusive.append(end - start)
        readback.append(end - ready)
        if not np.array_equal(result, offset + (-1) ** i * expected):
            raise ValueError("inclusive benchmark mismatch")
        del a, b, c, y, result
        np.negative(x, out=x)
    peak = mx.get_peak_memory()
    a, b, c = mx.array(x), mx.array(w), mx.array(bias)
    mx.eval(a, b, c)
    mx.synchronize()
    for _ in range(36):
        start = time.perf_counter_ns()
        y = mx.sum(a @ b + c, axis=1)
        mx.eval(y)
        mx.synchronize()
        resident.append(time.perf_counter_ns() - start)
        if not np.array_equal(np.array(y), offset + expected):
            raise ValueError("resident benchmark mismatch")
        del y
    return {
        "inclusive": inclusive,
        "readback": readback,
        "resident": resident,
        "peak_bytes": peak,
    }


def main():
    actual = identity()
    if sys.argv[1:] == ["--identity"]:
        print(actual)
        return
    cell, pinned = sys.argv[1:]
    if actual != pinned or os.environ.get("MLX_ENABLE_TF32") != "0":
        raise SystemExit("MLX library digest or precision mismatch")
    import mlx.core as mx

    if mx.__version__ != MLX or not mx.cuda.is_available():
        raise SystemExit(f"MLX CUDA {MLX} required")
    mx.set_default_device(mx.gpu)
    info = mx.device_info()
    if info.get("device_name") != "NVIDIA " + cell.split("/")[1]:
        raise SystemExit("MLX device mismatch")
    print("nuvec gpu", gpu_digest(info.get("uuid")))
    print(json.dumps(benchmark(mx)))


if __name__ == "__main__":
    main()
