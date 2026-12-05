# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "numpy==2.5.4"]
# ///
"""Record layout-sensitive dense product bits on the reference M4 Pro."""
from pathlib import Path

import mlx.core as mx
import numpy as np


def half_bits(count, seed):
    # A counter hash makes the Rust test reproduce every operand without storing weights.
    x = np.arange(count, dtype=np.uint32) + seed
    x ^= x >> 16
    x *= np.uint32(0x7feb352d)
    x ^= x >> 15
    x *= np.uint32(0x846ca68b)
    x ^= x >> 16
    return ((x & 0x83ff) | ((6 + (x >> 18 & 15)) << 10)).astype(np.uint16)


def main():
    if mx.device_info()["architecture"] != "applegpu_g16s":
        raise SystemExit("use the recording GPU architecture applegpu_g16s")
    mx.set_default_device(mx.gpu)
    m, k, n = 14, 4096, 4096
    folder = Path(__file__).resolve().parents[1] / "crates/nuvec-core/tests/fixtures"
    products = []
    for dtype in (mx.float16, mx.bfloat16):
        weights = mx.array(half_bits(n * k, 99)).view(mx.float16).astype(dtype).reshape(n, k)
        rows = half_bits(m * k, 17)
        for offset in (0, 2):
            backing = mx.array(np.pad(rows, (offset, 0))).view(mx.float16).astype(dtype)
            mx.eval(backing, weights)
            product = backing[offset:].reshape(m, k) @ weights.T
            products.append(np.array(product.view(mx.uint16)))
        count = np.count_nonzero(products[-2] != products[-1])
        if count == 0:
            raise ValueError(f"{dtype} operands did not distinguish either layout")
        print(f"{dtype}: {count} of {m*n} outputs vary with the offset")
    out = folder / "wide-gemv-m4-pro.bin"
    out.write_bytes(np.stack(products).astype("<u2").tobytes())


if __name__ == "__main__":
    main()
