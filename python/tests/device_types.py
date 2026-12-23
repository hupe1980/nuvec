"""Static checks for the public types. Run with strict mypy."""

from typing import assert_type

import nuvec as nv


def select_ready() -> None:
    assert_type(nv.cuda_stats(), nv.CudaStats | None)
    for report in nv.device_report():
        assert_type(report.backend, nv.BackendName)
        assert_type(report.status, nv.BackendStatus)
        assert_type(report.is_ready, bool)
    with nv.stream(nv.cpu):
        assert_type(nv.default_device(), nv.Device)


def arrays(x: nv.array) -> None:
    assert_type(x + 1, nv.array)
    assert_type(x @ x, nv.array)
    assert_type(x.sum(axis=0, keepdims=True), nv.array)
    assert_type(x.astype(nv.bfloat16), nv.array)
    assert_type(x.dtype, nv.Dtype)
    assert_type(x.shape, tuple[int, ...])
    assert_type(nv.ones((2, 64), dtype=nv.bfloat16), nv.array)
    assert_type(nv.random.normal((2,), key=nv.random.key(0)), nv.array)
    nv.validate(x, (x, [x]))
    nv.eval(x, x)


def affine_weights(x: nv.array, w: nv.array) -> None:
    q, scales, biases = nv.quantize(w)
    assert_type(nv.dequantize(q, scales, biases), nv.array)
    assert_type(nv.quantized_matmul(x, q, scales, biases), nv.array)
