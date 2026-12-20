"""Static checks for device selection. Run with strict mypy."""

from typing import assert_type

import numpy as np
from numpy.typing import NDArray

import nuvec as nv


def select_ready() -> None:
    assert_type(nv.cuda_stats(), nv.CudaStats | None)
    for report in nv.device_report():
        assert_type(report.backend, nv.BackendName)
        assert_type(report.status, nv.BackendStatus)
        assert_type(report.is_ready, bool)
        if report.is_ready:
            with nv.device(report.backend):
                assert_type(nv.current_device(), nv.BackendName)
                assert_type(nv.array([1.0]).device, nv.BackendName)

    # Strict mypy rejects an unused ignore if the selector ever widens to str.
    with nv.device("metla"):  # type: ignore[arg-type]
        pass


def validate_graph(x: nv.Array) -> None:
    with nv.guard_host_reads():
        nv.validate(x, x)


def compiled_results(x: nv.Array) -> None:
    def loss(a: nv.Array) -> nv.Array:
        return (a * a).sum()

    @nv.compile(cache_capacity=2)
    def pair(a: nv.Array) -> tuple[nv.Array, tuple[nv.Array]]:
        return a, (a,)

    assert_type(pair(x), tuple[nv.Array, tuple[nv.Array]])
    assert_type(pair.cache_info(), nv.CacheInfo)
    assert_type(nv.compile(nv.value_and_grad(loss))(x), tuple[nv.Array, nv.Array])
    assert_type(nv.compile(loss)(x), nv.Array)
    nv.validate(pair(x))
    nv.eval(pair(x), x)
    nv.validate((x, 1))  # type: ignore[arg-type]


def affine_weights(x: nv.Array, w: nv.Array) -> None:
    q = assert_type(nv.quantize(w), nv.Quantized)
    nv.validate(q.arrays)
    assert_type(nv.dequantize(q), nv.Array)
    assert_type(nv.quantized_matmul(x, q), nv.Array)


def check_bfloat16(x: nv.Array) -> None:
    assert_type(x.astype(nv.bfloat16), nv.Array)
    assert_type(nv.ones((2, 64), dtype=nv.bfloat16), nv.Array)


def check_output(x: nv.Array, dst: NDArray[np.float16]) -> None:
    assert_type(x.numpy(out=dst), NDArray[np.float16])
