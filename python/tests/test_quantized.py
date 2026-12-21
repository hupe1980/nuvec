"""Portable packed projections with no checkpoint or application dependency."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import nuvec as nv


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize(("group_size", "bits"), [(64, 4), (32, 8)])
def test_round_trip(device, group_size, bits):
    if device == "metal" and not nv.device_report()[1].is_ready:
        pytest.skip("Metal unavailable")
    with nv.device(device):
        rng = np.random.default_rng(202)
        w = nv.array(rng.standard_normal((5, 128), dtype=np.float32))
        q = nv.quantize(w, group_size=group_size, bits=bits)
        assert q.bits == bits and q.group_size == group_size
        assert q.weight.dtype == nv.uint32
        assert q.scales.shape == (5, 128 // group_size)
        assert q.weight.shape == (5, 128 * bits // 32)
        with pytest.raises(FrozenInstanceError):
            q.bits = 8
        with nv.guard_host_reads():
            assert q.columns == 128
            assert not any(t.is_evaluated for t in q.arrays)
            nv.validate(q.arrays)
            nv.eval(q.arrays)
        restored = nv.dequantize(q).numpy()
        assert np.isfinite(restored).all()
        assert np.max(np.abs(w.numpy() - restored)) < (0.3 if bits == 4 else 0.03)
        for shape in [(128,), (3, 128)]:
            x = rng.standard_normal(shape, dtype=np.float32)
            with nv.guard_host_reads():
                y = nv.quantized_matmul(nv.array(x), q)
                nv.validate(y)
                assert not y.is_evaluated
                nv.eval(y)
            np.testing.assert_allclose(y.numpy(), x @ restored.T, atol=1e-4, rtol=0)
        inverse = nv.quantized_matmul(nv.ones((1, 5)), q, transpose=False)
        np.testing.assert_allclose(inverse.numpy(), restored.sum(0, keepdims=True), atol=1e-4)


def test_packed_codes():
    weights = nv.Quantized(
        nv.array(np.full((1, 8), 0x76543210, dtype=np.uint32)),
        nv.array([[0.5]]),
        nv.array([[-1.0]]),
    )
    y = nv.quantized_matmul(nv.ones((2, 64)), weights)
    np.testing.assert_array_equal(y.numpy(), [[48.0], [48.0]])


def test_reject_invalid():
    x = nv.ones((1, 64))
    with pytest.raises(ValueError):
        nv.quantize(x, bits=7)
    with pytest.raises(ValueError):
        nv.quantize(x, group_size=0)
    with pytest.raises(TypeError):
        nv.Quantized(None, x, x)
    with pytest.raises(ValueError):
        nv.quantized_matmul(x, nv.Quantized(x, x, x))
    q = nv.quantize(x)
    with pytest.raises(ValueError):
        nv.quantized_matmul(nv.ones(63), q)
    malformed = nv.Quantized(q.weight, q.scales, nv.ones((2, 1)))
    with pytest.raises(ValueError):
        _ = malformed.columns
    with pytest.raises(ValueError):
        nv.dequantize(malformed)


def test_packed_bytes():
    with nv.guard_host_reads():
        q = nv.quantize(nv.ones((2, 64)))
        assert q.nbytes == 80
        assert not any(a.is_evaluated for a in q.arrays)
        alias = nv.Quantized(q.weight, q.scales, q.scales)
        assert alias.nbytes == 80
        empty = nv.array([], dtype=nv.float32)
        assert nv.Quantized(q.weight, empty, empty).nbytes == 64


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize(("group_size", "bits"), [(64, 4), (32, 8)])
def test_concat_rows(device, group_size, bits):
    if device == "metal" and not nv.device_report()[1].is_ready:
        pytest.skip("Metal unavailable")
    with nv.device(device):
        rng = np.random.default_rng(243)
        qs = [
            nv.quantize(
                nv.array(rng.standard_normal((n, 128), dtype=np.float32)),
                group_size=group_size,
                bits=bits,
            )
            for n in (5, 2, 3)
        ]
        x = nv.array(rng.standard_normal((1, 128), dtype=np.float32))
        with nv.guard_host_reads():
            assert nv.Quantized.concat_rows([qs[0]]) is qs[0]
            joined = nv.Quantized.concat_rows(qs)
            assert joined.bits == bits and joined.group_size == group_size
            assert joined.nbytes == sum(q.nbytes for q in qs)
            assert all(a.device == device and not a.is_evaluated for a in joined.arrays)
            assert not any(a.is_evaluated for q in qs for a in q.arrays)
            got = nv.quantized_matmul(x, joined)
            want = nv.concatenate([nv.quantized_matmul(x, q) for q in qs], axis=1)
            nv.eval(got, want, joined)
        for i, a in enumerate(joined.arrays):
            expected = np.concatenate([q.arrays[i].numpy() for q in qs])
            assert a.numpy().tobytes() == expected.tobytes()
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=0, atol=1e-4)


def test_concat_rows_invalid():
    with nv.device("cpu"), nv.guard_host_reads():
        q = nv.quantize(nv.ones((2, 64)))
        join = nv.Quantized.concat_rows
        with pytest.raises(ValueError):
            join([])
        with pytest.raises(TypeError):
            join([q, None])
        for bad in (
            nv.quantize(nv.ones((1, 128))),
            nv.quantize(nv.ones((1, 64)), bits=8),
            nv.quantize(nv.ones((1, 64)), group_size=32),
            nv.quantize(nv.ones((1, 64), dtype=nv.float16)),
            nv.quantize(nv.ones((1, 1, 64))),
        ):
            with pytest.raises(ValueError):
                join([q, bad])
        # These mismatched row counts would cancel after concatenation.
        a = nv.Quantized(q.weight, q.scales[:1], q.biases[:1])
        b = nv.Quantized(q.weight[:1], q.scales, q.biases)
        with pytest.raises(ValueError):
            join([a, b])
        assert not any(t.is_evaluated for t in q.arrays)


def test_concat_rows_device_mismatch():
    if not nv.device_report()[1].is_ready:
        pytest.skip("Metal unavailable")
    with nv.device("metal"):
        metal = nv.quantize(nv.ones((2, 64)))
    with nv.device("cpu"):
        cpu = nv.quantize(nv.ones((2, 64)))
        joined = nv.Quantized.concat_rows([metal, metal])
        assert all(t.device == "metal" for t in joined.arrays)
        assert nv.current_device() == "cpu"
        with pytest.raises(ValueError, match="device"):
            nv.Quantized.concat_rows([metal, cpu])
        assert nv.current_device() == "cpu"
        with pytest.raises(ValueError, match="device"):
            nv.Quantized.concat_rows([cpu, metal])


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize(("group_size", "bits"), [(64, 4), (32, 8)])
def test_packed_layer(device, group_size, bits):
    if device == "metal" and not nv.device_report()[1].is_ready:
        pytest.skip("Metal unavailable")
    with nv.device(device):
        q = nv.quantize(nv.ones((3, 64)), group_size=group_size, bits=bits)
        bias = nv.array([1.0, 0.0, -1.0])
        state = dict(zip(("weight", "scales", "biases"), q.arrays, strict=True))
        named = {f"net.1.{k}": a for k, a in state.items()}
        named.update({"net.1.bias": bias, "net.10.bias": nv.ones((1,))})
        load = nv.nn.QuantizedLinear.from_weights
        with nv.guard_host_reads():
            root = load(state, group_size=group_size, bits=bits)
            layer = load(named, "net.1", group_size=group_size, bits=bits)
            assert named["net.1.weight"] is q.weight
            named.clear()
            assert layer.bias is bias and layer.q.weight is q.weight
            assert root.bias is None and not q.weight.is_evaluated
            model = nv.nn.Sequential(layer, nv.nn.ReLU())
        for shape in [(64,), (1, 64), (8, 64), (2, 4, 64)]:
            with nv.guard_host_reads():
                x = nv.ones(shape)
                result = model(x)
                assert not result.is_evaluated
            np.testing.assert_array_equal(result.numpy(), nv.relu(root(x) + bias).numpy())


def test_packed_layer_invalid_fields():
    with nv.device("cpu"), nv.guard_host_reads():
        q = nv.quantize(nv.ones((3, 64)))
        state = {"a.weight": q.weight, "a.1.scales": q.scales, "a.biases": q.biases}

        def load():
            return nv.nn.QuantizedLinear.from_weights(state, "a", group_size=64, bits=4)

        with pytest.raises(KeyError, match=r"a\.scales"):
            load()
        state["a.scales"] = q.scales
        for key, value, error in [
            ("weight", nv.ones((3, 8)), ValueError),
            ("weight", nv.zeros((0, 8), dtype=nv.uint32), ValueError),
            ("scales", nv.ones((3, 2)), ValueError),
            ("biases", nv.ones((3, 1), dtype=nv.float16), ValueError),
            ("bias", nv.ones((1,)), ValueError),
            ("bias", nv.ones((3,), dtype=nv.int32), ValueError),
            ("bias", None, TypeError),
            ("global_scale", nv.ones((1,)), ValueError),
        ]:
            with pytest.raises(error, match=rf"a\.{key}"):
                nv.nn.QuantizedLinear.from_weights(
                    {**state, f"a.{key}": value}, "a", group_size=64, bits=4
                )
        with pytest.raises(ValueError):
            nv.nn.QuantizedLinear(nv.Quantized(*q.arrays, bits=7))
        assert load().q.weight is q.weight
