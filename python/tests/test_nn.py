"""Dense model and loss controls for the installed Python wheel."""

import numpy as np
import pytest

import nuvec as nv


@pytest.fixture(params=["cpu", "metal"] if nv.metal_available() else ["cpu"])
def device(request):
    with nv.device(request.param):
        yield request.param


def test_dense_xor_and_derivatives(device):
    weights = np.array([[1, -1], [-1, 1]], dtype=np.float32)
    model = nv.nn.Sequential(
        nv.nn.Linear(nv.array(weights)),
        nv.nn.ReLU(),
        nv.nn.Linear(nv.array([[1.0, 1.0]])),
    )
    x = nv.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    result = model(x)
    weights.fill(0)
    assert not result.is_evaluated
    assert result.tolist() == [[0], [1], [1], [0]]
    assert model.forward(x).tolist() == result.tolist()
    dx = nv.grad(lambda a: model(a).sum())(nv.array([[1.0, 0.0]]))
    assert dx.tolist() == [[1, -1]]


def test_loss_and_compiled_weight_update(device):
    x = nv.array([[1.0], [2.0]])
    target = nv.array([[2.0], [4.0]])

    def loss(w):
        return nv.nn.mse_loss(nv.nn.Linear(w)(x), target)

    w = nv.array([[0.0]])
    step = nv.compile(nv.value_and_grad(loss))
    cost, slope = step(w)
    assert cost.item() == 10
    assert slope.tolist() == [[-10]]
    assert step(w - 0.2 * slope)[0].item() == pytest.approx(0, abs=1e-10)
    y = nv.array([[1.0, 2.0], [3.0, 4.0]])
    assert nv.nn.mse_loss(y, nv.zeros((2, 2))).item() == 7.5


def test_bias_and_leading_axes(device):
    x = nv.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    w = nv.array([[2.0, 1.0]])
    b = nv.array([1.0])
    assert nv.nn.Linear(w, b)(x).tolist() == [[[5]], [[11]]]
    assert nv.grad(lambda bias: nv.nn.Linear(w, bias)(x).sum())(b).tolist() == [2]


def test_activations(device):
    x = nv.array([-1.0, 0.0, 1.0])
    grad = nv.grad(lambda a: nv.nn.GELU()(a).sum())(x)
    np.testing.assert_allclose(grad.tolist(), [-0.08331547, 0.5, 1.08331547], atol=1e-6)
    scores = nv.array([[1000.0, 1000.0], [-1000.0, -1000.0]])
    assert nv.nn.Softmax()(scores).tolist() == [[0.5, 0.5], [0.5, 0.5]]
    assert nv.nn.Softmax(axis=0)(scores).tolist() == [[1, 1], [0, 0]]


def test_invalid_shapes_and_types(device):
    x = nv.ones((2, 1))
    with pytest.raises(ValueError, match="weight"):
        nv.nn.Linear(nv.ones((2,)))
    with pytest.raises(ValueError, match="bias"):
        nv.nn.Linear(x, nv.ones((1,)))
    with pytest.raises(ValueError):
        nv.nn.Linear(x)(nv.ones((2, 2)))
    with pytest.raises(ValueError, match="equal"):
        nv.nn.mse_loss(x, nv.ones((2,)))
    with pytest.raises(ValueError, match="nonempty"):
        nv.nn.mse_loss(nv.zeros((0,)), nv.zeros((0,)))
    with pytest.raises(ValueError, match="floating"):
        nv.nn.mse_loss(x, x.astype(nv.int32))
    with pytest.raises(TypeError, match="callable"):
        nv.nn.Sequential(None)


def test_weight_and_bias_in_one_pass(device):
    x = nv.array([[0.0], [2.0]])
    target = nv.array([[1.0], [3.0]])

    def loss(w, b):
        return nv.nn.mse_loss(nv.nn.Linear(w, b)(x), target)

    w, b = nv.zeros((1, 1)), nv.zeros((1,))
    value, (db, dw) = nv.value_and_grad(loss, argnums=(1, 0))(w, b)
    assert value.item() == 5
    assert db.tolist() == [-4]
    assert dw.tolist() == [[-6]]
    assert loss(w - 0.125 * dw, b - 0.125 * db).item() == 0.625


def test_safetensors_bytes(device):
    weights = {"weight": nv.array([[1.0]]) * 0.75, "bias": nv.array([0.5])}
    data = nv.save_safetensors(weights)
    assert isinstance(data, bytes)
    restored = nv.load_safetensors(data)
    assert nv.nn.Linear(**restored)(nv.array([[0.0], [2.0]])).tolist() == [[0.5], [2.0]]
    assert nv.save_safetensors(restored) == data
    with pytest.raises(ValueError):
        nv.load_safetensors(data[:-1])
    with pytest.raises(TypeError):
        nv.load_safetensors(bytearray(data))
    with pytest.raises(TypeError):
        nv.save_safetensors({"w": [1]})
    for key in ("__metadata__", "__nuvec_pad_0"):
        with pytest.raises(ValueError, match="reserved"):
            nv.save_safetensors({key: weights["weight"]})


def test_shared_weights_preserve_leading_axes(device):
    x = nv.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    w, b = nv.array([[2.0, 1.0]]), nv.array([1.0])
    layer = nv.nn.Linear(w, b)
    assert layer(nv.array([1.0, 2.0])).tolist() == [5.0]
    assert layer(x).tolist() == [[[5.0], [11.0]], [[17.0], [23.0]]]

    def objective(x, w, b):
        return nv.nn.Linear(w, b)(x).sum()

    _, (dx, dw, db) = nv.value_and_grad(objective, argnums=(0, 1, 2))(x, w, b)
    assert dx.tolist() == [[[2.0, 1.0]] * 2] * 2
    assert dw.tolist() == [[16.0, 20.0]]
    assert db.tolist() == [4.0]


@pytest.mark.parametrize("center", [False, True])
def test_normalized_residual(device, center):
    raw = np.array([[[1, 2, -1], [0.5, -1, 3]]], dtype=np.float64)
    scale = np.array([2, -1, 0.5])
    shift = np.array([0.25, 1, -2])
    eps = 0.125
    x, w, b = [nv.array(a.astype(np.float32)) for a in (raw, scale, shift)]

    def block(x, w, b):
        norm = nv.nn.LayerNorm(w, b, eps=eps) if center else nv.nn.RMSNorm(w, eps=eps)
        return x + norm(x)

    z = raw - raw.mean(-1, keepdims=True) if center else raw
    inv = 1 / np.sqrt((z * z).mean(-1, keepdims=True) + eps)
    unit = z * inv
    expected = raw + unit * scale + (shift if center else 0)
    np.testing.assert_allclose(block(x, w, b).numpy(), expected, atol=2e-5)
    _, (dx, dw, db) = nv.value_and_grad(lambda x, w, b: block(x, w, b).sum(), argnums=(0, 1, 2))(
        x, w, b
    )
    dz = scale - unit * (scale * unit).mean(-1, keepdims=True)
    if center:
        dz -= scale.mean()
    np.testing.assert_allclose(dx.numpy(), 1 + inv * dz, atol=2e-5)
    np.testing.assert_allclose(dw.numpy(), unit.sum((0, 1)), atol=2e-5)
    np.testing.assert_allclose(db.numpy(), [2 if center else 0] * 3, atol=2e-5)


def test_normalization_contracts(device):
    x = nv.array([0.0, 0.0])
    for norm in (nv.nn.RMSNorm, nv.nn.LayerNorm):
        assert norm()(x).tolist() == [0.0, 0.0]
        for eps in (0, -1, float("inf"), float("nan"), 1e-100, 1e100):
            with pytest.raises(ValueError, match="eps"):
                norm(eps=eps)
        with pytest.raises(ValueError):
            norm(nv.array([[1.0]]))
        with pytest.raises(ValueError):
            norm(nv.array([1.0]))(x)
    assert nv.nn.LayerNorm(bias=nv.array([1.0, 2.0]))(x).tolist() == [1, 2]


@pytest.mark.parametrize(
    "length, expected, slope",
    [(2, [3, 6], [5 / 3, 5 / 3, 2 / 3]), (4, [0, 2, 3, 6], [11 / 3, 5 / 3, 2 / 3])],
)
def test_grouped_causal_attention(device, length, expected, slope):
    q = nv.zeros((1, 2, length, 1))
    k = nv.zeros((1, 1, 3, 1))
    v = nv.array([[[[2.0], [4.0], [12.0]]]])

    def attend(value):
        return nv.scaled_dot_product_attention(q, k, value, causal=True)

    np.testing.assert_allclose(np.ravel(attend(v).tolist()), expected * 2, atol=2e-5)
    dx = nv.grad(lambda value: attend(value).sum())(v)
    np.testing.assert_allclose(np.ravel(dx.tolist()), slope, atol=2e-5)


def test_projected_heads_merge_in_token_order(device):
    x = nv.array([[[1.0, 2.0], [3.0, 1.0], [1.0, 0.0]]])
    w = nv.array([[1.0, 1.0], [1.0, -1.0]])

    def block(inputs):
        h = (inputs @ w).reshape(1, -1, 2, 1).transpose(0, 2, 1, 3)
        y = nv.scaled_dot_product_attention(h, h, h, causal=True)
        return inputs + y.transpose(0, 2, 1, 3).reshape(1, 3, -1)

    dx = nv.grad(lambda inputs: block(inputs).sum())(x)
    np.testing.assert_allclose(
        block(x).tolist(), [[[4.0, 1.0], [6.982014, 2.992582], [4.635147, 1.635147]]], atol=2e-5
    )
    np.testing.assert_allclose(
        dx.tolist(), [[[2.972262, 1.111765], [5.030345, 1.035803], [1.922152, 0.847896]]], atol=2e-5
    )


def test_inspect_safetensors_without_dtype_conversion(tmp_path):
    path = tmp_path / "weights.safetensors"
    header = b'{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
    path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    info = nv.inspect_safetensors(path)
    assert info["a"] == nv.TensorInfo((2,), "bfloat16", 4)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        nv.inspect_safetensors(path)
    with pytest.raises(OSError):
        nv.inspect_safetensors(tmp_path / "missing")


def test_owned_safetensors_selection(tmp_path):
    path = tmp_path / "weights.safetensors"
    data = nv.save_safetensors({"a": nv.array([2.0]), "a.b": nv.array([3.0])})
    path.write_bytes(data)
    assert set(nv.load_safetensors(path)) == {"a", "a.b"}
    for names in ([], ["a", "a"], ["a", "missing"], [""]):
        with pytest.raises(ValueError):
            nv.load_safetensors(path, names=names)
    for names in ("a", [1], {"a"}):
        with pytest.raises(TypeError):
            nv.load_safetensors(path, names=names)
    with pytest.raises(TypeError):
        nv.load_safetensors(data, names=["a"])
    state = nv.load_safetensors(str(path), names=("a.b",))
    path.unlink()
    assert list(state) == ["a.b"]
    assert state["a.b"].tolist() == [3.0]


@pytest.mark.parametrize("backend", ["cpu", "metal", "cuda"])
def test_attention_cache(backend):
    if not any(r.backend == backend and r.is_ready for r in nv.device_report()):
        pytest.skip(f"{backend} unavailable")
    with nv.device(backend):
        cache = nv.nn.AttentionCache(capacity=4)
        assert len(cache) == 0 and cache.capacity == 4

        def step(values):
            t = len(values)
            q = nv.array(np.zeros((1, 4, t, 64), np.float32))
            k = nv.array(np.zeros((1, 2, t, 64), np.float32))
            v = np.broadcast_to(np.array(values, np.float32)[:, None], k.shape).copy()
            out = cache.attend(q, k, nv.array(v))
            assert out.device == backend and out.is_evaluated
            return out.numpy()[0, 0, :, 0]

        np.testing.assert_allclose(step([1, 3]), [1, 2])
        checkpoint = len(cache)
        np.testing.assert_allclose(step([5, 7]), [3, 4])
        with pytest.raises(ValueError, match="capacity"):
            step([99])
        assert len(cache) == 4
        cache.truncate(checkpoint)
        with pytest.raises(ValueError):
            cache.truncate(3)
        np.testing.assert_allclose(step([8, 12]), [4, 6])
        cache.clear()
        np.testing.assert_allclose(step([-3]), [-3])
        np.testing.assert_allclose(step([1]), [-1])

        # Cross the CUDA decode threshold, then overwrite both discarded tokens.
        cache = nv.nn.AttentionCache(capacity=40)
        step([0] * 30)
        step([31])
        np.testing.assert_allclose(step([33]), [2])
        cache.truncate(30)
        np.testing.assert_allclose(step([-31]), [-1])
        np.testing.assert_allclose(step([-33]), [-2])


def test_attention_cache_refuses_invalid_updates():
    with pytest.raises(ValueError, match="positive"):
        nv.nn.AttentionCache(0)
    cache = nv.nn.AttentionCache(3)
    x = nv.array(np.ones((1, 2, 1, 4), np.float32))
    cache.attend(x, x, x)
    with pytest.raises(ValueError):
        cache.attend(x, x, x[:, :1])
    with pytest.raises(ValueError):
        cache.attend(x[:, :1], x[:, :1], x[:, :1])
    with pytest.raises(ValueError, match="inference"):
        nv.grad(lambda q: cache.attend(q, x, x).sum())(x)
    assert len(cache) == 1
