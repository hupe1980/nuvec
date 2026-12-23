"""grad, value_and_grad, jvp, vjp, vmap and compile with MLX's signatures and trees."""

import numpy as np
import pytest

import nuvec as nv

mx = pytest.importorskip("mlx.core")


def both(f):
    """``f(module)`` in nuvec and MLX gives the same nested values."""
    ours, theirs = f(nv), f(mx)

    def flat(t):
        if isinstance(t, (list, tuple)):
            return [x for v in t for x in flat(v)]
        if isinstance(t, dict):
            return [x for k in sorted(t) for x in flat(t[k])]
        return [] if t is None else [np.array(t)]

    for a, b in zip(flat(ours), flat(theirs), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_grad_argnums():
    def f(x, y):
        return (x * x * y).sum()

    both(lambda m: m.grad(f)(m.array([1.0, 2.0]), m.array([3.0, 4.0])))
    both(lambda m: m.grad(f, argnums=1)(m.array([1.0, 2.0]), m.array([3.0, 4.0])))
    both(lambda m: m.grad(f, argnums=(0, 1))(m.array([1.0, 2.0]), m.array([3.0, 4.0])))
    both(lambda m: m.value_and_grad(f, argnums=[1, 0])(m.array([1.0, 2.0]), m.array([3.0, 4.0])))


def test_grad_of_trees_and_aux():
    def loss(params, x):
        y = params["w"] * x + params["b"][0]
        return (y * y).sum(), y

    def run(m):
        params = {"w": m.array([1.0, -2.0]), "b": [m.array(0.5)]}
        (value, aux), grads = m.value_and_grad(loss)(params, m.array([3.0, 4.0]))
        return value, aux, grads

    both(run)


def test_grad_argnames():
    def f(x, *, scale):
        return (x * scale).sum()

    both(lambda m: m.grad(f, argnames="scale")(m.array([1.0, 2.0]), scale=m.array(3.0)))


def test_higher_order():
    both(lambda m: m.grad(m.grad(lambda x: m.sin(x)))(m.array(0.5)))


def test_jvp_vjp():
    def f(x, y):
        return x * y, x + y

    both(
        lambda m: m.jvp(f, [m.array([1.0, 2.0]), m.array(3.0)], [m.array([1.0, 0.0]), m.array(1.0)])
    )
    both(lambda m: m.vjp(f, [m.array([1.0, 2.0]), m.array([3.0, 4.0])], [m.ones(2), m.ones(2)]))


def test_vmap():
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    both(lambda m: m.vmap(lambda a: a.sum())(m.array(x)))
    both(lambda m: m.vmap(lambda a, b: a * b, in_axes=(0, None))(m.array(x), m.array(2.0)))
    both(lambda m: m.vmap(lambda a: a * 2, in_axes=1, out_axes=1)(m.array(x)))
    both(lambda m: m.vmap(lambda a: (a.sum(), a * 2))(m.array(x)))


def test_compile():
    calls = []

    def f(x, y, scale=2.0):
        calls.append(1)
        return {"out": nv.exp(x) * y * scale}

    g = nv.compile(f)
    x, y = nv.array([0.0, 1.0]), nv.array([1.0, 2.0])
    first = g(x, y)["out"]
    second = g(x + 1, y)["out"]
    assert len(calls) == 1
    np.testing.assert_allclose(np.array(second), np.exp([1, 2]) * [1, 2] * 2, rtol=1e-6)
    g(x, y, scale=3.0)
    assert len(calls) == 2
    np.testing.assert_allclose(np.array(first), np.exp([0, 1]) * [1, 2] * 2, rtol=1e-6)


def test_compile_implicit_state():
    state = {"w": nv.array([1.0, 2.0])}

    def update(x):
        state["w"] = state["w"] + x
        return state["w"].sum()

    step = nv.compile(update, inputs=state, outputs=state)

    assert step(nv.array(1.0)).item() == 5
    assert state["w"].tolist() == [2.0, 3.0]
    assert step(nv.array(1.0)).item() == 7
    assert state["w"].tolist() == [3.0, 4.0]


def test_compile_training_step():
    def loss(w, x, y):
        return ((x @ w - y) ** 2).mean()

    step = nv.compile(nv.value_and_grad(loss))
    w = nv.zeros((2, 1))
    x = nv.array([[1.0, 2.0], [3.0, 4.0]])
    y = nv.array([[1.0], [2.0]])
    for _ in range(3):
        value, g = step(w, x, y)
        w = w - 0.05 * g
    assert value.item() < 2.5


def test_disable_compile():
    calls = []

    def f(x):
        calls.append(1)
        return x + 1

    nv.disable_compile()
    try:
        g = nv.compile(f)
        g(nv.array(1.0))
        g(nv.array(1.0))
    finally:
        nv.enable_compile()
    assert len(calls) == 2


def test_errors_from_the_function_propagate():
    def bad(x):
        raise KeyError("inside")

    with pytest.raises(KeyError, match="inside"):
        nv.grad(bad)(nv.array(1.0))
    with pytest.raises(ValueError, match="scalar"):
        nv.grad(lambda x: "x")(nv.array(1.0))


def _custom_cases(m):
    out = []

    @m.custom_function
    def f(x, y, scale=2.0):
        return x * y * scale

    @f.vjp
    def f_vjp(primals, cotangent, output, scale=2.0):
        return cotangent * 10 * scale, cotangent * 20

    @f.jvp
    def f_jvp(primals, tangents, scale=2.0):
        return tangents[0] * 3 + tangents[1]

    @f.vmap
    def f_vmap(inputs, axes, scale=2.0):
        return inputs[0] * inputs[1] * 100, axes[0]

    x, y = m.array(1.0), m.array(2.0)
    out.append(m.grad(lambda x, y: f(x, y, scale=3.0), argnums=(0, 1))(x, y))
    out.append(m.jvp(f, [x, y], [m.array(1.0), m.array(1.0)]))
    out.append(m.vmap(f)(m.array([1.0, 2.0]), m.array([3.0, 4.0])))
    out.append(f(x, 3.0))  # a non-array argument is a constant

    @m.custom_function
    def g(d):
        return d["a"] * 2, d["b"]

    @g.vjp
    def g_vjp(primals, cotangents, outputs):
        return ({"a": cotangents[0] * 7, "b": cotangents[1]},)

    out.append(m.grad(lambda d: g(d)[0].sum() + g(d)[1].sum())({"a": x, "b": y}))

    @m.custom_function
    def h(x):
        return m.sin(x)

    @h.vjp
    def h_vjp(primal, cotangent, output):
        return cotangent * 100

    out.append(m.grad(h)(x))

    @m.custom_function
    def plain(x):
        return m.exp(x)

    out.append((m.grad(plain)(m.array(0.0)), m.vmap(plain)(m.array([0.0, 1.0]))))

    @m.custom_function
    def two(x, y):
        return x + y, x * y

    @two.vmap
    def two_vmap(inputs, axes):
        return (inputs[0] + inputs[1], inputs[0] * inputs[1]), (0, 0)

    out.append(m.vmap(two)(m.array([1.0, 2.0]), m.array([3.0, 4.0])))
    out.append(m.compile(lambda x: m.grad(h)(x))(x))
    return out


def test_custom_function_matches_mlx():
    both(_custom_cases)


def test_custom_function_rule_errors_propagate():
    @nv.custom_function
    def f(x):
        return x * 2

    @f.vjp
    def f_vjp(primal, cotangent, output):
        raise KeyError("from the rule")

    with pytest.raises(KeyError, match="from the rule"):
        nv.grad(f)(nv.array(1.0))


def test_checkpoint_recomputes_with_the_same_random_draws():
    w = [[0.5, -1.0], [2.0, 0.25]]
    both(
        lambda m: m.grad(lambda x: m.checkpoint(lambda v: m.tanh(v @ m.array(w)))(x).sum())(
            m.array([1.0, 2.0])
        )
    )

    def block(x):
        return x * nv.random.bernoulli(0.5, x.shape)

    x = nv.ones((64,))
    nv.random.seed(3)
    kept = nv.grad(lambda x: block(x).sum())(x)
    nv.random.seed(3)
    recomputed = nv.grad(lambda x: nv.checkpoint(block)(x).sum())(x)
    assert kept.tolist() == recomputed.tolist() and 0 < kept.sum().item() < 64
