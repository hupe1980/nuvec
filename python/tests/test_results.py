"""One completion boundary for eager and compiled gradients."""

import pytest

import nuvec as nv
from nuvec import _native


@pytest.mark.parametrize("backend", ["cpu", "metal"])
@pytest.mark.parametrize("compiled", [False, True])
def test_gradient_step(backend, compiled):
    if backend == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(backend), nv.guard_host_reads():
        x = nv.ones((4,))
        step = nv.value_and_grad(lambda a, b: (a * b).sum(), argnums=(0, 1))
        single = nv.value_and_grad(lambda a: (a * a).sum())
        if compiled:
            step, single = nv.compile(step), nv.compile(single)
        r = step(x, x + 1)
        pair = single(x)
        assert nv.validate(r, pair) is None
        assert nv.validate(*r) is None
        assert not r[0].is_evaluated and not pair[0].is_evaluated
        assert nv.eval(r, pair, r[0], (x, x)) is None
        assert all(g.is_evaluated for g in r[1])
        assert r[0].item() == 8
        assert [g.tolist() for g in r[1]] == [[2] * 4, [1] * 4]
        assert pair[0].item() == 4 and pair[1].tolist() == [2] * 4
        assert nv.eval() is None


@pytest.mark.parametrize("fn", [nv.eval, nv.validate])
def test_structure(fn, monkeypatch):
    x = nv.ones((2,)) + 1
    calls = []
    monkeypatch.setattr(_native, "evaluate", calls.append)
    monkeypatch.setattr(_native, "validate", calls.append)

    class Group(tuple):
        pass

    for bad in ((), Group((x,)), [x], "sensitive", 42, object()):
        with pytest.raises(TypeError, match=rf"{fn.__name__} args\[1\]\[1\]\[0\]") as exc:
            fn(x, (x, (bad,)))
        assert "sensitive" not in str(exc.value)
    nested = x
    for _ in range(32):
        nested = (nested,)
    with pytest.raises(TypeError, match="32 tuple levels"):
        fn((nested,))
    assert not calls and not x.is_evaluated
    fn(nested, x)
    assert calls == [[x._tensor, x._tensor]]


@pytest.mark.parametrize("fn", [nv.eval, nv.validate])
def test_expansion_limit(fn, monkeypatch):
    x = nv.ones(1)
    group = (x,) * 65536
    calls = []
    monkeypatch.setattr(_native, "evaluate", calls.append)
    monkeypatch.setattr(_native, "validate", calls.append)
    with pytest.raises(TypeError, match="65536"):
        fn(group, x)
    with pytest.raises(TypeError, match="65536"):
        fn(x, group)
    assert not calls
    fn(group)
    assert len(calls[0]) == 65536


def test_repeated_subtree():
    x = nv.ones(1)
    group = x
    for _ in range(17):
        group = (group, group)
    with pytest.raises(TypeError, match="65536"):
        nv.eval(group)


@pytest.mark.parametrize("operation", ["validate", "evaluate"])
def test_batch_failure(monkeypatch, operation):
    x = nv.ones(4)[1:]
    y = x + 1

    def fail(handles):
        assert handles == [x._tensor, y._tensor]
        raise RuntimeError("recorded failure")

    monkeypatch.setattr(_native, operation, fail)
    with pytest.raises(RuntimeError, match="recorded failure"):
        (nv.validate if operation == "validate" else nv.eval)((x, (y,)))
    assert not y.is_evaluated


@pytest.mark.parametrize("backend", ["cpu", "metal"])
def test_packed_completion(backend):
    if backend == "metal" and not nv.metal_available():
        pytest.skip("Metal unavailable")
    with nv.device(backend), nv.guard_host_reads():
        q = nv.quantize(nv.ones((3, 64)))
        y = nv.quantized_matmul(nv.ones((1, 64)), q)
        assert nv.validate(q, (y, q)) is None
        assert not any(a.is_evaluated for a in (*q.arrays, y))
        assert nv.eval((q, y)) is None
        assert all(a.is_evaluated for a in (*q.arrays, y))
        assert y.tolist() == [[64.0] * 3]


@pytest.mark.parametrize("fn", [nv.eval, nv.validate])
def test_packed_structure(fn, monkeypatch):
    x = nv.ones((1, 64))
    q = nv.quantize(x)
    calls = []
    monkeypatch.setattr(_native, "evaluate", calls.append)
    monkeypatch.setattr(_native, "validate", calls.append)
    with pytest.raises(TypeError, match=r"args\[1\]\[1\]") as exc:
        fn(q, (x, "sensitive"))
    assert "sensitive" not in str(exc.value)
    assert not calls
    nested = q
    for _ in range(32):
        nested = (nested,)
    fn(nested, x, q)
    roles = [a._tensor for a in q.arrays]
    assert calls == [[*roles, x._tensor, *roles]]
    with pytest.raises(TypeError, match=r"compile output\[1\]"):
        nv.compile(lambda a: (a, q))(x)


@pytest.mark.parametrize("fn", [nv.eval, nv.validate])
def test_packed_limit(fn, monkeypatch):
    x = nv.ones((1, 64))
    q = nv.quantize(x)
    group = (q,) * 21845
    calls = []
    monkeypatch.setattr(_native, "evaluate", calls.append)
    monkeypatch.setattr(_native, "validate", calls.append)
    with pytest.raises(TypeError, match="65536"):
        fn(group, x, x)
    with pytest.raises(TypeError, match="65536"):
        fn(x, x, group)
    with pytest.raises(TypeError, match="65536"):
        fn(*group, q)
    assert not calls
    fn(group, x)
    assert len(calls[0]) == 65536
