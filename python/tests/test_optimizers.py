"""`nuvec.optimizers` against `mlx.optimizers`: 30 training steps of a small network with
each optimizer, plain, with a schedule and compiled, track MLX's losses; state round-trips."""

from functools import partial

import numpy as np
import pytest

import nuvec as nv
import nuvec.optimizers as optim
from nuvec import nn
from nuvec.utils import tree_flatten, tree_unflatten

mx = pytest.importorskip("mlx.core")
mnn = pytest.importorskip("mlx.nn")
moptim = pytest.importorskip("mlx.optimizers")
mutils = pytest.importorskip("mlx.utils")

_rng = np.random.default_rng(1)
_X = _rng.normal(size=(32, 6)).astype(np.float32)
_Y = _rng.integers(0, 3, 32)

OPTIMIZERS = [
    ("SGD", {"learning_rate": 0.1}),
    ("SGD", {"learning_rate": 0.1, "momentum": 0.9, "weight_decay": 0.01, "nesterov": True}),
    ("RMSprop", {"learning_rate": 0.01}),
    ("Adagrad", {"learning_rate": 0.1}),
    ("AdaDelta", {"learning_rate": 1.0}),
    ("Adam", {"learning_rate": 0.01, "bias_correction": True}),
    ("AdamW", {"learning_rate": 0.01}),
    ("Adamax", {"learning_rate": 0.01}),
    ("Lion", {"learning_rate": 0.001}),
    ("Adafactor", {}),
    ("Muon", {"learning_rate": 0.02}),
]


def _model(m):
    return m.Sequential(m.Linear(6, 16), m.ReLU(), m.Linear(16, 3))


_INIT = [(k, np.array(v)) for k, v in mutils.tree_flatten(_model(mnn).parameters())]


def _losses(core, nnlib, optlib, unflatten, name, kw, schedule, compiled):
    model = _model(nnlib)
    model.update(unflatten([(k, core.array(v)) for k, v in _INIT]))
    if schedule:
        warmup = optlib.linear_schedule(0, 0.01, 5)
        kw = dict(
            kw, learning_rate=optlib.join_schedules([warmup, optlib.cosine_decay(0.01, 20)], [5])
        )
    opt = getattr(optlib, name)(**kw)
    loss_and_grad = nnlib.value_and_grad(
        model, lambda m, x, y: nnlib.losses.cross_entropy(m(x), y, reduction="mean")
    )

    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        grads, _ = optlib.clip_grad_norm(grads, 5.0)
        opt.update(model, grads)
        return loss

    if compiled:
        state = [model.state, opt.state]
        step = partial(core.compile, inputs=state, outputs=state)(step)
    out = []
    for _ in range(30):
        loss = step(core.array(_X), core.array(_Y))
        core.eval(model.parameters(), opt.state)
        out.append(loss.item())
    return np.array(out), opt


@pytest.mark.parametrize(
    ("name", "kw"), OPTIMIZERS, ids=[f"{n}-{i}" for i, (n, _) in enumerate(OPTIMIZERS)]
)
@pytest.mark.parametrize(("schedule", "compiled"), [(False, False), (True, False), (False, True)])
def test_optimizers_track_mlx(name, kw, schedule, compiled):
    if schedule and name == "Adafactor":
        pytest.skip("Adafactor computes its own step size")
    got, _ = _losses(nv, nn, optim, tree_unflatten, name, kw, schedule, compiled)
    want, _ = _losses(mx, mnn, moptim, mutils.tree_unflatten, name, kw, schedule, compiled)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


def test_schedules_match_mlx():
    pairs = [
        ("exponential_decay", (0.1, 0.9)),
        ("step_decay", (0.1, 0.5, 3)),
        ("cosine_decay", (0.1, 10, 0.01)),
        ("linear_schedule", (0.0, 0.1, 5)),
    ]
    for name, args in pairs:
        ours, theirs = getattr(optim, name)(*args), getattr(moptim, name)(*args)
        for step in range(12):
            np.testing.assert_allclose(
                np.array(ours(nv.array(step))), np.array(theirs(mx.array(step))), rtol=1e-6
            )


def test_state_round_trips():
    _, opt = _losses(nv, nn, optim, tree_unflatten, "Adam", {"learning_rate": 0.01}, False, False)
    saved = tree_flatten(opt.state)
    fresh = optim.Adam(learning_rate=0.01)
    fresh.state = tree_unflatten(saved)
    assert [k for k, _ in tree_flatten(fresh.state)] == [k for k, _ in saved]
    assert fresh.step.item() == 30
