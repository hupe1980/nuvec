"""What MLX code relies on beyond names and signatures. The expected values are MLX 0.33's."""

import pickle

import numpy as np
import pytest

import nuvec as nv


def test_numpy_operands_take_the_arrays_dtype():
    half, brain = nv.ones((2,), nv.float16), nv.ones((2,), nv.bfloat16)
    assert (half * np.float32(2)).dtype == nv.float16
    assert (brain + np.ones((2,), np.float32)).dtype == nv.bfloat16
    # NumPy computes what starts with its own array.
    assert (np.ones((2,), np.float32) + half).dtype == np.float32
    assert (nv.array([1, 2]) + np.array([1, 2])).dtype == nv.int32
    assert nv.where(nv.array([True, False]), half, np.zeros(2)).dtype == nv.float16
    # A fraction is never dropped.
    assert (nv.array([1, 2]) * np.array([0.5, 0.5], np.float32)).tolist() == [0.5, 1.0]


def test_operands_that_are_no_numbers():
    x = nv.array([1])
    for other in (None, {}, object(), "a"):
        with pytest.raises((TypeError, ValueError)):
            x + other
        assert (x == other) is False and (x != other) is True


def test_scalars_format_as_numbers():
    x = nv.array([1.5, 2.0])
    assert f"{x[0]:.2f} {x}" == "1.50 array([1.5, 2], dtype=float32)"
    with pytest.raises(TypeError):
        f"{x:.2f}"


def test_gradients_of_python_numbers():
    assert nv.grad(lambda x: x**3)(2.0).item() == 12.0
    value, grads = nv.value_and_grad(lambda x, y: x * y, argnums=(0, 1))(2, nv.array(3.0))
    assert (value.item(), [g.item() for g in grads]) == (6.0, [3.0, 2.0])
    with pytest.raises(ValueError, match="argument 0 holds an array of .*int32"):
        nv.grad(lambda x: x.sum())(nv.array([1, 2]))


def test_seeded_draws_of_one_distribution():
    key, zeros = nv.random.key(0), nv.zeros
    draw = nv.random.categorical
    assert draw(zeros((4,)), num_samples=3, key=key).tolist() == [3, 1, 2]
    assert draw(zeros((1, 4)), num_samples=3, key=key).tolist() == [[3, 1, 2]]
    assert draw(zeros((1, 4)), key=key).tolist() == [1]
    assert draw(zeros((2, 4)), num_samples=3, key=key).tolist() == [[3, 1, 3], [2, 3, 3]]
    assert draw(zeros((4,)), key=key).item() == 0


def test_random_state_can_be_saved():
    state = nv.random.state
    nv.random.seed(3)
    saved = nv.array(state[0])
    first = nv.random.uniform(shape=(3,)).tolist()
    state[0] = saved
    assert nv.random.uniform(shape=(3,)).tolist() == first
    assert len(state) == 1


def test_file_errors(tmp_path):
    for kind in (RuntimeError, OSError):
        with pytest.raises(kind) as caught:
            nv.load(str(tmp_path / "none.safetensors"))
    assert str(pickle.loads(pickle.dumps(caught.value))) == str(caught.value)


def test_arange_takes_stop_by_name():
    assert nv.arange(stop=3).tolist() == [0, 1, 2]


def test_messages_name_the_mistake():
    square = nv.ones((2, 2), nv.int32)
    for call, message in [
        (lambda: square @ square, "Not supported for .*int32. Convert it"),
        (lambda: nv.transpose(square, (0, 0)), "Axis 0 is repeated"),
        (lambda: nv.einsum("ij,jk", nv.ones((2, 3)), nv.ones((2, 2))), "'j' has the sizes 3 and 2"),
        (lambda: nv.topk(nv.array([1, 2]), 5), r"^\[topk\] k = 5"),
    ]:
        with pytest.raises(ValueError, match=message):
            nv.eval(call())


def test_strided_views_share_memory_rules():
    x = nv.arange(6)
    assert nv.as_strided(x, (2, 3), (1, 2)).tolist() == [[0, 2, 4], [1, 3, 5]]
    with pytest.raises(ValueError):
        nv.eval(nv.as_strided(x, (4, 3), (1, 2)))
