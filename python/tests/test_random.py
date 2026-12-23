"""mlx.core.random semantics: explicit keys give MLX's values; the global sequence is seedable."""

import numpy as np
import pytest

import nuvec as nv

mx = pytest.importorskip("mlx.core")

CASES = {
    "key": lambda m, k: k,
    "split": lambda m, k: m.random.split(k),
    "split3": lambda m, k: m.random.split(k, 3),
    "uniform": lambda m, k: m.random.uniform(shape=(5,), key=k),
    "uniform_bounds": lambda m, k: m.random.uniform(-2, 3, (2, 3), key=k),
    "uniform_array": lambda m, k: m.random.uniform(m.array([0.0, 10.0]), 20, (2,), key=k),
    "uniform_f16": lambda m, k: m.random.uniform(shape=(4,), dtype=m.float16, key=k),
    "normal": lambda m, k: m.random.normal((5,), key=k),
    "normal_loc": lambda m, k: m.random.normal((2,), loc=m.array([0.0, 10.0]), scale=2, key=k),
    "randint": lambda m, k: m.random.randint(0, 10, (6,), key=k),
    "randint_array": lambda m, k: m.random.randint(m.array([0, 5]), 10, (2,), key=k),
    "bernoulli": lambda m, k: m.random.bernoulli(0.3, (6,), key=k),
    "bernoulli_array": lambda m, k: m.random.bernoulli(m.array([0.1, 0.9]), key=k),
    "gumbel": lambda m, k: m.random.gumbel((4,), key=k),
    "categorical_1d": lambda m, k: m.random.categorical(m.array([0.0, 1.0, 2.0]), key=k),
    "categorical_samples": lambda m, k: m.random.categorical(
        m.array([[0.0, 1, 2], [2, 1, 0]]), num_samples=3, key=k
    ),
    "categorical_shape": lambda m, k: m.random.categorical(
        m.array([[0.0, 1, 2], [2, 1, 0]]), shape=(4, 2), key=k
    ),
    "permutation": lambda m, k: m.random.permutation(6, key=k),
    "permutation_rows": lambda m, k: m.random.permutation(m.arange(6).reshape(3, 2), key=k),
    "laplace": lambda m, k: m.random.laplace((4,), key=k),
    "truncated_normal": lambda m, k: m.random.truncated_normal(-1, 1, (4,), key=k),
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("seed", [0, 7])
def test_matches_mlx(name, seed):
    ours = CASES[name](nv, nv.random.key(seed))
    theirs = CASES[name](mx, mx.random.key(seed))
    assert ours.shape == theirs.shape
    assert str(ours.dtype).split(".")[-1] == str(theirs.dtype).split(".")[-1]
    np.testing.assert_allclose(np.array(ours), np.array(theirs), rtol=2e-6, atol=1e-6)


def test_global_sequence_is_seedable():
    nv.random.seed(3)
    a = nv.random.uniform(shape=(3,))
    nv.random.seed(3)
    assert nv.random.uniform(shape=(3,)).tolist() == a.tolist()
    assert nv.random.uniform(shape=(3,)).tolist() != a.tolist()


def test_shape_checks():
    with pytest.raises(ValueError, match="broadcasted shape"):
        nv.random.uniform(nv.array([0.0, 1.0]), 2)
    with pytest.raises(ValueError, match="At most one"):
        nv.random.categorical(nv.zeros((2, 3)), shape=(2,), num_samples=2)


def test_multivariate_normal_moments():
    mean = nv.array([1.0, -1.0])
    cov = nv.array([[2.0, 0.5], [0.5, 1.0]])
    x = nv.random.multivariate_normal(mean, cov, (20000,), key=nv.random.key(1), stream=nv.cpu)
    np.testing.assert_allclose(np.array(x.mean(0)), [1, -1], atol=0.05)
    centered = np.array(x) - np.array(x).mean(0)
    np.testing.assert_allclose(centered.T @ centered / len(centered), np.array(cov), atol=0.08)
