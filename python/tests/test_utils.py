"""`nuvec.utils` tree functions against `mlx.utils`."""

import pytest

import nuvec as nv
from nuvec import utils

mx = pytest.importorskip("mlx.core")
mutils = pytest.importorskip("mlx.utils")


def _tree(m):
    return {"a": m.array([1.0, 2.0]), "b": [m.array(3.0), {"c": m.array([4])}], "d": (m.array(5),)}


def _plain(tree):
    return mutils.tree_map(lambda x: x.tolist(), tree) if tree is not None else None


def test_tree_functions_match_mlx():
    ours, theirs = _tree(nv), _tree(mx)
    flat, mflat = utils.tree_flatten(ours), mutils.tree_flatten(theirs)
    assert [k for k, _ in flat] == [k for k, _ in mflat]
    assert [v.tolist() for _, v in flat] == [v.tolist() for _, v in mflat]
    assert utils.tree_flatten(ours, prefix=".p") == utils.tree_flatten(ours, ".p")
    back = utils.tree_unflatten(flat)
    assert [k for k, _ in utils.tree_flatten(back)] == [k for k, _ in flat]
    doubled = utils.tree_map(lambda x: x * 2, ours)
    assert utils.tree_flatten(doubled)[0][1].tolist() == [2.0, 4.0]
    paths = []
    utils.tree_map_with_path(lambda p, x: paths.append(p), ours)
    mpaths = []
    mutils.tree_map_with_path(lambda p, x: mpaths.append(p), theirs)
    assert paths == mpaths
    total = utils.tree_reduce(lambda acc, x: acc + x.sum().item(), ours, 0)
    assert total == mutils.tree_reduce(lambda acc, x: acc + x.sum().item(), theirs, 0)
    merged = utils.tree_merge({"a": nv.array(1)}, {"b": nv.array(2)})
    assert sorted(merged) == ["a", "b"]
