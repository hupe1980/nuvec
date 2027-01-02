"""`nuvec.distributed` and the sharded layers, alone and between two processes."""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import nuvec as mx
from nuvec import nn
from nuvec.utils import tree_flatten

PROGRAM = """
import numpy as np
import nuvec as mx
from nuvec import nn
from nuvec.nn.layers.distributed import shard_linear
from nuvec.nn.utils import clip_grad_norm_sharded
from nuvec.utils import tree_flatten, tree_map

group = mx.distributed.init(strict=True, backend="ring")
rank, size = group.rank(), group.size()
assert size == 2 and repr(group) == f"Group(rank={rank}, size=2)"
d, x = mx.distributed, mx.array([[1.0, 2.0], [3.0, 4.0]]) * (rank + 1)
close = lambda a, b: np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-4, atol=1e-6)
close(d.all_sum(x), [[3, 6], [9, 12]])
close(d.all_max(x, group=group), [[2, 4], [6, 8]])
close(d.all_min(x), [[1, 2], [3, 4]])
close(d.all_gather(x), [[1, 2], [3, 4], [2, 4], [6, 8]])
close(d.sum_scatter(x), [[3, 6]] if rank == 0 else [[9, 12]])
if rank == 0:
    mx.eval(d.send(x, 1))
    close(d.recv((2, 2), mx.float32, 1), 2 * x)
else:
    close(d.recv_like(x, 0), x / 2)
    mx.eval(d.send(x, 0))
try:
    group.split(0)
    raise SystemExit("the ring split")
except RuntimeError:
    pass
close(nn.average_gradients({"a": x, "b": [x[0]]})["b"][0], [1.5, 3])

mx.random.seed(3)
whole, x = nn.Linear(128, 64), mx.random.normal((4, 128))
loss = lambda m, x: (m(x) ** 2).sum()
for layer in (whole, nn.QuantizedLinear.from_linear(whole, 32, 8)):
    close(mx.distributed.all_gather(shard_linear(layer, "all-to-sharded")(x).T).T, layer(x))
    half = x[:, 64 * rank : 64 * (rank + 1)]
    close(shard_linear(layer, "sharded-to-all")(half), layer(x))
slope = nn.value_and_grad(whole, loss)(whole, x)[1]["weight"]
part = shard_linear(whole, "all-to-sharded")
close(nn.value_and_grad(part, loss)(part, x)[1]["weight"], mx.split(slope, 2)[rank])
copy = nn.Linear(128, 64)
copy.update(tree_map(lambda a: a, whole.parameters()))
full = nn.fully_shard(copy)
assert [a.shape for _, a in tree_flatten(full.parameters())] == [(32, 128), (32,)]
value, grads = nn.value_and_grad(full, loss)(full, x)
close(value, loss(whole, x))
close(grads["module"]["weight"], mx.split(slope, 2)[rank])
_, norm = clip_grad_norm_sharded({"w": grads["module"]["weight"]}, 1.0)
close(norm, mx.linalg.norm(slope))
print("done")
"""


def test_two_processes(tmp_path: Path) -> None:
    with socket.socket() as a, socket.socket() as b:
        for s in (a, b):
            s.bind(("127.0.0.1", 0))
        hosts = [[f"127.0.0.1:{s.getsockname()[1]}"] for s in (a, b)]
    (tmp_path / "hosts.json").write_text(json.dumps(hosts))
    (tmp_path / "program.py").write_text(PROGRAM)
    env = {**os.environ, "MLX_HOSTFILE": str(tmp_path / "hosts.json")}
    running = [
        subprocess.Popen(
            [sys.executable, str(tmp_path / "program.py")],
            env={**env, "MLX_RANK": str(rank)},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for rank in range(2)
    ]
    try:
        texts = [p.communicate(timeout=120)[0] for p in running]
    finally:
        for p in running:
            p.kill()
    assert all(text.endswith("done\n") for text in texts), "\n".join(texts)


def test_one_process() -> None:
    group = mx.distributed.init()
    assert (group.rank(), group.size()) == (0, 1)
    x = mx.array([1.0, 2.0])
    for name in ("all_sum", "all_max", "all_min", "all_gather", "sum_scatter"):
        np.testing.assert_array_equal(np.array(getattr(mx.distributed, name)(x)), [1, 2])
    with pytest.raises(ValueError, match="end"):
        mx.eval(mx.distributed.send(x, 0))
    with pytest.raises(RuntimeError):
        mx.distributed.init(strict=True)
    with pytest.raises(RuntimeError, match="mpi"):
        mx.distributed.init(strict=True, backend="mpi")
    with pytest.raises(ValueError, match="nope"):
        mx.distributed.init(backend="nope")
    assert mx.distributed.init(backend="nccl").size() == 1
    available = [mx.distributed.is_available(b) for b in ("any", "ring", "mpi", "nope")]
    assert available == [True, True, False, False]
    layer = nn.Linear(4, 4)
    assert nn.fully_shard(layer) is layer
    grads = dict(tree_flatten(layer.parameters()))
    assert nn.average_gradients(grads) is grads
