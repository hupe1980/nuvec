# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "numpy"]
# ///
"""Compiled training step time, nuvec against MLX on the same machine and device.

A transformer language model (2 layers, 256 dims, 128 tokens, batch 16) and an MNIST MLP
(784-512-512-10, batch 256), AdamW, the whole step compiled with model and optimizer
state; the median over 50 steps after 10 warm-up steps. Usage:
`uv run --with ./python scripts/benchmarks/python_training.py`.
"""

import statistics
import sys
import time
from functools import partial

import mlx.core
import mlx.nn
import mlx.optimizers
import numpy as np

import nuvec
import nuvec.nn
import nuvec.optimizers


def lm(mx, nn):
    class TransformerLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(1024, 256)
            self.transformer = nn.TransformerEncoder(2, 256, 8, norm_first=True)
            self.out_proj = nn.Linear(256, 1024)

        def __call__(self, x):
            mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])
            return self.out_proj(self.transformer(self.embedding(x), mask))

    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 1024, (16, 129))
    return TransformerLM(), (mx.array(tokens[:, :-1]), mx.array(tokens[:, 1:]))


def mlp(mx, nn):
    rng = np.random.default_rng(0)
    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10))
    return model, (mx.array(rng.random((256, 784), dtype=np.float32)), mx.array(rng.integers(0, 10, 256)))


def step_time(mx, nn, optim, build):
    model, batch = build(mx, nn)
    opt = optim.AdamW(learning_rate=1e-3)
    loss_and_grad = nn.value_and_grad(
        model, lambda m, x, y: nn.losses.cross_entropy(m(x), y, reduction="mean")
    )
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        return loss

    times = []
    for i in range(60):
        start = time.perf_counter()
        mx.eval(step(*batch), state)
        if i >= 10:
            times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> int:
    print(f"{'model':16} {'nuvec ms':>9} {'mlx ms':>9} {'mlx/nuvec':>10}")
    for name, build in [("transformer-lm", lm), ("mnist-mlp", mlp)]:
        ours = step_time(nuvec, nuvec.nn, nuvec.optimizers, build)
        theirs = step_time(mlx.core, mlx.nn, mlx.optimizers, build)
        print(f"{name:16} {ours * 1e3:9.2f} {theirs * 1e3:9.2f} {theirs / ours:10.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
