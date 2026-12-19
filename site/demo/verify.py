# /// script
# requires-python = ">=3.11"
# dependencies = ["nuvec==0.22.0", "numpy"]
# ///
import hashlib
from pathlib import Path

import numpy as np
import nuvec as nv

assets = Path(__file__).resolve().parents[1] / "static" / "adapter"
rows = np.fromfile(assets / "test.bin", dtype=np.uint8).reshape(1797, 65)
x = rows[:, :64].astype(np.float32) / 16
labels = rows[:, 64]


def scores_for(name):
    data = (assets / f"{name}.safetensors").read_bytes()
    layer = nv.nn.Linear(**nv.load_safetensors(data))
    scores = np.asarray(layer(nv.array(x)).tolist())
    assert scores.shape == (1797, 10) and np.isfinite(scores).all()
    return scores


def predict(name):
    return scores_for(name).argmax(axis=1)


def macro_f1(values):
    counts = np.bincount(labels * 10 + values, minlength=100).reshape(10, 10)
    print("Misses by digit", counts.sum(1) - counts.diagonal())
    return np.mean(2 * counts.diagonal() / (counts.sum(0) + counts.sum(1)))


if __name__ == "__main__":
    train_path = Path(__file__).with_name("train.bin")
    train = np.fromfile(train_path, dtype=np.uint8).reshape(3823, 65)
    assert hashlib.sha256(train.tobytes()).hexdigest() == "028f5e244ee9135dbe3d8c684583e6518709a7b05293a4c5ecd652eafb9f4689"
    assert hashlib.sha256(rows.tobytes()).hexdigest() == "68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2"
    assert set(map(bytes, train[:, :-1])).isdisjoint(map(bytes, rows[:, :-1]))
    assert np.bincount(labels).min() >= 20
    majority = np.full(len(labels), np.bincount(train[:, -1]).argmax())
    base, adapted = predict("base"), predict("adapted")
    controls = macro_f1(majority), macro_f1(base)
    score = macro_f1(adapted)
    print("Macro F1 (majority, base, adapted)", *controls, score)
    assert score >= max(controls) + 0.05
    before, after = base == labels, adapted == labels
    print(f"Correct out of 1797: {before.sum()} → {after.sum()}")
    print(f"Fixed {(~before & after).sum()}, new mistakes {(before & ~after).sum()}")
    # The published reference card quotes these counts.
    assert (before.sum(), after.sum(), (before & ~after).sum()) == (1606, 1699, 40)
