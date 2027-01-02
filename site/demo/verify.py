# /// script
# requires-python = ">=3.11"
# dependencies = ["nuvec==0.27.0", "numpy"]
# ///
import argparse
import hashlib
from pathlib import Path

import numpy as np
import nuvec as nv

assets = Path(__file__).resolve().parents[1] / "static" / "adapter"
rows = np.fromfile(assets / "test.bin", dtype=np.uint8).reshape(1797, 65)
x = rows[:, :64].astype(np.float32) / 16
labels = rows[:, 64]


def load(name):
    return nv.load(str(assets / f"{name}.safetensors"))


def stream(device):
    return nv.stream(nv.cpu if device == "cpu" else nv.gpu)


def scores_for(name):
    state = load(name)
    layer = nv.nn.Linear(*state["weight"].shape[::-1])
    layer.load_weights(list(state.items()))
    scores = np.array(layer(nv.array(x)))
    assert scores.shape == (1797, 10) and np.isfinite(scores).all()
    return scores


def packed_scores():
    # Unpack the low nibble first and compare against dense NumPy products.
    def project(name, inputs):
        state = {k: np.array(v) for k, v in load(name).items()}
        words = state["weight"]
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        codes = ((words[..., None] >> shifts) & 15).reshape(-1, 64)
        weights = codes.astype(np.float32) * state["scales"] + state["biases"]
        return inputs @ weights.T + state["bias"]

    return project("digits", np.maximum(project("hidden", x), 0))


def verify_classifier():
    """Check the combined export before serving its integrity hash."""
    data = (assets / "classifier.safetensors").read_bytes()
    assert len(data) == 3864
    state = load("classifier")
    for name, outputs in (("hidden", 64), ("digits", 10)):
        layer = load(name)
        for key, width, dtype in (
            ("weight", (8,), np.uint32),
            ("scales", (1,), np.float32),
            ("biases", (1,), np.float32),
            ("bias", (), np.float32),
        ):
            field = f"{name}.{key}"
            values = np.array(state.pop(field))
            assert values.shape == (outputs, *width) and values.dtype == dtype, field
            assert np.isfinite(values).all(), field
            np.testing.assert_array_equal(values, np.array(layer[key]), err_msg=field)
    assert not state, "unexpected classifier fields"


def check_packed(device):
    """Compare the Rust export with the independent two-file NumPy reference."""
    reference = packed_scores()
    expected = reference.argmax(1)
    assert (expected == labels).sum() == 1701
    with stream(device):
        model = classifier_model()
        for size in (1, 8, len(x), 1):
            inputs = nv.array(x[:size])
            before = nv.cuda_stats() if device == "cuda" else None
            scores = np.array(model(inputs))
            if before is not None:
                assert nv.cuda_stats().kernel_launches > before.kernel_launches
            np.testing.assert_allclose(scores, reference[:size], rtol=0, atol=2e-5)
            np.testing.assert_array_equal(scores.argmax(1), expected[:size])
            print(device, size, "max error", np.max(np.abs(scores - reference[:size])))


def predict(name):
    return scores_for(name).argmax(axis=1)


def macro_f1(values):
    counts = np.bincount(labels * 10 + values, minlength=100).reshape(10, 10)
    print("Misses by digit", counts.sum(1) - counts.diagonal())
    return np.mean(2 * counts.diagonal() / (counts.sum(0) + counts.sum(1)))


def classifier_model():
    def layer(outputs):
        return nv.nn.QuantizedLinear(64, outputs, group_size=64, bits=4)

    model = nv.nn.Sequential(layer(64), nv.nn.ReLU(), layer(10))
    names = {"hidden": "layers.0", "digits": "layers.2"}
    weights = [(names[k.split(".")[0]] + k[k.index("."):], v) for k, v in load("classifier").items()]
    model.load_weights(weights)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-device", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    verify_classifier()
    if args.packed_device:
        check_packed(args.packed_device)
        raise SystemExit
    train_path = Path(__file__).with_name("train.bin")
    train = np.fromfile(train_path, dtype=np.uint8).reshape(3823, 65)
    assert (
        hashlib.sha256(train.tobytes()).hexdigest()
        == "028f5e244ee9135dbe3d8c684583e6518709a7b05293a4c5ecd652eafb9f4689"
    )
    assert (
        hashlib.sha256(rows.tobytes()).hexdigest()
        == "68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2"
    )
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
    packed = packed_scores()
    assert packed.shape == (1797, 10) and np.isfinite(packed).all()
    correct = (packed.argmax(axis=1) == labels).sum()
    print(f"Four-bit network: {correct}/1797")
    assert correct == 1701
