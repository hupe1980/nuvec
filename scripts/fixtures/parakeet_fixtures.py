# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "parakeet-mlx==0.8.2", "numpy"]
# ///
"""A tiny random Parakeet-TDT checkpoint and what parakeet-mlx computes with it.

    uv run scripts/fixtures/parakeet_fixtures.py    # crates/nuvec-lm/tests/fixtures/speech/parakeet

Writes `config.json`, `model.safetensors` and `expected.safetensors` (features, the encoder's
output, and the tokens, frames and durations of greedy decoding).
"""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from parakeet_mlx.utils import from_config

OUT = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/speech/parakeet"
VOCABULARY = ["<unk>"] + [("▁" if i % 3 == 0 else "") + chr(97 + i % 26) for i in range(1, 28)] + [".", "?"]
CONFIG = {
    "target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
    "model_defaults": {"tdt_durations": [0, 1, 2, 3, 4]},
    "preprocessor": {
        "sample_rate": 16000,
        "normalize": "per_feature",
        "window_size": 0.025,
        "window_stride": 0.01,
        "window": "hann",
        "features": 16,
        "n_fft": 512,
        "dither": 1e-05,
    },
    "encoder": {
        "feat_in": 16,
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "ff_expansion_factor": 4,
        "subsampling_factor": 8,
        "self_attention_model": "rel_pos",
        "subsampling": "dw_striding",
        "conv_kernel_size": 9,
        "subsampling_conv_channels": 8,
        "pos_emb_max_len": 5000,
        "use_bias": False,
    },
    "decoder": {
        "blank_as_pad": True,
        "vocab_size": len(VOCABULARY),
        "prednet": {"pred_hidden": 24, "pred_rnn_layers": 2},
    },
    "joint": {
        "num_classes": len(VOCABULARY),
        "vocabulary": VOCABULARY,
        "jointnet": {"joint_hidden": 20, "activation": "relu", "encoder_hidden": 32, "pred_hidden": 24},
        "num_extra_outputs": 5,
    },
    "decoding": {"model_type": "tdt", "durations": [0, 1, 2, 3, 4], "greedy": {"max_symbols": 3}},
}


def main() -> None:
    mx.random.seed(7)
    model = from_config(CONFIG)
    # Weights large enough for every path to matter: random statistics for the batch norms,
    # position biases away from zero and a joint network that emits tokens of every duration.
    weights = []
    for name, value in tree_flatten(model.parameters()):
        if name.endswith("running_var"):
            value = mx.random.uniform(0.5, 2.0, value.shape)
        elif name.endswith(("running_mean", "bias", "pos_bias_u", "pos_bias_v")):
            value = mx.random.normal(value.shape) * 0.3
        elif "joint_net" in name or "joint.enc" in name or "joint.pred" in name:
            value = mx.random.normal(value.shape) * 1.5
        elif value.ndim >= 2:
            value = mx.random.normal(value.shape) * (2.0 / value.shape[-1]) ** 0.5
        if name == "joint.joint_net.2.weight":
            value = mx.concatenate([value[:-6], value[-6:-5] * 0.5, value[-5:] * 0.05])
        if name == "joint.joint_net.2.bias":
            # Blanks and every duration occur.
            value = mx.concatenate([value[:-6], mx.array([14.0, -0.6, 0.3, 0.3, 0.2, 0.1])])
        weights.append((name, value.astype(mx.float32)))
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps(CONFIG, ensure_ascii=False, indent=1) + "\n")
    model.save_weights(str(OUT / "model.safetensors"))

    features = mx.random.normal((1, 643, 16))
    encoded, _ = model.encoder(features)
    tokens, _ = model.decode(encoded)
    ratio = model.time_ratio
    expected = {
        "features": features[0],
        "encoded": encoded,
        "tokens": mx.array([t.id for t in tokens[0]], dtype=mx.int32),
        "frames": mx.array([round(t.start / ratio) for t in tokens[0]], dtype=mx.int32),
        "durations": mx.array([round(t.duration / ratio) for t in tokens[0]], dtype=mx.int32),
    }
    mx.save_safetensors(str(OUT / "expected.safetensors"), expected)
    text = "".join(t.text for t in tokens[0])
    print(f"{len(tokens[0])} tokens over {encoded.shape[1]} frames: {text!r}")
    print("durations used:", np.bincount(np.asarray(expected["durations"]), minlength=5).tolist())


if __name__ == "__main__":
    main()
