# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx==0.33.0",
#   "mlx-lm @ git+https://github.com/ml-explore/mlx-lm@bd0c171d51c5791b9640688ae23b915cf3fdf4b5",
# ]
# ///
"""Records tiny random Qwen 4 models with mlx-lm, and their outputs, as test fixtures.

mlx-lm has this family after 0.32.2, so the commit is pinned here. Each case is a directory
under `crates/nuvec-lm/tests/fixtures/` with `config.json`, `model.safetensors` and
`expected.safetensors`: for a short prompt (causal attention, sparse while decoding) and a
long one (sparse from the prompt on), the logits of the prompt run at once, and 24 greedy
tokens with the logits of each step. `mtp.safetensors` beside the float32 model is a random
multi-token-prediction head in the original checkpoints' layout, put together from mlx-lm's layers
as mlx-vlm 0.8.6's `qwen4_exp_mtp`, and `mtp_expected.safetensors` its logits after the long prompt
and those of a second draft from its own state.

Usage: `uv run scripts/fixtures/qwen4_fixtures.py`
"""

import json
import random
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten, tree_map_with_path
from mlx_lm.models import qwen4_exp
from mlx_lm.models.cache import CacheList, KVCache, make_prompt_cache
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual

OUT = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures"
EOS = 2
SHORT = [3, 17, 92, 5, 64, 33, 101, 8, 77, EOS, 45, 120, 9]
LONG = [random.Random(7).randrange(128) for _ in range(61)]
LONG[20] = LONG[41] = LONG[42] = EOS
TEXT = {
    "model_type": "qwen4_moe_text", "hidden_size": 64, "num_hidden_layers": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 128,
    "rms_norm_eps": 1e-6, "max_position_embeddings": 512, "eos_token_id": EOS,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 32,
    "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
    "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 64, "hc_count": 4, "hc_lowrank": 32,
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 16,
    "indexer_compress_ratio": 4, "ngram_size": 3, "heads_per_ngram": 1,
    "ngram_vocab_size_base": 97, "make_ngram_vocab_size_divisible_by": 16,
    "split_ngram_parts": 4, "ple_embed_dim": 64, "ple_layer_ids": [2], "ple_conv_kernel_size": 4,
    "tie_word_embeddings": False,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                        "mrope_section": [2, 1, 1], "mrope_interleaved": True},
}


def run(model, prompt: list[int], name: str) -> dict[str, mx.array]:
    at_once = model(mx.array([prompt]))[0]
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt]), cache=cache)[:, -1]
    tokens, steps = [], []
    for _ in range(24):
        steps.append(logits[0])
        token = mx.argmax(logits, axis=-1)
        tokens.append(token.item())
        logits = model(token[None], cache=cache)[:, -1]
    return {
        f"{name}_prompt": mx.array(prompt), f"{name}_logits": at_once.astype(mx.float32),
        f"{name}_tokens": mx.array(tokens), f"{name}_steps": mx.stack(steps).astype(mx.float32),
    }


class Head(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.hidden_size
        args = replace(args, layer_types=["full_attention"], ple_layer_ids=[], num_hidden_layers=1)
        self.pre_fc_norm_embedding = nn.RMSNorm(d, args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(args.hc_count * d, args.rms_norm_eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [DecoderLayer(args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)

    def __call__(self, ids, embeddings, streams, cache):
        h = self.pre_fc_norm_hidden(streams).reshape(*ids.shape, -1, embeddings.shape[-1])
        h = self.fc_hidden(h) + self.fc_embedding(self.pre_fc_norm_embedding(embeddings))[..., None, :]
        mask = "causal" if ids.shape[1] > 1 else None
        return self.layers[0](h.reshape(streams.shape), mask=mask, conv_mask=None, cache=cache, ids=ids)


def record_head(model, spread, out: Path) -> None:
    """The head's file and logits: over the prompt, then for one more draft."""
    mx.random.seed(17)
    head = Head(model.args.text)
    head.update(tree_map_with_path(spread, head.parameters()))
    ids = mx.array([LONG])
    streams, mixer = {}, model.model.hyper_connection_mixer
    model.model.hyper_connection_mixer = lambda h: streams.setdefault("h", h)
    model.model(ids)
    model.model.hyper_connection_mixer = mixer
    cache = CacheList(KVCache(), KVCache())
    logits = lambda h: model.lm_head(head.hyper_connection_mixer(h))
    h = head(ids[:, 1:], model.model.embed_tokens(ids[:, 1:]), streams["h"][:, :-1], cache)
    first = logits(h)[0]
    token = mx.argmax(first[-1:], axis=-1)[None]
    second = logits(head(token, model.model.embed_tokens(token), h[:, -1:], cache))[0]
    mx.save_safetensors(str(out / "mtp_expected.safetensors"), {"first": first, "second": second})

    stored = {}
    rank = model.args.text.hc_lowrank
    for k, v in tree_flatten(head.parameters()):
        if "norm" in k:
            v = v - 1
        if k.endswith("connection.input_mix_weight_down.weight"):
            stored["mtp." + k.replace("input_mix_weight_down", "block_inject_weight")] = v[rank:]
            v = v[:rank]
        stored["mtp." + k] = v
    mx.save_safetensors(str(out / "mtp.safetensors"), stored)


def main() -> None:
    for name, dtype, bits, seed in (
        ("qwen4_moe_f32", mx.float32, None, 11),
        ("qwen4_moe_bf16", mx.bfloat16, None, 12),
        ("qwen4_moe_q4", mx.bfloat16, 4, 13),
    ):
        mx.random.seed(seed)
        config = {"model_type": "qwen4_moe", "text_config": TEXT, "tie_word_embeddings": False}
        model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(config))

        def spread(path, a):
            # Norms, decays and tables away from their constant initial values.
            constant = path.endswith(("norm.weight", "dt_bias", "A_log")) or ".norm_" in path
            return a + 0.3 * mx.random.normal(a.shape) if constant else a * 1.5

        model.update(tree_map_with_path(spread, model.parameters()))
        model.set_dtype(dtype)
        if bits:
            config["quantization"] = {"group_size": 32, "bits": bits}
            nn.quantize(model, 32, bits, class_predicate=lambda p, m: hasattr(
                m, "to_quantized") and model.quant_predicate(p, m) and m.weight.shape[-1] % 32 == 0)
        mx.eval(model.parameters())
        model.eval()
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        mx.save_safetensors(str(out / "model.safetensors"), dict(tree_flatten(model.parameters())))
        expected = run(model, SHORT, "short") | run(model, LONG, "long")
        mx.save_safetensors(str(out / "expected.safetensors"), expected)
        if name == "qwen4_moe_f32":
            record_head(model, spread, out)
        print(name, expected["short_tokens"].tolist(), expected["long_tokens"].tolist())


if __name__ == "__main__":
    main()
