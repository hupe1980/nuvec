# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2"]
# ///
"""Regenerate the routed LoRA forward, gradient and model-directory oracles offline."""
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.tuner.lora import LoRASwitchLinear
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import load_model

ROOT = Path(__file__).resolve().parents[1] / "crates/nuvec-lm/tests/fixtures"
OUT = ROOT / "adapters_qwen3_moe"
mx.set_default_device(mx.cpu)
mx.random.seed(126)
OUT.mkdir(exist_ok=True)


def values(shape, scale):
    return mx.random.normal(shape) * scale


def layer_reference():
    linear = SwitchLinear(32, 8, 4)
    linear.bias = values((4, 8), 0.1)
    adapted = LoRASwitchLinear.from_base(linear, r=3, scale=1.5)
    adapted.lora_b = values((4, 8, 3), 0.1)
    x = values((3, 1, 1, 32), 0.2)
    routes = mx.array([[2, 1], [1, 0], [2, 1]], dtype=mx.uint32)
    # Expert 3 stays cold, expert 1 is selected by three tokens.
    store = dict(weight=linear.weight, bias=linear.bias, a=adapted.lora_a,
                 b=adapted.lora_b, x=x, routes=routes)
    for name in ("dense", "packed"):
        if name == "packed":
            adapted.linear = linear.to_quantized(group_size=32, bits=4)
            store.update({k: getattr(adapted.linear, k) for k in ("scales", "biases")})
            store["packed_weight"] = adapted.linear.weight
        for sorted_rows in (False, True):
            tag = f"{name}_{'sorted' if sorted_rows else 'unsorted'}"
            if sorted_rows:
                indices = routes.flatten()
                order = mx.argsort(indices)
                indices = indices[order]
                inp = x.reshape(3, 1, 32)[order // 2]
            else:
                indices, inp = routes, x
            def output(x, a, b):
                adapted.lora_a, adapted.lora_b = a, b
                return adapted(x, indices, sorted_indices=sorted_rows)
            primals = [inp, store["a"], store["b"]]
            y = output(*primals)
            cot = values(y.shape, 0.3)
            _, (dx, da, db) = mx.vjp(output, primals, [cot])
            store.update({f"{tag}_{k}": v for k, v in
                          dict(x=inp, routes=indices, y=y, cot=cot,
                               dx=dx, da=da, db=db).items()})
    mx.save_safetensors(str(OUT / "layer.safetensors"), store)


def model_reference():
    model, _ = load_model(ROOT / "qwen3_moe_f32")
    model.freeze()
    params = dict(rank=2, scale=3.0, dropout=0.1, keys=["mlp.switch_mlp.gate_proj"])
    linear_to_lora_layers(model, 1, params)
    model.update(tree_unflatten([(k, values(v.shape, 0.12) if k.endswith("lora_b") else v)
                                 for k, v in tree_flatten(model.trainable_parameters())]))
    model.eval()
    mx.save_safetensors(str(OUT / "adapters.safetensors"),
                        dict(tree_flatten(model.trainable_parameters())))
    config = dict(fine_tune_type="lora", num_layers=1, lora_parameters=params)
    (OUT / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    prompt = mx.load(str(ROOT / "qwen3_moe_f32/expected.safetensors"))["prompt"]
    mx.save_safetensors(str(OUT / "expected.safetensors"),
                        dict(prompt=prompt, logits=model(prompt.reshape(1, -1))))


if __name__ == "__main__":
    layer_reference()
    model_reference()
