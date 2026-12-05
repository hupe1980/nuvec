# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.15.0", "transformers==5.26.0", "safetensors==0.8.0"]
# ///
"""Replay two text-only DiffusionGemma generations using frozen toy weights and one CPU thread."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from safetensors.torch import load_model
from transformers import DiffusionGemmaConfig, DiffusionGemmaForBlockDiffusion
from transformers.models.diffusion_gemma import (
    configuration_diffusion_gemma,
    generation_diffusion_gemma,
    modeling_diffusion_gemma,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures/diffusion_gemma"
PROMPT = [1, 17, 5]
CANVAS = 4
GENERATION_SEED = 38
LOGIT_ATOL = 1e-5
CONFIG = {
    "text_config": {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "global_head_dim": 8,
        "num_global_key_value_heads": 1,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 16,
        "moe_intermediate_size": 8,
        "num_experts": 4,
        "top_k_experts": 2,
        "max_position_embeddings": 32,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    },
    # The upstream container constructs a vision tower even for pure token inputs.
    "vision_config": {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "patch_size": 2,
        "position_embedding_size": 16,
        "pooling_kernel_size": 2,
    },
    "self_conditioning_size": 8,
    "canvas_length": CANVAS,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CanvasStream:
    """Observe the public upstream streamer. Its first put contains the input prompt."""

    def __init__(self):
        self.events = []

    def put(self, value):
        self.events.append(
            {"kind": "commit" if self.events else "prompt", "ids": value[0].tolist()}
        )

    def put_draft(self, value):
        self.events.append({"kind": "draft", "ids": value[0].tolist()})

    def end(self):
        self.events.append({"kind": "end"})


def observe(model, eos_id):
    encodes, denoises, first_logits = [], [], []
    stream = CanvasStream()

    def encoded(_module, _args, kwargs, output):
        encodes.append(
            {
                "ids": kwargs["input_ids"][0].tolist(),
                "positions": kwargs["position_ids"][0].tolist(),
                "context": int(output.cache.get_seq_length()),
            }
        )

    # generate calls self.forward directly for denoising; a top-level module hook would miss it.
    forward = model.forward

    @wraps(forward)
    def measured_forward(*args, **kwargs):
        output = forward(*args, **kwargs)
        denoises.append(
            {
                "ids": kwargs["decoder_input_ids"][0].tolist(),
                "self_conditioned": kwargs["self_conditioning_logits"] is not None,
            }
        )
        if not first_logits:
            first_logits.extend(output.logits[0].float().tolist())
        return output

    torch.manual_seed(GENERATION_SEED)
    model.generation_config.eos_token_id = eos_id
    hook = model.model.encoder.register_forward_hook(encoded, with_kwargs=True)
    try:
        with patch.object(model, "forward", measured_forward), torch.inference_mode():
            result = model.generate(
                torch.tensor([PROMPT], device="cpu"),
                max_new_tokens=2 * CANVAS,
                max_denoising_steps=2,
                stability_threshold=9,
                disable_compile=True,
                pad_token_id=0,
                streamer=stream,
            )
    finally:
        hook.remove()
    return {
        "eos_id": eos_id,
        "encoder": encodes,
        "decoder": denoises,
        "first_logits": first_logits,
        "events": stream.events,
        "sequences": result.sequences[0].tolist(),
        "decoder_passes": len(denoises),
        "tokens_per_forward": result.tokens_per_forward.item(),
    }


def commits(trace):
    return [event["ids"] for event in trace["events"] if event["kind"] == "commit"]


def check_trace(trace, count):
    blocks = commits(trace)
    expected_events = ["prompt"] + ["draft", "draft", "commit"] * count + ["end"]
    if [event["kind"] for event in trace["events"]] != expected_events:
        raise ValueError("unexpected upstream draft/commit sequence")
    prior = [PROMPT, *blocks[:-1]]
    offset = 0
    if len(trace["encoder"]) != count:
        raise ValueError("unexpected number of encoder calls")
    for call, ids in zip(trace["encoder"], prior, strict=True):
        end = offset + len(ids)
        if call != {"ids": ids, "positions": list(range(offset, end)), "context": end}:
            raise ValueError(
                "encoder input, positions or cache length differs from committed history"
            )
        offset = end
    if trace["events"][0]["ids"] != PROMPT or trace["sequences"] != PROMPT + [
        token for block in blocks for token in block
    ]:
        raise ValueError("committed stream differs from returned sequence")
    if [step["self_conditioned"] for step in trace["decoder"]] != [False, True] * count:
        raise ValueError("unexpected denoising or self-conditioning transitions")


def replay():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(128)
    config = DiffusionGemmaConfig(**CONFIG)
    config._attn_implementation = "eager"
    with torch.device("cpu"):
        model = DiffusionGemmaForBlockDiffusion(config).float().eval()
    weights = FIXTURES / "tiny.safetensors"
    load_model(model, str(weights), strict=True, device="cpu")
    continuation = observe(model, None)
    check_trace(continuation, 2)
    eos_id = 3  # An interior token in this fixture's first native commit.
    stopped = observe(model, eos_id)
    check_trace(stopped, 1)
    block = commits(continuation)[0]
    at = block.index(eos_id)
    if not 0 < at < CANVAS - 1 or commits(stopped)[0] != block[: at + 1] + [0] * (
        CANVAS - at - 1
    ):
        raise ValueError("EOS was not retained with its suffix padded")
    if stopped["events"][:3] != continuation["events"][:3]:
        raise ValueError("provisional trajectories differ before the first commit")
    modules = (
        configuration_diffusion_gemma,
        modeling_diffusion_gemma,
        generation_diffusion_gemma,
    )
    return {
        "format": 1,
        "device": "cpu",
        "dtype": "float32",
        "threads": 1,
        "torch": version("torch").split("+")[0],
        "transformers": version("transformers"),
        "safetensors": version("safetensors"),
        "weight_initialization_seed": 128,
        "upstream_sha256": {
            m.__name__.split(".")[-1]: sha256(m.__file__) for m in modules
        },
        "config": CONFIG,
        "weights_sha256": sha256(weights),
        "parameters": sum(p.numel() for p in model.parameters()),
        "prompt": PROMPT,
        "generation_seed": GENERATION_SEED,
        "max_new_tokens": 2 * CANVAS,
        "max_denoising_steps": 2,
        "stability_threshold": 9,
        "first_logits_atol": LOGIT_ATOL,
        "continuation": continuation,
        "eos": stopped,
    }


def compare(expected, observed, path="$", logits=False):
    if type(expected) is not type(observed):
        raise ValueError(f"{path}: different types")
    if isinstance(expected, dict):
        if expected.keys() != observed.keys():
            raise ValueError(
                f"{path}: missing or extra fields {sorted(expected.keys() ^ observed.keys())}"
            )
        for key in expected:
            compare(
                expected[key],
                observed[key],
                f"{path}.{key}",
                logits or key == "first_logits",
            )
    elif isinstance(expected, list):
        if len(expected) != len(observed):
            raise ValueError(f"{path}: different lengths")
        for i, (a, b) in enumerate(zip(expected, observed, strict=True)):
            compare(a, b, f"{path}[{i}]", logits)
    elif logits and isinstance(observed, float):
        if not math.isfinite(expected) or not math.isclose(
            expected, observed, rel_tol=0, abs_tol=LOGIT_ATOL
        ):
            raise ValueError(f"{path}: expected {expected}, observed {observed}")
    elif expected != observed:
        raise ValueError(f"{path}: expected {expected}, observed {observed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", type=Path, default=FIXTURES / "canvas.json")
    action.add_argument("--record", type=Path)
    args = parser.parse_args()
    try:
        observed = replay()
        if args.record:
            data = json.dumps(observed, indent=2, allow_nan=False) + "\n"
            args.record.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.record.parent) as stage:
                temporary = Path(stage) / "trace.json"
                temporary.write_text(data)
                temporary.replace(args.record)
        else:
            compare(json.loads(args.check.read_bytes()), observed)
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    print(
        f"{observed['parameters']:,} CPU parameters; commits {commits(observed['continuation'])}; "
        f"EOS commit {commits(observed['eos'])[0]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
