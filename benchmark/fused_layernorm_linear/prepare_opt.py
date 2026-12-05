"""Export a local pre-LayerNorm OPT checkpoint with dynamic W4A4 or W8A8."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors.torch import save_file

FOLDED_NORMS = {
    "self_attn.q_proj": "self_attn_layer_norm",
    "self_attn.k_proj": "self_attn_layer_norm",
    "self_attn.v_proj": "self_attn_layer_norm",
    "fc1": "final_layer_norm",
}
QUANTIZED = (*FOLDED_NORMS, "self_attn.out_proj", "fc2")


@torch.inference_mode()
def prepare(source: Path, destination: Path, bits: int) -> None:
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] != "opt" or not config["do_layer_norm_before"]:
        raise ValueError("Expected a pre-LayerNorm OPT checkpoint")
    state = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True,
                       mmap=True)
    total_layers = config["num_hidden_layers"]
    maximum = (1 << (bits - 1)) - 1
    destination.mkdir()
    weight_map = {}
    total_size = 0
    for index in range(total_layers + 1):
        prefix = f"model.decoder.layers.{index}."
        if index < total_layers:
            tensors = {key: value.half() for key, value in state.items() if key.startswith(prefix)}
            for projection in QUANTIZED:
                name = prefix + projection
                original = tensors.pop(name + ".weight").cuda().float()
                if projection in FOLDED_NORMS:
                    norm = prefix + FOLDED_NORMS[projection]
                    gamma = state[norm + ".weight"].cuda().float()
                    beta = state[norm + ".bias"].cuda().float()
                    bias = tensors[name + ".bias"].cuda().float()
                    tensors[name + ".bias"] = ((original * beta).sum(-1) + bias).half().cpu()
                    tensors[norm + ".weight"] = torch.ones_like(tensors[norm + ".weight"])
                    tensors[norm + ".bias"] = torch.zeros_like(tensors[norm + ".bias"])
                    original.mul_(gamma)
                minimum_scale = 1e-7 if bits == 4 else 1e-8
                scales = (original.abs().amax(-1) * (2 / ((1 << bits) - 1))).clamp_min(minimum_scale)
                codes = (original / scales[:, None]).round_().clamp_(-maximum - 1, maximum)
                codes = codes.to(torch.int8)
                if bits == 4:
                    tensors[name + ".weight_packed"] = pack_to_int32(codes, 4).cpu()
                    tensors[name + ".weight_shape"] = torch.tensor(codes.shape)
                    scales = scales.half()
                else:
                    tensors[name + ".weight"] = codes.cpu()
                tensors[name + ".weight_scale"] = scales[:, None].cpu()
        else:
            tensors = {
                key: value.half().clone()
                for key, value in state.items()
                if not key.startswith("model.decoder.layers.") and key != "lm_head.weight"
            }
        shard = f"model-{index + 1:05d}-of-{total_layers + 1:05d}.safetensors"
        save_file(tensors, destination / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, shard))
        total_size += sum(value.nbytes for value in tensors.values())

    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized" if bits == 4 else "int-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {f"w{bits}a{bits}": {
            "targets": ["Linear"],
            "weights": {"num_bits": bits, "type": "int", "strategy": "channel",
                        "symmetric": True, "dynamic": False},
            "input_activations": {"num_bits": bits, "type": "int", "strategy": "token",
                                  "symmetric": True, "dynamic": True},
        }},
    }
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": total_size}, "weight_map": weight_map,
    }, indent=2) + "\n")
    for name in ("tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"):
        shutil.copyfile(source / name, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bits", required=True, type=int, choices=(4, 8))
    args = parser.parse_args()
    prepare(args.model, args.output, args.bits)


if __name__ == "__main__":
    main()
