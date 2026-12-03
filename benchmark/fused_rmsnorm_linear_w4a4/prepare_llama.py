"""Prepare a local Llama-3 W4A4 or W8A8 checkpoint for the vLLM A/B benchmark."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors.torch import save_file

from benchmark.fused_rmsnorm_linear_w8a8.bench_decode import GROUPS
from models.fused_rmsnorm_linear_w8a8.llama_decode import checkpoint_reader


@torch.inference_mode()
def prepare(source: Path, destination: Path, bits: int) -> None:
    config = json.loads((source / "config.json").read_text())
    weights = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    folds = {
        f"{projection}.weight": f"{norm}.weight"
        for norm, projections in GROUPS.values()
        for projection in projections
    }
    quantized = {*folds, "self_attn.o_proj.weight", "mlp.down_proj.weight"}
    max_code = (1 << (bits - 1)) - 1
    destination.mkdir()
    output_index = {}
    total_size = 0
    with checkpoint_reader(source) as read:
        for index in range(config["num_hidden_layers"] + 1):
            prefix = f"model.layers.{index}."
            tensors = {}
            for name in weights:
                if name.startswith("model.layers.") and not name.startswith(prefix):
                    continue
                if not name.startswith("model.layers.") and index != config["num_hidden_layers"]:
                    continue
                suffix = name.removeprefix(prefix)
                original = read(name)
                if suffix in quantized:
                    weight = original.cuda().half().float()
                    if suffix in folds:
                        weight *= read(prefix + folds[suffix]).cuda().half().float()
                    scale = (weight.abs().amax(dim=1) * (2 / ((1 << bits) - 1))).clamp_min(1e-4)
                    if bits == 4:
                        scale = scale.half()
                    codes = (weight / scale.float()[:, None]).round_()
                    codes = codes.clamp_(-max_code - 1, max_code).to(torch.int8)
                    if bits == 4:
                        tensors[name + "_packed"] = pack_to_int32(codes, 4).cpu()
                        tensors[name + "_shape"] = torch.tensor(weight.shape)
                    else:
                        tensors[name] = codes.cpu()
                    tensors[name + "_scale"] = scale[:, None].cpu()
                elif suffix in folds.values():
                    tensors[name] = torch.ones_like(original, dtype=torch.float16)
                else:
                    tensors[name] = original.half()
            shard = f"model-{index + 1:05d}-of-{config['num_hidden_layers'] + 1:05d}.safetensors"
            save_file(tensors, destination / shard, metadata={"format": "pt"})
            output_index.update(dict.fromkeys(tensors, shard))
            total_size += sum(tensor.nbytes for tensor in tensors.values())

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
        "metadata": {"total_size": total_size}, "weight_map": output_index,
    }, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(source / name, destination / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bits", choices=(4, 8), type=int, default=4)
    args = parser.parse_args()
    prepare(args.model, args.output, args.bits)


if __name__ == "__main__":
    main()
