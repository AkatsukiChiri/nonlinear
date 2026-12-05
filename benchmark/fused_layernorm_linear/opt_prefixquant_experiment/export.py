"""Export the precision-tested OPT W4 codes for a paired vLLM speed benchmark."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from compressed_tensors.compressors.quantized_compressors.pack_quantized import pack_to_int32
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark.fused_layernorm_linear.opt_prefixquant_experiment.evaluate import (
    FC2_SIGN_SEED, calibrate, cached_dataset, collect, prefill, prefix_tokens, rotate, sites,
    upstream,
)


class Checkpoint:
    def __init__(self, source: Path, output: Path, model: nn.Module) -> None:
        output.mkdir()
        self.output = output
        self.config = json.loads((source / "config.json").read_text())
        self.count = self.config["num_hidden_layers"]
        self.weight_map: dict[str, str] = {}
        self.kv_scales: list[torch.Tensor] = []
        self.static_a4_scales: list[torch.Tensor] = []
        self.bytes = 0
        self.model = model
        for name in ("tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json"):
            shutil.copyfile(source / name, output / name)

    def shard(self, index: int, tensors: dict[str, torch.Tensor]) -> None:
        name = f"model-{index + 1:05d}-of-{self.count + 1:05d}.safetensors"
        save_file({key: value.cpu().contiguous() for key, value in tensors.items()},
                  self.output / name, metadata={"format": "pt"})
        self.weight_map.update(dict.fromkeys(tensors, name))
        self.bytes += sum(tensor.nbytes for tensor in tensors.values())

    def layer(
        self, index: int, layer: nn.Module, weights: dict[str, tuple[torch.Tensor, torch.Tensor]],
        act: dict[str, tuple[torch.Tensor, torch.Tensor]],
        kv: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        base = f"model.decoder.layers.{index}."
        tensors = {}
        for site, linear in sites(layer).items():
            name = base + ("self_attn." if site.endswith("_proj") else "") + site
            codes, scale = weights[site]
            tensors[name + ".weight_packed"] = pack_to_int32(codes.cpu(), 4)
            tensors[name + ".weight_shape"] = torch.tensor(codes.shape)
            tensors[name + ".weight_scale"] = scale[:, None].half()
            tensors[name + ".bias"] = linear.bias
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            tensors[base + norm + ".weight"] = torch.ones_like(layer.fc2.bias)
            tensors[base + norm + ".bias"] = torch.zeros_like(layer.fc2.bias)
        self.shard(index, tensors)
        self.kv_scales.append(torch.stack([scale for scale, _ in kv]).cpu())
        self.static_a4_scales.append(torch.cat([scale for scale, _ in act.values()]).cpu())

    def finish(self, tokens: list[int], prefix: Any, hadamard: torch.Tensor) -> None:
        tensors = {
            key: value for key, value in self.model.state_dict().items()
            if not key.startswith("model.decoder.layers.") and key != "lm_head.bias"
        }
        tensors["model.decoder.final_layer_norm.weight"] = torch.ones(
            self.config["hidden_size"], dtype=torch.float16,
        )
        tensors["model.decoder.final_layer_norm.bias"] = torch.zeros_like(
            tensors["model.decoder.final_layer_norm.weight"],
        )
        self.shard(self.count, tensors)
        self.config["tie_word_embeddings"] = False
        self.config["nonlinear_prefixquant"] = {"prefix_tokens": tokens, "fc2_sign_seed": FC2_SIGN_SEED}
        self.config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "quantization_status": "compressed",
            "ignore": ["lm_head"],
            "config_groups": {"w4a4": {
                "targets": ["Linear"],
                "weights": {"num_bits": 4, "type": "int", "strategy": "channel",
                            "symmetric": True, "dynamic": False},
                "input_activations": {"num_bits": 4, "type": "int", "strategy": "token",
                                      "symmetric": True, "dynamic": True},
            }},
        }
        (self.output / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
        (self.output / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": self.bytes}, "weight_map": self.weight_map,
        }, indent=2) + "\n")
        torch.save({
            "hadamard": hadamard.float().cpu(),
            "head_bias": self.model.lm_head.bias.cpu(),
            "prefix_kv": torch.stack([torch.stack([key, value]) for key, value in prefix]).cpu(),
            "kv_scale": torch.stack(self.kv_scales),
            "static_a4_scale": torch.stack(self.static_a4_scales),
        }, self.output / "prefixquant.pt")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "dataset-cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(2)
    torch.set_float32_matmul_precision("highest")
    pq = upstream()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, local_files_only=True, attn_implementation="sdpa",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    transform = rotate(model, pq, randomize_fc2=True)

    def had_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        return (transform(inputs[0]),)

    with patch.object(pq.data, "load_dataset", partial(cached_dataset, args.dataset_cache)):
        prefix_inputs, _ = pq.data.get_loaders("pile", tokenizer, train_size=64, val_size=0,
                                               seed=2, seqlen=512)
        calibration, _ = pq.data.get_loaders("pile", tokenizer, train_size=8, val_size=0,
                                             seed=3, seqlen=1024)
    hooks = [layer.fc2.register_forward_pre_hook(had_hook) for layer in model.model.decoder.layers]
    try:
        tokens = prefix_tokens(model, torch.cat([x for x, _ in prefix_inputs]).cuda(),
                               tokenizer.bos_token_id)
        prefix = prefill(model, torch.tensor([tokens], device="cuda")).to_legacy_cache()
        samples = collect(model, torch.cat([x for x, _ in calibration]).cuda(), prefix, 4, 256)
    finally:
        for hook in hooks:
            hook.remove()
    checkpoint = Checkpoint(args.model, args.output, model)
    calibrate(model, pq, samples, prefix, transform, 4, True, export_layer=checkpoint.layer)
    checkpoint.finish(tokens, prefix, pq.had.get_hadK(model.config.ffn_dim)[0])
    print(f"Exported calibrated checkpoint to {args.output}", flush=True)


if __name__ == "__main__":
    main()
