"""Ablate OPT W4A4 weight and activation quantization in the normal order."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from compressed_tensors.compressors.quantized_compressors.pack_quantized import (
    unpack_from_int32,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark.fused_layernorm_linear.quality_experiment.evaluate import decode, nll, prefill, score
from benchmark.fused_layernorm_linear.quality_experiment.opt_reference import (
    Projection,
    QuantizedOPTDecode,
    quantize,
)
from models.fused_rmsnorm_linear_w8a8.llama_decode import checkpoint_reader

LOCATIONS = ("qkv", "out_proj", "fc1", "fc2")
ALL = frozenset(LOCATIONS)
EMPTY: frozenset[str] = frozenset()
VARIANTS = {
    "folded_reference": (EMPTY, EMPTY, EMPTY),
    "w4_only": (ALL, EMPTY, EMPTY),
    "a4_only": (EMPTY, ALL, EMPTY),
    "w4a4": (ALL, ALL, EMPTY),
    **{f"a4_only_{name}": (EMPTY, frozenset({name}), EMPTY) for name in LOCATIONS},
    **{f"w4a4_except_{name}_a8": (ALL, ALL - {name}, frozenset({name}))
       for name in LOCATIONS},
    "w4a4_qkv_fc1_only_a4": (ALL, frozenset({"qkv", "fc1"}), frozenset({"out_proj", "fc2"})),
    "w4a4_qkv_fc1_a8": (ALL, frozenset({"out_proj", "fc2"}), frozenset({"qkv", "fc1"})),
    "w4a8": (ALL, EMPTY, ALL),
}


class FloatActivation(Projection):
    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        return x.float()


class NormalOrderAblation(QuantizedOPTDecode):
    """Keep the production experiment's eval forward and vary only QDQ."""

    def __init__(
        self, model: torch.nn.Module, checkpoint: Path, weight4: frozenset[str],
        activation4: frozenset[str], activation8: frozenset[str],
    ) -> None:
        self.layers = list(model.model.decoder.layers)
        self.native = [layer.forward for layer in self.layers]
        self.mode = "norm_quant"
        self.wrapped = []
        with checkpoint_reader(checkpoint) as read:
            for index, layer in enumerate(self.layers):
                prefix = f"model.decoder.layers.{index}."
                device = layer.fc1.weight.device

                def load(
                    name: str, modules: tuple[str, ...], norm: torch.nn.LayerNorm | None = None,
                ) -> Projection:
                    weights, biases = [], []
                    for module_name in modules:
                        if name in weight4:
                            base = prefix + module_name + "."
                            packed = read(base + "weight_packed").to(device)
                            shape = torch.Size(read(base + "weight_shape").tolist())
                            codes = unpack_from_int32(packed, 4, shape)
                            scale = read(base + "weight_scale").to(device, torch.float32)
                            weight = codes.float() * scale
                            bias = read(base + "bias").to(device, torch.float32)
                        else:
                            module = layer.get_submodule(module_name)
                            weight, bias = module.weight.float(), module.bias.float()
                            if norm is not None:
                                bias = bias + (weight * norm.bias.float()).sum(-1)
                                weight = weight * norm.weight.float()
                        weights.append(weight)
                        biases.append(bias)
                    cls = Projection if name in activation4 | activation8 else FloatActivation
                    return cls(torch.cat(weights), torch.cat(biases), 8 if name in activation8 else 4)

                qkv = load("qkv", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                           layer.self_attn_layer_norm)
                fc1 = load("fc1", ("fc1",), layer.final_layer_norm)
                out = load("out_proj", ("self_attn.out_proj",))
                fc2 = load("fc2", ("fc2",))
                self.wrapped.append(partial(self.forward, index, qkv, fc1, out, fc2))


def activation_audit(
    model: torch.nn.Module, prompt: torch.Tensor, continuation: torch.Tensor,
) -> dict[str, list[dict[str, float | int]]]:
    """Measure how common activation values and outliers compete for A4 levels."""
    rows: dict[str, list[dict[str, float | int]]] = {name: [] for name in LOCATIONS}
    handles = []

    def observe(
        location: str, index: int, normalize: bool, eps: float,
    ) -> Callable[[torch.nn.Module, tuple[torch.Tensor, ...]], None]:
        def hook(_: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            x = args[0].reshape(prompt.size(0), -1, args[0].size(-1))
            if x.size(1) != 1:
                return
            x = x.float()
            if normalize:
                x = F.layer_norm(x, (x.size(-1),), eps=eps)
            codes, scale = quantize(x, 4)
            nonzero = x.count_nonzero().item()
            extrema = x.abs().amax(-1)
            p99 = torch.quantile(x.abs(), 0.99, dim=-1)
            has_percentile = p99 > 0
            ratios = extrema[has_percentile] / p99[has_percentile]
            rows[location].append({
                "layer": index, "nonzero": nonzero,
                "new_zeros": ((codes == 0) & (x != 0)).sum().item(),
                "energy": x.square().sum().item(),
                "error_energy": (codes * scale - x).square().sum().item(),
                "absmax_over_p99_sum": ratios.sum().item(),
                "absmax_over_p99_tokens": ratios.numel(),
                "tokens": x.size(0),
            })
        return hook

    cache = prefill(model, prompt)
    for index, layer in enumerate(model.model.decoder.layers):
        for name, module, normalize in (
            ("qkv", layer.self_attn_layer_norm, True),
            ("fc1", layer.final_layer_norm, True),
            ("out_proj", layer.self_attn.out_proj, False),
            ("fc2", layer.fc2, False),
        ):
            handles.append(module.register_forward_pre_hook(
                observe(name, index, normalize, getattr(module, "eps", 1e-5)),
            ))
    try:
        decode(model, cache, continuation)
    finally:
        for handle in handles:
            handle.remove()
    return rows


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    saved = json.loads(args.protocol.read_text())
    prompt_len = saved["prompt_length"]
    width = prompt_len + saved["continuation_tokens"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = args.corpus_text.read_bytes()
    if hashlib.sha256(corpus).hexdigest() != saved["corpus_sha256"]:
        raise ValueError("Corpus must match the source evaluation protocol")
    ids = tokenizer.encode(corpus.decode(), add_special_tokens=False)
    count = args.groups * saved["batch"]
    offsets = saved["window_offsets"][:count]
    if len(offsets) != count:
        raise ValueError("The source protocol has too few windows for the requested groups")
    windows = torch.tensor([ids[i:i + width] for i in offsets], device="cuda").split(saved["batch"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
    ).cuda().eval()
    results = {}

    def measure() -> dict[str, Any]:
        losses = []
        for window in windows:
            prompt, continuation = window[:, :prompt_len], window[:, prompt_len:]
            logits = decode(model, prefill(model, prompt), continuation)
            losses.extend(nll(logits, continuation[:, 1:]))
        return score(losses)

    results["fp16"] = measure()
    print(f"fp16 PPL {results['fp16']['ppl']:.6f}", flush=True)
    audit = activation_audit(model, windows[0][:, :prompt_len], windows[0][:, prompt_len:])
    for name in args.variants:
        adapter = NormalOrderAblation(model, args.w4a4, *VARIANTS[name])
        adapter.install()
        try:
            results[name] = measure()
        finally:
            adapter.restore()
            adapter.wrapped.clear()
        del adapter
        torch.cuda.empty_cache()
        print(f"{name} PPL {results[name]['ppl']:.6f}", flush=True)
    return {"model": str(args.model), "batch": saved["batch"], "window_offsets": offsets,
            "scores": results, "activation_audit": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "w4a4", "protocol", "corpus-text", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if args.output.exists() or args.groups < 1:
        parser.error("Use a fresh output path and a positive group count")
    torch.set_float32_matmul_precision("highest")
    result = evaluate(args)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
