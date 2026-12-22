"""End-to-end W8A8 ablation of RMSNorm and online activation quantization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.norm_ablation.graph_run import (
    INPUT_TOKENS, OUTPUT_TOKENS, StaticDecoder,
)
from benchmark.inference_breakdown.norm_ablation.run import set_norm_mode

MODES = ("original", "no_norm", "no_norm_quant")


class ActivationGroup:
    """Share quantized QKV/Gate-Up input and retain calibration values for bypass."""

    def __init__(self) -> None:
        self.input: torch.Tensor | None = None
        self.encoded: tuple[torch.Tensor, torch.Tensor] | None = None
        self.frozen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.record = False
        self.bypass = False


class W8A8Linear(nn.Module):
    def __init__(
        self, original: nn.Linear, group: ActivationGroup, retain: bool,
    ) -> None:
        super().__init__()
        from vllm import _custom_ops as ops

        self.ops = ops
        codes, scales, _ = ops.scaled_int8_quant(original.weight.contiguous())
        self.register_buffer("codes", codes.T)
        self.register_buffer("scales", scales.flatten())
        self.register_buffer("bias", original.bias)
        self.group = group
        self.retain = retain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        group = self.group
        rows = x.numel() // x.shape[-1]
        if group.bypass:
            codes, scales = group.frozen[rows]
        else:
            encoded = group.encoded if group.input is x else None
            if encoded is None:
                codes, scales, _ = self.ops.scaled_int8_quant(
                    x.flatten(0, -2).contiguous()
                )
                encoded = (codes, scales)
            if group.record and rows not in group.frozen:
                group.frozen[rows] = encoded
            group.input = x if self.retain else None
            group.encoded = encoded if self.retain else None
            codes, scales = encoded
        result = self.ops.cutlass_scaled_mm(
            codes, self.codes, scales, self.scales, x.dtype, self.bias,
        )
        return result.reshape(*x.shape[:-1], -1)


def install_w8a8(model: nn.Module) -> list[ActivationGroup]:
    groups = []
    count = 0
    for layer in model.model.layers:
        shared = {}
        for names in (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                      ("mlp.gate_proj", "mlp.up_proj")):
            group = ActivationGroup()
            groups.append(group)
            shared.update((name, (group, name != names[-1])) for name in names)
        for name, module in list(layer.named_modules()):
            if isinstance(module, nn.Linear):
                if name in shared:
                    group, retain = shared[name]
                else:
                    group, retain = ActivationGroup(), False
                    groups.append(group)
                layer.set_submodule(name, W8A8Linear(module, group, retain))
                count += 1
    assert count == 224 and len(groups) == 128
    return groups


def measure(
    model: nn.Module, ids: torch.Tensor, originals: dict[str, nn.Module],
    groups: list[ActivationGroup], graph: bool, warmup: int, repeats: int,
) -> dict[str, Any]:
    decoders = {}
    samples = {mode: [] for mode in MODES}
    warmups = {mode: [] for mode in MODES}

    def activate(mode: str) -> None:
        set_norm_mode(model, originals, mode != "original")
        for group in groups:
            group.bypass = mode == "no_norm_quant"
            group.input = None
            group.encoded = None
        assert sum(isinstance(m, LlamaRMSNorm) for m in model.modules()) == (
            65 if mode == "original" else 0
        )

    for mode in MODES:
        activate(mode)
        if graph:
            from benchmark.inference_breakdown.norm_ablation.split_graph import SplitGraphDecoder
            decoder = SplitGraphDecoder(model)
        else:
            decoder = StaticDecoder(model)
        if graph:
            decoder.capture(ids.to(model.device))
        decoders[mode] = decoder
        for _ in range(warmup):
            warmups[mode].append(decoder.request(ids)["wall_ms"])
        print(f"Graph={graph} {mode} warmup complete", flush=True)

    for repeat in range(repeats):
        # Rotate mode order to mitigate drift.
        offset = repeat % len(MODES)
        order_modes = MODES[offset:] + MODES[:offset]
        for order, mode in enumerate(order_modes, start=1):
            activate(mode)
            sample = decoders[mode].request(ids)
            assert sample["graph_replays"] == (255 if graph else 0)
            sample.update(pair=repeat + 1, order=order)
            samples[mode].append(sample)
            print(f"Graph={graph} repeat {repeat + 1} {mode}: "
                  f"{sample['wall_ms']:.2f} ms", flush=True)

    numerical = {}
    for mode in MODES:
        activate(mode)
        checked = decoders[mode].request(ids, diagnostic=True)
        finite = checked["finite"]
        assert len(finite) == OUTPUT_TOKENS
        numerical[mode] = {
            "finite_steps": sum(finite), "total_steps": len(finite),
            "first_nonfinite_step": next(
                (i + 1 for i, value in enumerate(finite) if not value), None
            ),
            "diagnostic_ids": checked["generated_ids"],
        }
    activate("original")
    p50 = {mode: median(s["wall_ms"] for s in rows) for mode, rows in samples.items()}
    return {
        "model": "Llama-3-8B", "precision": "W8A8",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "batch": 1, "input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS,
        "cuda_graph": graph, "attention": "eager", "cache": "StaticCache, capacity 768",
        "prefill": "eager",
        "decode": "66 CUDA Graph segments with 65 eager Norm boundaries" if graph else "eager",
        "eager_norm": graph,
        "rmsnorm_modules": list(originals), "quantized_linears": 224,
        "activation_groups": len(groups),
        "quantization": "vLLM CUTLASS INT8, per-channel weight and per-token activation",
        "quant_bypass": "Frozen real INT8 codes and scales from first no-Norm prefill/decode",
        "prompt_ids": ids.tolist()[0], "warmup_ms": warmups, "samples": samples,
        "numerical_diagnostics": numerical, "p50_ms": p50,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("graph", "eager", "both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    baseline = json.loads(args.prompt_ids.read_text())
    ids = torch.tensor([baseline["prompt_ids"]], dtype=torch.long)
    assert ids.shape == (1, INPUT_TOKENS)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    originals = {name: module for name, module in model.named_modules()
                 if isinstance(module, LlamaRMSNorm)}
    assert len(originals) == 65
    groups = install_w8a8(model)
    # Capture one prefill and decode input per shared group, outside timing.
    set_norm_mode(model, originals, True)
    calibration = StaticDecoder(model)
    for group in groups:
        group.record = True
    calibration.prepare(ids.to(model.device))
    calibration.decode_step()
    torch.cuda.synchronize()
    for group in groups:
        group.record = False
        group.input = None
        group.encoded = None
        assert set(group.frozen) == {1, INPUT_TOKENS}
    del calibration
    set_norm_mode(model, originals, False)
    print("W8A8 weights and quant bypass inputs prepared", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    choices = (True, False) if args.mode == "both" else (args.mode == "graph",)
    for graph in choices:
        result = measure(model, ids, originals, groups, graph, args.warmup, args.repeats)
        path = args.output / ("results_w8a8_graph_on.json" if graph else "results_w8a8_graph_off.json")
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Graph={graph} P50 {result['p50_ms']}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
