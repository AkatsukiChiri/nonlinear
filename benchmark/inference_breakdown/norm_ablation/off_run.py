"""Graph-Off ablation for Llama and OPT at FP16, W8A8 and W4A4."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.normalization import decomposed_layer_norm
from benchmark.inference_breakdown.norm_ablation.graph_run import (
    INPUT_TOKENS, OUTPUT_TOKENS, StaticDecoder,
)
from benchmark.inference_breakdown.norm_ablation.run import set_norm_mode
from benchmark.inference_breakdown.norm_ablation.w8a8_run import (
    ActivationGroup, W8A8Linear,
)
from benchmark.inference_breakdown.packed import GROUP_SIZE, load_backend


class OPTDecoder(StaticDecoder):
    """Use explicit positions and a static mask for the OPT KV cache."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        self.mask = torch.ones(
            (1, INPUT_TOKENS + OUTPUT_TOKENS), device=model.device, dtype=torch.long,
        )

    def logits(self, token: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        output = self.model.model.decoder(
            input_ids=token, position_ids=positions.unsqueeze(0),
            attention_mask=self.mask, cache_position=positions,
            past_key_values=self.cache, use_cache=True,
        )
        return self.model.lm_head(output.last_hidden_state[:, -1:, :])

    def prepare(self, ids: torch.Tensor) -> torch.Tensor:
        self.cache.reset()
        self.position.fill_(INPUT_TOKENS)
        logits = self.logits(ids, self.positions)
        self.token.copy_(self.select(logits))
        self.generated[:, :1].copy_(self.token)
        return logits

    def decode_step(self) -> torch.Tensor:
        logits = self.logits(self.token, self.position)
        self.token.copy_(self.select(logits))
        self.generated.index_copy_(1, self.position - INPUT_TOKENS + 1, self.token)
        self.position.add_(1)
        return logits


class W4A4Linear(nn.Module):
    """Packed INT4 with the same frozen-activation bypass as W8A8."""

    def __init__(self, original: nn.Linear, backend: Any, group: ActivationGroup,
                 retain: bool) -> None:
        super().__init__()
        self.backend = backend
        self.group = group
        self.retain = retain
        codes, scales = backend.sym_quant_groupwise(
            original.weight.contiguous(), GROUP_SIZE, 1.0,
        )
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", original.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        group = self.group
        rows = x.numel() // x.shape[-1]
        if group.bypass:
            encoded = group.frozen[rows]
        else:
            encoded = group.encoded if group.input is x else None
            if encoded is None:
                encoded = self.backend.sym_quant_groupwise(
                    x.flatten(0, -2).contiguous(), GROUP_SIZE, 1.0,
                )
            if group.record and rows not in group.frozen:
                group.frozen[rows] = encoded
            group.input = x if self.retain else None
            group.encoded = encoded if self.retain else None
        result = self.backend.matmul_groupwise(
            encoded[0], self.codes, encoded[1], self.scales, GROUP_SIZE,
        )
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*x.shape[:-1], -1)


def install(model: nn.Module, precision: str, backend: Any) -> list[ActivationGroup]:
    groups = []
    count = 0
    llama = model.config.model_type == "llama"
    layers = model.model.layers if llama else model.model.decoder.layers
    for layer in layers:
        shared = {}
        names = [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")]
        if llama:
            names.append(("mlp.gate_proj", "mlp.up_proj"))
        for projections in names:
            group = ActivationGroup()
            groups.append(group)
            shared.update((name, (group, name != projections[-1])) for name in projections)
        for name, module in list(layer.named_modules()):
            if isinstance(module, nn.Linear):
                if name in shared:
                    group, retain = shared[name]
                else:
                    group, retain = ActivationGroup(), False
                    groups.append(group)
                replacement = (W8A8Linear(module, group, retain) if precision == "W8A8"
                               else W4A4Linear(module, backend, group, retain))
                layer.set_submodule(name, replacement)
                count += 1
    assert count == (224 if llama else 192) and len(groups) == 128
    return groups


def measure(model: nn.Module, ids: torch.Tensor, precision: str, backend: Any,
            warmup: int, repeats: int) -> dict[str, Any]:
    llama = model.config.model_type == "llama"
    originals = {name: module for name, module in model.named_modules()
                 if isinstance(module, (LlamaRMSNorm, nn.LayerNorm))}
    assert len(originals) == 65
    if not llama:
        for norm in originals.values():
            norm.forward = partial(decomposed_layer_norm, norm=norm)
    decoder_type = StaticDecoder if llama else OPTDecoder
    groups = install(model, precision, backend) if precision != "FP16" else []
    modes = ("original", "bypassed") if precision == "FP16" else (
        "original", "no_norm", "no_norm_quant",
    )

    def activate(mode: str) -> None:
        set_norm_mode(model, originals, mode != "original")
        for group in groups:
            group.bypass = mode == "no_norm_quant"
            group.input = None
            group.encoded = None

    if groups:
        activate("no_norm")
        calibration = decoder_type(model)
        for group in groups:
            group.record = True
        calibration.prepare(ids.to(model.device))
        calibration.decode_step()
        torch.cuda.synchronize()
        for group in groups:
            group.record = False
            assert set(group.frozen) == {1, INPUT_TOKENS}
        del calibration
    decoder = decoder_type(model)
    samples = {mode: [] for mode in modes}
    warmups = {mode: [] for mode in modes}
    for mode in modes:
        activate(mode)
        for _ in range(warmup):
            warmups[mode].append(decoder.request(ids)["wall_ms"])
        print(f"{precision} {mode} warmup complete", flush=True)
    for repeat in range(repeats):
        order_modes = modes[repeat % len(modes):] + modes[:repeat % len(modes)]
        for order, mode in enumerate(order_modes, 1):
            activate(mode)
            sample = decoder.request(ids)
            assert sample["graph_replays"] == 0
            sample.update(pair=repeat + 1, order=order)
            samples[mode].append(sample)
            print(f"{precision} repeat {repeat+1} {mode}: {sample['wall_ms']:.2f} ms", flush=True)
    numerical = {}
    for mode in modes:
        activate(mode)
        checked = decoder.request(ids, diagnostic=True)
        finite = checked["finite"]
        assert len(finite) == OUTPUT_TOKENS
        numerical[mode] = {
            "finite_steps": sum(finite), "total_steps": len(finite),
            "first_nonfinite_step": next((i+1 for i, v in enumerate(finite) if not v), None),
            "diagnostic_ids": checked["generated_ids"],
        }
    activate("original")
    p50 = {mode: median(s["wall_ms"] for s in rows) for mode, rows in samples.items()}
    result = {
        "model": "Llama-3-8B" if llama else "OPT-6.7B", "precision": precision,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "batch": 1, "input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS,
        "cuda_graph": False, "attention": "eager", "cache": "StaticCache, capacity 768",
        "norm": "native eager RMSNorm" if llama else "decomposed FP32 LayerNorm",
        "rmsnorm_modules": list(originals), "prompt_ids": ids.tolist()[0],
        "warmup_ms": warmups, "samples": samples, "numerical_diagnostics": numerical,
        "p50_ms": p50,
    }
    if precision == "FP16":
        pairs = [{"pair": a["pair"], "difference_ms": a["wall_ms"]-b["wall_ms"],
                  "fraction": (a["wall_ms"]-b["wall_ms"])/a["wall_ms"]}
                 for a,b in zip(samples["original"],samples["bypassed"],strict=True)]
        result.update(pairs=pairs, paired_difference_p50_ms=median(x["difference_ms"] for x in pairs),
                      paired_fraction_p50=median(x["fraction"] for x in pairs))
    return result


@torch.inference_mode()
def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    prompt=parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", type=Path)
    prompt.add_argument("--prompt-ids", type=Path)
    parser.add_argument("--precision", choices=("FP16","W8A8","W4A4"), required=True)
    parser.add_argument("--quarot-source", type=Path, default=Path.home()/"workspace/QuaRot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.prompt_ids:
        ids=torch.tensor([json.loads(args.prompt_ids.read_text())["prompt_ids"]])
    else:
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        ids=tokenizer(args.prompt.read_text(),max_length=512,truncation=True,return_tensors="pt").input_ids
    assert ids.shape==(1,512)
    model=AutoModelForCausalLM.from_pretrained(
        args.model,local_files_only=True,torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    backend=None
    digest=None
    if args.precision=="W4A4":
        backend,digest=load_backend(args.quarot_source,Path("/tmp/nonl-quarot-breakdown-build"))
    result=measure(model,ids,args.precision,backend,args.warmup,args.repeats)
    result["quarot_source_sha256"]=digest
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["model"],args.precision,result["p50_ms"],flush=True)


if __name__=="__main__":
    main()
