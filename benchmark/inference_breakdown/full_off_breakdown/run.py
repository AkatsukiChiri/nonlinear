"""Measure full requests with mutually exclusive NVTX operator scopes."""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.normalization import decomposed_layer_norm
from benchmark.inference_breakdown.norm_ablation.graph_run import StaticDecoder
from benchmark.inference_breakdown.norm_ablation.off_run import OPTDecoder, W4A4Linear, install
from benchmark.inference_breakdown.norm_ablation.w8a8_run import W8A8Linear
from benchmark.inference_breakdown.packed import GROUP_SIZE, load_backend
from benchmark.inference_breakdown.run import marked


def quantized_forward(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    """Keep the original grouped activation reuse, with quant and GEMM scopes."""
    group = module.group
    assert not group.bypass and not group.record
    encoded = group.encoded if group.input is x else None
    if encoded is None:
        with torch.cuda.nvtx.range("Quant/dequant"):
            flat = x.flatten(0, -2).contiguous()
            if isinstance(module, W8A8Linear):
                codes, scales, _ = module.ops.scaled_int8_quant(flat)
                encoded = (codes, scales)
            else:
                encoded = module.backend.sym_quant_groupwise(flat, GROUP_SIZE, 1.0)
    group.input = x if module.retain else None
    group.encoded = encoded if module.retain else None
    with torch.cuda.nvtx.range("Linear"):
        if isinstance(module, W8A8Linear):
            result = module.ops.cutlass_scaled_mm(
                encoded[0], module.codes, encoded[1], module.scales, x.dtype, module.bias,
            )
        else:
            result = module.backend.matmul_groupwise(
                encoded[0], module.codes, encoded[1], module.scales, GROUP_SIZE,
            )
            if module.bias is not None:
                result = result + module.bias
        return result.reshape(*x.shape[:-1], -1)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=Path, required=True)
    parser.add_argument("--precision", choices=("FP16", "W8A8", "W4A4"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ids = torch.tensor([json.loads(args.prompt_ids.read_text())["prompt_ids"]])
    assert ids.shape == (1, 512)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    llama = model.config.model_type == "llama"
    norms = [m for m in model.modules() if isinstance(m, (LlamaRMSNorm, nn.LayerNorm))]
    assert len(norms) == 65
    if not llama:
        for norm in norms:
            norm.forward = partial(decomposed_layer_norm, norm=norm)
    digest = None
    if args.precision != "FP16":
        backend = None
        if args.precision == "W4A4":
            backend, digest = load_backend(
                Path.home() / "workspace/QuaRot",
                Path("/tmp/nonl-quarot-breakdown-build"),
            )
        install(model, args.precision, backend)
    decoder = StaticDecoder(model) if llama else OPTDecoder(model)
    for _ in range(args.warmup):
        decoder.request(ids)
    samples = [decoder.request(ids) for _ in range(args.samples)]
    print("Untraced P50", median(s["wall_ms"] for s in samples), flush=True)

    for module in model.modules():
        if isinstance(module, (LlamaRMSNorm, nn.LayerNorm)):
            module.forward = marked(module.forward, "Norm")
        elif isinstance(module, nn.Linear):
            module.forward = marked(module.forward, "Linear")
        elif isinstance(module, (W8A8Linear, W4A4Linear)):
            module.forward = partial(quantized_forward, module=module)
    F.softmax = marked(F.softmax, "Softmax")

    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    with torch.cuda.nvtx.range("request"):
        traced = decoder.request(ids)
    torch.cuda.cudart().cudaProfilerStop()
    assert traced["graph_replays"] == 0
    assert all(s["generated_ids"] == traced["generated_ids"] for s in samples)
    result = {
        "model": "Llama-3-8B" if llama else "OPT-6.7B",
        "precision": args.precision, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "batch": 1, "input_tokens": 512,
        "output_tokens": 256, "cuda_graph": False, "cache": "StaticCache, capacity 768",
        "norm": "native eager RMSNorm" if llama else "decomposed FP32 LayerNorm",
        "prompt_ids": ids.tolist()[0], "untraced_ms": [s["wall_ms"] for s in samples],
        "traced_ms": traced["wall_ms"], "generated_ids": traced["generated_ids"],
        "quarot_source_sha256": digest,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
