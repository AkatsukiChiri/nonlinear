"""Inspect eager Norm submission time and CPU/GPU overlap in matched decode paths."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.norm_ablation.graph_run import StaticDecoder
from benchmark.inference_breakdown.norm_ablation.split_graph import SplitGraphDecoder
from benchmark.inference_breakdown.norm_ablation.w8a8_run import install_w8a8


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-ids", type=Path, required=True)
    parser.add_argument("--precision", choices=("FP16", "W8A8"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ids = torch.tensor([json.loads(args.prompt_ids.read_text())["prompt_ids"]])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    if args.precision == "W8A8":
        install_w8a8(model)
    norms = [module for module in model.modules() if isinstance(module, LlamaRMSNorm)]
    assert len(norms) == 65
    decoders = {"off": StaticDecoder(model), "on": SplitGraphDecoder(model)}
    decoders["on"].capture(ids.to("cuda"))
    for decoder in decoders.values():
        decoder.request(ids)
    timestamps: list[int] = []
    trace = False

    def instrument(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        @wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> torch.Tensor:
            assert not torch.cuda.is_current_stream_capturing()
            if trace:
                torch.cuda.nvtx.range_push("Norm")
            start = perf_counter_ns()
            result = fn(*args, **kwargs)
            timestamps.append(perf_counter_ns() - start)
            if trace:
                torch.cuda.nvtx.range_pop()
            return result
        return wrapped

    for norm in norms:
        norm.forward = instrument(norm.forward)

    result = {}
    for mode, decoder in decoders.items():
        timestamps.clear()
        request = decoder.request(ids)
        assert len(timestamps) == 65 * 256
        result[mode] = {
            "wall_ms": request["wall_ms"],
            "norm_cpu_submission_ms": sum(timestamps) / 1e6,
            "norm_prefill_submission_ms": sum(timestamps[:65]) / 1e6,
            "norm_decode_submission_ms": sum(timestamps[65:]) / 1e6,
            "norm_calls": len(timestamps),
        }
        print(mode, result[mode], flush=True)
        decoder.prepare(ids.to("cuda"))
    torch.cuda.synchronize()
    trace = True
    torch.cuda.cudart().cudaProfilerStart()
    for mode, decoder in decoders.items():
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"Decode-{mode}")
        for _ in range(8):
            decoder.decode_step()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
