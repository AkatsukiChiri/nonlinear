"""Measure greedy generation with named NVTX regions on unfused eager paths."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial, wraps
from pathlib import Path
from time import perf_counter_ns
from typing import Any, ContextManager

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.normalization import decomposed_layer_norm
from benchmark.inference_breakdown.packed import (
    PackedW4A4Linear,
    SharedActivation,
    load_backend,
)


def section(name: str, tracing: bool) -> ContextManager[None]:
    return torch.cuda.nvtx.range(name) if tracing else nullcontext()


def marked(
    fn: Callable[..., torch.Tensor], name: str,
) -> Callable[..., torch.Tensor]:
    @wraps(fn)
    def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        with torch.cuda.nvtx.range(name):
            return fn(*args, **kwargs)

    return forward


def int4_codes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize along the last axis. Store signed four-bit values in int8."""
    values = x.float()
    scale = (values.abs().amax(dim=-1, keepdim=True) * (2 / 15)).clamp(
        min=1e-4, max=1e4,
    )
    return (values / scale).round().clamp(-8, 7).to(torch.int8), scale


class W4A4Linear(nn.Module):
    """Eager reference using stock int8 GEMM for signed int4 operands."""

    def __init__(self, original: nn.Linear) -> None:
        super().__init__()
        codes, scale = int4_codes(original.weight)
        self.register_buffer("weight_codes", codes.T.contiguous())
        self.register_buffer("weight_scale", scale.flatten())
        self.register_buffer("bias", original.bias)
        self.tracing = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [Batch, SeqLen, HiddenDim] -> [Batch * SeqLen, HiddenDim].
        flat = x.flatten(0, -2)
        rows = flat.size(0)
        with section("Quant/dequant", self.tracing):
            codes, scale = int4_codes(flat)
        with section("Linear", self.tracing):
            # CUDA _int_mm requires more than 16 rows and eight-row alignment.
            padded_rows = max(24, ((rows + 7) // 8) * 8)
            if padded_rows > rows:
                codes = F.pad(codes, (0, 0, 0, padded_rows - rows))
            dots = torch._int_mm(codes, self.weight_codes)
        with section("Quant/dequant", self.tracing):
            result = (dots[:rows].float() * scale * self.weight_scale).to(x.dtype)
        with section("Linear", self.tracing):
            if self.bias is not None:
                result = result + self.bias
            return result.reshape(*x.shape[:-1], -1)


@torch.inference_mode()
def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--precision", choices=("FP16", "W4A4"), required=True)
    parser.add_argument("--quarot-source", type=Path)
    parser.add_argument("--reuse-packed-activation", action="store_true")
    parser.add_argument("--decompose-opt-layer-norm", action="store_true")
    parser.add_argument(
        "--quarot-build", type=Path, default=Path("/tmp/nonl-quarot-breakdown-build"),
    )
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", type=Path)
    prompt.add_argument("--prompt-ids", type=Path, help="Use token IDs from results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--traced-samples", type=int, default=8)
    args = parser.parse_args()
    if args.reuse_packed_activation and args.quarot_source is None:
        parser.error("--reuse-packed-activation requires --quarot-source")

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    norm_implementation = "Hugging Face native"
    if args.decompose_opt_layer_norm and model.config.model_type == "opt":
        norms = [module for module in model.modules()
                 if isinstance(module, nn.LayerNorm)]
        if len(norms) != 2 * model.config.num_hidden_layers + 1:
            raise RuntimeError("Unexpected OPT LayerNorm module count")
        for norm in norms:
            norm.forward = partial(decomposed_layer_norm, norm=norm)
        norm_implementation = "decomposed FP32 LayerNorm"
    if args.prompt_ids:
        previous = json.loads(args.prompt_ids.read_text())
        token_ids = next(
            record["prompt_ids"] for record in previous
            if record["model"] == args.model.name
        )
        ids = torch.tensor([token_ids], dtype=torch.long)
    else:
        ids = tokenizer(
            args.prompt.read_text(), truncation=True, max_length=args.prompt_tokens,
            return_tensors="pt",
        ).input_ids
    if ids.shape != (1, args.prompt_tokens):
        raise ValueError(f"Expected exactly {args.prompt_tokens} prompt tokens")
    attention_mask = torch.ones_like(ids)
    layers = (
        model.model.layers if model.config.model_type == "llama"
        else model.model.decoder.layers
    )
    quantized = []
    backend_digest = None
    backend = None
    if args.precision == "W4A4":
        if args.quarot_source:
            backend, backend_digest = load_backend(args.quarot_source, args.quarot_build)
        for layer in layers:
            shared_inputs: dict[str, tuple[SharedActivation, bool]] = {}
            if backend is not None and args.reuse_packed_activation:
                groups = [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")]
                if model.config.model_type == "llama":
                    groups.append(("mlp.gate_proj", "mlp.up_proj"))
                for names in groups:
                    shared = SharedActivation()
                    shared_inputs.update(
                        (name, (shared, name != names[-1])) for name in names
                    )
            for name, module in list(layer.named_modules()):
                if isinstance(module, nn.Linear):
                    replacement = (
                        PackedW4A4Linear(
                            module, backend, section, *shared_inputs.get(name, (None, False)),
                        )
                        if backend is not None else W4A4Linear(module)
                    )
                    layer.set_submodule(name, replacement)
                    quantized.append(replacement)
        expected = (7 if model.config.model_type == "llama" else 6) * len(layers)
        if len(quantized) != expected:
            raise RuntimeError(f"Expected {expected} quantized decoder projections")
    print(f"{args.model.name} {args.precision} ready", flush=True)

    def request(tracing: bool) -> tuple[float, list[int]]:
        torch.cuda.synchronize()
        start = perf_counter_ns()
        with section("request", tracing):
            generated = model.generate(
                input_ids=ids.to("cuda"), attention_mask=attention_mask.to("cuda"),
                do_sample=False, use_cache=True, min_new_tokens=args.new_tokens,
                max_new_tokens=args.new_tokens, pad_token_id=tokenizer.eos_token_id,
            )
            tokens = generated[:, ids.size(1):].cpu().tolist()[0]
        return (perf_counter_ns() - start) / 1e6, tokens

    with torch.inference_mode():
        for _ in range(args.warmup):
            request(False)
        samples = [request(False) for _ in range(args.samples)]
        print(f"Untraced p50 {statistics.median(x[0] for x in samples):.2f} ms", flush=True)
        for module in model.modules():
            if isinstance(module, (LlamaRMSNorm, nn.LayerNorm)):
                module.forward = marked(module.forward, "Norm")
            elif isinstance(module, nn.Linear):
                module.forward = marked(module.forward, "Linear")
            elif isinstance(module, (W4A4Linear, PackedW4A4Linear)):
                module.tracing = True
        F.softmax = marked(F.softmax, "Softmax")
        torch.cuda.cudart().cudaProfilerStart()
        traced = [request(True) for _ in range(args.traced_samples)]
        torch.cuda.cudart().cudaProfilerStop()

    tokens = samples[0][1]
    if len(tokens) != args.new_tokens or any(
        output != tokens for _, output in samples + traced
    ):
        raise RuntimeError("Generation length or greedy outputs changed between samples")
    report = {
        "model": args.model.name,
        "family": model.config.model_type,
        "precision": args.precision,
        "norm_implementation": norm_implementation,
        "linear_backend": (
            "QuaRot packed INT4" if backend is not None
            else "PyTorch INT8 reference" if quantized else "PyTorch FP16"
        ),
        "quarot_source_sha256": backend_digest,
        "reused_packed_activation": args.reuse_packed_activation and backend is not None,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch": 1,
        "prompt_ids": ids.tolist()[0],
        "generated_ids": tokens,
        "prompt_tokens": args.prompt_tokens,
        "generated_tokens": args.new_tokens,
        "quantized_decoder_linears": len(quantized),
        "untraced_ms": [duration for duration, _ in samples],
        "traced_ms": [duration for duration, _ in traced],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
