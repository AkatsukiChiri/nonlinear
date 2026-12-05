"""Compare fixed-history OPT logits and PPL for FP16 and six quantized paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from benchmark.fused_layernorm_linear.quality_experiment.opt_reference import (
    Mode,
    QuantizedOPTDecode,
)

MODES: tuple[Mode, ...] = ("norm_quant", "fake", "kernel")


@dataclass
class Comparison:
    rows: int = 0
    elements: int = 0
    matches: int = 0
    max_abs: float = 0
    abs_sum: float = 0
    square_sum: float = 0

    def add(self, ref: torch.Tensor, test: torch.Tensor) -> None:
        delta = ref.float() - test.float()
        absolute = delta.abs()
        self.rows += ref.numel() // ref.size(-1)
        self.elements += delta.numel()
        self.matches += (ref.argmax(-1) == test.argmax(-1)).count_nonzero().item()
        self.max_abs = max(self.max_abs, absolute.amax().item())
        self.abs_sum += absolute.sum(dtype=torch.float64).item()
        self.square_sum += delta.square().sum(dtype=torch.float64).item()

    def summary(self) -> dict[str, float | int]:
        return {
            "rows": self.rows, "top1_matches": self.matches,
            "top1_agreement": self.matches / self.rows,
            "mae": self.abs_sum / self.elements,
            "rmse": math.sqrt(self.square_sum / self.elements),
            "max_abs": self.max_abs,
        }


def prefill(model: torch.nn.Module, prompt: torch.Tensor) -> DynamicCache:
    cache = DynamicCache()
    model.model.decoder(input_ids=prompt, past_key_values=cache, use_cache=True)
    if cache.get_seq_length() != prompt.size(1):
        raise RuntimeError("Prefill failed to populate the complete KV cache")
    return cache


def decode(
    model: torch.nn.Module, cache: DynamicCache, continuation: torch.Tensor,
    adapter: QuantizedOPTDecode | None = None, audit_steps: int = 0,
) -> torch.Tensor:
    start = cache.get_seq_length()
    initial_calls = adapter.kernel_projections if adapter is not None else 0
    logits = []
    for step in range(continuation.size(1) - 1):
        if adapter is not None:
            adapter.capturing = step < audit_steps
            adapter.audit_step = step + 1
        output = model(
            input_ids=continuation[:, step:step + 1], past_key_values=cache, use_cache=True,
        )
        logits.append(output.logits[:, 0])
    if cache.get_seq_length() != start + len(logits):
        raise RuntimeError("The KV cache must grow by one true token per step")
    if adapter is not None:
        adapter.capturing = False
        expected = len(logits) * len(adapter.layers) * 2 if adapter.mode == "kernel" else 0
        if adapter.kernel_projections - initial_calls != expected:
            raise RuntimeError("Unexpected number of CUDA fused projections")
    result = torch.stack(logits, dim=1)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("Encountered nonfinite decode logits")
    return result


def nll(logits: torch.Tensor, targets: torch.Tensor) -> list[list[float]]:
    losses = F.cross_entropy(
        logits.flatten(0, 1).float(), targets.flatten(), reduction="none",
    )
    return losses.view_as(targets).tolist()


def score(losses: list[list[float]]) -> dict[str, Any]:
    tokens = sum(map(len, losses))
    mean = math.fsum(math.fsum(window) for window in losses) / tokens
    return {"tokens": tokens, "nll": mean, "ppl": math.exp(mean), "nll_by_window": losses}


@torch.inference_mode()
def evaluate(
    args: argparse.Namespace, windows: list[torch.Tensor],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    model = AutoModelForCausalLM.from_pretrained(
        args.fp16, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
    ).cuda().eval()
    if model.config.model_type != "opt" or not model.config.do_layer_norm_before:
        raise ValueError("Expected a pre-LayerNorm OPT model")
    fp16_logits, fp16_losses = [], []
    for window in windows:
        prompt, continuation = window[:, :args.prompt_length], window[:, args.prompt_length:]
        logits = decode(model, prefill(model, prompt), continuation)
        fp16_losses.extend(nll(logits, continuation[:, 1:]))
        fp16_logits.append(logits.cpu())
    scores = {"fp16": score(fp16_losses)}
    print(f"FP16 PPL {scores['fp16']['ppl']:.6f}", flush=True)

    comparisons, audits = {}, {}
    for bits, checkpoint in ((4, args.w4a4), (8, args.w8a8)):
        adapter = QuantizedOPTDecode(model, checkpoint, bits, args.batch)
        pairs = {("fp16", mode): Comparison() for mode in MODES}
        pairs["norm_quant", "fake"] = Comparison()
        pairs["norm_quant", "kernel"] = Comparison()
        pairs["fake", "kernel"] = Comparison()
        losses: dict[Mode, list[list[float]]] = {mode: [] for mode in MODES}
        adapter.install()
        try:
            for index, (window, baseline) in enumerate(zip(windows, fp16_logits, strict=True)):
                prompt = window[:, :args.prompt_length]
                continuation = window[:, args.prompt_length:]
                adapter.mode = "norm_quant"
                common_cache = prefill(model, prompt).to_legacy_cache()
                outputs = {"fp16": baseline.cuda()}
                for mode in MODES:
                    adapter.mode = mode
                    # DynamicCache appends out of place, preserving the shared prefill tensors.
                    cache = DynamicCache.from_legacy_cache(common_cache)
                    audit_steps = args.audit_steps if index == 0 and mode == "kernel" else 0
                    logits = decode(model, cache, continuation, adapter, audit_steps)
                    outputs[mode] = logits
                    losses[mode].extend(nll(logits, continuation[:, 1:]))
                for (ref, test), metric in pairs.items():
                    metric.add(outputs[ref], outputs[test])
                print(f"W{bits}A{bits} group {index + 1}/{len(windows)}", flush=True)
        finally:
            adapter.restore()
        prefix = f"w{bits}a{bits}"
        for mode in MODES:
            scores[f"{prefix}_{mode}"] = score(losses[mode])
            print(f"{prefix} {mode} PPL {scores[f'{prefix}_{mode}']['ppl']:.6f}", flush=True)
        comparisons[prefix] = {f"{test}_vs_{ref}": metric.summary()
                               for (ref, test), metric in pairs.items()}
        if len(adapter.audit) != args.audit_steps * 2 * len(adapter.layers):
            raise RuntimeError("The same-input audit must cover both projections in all layers")
        audits[prefix] = adapter.audit
        # Drop the bound forwards and CUDA weights before preparing the next precision.
        adapter.wrapped.clear()
        del adapter
        torch.cuda.empty_cache()
    return scores, comparisons, audits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fp16", "w4a4", "w8a8", "corpus-text", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--audit-steps", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists() or args.tokens < 2 or args.prompt_length < 2 or args.groups < 1:
        parser.error("Require a new output file, positive groups and lengths of at least two")
    if not 1 <= args.audit_steps < args.tokens:
        parser.error("Audit steps must be in [1, tokens - 1]")
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.fp16, local_files_only=True)
    corpus = args.corpus_text.read_bytes()
    ids = tokenizer.encode(corpus.decode(), add_special_tokens=False)
    width, count = args.prompt_length + args.tokens, args.groups * args.batch
    if len(ids) < width * count:
        parser.error("Corpus too short for the requested nonoverlapping windows")
    offsets = [i * (len(ids) - width) // max(1, count - 1) for i in range(count)]
    windows = torch.tensor([ids[i:i + width] for i in offsets], device="cuda").split(args.batch)
    scores, comparisons, audits = evaluate(args, list(windows))
    with args.output.open("x") as output:
        json.dump({
            "model": str(args.fp16), "w4a4": str(args.w4a4), "w8a8": str(args.w8a8),
            "device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "cuda_graph": False, "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "corpus_tokens": len(ids), "window_offsets": offsets, "batch": args.batch,
            "prompt_length": args.prompt_length, "continuation_tokens": args.tokens,
            "audit_steps": args.audit_steps,
            "scores": scores, "comparisons": comparisons, "same_input_audit": audits,
        }, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
