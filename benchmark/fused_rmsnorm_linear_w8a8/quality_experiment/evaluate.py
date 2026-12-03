"""Compare fused, explicit QDQ, and native W8A8 on identical decode histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_llama_e2e import LogitRecorder
from benchmark.fused_rmsnorm_linear_w8a8.bench_llama_e2e import run_vllm
from layers.fused_rmsnorm_linear_w8a8 import (
    CompactW8A8Weight,
    fused_w8a8_prequantized,
    make_workspace,
    pack_w8a8_weight,
    quantize_w8a8,
)
from models.fused_rmsnorm_linear_w8a8.llama_decode import (
    FusedProjection,
    ProjectionCall,
    VllmW8A8Decode,
)

MODES = ("fused", "explicit_qdq", "native_vllm")
PAIRS = (
    ("fused", "explicit_qdq"),
    ("explicit_qdq", "native_vllm"),
    ("fused", "native_vllm"),
)


def online_codes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [Batch, HiddenDim] using the fused kernel's token scale."""
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax * (2.0 / 255.0), 1.0)
    codes = (values / scale).round().clamp(-128, 127).to(torch.int8)
    return codes, scale


def prepare_reference(projection: FusedProjection) -> ProjectionCall:
    codes = projection.reference_codes
    if codes is None:
        raise RuntimeError("The reference requires the original folded INT8 codes")

    def forward(
        x: torch.Tensor, *, residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        summed = x if residual is None else x + residual
        qx, sx = online_codes(summed)
        dequantized = qx.float() * sx
        normalized = F.rms_norm(dequantized, (dequantized.shape[-1],), eps=projection.eps)
        # A per-output-channel scale can be applied after the FP32 dot product.
        out = (F.linear(normalized, codes.float()) * projection.scales).to(x.dtype)
        return out if residual is None else (out, summed)

    return forward


def prepare_integer_control(projection: FusedProjection, batch: int) -> ProjectionCall:
    """Keep the explicit add and quantizer, then use integer MMA and scale recovery."""
    codes = projection.reference_codes
    if codes is None:
        raise RuntimeError("The control requires the original folded INT8 codes")
    weight = projection.weight
    if isinstance(weight, CompactW8A8Weight):
        weight = pack_w8a8_weight(codes)
    example = codes[:batch]
    workspace = make_workspace(example, weight, projection.splits) if projection.splits > 1 else None

    def forward(
        x: torch.Tensor, *, residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        summed = x if residual is None else x + residual
        qx, sx = online_codes(summed)
        output = fused_w8a8_prequantized(
            qx, weight, projection.scales, sx.flatten(), output_dtype=x.dtype,
            eps=projection.eps, split_k=projection.splits, workspace=workspace,
        )
        return output if residual is None else (output, summed)

    return forward


def half_ulp_distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Count representable FP16 steps between finite values, treating signed zeros as equal."""
    def ordered(x: torch.Tensor) -> torch.Tensor:
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    return (ordered(left) - ordered(right)).abs()


def audit_projection(
    projection: FusedProjection, batch: int, key: str, rows: dict[str, Any],
    fused_inputs: dict[str, torch.Tensor],
) -> tuple[ProjectionCall, ProjectionCall]:
    codes = projection.reference_codes
    if codes is None:
        raise RuntimeError("Audit requires the original folded INT8 codes")
    x = torch.empty((batch, codes.size(1)), device=codes.device, dtype=torch.float16)
    fused = projection.prepare(x)
    reference = prepare_reference(projection)

    def capture(x: torch.Tensor, *, residual: torch.Tensor | None = None) -> Any:
        result = fused(x, residual=residual)
        if key not in fused_inputs:
            summed = x if residual is None else result[1]
            fused_inputs[key] = summed.detach().clone()
        return result

    def compare_first(x: torch.Tensor, *, residual: torch.Tensor | None = None) -> Any:
        result = reference(x, residual=residual)
        if key in rows:
            return result
        expected, summed = (result, x) if residual is None else result
        debug = fused(x, residual=residual, return_integer=True)
        actual, dots, squares = debug[0], debug[-2], debug[-1]
        q, scale = online_codes(summed)
        cuda_q, cuda_scale = quantize_w8a8(summed)
        padded = F.pad(q, (0, 0, 0, 17 - batch))
        expected_dots = torch._int_mm(padded, codes.T)[:batch]
        expected_squares = q.int().square().sum(dim=-1)
        # Independent high-precision evaluation using the exact integer statistics.
        denom = (expected_squares.double()[:, None] / codes.size(1)
                 + projection.eps / scale.double().square()).sqrt()
        oracle = (expected_dots.double() / denom * projection.scales.double()).half()
        output_error = actual.float() - expected.float()
        input_error = fused_inputs[key].float() - summed.float()
        ulps = half_ulp_distance(actual, expected)
        fused_ulps = half_ulp_distance(actual, oracle)
        explicit_ulps = half_ulp_distance(expected, oracle)
        rows[key] = {
            "activation_code_mismatches": (q != cuda_q).sum().item(),
            "activation_scale_mismatches": (scale.flatten() != cuda_scale).sum().item(),
            "dot_mismatches": (dots != expected_dots).sum().item(),
            "square_sum_mismatches": (squares != expected_squares).sum().item(),
            "same_input_output_max_abs": output_error.abs().amax().item(),
            "same_input_output_rmse": output_error.square().mean().sqrt().item(),
            "same_input_output_elements": output_error.numel(),
            "same_input_output_unequal": (actual != expected).sum().item(),
            "same_input_output_max_ulp": ulps.amax().item(),
            "same_input_output_gt_one_ulp": (ulps > 1).sum().item(),
            "fused_vs_fp64_max_ulp": fused_ulps.amax().item(),
            "fused_vs_fp64_gt_one_ulp": (fused_ulps > 1).sum().item(),
            "explicit_vs_fp64_max_ulp": explicit_ulps.amax().item(),
            "explicit_vs_fp64_gt_one_ulp": (explicit_ulps > 1).sum().item(),
            "propagated_input_max_abs": input_error.abs().amax().item(),
            "propagated_input_rmse": input_error.square().mean().sqrt().item(),
        }
        return result

    return capture, compare_first


def score(
    engine: Any, prompts: list[list[int]], targets: list[list[int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    processors = [LogitRecorder(ids) for ids in targets]
    result = run_vllm(engine, prompts, len(targets[0]), logits_processors=processors)
    if result["token_ids"] != targets:
        raise RuntimeError("Teacher forcing failed to preserve the token histories")
    if any(len(recorder.logits) != len(targets[0]) for recorder in processors):
        raise RuntimeError("Incomplete logits collection")
    prefill = torch.stack([recorder.logits[0] for recorder in processors])
    logits = torch.stack([torch.stack(recorder.logits[1:]) for recorder in processors])
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Nonfinite decode logits")
    return prefill, logits


def compare(left: torch.Tensor, right: torch.Tensor) -> dict[str, float | int]:
    delta = left - right
    return {
        "elements": delta.numel(),
        "logit_rows": left.size(0) * left.size(1),
        "top1_matches": (left.argmax(dim=-1) == right.argmax(dim=-1)).sum().item(),
        "max_abs": delta.abs().amax().item(),
        "sum_abs": delta.abs().sum(dtype=torch.float64).item(),
        "sum_sq": delta.square().sum(dtype=torch.float64).item(),
    }


def summarize_pair(groups: list[dict[str, Any]], pair: str) -> dict[str, float | int]:
    samples = [g["pairs"][pair] for g in groups]
    elements = sum(row["elements"] for row in samples)
    rows = sum(row["logit_rows"] for row in samples)
    matches = sum(row["top1_matches"] for row in samples)
    return {
        "logit_rows": rows,
        "logit_elements": elements,
        "top1_matches": matches,
        "top1_agreement": matches / rows,
        "max_abs": max(row["max_abs"] for row in samples),
        "mean_abs": math.fsum(row["sum_abs"] for row in samples) / elements,
        "rmse": math.sqrt(math.fsum(row["sum_sq"] for row in samples) / elements),
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--audit", action="store_true", help="check projections at first decode")
    parser.add_argument(
        "--rounding-control", action="store_true",
        help="also run explicit quantization followed by the integer projection path",
    )
    args = parser.parse_args()
    if args.output.exists() or min(args.groups, args.prompt_length) < 1 or args.tokens < 2:
        parser.error("Require unused output, positive groups/prompt and at least two target tokens")

    os.environ["VLLM_USE_V1"] = "0"
    torch.set_float32_matmul_precision("highest")
    from transformers import AutoTokenizer
    from vllm import LLM, __version__ as vllm_version

    corpus = args.corpus_text.read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    token_ids = tokenizer.encode(corpus, add_special_tokens=False)
    window_size = args.prompt_length + args.tokens
    count = args.groups * args.batch
    if len(token_ids) < window_size * count:
        parser.error("The corpus is too short for the requested nonoverlapping windows")
    offsets = [i * (len(token_ids) - window_size) // max(1, count - 1) for i in range(count)]

    llm = LLM(
        model=str(args.model), dtype="float16", tensor_parallel_size=1, enforce_eager=True,
        disable_async_output_proc=True, enable_prefix_caching=False,
        enable_chunked_prefill=False, skip_tokenizer_init=True,
        max_model_len=window_size + 16, max_num_seqs=args.batch,
        gpu_memory_utilization=0.65, num_gpu_blocks_override=128, generation_config="vllm",
    )
    engine = llm.llm_engine
    model = engine.model_executor.driver_worker.model_runner.model
    adapter = VllmW8A8Decode(model, args.model, args.batch, keep_reference_codes=True)
    overrides: dict[str, list[tuple[ProjectionCall, ProjectionCall]]] = {
        "explicit_qdq": [(prepare_reference(qkv), prepare_reference(gate))
                         for qkv, gate in adapter.projections],
    }
    audit: dict[str, Any] = {}
    fused_inputs: dict[str, torch.Tensor] = {}
    if args.audit:
        overrides = {"fused": [], "explicit_qdq": []}
        for i, (qkv, gate) in enumerate(adapter.projections):
            fused_qkv, ref_qkv = audit_projection(qkv, args.batch, f"{i}.qkv", audit, fused_inputs)
            fused_gate, ref_gate = audit_projection(gate, args.batch, f"{i}.gate_up", audit, fused_inputs)
            overrides["fused"].append((fused_qkv, fused_gate))
            overrides["explicit_qdq"].append((ref_qkv, ref_gate))
    modes, pairs = MODES, PAIRS
    if args.rounding_control:
        overrides["explicit_int8_control"] = [
            (prepare_integer_control(qkv, args.batch), prepare_integer_control(gate, args.batch))
            for qkv, gate in adapter.projections
        ]
        modes = (*modes, "explicit_int8_control")
        pairs = (*pairs, ("fused", "explicit_int8_control"))
    groups = []
    audit_groups = []
    totals: dict[str, list[float]] = {mode: [] for mode in modes}
    for group in range(args.groups):
        if args.audit and args.rounding_control:
            audit.clear()
            fused_inputs.clear()
        group_offsets = offsets[group * args.batch:(group + 1) * args.batch]
        windows = [token_ids[i:i + window_size] for i in group_offsets]
        prompts = [window[:args.prompt_length] for window in windows]
        targets = [window[args.prompt_length:] for window in windows]
        labels = torch.tensor([row[1:] for row in targets], device="cuda")
        outputs = {}
        scores = {}
        first_logits = None
        for mode in modes:
            adapter.set_enabled(
                mode != "native_vllm", args.batch,
                projections=overrides.get(mode),
            )
            before = adapter.decode_calls
            prefill, logits = score(engine, prompts, targets)
            expected = args.tokens - 1 if mode != "native_vllm" else 0
            if adapter.decode_calls - before != expected:
                raise RuntimeError(f"Wrong number of adapted decode steps for {mode}")
            if first_logits is None:
                first_logits = prefill
            elif not torch.equal(prefill, first_logits):
                raise RuntimeError("Prefill logits differ between modes")
            nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
            scores[mode] = nll.reshape(args.batch, -1).tolist()
            totals[mode].extend(nll.tolist())
            outputs[mode] = logits
        group_report = {
            "window_offsets": group_offsets,
            "nll_by_window": scores,
            "pairs": {
                f"{left}_vs_{right}": compare(outputs[left], outputs[right])
                for left, right in pairs
            },
        }
        if args.rounding_control:
            group_report["integer_control_logits_bitwise_equal"] = torch.equal(
                outputs["fused"].view(torch.int32), outputs["explicit_int8_control"].view(torch.int32)
            )
            if args.audit:
                if len(audit) != 2 * len(adapter.layers):
                    raise RuntimeError("Did not audit every decode projection")
                audit_groups.append(audit.copy())
        groups.append(group_report)
        print(f"Scored group {group + 1}/{args.groups}", flush=True)
    adapter.set_enabled(False, 0)

    metrics = {mode: {"nll": math.fsum(scores) / len(scores)} for mode, scores in totals.items()}
    for mode in modes:
        metrics[mode]["ppl"] = math.exp(metrics[mode]["nll"])
    pair_keys = [f"{left}_vs_{right}" for left, right in pairs]
    comparisons = {pair: summarize_pair(groups, pair) for pair in pair_keys}
    for (left, right), pair in zip(pairs, pair_keys):
        comparisons[pair]["delta_nll"] = metrics[left]["nll"] - metrics[right]["nll"]
        comparisons[pair]["delta_ppl"] = metrics[left]["ppl"] - metrics[right]["ppl"]
    report = {
        "model": str(args.model), "corpus_text": str(args.corpus_text),
        "device": torch.cuda.get_device_name(),
        "corpus_sha256": hashlib.sha256(args.corpus_text.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "torch": torch.__version__, "vllm": vllm_version, "batch": args.batch,
        "prompt_length": args.prompt_length, "continuation_length": args.tokens,
        "windows": count, "corpus_tokens": len(token_ids),
        "scored_decode_tokens": count * (args.tokens - 1),
        "decoder_layers": len(adapter.layers),
        "prefill_logits_bitwise_equal": True,
        "cuda_graph": False, "reference_tf32": torch.backends.cuda.matmul.allow_tf32,
        "metrics": metrics, "comparisons": comparisons, "groups": groups,
    }
    if args.audit and args.rounding_control:
        report["same_input_projection_audit_by_group"] = audit_groups
    elif args.audit:
        if len(audit) != 2 * len(adapter.layers):
            raise RuntimeError("Did not audit every decode projection")
        report["same_input_projection_audit"] = audit
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"metrics": metrics, "comparisons": comparisons}, indent=2), flush=True)


if __name__ == "__main__":
    main()
