"""Fixed-BS eager vLLM integration check using a local Llama 3.1 AWQ checkpoint."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from models.fused_rmsnorm_linear_w4a16_marlin.llama_vllm import FixedBatchLlamaDecode


class LogitRecorder:
    """Capture logits before sampling, optionally forcing a known continuation."""

    def __init__(self, targets: list[int] | None = None) -> None:
        self.targets = targets
        self.logits: list[torch.Tensor] = []

    def __call__(self, token_ids: list[int], logits: torch.Tensor) -> torch.Tensor:
        if len(token_ids) != len(self.logits):
            raise RuntimeError("Expected one logits row for each generated token")
        self.logits.append(logits.detach().float().clone())
        if self.targets is None:
            return logits
        # Greedy sampling honors this known next token; retain raw logits for NLL.
        logits.fill_(-torch.inf)
        logits[self.targets[len(token_ids)]] = 0
        return logits


def run_requests(
    engine: Any, prompts: list[list[int]], output_length: int,
    recorders: list[LogitRecorder] | None = None,
) -> tuple[list[dict[str, Any]], list[float], float]:
    from vllm import SamplingParams

    torch.cuda.synchronize()
    start = time.perf_counter()
    for i, tokens in enumerate(prompts):
        engine.add_request(
            str(i), {"prompt_token_ids": tokens},
            SamplingParams(
                temperature=0, max_tokens=output_length, ignore_eos=True,
                logits_processors=None if recorders is None else [recorders[i]],
            ),
        )
    finished = {}
    steps = []
    while engine.has_unfinished_requests():
        step_start = time.perf_counter()
        results = engine.step()
        torch.cuda.synchronize()
        steps.append((time.perf_counter() - step_start) * 1e3)
        for result in results:
            if result.finished:
                completion = result.outputs[0]
                finished[int(result.request_id)] = {
                    "token_ids": list(completion.token_ids), "text": completion.text,
                }
    total_ms = (time.perf_counter() - start) * 1e3
    if len(steps) != output_length or len(finished) != len(prompts):
        raise RuntimeError("Expected one prefill step followed by fixed-BS decode steps")
    ordered = [finished[i] for i in range(len(prompts))]
    if any(len(result["token_ids"]) != output_length for result in ordered):
        raise RuntimeError("All requests must decode to the same output length")
    return ordered, steps, total_ms


def errors(expected: torch.Tensor, actual: torch.Tensor) -> dict[str, float | int]:
    expected, actual = expected.float(), actual.float()
    if not torch.isfinite(expected).all().item() or not torch.isfinite(actual).all().item():
        raise RuntimeError("Nonfinite reference or actual output")
    absolute = (expected - actual).abs()
    mask = expected.abs() >= 1e-3
    relative = absolute[mask] / expected.abs()[mask]
    return {
        "elements": expected.numel(),
        "max_abs": absolute.max().item(),
        "mean_abs": absolute.mean().item(),
        "rmse": absolute.square().mean().sqrt().item(),
        "max_rel_ref_ge_1e-3": relative.max().item() if relative.numel() else 0.0,
        "relative_elements": relative.numel(),
    }


def capture_greedy(
    engine: Any, adapter: FixedBatchLlamaDecode, prompts: list[list[int]], tokens: int,
) -> dict[str, Any]:
    rows: dict[tuple[int, str], dict[str, Any]] = {}

    def compare_activation(
        index: int, projection: str, x: torch.Tensor, skip: torch.Tensor | None,
        actual: torch.Tensor, residual: torch.Tensor,
    ) -> None:
        key = index, projection
        if key in rows:
            return
        decoder = adapter.decoder_layers[index]
        if projection == "qkv":
            norm = decoder.input_layernorm
            project = decoder.self_attn.qkv_proj
        else:
            norm = decoder.post_attention_layernorm
            project = decoder.mlp.gate_up_proj
        if skip is None:
            normed, expected_residual = norm(x), x
        else:
            normed, expected_residual = norm(x.clone(), skip.clone())
        expected, _ = project(normed)
        rows[key] = {
            "layer": index, "projection": projection, "has_residual": skip is not None,
            "input_rms": x.float().square().mean().sqrt().item(),
            "projection_error": errors(expected, actual),
            "residual_max_abs": (expected_residual.float() - residual.float()).abs().max().item(),
        }

    adapter.enabled = False
    baseline = [LogitRecorder() for _ in prompts]
    baseline_out, _, _ = run_requests(engine, prompts, tokens, baseline)
    adapter.enabled = True
    adapter.observer = compare_activation
    fused = [LogitRecorder() for _ in prompts]
    fused_out, _, _ = run_requests(engine, prompts, tokens, fused)
    adapter.observer = None
    if len(rows) != 2 * len(adapter.layers) or rows[(0, "qkv")]["has_residual"]:
        raise RuntimeError("Missing first-layer or projection coverage")

    # Once greedy histories differ, compare later logits with matched histories in evaluate_nll.
    paired = [
        (a, b)
        for left, right, reference, actual in zip(baseline_out, fused_out, baseline, fused)
        for i, (a, b) in enumerate(zip(reference.logits, actual.logits))
        if i > 0 and left["token_ids"][:i] == right["token_ids"][:i]
    ]
    return {
        "baseline": baseline_out, "fused": fused_out,
        "exact_matches": sum(a["token_ids"] == b["token_ids"] for a, b in zip(
            baseline_out, fused_out,
        )),
        "matched_history_decode_logit_rows": len(paired),
        "matched_history_logits": errors(*(torch.stack(values) for values in zip(*paired))),
        "real_activation_first_decode": list(rows.values()),
    }


def evaluate_nll(
    engine: Any, adapter: FixedBatchLlamaDecode, corpus: list[int],
    groups: int, prompt_length: int, tokens: int,
) -> dict[str, Any]:
    stride = prompt_length + tokens
    windows = [
        corpus[i * stride:(i + 1) * stride] for i in range(groups * adapter.batch)
    ]
    if len(windows[-1]) != stride:
        raise ValueError("Corpus is too short for the requested evaluation")
    losses = {False: [], True: []}
    error_rows = []
    matching_argmax = 0
    for group in range(groups):
        window = windows[group * adapter.batch:(group + 1) * adapter.batch]
        prompts = [sequence[:prompt_length] for sequence in window]
        targets = [sequence[prompt_length:] for sequence in window]
        measured_logits = {}
        for enabled in (False, True):
            adapter.enabled = enabled
            recorders = [LogitRecorder(continuation) for continuation in targets]
            output, _, _ = run_requests(engine, prompts, tokens, recorders)
            if any(row["token_ids"] != target for row, target in zip(output, targets)):
                raise RuntimeError("Teacher forcing diverged from corpus tokens")
            # The first output is predicted by prefill. Score only decode positions.
            logits = torch.stack([torch.stack(recorder.logits[1:]) for recorder in recorders])
            expected_ids = torch.tensor([row[1:] for row in targets], device=logits.device)
            nll = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), expected_ids.flatten(), reduction="none",
            )
            losses[enabled].extend(nll.tolist())
            measured_logits[enabled] = logits
        reference, actual = measured_logits[False], measured_logits[True]
        error_rows.append(errors(reference, actual))
        matching_argmax += (reference.argmax(-1) == actual.argmax(-1)).sum().item()
    count = len(losses[False])
    baseline, fused = (statistics.mean(losses[mode]) for mode in (False, True))
    return {
        "scored_decode_tokens": count,
        "baseline_nll": baseline, "fused_nll": fused,
        "baseline_ppl": math.exp(baseline), "fused_ppl": math.exp(fused),
        "argmax_matches": matching_argmax,
        "logit_error_per_group": error_rows,
    }


def measure(
    engine: Any, adapter: FixedBatchLlamaDecode, prompts: list[list[int]],
    tokens: int, repeats: int,
) -> dict[str, Any]:
    for enabled in (False, True):
        adapter.enabled = enabled
        run_requests(engine, prompts, tokens)
    samples: dict[str, list[dict[str, Any]]] = {"baseline": [], "fused": []}
    for repeat in range(repeats):
        for enabled in (bool(repeat % 2), not bool(repeat % 2)):
            adapter.enabled = enabled
            _, steps, total_ms = run_requests(engine, prompts, tokens)
            samples["fused" if enabled else "baseline"].append({
                "prefill_step_ms": steps[0], "decode_steps_ms": steps[1:],
                "total_request_ms": total_ms,
            })
    return {
        name: {
            "decode_p50_ms": statistics.median(
                itertools.chain.from_iterable(row["decode_steps_ms"] for row in rows)
            ),
            "request_p50_ms": statistics.median(row["total_request_ms"] for row in rows),
            "prefill_step_p50_ms": statistics.median(row["prefill_step_ms"] for row in rows),
            "samples": rows,
        }
        for name, rows in samples.items()
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.tokens < 2 or min(args.prompt_length, args.groups, args.repeats) < 1:
        parser.error("Require >=2 generated tokens and positive prompt length, groups and repeats")

    os.environ["VLLM_USE_V1"] = "0"
    from vllm import LLM

    llm = LLM(
        model=str(args.model), dtype="float16", quantization="awq_marlin",
        tensor_parallel_size=1, enforce_eager=True, disable_async_output_proc=True,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        max_model_len=args.prompt_length + args.tokens + 32,
        max_num_seqs=args.batch, gpu_memory_utilization=0.70,
        generation_config="vllm",
    )
    engine = llm.llm_engine
    model = engine.model_executor.driver_worker.model_runner.model
    adapter = FixedBatchLlamaDecode(model, args.model, args.batch)
    tokenizer = llm.get_tokenizer()
    text = args.corpus_text.read_text(encoding="utf-8")
    corpus = tokenizer.encode(text, add_special_tokens=False)
    prompts = [
        corpus[i * args.prompt_length:(i + 1) * args.prompt_length]
        for i in range(args.batch)
    ]
    print("Measuring eager model latency", flush=True)
    timing = measure(engine, adapter, prompts, args.tokens, args.repeats)
    print("Comparing greedy outputs and real activations", flush=True)
    greedy = capture_greedy(engine, adapter, prompts, args.tokens)
    print("Scoring teacher-forced WikiText decode tokens", flush=True)
    quality = evaluate_nll(engine, adapter, corpus, args.groups, args.prompt_length, args.tokens)
    if adapter.decode_calls != adapter.first_layer_without_residual or not adapter.prefill_calls:
        raise RuntimeError("Unexpected first-layer residual or prefill coverage")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({
            "config": {
                "model": args.model.name, "device": torch.cuda.get_device_name(),
                "torch": torch.__version__, "batch": args.batch, "tokens": args.tokens,
                "prompt_length": args.prompt_length, "groups": args.groups, "repeats": args.repeats,
                "eager": True, "corpus": args.corpus_text.name,
            },
            "prefill_calls": adapter.prefill_calls, "decode_calls": adapter.decode_calls,
            "first_layer_without_residual": adapter.first_layer_without_residual,
            "extra_storage": adapter.extra_storage(),
            "timing": timing, "greedy": greedy, "quality": quality,
        }, file, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
