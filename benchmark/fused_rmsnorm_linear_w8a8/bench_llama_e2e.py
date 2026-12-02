"""Measure full cached Llama W8A8 generation without CUDA Graph."""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from models.fused_rmsnorm_linear_w8a8.llama_decode import VllmW8A8Decode, load_torch_llama


def run_vllm(
    engine: Any, prompts: list[list[int]], tokens: int,
    *, logits_processors: list[Any] | None = None,
) -> dict[str, Any]:
    from vllm import SamplingParams

    torch.cuda.synchronize()
    start = time.perf_counter()
    params = SamplingParams(
        temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False,
    )
    for i, prompt in enumerate(prompts):
        request_params = params if logits_processors is None else SamplingParams(
            temperature=0, max_tokens=tokens, ignore_eos=True, detokenize=False,
            logits_processors=[logits_processors[i]],
        )
        engine.add_request(str(i), {"prompt_token_ids": prompt}, request_params)
    steps = []
    outputs = {}
    while engine.has_unfinished_requests():
        step_start = time.perf_counter()
        results = engine.step()
        torch.cuda.synchronize()
        steps.append((time.perf_counter() - step_start) * 1e3)
        for result in results:
            if result.finished:
                outputs[int(result.request_id)] = list(result.outputs[0].token_ids)
    elapsed = (time.perf_counter() - start) * 1e3
    ordered = [outputs[i] for i in range(len(prompts))]
    if len(steps) != tokens or any(len(ids) != tokens for ids in ordered):
        raise RuntimeError("Expected one prefill step and the requested fixed-BS decode steps")
    return {"steps_ms": steps, "request_ms": elapsed, "token_ids": ordered}


def run_torch(
    model: torch.nn.Module, prompts: list[list[int]], tokens: int,
) -> dict[str, Any]:
    # The first model forward consumes [Batch, PromptLen]. Later steps consume
    # [Batch, 1] and retain the HF KV cache.
    torch.cuda.synchronize()
    start = time.perf_counter()
    input_ids = torch.tensor(prompts, device="cuda", dtype=torch.long)
    cache = None
    outputs = []
    steps = []
    for _ in range(tokens):
        step_start = time.perf_counter()
        result = model(input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        input_ids = result.logits.argmax(dim=-1)
        cache = result.past_key_values
        outputs.append(input_ids)
        torch.cuda.synchronize()
        steps.append((time.perf_counter() - step_start) * 1e3)
    elapsed = (time.perf_counter() - start) * 1e3
    return {
        "steps_ms": steps, "request_ms": elapsed,
        "token_ids": torch.cat(outputs, dim=1).tolist(),
    }


def summarize(rows: list[dict[str, Any]], batch: int) -> dict[str, Any]:
    decode = list(itertools.chain.from_iterable(row["steps_ms"][1:] for row in rows))
    return {
        "prefill_p50_ms": statistics.median(row["steps_ms"][0] for row in rows),
        "decode_p50_ms": statistics.median(decode),
        "request_p50_ms": statistics.median(row["request_ms"] for row in rows),
        "decode_tokens_per_second": 1e3 * batch * len(decode) / sum(decode),
        "samples": rows,
    }


def measure_vllm(
    args: argparse.Namespace, prompts: list[list[int]],
) -> tuple[dict[int, Any], dict[str, int]]:
    os.environ["VLLM_USE_V1"] = "0"
    from vllm import LLM

    llm = LLM(
        model=str(args.model), dtype="float16", tensor_parallel_size=1,
        enforce_eager=True, disable_async_output_proc=True, enable_prefix_caching=False,
        enable_chunked_prefill=False, skip_tokenizer_init=True,
        max_model_len=args.prompt_length + args.tokens + 16,
        max_num_seqs=max(args.batches), gpu_memory_utilization=0.65,
        num_gpu_blocks_override=128, generation_config="vllm",
    )
    engine = llm.llm_engine
    model = engine.model_executor.driver_worker.model_runner.model
    adapter = VllmW8A8Decode(model, args.model, max(args.batches))
    out = {}
    modes = ("vllm", "external_add", "fused")
    orders = list(itertools.permutations(modes))
    for batch in args.batches:
        def run(mode: str) -> dict[str, Any]:
            enabled = mode != "vllm"
            adapter.set_enabled(enabled, batch, fuse_residual=mode == "fused")
            before = adapter.decode_calls
            result = run_vllm(engine, prompts[:batch], args.tokens)
            if adapter.decode_calls - before != (args.tokens - 1 if enabled else 0):
                raise RuntimeError("Unexpected number of fused model steps")
            return result

        print(f"Measuring vLLM and fused decode at BS={batch}", flush=True)
        for mode in modes:
            run(mode)
        by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
        for i in range(args.repeats):
            for mode in orders[i % len(orders)]:
                by_mode[mode].append(run(mode))
            if by_mode["external_add"][-1]["token_ids"] != by_mode["fused"][-1]["token_ids"]:
                raise RuntimeError("Fused and external residual add generated different tokens")
        out[batch] = {
            **{mode: summarize(rows, batch) for mode, rows in by_mode.items()},
            "greedy_exact_matches": sum(a == b for a, b in zip(
                by_mode["vllm"][0]["token_ids"], by_mode["fused"][0]["token_ids"],
            )),
        }
    adapter.set_enabled(False, 0)
    return out, {
        "compact_qkv": sum(qkv.compact for qkv, _ in adapter.projections),
        "compact_gate_up": sum(gate.compact for _, gate in adapter.projections),
        "packed_projection_bytes": sum(
            qkv.bytes() + gate.bytes() for qkv, gate in adapter.projections
        ),
        "fused_decode_calls": adapter.decode_calls,
        "decoder_layers": len(adapter.layers),
    }


def measure_torch(args: argparse.Namespace, prompts: list[list[int]]) -> dict[int, Any]:
    model = load_torch_llama(args.model, torch.device("cuda"))
    out = {}
    for batch in args.batches:
        print(f"Measuring PyTorch decode at BS={batch}", flush=True)
        run_torch(model, prompts[:batch], args.tokens)
        rows = [run_torch(model, prompts[:batch], args.tokens) for _ in range(args.repeats)]
        out[batch] = {"pytorch": summarize(rows, batch)}
    return out


@torch.inference_mode()
def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("vllm", "pytorch"), required=True)
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.tokens < 2 or min(args.prompt_length, args.repeats) < 1 or args.output.exists():
        parser.error("Require unused output, at least two output tokens and positive lengths")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = tokenizer.encode(args.corpus_text.read_text(encoding="utf-8"), add_special_tokens=False)
    prompts = [
        corpus[i * args.prompt_length:(i + 1) * args.prompt_length] for i in range(max(args.batches))
    ]
    if len(prompts[-1]) != args.prompt_length:
        parser.error("Corpus is too short")
    if args.backend == "vllm":
        results, fusion = measure_vllm(args, prompts)
    else:
        results, fusion = measure_torch(args, prompts), None
    with args.output.open("x") as report:
        json.dump({
            "model": str(args.model), "device": torch.cuda.get_device_name(),
            "prompt_length": args.prompt_length, "output_tokens": args.tokens,
            "repeats": args.repeats, "cuda_graph": False, "torch": torch.__version__,
            "prompts": prompts, "fusion": fusion, "results": results,
        }, report, indent=2)


if __name__ == "__main__":
    main()
