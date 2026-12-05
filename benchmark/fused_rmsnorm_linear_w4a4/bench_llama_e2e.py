"""Measure full Llama W4A4 or W8A8 generation without CUDA Graph."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import torch

from benchmark.fused_rmsnorm_linear_w8a8.bench_llama_e2e import run_vllm, summarize
from models.fused_rmsnorm_linear_w4a4.llama_vllm import VllmQuantizedDecode


class DecodeAdapter(Protocol):
    layers: Sequence[torch.nn.Module]
    fused_layer_calls: int

    def set_batch(self, batch: int) -> None: ...


AdapterFactory = Callable[[torch.nn.Module, Path, Literal[4, 8]], DecodeAdapter]


@torch.inference_mode()
def measure(
    args: argparse.Namespace, prompts: list[list[int]],
    adapter_factory: AdapterFactory = VllmQuantizedDecode,
) -> dict[int, Any]:
    from vllm import LLM

    llm = LLM(
        model=str(args.model), dtype="float16", tensor_parallel_size=1,
        linear_backend="humming" if args.bits == 4 else "cutlass",
        enforce_eager=True, async_scheduling=False,
        enable_prefix_caching=False, skip_tokenizer_init=True,
        max_model_len=args.prompt_length + args.tokens + 16,
        max_num_batched_tokens=args.prompt_length * max(args.batches),
        max_num_seqs=max(args.batches), kv_cache_memory_bytes=512 * 1024**2,
        generation_config="vllm",
    )
    adapters: list[DecodeAdapter] = []
    precision = f"w{args.bits}a{args.bits}"
    native_key, fused_key = f"vllm_{precision}", f"fused_{precision}"

    def install(model: torch.nn.Module) -> None:
        adapters.append(adapter_factory(model, args.model, args.bits))

    llm.apply_model(install)
    if len(adapters) != 1:
        raise RuntimeError("Run with VLLM_ENABLE_V1_MULTIPROCESSING=0 on one GPU")
    adapter = adapters[0]
    outputs = {}
    try:
        for batch in args.batches:
            def run(fused: bool) -> dict[str, Any]:
                adapter.set_batch(batch if fused else 0)
                before = adapter.fused_layer_calls
                result = run_vllm(llm.llm_engine, prompts[:batch], args.tokens)
                expected = (args.tokens - 1) * len(adapter.layers) if fused else 0
                if adapter.fused_layer_calls - before != expected:
                    raise RuntimeError("Unexpected number of fused decoder layer calls")
                return result

            run(False)
            run(True)
            native_rows, fused_rows = [], []
            for repeat in range(args.repeats):
                for fused in (bool(repeat % 2), not bool(repeat % 2)):
                    (fused_rows if fused else native_rows).append(run(fused))
            native = summarize(native_rows, batch)
            fused = summarize(fused_rows, batch)
            # Native Humming prefill can vary across requests with identical inputs.
            # Keep that evidence without rejecting fixed-length latency measurements.
            prefill_tokens = [
                {tuple(row[0] for row in sample["token_ids"]) for sample in rows}
                for rows in (native_rows, fused_rows)
            ]
            outputs[batch] = {
                native_key: native,
                fused_key: fused,
                "request_speedup": native["request_p50_ms"] / fused["request_p50_ms"],
                "decode_speedup": native["decode_p50_ms"] / fused["decode_p50_ms"],
                "unique_prefill_outputs": {
                    native_key: len(prefill_tokens[0]), fused_key: len(prefill_tokens[1]),
                },
                "greedy_exact_matches": sum(
                    a == b for a, b in zip(native_rows[0]["token_ids"], fused_rows[0]["token_ids"],
                                           strict=True)
                ),
            }
            print(
                f"BS={batch} request {outputs[batch]['request_speedup']:.3f}x "
                f"decode {outputs[batch]['decode_speedup']:.3f}x", flush=True,
            )
    finally:
        adapter.set_batch(0)
    return outputs


def main(
    adapter_factory: AdapterFactory = VllmQuantizedDecode, *, description: str | None = __doc__,
    fixed_prefix: Callable[[Path], list[int]] | None = None,
) -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--prompt-length", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bits", choices=(4, 8), type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.prompt_length < 2 or args.tokens < 2 or args.repeats < 1:
        parser.error("Require a fresh output file, lengths of at least two, and positive repeats")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    corpus = tokenizer.encode(args.corpus_text.read_text(), add_special_tokens=False)
    prompts = [
        corpus[start:start + args.prompt_length]
        for start in range(0, max(args.batches) * args.prompt_length, args.prompt_length)
    ]
    if len(prompts[-1]) != args.prompt_length:
        parser.error("Corpus is too short")
    prefix = fixed_prefix(args.model) if fixed_prefix is not None else []
    if prefix:
        prompts = [prefix + prompt for prompt in prompts]
        args.prompt_length += len(prefix)
    results = measure(args, prompts, adapter_factory)
    with args.output.open("x") as report:
        json.dump({
            "model": str(args.model), "device": torch.cuda.get_device_name(),
            "vllm": importlib.metadata.version("vllm"), "torch": torch.__version__,
            "cuda_graph": False, "prompt_length": args.prompt_length,
            "output_tokens": args.tokens, "repeats": args.repeats, "bits": args.bits,
            "prompts": prompts, "results": results,
            **({"fixed_prefix": prefix} if prefix else {}),
        }, report, indent=2)
        report.write("\n")


if __name__ == "__main__":
    main()
