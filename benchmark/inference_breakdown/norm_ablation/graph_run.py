"""Fixed-cache FP16 Norm ablation with CUDA Graph decode and a matched eager control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, StaticCache
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from benchmark.inference_breakdown.norm_ablation.run import MODES, set_norm_mode

INPUT_TOKENS = 512
OUTPUT_TOKENS = 256


class StaticDecoder:
    """One eager prefill and 255 fixed-shape decode steps per request."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.cache = StaticCache(
            config=model.config, max_batch_size=1,
            max_cache_len=INPUT_TOKENS + OUTPUT_TOKENS,
            device=model.device, dtype=model.dtype,
        )
        self.positions = torch.arange(INPUT_TOKENS, device=model.device)
        self.position = torch.tensor([INPUT_TOKENS], device=model.device)
        self.token = torch.zeros((1, 1), device=model.device, dtype=torch.long)
        self.generated = torch.empty(
            (1, OUTPUT_TOKENS), device=model.device, dtype=torch.long,
        )
        eos = model.generation_config.eos_token_id
        self.eos = torch.tensor(
            [eos] if isinstance(eos, int) else eos, device=model.device, dtype=torch.long,
        )
        self.graph: torch.cuda.CUDAGraph | None = None
        self.graph_logits: torch.Tensor | None = None

    def select(self, logits: torch.Tensor) -> torch.Tensor:
        scores = logits[:, -1, :].float()
        # Match generate(min_new_tokens=256, max_new_tokens=256).
        scores.index_fill_(1, self.eos, float("-inf"))
        return scores.argmax(dim=-1, keepdim=True)

    def prepare(self, ids: torch.Tensor) -> torch.Tensor:
        self.cache.reset()
        self.position.fill_(INPUT_TOKENS)
        output = self.model(
            input_ids=ids, cache_position=self.positions, past_key_values=self.cache,
            use_cache=True, logits_to_keep=1,
        )
        self.token.copy_(self.select(output.logits))
        self.generated[:, :1].copy_(self.token)
        return output.logits

    def decode_step(self) -> torch.Tensor:
        logits = self.model(
            input_ids=self.token, cache_position=self.position,
            past_key_values=self.cache, use_cache=True, logits_to_keep=1,
        ).logits
        self.token.copy_(self.select(logits))
        self.generated.index_copy_(1, self.position - INPUT_TOKENS + 1, self.token)
        self.position.add_(1)
        return logits

    def capture(self, ids: torch.Tensor) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.prepare(ids)
            for _ in range(3):
                self.decode_step()
        torch.cuda.current_stream().wait_stream(stream)
        self.prepare(ids)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.graph_logits = self.decode_step()
        torch.cuda.synchronize()

    def request(self, ids: torch.Tensor, diagnostic: bool = False) -> dict[str, Any]:
        torch.cuda.synchronize()
        start = perf_counter_ns()
        prefill_logits = self.prepare(ids.to(self.model.device))
        finite = []
        if diagnostic:
            finite.append(bool(torch.isfinite(prefill_logits).all().item()))
        replays = 0
        for _ in range(OUTPUT_TOKENS - 1):
            if self.graph is None:
                logits = self.decode_step()
            else:
                self.graph.replay()
                replays += 1
                logits = self.graph_logits
            if diagnostic:
                finite.append(bool(torch.isfinite(logits).all().item()))
        tokens = self.generated.cpu().tolist()[0]
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        assert self.position.item() == INPUT_TOKENS + OUTPUT_TOKENS - 1
        assert len(tokens) == OUTPUT_TOKENS
        return {"wall_ms": elapsed, "generated_ids": tokens, "graph_replays": replays,
                "finite": finite}


def measure(
    model: nn.Module, ids: torch.Tensor, originals: dict[str, nn.Module],
    graph: bool, warmup: int, repeats: int,
) -> dict[str, Any]:
    decoders = {}
    samples = {mode: [] for mode in MODES}
    warmups = {mode: [] for mode in MODES}

    def activate(mode: str) -> None:
        set_norm_mode(model, originals, mode == "bypassed")
        assert sum(isinstance(m, LlamaRMSNorm) for m in model.modules()) == (
            0 if mode == "bypassed" else 65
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

    for pair in range(repeats):
        modes = MODES if pair % 2 == 0 else tuple(reversed(MODES))
        for order, mode in enumerate(modes, start=1):
            activate(mode)
            sample = decoders[mode].request(ids)
            assert sample["graph_replays"] == (255 if graph else 0)
            sample.update(pair=pair + 1, order=order)
            samples[mode].append(sample)
            print(f"Graph={graph} pair {pair + 1} {mode}: {sample['wall_ms']:.2f} ms",
                  flush=True)

    numerical = {}
    for mode in MODES:
        activate(mode)
        checked = decoders[mode].request(ids, diagnostic=True)
        finite = checked["finite"]
        assert len(finite) == 256
        numerical[mode] = {
            "finite_steps": sum(finite), "total_steps": len(finite),
            "first_nonfinite_step": next(
                (i + 1 for i, value in enumerate(finite) if not value), None
            ),
            "diagnostic_ids": checked["generated_ids"],
        }
    activate("original")
    pairs = []
    for a, b in zip(samples["original"], samples["bypassed"], strict=True):
        difference = a["wall_ms"] - b["wall_ms"]
        pairs.append({"pair": a["pair"], "difference_ms": difference,
                      "fraction": difference / a["wall_ms"]})
    a = median(x["wall_ms"] for x in samples["original"])
    b = median(x["wall_ms"] for x in samples["bypassed"])
    return {
        "model": "Llama-3-8B", "precision": "FP16", "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "batch": 1, "input_tokens": INPUT_TOKENS,
        "output_tokens": OUTPUT_TOKENS, "cuda_graph": graph, "attention": "eager",
        "cache": "StaticCache, capacity 768", "prefill": "eager",
        "decode": "66 CUDA Graph segments with 65 eager Norm boundaries" if graph else "eager",
        "eager_norm": graph,
        "rmsnorm_modules": list(originals), "prompt_ids": ids.tolist()[0],
        "warmup_ms": warmups, "samples": samples, "numerical_diagnostics": numerical,
        "pairs": pairs, "original_p50_ms": a, "bypassed_p50_ms": b,
        "difference_of_p50_ms": a - b, "fraction_of_original_p50": (a - b) / a,
        "paired_difference_p50_ms": median(x["difference_ms"] for x in pairs),
        "paired_fraction_p50": median(x["fraction"] for x in pairs),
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
    args.output.mkdir(parents=True, exist_ok=True)
    choices = (True, False) if args.mode == "both" else (args.mode == "graph",)
    for graph in choices:
        result = measure(model, ids, originals, graph, args.warmup, args.repeats)
        path = args.output / ("results_graph_on.json" if graph else "results_static_eager.json")
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Graph={graph} P50: {result['original_p50_ms']:.2f} / "
              f"{result['bypassed_p50_ms']:.2f} ms", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
