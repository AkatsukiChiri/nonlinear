"""Measure full FP16 generation with original and bypassed Llama RMSNorm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

MODES = ("original", "bypassed")


def set_norm_mode(
    model: nn.Module,
    originals: dict[str, nn.Module],
    bypassed: bool,
) -> None:
    for name, norm in originals.items():
        model.set_submodule(name, nn.Identity() if bypassed else norm)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", type=Path)
    prompt.add_argument("--prompt-ids", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.prompt_ids:
        record = json.loads(args.prompt_ids.read_text())
        ids = torch.tensor([record["prompt_ids"]], dtype=torch.long)
    else:
        ids = tokenizer(args.prompt.read_text(), max_length=512, truncation=True,
                        return_tensors="pt").input_ids
    assert ids.shape == (1, 512)
    mask = torch.ones_like(ids)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="eager",
    ).eval().to("cuda")
    assert model.config.model_type == "llama" and len(model.model.layers) == 32
    originals = {name: module for name, module in model.named_modules()
                 if isinstance(module, LlamaRMSNorm)}
    assert len(originals) == 65
    print(f"Model loaded; identified {len(originals)} RMSNorm modules", flush=True)

    def request() -> tuple[float, list[int]]:
        torch.cuda.synchronize()
        start = perf_counter_ns()
        output = model.generate(
            input_ids=ids.to("cuda"), attention_mask=mask.to("cuda"),
            do_sample=False, use_cache=True, min_new_tokens=256, max_new_tokens=256,
            pad_token_id=tokenizer.eos_token_id,
        )
        tokens = output[:, 512:].cpu().tolist()[0]
        torch.cuda.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        assert len(tokens) == 256
        return elapsed, tokens

    def activate(mode: str) -> None:
        set_norm_mode(model, originals, mode == "bypassed")
        count = sum(isinstance(module, LlamaRMSNorm) for module in model.modules())
        assert count == (0 if mode == "bypassed" else len(originals))

    samples: dict[str, list[dict[str, Any]]] = {mode: [] for mode in MODES}
    warmups: dict[str, list[float]] = {mode: [] for mode in MODES}
    for mode in MODES:
        activate(mode)
        for _ in range(args.warmup):
            elapsed, _ = request()
            warmups[mode].append(elapsed)
        print(f"{mode} warmup complete", flush=True)

    # Start with the original model, alternating pair order to reduce drift.
    for pair in range(args.repeats):
        modes = MODES if pair % 2 == 0 else tuple(reversed(MODES))
        for position, mode in enumerate(modes, start=1):
            activate(mode)
            elapsed, tokens = request()
            samples[mode].append({"pair": pair + 1, "order": position,
                                  "wall_ms": elapsed, "generated_ids": tokens})
            print(f"Pair {pair + 1} {mode}: {elapsed:.2f} ms", flush=True)

    # Check numerical behavior on separate, untimed requests. No diagnostic
    # hooks or finite-value reductions are present in the measured requests.
    numerical = {}
    for mode in MODES:
        activate(mode)
        finite_steps = []

        def check_logits(
            module: nn.Module, inputs: tuple[Any, ...], output: Any,
        ) -> None:
            finite_steps.append(bool(torch.isfinite(output.logits).all().item()))

        hook = model.register_forward_hook(check_logits)
        try:
            _, diagnostic_ids = request()
        finally:
            hook.remove()
        assert len(finite_steps) == 256
        numerical[mode] = {
            "finite_steps": sum(finite_steps),
            "total_steps": len(finite_steps),
            "first_nonfinite_step": next(
                (index + 1 for index, finite in enumerate(finite_steps) if not finite),
                None,
            ),
            "diagnostic_ids": diagnostic_ids,
        }
    activate("original")

    original_median = median(row["wall_ms"] for row in samples["original"])
    bypassed_median = median(row["wall_ms"] for row in samples["bypassed"])
    pairs = []
    for original, bypassed in zip(samples["original"], samples["bypassed"], strict=True):
        assert original["pair"] == bypassed["pair"]
        delta = original["wall_ms"] - bypassed["wall_ms"]
        pairs.append({"pair": original["pair"], "difference_ms": delta,
                      "fraction": delta / original["wall_ms"]})
    result = {
        "model": "Llama-3-8B", "precision": "FP16",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "batch": 1, "input_tokens": 512, "output_tokens": 256, "cuda_graph": False,
        "attention": "eager", "rmsnorm_modules": list(originals),
        "prompt_ids": ids.tolist()[0], "warmup_ms": warmups, "samples": samples,
        "numerical_diagnostics": numerical, "pairs": pairs,
        "original_p50_ms": original_median, "bypassed_p50_ms": bypassed_median,
        "difference_of_p50_ms": original_median - bypassed_median,
        "fraction_of_original_p50": (original_median - bypassed_median) / original_median,
        "paired_difference_p50_ms": median(row["difference_ms"] for row in pairs),
        "paired_fraction_p50": median(row["fraction"] for row in pairs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"P50 original {original_median:.2f} ms | bypassed {bypassed_median:.2f} ms",
          flush=True)
    print("Finite logits steps:", {mode: numerical[mode]["finite_steps"] for mode in MODES},
          flush=True)


if __name__ == "__main__":
    main()
