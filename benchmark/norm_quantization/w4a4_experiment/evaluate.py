"""Run PrefixQuant calibration and compare online INT4 activation order."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F

from benchmark.norm_quantization.order import llama_sites
from benchmark.norm_quantization.run import import_entry


def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Use the upstream PyTorch Hadamard reference when its extension is absent."""
    from utils.hadamard_utils import matmul_hadU

    # The extension accumulates 16-bit inputs in FP32 and scales before casting back.
    work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return (matmul_hadU(work.contiguous()) * (scale * math.sqrt(x.size(-1)))).to(x.dtype)


@contextmanager
def online_order(model: torch.nn.Module, *, before: bool) -> Iterator[None]:
    sites = llama_sites(model, "prefixquant")
    with ExitStack() as stack:
        for site in sites:
            hook = site.norm.register_forward_pre_hook(site.capture)
            stack.callback(hook.remove)
            quantizer = site.quantizers[0]
            if quantizer.activation_clipping:
                raise ValueError("This experiment uses absmax without learnable clipping")

            def forward(normalized: torch.Tensor, *, site: Any, quantizer: Any) -> torch.Tensor:
                raw = site.raw
                if raw is None:
                    raise RuntimeError(f"Missing input at {site.name}")
                site.raw = None
                if not before:
                    return quantizer.dynamic_fake_quant(normalized.float()).to(normalized.dtype)
                y = quantizer.dynamic_fake_quant(raw.float())
                return (y * (y.square().mean(-1, keepdim=True)
                             + site.norm.variance_epsilon).rsqrt()).to(raw.dtype)

            stack.enter_context(patch.object(
                quantizer, "forward", partial(forward, site=site, quantizer=quantizer),
            ))
        yield


def cached_dataset(cache: Path, name: str, *args: str, split: str) -> Any:
    from datasets import Dataset, concatenate_datasets

    if name == "mit-han-lab/pile-val-backup":
        paths = sorted((cache / "mit-han-lab___pile-val-backup").glob(
            f"default/*/*/*-{split}-*.arrow"
        ))
    elif name == "wikitext" and args == ("wikitext-2-raw-v1",):
        paths = sorted((cache / "wikitext/wikitext-2-raw-v1").glob(
            f"*/*/wikitext-{split}.arrow"
        ))
    else:
        raise ValueError(f"Unexpected dataset: {name} {args} {split}")
    if not paths:
        raise FileNotFoundError(f"No cached Arrow data for {name} {split}")
    shards = [Dataset.from_file(str(p)) for p in paths]
    dataset = shards[0] if len(shards) == 1 else concatenate_datasets(shards)
    if name == "mit-han-lab/pile-val-backup":
        dataset.shuffle = partial(dataset.shuffle, keep_in_memory=True)
    return dataset


@torch.inference_mode()
def score_decode(
    model: Any, prefix: Any, windows: torch.Tensor, prompt: int,
    ctx: AbstractContextManager[None],
) -> torch.Tensor:
    from utils.model_utils import get_kv_cache

    result = model(
        windows[:, :prompt], past_key_values=get_kv_cache(prefix, bs=windows.size(0)),
        use_cache=True,
    )
    rows = []
    with ctx:
        for p in range(prompt, windows.size(1) - 1):
            result = model(
                windows[:, p:p + 1], past_key_values=result.past_key_values, use_cache=True,
            )
            rows.append(result.logits[:, -1].float())
    return torch.stack(rows, dim=1)


def evaluate_decode(
    model: Any, tokenizer: Any, prefix: Any, options: argparse.Namespace, data: ModuleType,
) -> dict[str, Any]:
    tokens = data.get_loaders("wikitext2", tokenizer, test_only=True).input_ids.flatten()
    span = options.prompt + options.tokens
    count = options.groups * options.batch
    if tokens.numel() < count * span or options.tokens < 2:
        raise ValueError("Insufficient corpus for nonoverlapping prompt and decode windows")
    offsets = [i * (tokens.numel() - span) // max(1, count - 1) for i in range(count)]
    rows = []
    logs = {mode: [] for mode in ("static", "online_normal", "online_swapped")}
    for start in range(0, count, options.batch):
        group = offsets[start:start + options.batch]
        windows = torch.stack([tokens[offset:offset + span] for offset in group]).to(model.device)
        targets = windows[:, options.prompt + 1:]
        outputs = {}
        scores = {}
        for mode in logs:
            ctx = nullcontext() if mode == "static" else online_order(
                model, before=mode == "online_swapped",
            )
            outputs[mode] = score_decode(model, prefix, windows, options.prompt, ctx)
            logits = outputs[mode]
            if not torch.isfinite(logits).all().item():
                raise RuntimeError(f"Nonfinite logits in {mode}")
            nll = F.cross_entropy(
                logits.flatten(0, 1), targets.flatten().to(logits.device), reduction="none",
            )
            scores[mode] = nll.view_as(targets).tolist()
            logs[mode].extend(nll.tolist())
        a, b = outputs["online_normal"], outputs["online_swapped"]
        delta = a - b
        rows.append({
            "offsets": group, "nll_by_window": scores,
            "logit_elements": delta.numel(),
            "logit_sum_sq": delta.square().sum(dtype=torch.float64).item(),
            "logit_sum_abs": delta.abs().sum(dtype=torch.float64).item(),
            "logit_max_abs": delta.abs().max().item(),
            "top1_matches": (a.argmax(-1) == b.argmax(-1)).sum().item(),
        })
        print(f"Decode group {len(rows)}/{options.groups}", flush=True)
    metrics = {}
    scored = count * (options.tokens - 1)
    for mode, losses in logs.items():
        assert len(losses) == scored
        avg = math.fsum(losses) / scored
        metrics[mode] = {"nll": avg, "ppl": math.exp(avg)}
    n = sum(row["logit_elements"] for row in rows)
    return {
        "scored_tokens": scored, "groups": rows, "metrics": metrics, "windows": count,
        "prompt": options.prompt, "continuation": options.tokens, "batch": options.batch,
        "online_comparison": {
            "logit_rmse": math.sqrt(math.fsum(row["logit_sum_sq"] for row in rows) / n),
            "logit_mean_abs": math.fsum(row["logit_sum_abs"] for row in rows) / n,
            "logit_max_abs": max(row["logit_max_abs"] for row in rows),
            "top1_matches": sum(row["top1_matches"] for row in rows),
            "delta_nll": metrics["online_swapped"]["nll"] - metrics["online_normal"]["nll"],
            "delta_ppl": metrics["online_swapped"]["ppl"] - metrics["online_normal"]["ppl"],
        },
    }


def main() -> None:
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--dataset-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--full-segments", type=int)
    parser.add_argument("upstream_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.output.exists() or min(args.groups, args.batch, args.prompt) < 1:
        parser.error("Expected fresh output and positive group, batch and prompt sizes")
    checkout = args.checkout.resolve()
    entry = checkout / "main.py"
    extra = args.upstream_args
    if extra[:1] != ["--"]:
        parser.error("Pass upstream arguments after --")
    source_args = extra[1:]
    fallback = ModuleType("fast_hadamard_transform")
    fallback.hadamard_transform = hadamard_transform
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "path", [str(checkout), *sys.path]))
        stack.enter_context(patch.object(sys, "argv", [str(entry), *source_args]))
        try:
            import fast_hadamard_transform  # noqa: F401
            had_backend = "extension"
        except ImportError:
            stack.enter_context(patch.dict(sys.modules, {fallback.__name__: fallback}))
            had_backend = "upstream_pytorch_reference"
        upstream = import_entry(entry)
        from utils import data_utils, model_utils

        stack.enter_context(patch.object(
            data_utils, "load_dataset", partial(cached_dataset, args.dataset_cache),
        ))
        upstream_ppl = upstream.test_ppl
        upstream_loaders = data_utils.get_loaders

        def loaders(name: str, *values: Any, **keywords: Any) -> Any:
            data = upstream_loaders(name, *values, **keywords)
            if keywords.get("test_only") and args.full_segments is not None:
                data.input_ids = data.input_ids[:, :args.full_segments * keywords["seqlen"]]
            return data

        @torch.inference_mode()
        def evaluate(config: Any, model: Any, tokenizer: Any, prefix: Any, _: Any) -> Any:
            ctx = patch.object(data_utils, "get_loaders", loaders) if args.full_segments else (
                nullcontext()
            )
            with ctx:
                static = upstream_ppl(config, model, tokenizer, prefix, ["wikitext2"])
                full_ppl = {"static": static["wikitext2"]}
                for mode, before in (("online_normal", False), ("online_swapped", True)):
                    print(f"Full WikiText-2: {mode}", flush=True)
                    with online_order(model, before=before):
                        full_ppl[mode] = upstream_ppl(
                            config, model, tokenizer, prefix, ["wikitext2"],
                        )["wikitext2"]
            prefix = model_utils.mv_kv_cache(prefix, model)
            config_value = model.config.use_cache
            model.config.use_cache = True
            try:
                decode = evaluate_decode(model, tokenizer, prefix, args, data_utils)
            finally:
                model.config.use_cache = config_value
            report = {
                "full_wikitext2_ppl": full_ppl, "ppl_seqlen": config.ppl_seqlen,
                "full_segments_limit": args.full_segments,
                "prefixed_tokens": getattr(model.config, "prefixed_tokens", None),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "upstream_revision": subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True,
                ).strip(),
                "upstream_args": source_args, "hadamard_backend": had_backend,
                "decode": decode,
            }
            with args.output.open("x") as output:
                json.dump(report, output, indent=2, allow_nan=False)
                output.write("\n")
            return static

        stack.enter_context(patch.object(upstream, "test_ppl", evaluate))
        upstream.main()
    if not args.output.exists():
        raise RuntimeError("PrefixQuant did not run the PPL callback")


if __name__ == "__main__":
    main()
