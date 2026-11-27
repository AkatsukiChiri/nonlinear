"""Compare decode RMSNorm + W4 projection across all Llama decoder blocks."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections.abc import Callable
from functools import partial
from itertools import permutations
from pathlib import Path

import torch
from safetensors import safe_open

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import (
    make_native_marlin,
)
from layers.fused_rmsnorm_linear_w4a16_marlin.layer import FusedRMSNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import (
    _unpack_awq,
    quantize_weight_to_awq_groupwise,
)


def time_residual_paths(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm: torch.nn.Module,
    linear: Callable[[torch.Tensor], torch.Tensor],
    fused: FusedRMSNormLinearW4A16Marlin,
    reference: torch.Tensor,
    samples: int,
) -> tuple[float, float, float, float]:
    """Compare three two-output paths with identical fresh inputs."""
    work_x = torch.empty_like(x)
    work_residual = torch.empty_like(residual)

    def reset() -> None:
        work_x.copy_(x)
        work_residual.copy_(residual)

    def vllm() -> tuple[torch.Tensor, torch.Tensor]:
        normalized, updated = norm(work_x, work_residual)
        return linear(normalized), updated

    def fused_forward() -> tuple[torch.Tensor, torch.Tensor]:
        return fused(work_x, work_residual)

    def external_add() -> tuple[torch.Tensor, torch.Tensor]:
        updated = work_x + work_residual
        return fused(updated), updated

    paths = (vllm, fused_forward, external_add)
    expected_residual = x + residual
    cosines = []
    for path in paths:
        reset()
        projected, updated = path()
        torch.testing.assert_close(updated, expected_residual, atol=0, rtol=0)
        cosine = torch.nn.functional.cosine_similarity(
            projected.float(), reference.float(), dim=-1
        ).min().item()
        if not 0.999 <= cosine <= 1.001:
            raise RuntimeError(f"Residual projection cosine check failed: {cosine}")
        cosines.append(cosine)
        for _ in range(10):
            reset()
            path()

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timings: list[list[float]] = [[] for _ in paths]
    orders = tuple(permutations(range(len(paths))))
    for sample in range(samples):
        for index in orders[sample % len(orders)]:
            reset()
            # Reset the in-place vLLM buffers outside the timing window.
            torch.cuda.current_stream().synchronize()
            start.record()
            paths[index]()
            end.record()
            end.synchronize()
            timings[index].append(start.elapsed_time(end) * 1000)
    return (
        statistics.median(timings[0]),
        statistics.median(timings[1]),
        statistics.median(timings[2]),
        min(cosines),
    )


@torch.inference_mode()
def main() -> None:
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument('--dynamic-b', action='store_true')
    parser.add_argument("--dynamic-stripe-n", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--max-batch", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--batch", type=int, choices=range(1, 9))
    parser.add_argument("--projection", choices=("q", "qkv", "gate_up"))
    parser.add_argument("--dynamic-split-k", type=int, choices=(0, 1, 2, 4, 8, 16), default=0)
    parser.add_argument("--sweep-split-k", action="store_true")
    parser.add_argument("--sweep-stripe-n", action="store_true")
    parser.add_argument(
        "--eager-pair", action="store_true",
        help="Time vLLM and one dynamic-B configuration, alternating their order",
    )
    parser.add_argument("--residual-add", action="store_true",
                        help="Compare residual add + RMSNorm + W4A16 linear in eager mode")
    parser.add_argument("--graph-repeats", type=int, default=0,
                        help="Capture this many calls per CUDA Graph replay")
    args = parser.parse_args()
    if args.residual_add and not args.eager_pair:
        parser.error("--residual-add requires --eager-pair")
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.graph_repeats < 0:
        parser.error("--graph-repeats must be nonnegative")
    if args.eager_pair and (
        not args.dynamic_b or args.sweep_split_k or args.sweep_stripe_n or args.graph_repeats
    ):
        parser.error("--eager-pair requires --dynamic-b without sweeps or CUDA Graph")
    if args.sweep_split_k and not args.dynamic_b:
        parser.error("--sweep-split-k requires --dynamic-b")
    if args.sweep_stripe_n and not args.dynamic_b:
        parser.error("--sweep-stripe-n requires --dynamic-b")
    splits = (1, 2, 4, 8, 16) if args.sweep_split_k else (args.dynamic_split_k,)
    stripes = (32, 64, 128) if args.sweep_stripe_n else (args.dynamic_stripe_n,)
    configurations = tuple((stripe, split) for stripe in stripes for split in splits)
    dynamic_columns = (
        tuple(f"dynamic_b_n{n}_split{s}_us" for n, s in configurations)
        if args.sweep_stripe_n else tuple(f"dynamic_b_split{s}_us" for s in splits)
        if args.sweep_split_k else ("dynamic_b_us",)
    )
    config = json.loads((args.model / "config.json").read_text())
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(42)

    def read(name: str) -> torch.Tensor:
        with safe_open(args.model / index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda()

    groups = (
        ("qkv", "input_layernorm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
        ("gate_up", "post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj")),
    )
    if args.projection == "q":
        groups = (("q", "input_layernorm", ("self_attn.q_proj",)),)
    eps = config["rms_norm_eps"]
    count = args.blocks or config["num_hidden_layers"]
    with args.csv.open("x", newline="") as report:
        writer = csv.writer(report)
        timing_columns = ("vllm_us", "dynamic_b_us") if args.eager_pair else (
            "pytorch_us", "vllm_us", "fused_us",
            *(dynamic_columns if args.dynamic_b else ()),
        )
        if args.residual_add:
            timing_columns += ("external_add_us",)
        writer.writerow(("model", "block", "projection", "batch", "k", "n", "stripe_n",
                         *timing_columns, "cosine"))
        for block in range(count):
            for projection, norm_name, names in groups:
                if args.projection is not None and projection != args.projection:
                    continue
                prefix = f"model.layers.{block}."
                gamma = read(f"{prefix}{norm_name}.weight").half()
                if all(f"{prefix}{name}.qweight" in index for name in names):
                    qweight = torch.cat(
                        [read(f"{prefix}{name}.qweight") for name in names], dim=1
                    )
                    qzeros = torch.cat(
                        [read(f"{prefix}{name}.qzeros") for name in names], dim=1
                    )
                    scales = torch.cat(
                        [read(f"{prefix}{name}.scales") for name in names], dim=1
                    ).half()
                else:
                    weight = torch.cat([read(f"{prefix}{name}.weight") for name in names])
                    qweight, qzeros, scales = quantize_weight_to_awq_groupwise(weight)
                    del weight
                k, n = qweight.shape[0], scales.shape[1]
                dense = (
                    (_unpack_awq(qweight, n).view(-1, 128, n).half()
                     - _unpack_awq(qzeros, n).half().unsqueeze(1))
                    * scales.unsqueeze(1)
                ).view(k, n).T.contiguous()
                native = make_native_marlin(qweight, qzeros, scales, 128)
                stripe = 64
                fused = FusedRMSNormLinearW4A16Marlin(
                    qweight, qzeros, scales, gamma, eps, stripe_n=stripe
                )
                norm = RMSNorm(k, eps=eps, dtype=torch.float16).cuda()
                norm.weight.copy_(gamma)
                batches = (args.batch,) if args.batch else range(1, args.max_batch + 1)
                for batch in batches:
                    if args.dynamic_b:
                        experiments = [
                            FusedRMSNormLinearW4A16Marlin(
                                qweight, qzeros, scales, gamma, eps,
                                stripe_n=experiment_stripe,
                                dynamic_batch=batch, split_k=split,
                            )
                            for experiment_stripe, split in configurations
                        ]
                    x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
                    xf = x.unsqueeze(1)

                    def pytorch() -> torch.Tensor:
                        fp32 = x.float()
                        normalized = (fp32 * torch.rsqrt(fp32.square().mean(-1, True) + eps)).half()
                        return torch.nn.functional.linear(normalized * gamma, dense)

                    def linear(inputs: torch.Tensor) -> torch.Tensor:
                        return apply_awq_marlin_linear(
                            input=inputs, weight=native[0], weight_scale=native[1],
                            weight_zp=native[2], g_idx=native[3],
                            g_idx_sort_indices=native[4], workspace=native[5],
                            quant_type=scalar_types.uint4, output_size_per_partition=n,
                            input_size_per_partition=k,
                        )

                    if args.residual_add:
                        residual = torch.randn_like(x)
                        summed = x.float() + residual.float()
                        normalized = (
                            summed * torch.rsqrt(summed.square().mean(-1, True) + eps)
                        ).half()
                        reference = torch.nn.functional.linear(normalized * gamma, dense)
                        baseline_us, fused_us, external_us, cosine = time_residual_paths(
                            x, residual, norm, linear, experiments[0], reference, args.samples
                        )
                        writer.writerow((
                            args.model.name, block, projection, batch, k, n,
                            args.dynamic_stripe_n, baseline_us, fused_us, external_us, cosine,
                        ))
                        continue

                    def vllm() -> torch.Tensor:
                        return linear(norm(x))

                    def fused_forward() -> torch.Tensor:
                        return fused(xf).squeeze(1)

                    def experimental_forward(layer: FusedRMSNormLinearW4A16Marlin) -> torch.Tensor:
                        return layer(xf).squeeze(1)

                    if args.eager_pair:
                        paths = (vllm, partial(experiments[0], x))
                        checked_paths = paths
                    else:
                        paths = (pytorch, vllm, fused_forward)
                        if args.dynamic_b:
                            paths += tuple(
                                partial(experimental_forward, layer) for layer in experiments
                            )
                        checked_paths = paths[1:]
                    reference = pytorch()
                    cosine = min(
                        torch.nn.functional.cosine_similarity(
                            reference.float(), path().float(), dim=-1
                        ).min().item() for path in checked_paths
                    )
                    if not 0.999 <= cosine <= 1.001 or not torch.isfinite(reference).all().item():
                        raise RuntimeError(f"Numerical check failed for {block=} {projection=} {batch=}")
                    for path in paths:
                        for _ in range(10):
                            path()
                    torch.cuda.synchronize()
                    calls = paths
                    if args.graph_repeats:
                        graphs = []
                        for path in paths:
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                for _ in range(args.graph_repeats):
                                    path()
                            graphs.append(graph)
                        calls = tuple(graph.replay for graph in graphs)
                        for call in calls:
                            call()
                        torch.cuda.synchronize()
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    timings: list[list[float]] = [[] for _ in paths]
                    order = random.Random(93)
                    for sample in range(args.samples):
                        # Avoid consistently timing a path after the same predecessor.
                        indices = (sample % 2, 1 - sample % 2) if args.eager_pair else (
                            order.sample(range(len(paths)), len(paths))
                        )
                        for idx in indices:
                            start.record()
                            calls[idx]()
                            end.record()
                            end.synchronize()
                            timings[idx].append(
                                start.elapsed_time(end) * 1000 / (args.graph_repeats or 1)
                            )
                    measured_stripe = (
                        "sweep" if args.sweep_stripe_n
                        else args.dynamic_stripe_n if args.dynamic_b else stripe
                    )
                    writer.writerow((args.model.name, block, projection, batch, k, n, measured_stripe,
                                     *(statistics.median(t) for t in timings), cosine))
                report.flush()
                print(f"{args.model.name} block {block + 1}/{count} {projection} done", flush=True)


if __name__ == "__main__":
    main()
