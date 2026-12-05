"""Compare eager online W4A4 layer latency with vLLM 0.26.0 Humming."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import vllm
from compressed_tensors.quantization import QuantizationArgs
from vllm import _custom_ops as ops
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa4 import (  # noqa: E501
    CompressedTensorsWNA4Int,
)

from benchmark.fused_rmsnorm_linear_w4a4.bench_decode import measure
from benchmark.fused_rmsnorm_linear_w8a8.bench_decode import GROUPS, read_projection
from layers.fused_rmsnorm_linear_w4a4 import fused_w4a4, make_workspace, pack_weight


def make_humming(
    codes: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None,
) -> tuple[CompressedTensorsWNA4Int, torch.nn.Module]:
    """Load [OutDim, HiddenDim] codes using the compressed-tensors pack format."""
    width, hidden = codes.shape
    quant = QuantizationArgs(
        num_bits=4, type="int", symmetric=True, dynamic=True, strategy="token",
    )
    scheme = CompressedTensorsWNA4Int(4, "channel", input_quant=quant)
    layer = torch.nn.Module()
    if bias is not None:
        layer.has_bias = True
        layer.register_parameter("bias", torch.nn.Parameter(bias, requires_grad=False))
    with torch.device(codes.device):
        scheme.create_weights(
            layer, width, hidden, [width], hidden, torch.float16, lambda *_: None,
        )
    shifts = torch.arange(8, dtype=torch.int32, device=codes.device) * 4
    packed = ((codes.int().reshape(width, -1, 8) + 8) << shifts).sum(-1, dtype=torch.int32)
    layer.weight_packed.copy_(packed)
    layer.weight_scale.copy_(scales[:, None])
    layer.weight_shape.copy_(torch.tensor([width, hidden]))
    scheme.process_weights_after_loading(layer)
    meta = layer.humming_metas[""]
    if type(scheme.kernel).__name__ != "HummingLinearKernel" or str(meta.a_dtype) != "int4":
        raise RuntimeError(f"Expected Humming with INT4 activation, got {meta}")
    return scheme, layer


@torch.inference_mode()
def benchmark(
    model: Path, projection: str, batches: list[int], samples: int, repeats: int,
) -> list[dict[str, str | int | float]]:
    dense, gamma = read_projection(model, 0, projection)
    eps = json.loads((model / "config.json").read_text())["rms_norm_eps"]
    width, hidden = dense.shape
    folded = dense.float() * gamma.float()
    del dense
    scales = (folded.abs().amax(dim=1) * (2 / 15)).clamp_min(1e-4).half().float()
    codes = (folded / scales[:, None]).round_().clamp_(-8, 7).to(torch.int8)
    del folded
    packed = pack_weight(codes)
    scheme, layer = make_humming(codes, scales)
    reference_weight = codes.float() * scales[:, None]
    unit = torch.ones_like(gamma)
    split = 4 if projection == "qkv" else 2
    rng = torch.Generator(device="cuda").manual_seed(63)
    rows = []
    for batch in batches:
        x = torch.randn(batch, hidden, dtype=torch.float16, device="cuda", generator=rng)
        skip = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng)
        x_buffer, skip_buffer = torch.empty_like(x), torch.empty_like(skip)
        workspace = make_workspace(x, packed, split)

        def reset() -> None:
            x_buffer.copy_(x)
            skip_buffer.copy_(skip)

        def noop() -> None:
            pass

        def humming() -> torch.Tensor:
            ops.fused_add_rms_norm(x_buffer, skip_buffer, unit, eps)
            return scheme.apply_weights(layer, x_buffer, None)

        def fused() -> tuple[torch.Tensor, torch.Tensor]:
            return fused_w4a4(
                x, packed, scales, residual=skip, eps=eps, split_k=split, workspace=workspace,
            )

        residual = x + skip
        residual_f32 = residual.float()
        scale = (residual_f32.abs().amax(-1, keepdim=True) * (2 / 15)).clamp(1e-4, 1e4)
        codes_f32 = (residual_f32 / scale).round().clamp(-8, 7)
        fused_ref = torch.nn.functional.rms_norm(codes_f32 * scale, (hidden,), eps=eps)
        projected, residual_out = fused()
        torch.testing.assert_close(residual_out, residual, atol=0, rtol=0)
        torch.testing.assert_close(
            projected, (fused_ref @ reference_weight.T).half(), atol=1e-3, rtol=1e-3,
        )
        reset()
        observed = humming()
        torch.testing.assert_close(skip_buffer, residual, atol=0, rtol=0)
        normalized = x_buffer.float()
        # Humming 0.1.10 uses separate positive and negative bounds for its scale.
        scale = torch.maximum(normalized.amax(-1, keepdim=True) / 7.49,
                              -normalized.amin(-1, keepdim=True) / 8.49)
        humming_ref = ((normalized * scale.reciprocal()).round() * scale) @ reference_weight.T
        torch.testing.assert_close(observed, humming_ref.half(), atol=2e-3, rtol=2e-3)
        for repeat in range(1, repeats + 1):
            timing = measure({"fused_us": (fused, noop), "humming_us": (humming, reset)}, samples)
            row = {
                "projection": projection, "batch": batch, "hidden": hidden, "width": width,
                "split_k": split, "repeat": repeat, **timing,
                "speedup": timing["humming_us"] / timing["fused_us"],
            }
            print(row, flush=True)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projections", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 9), default=[1, 2, 3, 4])
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.samples, args.repeats) < 1:
        parser.error("Use a fresh output path and positive sample and repeat counts")

    config = VllmConfig(kernel_config=KernelConfig(linear_backend="humming"))
    with TemporaryDirectory() as rendezvous, set_current_vllm_config(config):
        init_distributed_environment(1, 0, f"file://{rendezvous}/store", 0, "gloo")
        try:
            initialize_model_parallel(backend="gloo")
            rows = []
            for projection in args.projections:
                rows.extend(benchmark(
                    args.model, projection, args.batches, args.samples, args.repeats,
                ))
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    with args.output.open("x") as handle:
        json.dump({
            "device": torch.cuda.get_device_name(), "vllm": vllm.__version__,
            "humming": importlib.metadata.version("humming-kernels"), "cuda_graph": False,
            "model": str(args.model), "layer": 0, "samples": args.samples, "rows": rows,
        }, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
