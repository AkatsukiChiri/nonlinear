"""Compare fused LayerNorm + Linear with vLLM W4A4 and W8A8, without graphs."""

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from humming.ops.input import quant_input
from vllm import _custom_ops as ops
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (  # noqa: E501
    CompressedTensorsW8A8Int8,
)

from benchmark.fused_rmsnorm_linear_w4a4.bench_decode import measure
from benchmark.fused_rmsnorm_linear_w4a4.bench_humming import make_humming
from layers.fused_layernorm_linear import (
    fused_layernorm_linear,
    make_workspace,
    prepare_layernorm_linear,
)

PROJECTIONS = {
    "qkv": ("self_attn_layer_norm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), 4),
    "fc1": ("final_layer_norm", ("fc1",), 2),
}


def make_native(
    bits: int, codes: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the native vLLM layer with the same packed integer weights."""
    if bits == 4:
        scheme, layer = make_humming(codes, scales, bias)
        return functools.partial(scheme.apply_weights, layer, bias=None)
    width, hidden = codes.shape
    scheme = CompressedTensorsW8A8Int8("channel", False, True)
    layer = torch.nn.Module()
    with torch.device(codes.device):
        scheme.create_weights(layer, [width], hidden, torch.float16, lambda *_: None)
    layer.weight.copy_(codes)
    layer.weight_scale.copy_(scales[:, None])
    scheme.process_weights_after_loading(layer)
    if type(scheme.kernel).__name__ != "CutlassInt8ScaledMMLinearKernel":
        raise RuntimeError(f"Expected CUTLASS INT8, got {type(scheme.kernel).__name__}")
    return functools.partial(scheme.apply_weights, layer, bias=bias)


def reference_native_input(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Dequantize using exactly the activation format fed to the native GEMM."""
    if bits == 8:
        codes, scales, _ = ops.scaled_int8_quant(x)
        return codes.float() * scales
    packed, scales = quant_input(x, "int4")
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).view_as(x)
    return ((nibbles.int() ^ 8) - 8).float() * scales


@torch.inference_mode()
def benchmark(
    state: dict[str, torch.Tensor], projection: str, bits: int, batches: list[int],
    samples: int, repeats: int, eps: float,
) -> list[dict[str, str | int | float]]:
    norm, names, split = PROJECTIONS[projection]
    prefix = "model.decoder.layers.0."
    dense = torch.cat([state[prefix + name + ".weight"] for name in names]).cuda()
    bias = torch.cat([state[prefix + name + ".bias"] for name in names]).cuda()
    gamma, beta = (state[prefix + norm + suffix].cuda() for suffix in (".weight", ".bias"))
    width, hidden = dense.shape
    prepared = prepare_layernorm_linear(dense, gamma, beta, bias, bits=bits)
    quant_max = (1 << (bits - 1)) - 1
    codes = ((dense.float() * gamma.float()) / prepared.scales[:, None]).round_()
    codes = codes.clamp_(-quant_max - 1, quant_max).to(torch.int8)
    # Match Humming's FP16 weight scales and both native FP16 bias epilogues.
    scales = prepared.scales.half().float() if bits == 4 else prepared.scales
    native_bias = prepared.offset.half()
    prepared = prepared._replace(scales=scales, offset=native_bias.float())
    native_linear = make_native(bits, codes, scales, native_bias)
    dequant_weight = codes.float() * scales[:, None]
    rng = torch.Generator(device="cuda").manual_seed(63)
    rows = []
    for batch in batches:
        x = torch.randn(batch, hidden, dtype=torch.float16, device="cuda", generator=rng)
        skip = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng)
        workspace = make_workspace(x, prepared, split)

        def noop() -> None:
            pass

        def native() -> tuple[torch.Tensor, torch.Tensor]:
            summed = x + skip
            return native_linear(F.layer_norm(summed, (hidden,), eps=eps)), summed

        def fused() -> tuple[torch.Tensor, torch.Tensor]:
            return fused_layernorm_linear(
                x, prepared, residual=skip, eps=eps, split_k=split, workspace=workspace,
            )

        native_output, summed = native()
        projected, residual = fused()
        torch.testing.assert_close(residual, summed, atol=0, rtol=0)
        normalized = F.layer_norm(summed, (hidden,), eps=eps)
        native_ref = reference_native_input(normalized, bits) @ dequant_weight.T + prepared.offset
        torch.testing.assert_close(native_output, native_ref.half(), atol=1e-2, rtol=3e-3)
        activation = summed.float()
        sx = activation.abs().amax(-1, keepdim=True) * (2 / ((1 << bits) - 1))
        sx = sx.clamp(1e-4, 1e4) if bits == 4 else torch.where(sx > 0, sx, 1)
        activation = (activation / sx).round().clamp(-quant_max - 1, quant_max) * sx
        fused_ref = F.layer_norm(activation, (hidden,), eps=eps) @ dequant_weight.T + prepared.offset
        torch.testing.assert_close(projected, fused_ref.half(), atol=1e-3, rtol=1e-3)
        for repeat in range(1, repeats + 1):
            timing = measure({"fused_us": (fused, noop), "vllm_us": (native, noop)}, samples)
            row = {
                "bits": bits, "projection": projection, "batch": batch, "hidden": hidden,
                "width": width, "split_k": split, "repeat": repeat, **timing,
                "speedup": timing["vllm_us"] / timing["fused_us"],
            }
            print(row, flush=True)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", choices=range(1, 9), default=[1, 2, 3, 4])
    args = parser.parse_args()
    if args.output.exists() or min(args.samples, args.repeats) < 1:
        parser.error("Use a fresh output path and positive sample and repeat counts")

    config = json.loads((args.model / "config.json").read_text())
    if config["model_type"] != "opt" or not config["do_layer_norm_before"]:
        parser.error("Use a local pre-LayerNorm OPT checkpoint")
    eps = config.get("layer_norm_eps", 1e-5)
    state = torch.load(args.model / "pytorch_model.bin", map_location="cpu", weights_only=True,
                       mmap=True)
    rows = []
    initial = VllmConfig(kernel_config=KernelConfig(linear_backend="humming"))
    with TemporaryDirectory() as rendezvous, set_current_vllm_config(initial):
        init_distributed_environment(1, 0, f"file://{rendezvous}/store", 0, "gloo")
        try:
            initialize_model_parallel(backend="gloo")
            for bits, backend in ((4, "humming"), (8, "cutlass")):
                config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
                with set_current_vllm_config(config):
                    for projection in PROJECTIONS:
                        rows.extend(benchmark(
                            state, projection, bits, args.batches, args.samples, args.repeats, eps,
                        ))
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()
    with args.output.open("x") as output:
        json.dump({
            "model": str(args.model), "layer": 0, "device": torch.cuda.get_device_name(),
            "vllm": importlib.metadata.version("vllm"), "torch": torch.__version__,
            "cuda_graph": False, "samples": args.samples, "rows": rows,
        }, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
