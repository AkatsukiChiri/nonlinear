"""Measure paired OPT PrefixQuant W4A4 generation in the same vLLM engine."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn

from benchmark.fused_rmsnorm_linear_w4a4.bench_llama_e2e import main
from models.fused_layernorm_linear.opt_vllm import VllmOPTDecode


def config(path: Path) -> dict[str, Any]:
    return json.loads((path / "config.json").read_text())["nonlinear_prefixquant"]


def fixed_prefix(path: Path) -> list[int]:
    return config(path)["prefix_tokens"]


class PrefixQuantVllmOPT(VllmOPTDecode):
    """Share static prefill, auxiliary A4, and FP16-prefix KV between both paths."""

    def __init__(self, model: nn.Module, checkpoint: Path, bits: Literal[4, 8]) -> None:
        from humming.ops.hadamard import hadamard_transform
        from humming.ops.input import quant_input
        from vllm.utils.humming import HummingMethod

        if bits != 4:
            raise ValueError("Expected a W4A4 PrefixQuant checkpoint")
        if len(fixed_prefix(checkpoint)) != 1:
            raise ValueError("Expected the calibrated single-token OPT prefix")
        super().__init__(model, checkpoint, bits)
        auxiliary = torch.load(checkpoint / "prefixquant.pt", map_location="cuda", weights_only=True)
        had = auxiliary["hadamard"]
        order = had.size(0)
        width = model.config.ffn_dim
        generator = torch.Generator().manual_seed(config(checkpoint)["fc2_sign_seed"])
        signs = (torch.randint(0, 2, (width,), generator=generator) * 2 - 1).to(
            device="cuda", dtype=torch.float32,
        )
        head_bias = auxiliary["head_bias"]
        # vLLM pads the vocabulary projection for its GEMM and trims the logits.
        head_bias = torch.nn.functional.pad(
            head_bias, (0, model.lm_head.weight.size(0) - head_bias.numel()),
        )
        self.prefix_mask: torch.Tensor | None = None

        def read_positions(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            positions = args[1]
            self.prefix_mask = (positions == 0).view(-1, 1) if positions.numel() > 4 else None

        model.model.decoder.register_forward_pre_hook(read_positions)

        def compute_logits(hidden_states: torch.Tensor) -> torch.Tensor | None:
            return model.logits_processor(model.lm_head, hidden_states, embedding_bias=head_bias)

        model.compute_logits = compute_logits

        def rotate_fc2(x: torch.Tensor) -> torch.Tensor:
            signed = x.float() * signs
            transformed = hadamard_transform(signed, width // order, scale=1 / math.sqrt(order))
            return (had @ transformed.view(-1, order, width // order)).view_as(x).to(x.dtype)

        def static_projection(
            linear: nn.Module, scale: torch.Tensor, *, prefill_only: bool,
            transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ) -> Callable[[torch.Tensor], tuple[torch.Tensor, None]]:
            original = linear.forward
            minimum, maximum = -8 * scale, 7 * scale
            scale_by_size: dict[int, torch.Tensor] = {}

            def forward(x: torch.Tensor) -> tuple[torch.Tensor, None]:
                if prefill_only and self.prefix_mask is None:
                    return original(x)
                if transform is not None:
                    x = transform(x)
                rows = x.size(0)
                if rows not in scale_by_size:
                    scale_by_size[rows] = scale.expand(rows, 1).contiguous()
                # Humming packs the low nibble. Saturate before packing to reproduce
                # PrefixQuant's signed [-8, 7] policy for static activations.
                clipped = torch.clamp(x, min=minimum, max=maximum)
                packed, scales = quant_input(clipped, "int4", scales=scale_by_size[rows])
                result = HummingMethod.forward_layer(
                    linear, packed, input_scale=scales, compute_config=linear.compute_config,
                )
                return result, None

            return forward

        def kv_attention(
            original: Callable[..., torch.Tensor], scales: torch.Tensor,
            prefix_kv: torch.Tensor,
        ) -> Callable[..., torch.Tensor]:
            scale_k, scale_v = scales[:, :, None].unbind()
            prefix_k, prefix_v = prefix_kv.flatten(1).unbind()

            def qdq(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
                groups = x.float().view(x.size(0), scale.size(0), -1)
                return ((groups / scale).round().clamp_(-8, 7) * scale).view_as(x).to(x.dtype)

            def forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
                k, v = qdq(k, scale_k), qdq(v, scale_v)
                if self.prefix_mask is not None:
                    k = torch.where(self.prefix_mask, prefix_k, k)
                    v = torch.where(self.prefix_mask, prefix_v, v)
                return original(q, k, v)

            return forward

        for layer, act, kv, prefix in zip(
            self.layers, auxiliary["static_a4_scale"], auxiliary["kv_scale"],
            auxiliary["prefix_kv"], strict=True,
        ):
            qkv_scale, out_scale, fc1_scale, fc2_scale = act.unbind()
            attention = layer.self_attn
            attention.qkv_proj.forward = static_projection(
                attention.qkv_proj, qkv_scale, prefill_only=True,
            )
            layer.fc1.forward = static_projection(layer.fc1, fc1_scale, prefill_only=True)
            attention.out_proj.forward = static_projection(
                attention.out_proj, out_scale, prefill_only=False,
            )
            layer.fc2.forward = static_projection(
                layer.fc2, fc2_scale, prefill_only=False, transform=rotate_fc2,
            )
            attention.attn.forward = kv_attention(attention.attn.forward, kv, prefix)


if __name__ == "__main__":
    main(PrefixQuantVllmOPT, description=__doc__, fixed_prefix=fixed_prefix)
