"""Reference formulas and single-kernel LayerNorm + W4A16 decode."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import torch

from .cuda import _load_extension
from .layer import _FusedNormLinearW4A16Marlin
from .packing import _unpack_awq


def layernorm_linear_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """FP64 two-pass reference. Weight is [HiddenDim, OutDim]."""
    values = x.double()
    centered = values - values.mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    result = (normalized * gamma.double() + beta.double()) @ weight.double()
    return result if bias is None else result + bias.double()


class FusedLayerNormLinearW4A16Marlin(_FusedNormLinearW4A16Marlin):
    """Fixed-BS LayerNorm decode with a stable default and an experimental TC path.

    The stable variant forms FP32 row statistics and feeds the normalized
    activation to MMA. For aligned K4096 inputs it can form both moments in
    one pass, with a two-pass fallback for cancellation-prone rows.
    The TC variant instead normalizes in the epilogue using
    two moments of a shifted FP16 operand. Scratch reuse follows the RMSNorm
    layer contract: call an instance sequentially on one CUDA stream.

    For OPT-6.7B's QKV and FC1 shapes, `full_width=True` keeps all tile
    columns for weights and accumulates FP32 statistics per K split.
    """

    @torch.no_grad()
    def __init__(
        self,
        qweight: torch.Tensor,
        qzeros: torch.Tensor,
        scales: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        eps: float,
        bias: torch.Tensor | None = None,
        stripe_n: int = 64,
        *,
        dynamic_batch: int,
        split_k: int = 0,
        full_width: bool = False,
    ) -> None:
        if not 1 <= dynamic_batch <= 4:
            raise ValueError("LayerNorm requires fixed BS in [1, 4]")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if beta.shape != gamma.shape or beta.device != gamma.device or beta.dtype != gamma.dtype:
            raise ValueError("beta must match gamma shape, dtype and device")
        if bias is not None and (
            bias.shape != (scales.shape[1],) or bias.device != gamma.device
            or bias.dtype != torch.float16
        ):
            raise ValueError("bias must be FP16 [OutDim] on the same CUDA device")
        if full_width:
            out_dim = scales.shape[1] if scales.ndim == 2 else 0
            wide_tile = (stripe_n, split_k) == (256, 16) and out_dim in (12288, 16384)
            narrow_qkv = (stripe_n, split_k, out_dim) == (128, 4, 12288)
            if gamma.numel() != 4096 or not (wide_tile or narrow_qkv):
                raise ValueError(
                    "full-width LayerNorm requires an OPT-6.7B N256/K16 or QKV N128/K4 configuration"
                )
        super().__init__(
            qweight, qzeros, scales, gamma, eps, stripe_n=stripe_n,
            dynamic_batch=dynamic_batch, split_k=split_k, _extra_statistics_columns=1,
            _full_width_split_stats=full_width,
        )
        self.full_width = full_width

        # Limit temporary dense dequantization to a group of output channels.
        correction = torch.empty(self.out_dim, device=gamma.device, dtype=torch.float32)
        offset = torch.empty_like(correction)
        real_columns = stripe_n - dynamic_batch - 1
        gamma32 = gamma.float().unsqueeze(1)
        beta32 = beta.float().unsqueeze(1)
        for start in range(0, self.out_dim, 1024):
            end = min(start + 1024, self.out_dim)
            width = end - start
            groups = self.hidden_dim // 128
            codes = _unpack_awq(qweight[:, start // 8:end // 8], width)
            zeros = _unpack_awq(qzeros[:, start // 8:end // 8], width)
            weight = (
                (codes.view(groups, 128, width).half() - zeros[:, None].half())
                * scales[:, None, start:end]
            ).view(self.hidden_dim, width).float()
            weighted_gamma = weight * gamma32
            if not full_width:
                within_stripe = torch.arange(start, end, device=gamma.device) % real_columns
                # The mixed N8 MMA uses raw z on A and FP16 W*gamma on B.
                weighted_gamma = torch.where(
                    within_stripe >= stripe_n - 8, weighted_gamma.half().float(), weighted_gamma,
                )
            correction[start:end] = weighted_gamma.sum(dim=0)
            offset[start:end] = (weight * beta32).sum(dim=0)
        if bias is not None:
            offset.add_(bias)
        self.register_buffer("mean_correction", correction)
        self.register_buffer("affine_offset", offset)

    def _use_stable_statistics(self, statistics: str | None) -> bool:
        if self.full_width:
            if statistics not in (None, "split_vector"):
                raise ValueError("full-width LayerNorm requires split_vector statistics")
            return False
        if statistics not in (None, "stable", "tensor_core"):
            raise ValueError("statistics must be 'stable' or 'tensor_core'")
        return statistics != "tensor_core"

    def prepare_decode(
        self, *, statistics: str | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Bind the current packed tensors for repeated fixed-BS decode calls.

        Fixed buffers are validated here. The callable owns views of their
        storage and checks each input. Prepare again after
        replacing buffers or moving the layer. Calls sharing scratch must
        stay in order on a single CUDA stream.
        """
        stable = self._use_stable_statistics(statistics)
        buffers = self._buffers
        return _load_extension().prepare_layernorm_decode(
            buffers["gamma"], buffers["qweight"], buffers["zeros"], buffers["scales"],
            self.out_dim, self.stripe_n, self.eps, buffers["workspace"],
            buffers["locks"], self.dynamic_batch, self.split_k, stable,
            buffers["mean_correction"], buffers["affine_offset"],
        )

    def forward(
        self, x: torch.Tensor, *, statistics: str | None = None,
    ) -> torch.Tensor:
        """Project [Batch, HiddenDim] or [Batch, 1, HiddenDim] FP16 inputs."""
        return cast(torch.Tensor, self._project(
            x, residual=None, vector_stats=self._use_stable_statistics(statistics),
            mean_correction=self.mean_correction, affine_offset=self.affine_offset,
        ))
