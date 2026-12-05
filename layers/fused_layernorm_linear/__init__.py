"""Online INT4 and INT8 residual add, LayerNorm and Linear for decode."""

from __future__ import annotations

from typing import Literal, NamedTuple

import torch

from layers.fused_rmsnorm_linear_w4a4 import _extension as _int4_extension
from layers.fused_rmsnorm_linear_w4a4 import pack_weight
from layers.fused_rmsnorm_linear_w8a8 import _extension as _int8_extension
from layers.fused_rmsnorm_linear_w8a8 import pack_w8a8_weight


class LayerNormLinearWeight(NamedTuple):
    packed: torch.Tensor
    scales: torch.Tensor
    sums: torch.Tensor
    offset: torch.Tensor
    bits: Literal[4, 8]


@torch.no_grad()
def prepare_layernorm_linear(
    weight: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor | None = None,
    bias: torch.Tensor | None = None, *, bits: Literal[4, 8],
) -> LayerNormLinearWeight:
    """Fold gamma, pack [OutDim, HiddenDim] weights and precompute the affine offset.

    Quantization uses per-output scales for W * gamma. The offset uses the
    original dense W, so it represents W @ beta + bias in FP32.
    """
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    if weight.ndim != 2 or not weight.is_cuda or not weight.is_floating_point():
        raise ValueError("weight must be a CUDA floating [OutDim, HiddenDim] tensor")
    width, hidden = weight.shape
    if min(width, hidden) <= 0:
        raise ValueError("weight must be nonempty")
    for name, value, size in (("gamma", gamma, hidden), ("beta", beta, hidden),
                              ("bias", bias, width)):
        if value is not None and (
            value.shape != (size,) or value.device != weight.device
            or not value.is_floating_point()
        ):
            raise ValueError(f"{name} must be a floating vector of length {size} on the weight device")
    weight_f32 = weight.float()
    folded = weight_f32 * gamma.float()
    quant_max = (1 << (bits - 1)) - 1
    scales = (folded.abs().amax(-1) * (2 / ((1 << bits) - 1))).clamp_min(1e-8)
    codes = (folded / scales[:, None]).round_().clamp_(-quant_max - 1, quant_max).to(torch.int8)
    offset = (weight_f32 * beta.float()).sum(-1) if beta is not None else torch.zeros_like(scales)
    if bias is not None:
        offset.add_(bias)
    packed = pack_weight(codes) if bits == 4 else pack_w8a8_weight(codes)
    return LayerNormLinearWeight(packed, scales, codes.sum(-1, dtype=torch.int32), offset, bits)


def make_workspace(
    x: torch.Tensor, weight: LayerNormLinearWeight, split_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate scratch for sequential calls with the same shapes on one stream."""
    if not 2 <= split_k <= min(weight.packed.size(0), 32):
        raise ValueError("split_k must be in [2, min(32, ceil(HiddenDim / 64))]")
    tile = (_int4_extension() if weight.bits == 4 else _int8_extension()).output_tile
    stripes = (weight.scales.numel() + tile - 1) // tile
    return (
        torch.empty((stripes, split_k, x.size(0), tile + 2), dtype=torch.int32, device=x.device),
        torch.zeros(stripes, dtype=torch.int32, device=x.device),
    )


def fused_layernorm_linear(
    x: torch.Tensor, weight: LayerNormLinearWeight, *,
    residual: torch.Tensor | None = None, eps: float = 1e-5, split_k: int = 1,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_integer: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Project [Batch, HiddenDim] or [Batch, 1, HiddenDim] in one CUDA launch.

    With a residual, return the projection and rounded residual sum. Debug
    mode appends integer dots, squared activation sums and activation sums.
    Provide scratch from make_workspace for split_k > 1.

    For code dot D, activation sum S, squared sum Q, weight-code sum W,
    hidden width K and scales sx and sw, the epilogue evaluates
    sw * (D - S * W / K) / sqrt(Q / K - (S / K)**2 + eps / sx**2)
    plus the prepared affine offset.
    """
    partial, counters = workspace if workspace is not None else (None, None)
    if weight.bits == 4:
        out = _int4_extension().forward(
            x, weight.packed, weight.scales, residual, eps, split_k, partial, counters,
            return_integer, weight.sums, weight.offset,
        )
    else:
        out = _int8_extension().fused_w8a8(
            x, weight.packed, weight.scales, None, eps, weight.offset, split_k, partial, counters,
            return_integer, None, None, 0, residual, weight.sums,
        )
    return tuple(out) if residual is not None or return_integer else out[0]
