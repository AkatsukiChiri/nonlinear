"""INT8 RMSNorm + Linear and optional once-per-token activation quantization."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension() -> ModuleType:
    source = Path(__file__).resolve().parents[2] / "kernels" / "fused_rmsnorm_linear_w8a8"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.6+PTX")
    return load(
        name="nonlinear_fused_rmsnorm_linear_w8a8",
        sources=[str(source / "binding.cpp"), str(source / "kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )


class CompactW8A8Weight(NamedTuple):
    payload: torch.Tensor
    offsets: torch.Tensor
    width: int


def make_workspace(
    x: torch.Tensor, weight: torch.Tensor | CompactW8A8Weight, split_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate split-K scratch once for sequential calls on one CUDA stream."""
    if not 2 <= split_k <= 32:
        raise ValueError("workspace requires split_k in [2, 32]")
    tile = _extension().output_tile
    width = (
        weight.width if isinstance(weight, CompactW8A8Weight)
        else weight.size(2 if weight.ndim == 4 else 0)
    )
    stripes = (width + tile - 1) // tile
    shape = (stripes, split_k, x.size(0), tile + 1)
    return (
        torch.empty(shape, device=x.device, dtype=torch.int32),
        torch.zeros(stripes, device=x.device, dtype=torch.int32),
    )


def pack_w8a8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack [OutDim, HiddenDim] into [KTiles, 4, OutDim, 16] at load time."""
    if weight.ndim != 2 or weight.dtype != torch.int8 or not weight.is_cuda:
        raise TypeError("weight must be an INT8 CUDA [OutDim, HiddenDim] matrix")
    width, hidden = weight.shape
    if width <= 0 or hidden <= 0:
        raise ValueError("weight dimensions must be positive")
    if hidden % 64:
        weight = torch.nn.functional.pad(weight, (0, -hidden % 64))
    return weight.reshape(width, -1, 4, 16).permute(1, 2, 0, 3).contiguous()


def compact_w8a8_weight(weight: torch.Tensor) -> CompactW8A8Weight:
    """Losslessly encode 16 × 16 INT8 panels, with dense fallback for outliers."""
    packed = pack_w8a8_weight(weight)
    width = packed.size(2)
    if width % 16:
        packed = torch.nn.functional.pad(packed, (0, 0, 0, -width % 16))
    if packed.numel() > torch.iinfo(torch.int32).max:
        raise ValueError("weight is too large for INT32 offsets")
    panels = packed.reshape(-1, 16, 16)
    dense = (panels.amin(dim=(1, 2)) < -8) | (panels.amax(dim=(1, 2)) > 7)
    small = panels[~dense].reshape(-1, 16, 4, 4)
    nibbles = (small[:, :, ::2] & 15) | (small[:, :, 1::2] << 4)
    payload = torch.cat((nibbles.flatten(), panels[dense].flatten()))
    dense_count = torch.cumsum(dense, dim=0, dtype=torch.int32)
    panel_index = torch.arange(dense.numel(), device=weight.device, dtype=torch.int32)
    offsets = torch.where(
        dense,
        ~(nibbles.numel() + (dense_count - 1) * 256),
        (panel_index - dense_count) * 128,
    ).reshape(*packed.shape[:2], -1)
    return CompactW8A8Weight(payload, offsets, width)


def fused_w8a8(
    x: torch.Tensor,
    weight: torch.Tensor | CompactW8A8Weight,
    weight_scale: torch.Tensor,
    activation_scale: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    eps: float = 1e-5,
    bias: torch.Tensor | None = None,
    split_k: int = 1,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_integer: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Project [Batch, HiddenDim] or [Batch, 1, HiddenDim] after INT8 QDQ and RMSNorm.

    Fold gamma before quantizing the contiguous [OutDim, HiddenDim] weight.
    Use pack_w8a8_weight at load time to enable the double-buffered path.
    compact_w8a8_weight enables lossless compression of the weight storage.
    Positive finite FP32 scales are scalar or per output channel for weights,
    scalar or per token for activations. With no activation scale, each CTA
    derives one per token using whole-row absmax / 127.5. A provided workspace
    belongs to one stream and geometry. Debug output includes [Batch, OutDim]
    INT32 dot products and [Batch] INT32 sums of squares.
    With residual, project the sum rounded to x.dtype and return
    (output, sum) followed by the two integer tensors if requested.
    """
    partial, counters = workspace if workspace is not None else (None, None)
    if isinstance(weight, CompactW8A8Weight):
        payload, offsets, width = weight
    else:
        payload, offsets, width = weight, None, 0
    output = _extension().fused_w8a8(
        x, payload, weight_scale, activation_scale, eps, bias, split_k,
        partial, counters, return_integer, None, offsets, width, residual,
    )
    return tuple(output) if residual is not None or return_integer else output[0]


def quantize_w8a8(
    x: torch.Tensor, activation_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [Batch, HiddenDim] or [Batch, 1, HiddenDim] to INT8.

    A supplied positive finite scale is reused directly. Otherwise each token
    is quantized using its whole-row absmax / 127.5, with scale 1 for zero rows.
    """
    return _extension().quantize_w8a8(x, activation_scale)


def fused_w8a8_prequantized(
    codes: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.float16,
    eps: float = 1e-5,
    bias: torch.Tensor | None = None,
    split_k: int = 1,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_integer: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read contiguous INT8 [Batch, HiddenDim] or [Batch, 1, HiddenDim] codes.

    The input codes must come from quantization before RMSNorm. Fused MMA
    produces projection and square sums, followed by FP16 or BF16 output.
    Workspace and debug outputs follow the same contract as fused_w8a8.
    """
    if codes.dtype != torch.int8:
        raise TypeError("prequantized activation codes must be INT8")
    partial, counters = workspace if workspace is not None else (None, None)
    output = _extension().fused_w8a8(
        codes, weight, weight_scale, activation_scale, eps, bias, split_k,
        partial, counters, return_integer, output_dtype, None, 0, None,
    )
    return tuple(output) if return_integer else output[0]
