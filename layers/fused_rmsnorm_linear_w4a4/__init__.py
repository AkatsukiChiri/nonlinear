"""Online INT4 RMSNorm and Linear for small-batch decode."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _extension() -> ModuleType:
    source = Path(__file__).resolve().parents[2] / "kernels" / "fused_rmsnorm_linear_w4a4"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0;8.6+PTX")
    return load(
        name="nonlinear_fused_rmsnorm_linear_w4a4",
        sources=[str(source / name) for name in ("binding.cpp", "kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )


def pack_weight(codes: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 codes in int8 [OutDim, HiddenDim] for m16n8k64 MMA."""
    if not codes.is_cuda or codes.dtype != torch.int8 or codes.ndim != 2:
        raise ValueError("Expected a CUDA INT8 [OutDim, HiddenDim] matrix of signed INT4 codes")
    width, hidden = codes.shape
    if min(width, hidden) <= 0 or ((codes < -8) | (codes > 7)).any().item():
        raise ValueError("Expected nonempty weights with codes in [-8, 7]")
    if hidden % 64:
        codes = F.pad(codes, (0, -hidden % 64))
    # [KTile, OutDim, LaneInGroup, Register, Nibble]
    fragment = codes.reshape(width, -1, 2, 4, 8).permute(1, 0, 3, 2, 4)
    shifts = torch.arange(8, dtype=torch.int32, device=codes.device) * 4
    return ((fragment.int() & 15) << shifts).sum(-1, dtype=torch.int32).contiguous()


def make_workspace(
    x: torch.Tensor, weight: torch.Tensor, split_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate scratch for sequential calls on a single stream."""
    if not 2 <= split_k <= min(weight.size(0), 32):
        raise ValueError("Invalid split_k for the workspace")
    tile = _extension().output_tile
    stripes = (weight.size(1) + tile - 1) // tile
    return (
        torch.empty((stripes, split_k, x.size(0), tile + 1), device=x.device, dtype=torch.int32),
        torch.zeros(stripes, device=x.device, dtype=torch.int32),
    )


def fused_w4a4(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, *,
    residual: torch.Tensor | None = None, eps: float = 1e-5, split_k: int = 1,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_integer: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Project [Batch, HiddenDim] or [Batch, 1, HiddenDim] using online INT4.

    Pre-fold gamma into the weights before quantizing them. When residual is
    supplied, return both the projection and the rounded activation sum.
    Debug mode appends the integer dot products and squared activation sums.
    Supply make_workspace output for split_k > 1 to keep forward to one launch.
    """
    partial, counters = workspace if workspace is not None else (None, None)
    result = _extension().forward(
        x, weight, weight_scale, residual, eps, split_k, partial, counters, return_integer,
    )
    return tuple(result) if residual is not None or return_integer else result[0]
