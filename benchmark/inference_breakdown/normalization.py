"""LayerNorm expressed as elementary eager operations for the benchmark."""

import torch
from torch import nn


def decomposed_layer_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    """Normalize trailing dimensions, preserving the module's affine and dtype."""
    axes = tuple(range(-len(norm.normalized_shape), 0))
    values = x.float()
    centered = values - values.mean(dim=axes, keepdim=True)
    variance = centered.square().mean(dim=axes, keepdim=True)
    normalized = centered * torch.rsqrt(variance + norm.eps)
    if norm.weight is not None:
        normalized = normalized * norm.weight
    if norm.bias is not None:
        normalized = normalized + norm.bias
    return normalized.to(x.dtype)
