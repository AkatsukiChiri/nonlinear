"""Prepared CUDA LayerNorm for FP16/BF16 OPT-sized inference activations."""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from types import ModuleType

import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def _load_extension() -> ModuleType:
    source = Path(__file__).resolve().parents[1] / "kernels" / "layernorm"
    return load(
        name="nonlinear_opt_layernorm",
        sources=[str(source / name) for name in ("binding.cpp", "kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
    )


def prepare_layernorm(
    weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind affine parameters for repeated inference on ``[..., 4096]`` tensors.

    The callable retains the parameter storage. Prepare again after replacing
    the tensors or moving the layer to another device.
    """
    return _load_extension().prepare_layernorm(weight, bias, eps)
