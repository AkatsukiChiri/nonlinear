"""Use the local QuaRot INT4 projection kernels with eager model norms."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import ModuleType
from typing import Callable, ContextManager

import torch
from torch import nn
from torch.utils.cpp_extension import COMMON_NVCC_FLAGS, load

GROUP_SIZE = 128
QuantizedActivation = tuple[torch.Tensor, torch.Tensor]


def load_backend(source: Path, build: Path) -> tuple[ModuleType, str]:
    """Build against nonl's PyTorch ABI without installing packages."""
    kernels = source / "quarot" / "kernels"
    sources = [kernels / name for name in (
        "bindings.cpp", "gemm.cu", "quant.cu", "flashinfer.cu",
    )]
    digest = hashlib.sha256()
    for path in sources + sorted((kernels / "include").glob("*.h")):
        digest.update(path.read_bytes())
    for flag in ("-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                 "-D__CUDA_NO_HALF2_OPERATORS__"):
        if flag in COMMON_NVCC_FLAGS:
            COMMON_NVCC_FLAGS.remove(flag)
    build.mkdir(parents=True, exist_ok=True)
    extension = load(
        name="nonl_quarot_breakdown",
        sources=[str(path) for path in sources],
        extra_include_paths=[
            str(kernels / "include"),
            str(source / "third-party" / "cutlass" / "include"),
            str(source / "third-party" / "cutlass" / "tools" / "util" / "include"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=str(build),
    )
    return extension, digest.hexdigest()


class SharedActivation:
    """Reuse packed input for consecutive projections of the same tensor."""

    def __init__(self) -> None:
        self.input: torch.Tensor | None = None
        self.encoded: QuantizedActivation | None = None


class PackedW4A4Linear(nn.Module):
    """Packed signed W4A4 with separately marked quantization."""

    def __init__(
        self, original: nn.Linear, backend: ModuleType,
        section: Callable[[str, bool], ContextManager[None]],
        shared: SharedActivation | None = None, retain: bool = False,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.section = section
        self.shared = shared
        self.retain = retain
        self.tracing = False
        codes, scales = backend.sym_quant_groupwise(
            original.weight.contiguous(), GROUP_SIZE, 1.0,
        )
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        self.register_buffer("bias", original.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [Batch, SeqLen, HiddenDim] -> [Batch * SeqLen, HiddenDim].
        encoded = None
        if self.shared is not None and self.shared.input is x:
            encoded = self.shared.encoded
        if encoded is None:
            with self.section("Quant/dequant", self.tracing):
                encoded = self.backend.sym_quant_groupwise(
                    x.flatten(0, -2).contiguous(), GROUP_SIZE, 1.0,
                )
        if self.shared is not None:
            self.shared.input = x if self.retain else None
            self.shared.encoded = encoded if self.retain else None
        codes, scales = encoded
        with self.section("Linear", self.tracing):
            result = self.backend.matmul_groupwise(
                codes, self.codes, scales, self.scales, GROUP_SIZE,
            )
            if self.bias is not None:
                result = result + self.bias
            return result.reshape(*x.shape[:-1], -1)
