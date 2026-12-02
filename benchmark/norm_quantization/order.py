"""Replace a folded Llama RMSNorm's post-norm fake quantizer during an experiment."""

from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor, nn


def quantize_dequantize(x: Tensor, scale: Tensor, qmin: int, qmax: int) -> Tensor:
    """Return FP32 fake-quantized values for [Batch, SeqLen, HiddenDim]."""
    codes = (x.float() / scale).round().clamp_(qmin, qmax)
    return codes * scale


def token_scale(x: Tensor, qmin: int, qmax: int) -> Tensor:
    """Compute one symmetric scale per row, with a valid scale for zero rows."""
    maximum = x.float().abs().amax(dim=-1, keepdim=True)
    scale = maximum * (2.0 / (qmax - qmin))
    return torch.where(scale > 0, scale, 1.0)


def swapped_activation(
    x: Tensor, scale: Tensor, epsilon: float, qmin: int, qmax: int,
) -> Tensor:
    """Fake-quantize [Batch, SeqLen, HiddenDim], then apply FP32 RMSNorm."""
    dequantized = quantize_dequantize(x, scale, qmin, qmax)
    inverse_rms = (dequantized.square().mean(dim=-1, keepdim=True) + epsilon).rsqrt()
    return (dequantized * inverse_rms).to(x.dtype)


@dataclass
class Site:
    name: str
    norm: nn.Module
    quantizers: tuple[nn.Module, ...]
    qmin: int
    qmax: int
    scale_floor: float
    scale: Tensor | None = None
    maximum: Tensor | None = None
    raw: Tensor | None = None
    result: Tensor | None = None
    remaining: int = 0
    collect: bool = False

    def capture(self, _module: nn.Module, args: tuple[Tensor, ...]) -> None:
        self.raw = args[0]
        self.result = None
        self.remaining = len(self.quantizers)

    def forward(
        self, normalized: Tensor, *, dynamic: bool, quant_before_norm: bool,
    ) -> Tensor:
        if self.raw is None or self.remaining <= 0:
            raise RuntimeError(f"{self.name} quantizer called without its RMSNorm input")
        if self.result is None:
            if self.collect:
                maximum = self.raw.float().abs().amax()
                self.maximum = maximum if self.maximum is None else torch.maximum(
                    self.maximum, maximum,
                )
            self.result = normalized
            if dynamic and not quant_before_norm:
                scale = token_scale(normalized, self.qmin, self.qmax)
                self.result = quantize_dequantize(
                    normalized, scale, self.qmin, self.qmax,
                ).to(normalized.dtype)
            elif dynamic or self.scale is not None:
                scale = token_scale(self.raw, self.qmin, self.qmax) if dynamic else self.scale
                assert scale is not None
                self.result = swapped_activation(
                    self.raw, scale, self.norm.variance_epsilon, self.qmin, self.qmax,
                )
        output = self.result
        self.remaining -= 1
        if self.remaining == 0:
            self.raw = None
            self.result = None
        return output

    def finish_calibration(self) -> None:
        if self.maximum is None or not torch.isfinite(self.maximum).item():
            raise RuntimeError(f"{self.name} did not observe finite calibration data")
        self.scale = (self.maximum * (2.0 / (self.qmax - self.qmin))).clamp_min(
            self.scale_floor,
        )
        self.maximum = None
        self.collect = False


@contextmanager
def activation_graph(
    sites: list[Site], *, dynamic: bool = False, quant_before_norm: bool = True,
) -> Iterator[None]:
    with ExitStack() as stack:
        for site in sites:
            handle = site.norm.register_forward_pre_hook(site.capture)
            stack.callback(handle.remove)
            forward = partial(site.forward, dynamic=dynamic, quant_before_norm=quant_before_norm)
            for quantizer in site.quantizers:
                stack.enter_context(patch.object(quantizer, "forward", forward))
        yield


@torch.inference_mode()
def calibrate(
    sites: list[Site], batches: Iterable, forward: Callable, passes: int,
) -> None:
    if not sites or passes < 2:
        raise ValueError("calibration requires target sites and at least two passes")
    for _ in range(passes):
        for site in sites:
            site.collect = True
        for batch in batches:
            forward(batch)
        for site in sites:
            site.finish_calibration()


def llama_sites(model: nn.Module, recipe: str) -> list[Site]:
    sites = []
    for index, block in enumerate(model.model.layers):
        targets = (
            ("input_layernorm", (block.self_attn.q_proj, block.self_attn.k_proj,
                                  block.self_attn.v_proj)),
            ("post_attention_layernorm", (block.mlp.gate_proj, block.mlp.up_proj)),
        )
        for norm_name, projections in targets:
            name = f"model.layers.{index}.{norm_name}"
            norm = getattr(block, norm_name)
            if not torch.all(norm.weight == 1).item():
                raise ValueError(f"{name} must have gamma folded before quantization")
            if recipe == "quark":
                quantizers = tuple(proj._input_quantizer for proj in projections)
                for quantizer in quantizers:
                    if (quantizer.quant_spec.is_dynamic or
                            not quantizer.quant_spec.symmetric or
                            quantizer.scale.numel() != 1 or
                            quantizer.zero_point.count_nonzero().item()):
                        raise ValueError(f"{name} requires static symmetric per-tensor INT8")
                    if (quantizer.quant_min, quantizer.quant_max) != (-128, 127):
                        raise ValueError(f"{name} is not using signed INT8")
                sites.append(Site(
                    name, norm, quantizers, -128, 127, torch.finfo(torch.float32).eps,
                ))
            elif recipe == "prefixquant":
                quantizer = norm.output_quantizer
                if (quantizer.mode != "static" or quantizer.asym or
                        quantizer.scale.numel() != 1 or quantizer.zero_point is not None or
                        (quantizer.qmin, quantizer.qmax) != (-8, 7)):
                    raise ValueError(f"{name} requires static symmetric per-tensor INT4")
                sites.append(Site(name, norm, (quantizer,), -8, 7, 1e-4))
            else:
                raise ValueError(f"unknown recipe {recipe}")
    return sites
