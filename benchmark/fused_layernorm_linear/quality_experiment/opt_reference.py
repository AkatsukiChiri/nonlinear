"""Controlled PyTorch and CUDA decode paths for the OPT precision comparison."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from compressed_tensors.compressors.quantized_compressors.pack_quantized import (
    unpack_from_int32,
)
from transformers.cache_utils import DynamicCache

from layers.fused_layernorm_linear import (
    LayerNormLinearWeight,
    fused_layernorm_linear,
    make_workspace,
)
from layers.fused_rmsnorm_linear_w4a4 import pack_weight
from layers.fused_rmsnorm_linear_w8a8 import pack_w8a8_weight
from models.fused_rmsnorm_linear_w8a8.llama_decode import checkpoint_reader

Mode = Literal["norm_quant", "fake", "kernel", "static"]


def quantize(x: torch.Tensor, bits: Literal[4, 8]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 integer-valued codes and the actual per-token scale."""
    values = x.float()
    scale = values.abs().amax(-1, keepdim=True) * (2 / ((1 << bits) - 1))
    if bits == 4:
        scale = scale.clamp(1e-4, 1e4)
    else:
        scale = torch.where(scale > 0, scale, 1)
    maximum = (1 << (bits - 1)) - 1
    return (values / scale).round().clamp(-maximum - 1, maximum), scale


@dataclass
class Projection:
    weight: torch.Tensor
    bias: torch.Tensor
    bits: Literal[4, 8]
    prepared: LayerNormLinearWeight | None = None
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None
    split: int = 1

    def qdq(self, x: torch.Tensor) -> torch.Tensor:
        codes, scale = quantize(x, self.bits)
        return codes * scale

    def linear(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return F.linear(x.float(), self.weight, self.bias).to(dtype)

    def plain(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.qdq(x), x.dtype)

    def normalized(self, x: torch.Tensor, eps: float, mode: Mode) -> torch.Tensor:
        shape = (x.size(-1),)
        if mode == "norm_quant":
            activation = self.qdq(F.layer_norm(x.float(), shape, eps=eps))
        else:
            activation = F.layer_norm(self.qdq(x), shape, eps=eps)
        return self.linear(activation, x.dtype)

    def fuse(
        self, x: torch.Tensor, residual: torch.Tensor | None, eps: float, debug: bool,
    ) -> Any:
        if self.prepared is None:
            raise RuntimeError("Missing fused weights")
        return fused_layernorm_linear(
            x, self.prepared, residual=residual, eps=eps, split_k=self.split,
            workspace=self.workspace, return_integer=debug,
        )

    def check_same_input(
        self, x: torch.Tensor, result: torch.Tensor, dots: torch.Tensor,
        squares: torch.Tensor, sums: torch.Tensor, eps: float,
    ) -> dict[str, float | int]:
        if self.prepared is None:
            raise RuntimeError("Missing fused weights")
        qx, _ = quantize(x, self.bits)
        qx = qx.reshape(-1, x.size(-1)).int()
        qw = (self.weight / self.prepared.scales[:, None]).round()
        # FP64 exactly represents these integer products and dot sums.
        ref_dots = (qx.double() @ qw.double().T).int()
        torch.testing.assert_close(dots, ref_dots, atol=0, rtol=0)
        torch.testing.assert_close(squares, qx.square().sum(-1, dtype=torch.int32), atol=0, rtol=0)
        torch.testing.assert_close(sums, qx.sum(-1, dtype=torch.int32), atol=0, rtol=0)
        expected = self.normalized(x, eps, "fake")
        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)
        delta = result.float() - expected.float()
        return {
            "elements": delta.numel(), "different": delta.count_nonzero().item(),
            "max_abs": delta.abs().amax().item(),
            "sum_sq": delta.square().sum(dtype=torch.float64).item(),
        }


class QuantizedOPTDecode:
    """Patch only the decoder blocks and use the original OPT model around them."""

    prefill_mode: Mode = "norm_quant"

    def __init__(
        self, model: torch.nn.Module, checkpoint: Path, bits: Literal[4, 8], batch: int,
    ) -> None:
        self.layers = list(model.model.decoder.layers)
        self.native = [layer.forward for layer in self.layers]
        self.mode: Mode = "norm_quant"
        self.capturing = False
        self.audit_step = 0
        self.audit: list[dict[str, Any]] = []
        self.kernel_projections = 0
        self.wrapped = []
        pack = pack_weight if bits == 4 else pack_w8a8_weight
        with checkpoint_reader(checkpoint) as read:
            for index, layer in enumerate(self.layers):
                prefix = f"model.decoder.layers.{index}."
                device = layer.self_attn_layer_norm.weight.device

                def load(names: tuple[str, ...], split: int = 1) -> Projection:
                    codes, scales, biases = [], [], []
                    for name in names:
                        base = prefix + name + "."
                        if bits == 4:
                            shape = torch.Size(read(base + "weight_shape").tolist())
                            stored = read(base + "weight_packed").to(device)
                            codes.append(unpack_from_int32(stored, 4, shape))
                        else:
                            codes.append(read(base + "weight").to(device))
                        scales.append(read(base + "weight_scale").flatten().to(device, torch.float32))
                        biases.append(read(base + "bias").to(device, torch.float32))
                    qweight, scale, bias = torch.cat(codes), torch.cat(scales), torch.cat(biases)
                    prepared = workspace = None
                    if split > 1:
                        prepared = LayerNormLinearWeight(
                            pack(qweight), scale, qweight.sum(-1, dtype=torch.int32), bias, bits,
                        )
                        workspace = make_workspace(scale.new_empty((batch, 0)), prepared, split)
                    return Projection(qweight.float() * scale[:, None], bias, bits,
                                      prepared, workspace, split)

                qkv = load(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), 4)
                fc1 = load(("fc1",), 2)
                out = load(("self_attn.out_proj",))
                fc2 = load(("fc2",))
                self.wrapped.append(partial(self.forward, index, qkv, fc1, out, fc2))

    def install(self) -> None:
        for layer, wrapped in zip(self.layers, self.wrapped, strict=True):
            layer.forward = wrapped

    def restore(self) -> None:
        for layer, native in zip(self.layers, self.native, strict=True):
            layer.forward = native

    def quantize_kv(
        self, index: int, key: torch.Tensor, value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return key, value

    def project(
        self, projection: Projection, hidden: torch.Tensor, residual: torch.Tensor | None,
        eps: float, mode: Mode, label: str, index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mode != "kernel":
            summed = hidden if residual is None else hidden + residual
            return projection.normalized(summed, eps, mode), summed
        self.kernel_projections += 1
        result = projection.fuse(hidden, residual, eps, self.capturing)
        if not self.capturing:
            return (result, hidden) if residual is None else result
        output, *extra = result
        summed = hidden if residual is None else extra[0]
        eager_sum = hidden if residual is None else hidden + residual
        torch.testing.assert_close(summed, eager_sum, atol=0, rtol=0)
        stats = projection.check_same_input(eager_sum, output, *extra[-3:], eps)
        self.audit.append({"step": self.audit_step, "layer": index, "projection": label, **stats})
        return output, summed

    def forward(
        self, index: int, qkv: Projection, fc1: Projection, out: Projection, fc2: Projection,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor], *,
        attention_mask: torch.Tensor | None = None,
        past_key_value: DynamicCache | None = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        layer = self.layers[index]
        hidden, residual = hidden_states if isinstance(hidden_states, tuple) else (hidden_states, None)
        batch, length, width = hidden.shape
        mode = self.prefill_mode if length > 1 else self.mode
        attention_input, residual = self.project(
            qkv, hidden, residual, layer.self_attn_layer_norm.eps, mode, "qkv", index,
        )
        heads, head_dim = layer.self_attn.num_heads, layer.self_attn.head_dim
        q, k, v = (part.reshape(batch, length, heads, head_dim).transpose(1, 2)
                   for part in attention_input.chunk(3, dim=-1))
        k, v = self.quantize_kv(index, k, v)
        if past_key_value is not None:
            k, v = past_key_value.update(k, v, index, {"cache_position": cache_position})
        mask = attention_mask[..., :k.size(-2)] if attention_mask is not None else None
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and length > 1,
        )
        attended = out.plain(attended.transpose(1, 2).contiguous().view(batch, length, width))
        intermediate, residual = self.project(
            fc1, attended, residual, layer.final_layer_norm.eps, mode, "fc1", index,
        )
        output = fc2.plain(layer.activation_fn(intermediate))
        hidden_states = output + residual if index + 1 == len(self.layers) else (output, residual)
        return (hidden_states, past_key_value) if use_cache else (hidden_states,)
