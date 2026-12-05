"""Use low-bit fused LayerNorm projections during fixed-batch OPT decode."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal, cast

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from layers.fused_layernorm_linear import (
    LayerNormLinearWeight,
    fused_layernorm_linear,
    make_workspace,
)
from layers.fused_rmsnorm_linear_w4a4 import pack_weight
from layers.fused_rmsnorm_linear_w8a8 import pack_w8a8_weight
from models.fused_rmsnorm_linear_w8a8.llama_decode import checkpoint_reader

DecoderState = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
DecoderForward = Callable[[DecoderState], DecoderState]


class VllmOPTDecode:
    """Carry the FFN output and residual into the next layer's fused QKV."""

    def __init__(self, model: torch.nn.Module, checkpoint: Path, bits: Literal[4, 8]) -> None:
        self.layers = list(model.model.decoder.layers)
        self.batch = 0
        self.fused_layer_calls = 0
        self.native = [layer.forward for layer in self.layers]
        self.projections = []
        self.wrapped = []
        self.workspaces: dict[int, tuple[tuple[torch.Tensor, torch.Tensor], ...]] = {}
        pack = pack_weight if bits == 4 else pack_w8a8_weight
        with checkpoint_reader(checkpoint) as read:
            for index, layer in enumerate(self.layers):
                if not layer.do_layer_norm_before:
                    raise ValueError("Expected a pre-LayerNorm OPT layer")
                for linear in (layer.self_attn.qkv_proj, layer.fc1, layer.self_attn.out_proj,
                               layer.fc2):
                    class_name = type(linear.scheme.kernel).__name__
                    if bits == 4:
                        if class_name != "HummingLinearKernel" or str(linear.humming_metas[""].a_dtype) != "int4":
                            raise RuntimeError("Expected native Humming INT4")
                    elif class_name != "CutlassInt8ScaledMMLinearKernel":
                        raise RuntimeError("Expected native CUTLASS INT8")
                device = layer.self_attn_layer_norm.weight.device

                def load_projection(names: tuple[str, ...]) -> LayerNormLinearWeight:
                    scales, offsets, codes = [], [], []
                    for name in names:
                        base = f"model.decoder.layers.{index}.{name}."
                        if bits == 4:
                            packed = read(base + "weight_packed").to(device)
                            shape = torch.Size(read(base + "weight_shape").tolist())
                            codes.append(unpack_from_int32(packed, 4, shape))
                        else:
                            codes.append(read(base + "weight").to(device))
                        scales.append(read(base + "weight_scale").flatten().to(device, torch.float32))
                        offsets.append(read(base + "bias").to(device, torch.float32))
                    joined = torch.cat(codes)
                    return LayerNormLinearWeight(
                        pack(joined), torch.cat(scales), joined.sum(-1, dtype=torch.int32),
                        torch.cat(offsets), bits,
                    )

                qkv = load_projection(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"))
                fc1 = load_projection(("fc1",))
                self.projections.append((qkv, fc1))
                self.wrapped.append(self.wrap(
                    layer, self.native[index], qkv, fc1, index + 1 == len(self.layers),
                ))

    def set_batch(self, batch: int) -> None:
        if batch and batch not in self.workspaces:
            qkv, fc1 = self.projections[0]
            example = qkv.scales.new_empty((batch, 0))
            # Layers run sequentially on one stream with the same projection shapes.
            self.workspaces[batch] = (make_workspace(example, qkv, 4),
                                      make_workspace(example, fc1, 2))
        self.batch = batch
        for layer, forward in zip(self.layers, self.wrapped if batch else self.native, strict=True):
            layer.forward = forward

    def wrap(
        self, layer: torch.nn.Module, original: DecoderForward,
        qkv: LayerNormLinearWeight, fc1: LayerNormLinearWeight, last: bool,
    ) -> DecoderForward:
        attention = layer.self_attn
        qkv_eps = layer.self_attn_layer_norm.eps
        fc1_eps = layer.final_layer_norm.eps

        def forward(hidden_states: DecoderState) -> DecoderState:
            if isinstance(hidden_states, tuple):
                hidden, residual = hidden_states
            else:
                hidden, residual = hidden_states, None
            if hidden.size(0) != self.batch:
                return original(hidden)
            self.fused_layer_calls += 1
            qkv_workspace, fc1_workspace = self.workspaces[self.batch]
            projected = fused_layernorm_linear(
                hidden, qkv, residual=residual, eps=qkv_eps, split_k=4, workspace=qkv_workspace,
            )
            if residual is None:
                attention_input = cast(torch.Tensor, projected)
                residual = hidden
            else:
                attention_input, residual = cast(tuple[torch.Tensor, torch.Tensor], projected)
            q, k, v = attention_input.chunk(3, dim=-1)
            attended, _ = attention.out_proj(attention.attn(q, k, v))
            intermediate, residual = cast(tuple[torch.Tensor, torch.Tensor], fused_layernorm_linear(
                attended, fc1, residual=residual, eps=fc1_eps, split_k=2, workspace=fc1_workspace,
            ))
            output, _ = layer.fc2(layer.activation_fn(intermediate))
            if last:
                return output + residual
            return output, residual

        return forward
