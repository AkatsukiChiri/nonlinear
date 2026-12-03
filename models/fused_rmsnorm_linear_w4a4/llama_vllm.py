"""Replace the two RMSNorm projections during fixed-batch vLLM Llama decode."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from layers.fused_rmsnorm_linear_w4a4 import fused_w4a4, pack_weight
from layers.fused_rmsnorm_linear_w4a4 import make_workspace as make_w4a4_workspace
from layers.fused_rmsnorm_linear_w8a8 import fused_w8a8, pack_w8a8_weight
from layers.fused_rmsnorm_linear_w8a8 import make_workspace as make_w8a8_workspace
from models.fused_rmsnorm_linear_w8a8.llama_decode import checkpoint_reader

LayerForward = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]
]


@dataclass
class Projection:
    packed: torch.Tensor
    scales: torch.Tensor
    eps: float
    split: int
    fused: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(
        self, x: torch.Tensor, residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.fused(
            x, self.packed, self.scales, residual=residual, eps=self.eps,
            split_k=self.split, workspace=self.workspace,
        )
        if residual is None:
            return result, x
        return result


class VllmQuantizedDecode:
    """Run native prefill and replace both norm projections during decode."""

    def __init__(self, model: torch.nn.Module, checkpoint: Path, bits: int) -> None:
        self.layers = list(model.model.layers)
        self.batch = 0
        self.fused_layer_calls = 0
        self.projections = []
        self.native = [layer.forward for layer in self.layers]
        self.wrapped = []
        eps = model.config.rms_norm_eps
        pack = pack_weight if bits == 4 else pack_w8a8_weight
        fused = fused_w4a4 if bits == 4 else fused_w8a8
        self.make_workspace = make_w4a4_workspace if bits == 4 else make_w8a8_workspace

        with checkpoint_reader(checkpoint) as read:
            for index, layer in enumerate(self.layers):
                prefix = f"model.layers.{index}."
                device = layer.input_layernorm.weight.device

                def projection(names: tuple[str, ...], split: int) -> Projection:
                    codes = []
                    scales = []
                    for name in names:
                        weight = prefix + name + ".weight"
                        if bits == 4:
                            shape = torch.Size(read(weight + "_shape").tolist())
                            stored = read(weight + "_packed").to(device)
                            codes.append(unpack_from_int32(stored, 4, shape))
                        else:
                            codes.append(read(weight).to(device))
                        scales.append(read(weight + "_scale").flatten().to(device, torch.float32))
                    return Projection(pack(torch.cat(codes)), torch.cat(scales), eps, split, fused)

                qkv = projection(("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), 4)
                gate_up = projection(("mlp.gate_proj", "mlp.up_proj"), 2 if bits == 4 else 5)
                for module in (layer.self_attn.qkv_proj, layer.mlp.gate_up_proj,
                               layer.self_attn.o_proj, layer.mlp.down_proj):
                    if bits == 4:
                        dtype = str(module.humming_metas[""].a_dtype)
                        if dtype != "int4":
                            raise RuntimeError(f"Expected Humming INT4 activations, got {dtype}")
                    elif type(module.scheme.kernel).__name__ != "CutlassInt8ScaledMMLinearKernel":
                        raise RuntimeError(f"Expected CUTLASS INT8, got {module.scheme.kernel}")
                self.projections.append((qkv, gate_up))
                self.wrapped.append(self.wrap(layer, self.native[index], qkv, gate_up))
        self.batch_workspaces: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def set_batch(self, batch: int) -> None:
        if batch and batch not in self.batch_workspaces:
            workspaces = []
            for pair in self.projections:
                for projection in pair:
                    # Only the token count and device determine the workspace layout.
                    example = torch.empty((batch, 0), device=projection.packed.device)
                    workspaces.append(self.make_workspace(example, projection.packed, projection.split))
            self.batch_workspaces[batch] = workspaces
        if batch:
            projections = (projection for pair in self.projections for projection in pair)
            for projection, workspace in zip(projections, self.batch_workspaces[batch], strict=True):
                projection.workspace = workspace
        self.batch = batch
        for layer, forward in zip(self.layers, self.wrapped if batch else self.native, strict=True):
            layer.forward = forward

    def wrap(
        self, layer: torch.nn.Module, original: LayerForward,
        qkv: Projection, gate_up: Projection,
    ) -> LayerForward:
        attention, mlp = layer.self_attn, layer.mlp
        qkv_sizes = (attention.q_size, attention.kv_size, attention.kv_size)

        def forward(
            positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # The benchmark schedules one full prefill and fixed-size decode steps.
            if hidden_states.size(0) != self.batch:
                return original(positions, hidden_states, residual)
            self.fused_layer_calls += 1
            projected, residual = qkv(hidden_states, residual)
            q, k, v = projected.split(qkv_sizes, dim=-1)
            q, k = attention.rotary_emb(positions, q, k)
            hidden, _ = attention.o_proj(attention.attn(q, k, v))
            projected, residual = gate_up(hidden, residual)
            hidden, _ = mlp.down_proj(mlp.act_fn(projected))
            return hidden, residual

        return forward
