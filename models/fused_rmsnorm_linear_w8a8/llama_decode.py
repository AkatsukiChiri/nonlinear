"""Connect the online W8A8 kernel and a PyTorch reference to Llama decode."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from layers.fused_rmsnorm_linear_w8a8 import (
    CompactW8A8Weight,
    compact_w8a8_weight,
    fused_w8a8,
    make_workspace,
    pack_w8a8_weight,
)

ProjectionCall = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]


@contextmanager
def checkpoint_reader(checkpoint: Path) -> Iterator[Callable[[str], torch.Tensor]]:
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(checkpoint / name, framework="pt", device="cpu"))
            for name in set(weight_map.values())
        }

        def read(name: str) -> torch.Tensor:
            return shards[weight_map[name]].get_tensor(name)

        yield read


class TorchInt8Linear(torch.nn.Module):
    """PyTorch eager per-token quantization and CUDA INT8 matrix multiply."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("codes", codes.T)
        self.register_buffer("scales", scales.reshape(1, -1).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1, x.shape[-1]).float()
        amax = x_flat.abs().amax(dim=-1, keepdim=True)
        scales = torch.where(amax > 0, amax / 127.0, 1.0)
        codes = (x_flat / scales).round().clamp(-128, 127).to(torch.int8)
        rows = codes.size(0)
        if rows < 17:
            # CUDA torch._int_mm in PyTorch 2.6 requires more than 16 rows.
            codes = torch.nn.functional.pad(codes, (0, 0, 0, 17 - rows))
        dots = torch._int_mm(codes, self.codes)[:rows]
        return (dots.float() * scales * self.scales).to(x.dtype).reshape(
            *x.shape[:-1], self.codes.size(1),
        )


def load_torch_llama(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    """Load the INT8 checkpoint into Hugging Face Llama with PyTorch SDPA."""
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM, LlamaRotaryEmbedding

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    state = {}
    with checkpoint_reader(checkpoint) as read:
        for name, module in list(model.named_modules()):
            if isinstance(module, torch.nn.Linear) and name != "lm_head":
                codes = read(f"{name}.weight").to(device)
                scales = read(f"{name}.weight_scale").to(device)
                if codes.dtype != torch.int8 or module.bias is not None:
                    raise ValueError(f"Expected a bias-free INT8 projection for {name}")
                model.set_submodule(name, TorchInt8Linear(codes, scales))
            elif isinstance(module, torch.nn.Embedding) or name == "lm_head" or (
                name.endswith("layernorm") or name == "model.norm"
            ):
                state[f"{name}.weight"] = read(f"{name}.weight").to(device, dtype=torch.float16)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected or any(not name.endswith((".codes", ".scales")) for name in missing):
        raise RuntimeError(f"Unmapped Llama parameters: {missing}, {unexpected}")
    model.model.rotary_emb = LlamaRotaryEmbedding(config, device=device)
    return model.eval()


class FusedProjection:
    def __init__(
        self, folded: torch.Tensor, eps: float, splits: int, use_compact: bool,
        *, keep_reference_codes: bool = False,
    ) -> None:
        self.scales = (folded.abs().amax(dim=1) * (2 / 255)).clamp_min_(1e-8)
        codes = (folded / self.scales[:, None]).round().clamp(-128, 127).to(torch.int8)
        self.reference_codes = codes if keep_reference_codes else None
        self.weight: torch.Tensor | CompactW8A8Weight = pack_w8a8_weight(codes)
        self.compact = False
        if use_compact:
            compact = compact_w8a8_weight(codes)
            if compact.payload.nbytes + compact.offsets.nbytes <= codes.nbytes * 0.75:
                self.weight = compact
                self.compact = True
        self.eps = eps
        self.splits = splits

    def prepare(self, x: torch.Tensor) -> ProjectionCall:
        workspace = make_workspace(x, self.weight, self.splits)
        return partial(
            fused_w8a8, weight=self.weight, weight_scale=self.scales,
            eps=self.eps, split_k=self.splits, workspace=workspace,
        )

    def bytes(self) -> int:
        if isinstance(self.weight, CompactW8A8Weight):
            return self.weight.payload.nbytes + self.weight.offsets.nbytes + self.scales.nbytes
        return self.weight.nbytes + self.scales.nbytes


class VllmW8A8Decode:
    """Use native vLLM prefill and optionally fuse both projections in every decode layer."""

    def __init__(
        self, model: Any, checkpoint: Path, max_batch: int, *, keep_reference_codes: bool = False,
    ) -> None:
        self.decode_calls = 0
        self.batch = 0
        self.expected_batch = 0
        self.fuse_residual = True
        self._stream: torch.cuda.Stream | None = None
        self.projections: list[tuple[FusedProjection, FusedProjection]] = []
        self.layers = list(model.model.layers)
        device = self.layers[0].input_layernorm.weight.device
        self._example = torch.empty(
            (max_batch, model.config.hidden_size), device=device, dtype=torch.float16,
        )
        self._prepared: dict[int, list[tuple[ProjectionCall, ProjectionCall]]] = {}
        self._active_projections: list[tuple[ProjectionCall, ProjectionCall]] = []
        self._native_forward = model.forward
        self._native_layers = [decoder.forward for decoder in self.layers]
        self.model = model

        with checkpoint_reader(checkpoint) as read:
            for index in range(len(self.layers)):
                prefix = f"model.layers.{index}."

                def pack(names: tuple[str, ...], norm: str, splits: int) -> FusedProjection:
                    gamma = read(f"{prefix}{norm}").to(device, dtype=torch.float32)
                    matrices = []
                    for name in names:
                        weight = read(f"{prefix}{name}.weight").to(device, dtype=torch.float32)
                        scales = read(f"{prefix}{name}.weight_scale").to(device, dtype=torch.float32)
                        matrices.append(weight * scales * gamma)
                    return FusedProjection(
                        torch.cat(matrices), model.config.rms_norm_eps, splits, use_compact=True,
                        keep_reference_codes=keep_reference_codes,
                    )

                self.projections.append((
                    pack(tuple(f"self_attn.{p}_proj" for p in ("q", "k", "v")),
                         "input_layernorm.weight", 4),
                    pack(("mlp.gate_proj", "mlp.up_proj"), "post_attention_layernorm.weight", 5),
                ))
        self._fused_layers = [
            self._wrap_decoder(index, layer, original)
            for index, (layer, original) in enumerate(zip(self.layers, self._native_layers))
        ]

    def set_enabled(
        self, enabled: bool, batch: int, *, fuse_residual: bool = True,
        projections: list[tuple[ProjectionCall, ProjectionCall]] | None = None,
    ) -> None:
        if projections is not None and (not enabled or len(projections) != len(self.layers)):
            raise ValueError("An enabled decode needs one projection pair per layer")
        if enabled and projections is None and batch not in self._prepared:
            self._prepared[batch] = [
                (qkv.prepare(self._example[:batch]), gate.prepare(self._example[:batch]))
                for qkv, gate in self.projections
            ]
        self._active_projections = projections if projections is not None else (
            self._prepared[batch] if enabled else []
        )
        self.expected_batch = batch
        self.fuse_residual = fuse_residual
        self.model.forward = self._forward if enabled else self._native_forward
        forwards = self._fused_layers if enabled else self._native_layers
        for decoder, forward in zip(self.layers, forwards):
            decoder.forward = forward

    def _forward(self, *args: Any, **kwargs: Any) -> Any:
        from vllm.forward_context import get_forward_context

        metadata = get_forward_context().attn_metadata
        if metadata is not None and metadata.num_decode_tokens:
            if metadata.num_prefill_tokens or metadata.num_decode_tokens != self.expected_batch:
                raise RuntimeError("Expected a pure decode step with the requested batch size")
            stream = torch.cuda.current_stream(self._example.device)
            if self._stream is None:
                self._stream = stream
            if self._stream != stream:
                raise RuntimeError("The split-K workspace belongs to a different CUDA stream")
            self.batch = metadata.num_decode_tokens
            self.decode_calls += 1
        try:
            return self._native_forward(*args, **kwargs)
        finally:
            self.batch = 0

    def _wrap_decoder(
        self, index: int, decoder: Any, original: Callable[..., Any],
    ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        attention = decoder.self_attn
        mlp = decoder.mlp
        dims = [attention.q_size, attention.kv_size, attention.kv_size]

        def forward(
            positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not self.batch:
                return original(positions, hidden_states, residual)
            qkv_proj, gate_proj = self._active_projections[index]
            if residual is None:
                residual = hidden_states
                qkv = qkv_proj(hidden_states)
            elif self.fuse_residual:
                qkv, residual = qkv_proj(hidden_states, residual=residual)
            else:
                residual = hidden_states + residual
                qkv = qkv_proj(residual)
            q, k, v = qkv.split(dims, dim=-1)
            q, k = attention.rotary_emb(positions, q, k)
            attention_out, _ = attention.o_proj(attention.attn(q, k, v))
            if self.fuse_residual:
                gate_up, residual = gate_proj(attention_out, residual=residual)
            else:
                residual = attention_out + residual
                gate_up = gate_proj(residual)
            hidden, _ = mlp.down_proj(mlp.act_fn(gate_up))
            return hidden, residual

        return forward
