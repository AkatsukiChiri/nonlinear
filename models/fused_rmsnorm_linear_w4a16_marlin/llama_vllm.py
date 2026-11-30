"""Fixed-batch decode integration for single-device vLLM 0.8.5 Llama."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from safetensors import safe_open

from layers.fused_rmsnorm_linear_w4a16_marlin.layer import FusedRMSNormLinearW4A16Marlin

LayerPair = tuple[FusedRMSNormLinearW4A16Marlin, FusedRMSNormLinearW4A16Marlin]
ActivationObserver = Callable[
    [int, str, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor], None
]


class FixedBatchLlamaDecode:
    """Own fixed-BS packs and scratch for one Llama instance and one CUDA stream."""

    def __init__(self, model: Any, checkpoint: Path, batch: int) -> None:
        if not 1 <= batch <= 4:
            raise ValueError("Llama decode prototype supports a fixed BS between 1 and 4")
        config = model.config
        if (config.hidden_size, config.num_key_value_heads, config.intermediate_size) != (
            4096, 8, 14336,
        ) or getattr(config, "attention_bias", False) or getattr(config, "mlp_bias", False):
            raise ValueError("Expected bias-free Llama 3.1 8B")
        self.batch = batch
        self._enabled = False
        self.observer: ActivationObserver | None = None
        self.prefill_calls = 0
        self.decode_calls = 0
        self.first_layer_without_residual = 0
        self._active = False
        self._stream: torch.cuda.Stream | None = None
        self._lock = Lock()
        self.layers = self._pack_layers(model, checkpoint)
        self.model = model
        self.decoder_layers = list(model.model.layers)
        self._baseline_model = model.forward
        self._fused_model = self._wrap_model(model.forward)
        self._baseline_decoders = [layer.forward for layer in self.decoder_layers]
        self._fused_decoders = [
            self._wrap_decoder(i, decoder, pair)
            for i, (decoder, pair) in enumerate(zip(self.decoder_layers, self.layers))
        ]

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._enabled == enabled:
                return
            forwards = self._fused_decoders if enabled else self._baseline_decoders
            for decoder, forward in zip(self.decoder_layers, forwards):
                decoder.forward = forward
            self.model.forward = self._fused_model if enabled else self._baseline_model
            self._enabled = enabled

    def extra_storage(self) -> dict[str, int]:
        """Additional bytes held by the prototype while retaining native weights."""
        def size(names: tuple[str, ...]) -> int:
            return sum(
                getattr(layer, name).nbytes
                for pair in self.layers for layer in pair for name in names
            )

        return {
            "packed_weights_and_metadata_bytes": size(("qweight", "zeros", "scales")),
            "workspace_and_locks_bytes": size(("workspace", "locks")),
        }

    def _pack_layers(self, model: Any, checkpoint: Path) -> list[LayerPair]:
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
        weight_map = index["weight_map"]
        device = model.model.layers[0].input_layernorm.weight.device
        packed = []
        with ExitStack() as stack:
            shards = {
                shard: stack.enter_context(
                    safe_open(checkpoint / shard, framework="pt", device="cpu")
                )
                for shard in set(weight_map.values())
            }

            def load(prefix: str, names: tuple[str, ...], kind: str) -> torch.Tensor:
                keys = [f"{prefix}{name}.{kind}" for name in names]
                return torch.cat(
                    [shards[weight_map[key]].get_tensor(key).to(device) for key in keys],
                    dim=1,
                )

            for i, decoder in enumerate(model.model.layers):
                prefix = f"model.layers.{i}."

                def pack(
                    names: tuple[str, ...], norm: torch.nn.Module, stripe: int,
                ) -> FusedRMSNormLinearW4A16Marlin:
                    qweight, qzeros, scales = (
                        load(prefix, names, kind) for kind in ("qweight", "qzeros", "scales")
                    )
                    return FusedRMSNormLinearW4A16Marlin(
                        qweight, qzeros, scales, norm.weight, norm.variance_epsilon,
                        stripe_n=stripe, dynamic_batch=self.batch,
                    )

                packed.append((
                    pack(
                        ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                        decoder.input_layernorm, 64,
                    ),
                    pack(("mlp.gate_proj", "mlp.up_proj"), decoder.post_attention_layernorm, 128),
                ))
        return packed

    def _wrap_model(self, original: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        from vllm.forward_context import get_forward_context

        def forward(*args: Any, **kwargs: Any) -> torch.Tensor:
            if not self._lock.acquire(blocking=False):
                raise RuntimeError("Concurrent forwards on the prototype are unsupported")
            try:
                if self.enabled:
                    metadata = get_forward_context().attn_metadata
                    if metadata is None:
                        raise RuntimeError("Expected vLLM V0 attention metadata")
                    if metadata.num_decode_tokens:
                        if metadata.num_prefill_tokens or metadata.num_decode_tokens != self.batch:
                            raise RuntimeError(f"Expected pure decode with fixed BS={self.batch}")
                        stream = torch.cuda.current_stream(self.layers[0][0].qweight.device)
                        if self._stream is None:
                            self._stream = stream
                        if stream != self._stream:
                            raise RuntimeError("Decode workspace belongs to a different CUDA stream")
                        self.decode_calls += 1
                        self._active = True
                    else:
                        self.prefill_calls += 1
                return original(*args, **kwargs)
            finally:
                self._active = False
                self._lock.release()

        return forward

    def _wrap_decoder(
        self, index: int, decoder: Any, pair: LayerPair,
    ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        original = decoder.forward
        attention = decoder.self_attn
        mlp = decoder.mlp
        qkv_layer, gate_layer = pair

        def forward(
            positions: torch.Tensor, hidden_states: torch.Tensor,
            residual: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if not self._active:
                return original(positions, hidden_states, residual)

            skip = residual
            if skip is None:
                if index != 0:
                    raise RuntimeError("Only decoder layer zero may enter without residual")
                self.first_layer_without_residual += 1
                qkv, residual = qkv_layer(hidden_states), hidden_states
            else:
                qkv, residual = qkv_layer(hidden_states, skip)
            if self.observer is not None:
                self.observer(index, "qkv", hidden_states, skip, qkv, residual)

            q, k, v = qkv.split([attention.q_size, attention.kv_size, attention.kv_size], dim=-1)
            q, k = attention.rotary_emb(positions, q, k)
            hidden_states, _ = attention.o_proj(attention.attn(q, k, v))

            skip = residual
            gate_up, residual = gate_layer(hidden_states, skip)
            if self.observer is not None:
                self.observer(index, "gate_up", hidden_states, skip, gate_up, residual)
            hidden_states, _ = mlp.down_proj(mlp.act_fn(gate_up))
            return hidden_states, residual

        return forward
