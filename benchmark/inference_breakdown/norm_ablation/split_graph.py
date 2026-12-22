"""Capture Llama decode segments between standalone eager RMSNorm calls."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from benchmark.inference_breakdown.norm_ablation.graph_run import (
    INPUT_TOKENS, OUTPUT_TOKENS, StaticDecoder,
)


class SplitGraphDecoder(StaticDecoder):
    """One graph for each non-Norm segment, with matched boundaries for ablations."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__(model)
        self.segments: list[torch.cuda.CUDAGraph] = []
        self.boundaries: list[tuple[nn.Module, torch.Tensor, torch.Tensor]] = []
        self.logits: torch.Tensor | None = None

    def capture(self, ids: torch.Tensor) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.prepare(ids)
            for _ in range(3):
                super().decode_step()
        torch.cuda.current_stream().wait_stream(stream)
        self.prepare(ids)
        torch.cuda.synchronize()

        def segment(function: Callable[[], Any]) -> Any:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = function()
            graph.replay()
            self.segments.append(graph)
            return result

        def boundary(norm: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
            # All modes use the same static handoff. The actual Norm call
            # remains outside the capture, as does the copy into the buffer.
            buffer = torch.empty_like(hidden)
            assert not torch.cuda.is_current_stream_capturing()
            buffer.copy_(norm(hidden))
            self.boundaries.append((norm, hidden, buffer))
            return buffer

        backbone = self.model.model

        def start() -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
            hidden = backbone.embed_tokens(self.token)
            mask = backbone._update_causal_mask(
                None, hidden, self.position, self.cache, False,
            )
            rope = backbone.rotary_emb(hidden, self.position.unsqueeze(0))
            return hidden, mask, rope

        hidden, mask, rope = segment(start)
        for layer in backbone.layers:
            residual = hidden
            normalized = boundary(layer.input_layernorm, hidden)

            def attention() -> torch.Tensor:
                result, _ = layer.self_attn(
                    hidden_states=normalized, position_embeddings=rope,
                    attention_mask=mask, past_key_value=self.cache,
                    cache_position=self.position,
                )
                return residual + result

            hidden = segment(attention)
            residual = hidden
            normalized = boundary(layer.post_attention_layernorm, hidden)

            def mlp() -> torch.Tensor:
                return residual + layer.mlp(normalized)

            hidden = segment(mlp)

        normalized = boundary(backbone.norm, hidden)

        def finish() -> torch.Tensor:
            logits = self.model.lm_head(normalized)
            self.token.copy_(self.select(logits))
            self.generated.index_copy_(1, self.position - INPUT_TOKENS + 1, self.token)
            self.position.add_(1)
            return logits

        self.logits = segment(finish)
        torch.cuda.synchronize()
        assert len(self.boundaries) == 65 and len(self.segments) == 66

    def decode_step(self) -> torch.Tensor:
        assert self.logits is not None
        self.segments[0].replay()
        for (norm, hidden, buffer), graph in zip(
            self.boundaries, self.segments[1:], strict=True,
        ):
            buffer.copy_(norm(hidden))
            graph.replay()
        return self.logits

    def request(self, ids: torch.Tensor, diagnostic: bool = False) -> dict[str, Any]:
        result = super().request(ids, diagnostic)
        steps = OUTPUT_TOKENS - 1
        result["graph_replays"] = steps  # decode steps; see segment_replays
        result["segment_replays"] = len(self.segments) * steps
        result["eager_norm_boundaries"] = len(self.boundaries) * steps
        return result
