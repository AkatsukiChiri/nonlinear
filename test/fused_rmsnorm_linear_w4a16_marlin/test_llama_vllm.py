"""Contract checks for the fixed-batch vLLM decode adapter."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.fused_rmsnorm_linear_w4a16_marlin.llama_vllm import FixedBatchLlamaDecode


def test_fixed_batch_decode_guards_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    forward_context = pytest.importorskip("vllm.forward_context")
    metadata = SimpleNamespace(num_prefill_tokens=8, num_decode_tokens=0)
    monkeypatch.setattr(
        forward_context, "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )
    output = torch.empty(0, device="cuda")

    def original() -> torch.Tensor:
        return output

    packed_layer = SimpleNamespace(qweight=output)
    monkeypatch.setattr(
        FixedBatchLlamaDecode, "_pack_layers",
        lambda self, model, checkpoint: [(packed_layer, packed_layer)],
    )
    decoder = SimpleNamespace(forward=original, self_attn=None, mlp=None)
    model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4096, num_key_value_heads=8, intermediate_size=14336),
        model=SimpleNamespace(layers=[decoder]),
        forward=original,
    )
    adapter = FixedBatchLlamaDecode(model, Path("."), batch=2)
    adapter.enabled = True
    assert model.forward() is output
    assert adapter.prefill_calls == 1
    metadata.num_decode_tokens = 2
    with pytest.raises(RuntimeError, match="pure decode"):
        model.forward()
    metadata.num_prefill_tokens = 0
    metadata.num_decode_tokens = 1
    with pytest.raises(RuntimeError, match="fixed BS=2"):
        model.forward()
    metadata.num_decode_tokens = 2
    assert model.forward() is output
    assert model.forward() is output
    assert adapter.decode_calls == 2
    with torch.cuda.stream(torch.cuda.Stream()):
        with pytest.raises(RuntimeError, match="different CUDA stream"):
            model.forward()
    with adapter._lock:
        with pytest.raises(RuntimeError, match="Concurrent forwards"):
            model.forward()
    adapter.enabled = False
    assert model.forward is original
    assert decoder.forward is original
