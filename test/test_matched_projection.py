"""Run after building the matched_off library on RTX 3090."""
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or "NONL_MATCHED_LIBRARY" not in os.environ,
                    reason="requires matched_off CUDA build")
@pytest.mark.parametrize("bits", [4, 8])
@torch.inference_mode()
def test_projection(bits: int) -> None:
    from benchmark.inference_breakdown.matched_off.linear import Projection
    from benchmark.inference_breakdown.packed import load_backend

    backend = load_backend(Path.home()/"workspace/QuaRot",
                           Path("/tmp/nonl-quarot-breakdown-build"))[0] if bits == 4 else None
    for k in (4096, 14336, 16384):
        layer = torch.nn.Linear(k, 256, device="cuda", dtype=torch.half)
        proj = Projection([layer], bits, backend)

        def ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            s = x.float().abs().amax(1, keepdim=True).clamp_min(1e-12)/(2**(bits-1)-1)
            return (x.float()/s).round(), s

        w, sw = ref(layer.weight)
        for m in (1, 512):
            x = torch.randn(m, k, device="cuda", dtype=torch.half)
            a, sa = ref(x)
            expected = ((a@w.T)*sa*sw.T+layer.bias).half()
            actual = proj(x, lambda _: None)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
