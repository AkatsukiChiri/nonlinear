"""Check numerical agreement for the decomposed inference benchmark norm."""

import pytest
import torch
from torch import nn

from benchmark.inference_breakdown.normalization import decomposed_layer_norm


@pytest.mark.parametrize("shape", [(1, 1, 4096), (1, 128, 4096), (2, 3, 4, 16)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_decomposed_layer_norm(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(42)
    x = torch.randn(shape, device=device, generator=generator).to(dtype)
    normalized_shape = shape[-2:] if len(shape) == 4 else shape[-1:]
    norm = nn.LayerNorm(normalized_shape, device=device, dtype=dtype)
    with torch.no_grad():
        norm.weight.uniform_(0.25, 1.75, generator=generator)
        norm.bias.uniform_(-0.25, 0.25, generator=generator)
        x.reshape(-1, shape[-1])[0].fill_(16)
        actual = decomposed_layer_norm(x, norm)
        expected = norm(x)
    tolerance = 1e-3 if dtype == torch.float16 else 4e-3
    assert actual.dtype == dtype
    assert torch.allclose(actual, expected, atol=tolerance, rtol=tolerance)
