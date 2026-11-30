"""OPT-sized standalone LayerNorm against PyTorch eager."""

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layers.layernorm import prepare_layernorm


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_opt_layernorm_matches_eager(batch: int, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(67)
    x = torch.randn(batch, 4096, device=device, dtype=dtype, generator=generator)
    weight = torch.randn(4096, device=device, dtype=dtype, generator=generator)
    bias = torch.randn(4096, device=device, dtype=dtype, generator=generator)
    launch = prepare_layernorm(weight, bias)
    with torch.inference_mode():
        for input_tensor in (x, x.view(batch, 1, 4096)):
            actual = launch(input_tensor)
            expected = F.layer_norm(input_tensor, (4096,), weight, bias)
            torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)


def test_opt_layernorm_centered_variance_and_unaligned_input() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    storage = torch.empty(4 * 4096 + 1, device="cuda", dtype=torch.float16)
    x = storage[1:].view(4, 4096)
    x[0].zero_()
    x[1].fill_(2**-20)
    x[1, ::2] = 0
    x[2].fill_(60000)
    x[2, 0] = -60000
    x[3].fill_(4096)
    x[3, ::17] = 4100
    weight = torch.ones(4096, device=x.device, dtype=x.dtype)
    bias = torch.zeros_like(weight)
    launch = prepare_layernorm(weight, bias)
    torch.testing.assert_close(
        launch(x), F.layer_norm(x, (4096,), weight, bias), atol=1e-3, rtol=1e-3,
    )
    with pytest.raises(RuntimeError, match="input"):
        launch(x[:, :2048].contiguous())


def test_prepared_layernorm_requires_inference_for_grad_inputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    weight = torch.ones(4096, device="cuda", dtype=torch.float16, requires_grad=True)
    bias = torch.zeros_like(weight)
    x = torch.randn(1, 4096, device=weight.device, dtype=weight.dtype)
    launch = prepare_layernorm(weight, bias)
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no_grad or inference_mode"):
        launch(x)
    with torch.no_grad():
        torch.testing.assert_close(launch(x), F.layer_norm(x, (4096,), weight, bias))


def test_prepared_layernorm_reuses_plan_without_aliasing_outputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.inference_mode():
        x = torch.randn(1, 4096, device="cuda", dtype=torch.float16)
        other = torch.randn_like(x)
        weight = torch.ones_like(x[0])
        bias = torch.zeros_like(weight)
        launch = prepare_layernorm(weight, bias)
        current_stream = torch.cuda.current_stream()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(current_stream)
        with torch.cuda.stream(side_stream):
            first = launch(x)
            second = launch(other)
        current_stream.wait_stream(side_stream)
        assert first.data_ptr() != second.data_ptr()
        for actual, input_tensor in ((first, x), (second, other)):
            torch.testing.assert_close(
                actual, F.layer_norm(input_tensor, (4096,), weight, bias), atol=1e-3, rtol=1e-3,
            )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_prepared_layernorm_restores_current_device() -> None:
    with torch.cuda.device(0), torch.inference_mode():
        x = torch.randn(1, 4096, device="cuda:1", dtype=torch.float16)
        weight = torch.ones_like(x[0])
        bias = torch.zeros_like(weight)
        launch = prepare_layernorm(weight, bias)
        actual = launch(x)
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(
            actual, F.layer_norm(x, (4096,), weight, bias), atol=1e-3, rtol=1e-3,
        )
