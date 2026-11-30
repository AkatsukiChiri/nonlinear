"""Formula and CUDA tests for the LayerNorm mapping."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import (
    FusedLayerNormLinearW4A16Marlin,
    layernorm_linear_reference,
)
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


def record_errors(
    actual: torch.Tensor,
    expected: torch.Tensor,
    record_property: Callable[[str, int | float], None],
) -> None:
    finite = torch.isfinite(actual)
    record_property("nonfinite", (~finite).sum().item())
    if finite.any():
        delta = (actual.double() - expected).abs()
        record_property("max_abs", delta[finite].max().item())
        record_property("rmse", delta[finite].square().mean().sqrt().item())
        relative = finite & (expected.abs() >= 1e-3)
        if relative.any():
            record_property("max_rel_ge_1e-3", (delta[relative] / expected[relative].abs()).max().item())


@pytest.mark.parametrize("bias_enabled", [False, True])
def test_shifted_moment_formula(bias_enabled: bool) -> None:
    generator = torch.Generator().manual_seed(7)
    x = 8192 + torch.randn(3, 256, generator=generator, dtype=torch.float64)
    weight = torch.randn(256, 24, generator=generator, dtype=torch.float64)
    gamma = torch.randn(256, generator=generator, dtype=torch.float64)
    beta = torch.randn(256, generator=generator, dtype=torch.float64)
    bias = torch.randn(24, generator=generator, dtype=torch.float64) if bias_enabled else None
    eps = 1e-5

    z = x - x[:, :1]
    mean = z.mean(-1, keepdim=True)
    variance = z.square().mean(-1, keepdim=True) - mean.square()
    projected = ((z * gamma) @ weight - mean * (gamma @ weight)) * torch.rsqrt(variance + eps)
    projected += beta @ weight
    if bias is not None:
        projected += bias
    expected = layernorm_linear_reference(x, weight, gamma, beta, bias, eps)
    torch.testing.assert_close(projected, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("batch,stripe,split", [
    (1, 32, 1), (2, 64, 2), (4, 128, 4),
    (1, 128, 1), (2, 128, 1), (3, 128, 1), (4, 128, 1),
    (1, 256, 1), (4, 256, 4),
])
@pytest.mark.parametrize("statistics", ["stable", "tensor_core"])
@pytest.mark.parametrize("case", [
    "affine", "no_linear_bias", "constant", "large_mean", "subnormal_anchor",
])
def test_fused_layernorm_reference(
    batch: int, stripe: int, split: int, statistics: str, case: str,
    record_property: Callable[[str, int | float], None],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(9)
    k, n = 256, 272
    device = torch.device("cuda")
    x = torch.randn(batch, 1, k, device=device, dtype=torch.float16)
    if case == "large_mean":
        x = 2048 + torch.round(x * 2) * 2
    elif case == "constant":
        x.fill_(4096)
    elif case == "subnormal_anchor":
        # Odd FP16 subnormals lose a bit when halved, but (x-anchor)/2 is exact.
        x.copy_(((2 * torch.arange(k, device=device) + 1) * 2**-24).half())
    gamma = torch.randn(k, device=device, dtype=torch.float16)
    beta = torch.randn_like(gamma) / 4
    bias = None if case == "no_linear_bias" else torch.randn(n, device=device).half()
    codes = torch.randint(0, 16, (k, n), device=device, dtype=torch.uint8)
    zeros = torch.randint(6, 10, (k // 128, n), device=device, dtype=torch.uint8)
    scales = torch.rand_like(zeros, dtype=torch.float16) / 512
    weight = ((codes.view(-1, 128, n).half() - zeros[:, None].half())
              * scales[:, None]).view(k, n)

    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(codes), _pack_awq(zeros), scales, gamma, beta, 1e-5, bias,
        stripe_n=stripe, dynamic_batch=batch, split_k=split,
    )
    with torch.inference_mode():
        actual = layer(x, statistics=statistics)
        again = layer(x[:, 0], statistics=statistics)
    if case == "affine":
        storage = torch.empty(x.numel() + 1, dtype=x.dtype, device=device)
        unaligned = storage[1:].view_as(x).copy_(x)
        torch.testing.assert_close(
            layer(unaligned, statistics=statistics), actual, atol=1e-3, rtol=1e-3,
        )
    expected = layernorm_linear_reference(x, weight, gamma, beta, bias, 1e-5)
    record_errors(actual, expected, record_property)
    assert torch.allclose(actual.double(), expected, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual[:, 0], again, atol=0, rtol=0)
    assert torch.count_nonzero(layer.locks).item() == 0


@pytest.mark.parametrize("statistics", ["stable", "tensor_core"])
def test_large_mean_small_variance(
    statistics: str, record_property: Callable[[str, int | float], None],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 256
    x = torch.full((1, k), 4096, device="cuda", dtype=torch.float16)
    x[0, -1] = 4100
    raw = x.float()
    true_variance = x.double().var(dim=-1, correction=0)
    raw_variance = raw.square().mean(-1) - raw.mean(-1).square()
    shifted = (raw - raw[:, :1]) * 0.5
    shifted_variance = 4 * (shifted.square().mean(-1) - shifted.mean(-1).square())
    record_property("raw_variance_fp32", raw_variance.item())
    record_property("shifted_variance_fp32", shifted_variance.item())
    record_property("reference_variance_fp64", true_variance.item())
    assert raw_variance.item() == 0.0
    torch.testing.assert_close(shifted_variance.double(), true_variance, atol=0, rtol=0)

    weight = torch.eye(k, device=x.device, dtype=torch.uint8)
    zeros = torch.zeros((2, k), device=x.device, dtype=torch.uint8)
    scales = torch.ones((2, k), device=x.device, dtype=x.dtype)
    gamma = torch.ones_like(x[0])
    beta = torch.zeros_like(gamma)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(weight), _pack_awq(zeros), scales, gamma, beta,
        1e-5, dynamic_batch=1, split_k=2,
    )
    y = layer(x, statistics=statistics)
    expected = layernorm_linear_reference(x, weight, gamma, beta, None, 1e-5)
    record_errors(y, expected, record_property)
    assert torch.allclose(y.double(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("statistics", [
    "stable",
    pytest.param("tensor_core", marks=pytest.mark.xfail(
        reason="FP16 shifted activation times gamma overflows", strict=True,
    )),
])
def test_outlier_anchor_with_large_gamma(
    statistics: str, record_property: Callable[[str, int | float], None],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 256
    x = torch.full((1, k), 60000, device="cuda", dtype=torch.float16)
    x[0, 0] = -60000
    weight = torch.eye(k, device=x.device, dtype=torch.uint8)
    zeros = torch.zeros((2, k), device=x.device, dtype=torch.uint8)
    scales = torch.ones((2, k), device=x.device, dtype=x.dtype)
    gamma = torch.full_like(x[0], 4)
    beta = torch.zeros_like(gamma)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(weight), _pack_awq(zeros), scales, gamma, beta,
        1e-5, dynamic_batch=1, split_k=2,
    )
    y = layer(x, statistics=statistics)
    expected = layernorm_linear_reference(x, weight, gamma, beta, None, 1e-5)
    record_errors(y, expected, record_property)
    assert torch.isfinite(y).all()
    assert torch.allclose(y.double(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("out_dim,stripe,split", [
    (6144, 64, 16), (12288, 64, 8), (12288, 64, 16),
    (12288, 128, 4), (12288, 128, 8), (12288, 128, 16),
    (12288, 256, 8), (12288, 256, 16),
    (16384, 256, 8), (16384, 256, 16),
])
def test_layernorm_tensor_core_split_statistics(
    batch: int, out_dim: int, stripe: int, split: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 4096
    x = torch.full((batch, k), 4096, device="cuda", dtype=torch.float16)
    x[:, 128::257] = 4100
    codes = torch.zeros(k, out_dim, device=x.device, dtype=torch.uint8)
    # Every output reads the same input, spanning both regular and mixed MMA columns.
    codes[128, :] = 1
    zeros = torch.zeros(k // 128, out_dim, device=x.device, dtype=torch.uint8)
    scales = torch.ones(zeros.shape, device=x.device, dtype=x.dtype)
    gamma = torch.ones(k, device=x.device, dtype=x.dtype)
    beta = torch.zeros_like(gamma)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(codes), _pack_awq(zeros), scales, gamma, beta, 1e-5,
        stripe_n=stripe, dynamic_batch=batch, split_k=split,
    )
    centered = x.double() - x.double().mean(dim=-1, keepdim=True)
    expected = centered[:, 128:129] * torch.rsqrt(
        centered.square().mean(dim=-1, keepdim=True) + 1e-5
    )
    for _ in range(2):
        actual = layer(x, statistics="tensor_core")
        torch.testing.assert_close(
            actual.double(), expected.expand_as(actual), atol=1e-3, rtol=1e-3,
        )
    assert not layer.locks.any().item()
    if (batch, out_dim, stripe, split) == (4, 16384, 256, 16):
        # A contiguous view can start four bytes past an allocator-aligned base.
        storage = torch.empty(
            layer.workspace.numel() + 1, device=x.device, dtype=torch.float32,
        )
        layer.workspace = storage[1:].view_as(layer.workspace)
        prepared = layer.prepare_decode(statistics="tensor_core")
        for _ in range(2):
            torch.testing.assert_close(prepared(x), actual, atol=0, rtol=0)
        assert not layer.locks.any().item()


@pytest.mark.parametrize("out_dim,batch,stripe,split", [
    (12288, 1, 256, 16), (16384, 4, 256, 16),
    (12288, 1, 128, 4), (12288, 4, 128, 4),
])
def test_full_width_split_statistics(out_dim: int, batch: int, stripe: int, split: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 4096
    device = torch.device("cuda")
    gamma = torch.linspace(0.5, 1.5, k, device=device, dtype=torch.float16)
    beta = torch.full_like(gamma, 0.125)
    bias = torch.full((out_dim,), 0.0625, device=device, dtype=gamma.dtype)
    codes = torch.full((k, out_dim), 8, device=device, dtype=torch.uint8)
    codes[64, ::2] = 9
    codes[3072, 1::2] = 7
    zeros = torch.full((k // 128, out_dim), 8, device=device, dtype=torch.uint8)
    scales = torch.ones(zeros.shape, device=device, dtype=gamma.dtype)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(codes), _pack_awq(zeros), scales, gamma, beta, 1e-5, bias,
        stripe_n=stripe, dynamic_batch=batch, split_k=split, full_width=True,
    )
    assert layer.qweight.shape == (k, out_dim // 2)
    assert layer.locks.numel() == out_dim // stripe
    launch = layer.prepare_decode()
    storage = torch.empty(batch * k + 1, device=device, dtype=gamma.dtype)
    x = storage[1:].view(batch, k)
    x.fill_(2048)
    x[:, 64::32] = 2050
    x[:, 3072] = 2046
    reference = torch.nn.functional.layer_norm(x, (k,), gamma, beta, 1e-5)
    expected = torch.empty(batch, out_dim, device=device, dtype=gamma.dtype)
    expected[:, ::2] = reference[:, 64:65] + bias[0]
    expected[:, 1::2] = -reference[:, 3072:3073] + bias[0]
    with torch.inference_mode():
        for value in (x, x.clone().unsqueeze(1)):
            output = launch(value)
            torch.testing.assert_close(
                output.reshape_as(expected), expected, atol=1e-3, rtol=1e-3,
            )
            torch.testing.assert_close(layer(value), output, atol=0, rtol=0)
    assert not layer.locks.any().item()


@pytest.mark.parametrize("out_dim,batch,split", [
    (28672, 4, 1), (22016, 3, 4), (16384, 1, 2), (16384, 4, 4),
])
def test_layernorm_k128_fetches_both_packed_weight_tiles(
    out_dim: int, batch: int, split: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 4096
    x = torch.arange(k, device="cuda", dtype=torch.float16).expand(batch, -1).contiguous()
    weight = torch.zeros(k, out_dim, device=x.device, dtype=torch.uint8)
    weight[63, ::2] = 1
    weight[64, 1::2] = 1
    weight[128, 1::2] = 2
    zeros = torch.zeros(k // 128, out_dim, device=x.device, dtype=torch.uint8)
    scales = torch.ones(zeros.shape, device=x.device, dtype=x.dtype)
    scales[1].fill_(0.5)
    gamma = torch.ones(k, device=x.device, dtype=x.dtype)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(weight), _pack_awq(zeros), scales, gamma, torch.zeros_like(gamma),
        1e-5, stripe_n=128, dynamic_batch=batch, split_k=split,
    )
    centered = x.double() - x.double().mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-5)
    # The two selected activations are independently rounded on their way to MMA.
    normalized = normalized.half().double()
    expected = torch.empty(batch, out_dim, device=x.device, dtype=torch.float64)
    expected[:, ::2] = normalized[:, 63:64]
    expected[:, 1::2] = normalized[:, 64:65] + normalized[:, 128:129]
    launch = layer.prepare_decode()
    for _ in range(2):
        torch.testing.assert_close(launch(x).double(), expected, atol=1e-3, rtol=1e-3)
    assert not layer.locks.any().item()


@pytest.mark.parametrize("statistics", ["stable", "tensor_core"])
@pytest.mark.parametrize("split_k", [0, 1, 2])
def test_prepared_decode_reuses_fixed_batch(statistics: str, split_k: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    x = torch.randn(2, 256, device="cuda", dtype=torch.float16)
    codes = torch.randint(0, 16, (256, 128), device=x.device, dtype=torch.uint8)
    zeros = torch.full((2, 128), 8, device=x.device, dtype=torch.uint8)
    scales = torch.full(zeros.shape, 1 / 512, device=x.device, dtype=x.dtype)
    gamma, beta = torch.randn_like(x[0]), torch.randn_like(x[0])
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(codes), _pack_awq(zeros), scales, gamma, beta, 1e-5,
        dynamic_batch=2, split_k=split_k,
    )
    launch = layer.prepare_decode(statistics=statistics)
    inputs = (x, (-x).unsqueeze(1))
    expected = [layer(value, statistics=statistics) for value in inputs]
    current_stream = torch.cuda.current_stream(x.device)
    decode_stream = torch.cuda.Stream(device=x.device)
    decode_stream.wait_stream(current_stream)
    with torch.inference_mode(), torch.cuda.stream(decode_stream):
        outputs = [launch(value) for value in inputs]
    current_stream.wait_stream(decode_stream)
    assert outputs[0].data_ptr() != outputs[1].data_ptr()
    for output, reference in zip(outputs, expected):
        torch.testing.assert_close(
            output, reference, atol=0, rtol=0,
        )
    with pytest.raises(RuntimeError, match="prepared LayerNorm packing"):
        launch(x[:1])
    with pytest.raises(RuntimeError):
        launch(x[:, ::2].contiguous())
    with pytest.raises(RuntimeError):
        launch(x.transpose(0, 1).contiguous().transpose(0, 1))
    with pytest.raises(RuntimeError):
        launch(x.float())


def test_stable_layernorm_uses_centered_fallback_for_small_variance() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k, out_dim = 4096, 128
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(19)
    x = torch.randn(4, k, device=device, dtype=torch.float16, generator=generator)
    x[0, 0] = 0
    x[1].fill_(60000)
    x[1, 0] = -60000
    x[2].fill_(2048)
    x[2, 0] = 0
    x[2, 1::2] = 2050
    x[3].fill_(4096)
    weight = torch.eye(k, out_dim, device=device, dtype=torch.uint8)
    zeros = torch.zeros(k // 128, out_dim, device=device, dtype=torch.uint8)
    scales = torch.ones(zeros.shape, device=device, dtype=x.dtype)
    gamma = torch.full((k,), 2, device=device, dtype=x.dtype)
    beta = torch.zeros_like(gamma)
    layer = FusedLayerNormLinearW4A16Marlin(
        _pack_awq(weight), _pack_awq(zeros), scales, gamma, beta, 1e-5,
        dynamic_batch=4, stripe_n=128, split_k=2,
    )
    launch = layer.prepare_decode()
    unaligned = torch.empty(x.numel() + 1, device=device, dtype=x.dtype)[1:]
    unaligned = unaligned.view_as(x).copy_(x)
    expected = layernorm_linear_reference(x, weight, gamma, beta, None, 1e-5)
    for input_tensor in (x, unaligned):
        torch.testing.assert_close(
            launch(input_tensor).double(), expected, atol=1e-3, rtol=1e-3,
        )
    assert not layer.locks.any().item()
