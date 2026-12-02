"""Verify both activation quantizers and the integer MMA statistics."""

import pytest
import torch

from layers.fused_rmsnorm_linear_w8a8 import (
    compact_w8a8_weight,
    fused_w8a8,
    fused_w8a8_prequantized,
    make_workspace,
    pack_w8a8_weight,
    quantize_w8a8,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires an Ampere or newer CUDA GPU",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "layout,batch,hidden,width,splits",
    [
        ("raw", 2, 131, 117, 3),
        ("packed", 4, 256, 117, 2),
        ("packed", 8, 133, 145, 1),
        ("compact", 3, 256, 129, 3),
        ("compact", 8, 137, 145, 2),
    ],
)
def test_fused_residual_matches_explicit_add(
    dtype: torch.dtype, layout: str, batch: int, hidden: int, width: int, splits: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(73)
    x = torch.randn((batch, 1, hidden), device="cuda", dtype=dtype, generator=generator)
    skip = torch.randn(x.shape, device=x.device, dtype=dtype, generator=generator)
    skip[0] = -x[0]
    weight = torch.randint(
        -8, 8, (width, hidden), device=x.device, dtype=torch.int8, generator=generator,
    )
    weight[0, 0] = -128
    weight_scale = torch.linspace(0.001, 0.01, width, device=x.device)
    if layout == "packed":
        weight = pack_w8a8_weight(weight)
    elif layout == "compact":
        weight = compact_w8a8_weight(weight)
    workspace = make_workspace(x, weight, splits) if splits > 1 else None
    summed = x + skip
    expected = fused_w8a8(
        summed, weight, weight_scale, split_k=splits, workspace=workspace, return_integer=True,
    )
    original_x, original_skip = x.clone(), skip.clone()
    for _ in range(2):
        out, residual, dots, squares = fused_w8a8(
            x, weight, weight_scale, residual=skip, split_k=splits,
            workspace=workspace, return_integer=True,
        )
        torch.testing.assert_close(residual, summed, rtol=0, atol=0)
        for actual, reference in zip((out, dots, squares), expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    torch.testing.assert_close(x, original_x, rtol=0, atol=0)
    torch.testing.assert_close(skip, original_skip, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_explicit_fp32_qdq_matches_fused_projection(dtype: torch.dtype) -> None:
    from benchmark.fused_rmsnorm_linear_w8a8.quality_experiment.evaluate import (
        online_codes,
        prepare_reference,
    )
    from models.fused_rmsnorm_linear_w8a8.llama_decode import FusedProjection

    generator = torch.Generator(device="cuda").manual_seed(93)
    x = torch.randn((4, 133), device="cuda", dtype=dtype, generator=generator)
    residual = torch.randn(x.shape, device=x.device, dtype=dtype, generator=generator)
    residual[0] = -x[0]
    weight = torch.randn((117, 133), device=x.device, generator=generator) * 0.02
    projection = FusedProjection(
        weight, eps=1e-5, splits=3, use_compact=False, keep_reference_codes=True,
    )
    codes, scales = quantize_w8a8(x + residual)
    reference_codes, reference_scales = online_codes(x + residual)
    torch.testing.assert_close(codes, reference_codes, rtol=0, atol=0)
    torch.testing.assert_close(scales.flatten(), reference_scales.flatten(), rtol=0, atol=0)
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected, expected_residual = prepare_reference(projection)(x, residual=residual)
    finally:
        torch.set_float32_matmul_precision(precision)
    actual, actual_residual = projection.prepare(x)(x, residual=residual)
    torch.testing.assert_close(actual_residual, expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", ["static", "per_token", "online"])
@pytest.mark.parametrize("packed_weights", [False, True])
@pytest.mark.parametrize(
    "batch,hidden,width,splits",
    [
        (1, 64, 16, 1),
        (2, 128, 35, 1),
        (3, 131, 117, 2),
        (4, 133, 53, 2),
        (8, 4096, 145, 4),
    ],
)
def test_integer_statistics(
    input_dtype: torch.dtype, activation: str, batch: int, hidden: int,
    width: int, splits: int, packed_weights: bool,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(batch, 1, hidden, device="cuda", generator=generator).to(input_dtype)
    x[0].zero_()
    weight = torch.randint(
        -128, 128, (width, hidden), dtype=torch.int8, device="cuda", generator=generator,
    )
    weight_scale = torch.linspace(.0002, .001, width, device="cuda")
    bias = torch.randn(width, device="cuda", generator=generator)
    scale = torch.tensor([0.0234375], device="cuda")
    if activation != "static":
        scale = x.float().abs().amax(dim=-1).view(batch) * (2.0 / 255.0)
        scale = torch.where(scale > 0, scale, 1.0)
    call_scale = None if activation == "online" else scale
    kernel_weight = pack_w8a8_weight(weight) if packed_weights else weight
    workspace = make_workspace(x, kernel_weight, splits) if splits > 1 else None

    codes = (x.float().view(batch, hidden) / scale.view(-1, 1)).round().clamp(-128, 127)
    integer_projection = codes.to(device="cpu", dtype=torch.int32) @ weight.cpu().int().T
    square_sum = codes.square().sum(-1).int()
    dequantized = codes * scale.view(-1, 1)
    normalized = torch.nn.functional.rms_norm(dequantized, (hidden,), eps=1e-5)
    reference = (normalized @ (weight.float() * weight_scale[:, None]).T + bias).to(input_dtype)

    packed, packed_scale = quantize_w8a8(x, call_scale)
    torch.testing.assert_close(packed[:, 0], codes.to(torch.int8), atol=0, rtol=0)
    torch.testing.assert_close(packed_scale, scale, atol=0, rtol=0)
    for _ in range(2):
        output, projection, sums = fused_w8a8(
            x, kernel_weight, weight_scale, call_scale, eps=1e-5, bias=bias,
            split_k=splits, workspace=workspace, return_integer=True,
        )
        torch.testing.assert_close(projection.cpu(), integer_projection, atol=0, rtol=0)
        torch.testing.assert_close(sums, square_sum, atol=0, rtol=0)
        torch.testing.assert_close(output[:, 0], reference, atol=1e-3, rtol=1e-3)
        packed_output = fused_w8a8_prequantized(
            packed, kernel_weight, weight_scale, packed_scale, output_dtype=input_dtype,
            eps=1e-5, bias=bias, split_k=splits, workspace=workspace,
            return_integer=True,
        )
        for actual, expected in zip(packed_output, (output, projection, sums)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_zero_codes_with_large_scale() -> None:
    x = torch.zeros((1, 64), device="cuda", dtype=torch.float16)
    weight = torch.ones((16, 64), device="cuda", dtype=torch.int8)
    scale = torch.tensor([torch.finfo(torch.float32).max], device="cuda")
    bias = torch.arange(16, dtype=torch.float32, device="cuda")
    output = fused_w8a8(x, weight, scale, scale, bias=bias)
    torch.testing.assert_close(output, bias[None].half(), atol=0, rtol=0)


def test_packed_quantization_preserves_rounding_boundaries() -> None:
    x = (torch.arange(-32, 32, device="cuda", dtype=torch.float32) + 0.5).half()
    x = x.expand(4, -1).contiguous()
    one = torch.ones(1, device="cuda")
    scales = torch.cat((one, torch.nextafter(one, one * 2),
                        torch.nextafter(one, one * 0), one * 0.25))
    weight = torch.eye(64, device="cuda", dtype=torch.int8)
    codes, _ = quantize_w8a8(x, scales)
    _, dots, _ = fused_w8a8(
        x, pack_w8a8_weight(weight), one, scales, return_integer=True,
    )
    torch.testing.assert_close(dots, codes.int(), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,hidden,splits",
    [(3, 135, 1), (3, 135, 3), (8, 135, 1), (8, 135, 3), (3, 4096, 1)],
)
def test_compact_weights_preserve_integer_products(
    dtype: torch.dtype, batch: int, hidden: int, splits: int,
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(63)
    x = torch.randn((batch, hidden), device="cuda", dtype=dtype, generator=generator)
    w = torch.randint(-8, 8, (117, hidden), device="cuda", dtype=torch.int8, generator=generator)
    w[0, 0] = -128
    w[33, 62] = 127
    w[116, -1] = -9
    scale = torch.tensor([0.004], device="cuda")
    compact = compact_w8a8_weight(w)
    assert compact.payload.numel() + compact.offsets.numel() * 4 < w.numel()
    expected = fused_w8a8(x, w, scale, split_k=splits, return_integer=True)
    workspace = make_workspace(x, compact, splits) if splits > 1 else None
    for _ in range(2):
        actual = fused_w8a8(
            x, compact, scale, split_k=splits, workspace=workspace, return_integer=True,
        )
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)
