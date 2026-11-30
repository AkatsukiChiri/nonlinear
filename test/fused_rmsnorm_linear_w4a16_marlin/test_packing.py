"""Tests for model-load sentinel insertion before Marlin repacking."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from layers.fused_rmsnorm_linear_w4a16_marlin.config import choose_decode_config
from layers.fused_rmsnorm_linear_w4a16_marlin.cuda import (
    w4a16_marlin_sentinel_wmma,
)
from layers.fused_rmsnorm_linear_w4a16_marlin.layer import (
    FusedRMSNormLinearW4A16Marlin,
)
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import (
    _insert_sentinel_columns,
    _pack_awq,
    _unpack_awq,
    pack_awq_marlin_sentinels,
    pack_awq_sentinel_fragment,
    pack_awq_sentinel_wmma,
    quantize_weight_to_awq_groupwise,
)


def test_sentinel_columns_preserve_logical_awq_values() -> None:
    """Logical columns survive unchanged and every stripe has an exact one."""
    torch.manual_seed(7)
    hidden_dim, out_dim, groups, stripe_n = 128, 200, 2, 64
    qweight_values = torch.randint(0, 16, (hidden_dim, out_dim), dtype=torch.uint8)
    qzero_values = torch.randint(0, 16, (groups, out_dim), dtype=torch.uint8)
    scales = torch.rand(groups, out_dim, dtype=torch.float16)

    physical_w, physical_z, physical_s = _insert_sentinel_columns(
        _pack_awq(qweight_values), _pack_awq(qzero_values), scales, stripe_n
    )

    assert physical_w.shape == (hidden_dim, 256)
    restored_w = []
    restored_z = []
    restored_s = []
    for begin in range(0, physical_w.shape[1], stripe_n):
        sentinel = begin + stripe_n - 1
        assert torch.equal(physical_w[:, sentinel], torch.ones(hidden_dim, dtype=torch.uint8))
        assert torch.equal(physical_z[:, sentinel], torch.zeros(groups, dtype=torch.uint8))
        assert torch.equal(physical_s[:, sentinel], torch.ones(groups, dtype=torch.float16))
        restored_w.append(physical_w[:, begin:sentinel])
        restored_z.append(physical_z[:, begin:sentinel])
        restored_s.append(physical_s[:, begin:sentinel])

    assert torch.equal(torch.cat(restored_w, dim=1)[:, :out_dim], qweight_values)
    assert torch.equal(torch.cat(restored_z, dim=1)[:, :out_dim], qzero_values)
    assert torch.equal(torch.cat(restored_s, dim=1)[:, :out_dim], scales)


def test_awq_pack_round_trip() -> None:
    values = torch.randint(0, 16, (4, 24), dtype=torch.uint8)
    assert torch.equal(_unpack_awq(_pack_awq(values), values.shape[1]), values)


def test_groupwise_fp16_weight_quantizes_to_awq_layout() -> None:
    weight = torch.randn(16, 128, dtype=torch.float16)
    qweight, qzeros, scales = quantize_weight_to_awq_groupwise(weight, 128)
    assert qweight.shape == (128, 2)
    assert qzeros.shape == (1, 2)
    assert scales.shape == (1, 16)
    restored = (_unpack_awq(qweight, 16).float() -
                _unpack_awq(qzeros, 16).float()) * scales.float()
    assert torch.isfinite(restored).all()


def test_decode_config_is_selected_per_projection() -> None:
    measured = {64: 8.1, 128: 5.0, 256: 6.3}
    config = choose_decode_config(14336, lambda stripe_n: measured[stripe_n])
    assert config.stripe_n == 128
    assert config.physical_out_dim == 14464


def test_marlin_repack_accepts_physical_sentinel_stripes() -> None:
    """The prefilled layout obeys Marlin's K/N alignment requirements."""
    if not torch.cuda.is_available():
        return
    torch.manual_seed(9)
    hidden_dim, out_dim, groups = 128, 200, 1
    qweight = _pack_awq(
        torch.randint(0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8)
    )
    qzeros = _pack_awq(
        torch.randint(0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8)
    )
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16)
    packed = pack_awq_marlin_sentinels(qweight, qzeros, scales)
    assert packed.logical_out_dim == out_dim
    assert packed.physical_out_dim == 256
    assert packed.qweight.is_cuda and packed.scales.is_cuda and packed.zeros.is_cuda
    assert packed.qweight.is_contiguous()


def test_wmma_pack_keeps_w4_storage_and_sentinels() -> None:
    hidden_dim, out_dim, groups = 128, 200, 1
    qweight_values = torch.randint(0, 16, (hidden_dim, out_dim), dtype=torch.uint8)
    qzero_values = torch.randint(0, 16, (groups, out_dim), dtype=torch.uint8)
    scales = torch.rand(groups, out_dim, dtype=torch.float16)
    packed = pack_awq_sentinel_wmma(
        _pack_awq(qweight_values), _pack_awq(qzero_values), scales
    )
    assert packed.qweight.shape == (hidden_dim, 112)
    assert packed.zeros.shape == (groups, 224)
    assert packed.scales.shape == (groups, 224)
    for sentinel in range(31, 224, 32):
        values = packed.qweight[:, sentinel // 2]
        assert torch.equal(values >> 4, torch.ones(hidden_dim, dtype=torch.uint8))
        assert torch.equal(packed.zeros[:, sentinel], torch.zeros(groups, dtype=torch.uint8))
        assert torch.equal(packed.scales[:, sentinel], torch.ones(groups, dtype=torch.float16))


def test_fragment_pack_is_lossless_for_mma_lane_mapping() -> None:
    """The model-load fragment order must preserve every W4 value exactly."""
    hidden_dim, out_dim, stripe_n = 128, 200, 64
    values = torch.randint(0, 16, (hidden_dim, out_dim), dtype=torch.uint8)
    zeros = torch.randint(0, 16, (1, out_dim), dtype=torch.uint8)
    scales = torch.rand(1, out_dim, dtype=torch.float16)
    packed = pack_awq_sentinel_fragment(
        _pack_awq(values), _pack_awq(zeros), scales, stripe_n=stripe_n
    )
    expected, _, _ = _insert_sentinel_columns(
        _pack_awq(values), _pack_awq(zeros), scales, stripe_n
    )
    records = packed.qweight.reshape(
        hidden_dim // 64, packed.physical_out_dim // stripe_n,
        4, stripe_n // 16, 2, 32, 2
    ).contiguous().view(torch.int16).squeeze(-1)
    restored = torch.empty_like(expected)
    for lane in range(32):
        row0 = (lane % 4) * 2
        row1, row2, row3 = row0 + 1, row0 + 8, row0 + 9
        for half_tile, column_base in enumerate((0, 8)):
            source = records[:, :, :, :, half_tile, lane]
            source = source.permute(0, 2, 1, 3)
            column = column_base + lane // 4
            restored_blocks = restored.reshape(
                hidden_dim // 64, 4, 16,
                packed.physical_out_dim // stripe_n, stripe_n // 16, 16
            )
            restored_blocks[:, :, row0, :, :, column] = (source & 15).to(torch.uint8)
            restored_blocks[:, :, row2, :, :, column] = ((source >> 4) & 15).to(torch.uint8)
            restored_blocks[:, :, row1, :, :, column] = ((source >> 8) & 15).to(torch.uint8)
            restored_blocks[:, :, row3, :, :, column] = ((source >> 12) & 15).to(torch.uint8)
    assert torch.equal(restored, expected)


def test_native_marlin_preserves_each_prefilled_sentinel() -> None:
    """Use vLLM only as a numerical oracle for the offline Marlin layout."""
    if not torch.cuda.is_available():
        return
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        apply_awq_marlin_linear,
        marlin_make_empty_g_idx,
        marlin_make_workspace,
    )
    from vllm.scalar_type import scalar_types

    torch.manual_seed(11)
    hidden_dim, out_dim, groups = 128, 200, 1
    qweight_values = torch.randint(
        0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8
    )
    qzero_values = torch.randint(
        0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8
    )
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16) / 8
    qweight = _pack_awq(qweight_values)
    qzeros = _pack_awq(qzero_values)
    packed = pack_awq_marlin_sentinels(qweight, qzeros, scales)
    x = torch.randn(2, hidden_dim, device="cuda", dtype=torch.float16) / 4
    actual = apply_awq_marlin_linear(
        input=x,
        weight=packed.qweight,
        weight_scale=packed.scales,
        weight_zp=packed.zeros,
        g_idx=marlin_make_empty_g_idx(x.device),
        g_idx_sort_indices=marlin_make_empty_g_idx(x.device),
        workspace=marlin_make_workspace(packed.physical_out_dim, x.device),
        quant_type=scalar_types.uint4,
        output_size_per_partition=packed.physical_out_dim,
        input_size_per_partition=hidden_dim,
    )
    torch.cuda.synchronize()
    for sentinel in range(
        packed.real_columns_per_stripe,
        packed.physical_out_dim,
        packed.stripe_n,
    ):
        torch.testing.assert_close(
            actual[:, sentinel].float(),
            x.float().sum(dim=1),
            atol=2e-1,
            rtol=2e-2,
        )


@pytest.mark.parametrize("batch", [1, 4, 8])
def test_native_marlin_augmented_rows_recover_fused_rmsnorm_reference(
    batch: int,
) -> None:
    """Validate the exact Marlin-layout contract needed by the fused port.

    The eventual CUDA kernel must generate these two rows in its A shared-memory
    tile instead of materializing them globally.  This test intentionally uses
    vLLM's Marlin only as an oracle: it proves that a native-Marlin-packed
    sentinel column returns ``sum(x**2)`` while the adjacent rows compute the
    gamma-scaled projection.
    """
    if not torch.cuda.is_available():
        return
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        apply_awq_marlin_linear,
        marlin_make_empty_g_idx,
        marlin_make_workspace,
    )
    from vllm.scalar_type import scalar_types

    torch.manual_seed(29)
    hidden_dim, out_dim, groups = 128, 200, 1
    values = torch.randint(
        0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8
    )
    zeros = torch.randint(
        0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8
    )
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16) / 16
    gamma = torch.rand(hidden_dim, device="cuda", dtype=torch.float16)
    x = torch.randn(batch, hidden_dim, device="cuda", dtype=torch.float16) / 4
    packed = pack_awq_marlin_sentinels(
        _pack_awq(values), _pack_awq(zeros), scales
    )
    # Row 2*i produces x_i * gamma @ W; row 2*i+1 produces sum(x_i^2)
    # through every prefilled all-one sentinel column.
    augmented = torch.empty(batch * 2, hidden_dim, device="cuda", dtype=torch.float16)
    augmented[0::2] = x * gamma
    augmented[1::2] = x.square()
    actual = apply_awq_marlin_linear(
        input=augmented,
        weight=packed.qweight,
        weight_scale=packed.scales,
        weight_zp=packed.zeros,
        g_idx=marlin_make_empty_g_idx(x.device),
        g_idx_sort_indices=marlin_make_empty_g_idx(x.device),
        workspace=marlin_make_workspace(packed.physical_out_dim, x.device),
        quant_type=scalar_types.uint4,
        output_size_per_partition=packed.physical_out_dim,
        input_size_per_partition=hidden_dim,
    )
    dequantized = (values.float() - zeros.float()) * scales.float()
    expected = (x.float() * gamma.float()) @ dequantized
    sum_sq = x.float().square().sum(dim=1)
    for stripe in range(0, packed.physical_out_dim, packed.stripe_n):
        sentinel = stripe + packed.real_columns_per_stripe
        torch.testing.assert_close(
            actual[1::2, sentinel].float(), sum_sq, atol=2e-1, rtol=2e-2
        )
    recovered = torch.empty_like(expected)
    for stripe in range(0, packed.physical_out_dim, packed.stripe_n):
        start = stripe - stripe // packed.stripe_n
        end = min(start + packed.real_columns_per_stripe, out_dim)
        if start < end:
            recovered[:, start:end] = actual[0::2, stripe:stripe + (end - start)].float()
    torch.testing.assert_close(recovered, expected, atol=2e-1, rtol=3e-2)


@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("stripe_n", [32, 64, 128])
def test_single_kernel_wmma_matches_awq_rmsnorm_reference(
    batch: int, stripe_n: int
) -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(13)
    hidden_dim, out_dim, groups = 128, 200, 1
    qweight_values = torch.randint(
        0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8
    )
    qzero_values = torch.randint(
        0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8
    )
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16) / 16
    gamma = torch.rand(hidden_dim, device="cuda", dtype=torch.float16)
    bias = torch.rand(out_dim, device="cuda", dtype=torch.float16) / 8
    x = torch.randn(batch, hidden_dim, device="cuda", dtype=torch.float16) / 4
    packed = pack_awq_sentinel_fragment(
        _pack_awq(qweight_values), _pack_awq(qzero_values), scales,
        stripe_n=stripe_n,
    )
    actual = w4a16_marlin_sentinel_wmma(
        x,
        gamma,
        packed.qweight,
        packed.zeros,
        packed.scales,
        out_dim,
        1e-5,
        bias,
        stripe_n=stripe_n,
    )
    torch.cuda.synchronize()
    dequantized = (qweight_values.float() - qzero_values[0].float()) * scales[0].float()
    expected = (x.float() * gamma.float()) @ dequantized
    expected *= torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-5)
    expected += bias.float()
    torch.testing.assert_close(actual.float(), expected, atol=2e-1, rtol=3e-2)


@pytest.mark.parametrize("dynamic_batch", [None, *range(1, 9)])
@pytest.mark.parametrize("split_k", [0, 1])
def test_decode_layer_keeps_the_single_kernel_contract(
    dynamic_batch: int | None, split_k: int
) -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(17)
    batch, hidden_dim, out_dim = dynamic_batch or 4, 128, 200
    qweight_values = torch.randint(
        0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8
    )
    qzero_values = torch.randint(
        0, 16, (1, out_dim), device="cuda", dtype=torch.uint8
    )
    scales = torch.rand(1, out_dim, device="cuda", dtype=torch.float16) / 16
    gamma = torch.rand(hidden_dim, device="cuda", dtype=torch.float16)
    layer = FusedRMSNormLinearW4A16Marlin(
        _pack_awq(qweight_values), _pack_awq(qzero_values), scales, gamma, 1e-5,
        dynamic_batch=dynamic_batch, split_k=split_k,
    )
    if dynamic_batch is not None and split_k == 1:
        assert layer.workspace.numel() == layer.locks.numel() == 0
    x = torch.randn(batch, 1, hidden_dim, device="cuda", dtype=torch.float16) / 4
    actual = layer(x)
    torch.cuda.synchronize()
    expected = (x[:, 0].float() * gamma.float()) @ (
        (qweight_values.float() - qzero_values[0].float()) * scales[0].float()
    )
    expected *= torch.rsqrt(x[:, 0].float().square().mean(dim=1, keepdim=True) + 1e-5)
    torch.testing.assert_close(actual[:, 0].float(), expected, atol=2e-1, rtol=3e-2)


@pytest.mark.parametrize(
    "dynamic_batch,split_k,hidden_dim", [(None, 0, 128), (4, 0, 128), (4, 16, 1024)]
)
@pytest.mark.parametrize("out_dim", [200, 1040])
def test_decode_layer_reuses_workspace_and_resets_locks(
    dynamic_batch: int | None,
    split_k: int,
    hidden_dim: int,
    out_dim: int,
) -> None:
    """Back-to-back decode calls must not inherit a completed split counter."""
    if not torch.cuda.is_available():
        return
    torch.manual_seed(23)
    groups = hidden_dim // 128
    values = torch.randint(0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8)
    zeros = torch.randint(0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8)
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16) / 16
    gamma = torch.rand(hidden_dim, device="cuda", dtype=torch.float16)
    layer = FusedRMSNormLinearW4A16Marlin(
        _pack_awq(values), _pack_awq(zeros), scales, gamma, 1e-5,
        dynamic_batch=dynamic_batch, split_k=split_k,
    )
    workspace_ptr = layer.workspace.data_ptr()
    locks_ptr = layer.locks.data_ptr()
    dequantized = (
        (values.float().reshape(groups, 128, out_dim) - zeros[:, None].float())
        * scales[:, None].float()
    ).reshape(hidden_dim, out_dim)
    for offset in range(2):
        storage = torch.randn(4 * hidden_dim + 1, device="cuda", dtype=torch.float16)
        x = storage[offset:offset + 4 * hidden_dim].view(4, 1, hidden_dim)
        actual = layer(x)
        expected = (x[:, 0].float() * gamma.float()) @ dequantized
        expected *= torch.rsqrt(
            x[:, 0].float().square().mean(dim=1, keepdim=True) + 1e-5
        )
        torch.testing.assert_close(
            actual[:, 0].float(), expected, atol=2e-1, rtol=3e-2
        )
    torch.cuda.synchronize()
    assert layer.workspace.data_ptr() == workspace_ptr
    assert layer.locks.data_ptr() == locks_ptr
    assert torch.count_nonzero(layer.locks).item() == 0


@pytest.mark.parametrize(
    "out_dim,batch,expected_splits", [(6144, 2, 4), (12288, 2, 8), (12288, 3, 16)]
)
def test_dynamic_decode_auto_split_matches_explicit_schedule(
    out_dim: int, batch: int, expected_splits: int
) -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(29)
    hidden_dim = 4096
    packed_weight = torch.randint(
        0, 2**31, (hidden_dim, out_dim // 8), device="cuda", dtype=torch.int32
    )
    packed_zeros = torch.zeros(
        (hidden_dim // 128, out_dim // 8), device="cuda", dtype=torch.int32
    )
    scales = torch.full(
        (hidden_dim // 128, out_dim), 1 / 32, device="cuda", dtype=torch.float16
    )
    gamma = torch.ones(hidden_dim, device="cuda", dtype=torch.float16)
    x = torch.randn(batch, 1, hidden_dim, device="cuda", dtype=torch.float16)
    auto, explicit = (
        FusedRMSNormLinearW4A16Marlin(
            packed_weight, packed_zeros, scales, gamma, 1e-5,
            stripe_n=128, dynamic_batch=batch, split_k=split_count,
        )
        for split_count in (0, expected_splits)
    )
    torch.testing.assert_close(auto(x), explicit(x), atol=0, rtol=0)
    if expected_splits == 16:
        saved = auto.state_dict()
        old_workspace = auto.workspace[:8].clone()
        saved["workspace"] = old_workspace
        auto.load_state_dict(saved)
        assert auto.workspace.shape[0] == 16
        torch.testing.assert_close(auto(x), explicit(x), atol=0, rtol=0)

        def run_with_old_workspace(split_k: int) -> torch.Tensor:
            return w4a16_marlin_sentinel_wmma(
                x, gamma, auto.qweight, auto.zeros, auto.scales, out_dim, 1e-5,
                workspace=old_workspace, locks=auto.locks, stripe_n=128,
                dynamic_b=True, split_k=split_k,
            )

        torch.testing.assert_close(
            run_with_old_workspace(0), run_with_old_workspace(8), atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "batch,hidden_dim,out_dim,stripe_n,split_k",
    [
        (4, 256, 22016, 128, 1),
        (1, 4096, 6144, 64, 4),
        (2, 4096, 6144, 64, 4),
        (3, 4096, 6144, 64, 4),
        (4, 4096, 6144, 64, 4),
        (4, 4096, 6144, 128, 16),
        (1, 4096, 12288, 128, 8),
        (3, 4096, 12288, 128, 16),
        (4, 4096, 22016, 128, 8),
        (1, 4096, 28672, 128, 8),
        (2, 4096, 28672, 128, 8),
    ],
)
def test_dynamic_decode_specialized_schedule(
    batch: int, hidden_dim: int, out_dim: int, stripe_n: int, split_k: int
) -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(31)
    groups = hidden_dim // 128
    quantized = torch.randint(
        0, 16, (hidden_dim, out_dim), device="cuda", dtype=torch.uint8
    )
    qzeros = torch.randint(
        0, 16, (groups, out_dim), device="cuda", dtype=torch.uint8
    )
    scales = torch.rand(groups, out_dim, device="cuda", dtype=torch.float16) / 256
    gamma = torch.rand(hidden_dim, device="cuda", dtype=torch.float16)
    x = torch.randn(batch, 1, hidden_dim, device="cuda", dtype=torch.float16)
    layer = FusedRMSNormLinearW4A16Marlin(
        _pack_awq(quantized), _pack_awq(qzeros), scales, gamma, 1e-5,
        stripe_n=stripe_n, dynamic_batch=batch, split_k=split_k,
    )
    weights = (
        (quantized.reshape(groups, 128, out_dim).float() - qzeros[:, None].float())
        * scales[:, None].float()
    ).reshape(hidden_dim, out_dim)
    inputs = x[:, 0].float()
    expected = (inputs * gamma.float()) @ weights
    expected *= torch.rsqrt(inputs.square().mean(dim=-1, keepdim=True) + 1e-5)
    actual = w4a16_marlin_sentinel_wmma(
        x, gamma, layer.qweight, layer.zeros, layer.scales, out_dim, 1e-5,
        stripe_n=stripe_n, dynamic_b=True, split_k=split_k,
    )
    torch.testing.assert_close(actual, layer(x), atol=0, rtol=0)
    torch.testing.assert_close(actual[:, 0].float(), expected, atol=1e-3, rtol=1e-3)
    with torch.inference_mode():
        inference_output = layer(x)
        next_output = layer(x)
        flat_output = layer(x[:, 0])
    assert inference_output.is_inference()
    assert inference_output.data_ptr() != next_output.data_ptr()
    torch.testing.assert_close(inference_output, actual, atol=0, rtol=0)
    torch.testing.assert_close(flat_output, actual[:, 0], atol=0, rtol=0)


@pytest.mark.parametrize("batch,k,n,stripe,split", [
    (1, 256, 144, 32, 2),
    (2, 256, 144, 128, 1),
    (3, 4096, 6144, 64, 4),
    (4, 4096, 6144, 128, 16),
])
def test_dynamic_decode_fuses_residual(
    batch: int, k: int, n: int, stripe: int, split: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(89)
    weight = torch.randn(n, k, device="cuda", dtype=torch.float16) / (8 * k**0.5)
    qweight, qzeros, scales = quantize_weight_to_awq_groupwise(weight)
    gamma = torch.rand(k, device="cuda", dtype=torch.float16)
    x = torch.randn(batch, 1, k, device="cuda", dtype=torch.float16)
    if stripe == 32:
        # A contiguous view can have a two-byte offset, forcing scalar loads.
        storage = torch.randn(x.numel() + 1, device=x.device, dtype=x.dtype)
        residual = storage[1:].view_as(x)
    else:
        residual = torch.randn_like(x)
    original_x, original_residual = x.clone(), residual.clone()
    layer = FusedRMSNormLinearW4A16Marlin(
        qweight, qzeros, scales, gamma, 1e-5, stripe_n=stripe,
        dynamic_batch=batch, split_k=split,
    )
    z = x + residual
    dequantized = (
        (_unpack_awq(qweight, n).reshape(-1, 128, n).float()
         - _unpack_awq(qzeros, n)[:, None].float()) * scales[:, None].float()
    ).reshape(k, n)
    normalized = z.float() * torch.rsqrt(z.float().square().mean(-1, True) + 1e-5)
    expected = (normalized * gamma.float()) @ dequantized
    with torch.inference_mode():
        y, updated = layer(x, residual)
        flat_y, flat_updated = layer(x[:, 0], residual[:, 0])
    torch.testing.assert_close(x, original_x, atol=0, rtol=0)
    torch.testing.assert_close(residual, original_residual, atol=0, rtol=0)
    torch.testing.assert_close(updated, z, atol=0, rtol=0)
    torch.testing.assert_close(flat_updated, z[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(y.float(), expected, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(flat_y, y[:, 0], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(y, layer(z), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("vector_stats", [False, True])
@pytest.mark.parametrize("split_k", [1, 2])
@pytest.mark.parametrize("case", [
    "zero", "subnormal", "large", "unusual_gamma", "nonfinite_gamma",
    "residual_cancellation",
    pytest.param("half_intermediate_overflow", marks=pytest.mark.xfail(
        reason="FP16 x*gamma overflows before RMS scaling", strict=True,
    )),
])
def test_rmsnorm_edge_cases(
    case: str, split_k: int, vector_stats: bool,
    record_property: Callable[[str, int | float], None],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    k = 256
    x = torch.linspace(-1, 1, k, device="cuda", dtype=torch.float16).repeat(2, 1)
    gamma = torch.ones_like(x[0])
    residual = None
    if case == "zero":
        x.zero_()
    elif case == "subnormal":
        x.mul_(2**-20)
    elif case == "large":
        x.mul_(32768)
    elif case == "unusual_gamma":
        gamma = torch.linspace(-32, 32, k, device=x.device, dtype=x.dtype)
        gamma[::3] = 0
    elif case == "half_intermediate_overflow":
        x.mul_(32768)
        gamma.fill_(4)
    elif case == "nonfinite_gamma":
        gamma[0] = float("nan")
        gamma[1] = float("inf")
    else:
        x.mul_(4096)
        residual = -x
        residual[:, ::16] += 2

    # Exactly representable identity W4 projection exposes RMSNorm magnitudes.
    weight = torch.eye(k, device=x.device, dtype=torch.uint8)
    zeros = torch.zeros((2, k), device=x.device, dtype=torch.uint8)
    scales = torch.ones((2, k), device=x.device, dtype=x.dtype)
    layer = FusedRMSNormLinearW4A16Marlin(
        _pack_awq(weight), _pack_awq(zeros), scales, gamma, 1e-5,
        stripe_n=32, dynamic_batch=2, split_k=split_k,
    )
    z = x if residual is None else x + residual
    normalized = z.double() * torch.rsqrt(z.double().square().mean(-1, True) + 1e-5)
    expected = (normalized * gamma.double()) @ weight.double()
    with torch.inference_mode():
        result = layer(x, residual, vector_stats=vector_stats)
    if residual is None:
        actual = result
    else:
        actual, updated = result
        torch.testing.assert_close(updated, z, atol=0, rtol=0)
    finite_reference = torch.isfinite(expected)
    common_finite = finite_reference & torch.isfinite(actual)
    record_property("nonfinite_output", (~torch.isfinite(actual)).sum().item())
    record_property("nonfinite_reference", (~finite_reference).sum().item())
    if common_finite.any():
        delta = (actual.double() - expected).abs()
        record_property("max_abs", delta[common_finite].max().item())
        relative = common_finite & (expected.abs() >= 1e-8)
        record_property("relative_count", relative.sum().item())
        if relative.any():
            record_property("max_rel", (delta[relative] / expected[relative].abs()).max().item())
    torch.testing.assert_close(
        actual.double(), expected, atol=1e-3, rtol=1e-3, equal_nan=True,
    )
