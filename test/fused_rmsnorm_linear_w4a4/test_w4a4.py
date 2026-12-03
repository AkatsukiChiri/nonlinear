"""Verify fused INT4 decode with an explicit PyTorch QDQ reference."""

import pytest
import torch

from layers.fused_rmsnorm_linear_w4a4 import fused_w4a4, make_workspace, pack_weight

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires Ampere or newer CUDA",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,k,n,splits", [(1, 64, 8, 1), (4, 133, 119, 3), (8, 256, 129, 2), (2, 65, 8195, 2)],
)
@pytest.mark.parametrize("with_residual", [False, True])
def test_online_int4(
    dtype: torch.dtype, batch: int, k: int, n: int, splits: int, with_residual: bool,
) -> None:
    rng = torch.Generator(device="cuda").manual_seed(44)
    x = torch.randn(batch, 1, k, device="cuda", generator=rng).to(dtype)
    skip = torch.randn(x.shape, device=x.device, generator=rng).to(dtype) if with_residual else None
    if skip is not None:
        skip[0] = -x[0]
    else:
        x[0].zero_()
    w = torch.randint(-8, 8, (n, k), device=x.device, dtype=torch.int8, generator=rng)
    scale = torch.linspace(0.005, 0.02, n, device=x.device)
    packed = pack_weight(w)
    workspace = make_workspace(x, packed, splits) if splits > 1 else None
    z = x if skip is None else x + skip
    z32 = z.reshape(batch, k).float()
    sx = (z32.abs().amax(dim=-1, keepdim=True) * (2.0 / 15)).clamp(1e-4, 1e4)
    q = (z32 / sx).round().clamp(-8, 7)
    dots = q.cpu().int() @ w.cpu().int().T
    squares = q.square().sum(-1).int()
    normalized = torch.nn.functional.rms_norm(q * sx, (k,), eps=1e-5)
    expected = (normalized @ (w.float() * scale[:, None]).T).to(dtype)
    for _ in range(2):
        out, *extra = fused_w4a4(
            x, packed, scale, residual=skip, split_k=splits, workspace=workspace,
            return_integer=True,
        )
        if skip is not None:
            torch.testing.assert_close(extra[0], z, atol=0, rtol=0)
        torch.testing.assert_close(extra[-2].cpu(), dots, atol=0, rtol=0)
        torch.testing.assert_close(extra[-1], squares, atol=0, rtol=0)
        # FP32 QDQ can leave a tiny cancellation residual where the integer dot is zero.
        rtol = float(torch.finfo(dtype).eps) if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(out[:, 0], expected, atol=1e-3, rtol=rtol)


def test_online_int4_rounding_and_scale_bounds() -> None:
    x = torch.zeros((3, 64), device="cuda", dtype=torch.bfloat16)
    x[0, :16] = torch.arange(-7.5, 8.5, device=x.device)
    x[1, :4] = torch.tensor([0.00008, -0.00006, 0.00002, 0.000065], device=x.device)
    x[2, :3] = torch.tensor([1e6, -7.5e4, 2.5e4], device=x.device)
    weight = pack_weight(torch.eye(64, device=x.device, dtype=torch.int8))
    _, dots, squares = fused_w4a4(
        x, weight, torch.ones(1, device=x.device), return_integer=True,
    )
    scale = (x.float().abs().amax(-1, keepdim=True) * (2 / 15)).clamp(1e-4, 1e4)
    expected = (x.float() / scale).round().clamp(-8, 7).int()
    torch.testing.assert_close(dots, expected, atol=0, rtol=0)
    torch.testing.assert_close(squares, expected.square().sum(-1).int(), atol=0, rtol=0)
