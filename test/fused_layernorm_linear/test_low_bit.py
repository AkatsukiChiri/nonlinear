"""Check single-launch low-bit LayerNorm against explicit QDQ and LayerNorm."""

import pytest
import torch
import torch.nn.functional as F

from layers.fused_layernorm_linear import (
    fused_layernorm_linear,
    make_workspace,
    prepare_layernorm_linear,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="requires SM80 or newer",
)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch,hidden,width,splits,residual", [
    (1, 64, 7, 1, False),
    (4, 133, 119, 3, True),
    (8, 257, 129, 2, True),
    (2, 65, 8193, 2, False),
    (2, 4097, 9, 4, True),
])
def test_fused_layernorm_linear(
    bits: int, dtype: torch.dtype, batch: int, hidden: int, width: int,
    splits: int, residual: bool,
) -> None:
    rng = torch.Generator(device="cuda").manual_seed(127)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=rng)

    x = (random(batch, 1, hidden) + 2).to(dtype)
    skip = random(*x.shape).to(dtype) if residual else None
    # A nonzero constant row produces zero variance and must return exactly
    # the affine offset, independent of the sign of the quantized mean.
    x[0].fill_(-3)
    if skip is not None:
        skip[0].fill_(1)
    if hidden == 4097:
        x[1].fill_(3)
        x[1, 0, -1] = 2
        if skip is not None:
            skip[1].zero_()
    w, gamma, beta, bias = random(width, hidden) * 0.1, random(hidden), random(hidden), random(width)
    prepared = prepare_layernorm_linear(w, gamma, beta, bias, bits=bits)
    workspace = make_workspace(x, prepared, splits) if splits > 1 else None

    summed = x if skip is None else x + skip
    integer_max = (1 << (bits - 1)) - 1
    folded = w * gamma
    sw = (folded.abs().amax(-1, keepdim=True) * (2 / ((1 << bits) - 1))).clamp_min(1e-8)
    qw = (folded / sw).round().clamp(-integer_max - 1, integer_max)
    sx = summed.float().abs().amax(-1, keepdim=True) * (2 / ((1 << bits) - 1))
    sx = sx.clamp(1e-4, 1e4) if bits == 4 else torch.where(sx > 0, sx, 1)
    qx = (summed.float() / sx).round().clamp(-integer_max - 1, integer_max)
    normalized = F.layer_norm(qx.double() * sx.double(), (hidden,), eps=1e-5)
    expected = (normalized @ (qw.double() * sw.double()).T + w.double() @ beta.double()
                + bias.double()).to(dtype)
    qx_int = qx.view(batch, hidden).int()
    dots = qx_int.cpu() @ qw.cpu().int().T
    squares = qx_int.square().sum(-1, dtype=torch.int32)
    sums = qx_int.sum(-1, dtype=torch.int32)
    for _ in range(2):
        out, *extra = fused_layernorm_linear(
            x, prepared, residual=skip, split_k=splits, workspace=workspace, return_integer=True,
        )
        if skip is not None:
            torch.testing.assert_close(extra[0], summed, atol=0, rtol=0)
        torch.testing.assert_close(extra[-3].cpu(), dots, atol=0, rtol=0)
        torch.testing.assert_close(extra[-2], squares, atol=0, rtol=0)
        torch.testing.assert_close(extra[-1], sums, atol=0, rtol=0)
        torch.testing.assert_close(out[0], prepared.offset.to(dtype)[None], atol=0, rtol=0)
        rtol = 1e-3 if dtype == torch.float16 else torch.finfo(dtype).eps
        torch.testing.assert_close(out, expected, atol=1e-3, rtol=rtol)
