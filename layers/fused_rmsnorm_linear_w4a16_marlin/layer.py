"""Decode-only RMSNorm + W4A16 projection using a single CTA-per-stripe kernel."""

from __future__ import annotations

import torch
from torch import nn

from .cuda import w4a16_marlin_sentinel_wmma
from .packing import pack_awq_sentinel_fragment


class FusedRMSNormLinearW4A16Marlin(nn.Module):
    """Single-kernel decode projection for flat or one-token batch inputs.

    The class performs all layout expansion at model load.  Its forward pass
    launches exactly one CUDA kernel. K-split partials and synchronization
    counters are allocated once with the layer and reused for every decode.
    """

    def __init__(
        self,
        qweight: torch.Tensor,
        qzeros: torch.Tensor,
        scales: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
        bias: torch.Tensor | None = None,
        stripe_n: int = 64,
        *,
        dynamic_batch: int | None = None,
        split_k: int = 0,
    ) -> None:
        super().__init__()
        if qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
            raise ValueError("AWQ tensors must be rank two")
        if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
            raise TypeError("AWQ qweight and qzeros must be int32")
        if scales.dtype != torch.float16 or gamma.dtype != torch.float16:
            raise TypeError("scales and gamma must be float16")
        hidden_dim = qweight.shape[0]
        out_dim = scales.shape[1]
        if gamma.shape != (hidden_dim,):
            raise ValueError("gamma must have shape [HiddenDim]")
        if bias is not None and (bias.shape != (out_dim,) or bias.dtype != torch.float16):
            raise ValueError("bias must be float16 [OutDim]")
        if not all(tensor.is_cuda for tensor in (qweight, qzeros, scales, gamma)):
            raise ValueError("weights and gamma must be CUDA tensors")
        if dynamic_batch is not None and not 1 <= dynamic_batch <= 8:
            raise ValueError("dynamic_batch must be in [1, 8]")
        self.dynamic_batch = dynamic_batch
        self.split_k = split_k
        packed = pack_awq_sentinel_fragment(
            qweight, qzeros, scales, stripe_n=stripe_n,
            reserved_columns=dynamic_batch or 1,
        )
        self.register_buffer("qweight", packed.qweight)
        self.register_buffer("zeros", packed.zeros)
        self.register_buffer("scales", packed.scales)
        direct_output = dynamic_batch is not None and split_k == 1
        workspace_shape = (8, 16, packed.physical_out_dim)
        if dynamic_batch is not None:
            auto_splits = (
                16 if dynamic_batch == 3 and hidden_dim == 4096
                and out_dim == 12288 and stripe_n == 128 else 8
            )
            workspace_shape = (
                (0,) if direct_output
                else (split_k or auto_splits, dynamic_batch, packed.physical_out_dim)
            )
        self.register_buffer(
            "workspace",
            torch.empty(
                workspace_shape,
                dtype=torch.float32,
                device=qweight.device,
            ),
        )
        self.register_buffer(
            "locks",
            torch.zeros(
                (0 if direct_output else packed.physical_out_dim // packed.stripe_n,),
                dtype=torch.int32,
                device=qweight.device,
            ),
        )
        self.register_buffer("gamma", gamma.detach().contiguous())
        self.register_buffer(
            "bias", None if bias is None else bias.detach().contiguous()
        )
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.stripe_n = packed.stripe_n
        self.eps = float(eps)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        workspace_key = prefix + "workspace"
        saved_workspace = state_dict.get(workspace_key)
        workspace = self._buffers["workspace"]
        if (
            self.split_k == 0
            and workspace.ndim == 3
            and workspace.shape[0] == 16
            and saved_workspace is not None
            and saved_workspace.shape == workspace[:8].shape
        ):
            # Split-K scratch contents have no meaning between calls.
            state_dict[workspace_key] = workspace
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs,
        )

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Project FP16 decode activations, optionally returning the residual sum.

        With residual, both inputs have shape [Batch, HiddenDim] or
        [Batch, 1, HiddenDim]. Returns (projected, updated_residual) without
        mutating either input. Residual fusion requires dynamic B.
        """
        shape = x.shape
        if not (
            (len(shape) == 2 and shape[1] == self.hidden_dim)
            or (len(shape) == 3 and shape[1] == 1 and shape[2] == self.hidden_dim)
        ):
            raise ValueError("x must have shape [Batch, HiddenDim] or [Batch, 1, HiddenDim]")
        batch = shape[0]
        if not 1 <= batch <= 8:
            raise ValueError("Batch must be in [1, 8]")
        dynamic_batch = self.dynamic_batch
        if dynamic_batch is not None and batch != dynamic_batch:
            if not x.is_cuda or x.dtype != torch.float16 or not x.is_contiguous():
                raise TypeError("x must be contiguous CUDA float16")
            raise ValueError("input batch must match the dynamic B packing")
        buffers = self._buffers
        try:
            return w4a16_marlin_sentinel_wmma(
                x,
                buffers["gamma"],
                buffers["qweight"],
                buffers["zeros"],
                buffers["scales"],
                self.out_dim,
                self.eps,
                buffers["bias"],
                buffers["workspace"],
                buffers["locks"],
                self.stripe_n,
                dynamic_b=dynamic_batch is not None,
                split_k=self.split_k,
                residual=residual,
            )
        except RuntimeError as error:
            if not x.is_cuda or x.dtype != torch.float16 or not x.is_contiguous():
                raise TypeError("x must be contiguous CUDA float16") from error
            raise
