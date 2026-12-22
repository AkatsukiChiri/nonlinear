"""Matched symmetric per-row projections. Run on the default CUDA stream."""
import ctypes as ct
import os
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import linear

lib = ct.CDLL(os.environ["NONL_MATCHED_LIBRARY"])
lib.encode.argtypes = [ct.c_int] + [ct.c_void_p]*3 + [ct.c_int]*2 + [ct.c_void_p]
lib.project.argtypes = [ct.c_int] + [ct.c_void_p]*6 + [ct.c_int]*2 + [ct.c_void_p]


def encode(x: Tensor, bits: int) -> tuple[Tensor, Tensor]:
    n, k = x.shape
    assert x.is_cuda and x.is_contiguous() and x.dtype == torch.half
    assert bits in (4, 8) and k % 32 == 0
    codes = torch.empty((n, k*bits//8), device=x.device,
                        dtype=torch.uint8 if bits == 4 else torch.int8)
    scales = torch.empty(n, device=x.device)
    if lib.encode(bits, x.data_ptr(), codes.data_ptr(), scales.data_ptr(), n, k, 0):
        raise RuntimeError("encode launch failed")
    return codes, scales


class Projection:
    """Merge projections sharing a single activation before quantization."""

    def __init__(self, modules: list[nn.Linear], bits: int, backend: Any) -> None:
        self.bits, self.backend = bits, backend
        weight = torch.cat([m.weight for m in modules]) if len(modules) > 1 else modules[0].weight
        self.bias = torch.cat([m.bias for m in modules]) if modules[0].bias is not None else None
        self.n, self.k = weight.shape
        assert self.n % 4 == 0 and self.k <= 16384
        if bits == 16:
            self.weight = weight
            return
        self.w, self.sw = encode(weight, bits)
        self.a, self.sa = encode(weight[:1], bits)
        self.y = weight.new_empty(1, self.n)
        self.qargs = (bits, self.a.data_ptr(), self.sa.data_ptr(), 1, self.k, 0)
        self.args = (bits, self.a.data_ptr(), self.w.data_ptr(), self.sa.data_ptr(),
                     self.sw.data_ptr(), self.bias.data_ptr() if self.bias is not None else None,
                     self.y.data_ptr(), self.n, self.k, 0)

    def __call__(self, x: Tensor, mark: Any) -> Tensor:
        if self.bits == 16:
            mark("Linear")
            return linear(x, self.weight, self.bias)
        mark("Quant")
        if len(x) == 1:
            if lib.encode(self.bits, x.data_ptr(), *self.qargs[1:]):
                raise RuntimeError("quant launch failed")
            mark("Linear")
            if lib.project(*self.args):
                raise RuntimeError("gemv launch failed")
            return self.y
        a, sa = encode(x.contiguous(), self.bits)
        mark("Linear")
        acc = (self.backend.matmul(a, self.w) if self.bits == 4
               else torch._int_mm(a, self.w.T))
        y = acc.float() * sa[:, None] * self.sw
        return (y if self.bias is None else y + self.bias).half()
