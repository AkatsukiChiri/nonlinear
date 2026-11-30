"""Compare both prepared C++ callables over the same LayerNorm buffers."""

import csv
from functools import partial
from pathlib import Path

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager
from layers.fused_rmsnorm_linear_w4a16_marlin.cuda import _load_extension
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


@torch.inference_mode()
def main() -> None:
    extension = _load_extension()
    k = 4096
    with Path("dispatch.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("projection", "batch", "trial", "prepared_us", "fast_us"))
        for projection, n, tile, split, statistics in (
            ("qkv", 6144, 64, 16, "tensor_core"),
            ("gate-up", 28672, 256, 2, "stable"),
        ):
            torch.manual_seed(17)
            codes = _pack_awq(torch.randint(16, (k, n), device="cuda", dtype=torch.uint8))
            zeros = _pack_awq(torch.full((k // 128, n), 8, device="cuda", dtype=torch.uint8))
            scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float16) / 512
            gamma = torch.randn(k, device="cuda", dtype=torch.float16)
            beta = torch.randn_like(gamma) / 8
            for batch in range(1, 5):
                layer = FusedLayerNormLinearW4A16Marlin(
                    codes, zeros, scales, gamma, beta, 1e-5,
                    dynamic_batch=batch, stripe_n=tile, split_k=split,
                )
                x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
                prepared = layer.prepare_decode(statistics=statistics)
                fast = extension.prepare_layernorm_decode_fast(
                    layer.gamma, layer.qweight, layer.zeros, layer.scales, n, tile,
                    layer.eps, layer.workspace, layer.locks, batch, split,
                    statistics == "stable", layer.mean_correction, layer.affine_offset,
                )
                for sample in (x, x.unsqueeze(1), (-x).contiguous()):
                    torch.testing.assert_close(fast(sample), prepared(sample), atol=0, rtol=0)
                paths = {"prepared": partial(prepared, x), "fast": partial(fast, x)}
                for trial in range(1, 4):
                    timings = measure_eager(paths, 200)
                    writer.writerow((projection, batch, trial, timings["prepared"], timings["fast"]))
                handle.flush()
                print(f"{projection} BS={batch}: done", flush=True)


if __name__ == "__main__":
    main()
