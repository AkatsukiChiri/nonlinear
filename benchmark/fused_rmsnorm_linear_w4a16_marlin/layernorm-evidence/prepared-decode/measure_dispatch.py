import csv
import sys
from functools import partial

import torch
from layers.fused_rmsnorm_linear_w4a16_marlin.cuda import _load_extension
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager

with torch.inference_mode(), open(sys.argv[1], "x", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(("batch", "trial", "module_eager_us", "prebound_eager_us"))
    torch.manual_seed(17)
    k, n = 4096, 6144
    codes = _pack_awq(torch.randint(16, (k, n), device="cuda", dtype=torch.uint8))
    zeros = _pack_awq(torch.full((k // 128, n), 8, device="cuda", dtype=torch.uint8))
    scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float16) / 512
    gamma = torch.randn(k, device="cuda", dtype=torch.float16)
    beta = torch.randn_like(gamma) / 8
    launch = _load_extension().w4a16_marlin_sentinel_wmma
    for batch in range(1, 5):
        x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
        layer = FusedLayerNormLinearW4A16Marlin(
            codes, zeros, scales, gamma, beta, 1e-5, dynamic_batch=batch, stripe_n=64, split_k=16,
        )
        paths = {
            "module": partial(layer, x, statistics="tensor_core"),
            "prebound": partial(
                launch, x, layer.gamma, layer.qweight, layer.zeros, layer.scales,
                n, 64, layer.eps, None, layer.workspace, layer.locks, True, 16,
                None, False, layer.mean_correction, layer.affine_offset,
            ),
        }
        torch.testing.assert_close(paths["module"](), paths["prebound"](), atol=0, rtol=0)
        for trial in range(1, 4):
            result = measure_eager(paths, 250)
            writer.writerow((batch, trial, result["module"], result["prebound"]))
