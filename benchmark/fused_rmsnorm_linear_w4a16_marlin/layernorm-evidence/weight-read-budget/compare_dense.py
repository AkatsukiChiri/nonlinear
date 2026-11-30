"""Compare Graph and eager latency over identical prepared weights and scratch."""

import csv
from functools import partial
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import measure_graph
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


def load_extension(path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location(path.stem, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@torch.inference_mode()
def main() -> None:
    extensions = {
        name: load_extension(Path(directory) / "nonlinear_w4a16_marlin_sentinel.so")
        for name, directory in zip(("control", "candidate"), sys.argv[1:3])
    }
    k, n = 4096, int(sys.argv[6])
    stripe, split = map(int, sys.argv[4:6])
    torch.manual_seed(17)
    codes = _pack_awq(torch.randint(16, (k, n), device="cuda", dtype=torch.uint8))
    zeros = _pack_awq(torch.full((k // 128, n), 8, device="cuda", dtype=torch.uint8))
    scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float16) / 512
    gamma = torch.randn(k, device="cuda", dtype=torch.float16)
    beta = torch.randn_like(gamma) / 8
    with Path(sys.argv[3]).open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("batch", "trial", "path", "eager_us", "graph_us", "stripe", "split"))
        for batch in range(1, 5):
            layers = {
                mode: FusedLayerNormLinearW4A16Marlin(
                    codes, zeros, scales, gamma, beta, 1e-5,
                    dynamic_batch=batch, stripe_n=stripe, split_k=split,
                    dense_pair=mode == "candidate",
                )
                for mode in extensions
            }
            x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
            paths = {}
            for mode, extension in extensions.items():
                layer = layers[mode]
                weight = layer.qweight
                if mode == "control" and "--reserved-pair" in sys.argv[7:]:
                    stripes = weight.shape[1] * 2 // stripe
                    layout = weight.view(64, stripes, 4, 16, 2, 32, 2)
                    weight = layout.transpose(4, 5).contiguous().view_as(weight)
                paths[mode] = partial(extension.prepare_layernorm_decode(
                    layer.gamma, weight, layer.zeros, layer.scales, n, stripe,
                    layer.eps, layer.workspace, layer.locks, batch, split, True,
                    layer.mean_correction, layer.affine_offset,
                ), x)
            torch.testing.assert_close(paths["candidate"](), paths["control"](), atol=1e-3, rtol=1e-3)
            for trial in range(1, 4):
                eager = measure_eager(paths, 160)
                graph = measure_graph(paths, 100, 32)
                for mode in paths:
                    writer.writerow((batch, trial, mode, eager[mode], graph[mode], stripe, split))
            handle.flush()


if __name__ == "__main__":
    main()
