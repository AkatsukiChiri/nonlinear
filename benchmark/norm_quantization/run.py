"""Run the upstream quantizer and evaluate two activation orders on its weights."""

import argparse
from collections.abc import Callable
import csv
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

import torch
from torch import Tensor, nn

from .order import activation_graph, calibrate, llama_sites

ROTATION_CHUNK_ELEMENTS = 64 * 1024 * 1024


def report(
    args: argparse.Namespace,
    model: nn.Module,
    batches: list,
    forward: Callable,
    evaluate: Callable[[], dict[str, float]],
) -> None:
    dynamic = args.dynamic_per_token
    sites = llama_sites(model, args.recipe)
    if dynamic:
        print("Evaluating dynamic per-token Norm → Quant baseline", flush=True)
        with activation_graph(sites, dynamic=True, quant_before_norm=False):
            normal = evaluate()
    else:
        print("Evaluating upstream Norm → Quant baseline", flush=True)
        normal = evaluate()
    with activation_graph(sites, dynamic=dynamic):
        if not dynamic:
            print(f"Calibrating Quant → Dequant → RMSNorm ({args.passes} passes)", flush=True)
            calibrate(sites, batches, forward, args.passes)
        print("Evaluating Quant → Dequant → RMSNorm", flush=True)
        swapped = evaluate()
    deltas = {
        dataset: {
            "delta_ppl": swapped[dataset] - value,
            "delta_nll": math.log(swapped[dataset] / value),
        }
        for dataset, value in normal.items()
    }
    write_report(args, {
        "calibration_batches": len(batches),
        "calibration_passes": 0 if dynamic else args.passes,
        "activation_scale": "dynamic_per_token" if dynamic else "static_per_tensor",
        "swapped_path": "quant_dequant_rmsnorm",
        "normal_ppl": normal,
        "swapped_ppl": swapped,
        "delta": deltas,
        **public_comparison(args, normal),
        "swapped_sites": {
            site.name: {
                "scale": None if site.scale is None else site.scale.item(),
                "rmsnorm_epsilon": site.norm.variance_epsilon,
                ("upstream_static_scales" if dynamic else "baseline_scales"): [
                    quantizer.scale.item() for quantizer in site.quantizers
                ],
            }
            for site in sites
        },
    })


def public_comparison(
    args: argparse.Namespace, measured: dict[str, float],
) -> dict[str, float | None]:
    public = args.public_wikitext2_ppl
    return {
        "public_wikitext2_ppl": public,
        "measured_minus_public_wikitext2_ppl": (
            None if public is None else measured["wikitext2"] - public
        ),
    }


def write_report(args: argparse.Namespace, results: dict[str, object]) -> None:
    revision = subprocess.run(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    args.output.write_text(json.dumps({
        "recipe": args.recipe,
        "checkout": str(args.checkout),
        "upstream_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "upstream_args": args.upstream,
        "runtime": getattr(args, "runtime", {}),
        "quark_rotation": getattr(args, "quark_rotation", None),
        **results,
    }, indent=2, allow_nan=False) + "\n")
    print(f"Results written to {args.output}", flush=True)


def run_quark(args: argparse.Namespace, entry: Path) -> None:
    import quark.contrib.llm_eval as quark_eval
    import quark.torch.algorithm.rotation.rotation_utils as rotation_utils
    import quark.torch.utils.llm as quark_llm

    upstream_eval = quark_eval.eval_model
    upstream_loader = quark_llm.get_calib_dataloader
    upstream_rotate = rotation_utils.rotate_with_size
    upstream_fold = rotation_utils.transform_rms_norm_and_linear
    upstream_build_hadamard = rotation_utils.build_input_rotation_int8
    hadamard_buffers = {}
    batches = []

    def rotate(
        x: Tensor, rotation_size: int | None = None,
        rotation_matrix: Tensor | None = None,
    ) -> Tensor:
        if x.ndim != 2 or x.numel() <= ROTATION_CHUNK_ELEMENTS:
            return upstream_rotate(x, rotation_size, rotation_matrix)
        # Rows are independent in the upstream FP64 x @ rotation operation.
        rotated = torch.empty_like(x)
        rows = max(1, ROTATION_CHUNK_ELEMENTS // x.shape[1])
        for start in range(0, x.shape[0], rows):
            chunk = slice(start, start + rows)
            rotated[chunk] = upstream_rotate(x[chunk], rotation_size, rotation_matrix)
        return rotated

    def fold_norm(norm: nn.Module, next_modules: list[nn.Module]) -> None:
        modules = list(next_modules)
        if len(modules) == 1 and isinstance(modules[0], nn.Linear):
            linear = modules[0]
            if (linear.weight.is_cuda and linear.weight.numel() > ROTATION_CHUNK_ELEMENTS
                    and linear.bias is None and getattr(norm, "bias", None) is None):
                # Quark's FP64 fold needs two full-size temporaries for the LM head.
                weight_device, norm_device = linear.weight.device, norm.weight.device
                linear.weight.data = linear.weight.data.cpu()
                norm.weight.data = norm.weight.data.cpu()
                try:
                    upstream_fold(norm, modules)
                finally:
                    norm.weight.data = norm.weight.data.to(norm_device)
                    linear.weight.data = linear.weight.data.to(weight_device)
                return
        upstream_fold(norm, modules)

    def build_hadamard(
        rotation_matrix: Tensor, rotation_size: int, block_factor: int | None,
    ) -> Tensor:
        if not rotation_matrix.is_cuda or rotation_size ** 2 <= ROTATION_CHUNK_ELEMENTS:
            return upstream_build_hadamard(rotation_matrix, rotation_size, block_factor)
        # R4's dense export buffer is read-only and identical across Llama blocks.
        # The online transform still uses the original compact Hadamard factors.
        key = (rotation_matrix.device, rotation_size, block_factor)
        base = rotation_matrix.cpu()
        cached = hadamard_buffers.get(key)
        if cached is not None and torch.equal(base, cached[0]):
            return cached[1]
        buffer = upstream_build_hadamard(base, rotation_size, block_factor).to(
            rotation_matrix.device,
        )
        hadamard_buffers[key] = (base, buffer)
        return buffer

    def capture_loader(*loader_args: object, **kwargs: object) -> object:
        loader = upstream_loader(*loader_args, **kwargs)
        if not args.fp16_only:
            batches.extend(loader)
        return loader

    def paired_eval(
        config: argparse.Namespace,
        model: nn.Module,
        device: str,
        **kwargs: object,
    ) -> None:
        def evaluate() -> dict[str, float]:
            with TemporaryDirectory(prefix="norm-quant-quark-") as directory:
                upstream_eval(
                    config, model, device, save_metrics_to_csv=True,
                    output_dir=directory, multimodal=kwargs.get("multimodal", False),
                )
                with (Path(directory) / "evaluation_metrics.csv").open() as stream:
                    metrics = dict(csv.reader(stream))
                return {"wikitext2": float(metrics["Perplexity"])}

        def forward(batch: Tensor | dict[str, Tensor]) -> None:
            if isinstance(batch, Tensor):
                model.model(batch.to(model.device), use_cache=False)
            else:
                inputs = {key: value.to(model.device) for key, value in batch.items()}
                inputs.pop("labels", None)
                model.model(**inputs, use_cache=False)

        if config.evaluation_dataset != "wikitext" or config.use_ppl_eval_for_kv_cache:
            raise ValueError("the Quark adapter requires standard WikiText-2 PPL")
        if args.public_wikitext2_ppl is not None and config.num_eval_data != -1:
            raise ValueError("use full WikiText-2 evaluation to compare with public PPL")
        args.runtime = {
            "amd_quark": importlib.metadata.version("amd-quark"),
            "transformers": importlib.metadata.version("transformers"),
            "torch": torch.__version__,
            "dtype": str(next(model.parameters()).dtype),
            "evaluated_text_rows": config.num_eval_data,
        }
        if args.fp16_only:
            measured = evaluate()
            write_report(args, {"fp16_ppl": measured, **public_comparison(args, measured)})
        else:
            report(args, model, batches, forward, evaluate)

    with TemporaryDirectory(prefix="norm-quant-rotation-") as directory:
        upstream_argv = sys.argv.copy()
        if not args.fp16_only and "--quant_algo_config_file" not in args.upstream:
            from quark.torch.quantization.config.algo_configs import ROTATION_MAP

            config = ROTATION_MAP["llama"].to_dict()
            rotations = dict.fromkeys(("r1", "r2", "r3", "r4"), True)
            config.update(rotations)
            args.quark_rotation = rotations
            config_path = Path(directory) / "quarot.json"
            config_path.write_text(json.dumps(config) + "\n")
            upstream_argv.extend(["--quant_algo_config_file", "rotation", str(config_path)])
        with patch.object(quark_llm, "get_calib_dataloader", capture_loader), \
                patch.object(quark_eval, "eval_model", paired_eval), \
                patch.object(rotation_utils, "rotate_with_size", rotate), \
                patch.object(rotation_utils, "transform_rms_norm_and_linear", fold_norm), \
                patch.object(rotation_utils, "build_input_rotation_int8", build_hadamard), \
                patch.object(sys, "argv", upstream_argv):
            runpy.run_path(str(entry), run_name="__main__")


def import_entry(entry: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("prefixquant_entry", entry)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {entry}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_prefixquant(args: argparse.Namespace, entry: Path) -> None:
    upstream = import_entry(entry)
    upstream_loader = upstream.get_loaders
    upstream_ppl = upstream.test_ppl
    batches = []

    def capture_loader(*loader_args: object, **kwargs: object) -> object:
        result = upstream_loader(*loader_args, **kwargs)
        if not batches:
            batches.extend(input_ids for input_ids, _ in result[0])
        return result

    def paired_ppl(
        config: argparse.Namespace,
        model: nn.Module,
        tokenizer: object,
        prefix_cache: object,
        datasets: list[str],
    ) -> dict[str, float]:
        normal = {}

        def evaluate() -> dict[str, float]:
            result = upstream_ppl(config, model, tokenizer, prefix_cache, datasets)
            if not normal:
                normal.update(result)
            return result

        def forward(batch: Tensor) -> None:
            model.model(
                batch.to(model.device), past_key_values=prefix_cache, use_cache=False,
            )

        report(args, model, batches, forward, evaluate)
        return normal

    with patch.object(upstream, "get_loaders", capture_loader), \
            patch.object(upstream, "test_ppl", paired_ppl):
        upstream.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("quark", "prefixquant"))
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument(
        "--dynamic-per-token", action="store_true",
        help="derive an activation scale for each token in both Quark experiment paths",
    )
    parser.add_argument("--public-wikitext2-ppl", type=float)
    parser.add_argument("--fp16-only", action="store_true",
                        help="evaluate the unquantized Quark model and write its PPL")
    local = sys.argv[1:]
    upstream = []
    if "--" in local:
        index = local.index("--")
        local, upstream = local[:index], local[index + 1:]
    args = parser.parse_args(local)
    if not upstream:
        parser.error("pass upstream arguments after --")
    if args.passes < 2:
        parser.error("--passes must be at least 2")
    if args.dynamic_per_token and (args.recipe != "quark" or args.fp16_only):
        parser.error("--dynamic-per-token requires the Quark W8A8 paired experiment")
    if args.dynamic_per_token and args.public_wikitext2_ppl is not None:
        parser.error("the dynamic per-token baseline uses a different recipe from the public PPL")
    if args.public_wikitext2_ppl is not None and (
        not math.isfinite(args.public_wikitext2_ppl)
        or args.public_wikitext2_ppl <= 0
    ):
        parser.error("--public-wikitext2-ppl must be finite and positive")
    if "--skip_quantization" in upstream:
        parser.error("use --fp16-only on the runner to measure the FP16 baseline")
    if args.fp16_only:
        if args.recipe != "quark":
            parser.error("--fp16-only is supported by the Quark adapter")
        upstream += ["--skip_quantization", "--data_type", "float16"]
    elif args.recipe == "quark":
        defaults = {"--quant_scheme": "int8", "--quant_algo": "rotation",
                    "--data_type": "float16"}
        for option, value in defaults.items():
            if not any(arg == option or arg.startswith(f"{option}=") for arg in upstream):
                upstream += [option, value]
    args.upstream = upstream
    args.checkout = args.checkout.resolve()
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("--output already exists")
    if not args.output.parent.is_dir():
        parser.error("--output parent directory does not exist")

    if args.recipe == "quark":
        entry = args.checkout / "examples/torch/language_modeling/llm_ptq/quantize_quark.py"
        runner = run_quark
    else:
        entry = args.checkout / "main.py"
        runner = run_prefixquant
    if not entry.is_file():
        parser.error(f"upstream entrypoint not found at {entry}")

    with patch.object(sys, "argv", [str(entry), *args.upstream]), \
            patch.object(sys, "path", [str(entry.parent), *sys.path]):
        runner(args, entry)
    if not args.output.is_file():
        raise RuntimeError("upstream did not run paired evaluation")


if __name__ == "__main__":
    main()
