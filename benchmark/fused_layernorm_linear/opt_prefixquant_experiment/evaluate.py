"""Calibrate PrefixQuant for pre-LayerNorm OPT and compare W4A4 decode paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from benchmark.fused_layernorm_linear.quality_experiment.evaluate import (
    Comparison, decode, nll, prefill, score,
)
from benchmark.fused_layernorm_linear.quality_experiment.opt_reference import (
    Mode, Projection, QuantizedOPTDecode, quantize,
)
from benchmark.norm_quantization.w4a4_experiment.evaluate import (
    cached_dataset, hadamard_transform,
)
from layers.fused_layernorm_linear import LayerNormLinearWeight, make_workspace
from layers.fused_rmsnorm_linear_w4a4 import pack_weight

SITES = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
FC2_SIGN_SEED = 2
MODES: tuple[Mode, ...] = ("static", "norm_quant", "fake", "kernel")
Cache = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def upstream() -> Any:
    """Load the local checkout while preserving the project's Transformers version."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "third_party/PrefixQuant"))
    try:
        import fast_hadamard_transform  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["fast_hadamard_transform"] = SimpleNamespace(
            hadamard_transform=hadamard_transform,
        )
    from quantize.quantizer import UniformAffineQuantizer
    from utils import data_utils, hadamard_utils, quant_utils, rotation_utils

    return SimpleNamespace(
        quantizer=UniformAffineQuantizer, data=data_utils, had=hadamard_utils,
        quant=quant_utils, rotation=rotation_utils,
    )


def rotate(
    model: nn.Module, pq: Any, center_kv_bias: bool = False, randomize_fc2: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Fold affine parameters and preserve the all-ones direction of LayerNorm."""
    decoder = model.model.decoder
    layers = decoder.layers
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False
    model.config.num_key_value_heads = model.config.num_attention_heads
    width = model.config.hidden_size
    norms = [(decoder, "final_layer_norm")]
    for layer in layers:
        norms.extend(((layer, "self_attn_layer_norm"), (layer, "final_layer_norm")))
    epsilons = [getattr(owner, name).eps for owner, name in norms]

    pq.rotation.fuse_layer_norms(model)
    device = torch.device("cuda")
    q = pq.had.random_hadamard_matrix(width, device)
    unit = q.new_full((width,), 1 / math.sqrt(width))
    direction = unit - q.T @ unit
    norm_sq = direction.dot(direction)
    if norm_sq.item() > 1e-20:
        q -= (2 / norm_sq) * torch.outer(q @ direction, direction)
    torch.testing.assert_close(q @ unit, unit, atol=1e-7, rtol=0)
    original = pq.rotation.get_orthogonal_matrix

    def orthogonal(size: int, mode: str, device: torch.device) -> torch.Tensor:
        return q if size == width else original(size, mode, device)

    with patch.object(pq.rotation, "get_orthogonal_matrix", orthogonal):
        pq.rotation.rotate_model(model, rotate_mode="hadamard", online=not randomize_fc2)

    fc2_signs = None
    if randomize_fc2:
        generator = torch.Generator().manual_seed(FC2_SIGN_SEED)
        signs = torch.randint(0, 2, (model.config.ffn_dim,), generator=generator) * 2 - 1
        for layer in layers:
            # Apply the same signs to FC2's input and its weight columns before Hadamard.
            layer.fc2.weight.mul_(signs.to(layer.fc2.weight))
            pq.had.apply_exact_had_to_linear(layer.fc2)
        fc2_signs = signs.to(device=device, dtype=torch.float32)

    # OPT has no RoPE. Rotate Q and K in the same head basis offline.
    heads = model.config.num_attention_heads
    dim = width // heads
    qk = original(dim, "hadamard", device)
    for layer in layers:
        for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj):
            weight = projection.weight
            groups = weight.to(qk).view(heads, dim, width)
            weight.data = (qk.T @ groups).reshape_as(weight).to(weight)
            bias = projection.bias
            bias.data = (bias.to(qk).view(heads, dim) @ qk).flatten().to(bias)
        if center_kv_bias:
            # A constant K shift adds the same offset to every unmasked logit.
            layer.self_attn.k_proj.bias.zero_()
            value_bias = layer.self_attn.v_proj.bias
            output = layer.self_attn.out_proj
            # Softmax weights sum to one, so the constant V shift moves past attention.
            output.bias.copy_((output.bias.double()
                               + output.weight.double() @ value_bias.double()).to(output.bias))
            value_bias.zero_()

    for (owner, name), eps in zip(norms, epsilons, strict=True):
        setattr(owner, name, nn.LayerNorm(width, eps=eps, elementwise_affine=False))
    model.cuda()
    had, order = pq.had.get_hadK(model.config.ffn_dim)
    had = had.cuda() if had is not None else None

    def rotate_fc2(x: torch.Tensor) -> torch.Tensor:
        values = x.float()
        if fc2_signs is not None:
            values = values * fc2_signs
        return pq.had.matmul_hadU_cuda(values.contiguous(), had, order).to(x.dtype)

    return rotate_fc2


def fork_cache(prefix: Cache, batch: int) -> DynamicCache:
    return DynamicCache.from_legacy_cache(
        tuple((k.expand(batch, -1, -1, -1), v.expand(batch, -1, -1, -1))
              for k, v in prefix),
    )


def prefix_tokens(model: nn.Module, inputs: torch.Tensor, bos: int) -> list[int]:
    counts, ids = [], Counter()
    outliers: list[torch.Tensor] = []

    def inspect(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        maxima = args[0].abs().amax(-1).view(-1, inputs.size(1)).float()
        outliers.append(maxima > 64 * maxima.median(-1, keepdim=True).values)

    with ExitStack() as hooks:
        for layer in model.model.decoder.layers:
            handle = layer.fc2.register_forward_pre_hook(inspect, prepend=True)
            hooks.callback(handle.remove)
        for batch in inputs.split(4):
            outliers.clear()
            model.model.decoder(input_ids=batch, use_cache=False)
            mask = torch.stack(outliers, dim=1)
            counts.append(mask.sum(-1).cpu())
            hits = mask[..., 1:].nonzero()
            ids.update(batch[hits[:, 0], hits[:, 2] + 1].tolist())
    count = math.ceil(torch.cat(counts).float().mean(0).max().item())
    if len(ids) == 1 and ids.most_common(1)[0][1] < 0.1 * len(inputs):
        ids.clear()
    return [token for token, _ in ids.most_common(count)] + [bos]


def sites(layer: nn.Module) -> dict[str, nn.Linear]:
    return {name: getattr(layer.self_attn if name.endswith("_proj") else layer, name)
            for name in SITES}


@dataclass
class Samples:
    inputs: dict[str, list[torch.Tensor]]
    kv: dict[str, list[torch.Tensor]]
    hidden: list[torch.Tensor]
    target: list[torch.Tensor]


def collect(
    model: nn.Module, inputs: torch.Tensor, prefix: Cache, stride: int, block_tokens: int,
) -> list[Samples]:
    records = []
    with ExitStack() as hooks:
        for layer in model.model.decoder.layers:
            sample = Samples({name: [] for name in SITES}, {"k_proj": [], "v_proj": []}, [], [])
            records.append(sample)

            def save_input(
                module: nn.Module, args: tuple[torch.Tensor, ...], *, dest: list[torch.Tensor],
            ) -> None:
                x = args[0].view(-1, inputs.size(1), args[0].size(-1))
                dest.append(x[:, ::stride].cpu())

            def save_output(
                module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor,
                *, dest: list[torch.Tensor],
            ) -> None:
                dest.append(output[:, ::stride].cpu())

            def save_block(
                module: nn.Module, args: tuple[torch.Tensor, ...], kwargs: dict[str, Any],
                out: tuple[torch.Tensor, ...], *, record: Samples,
            ) -> None:
                if not record.hidden:
                    hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    record.hidden.append(hidden[:2, :block_tokens].cpu())
                    record.target.append(out[0][:2, :block_tokens].cpu())

            handle = layer.register_forward_hook(partial(save_block, record=sample), with_kwargs=True)
            hooks.callback(handle.remove)
            for name, module in sites(layer).items():
                handle = module.register_forward_pre_hook(partial(save_input, dest=sample.inputs[name]))
                hooks.callback(handle.remove)
                if name in sample.kv:
                    handle = module.register_forward_hook(partial(save_output, dest=sample.kv[name]))
                    hooks.callback(handle.remove)
        for batch in inputs.split(4):
            model.model.decoder(input_ids=batch, past_key_values=fork_cache(prefix, len(batch)),
                                use_cache=True)
    return records


def static_scale(pq: Any, data: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    maxima = data.abs().amax((0, 1)).float()
    quantizer = pq.quantizer(
        4, data.shape, asym=False, group_size=group_size, quant_type="activation",
        quantized_item_stat=maxima,
    )
    initial = quantizer.scale.detach().flatten().clone()
    pq.quant.tensor_mse_init_static(quantizer, data.float())
    return quantizer.scale.detach().flatten().clamp(1e-4, 1e4), initial


def static_qdq(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    groups = x.float().reshape(*x.shape[:-1], scale.numel(), -1)
    scale = scale[:, None]
    return ((groups / scale).round().clamp(-8, 7) * scale).reshape_as(x)


@dataclass
class PrefixProjection(Projection):
    scale: torch.Tensor | None = None
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None
    full_weight: torch.Tensor | None = None
    use_w4: bool = True
    use_a4: bool = True
    dynamic_a4: bool = False

    def linear(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.use_w4:
            return super().linear(x, dtype)
        if self.full_weight is None:
            raise RuntimeError("Missing unquantized weight for precision ablation")
        return F.linear(x.to(dtype), self.full_weight, self.bias.to(dtype))

    def plain(self, x: torch.Tensor) -> torch.Tensor:
        if self.transform is not None:
            x = self.transform(x)
        if not self.use_a4:
            return self.linear(x, x.dtype)
        activation = self.qdq(x) if self.dynamic_a4 else static_qdq(x, self.scale)
        return self.linear(activation, x.dtype)

    def normalized(self, x: torch.Tensor, eps: float, mode: Mode) -> torch.Tensor:
        if mode != "static" and self.use_a4:
            return super().normalized(x, eps, mode)
        return self.plain(F.layer_norm(x.float(), (x.size(-1),), eps=eps).to(x.dtype))


class PrefixOPT(QuantizedOPTDecode):
    prefill_mode: Mode = "static"

    def __init__(self, model: nn.Module) -> None:
        self.layers = list(model.model.decoder.layers)
        self.native = [layer.forward for layer in self.layers]
        self.mode: Mode = "static"
        self.capturing = False
        self.audit_step = 0
        self.audit: list[dict[str, Any]] = []
        self.kernel_projections = 0
        self.wrapped: list[Callable[..., Any]] = []
        self.kv_scales: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.use_kv4 = True
        self.dynamic_kv = False

    def precision(
        self, weight: bool, activation: str, cache: bool, *,
        dynamic_a4: bool = False, dynamic_kv: bool = False, dynamic_fc2: bool = False,
    ) -> None:
        self.use_kv4 = cache
        self.dynamic_kv = dynamic_kv
        enabled = set(activation.split(","))
        for forward in self.wrapped:
            for name, projection in zip(("qkv", "fc1", "out", "fc2"), forward.args[1:], strict=True):
                projection.use_w4 = weight
                projection.use_a4 = activation == "all" or name in enabled
                projection.dynamic_a4 = dynamic_a4 or (dynamic_fc2 and name == "fc2")

    def quantize_kv(
        self, index: int, key: torch.Tensor, value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_kv4:
            return key, value
        if self.dynamic_kv:
            k_codes, k_scale = quantize(key, 4)
            v_codes, v_scale = quantize(value, 4)
            return (k_codes * k_scale).to(key.dtype), (v_codes * v_scale).to(value.dtype)
        k_scale, v_scale = self.kv_scales[index]
        return (static_qdq(key.transpose(1, 2).flatten(2), k_scale)
                .view_as(key.transpose(1, 2)).transpose(1, 2).to(key.dtype),
                static_qdq(value.transpose(1, 2).flatten(2), v_scale)
                .view_as(value.transpose(1, 2)).transpose(1, 2).to(value.dtype))


def weight_codes(pq: Any, linear: nn.Linear, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = linear.weight
    quantizer = pq.quantizer(
        4, weight.shape, asym=False, quantized_item_stat=weight, quant_type="weight",
    )
    pq.quant.weight_layer_mse_init(
        SimpleNamespace(weight=weight, weight_quantizer=quantizer), data.contiguous(),
    )
    scale = quantizer.scale.detach().clamp(1e-4, 1e4)
    return (weight / scale).round().clamp(-8, 7).to(torch.int8), scale.flatten().float()


def block_mse(
    forward: Callable[..., Any], hidden: torch.Tensor, target: torch.Tensor,
    prefix: tuple[torch.Tensor, torch.Tensor], scales: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """Use PrefixQuant's coarse/fine clipping search against the OPT block output."""
    batch, length, _ = hidden.shape
    prefix_len = prefix[0].size(-2)
    positions = torch.arange(prefix_len, prefix_len + length, device=hidden.device)
    keys = torch.arange(prefix_len + length, device=hidden.device)
    mask = (keys <= positions[:, None])[None, None]

    def error() -> float:
        cache = DynamicCache()
        # forward receives the original layer index and expects earlier cache slots.
        cache.update(*prefix, forward.args[0])
        output, _ = forward(hidden, attention_mask=mask, past_key_value=cache, use_cache=True,
                            cache_position=positions)
        return F.mse_loss((output[0] + output[1]).float() if isinstance(output, tuple)
                          else output.float(), target.float()).item()

    for scale, initial in scales:
        previous = error()
        best_error, best_factor = previous, None
        best_scale = scale.clone()
        for low, high, steps in ((0.25, 0.95, 8), (-0.05, 0.05, 10)):
            if low < 0:
                if best_factor is None:
                    continue
                low, high = best_factor + low, best_factor + high
            for factor in torch.linspace(low, high, steps).tolist():
                scale.copy_((initial * factor).clamp(1e-4, 1e4))
                loss = error()
                if loss < best_error:
                    best_error, best_factor = loss, factor
                    best_scale.copy_(scale)
        scale.copy_(best_scale)


def fc2_relative_scale(
    activation: torch.Tensor, projection: PrefixProjection,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fit one static FC2 step size with equal weight across calibration tokens."""
    values = activation.flatten(0, 1).float()
    maxima = values.abs().amax(-1)
    typical, p90, p99, upper = torch.quantile(
        maxima, maxima.new_tensor([0.5, 0.9, 0.99, 1.0]),
    ).unbind()
    initial = projection.scale
    if initial is None:
        raise RuntimeError("Missing FC2 scale")
    expected = F.linear(values, projection.weight)
    # Ignore variation in token energy when ranking candidate clipping thresholds.
    energy = expected.square().mean(-1)
    floor = (energy.median() * 1e-3).clamp_min(1e-12)
    denominator = energy.clamp_min(floor)
    candidates = torch.cat((
        torch.linspace(0.25, 2.0, 15, device=values.device) * (typical * 2 / 15),
        torch.stack((p90, p99, upper)) * (2 / 15), initial,
    )).clamp(1e-4, 1e4)
    best, best_error = initial.clone(), math.inf
    for candidate in candidates.unbind():
        dequantized = static_qdq(values, candidate.view(1))
        actual = F.linear(dequantized, projection.weight)
        loss = ((actual - expected).square().mean(-1) / denominator).mean().item()
        if loss < best_error:
            best, best_error = candidate.view(1), loss
    return best, {
        "median_absmax": typical.item(), "p99_absmax": p99.item(), "max_absmax": upper.item(),
        "baseline_scale": initial.item(), "relative_mse_scale": best.item(),
    }


def calibrate(
    model: nn.Module, pq: Any, samples: list[Samples], prefix: Cache,
    transform: Callable[[torch.Tensor], torch.Tensor], batch: int, run_block_search: bool,
    keep_full_weight: bool = False, relative_fc2: bool = False,
    export_layer: Callable[..., None] | None = None,
) -> PrefixOPT:
    adapter = PrefixOPT(model)
    dim = model.config.hidden_size // model.config.num_attention_heads
    for i, (layer, sample) in enumerate(zip(adapter.layers, samples, strict=True)):
        linears = sites(layer)
        data = {name: torch.cat(parts).cuda() for name, parts in sample.inputs.items()
                if name not in ("k_proj", "v_proj")}
        weights = {name: weight_codes(pq, linear, data["q_proj" if name in ("k_proj", "v_proj") else name])
                   for name, linear in linears.items()}
        act = {name: static_scale(pq, activation, activation.size(-1))
               for name, activation in data.items()}
        kv = [static_scale(pq, torch.cat(sample.kv[name]).cuda(), dim)
              for name in ("k_proj", "v_proj")]
        adapter.kv_scales.append((kv[0][0], kv[1][0]))

        def projection(names: tuple[str, ...], split: int = 1) -> PrefixProjection:
            qweight = torch.cat([weights[name][0] for name in names])
            wscale = torch.cat([weights[name][1] for name in names])
            bias = torch.cat([linears[name].bias.float() for name in names])
            prepared = workspace = None
            if split > 1:
                prepared = LayerNormLinearWeight(
                    pack_weight(qweight), wscale, qweight.sum(-1, dtype=torch.int32), bias, 4,
                )
                workspace = make_workspace(wscale.new_empty((batch, 0)), prepared, split)
            full_weight = None
            if keep_full_weight:
                operands = [linears[name].weight for name in names]
                full_weight = operands[0] if len(operands) == 1 else torch.cat(operands)
            return PrefixProjection(qweight.float() * wscale[:, None], bias, 4,
                                    prepared, workspace, split, act[names[0]][0],
                                    transform if names == ("fc2",) else None, full_weight)

        forward = partial(
            adapter.forward, i, projection(SITES[:3], 4), projection(("fc1",), 2),
            projection(("out_proj",)), projection(("fc2",)),
        )
        if run_block_search:
            hidden, target = sample.hidden[0].cuda(), sample.target[0].cuda()
            prefix_layer = tuple(x.expand(len(hidden), -1, -1, -1) for x in prefix[i])
            block_mse(forward, hidden, target, prefix_layer, list(act.values()) + kv)
        if relative_fc2:
            fc2 = forward.args[-1]
            scale, stats = fc2_relative_scale(data["fc2"], fc2)
            fc2.scale.copy_(scale)
            print(f"FC2 scale block {i + 1}: {stats}", flush=True)
        if export_layer is not None:
            export_layer(i, layer, weights, act, kv)
        adapter.wrapped.append(forward)
        print(f"Calibrated OPT block {i + 1}/{len(adapter.layers)}", flush=True)
    return adapter


def load_protocol(args: argparse.Namespace, tokenizer: Any) -> tuple[dict[str, Any], list[torch.Tensor]]:
    protocol = json.loads(args.protocol.read_text())
    corpus = args.corpus_text.read_bytes()
    if hashlib.sha256(corpus).hexdigest() != protocol["corpus_sha256"]:
        raise ValueError("Evaluation corpus differs from the original OPT run")
    ids = tokenizer.encode(corpus.decode(), add_special_tokens=False)
    width = protocol["prompt_length"] + protocol["continuation_tokens"]
    samples = protocol["window_offsets"]
    if args.groups is not None:
        samples = samples[:args.groups * protocol["batch"]]
    protocol["window_offsets"] = samples
    windows = torch.tensor([ids[i:i + width] for i in samples], device="cuda")
    return protocol, list(windows.split(protocol["batch"]))


def diagnose(
    model: nn.Module, adapter: PrefixOPT, prefix: Cache, windows: list[torch.Tensor],
    prompt_len: int, include_dynamic: bool,
) -> dict[str, Any]:
    configurations = {
        "fp16_adapter": (False, "", False),
        "w4_only": (True, "", False),
        "a4_only": (False, "all", False),
        "kv4_only": (False, "", True),
        "w4a4kv16": (True, "all", False),
        "w4a16kv4": (True, "", True),
        "w4a4kv4": (True, "all", True),
        "a4_qkv_only": (False, "qkv", False),
        "a4_fc1_only": (False, "fc1", False),
        "a4_out_only": (False, "out", False),
        "a4_fc2_only": (False, "fc2", False),
    }
    if include_dynamic:
        configurations.update({
            "kv4_dynamic_only": (False, "", True),
            "w4a4_dynamic_kv16": (True, "all", False),
            "w4a4_dynamic_kv4_static": (True, "all", True),
            "w4a4_dynamic_kv4_dynamic": (True, "all", True),
            "w4a4kv4_dynamic_fc2": (True, "all", True),
        })
    scores = {}
    adapter.install()
    try:
        for name, (weight, activation, cache) in configurations.items():
            adapter.precision(weight, activation, cache,
                              dynamic_a4=name.startswith("w4a4_dynamic"),
                              dynamic_kv=name.endswith("kv4_dynamic") or name == "kv4_dynamic_only",
                              dynamic_fc2=name == "w4a4kv4_dynamic_fc2")
            adapter.mode = "static"
            losses = []
            for window in windows:
                prompt, continuation = window[:, :prompt_len], window[:, prompt_len:]
                state = fork_cache(prefix, len(window))
                model.model.decoder(input_ids=prompt, past_key_values=state, use_cache=True)
                logits = decode(model, state, continuation, adapter)
                losses.extend(nll(logits, continuation[:, 1:]))
            scores[name] = score(losses)
            print(f"Ablation {name} PPL {scores[name]['ppl']:.6f}", flush=True)
    finally:
        adapter.precision(True, "all", True)
        adapter.restore()
    return scores


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "corpus-text", "protocol", "dataset-cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--prefix-samples", default=64, type=int)
    parser.add_argument("--calib-samples", default=8, type=int)
    parser.add_argument("--calib-length", default=1024, type=int)
    parser.add_argument("--sample-stride", default=4, type=int)
    parser.add_argument("--block-tokens", default=256, type=int)
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--diagnostic-dynamic", action="store_true")
    parser.add_argument("--center-kv-bias", action="store_true")
    parser.add_argument("--dynamic-context", action="store_true",
                        help="Use per-token A4 for prefill and untargeted projections, and dynamic KV4")
    parser.add_argument("--fc2-relative-mse", action="store_true",
                        help="Calibrate FC2 A4 using token-relative projection error")
    parser.add_argument("--dynamic-fc2", action="store_true",
                        help="Use per-token A4 at FC2 while keeping the remaining context static")
    parser.add_argument("--randomize-fc2-hadamard", action="store_true",
                        help="Apply fixed random signs before FC2 Hadamard on both operands")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    torch.manual_seed(2)
    torch.set_float32_matmul_precision("highest")
    pq = upstream()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    protocol, windows = load_protocol(args, tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa",
    ).cuda().eval()
    if model.config.model_type != "opt" or not model.config.do_layer_norm_before:
        raise ValueError("Expected pre-LayerNorm OPT")
    prompt_len = protocol["prompt_length"]
    modes = MODES[1:] if args.dynamic_context else MODES
    baseline, losses = [], {mode: [] for mode in ("fp16", "fp16_prefix", *modes)}
    probe = windows[0][:, :prompt_len]
    original_logits = model(probe, use_cache=False).logits
    for window in windows:
        continuation = window[:, prompt_len:]
        logits = decode(model, prefill(model, window[:, :prompt_len]), continuation)
        baseline.append(logits.cpu())
        losses["fp16"].extend(nll(logits, continuation[:, 1:]))
    print(f"FP16 PPL {score(losses['fp16'])['ppl']:.6f}", flush=True)

    start = time.monotonic()
    rotate_fc2 = rotate(model.cpu(), pq, args.center_kv_bias, args.randomize_fc2_hadamard)
    with ExitStack() as hooks:
        for layer in model.model.decoder.layers:
            def had_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
                return (rotate_fc2(inputs[0]),)
            handle = layer.fc2.register_forward_pre_hook(had_hook)
            hooks.callback(handle.remove)

        metrics = Comparison()
        metrics.add(original_logits, model(probe, use_cache=False).logits)
        rotation_check = metrics.summary()
        print(f"Rotation check {rotation_check}", flush=True)
        if rotation_check["rmse"] > 0.1 or rotation_check["top1_agreement"] < 0.95:
            raise RuntimeError("FP16 rotation failed parity check")
        with patch.object(pq.data, "load_dataset", partial(cached_dataset, args.dataset_cache)):
            prefix_inputs, _ = pq.data.get_loaders(
                "pile", tokenizer, train_size=args.prefix_samples, val_size=0, seed=2, seqlen=512,
            )
            calibration, _ = pq.data.get_loaders(
                "pile", tokenizer, train_size=args.calib_samples, val_size=0, seed=3,
                seqlen=args.calib_length,
            )
        tokens = prefix_tokens(model, torch.cat([x for x, _ in prefix_inputs]).cuda(),
                               tokenizer.bos_token_id)
        prefix = prefill(model, torch.tensor([tokens], device="cuda")).to_legacy_cache()
        print(f"Fixed prefix IDs {tokens}, text {tokenizer.decode(tokens)!r}", flush=True)
        for window in windows:
            continuation = window[:, prompt_len:]
            cache = fork_cache(prefix, len(window))
            model.model.decoder(input_ids=window[:, :prompt_len], past_key_values=cache,
                                use_cache=True)
            losses["fp16_prefix"].extend(nll(decode(model, cache, continuation), continuation[:, 1:]))
        samples = collect(model, torch.cat([x for x, _ in calibration]).cuda(), prefix,
                          args.sample_stride, args.block_tokens)

    adapter = calibrate(model, pq, samples, prefix, rotate_fc2, protocol["batch"],
                        args.block_tokens > 0, keep_full_weight=args.diagnostic_only,
                        relative_fc2=args.fc2_relative_mse)
    del samples
    print(f"Calibration and FP16 check took {time.monotonic() - start:.1f}s", flush=True)
    if args.diagnostic_only:
        scores = diagnose(model, adapter, prefix, windows, prompt_len, args.diagnostic_dynamic)
        scores.update({mode: score(losses[mode]) for mode in ("fp16", "fp16_prefix")})
        result = {"scores": scores, "window_offsets": protocol["window_offsets"],
                  "prefix_tokens": tokens, "rotation_check": rotation_check,
                  "center_kv_bias": args.center_kv_bias,
                  "randomize_fc2_hadamard": args.randomize_fc2_hadamard}
        with args.output.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        return
    adapter.precision(True, "all", True, dynamic_a4=args.dynamic_context,
                      dynamic_kv=args.dynamic_context, dynamic_fc2=args.dynamic_fc2)
    pairs = {("fp16", mode): Comparison() for mode in modes}
    pairs.update({pair: Comparison() for pair in (
        ("norm_quant", "fake"), ("norm_quant", "kernel"), ("fake", "kernel"),
    )})
    adapter.install()
    try:
        for index, (window, fp) in enumerate(zip(windows, baseline, strict=True)):
            prompt, continuation = window[:, :prompt_len], window[:, prompt_len:]
            common = fork_cache(prefix, len(window))
            model.model.decoder(input_ids=prompt, past_key_values=common, use_cache=True)
            if common.get_seq_length() != prompt_len + len(tokens):
                raise RuntimeError("Prefill cache is missing context tokens")
            outputs = {"fp16": fp.cuda()}
            for mode in modes:
                adapter.mode = mode
                logits = decode(model, DynamicCache.from_legacy_cache(common.to_legacy_cache()),
                                continuation, adapter, int(index == 0 and mode == "kernel"))
                outputs[mode] = logits
                losses[mode].extend(nll(logits, continuation[:, 1:]))
            for (ref, test), metric in pairs.items():
                metric.add(outputs[ref], outputs[test])
            print(f"Evaluated group {index + 1}/{len(windows)}", flush=True)
    finally:
        adapter.restore()
    if len(adapter.audit) != 2 * len(adapter.layers):
        raise RuntimeError("Incomplete same-input kernel audit")
    scores = {mode: score(values) for mode, values in losses.items()}
    result = {
        **{key: protocol[key] for key in ("window_offsets", "corpus_sha256", "batch",
                                        "prompt_length", "continuation_tokens")},
        "model": str(args.model), "device": torch.cuda.get_device_name(),
        "prefix_tokens": tokens, "prefix_text": tokenizer.decode(tokens),
        "calibration": {"dataset": "Pile", "prefix_samples": args.prefix_samples,
                        "calib_samples": args.calib_samples, "length": args.calib_length,
                        "sample_stride": args.sample_stride, "block_tokens": args.block_tokens,
                        "seed_prefix": 2, "seed_calib": 3,
                        "center_kv_bias": args.center_kv_bias,
                        "fc2_relative_mse": args.fc2_relative_mse,
                        "fc2_per_token": args.dynamic_context or args.dynamic_fc2,
                        "randomize_fc2_hadamard": args.randomize_fc2_hadamard,
                        "weight": "per-output-channel symmetric W4 with PrefixQuant output MSE",
                        "context_activation": ("per-token symmetric A4" if args.dynamic_context
                                               else "per-tensor symmetric A4"),
                        "kv": (("dynamic per-token per-head" if args.dynamic_context else "static per-head")
                               + " symmetric int4, simulated in FP16 cache"),
                        "dynamic_activation": "per-token symmetric A4 on decode QKV and FC1"},
        "rotation_check": rotation_check, "scores": scores,
        "comparisons": {f"{test}_vs_{ref}": metric.summary()
                        for (ref, test), metric in pairs.items()},
        "same_input_audit": adapter.audit,
    }
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    for mode, values in scores.items():
        print(f"{mode} PPL {values['ppl']:.6f}", flush=True)


if __name__ == "__main__":
    main()
