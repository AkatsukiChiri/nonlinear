"""BS=1 Graph-off decode latency with a populated KV cache."""
import gc
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from benchmark.inference_breakdown.matched_off.linear import Projection
from benchmark.inference_breakdown.normalization import decomposed_layer_norm
from benchmark.inference_breakdown.packed import load_backend

HERE = Path(__file__).parent


def noop(label: str) -> None:
    pass


class Decoder:
    def __init__(self, llama: bool, bits: int, backend: Any) -> None:
        self.llama = llama
        path = (Path.home()/"models/llama3-8b" if llama else
                Path("/dev/shm/nonl-opt-6.7b-20261214/verified/opt-6.7b"))
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.float16, local_files_only=True,
            attn_implementation="eager").eval().cuda()
        body = model.model if llama else model.model.decoder
        self.emb = body.embed_tokens.weight
        self.head = model.lm_head.weight
        self.eos = torch.tensor([model.generation_config.eos_token_id], device="cuda").flatten()
        self.positions = torch.arange(768, device="cuda")[None]
        if llama:
            self.cos, self.sin = body.rotary_emb(self.emb, self.positions)
            self.final = body.norm
        else:
            self.pos = body.embed_positions.weight[2:]
            self.final = partial(decomposed_layer_norm, norm=body.final_layer_norm)
        self.blocks = []
        self.kv = 8 if llama else 32
        self.cache = self.emb.new_empty(32, 2, 1, self.kv, 768, 128)
        self.mask = self.emb.new_full((512, 512), -torch.inf).triu_(1)
        for idx, layer in enumerate(body.layers):
            att = layer.self_attn
            first = (layer.input_layernorm if llama else
                     partial(decomposed_layer_norm, norm=layer.self_attn_layer_norm))
            second = (layer.post_attention_layernorm if llama else
                      partial(decomposed_layer_norm, norm=layer.final_layer_norm))
            groups = [[att.q_proj, att.k_proj, att.v_proj],
                      [att.o_proj if llama else att.out_proj],
                      [layer.mlp.gate_proj, layer.mlp.up_proj] if llama else [layer.fc1],
                      [layer.mlp.down_proj if llama else layer.fc2]]
            self.blocks.append((first, second, *[Projection(g, bits, backend) for g in groups],
                                *self.cache[idx].unbind()))
            body.layers[idx] = None

    def step(self, ids: Tensor, start: int, mark: Any) -> Tensor:
        # BS=1. Residuals use [SeqLen, HiddenDim], attention uses [1,H,S,128].
        t = len(ids)
        end = start + t
        x = F.embedding(ids, self.emb)
        if self.llama:
            cos, sin = self.cos[:, start:end], self.sin[:, start:end]
        else:
            x = x + self.pos[start:end]
        for first, second, qkv, out, up, down, keys, values in self.blocks:
            mark("Norm")
            z = first(x)
            y = qkv(z, mark)
            mark("Others")
            q, k, v = y.view(1, t, -1, 128).transpose(1, 2).split(
                [32, self.kv, self.kv], dim=1)
            if self.llama:
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            else:
                q = q * (128**-0.5)
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            k, v = keys[:, :, :end], values[:, :, :end]
            if self.llama:
                q = q.reshape(8, 4*t, 128)
                k, v = k[0], v[0]
            scores = (q @ k.transpose(-1, -2)).view(32, t, end)
            if self.llama:
                scores = scores * (128**-0.5)
            if not start:
                scores = scores + self.mask
            mark("Softmax")
            p = torch.softmax(scores, -1, dtype=torch.float32).half()
            mark("Others")
            ctx = (p.view(self.kv, -1, end) @ v.view(self.kv, end, 128))
            ctx = ctx.view(32, t, 128).transpose(0, 1).reshape(t, 4096)
            z = out(ctx, mark)
            mark("Others")
            x = x + z
            mark("Norm")
            z = second(x)
            y = up(z, mark)
            mark("Others")
            if self.llama:
                gate, val = y.chunk(2, -1)
                z = F.silu(gate) * val
            else:
                z = F.relu(y)
            y = down(z, mark)
            mark("Others")
            x = x + y
        mark("Norm")
        z = self.final(x)
        mark("Linear")
        logits = F.linear(z[-1:], self.head)
        mark("Others")
        return logits

    def request(self, ids: Tensor, mark: Any = noop, check: bool = False) -> dict:
        finite, generated = [], []
        scores = self.step(ids.cuda(), 0, noop).float()
        scores.index_fill_(1, self.eos, -torch.inf)
        token = scores.argmax(-1)
        torch.cuda.synchronize()
        begin = perf_counter()
        mark("Others")
        for i in range(256):
            logits = self.step(token, 512+i, mark)
            if check:
                finite.append(torch.isfinite(logits).all())
            scores = logits.float()
            scores.index_fill_(1, self.eos, -torch.inf)
            token = scores.argmax(-1)
            generated.append(token)
        tokens = torch.cat(generated).cpu().tolist()
        mark("End")
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-begin)
        if check:
            assert torch.stack(finite).all().item()
        return dict(ms=ms, tokens=tokens)


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(1)
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    llama = sys.argv[1] == "llama"
    prompt = "results.json" if llama else "results_opt_fp16_graph_off.json"
    ids = torch.tensor(json.loads((HERE.parent/"norm_ablation"/prompt).read_text())["prompt_ids"])
    assert ids.shape == (512,)
    backend, digest = load_backend(Path.home()/"workspace/QuaRot",
                                   Path("/tmp/nonl-quarot-breakdown-build"))
    for bits in map(int, sys.argv[2:]):
        print("Loading", bits, flush=True)
        dec = Decoder(llama, bits, backend)
        warm = dec.request(ids, check=True)
        print("warm", warm["ms"], len(set(warm["tokens"])), flush=True)
        samples = []
        for _ in range(5):
            samples.append(dec.request(ids))
            print(samples[-1]["ms"], flush=True)
        assert all(r["tokens"] == warm["tokens"] for r in samples)
        result = dict(model="Llama-3-8B" if llama else "OPT-6.7B", bits=bits,
                      gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      cuda_graph=False, batch=1, context_length=512, output=256,
                      backend_sha256=digest, finite_steps=256, warmup=warm, samples=samples,
                      p50_ms=median(r["ms"] for r in samples), phase="decode_only")
        print(result["p50_ms"], flush=True)
        (HERE/f"{sys.argv[1]}_{bits}.json").write_text(json.dumps(result, indent=2))
        del dec
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
