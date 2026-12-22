"""Controlled serialized latency simulation. Each category waits for stream completion."""
import gc
import json
import sys
from collections import Counter
from statistics import median
from pathlib import Path
from time import perf_counter_ns

import torch

from benchmark.inference_breakdown.matched_off.run import HERE, Decoder, load_backend


def measure(dec: Decoder, ids: torch.Tensor) -> dict:
    sync = torch.cuda.current_stream().synchronize
    counts = Counter()
    totals = Counter()
    previous = ""
    last = 0

    def boundary(label: str) -> None:
        nonlocal previous, last
        sync()
        now = perf_counter_ns()
        if previous:
            totals[previous] += now-last
            counts[previous] += 1
        previous = label
        last = now

    result = dec.request(ids, boundary)
    result["interval_ms"] = {k: v/1e6 for k, v in totals.items()}
    result["counts"] = counts
    assert counts["Norm"] == 65*256 and counts["Softmax"] == 32*256
    assert counts["Linear"] == 129*256
    assert counts["Quant"] in (0, 128*256)
    assert abs(sum(result["interval_ms"].values())-result["ms"]) < 1
    return result


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(1)
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    llama = sys.argv[1] == "llama"
    prompt = "results.json" if llama else "results_opt_fp16_graph_off.json"
    ids = torch.tensor(json.loads((HERE.parent/"norm_ablation"/prompt).read_text())["prompt_ids"])
    backend, digest = load_backend(Path.home()/"workspace/QuaRot",
                                   Path("/tmp/nonl-quarot-breakdown-build"))
    for bits in (16, 8, 4):
        print("Loading", bits, flush=True)
        dec = Decoder(llama, bits, backend)
        warm = dec.request(ids, check=True)
        samples = []
        for _ in range(3):
            sample = measure(dec, ids)
            samples.append(sample)
            print(bits, sample["ms"], sample["interval_ms"], flush=True)
        result = dict(model="Llama-3-8B" if llama else "OPT-6.7B", bits=bits,
                      mode="serialized category boundaries", gpu=torch.cuda.get_device_name(),
                      cuda_graph=False, context_length=512, phase="decode_only", batch=1, output=256,
                      torch=torch.__version__, backend_sha256=digest, warmup=warm,
                      samples=samples, p50_ms=median(r["ms"] for r in samples))
        (HERE/f"serial_{sys.argv[1]}_{bits}.json").write_text(json.dumps(result, indent=2))
        del dec
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
