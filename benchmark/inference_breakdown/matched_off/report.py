"""Build one decode-only sheet from the matched experiments."""
import json
from pathlib import Path
from statistics import median

from benchmark.inference_breakdown.norm_ablation.excel import write_excel

HERE = Path(__file__).parent
CATEGORIES = ["Linear", "Softmax", "Norm", "Quant", "Others"]
BITS = [16, 8, 4]


def read(model: str, bits: int, serial: bool) -> dict:
    prefix = "serial_" if serial else ""
    data = json.loads((HERE/f"{prefix}{model}_{bits}.json").read_text())
    assert data["phase"] == "decode_only" and not data["cuda_graph"]
    assert (data["context_length"], data["batch"], data["output"]) == (512, 1, 256)
    assert data["bits"] == bits and "3090" in data["gpu"]
    assert len(data["samples"]) == (3 if serial else 5)
    assert data["p50_ms"] == median(s["ms"] for s in data["samples"])
    for sample in data["samples"]:
        assert len(sample["tokens"]) == 256
        if serial:
            assert sample["counts"].get("Quant", 0) == (0 if bits == 16 else 32768)
            assert abs(sample["ms"]-sum(sample["interval_ms"].values())) < 1
    return data


def row(mode: str, model: str, bits: int, total: float, baseline: float,
        times: dict, note: str) -> list:
    label = "FP16" if bits == 16 else f"W{bits}A{bits}"
    parts = [times.get(k, 0.) for k in CATEGORIES]
    shares = [v/sum(parts) for v in parts] if times else []
    if times:
        assert abs(sum(shares)-1) < 1e-8
    print(mode, model, label, round(total, 2), round(total/256, 3),
          [round(x, 2) for x in parts], [round(x*100, 2) for x in shares])
    return [mode, model, label, total, total/256, 256000/total, baseline/total,
            *([shares[2]+shares[3], *shares, *parts] if times else [""]*11), note]


def main() -> None:
    header = ["3090 BS1 Decode", "Model", "Precision", "256 steps (ms)", "ms/token",
              "token/s", "Speedup vs FP16", "Norm+Quant share",
              *(f"{k} share" for k in CATEGORIES), *(f"{k} ms" for k in CATEGORIES), "Notes"]
    serial_rows, matched_rows, async_rows = [], [], []
    for model in ("llama", "opt"):
        serial = [read(model, b, True) for b in BITS]
        normal = [read(model, b, False) for b in BITS]
        name = serial[0]["model"]
        samples = [r["interval_ms"] for d in serial for r in d["samples"]]
        common = {k: median(s[k] for s in samples if k in s)
                  for k in CATEGORIES if k != "Linear"}
        for d, a in zip(serial, normal):
            bits = d["bits"]
            assert d["backend_sha256"] == a["backend_sha256"]
            assert d["samples"][0]["tokens"] == a["samples"][0]["tokens"]
            sample = sorted(d["samples"], key=lambda s: s["ms"])[1]
            serial_rows.append(row(
                "串行实测", name, bits, d["p50_ms"], serial[0]["p50_ms"],
                sample["interval_ms"], "各段同步，含调度与等待开销。3 轮取总时长中位轮，分项占比按该轮区间之和计算。"))
            times = dict(common)
            times["Linear"] = median(s["interval_ms"]["Linear"] for s in d["samples"])
            if bits == 16:
                times["Quant"] = 0.
                baseline = sum(times.values())
            matched_rows.append(row(
                "等成本模拟", name, bits, sum(times.values()), baseline, times,
                "串行估计，含同步。模型内共享 Norm、Softmax、Others 的实测中位数，低比特共享 Quant 中位数。"))
            async_rows.append(row(
                "异步实测", name, bits, a["p50_ms"], normal[0]["p50_ms"], {},
                "5 轮墙钟中位数，无逐段同步。异步重叠，未套用串行分项比例。"))
    rows = [header, *matched_rows, *serial_rows, *async_rows]
    assert all(len(r) == len(header) for r in rows)
    write_excel({"Decode 512ctx 256steps GraphOff": rows}, HERE/"decode.xlsx")


if __name__ == "__main__":
    main()
