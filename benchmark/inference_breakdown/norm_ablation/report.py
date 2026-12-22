"""Export one compact end-to-end Norm ablation table per CUDA Graph setting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from benchmark.inference_breakdown.norm_ablation.excel import write_excel

HEADER = [
    "Execution path", "Statistic", "Original (ms)", "Norm bypassed (ms)",
    "Norm difference (ms)", "Norm share of original", "Norm speedup",
    "Norm+Quant bypassed (ms)", "Quant difference (ms)",
    "Quant share of original", "Combined share of original", "Notes",
]


def result_rows(data: dict[str, Any], execution: str) -> list[list]:
    assert not data["cuda_graph"]
    original = [row["wall_ms"] for row in data["samples"]["original"]]
    bypassed = [row["wall_ms"] for row in data["samples"]["bypassed"]]
    finite = data["numerical_diagnostics"]
    settings = (
        f'{data["gpu"]}; {data["precision"]}; BS={data["batch"]}; '
        f'Input={data["input_tokens"]}; Output={data["output_tokens"]}; '
        f'65 {"LayerNorm" if data["model"] == "OPT-6.7B" else "RMSNorm"} modules; '
        f'{len(original)} measured pairs'
    )
    check = (
        f'Finite logits: original {finite["original"]["finite_steps"]}/256, '
        f'bypassed {finite["bypassed"]["finite_steps"]}/256. '
    )
    identical = (
        data["samples"]["original"][0]["generated_ids"] ==
        data["samples"]["bypassed"][0]["generated_ids"]
    )
    check += "Same generated tokens." if identical else "Different generated tokens."
    rows = []
    for statistic, operation, note in (("P50", median, settings), ("Mean", mean, check)):
        a, b = operation(original), operation(bypassed)
        rows.append([execution, statistic, a, b, a - b, (a - b) / a, a / b, note])
    rows.append([execution, "Paired median", "", "",
                 data["paired_difference_p50_ms"], data["paired_fraction_p50"], "",
                 "Median of within-pair differences and fractions"])
    for a, b, pair in zip(data["samples"]["original"], data["samples"]["bypassed"],
                          data["pairs"], strict=True):
        first = "original" if a["order"] == 1 else "bypassed"
        rows.append([execution, f'Pair {pair["pair"]}', a["wall_ms"], b["wall_ms"],
                     pair["difference_ms"], pair["fraction"],
                     a["wall_ms"] / b["wall_ms"], f"First: {first}"])
    return [row[:-1] + ["", "", "", "", row[-1]] for row in rows]


def quant_rows(data: dict[str, Any]) -> list[list]:
    assert not data["cuda_graph"]
    modes = ("original", "no_norm", "no_norm_quant")
    samples = data["samples"]
    execution = f'{data["model"]} {data["precision"]} (static eager)'
    settings = (
        f'{data["gpu"]}; {data["precision"]}; BS=1; Input=512; Output=256; '
        f'65 {"LayerNorm" if data["model"] == "OPT-6.7B" else "RMSNorm"} modules; '
        f'{len(samples["original"])} measured triples'
    )
    check = "Finite logits: " + ", ".join(
        f'{mode} {data["numerical_diagnostics"][mode]["finite_steps"]}/256'
        for mode in modes
    )
    bits = "INT4" if data["precision"] == "W4A4" else "INT8"
    check += f". Quant bypass uses frozen {bits} codes and scales; GEMM epilogue retained."

    def row(label: str, a: float, b: float, c: float, note: str) -> list:
        return [execution, label, a, b, a - b, (a - b) / a, a / b,
                c, b - c, (b - c) / a, (a - c) / a, note]

    rows = []
    for label, operation, note in (("P50", median, settings), ("Mean", mean, check)):
        values = [operation(s["wall_ms"] for s in samples[mode]) for mode in modes]
        rows.append(row(label, *values, note))
    triples = list(zip(*(samples[mode] for mode in modes), strict=True))
    durations = [(a["wall_ms"], b["wall_ms"], c["wall_ms"]) for a, b, c in triples]
    rows.append([
        execution, "Paired median", "", "",
        median(a - b for a, b, _ in durations),
        median((a - b) / a for a, b, _ in durations), "", "",
        median(b - c for _, b, c in durations),
        median((b - c) / a for a, b, c in durations),
        median((a - c) / a for a, _, c in durations),
        "Median of differences and shares within each measured triple",
    ])
    for a, b, c in triples:
        assert a["pair"] == b["pair"] == c["pair"]
        order = sorted(zip((a, b, c), modes), key=lambda item: item[0]["order"])
        rows.append(row(
            f'Repeat {a["pair"]}', a["wall_ms"], b["wall_ms"], c["wall_ms"],
            "Order: " + ", ".join(mode for _, mode in order),
        ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True,
                        help="Original generate() / dynamic-cache CUDA Graph Off data")
    parser.add_argument("--matched-eager", type=Path)
    parser.add_argument("--w8-off", type=Path)
    parser.add_argument("--w4-off", type=Path)
    parser.add_argument("--opt-fp16", type=Path)
    parser.add_argument("--opt-w8", type=Path)
    parser.add_argument("--opt-w4", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.results.read_text())
    sheets = {"CUDA Graph Off": [HEADER] + result_rows(baseline, "Llama-3-8B FP16 (dynamic eager)")}
    if args.matched_eager:
        eager = json.loads(args.matched_eager.read_text())
        assert eager["prompt_ids"] == baseline["prompt_ids"] and not eager["cuda_graph"]
        sheets["CUDA Graph Off"].extend(result_rows(eager, "Llama-3-8B FP16 (static eager)"))
    if args.opt_fp16:
        opt = json.loads(args.opt_fp16.read_text())
        assert not opt["cuda_graph"] and opt["precision"] == "FP16"
    for path in (args.w8_off, args.w4_off):
        if path:
            data = json.loads(path.read_text())
            assert data["prompt_ids"] == baseline["prompt_ids"]
            assert not data["cuda_graph"]
            sheets["CUDA Graph Off"].extend(quant_rows(data))
    if args.opt_fp16:
        sheets["CUDA Graph Off"].extend(result_rows(opt, "OPT-6.7B FP16 (static eager)"))
    for path in (args.opt_w8, args.opt_w4):
        if path:
            data = json.loads(path.read_text())
            assert data["model"] == "OPT-6.7B" and not data["cuda_graph"]
            if args.opt_fp16:
                assert data["prompt_ids"] == opt["prompt_ids"]
            sheets["CUDA Graph Off"].extend(quant_rows(data))
    write_excel(sheets, args.output)


if __name__ == "__main__":
    main()
