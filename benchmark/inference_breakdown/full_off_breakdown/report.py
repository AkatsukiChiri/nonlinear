"""Export complete wall-time attribution and independent GPU kernel totals."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sqlite3
from statistics import median

from benchmark.inference_breakdown.norm_ablation.excel import write_excel
from benchmark.inference_breakdown.report import CATEGORIES, timeline

PRECISIONS = ("FP16", "W8A8", "W4A4")


def kernel_totals(path: Path) -> dict[str, dict]:
    """Associate each CUDA kernel with the CPU NVTX scope of its launch."""
    with sqlite3.connect(path) as db:
        spans = db.execute("""
            SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end IS NOT NULL ORDER BY n.start
        """).fetchall()
        requests = [(a,b,tid) for a,b,tid,label in spans if label=="request"]
        assert len(requests)==1
        start,end,thread=requests[0]
        scopes=[(a,b,label) for a,b,tid,label in spans
                if tid==thread and label in CATEGORIES]
        assert sum(label=="Norm" for _,_,label in scopes)==65*256
        assert sum(label=="Softmax" for _,_,label in scopes)==32*256
        starts=[a for a,_,_ in scopes]
        launches=dict(db.execute(
            "SELECT correlationId,start FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=?",
            (thread,),
        ))
        durations: Counter[str]=Counter()
        counts: Counter[str]=Counter()
        for a,b,corr,graph in db.execute(
            "SELECT start,end,correlationId,graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            if not start <= a < b <= end:
                continue
            assert not graph
            launch=launches.get(corr)
            assert launch is not None
            i=bisect_right(starts,launch)-1
            label=scopes[i][2] if i>=0 and launch<scopes[i][1] else "Other"
            durations[label]+=b-a
            counts[label]+=1
    return {name:{"ms":durations[name]/1e6,"calls":counts[name]} for name in CATEGORIES}


def export(records: list[dict], output: Path) -> None:
    header=["Model","Precision","Standalone P50 (ms)","Capture-off P50 (ms)",
            "Traced wall (ms)","Traced vs standalone Share"]
    header += [field for name in CATEGORIES for field in (f"{name} (ms)", f"{name} Share")]
    header += ["GPU kernel total (ms)"] + [f"{name} GPU kernel (ms)" for name in CATEGORIES]
    rows=[header]
    for record in records:
        wall=record["attribution"]
        kernels=record["kernel_totals"]
        standalone=record["standalone_p50_ms"]
        rows.append(
            [record["model"],record["precision"],standalone,median(record["untraced_ms"]),
             wall["wall_ms"],(wall["wall_ms"]-standalone)/standalone] +
            [value for name in CATEGORIES for value in
             (wall["category_ms"][name],wall["category_ms"][name]/wall["wall_ms"])] +
            [sum(k["ms"] for k in kernels.values())] +
            [kernels[name]["ms"] for name in CATEGORIES]
        )
    assert all(len(row)==len(header) for row in rows)
    write_excel({"Full wall breakdown":rows},output/"breakdown.xlsx")
    for row in rows:
        print(row)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--baseline", type=Path,
                        default=Path(__file__).resolve().parent.parent / "norm_ablation")
    args=parser.parse_args()
    records=[]
    for family in ("llama","opt"):
        for precision in PRECISIONS:
            stem=args.traces/f"{family}-{precision}"
            record=json.loads(stem.with_suffix(".json").read_text())
            wall=timeline(stem.with_suffix(".sqlite"))[0]
            kernels=kernel_totals(stem.with_suffix(".sqlite"))
            assert abs(wall["wall_ms"]-record["traced_ms"])<10
            assert abs(sum(wall["category_ms"].values())-wall["wall_ms"])<1e-6
            assert wall["category_ms"]["Norm"] and wall["category_ms"]["Softmax"]
            assert bool(kernels["Quant/dequant"]["calls"]) == (precision!="FP16")
            baseline_name = {
                ("llama", "FP16"): "results_static_eager.json",
                ("llama", "W8A8"): "results_w8a8_graph_off.json",
                ("llama", "W4A4"): "results_llama_w4a4_graph_off.json",
                ("opt", "FP16"): "results_opt_fp16_graph_off.json",
                ("opt", "W8A8"): "results_opt_w8a8_graph_off.json",
                ("opt", "W4A4"): "results_opt_w4a4_graph_off.json",
            }[family,precision]
            baseline=json.loads((args.baseline/baseline_name).read_text())
            assert record["prompt_ids"] == baseline["prompt_ids"]
            standalone=median(r["wall_ms"] for r in baseline["samples"]["original"])
            record.update(attribution=wall,kernel_totals=kernels,
                          standalone_p50_ms=standalone,standalone_source=baseline_name,
                          standalone_tokens_match=record["generated_ids"]==
                          baseline["samples"]["original"][0]["generated_ids"])
            records.append(record)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"results.json").write_text(json.dumps(records,indent=2)+"\n")
    export(records,args.output)


if __name__=="__main__":
    main()
