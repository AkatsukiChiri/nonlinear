"""Analyze overlap of CPU Norm ranges with GPU kernel activity."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sqlite3


def union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    a, b = union(a), union(b)
    i = j = value = 0
    while i < len(a) and j < len(b):
        left, right = a[i], b[j]
        value += max(0, min(left[1], right[1]) - max(left[0], right[0]))
        if left[1] < right[1]:
            i += 1
        else:
            j += 1
    return value


def analyze(path: Path) -> dict:
    with sqlite3.connect(path) as db:
        spans = db.execute("""
            SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end IS NOT NULL ORDER BY n.start
        """).fetchall()
        kernels = db.execute("""
            SELECT start,end,correlationId,graphNodeId
            FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start
        """).fetchall()
        result = {}
        for start, end, thread, name in spans:
            if name not in ("Decode-off", "Decode-on"):
                continue
            norms = [(a, b) for a, b, tid, label in spans
                     if tid == thread and label == "Norm" and start <= a < b <= end]
            assert len(norms) == 65 * 8
            starts = [a for a, _ in norms]
            launches = dict(db.execute(
                "SELECT correlationId,start FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid=?",
                (thread,),
            ))
            device = {"norm": [], "other": []}
            graph_nodes = 0
            for a, b, corr, graph in kernels:
                if not start <= a < b <= end:
                    continue
                launch = launches.get(corr)
                idx = bisect_right(starts, launch) - 1 if launch is not None else -1
                is_norm = idx >= 0 and launch < norms[idx][1] and not graph
                device["norm" if is_norm else "other"].append((a, b))
                graph_nodes += bool(graph)
            norm_cpu = sum(b-a for a,b in norms)
            gpu_total = sum(b-a for a,b in union(device["norm"] + device["other"]))
            other_overlap = overlap(norms, device["other"])
            result[name.removeprefix("Decode-")] = {
                "wall_ms": (end-start)/1e6,
                "norm_cpu_ms": norm_cpu/1e6,
                "norm_gpu_kernel_ms": sum(b-a for a,b in device["norm"])/1e6,
                "norm_gpu_kernels": len(device["norm"]),
                "graph_nodes": graph_nodes,
                "other_gpu_overlap_with_cpu_norm_ms": other_overlap/1e6,
                "norm_cpu_fraction_overlapping_other_gpu": other_overlap/norm_cpu,
                "gpu_idle_ms": (end-start-gpu_total)/1e6,
            }
    assert set(result)=={"on","off"}
    return result


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args=parser.parse_args()
    report={}
    for precision in ("FP16","W8A8"):
        report[precision]={
            "full_request_cpu_timing": json.loads((args.traces/f"{precision}.json").read_text()),
            "nsys_eight_decode_steps": analyze(args.traces/f"{precision}.sqlite"),
        }
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__=="__main__":
    main()
