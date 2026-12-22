"""Attribute Nsight wall-clock intervals and render a four-panel report."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

CATEGORIES = ("Linear", "Softmax", "Norm", "Quant/dequant", "Other")
COLORS = ("#617d9d", "#78b2ad", "#d45337", "#a797bf", "#d9e1e9")
MODEL_LABELS = {
    "llama2-7b-hf": "Llama 2 7B",
    "opt-2.7b": "OPT 2.7B",
    "llama3-8b": "Llama 3 8B",
    "opt-6.7b": "OPT 6.7B",
}
PRECISIONS = ("FP16", "W4A4")
NS_PER_MS = 1_000_000
Interval = tuple[int, int, str]


def timeline(database: Path) -> list[dict[str, Any]]:
    """Assign each interval to GPU activity first, then the active CPU region."""
    with sqlite3.connect(database) as connection:
        spans = connection.execute(
            """
            SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value)
            FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON n.textId = s.id
            WHERE n.end IS NOT NULL ORDER BY n.start
            """
        ).fetchall()
        requests = [(start, end, tid) for start, end, tid, name in spans
                    if name == "request"]
        threads = {tid for _, _, tid in requests}
        if len(threads) != 1:
            raise ValueError(f"Expected one request thread in {database}")
        thread = threads.pop()
        regions = [(start, end, name) for start, end, tid, name in spans
                   if tid == thread and name in CATEGORIES]
        if any(first[1] > second[0] for first, second in zip(regions, regions[1:])):
            raise ValueError("Category regions must be disjoint")
        starts = [start for start, _, _ in regions]
        launches = dict(connection.execute(
            "SELECT correlationId, start FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "WHERE globalTid = ?", (thread,),
        ))
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        activity = []
        for kind in ("KERNEL", "MEMCPY", "MEMSET"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table not in tables:
                continue
            for start, end, correlation in connection.execute(
                f"SELECT start, end, correlationId FROM {table}"
            ):
                launch = launches.get(correlation)
                name = "Other"
                if launch is not None:
                    index = bisect.bisect_right(starts, launch) - 1
                    if index >= 0 and launch < regions[index][1]:
                        name = regions[index][2]
                if end > start:
                    activity.append((start, end, name))
        if not activity:
            raise ValueError(f"No CUDA activity in {database}")

    return [attribute(start, end, regions, activity) for start, end, _ in requests]


def attribute(
    start: int, end: int, cpu: list[Interval], gpu: list[Interval],
) -> dict[str, Any]:
    events = []
    for source, spans in enumerate((cpu, gpu)):
        for left, right, name in spans:
            if left < end and start < right:
                events.append((max(left, start), 1, source, name))
                events.append((min(right, end), -1, source, name))

    # On a tie between concurrent GPU categories, retain the earliest activity.
    active: tuple[Counter[str], Counter[str]] = (Counter(), Counter())
    total: Counter[str] = Counter()
    device: Counter[str] = Counter()
    uncovered = 0
    overlap = 0
    previous = start
    for now, change, source, name in sorted(events):
        duration = now - previous
        if active[1]:
            selected = next(iter(active[1]))
            device[selected] += duration
            if len(active[1]) > 1:
                overlap += duration
        elif active[0]:
            selected = next(iter(active[0]))
        else:
            selected = "Other"
            uncovered += duration
        total[selected] += duration
        active[source][name] += change
        if active[source][name] == 0:
            del active[source][name]
        previous = now
    total["Other"] += end - previous
    uncovered += end - previous
    if sum(total.values()) != end - start:
        raise ValueError("Attribution must cover the whole request")
    return {
        "wall_ms": (end - start) / NS_PER_MS,
        "category_ms": {name: total[name] / NS_PER_MS for name in CATEGORIES},
        "gpu_active_ms": {name: device[name] / NS_PER_MS for name in CATEGORIES},
        "unmarked_gpu_idle_ms": uncovered / NS_PER_MS,
        "cross_category_gpu_overlap_ms": overlap / NS_PER_MS,
    }


def collect(root: Path, models: list[str]) -> list[dict[str, Any]]:
    reports = []
    for model in models:
        for precision in PRECISIONS:
            stem = root / f"{model}-{precision}"
            report = json.loads(Path(f"{stem}.json").read_text())
            assert (report["model"], report["precision"]) == (model, precision)
            traced = timeline(Path(f"{stem}.sqlite"))
            assert len(traced) == len(report["traced_ms"])
            assert all(
                abs(span["wall_ms"] - wall_ms) < 0.5
                for span, wall_ms in zip(traced, report["traced_ms"], strict=True)
            )
            mean_wall = statistics.mean(span["wall_ms"] for span in traced)
            mean_ms = {
                name: statistics.mean(span["category_ms"][name] for span in traced)
                for name in CATEGORIES
            }
            mean_gpu_ms = {
                name: statistics.mean(span["gpu_active_ms"][name] for span in traced)
                for name in CATEGORIES
            }
            assert all(mean_gpu_ms[name] > 0 for name in ("Linear", "Softmax", "Norm"))
            assert (mean_gpu_ms["Quant/dequant"] > 0) == (precision == "W4A4")
            report.update({
                "attributed_requests": traced,
                "mean_wall_ms": mean_wall,
                "mean_category_ms": mean_ms,
                "mean_gpu_ms": mean_gpu_ms,
                "percent": {name: 100 * duration / mean_wall
                            for name, duration in mean_ms.items()},
                "untraced_p50_ms": statistics.median(report["untraced_ms"]),
                "traced_p50_ms": statistics.median(span["wall_ms"] for span in traced),
            })
            report["trace_overhead_percent"] = 100 * (
                report["traced_p50_ms"] / report["untraced_p50_ms"] - 1
            )
            reports.append(report)
    return reports


def plot(reports: list[dict[str, Any]], filename: Path) -> None:
    width = 1440
    height = 626 + 404 * (len(reports) // 2 - 1)
    image = Image.new("RGB", (2 * width, 2 * height), "#eef2f6")
    draw = ImageDraw.Draw(image)

    def text(
        x: float, y: float, label: str, size: int,
        color: str = "#18283a", bold: bool = False,
    ) -> None:
        font_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        font = ImageFont.truetype(font_name, 2 * size)
        draw.text((2 * x, 2 * y), label, fill=color, font=font, anchor="lt")

    text(44, 29, "Where inference time goes", 45, bold=True)
    text(46, 92, "RTX 3090   /   Batch 1   /   128 prompt + 32 generated tokens"
         "   /   PyTorch eager", 22, "#40566d")

    for index, report in enumerate(reports):
        x = 44 + index % 2 * 688
        y = 145 + index // 2 * 404
        draw.rounded_rectangle((2*x, 2*y, 2*(x+664), 2*(y+380)),
                               radius=36, fill="#ffffff")
        family = report["family"]
        model = MODEL_LABELS[report["model"]]
        norm = "RMSNorm" if family == "llama" else "LayerNorm"
        shares = report["percent"]
        text(x + 28, y + 23, f'{model}  /  {report["precision"]}', 29, bold=True)
        text(x + 29, y + 64,
             f'{report["mean_wall_ms"]:.1f} ms mean traced wall time', 17, "#53687d")

        angles = {}
        angle = -90 - sum(shares[name] * 3.6 for name in ("Linear", "Softmax"))
        angle -= shares["Norm"] * 1.8
        for name in CATEGORIES:
            stop = angle + shares[name] * 3.6
            angles[name] = (angle, stop)
            angle = stop
        for name, color in zip(CATEGORIES, COLORS, strict=True):
            if not shares[name]:
                continue
            cx, cy, radius = x + 152, y + 226, 112
            if name == "Norm":
                direction = math.radians(statistics.mean(angles[name]))
                cx += 11 * math.cos(direction)
                cy += 11 * math.sin(direction)
            bounds = [(cx - radius)*2, (cy - radius)*2,
                      (cx + radius)*2, (cy + radius)*2]
            draw.pieslice(bounds, *angles[name], fill=color, outline="white", width=4)

        text(x + 304, y + 111, norm, 20, COLORS[2], bold=True)
        text(x + 298, y + 139, f'{shares["Norm"]:.1f}%', 55, COLORS[2], bold=True)
        for row, name in enumerate(("Linear", "Softmax", "Quant/dequant", "Other")):
            line_y = y + 218 + 32 * row
            color = COLORS[CATEGORIES.index(name)]
            draw.rounded_rectangle((2*(x+305), 2*(line_y+3), 2*(x+321),
                                    2*(line_y+19)), radius=6, fill=color)
            text(x + 333, line_y, name, 19, "#40566d")
            text(x + 543, line_y, f"{shares[name]:.1f}%", 19, bold=True)

    packed = any(r.get("linear_backend") == "QuaRot packed INT4" for r in reports)
    footer = (
        "W4A4 uses QuaRot packed INT4. Linear includes GEMM's fused dequantization."
        if packed else
        "W4A4 uses signed 4-bit codes, stock INT8 GEMM and an FP16 LM head."
    )
    decomposed = any(
        r.get("norm_implementation") == "decomposed FP32 LayerNorm"
        for r in reports
    )
    text(45, height - 60, footer + " Shares include host time.", 18, "#40566d")
    if decomposed:
        text(45, height - 31, "OPT LayerNorm uses elementary PyTorch operations.",
             18, "#40566d")
    image.resize((width * 3 // 2, height * 3 // 2), Image.Resampling.LANCZOS).save(filename)


def write_table(reports: list[dict[str, Any]], filename: Path) -> None:
    lines = [
        "# 端到端推理耗时分解",
        "",
        "类别单元格为每请求平均毫秒数及其墙钟时间占比。端到端 p50 以毫秒计。",
        "",
        "| 模型 | 精度 | 无追踪 p50 | 有追踪 p50 | 追踪开销 | 有追踪均值 | "
        "Linear | Softmax | Norm | Quant/dequant | 其他 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        model = MODEL_LABELS[report["model"]]
        cells = [
            model, report["precision"], f'{report["untraced_p50_ms"]:.2f}',
            f'{report["traced_p50_ms"]:.2f}', f'{report["trace_overhead_percent"]:+.1f}%',
            f'{report["mean_wall_ms"]:.2f}',
        ]
        for name in CATEGORIES:
            cell = f'{report["mean_category_ms"][name]:.2f} ({report["percent"][name]:.2f}%)'
            cells.append(f"**{cell}**" if name == "Norm" else cell)
        lines.append("| " + " | ".join(cells) + " |")
    filename.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_LABELS,
        default=["llama2-7b-hf", "opt-2.7b"],
    )
    args = parser.parse_args()
    reports = collect(args.traces, args.models)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
    plot(reports, args.output / "breakdown.png")
    write_table(reports, args.output / "results.md")


if __name__ == "__main__":
    main()
