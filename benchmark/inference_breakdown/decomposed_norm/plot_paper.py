"""Render the frozen inference breakdown as a two-column vector figure."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

CATEGORIES = ("Linear", "Softmax", "Norm", "Quant/dequant", "Other")
COLORS = ("#B7D4D4", "#86C6CC", "#A48AD8", "#D9EDB6", "#E5F4F4")
PANELS = (
    ("llama3-8b", "FP16", "Llama-3-8B"),
    ("llama3-8b", "W4A4", "Llama-3-8B"),
    ("opt-6.7b", "FP16", "OPT-6.7B"),
    ("opt-6.7b", "W4A4", "OPT-6.7B"),
)


def draw_pie(ax: Axes, shares: dict[str, float], label: str) -> None:
    values = [shares[name] for name in CATEGORIES]
    start = 90 + 3.6 * (sum(values[:2]) + values[2] / 2)
    wedges, _ = ax.pie(
        values,
        colors=COLORS,
        startangle=start,
        counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 0.8},
    )
    for wedge, name, value in zip(wedges, CATEGORIES, values, strict=True):
        if value == 0:
            continue
        angle = math.radians((wedge.theta1 + wedge.theta2) / 2)
        x, y = math.cos(angle), math.sin(angle)
        percentage = f"{value:.1f}%"
        if name == "Softmax":
            ax.annotate(
                percentage,
                xy=(x, y),
                xytext=(x * 1.15, y * 1.09),
                ha="left" if x > 0 else "right",
                va="bottom" if y > 0 else "top",
                fontsize=8.2,
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.45,
                    "color": "#525252",
                    "shrinkA": 1.5,
                    "shrinkB": 0,
                },
            )
            continue
        highlighted = name in ("Norm", "Quant/dequant")
        radius = 0.66
        if name == "Quant/dequant":
            radius = 0.78 if value < 10 else 0.68
            if value < 10:
                angle -= math.radians(5)
                x, y = math.cos(angle), math.sin(angle)
        if name == "Norm":
            radius = 0.82 if value < 14 else 0.60
        ax.text(
            radius * x,
            radius * y,
            percentage,
            ha="center",
            va="center",
            color="white" if highlighted else "#151515",
            fontsize=10 if highlighted else 8.8,
            fontweight="bold" if highlighted else "normal",
            path_effects=(
                [withStroke(linewidth=1.35, foreground="#414846")]
                if highlighted else []
            ),
        )

    ax.set(xlim=(-1.27, 1.27), ylim=(-1.03, 1.18))
    ax.text(0.5, -0.025, label, ha="center", va="top", transform=ax.transAxes)


def plot(results_path: Path, output: Path) -> None:
    rows = json.loads(results_path.read_text())
    shares = {(row["model"], row["precision"]): row["percent"] for row in rows}
    for weight in ("normal", "bold"):
        findfont(FontProperties(family="Arial", weight=weight),
                 fallback_to_default=False)
    with mpl.rc_context({
        "font.family": "Arial",
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }):
        figure, axes = plt.subplots(2, 2, figsize=(4.65, 3.70))
        figure.subplots_adjust(
            left=0.04, right=0.96, bottom=0.07, top=0.91,
            wspace=0.02, hspace=0.18,
        )
        handles = [
            Patch(facecolor=color, edgecolor="none", label=name)
            for name, color in zip(CATEGORIES, COLORS, strict=True)
        ]
        figure.legend(
            handles=handles,
            loc="upper center",
            ncols=len(CATEGORIES),
            frameon=False,
            bbox_to_anchor=(0.5, 0.982),
            borderaxespad=0,
            handlelength=1.0,
            handletextpad=0.38,
            columnspacing=0.95,
        )
        for panel, (ax, (model, precision, title)) in enumerate(
            zip(axes.flat, PANELS, strict=True), start=ord("a"),
        ):
            label = f"({chr(panel)}) {title}, {precision}"
            draw_pie(ax, shares[model, precision], label)

        figure.savefig(output, format="pdf", metadata={"CreationDate": None})
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output)


if __name__ == "__main__":
    main()
