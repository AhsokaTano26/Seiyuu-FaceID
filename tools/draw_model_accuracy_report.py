#!/usr/bin/env python3
"""Plot version-bound model metrics from public aggregate snapshots, without inference.

Run from the repository root:
uv run --no-project --python 3.13 --with matplotlib==3.10.9 --with numpy==2.5.4 \
    python tools/draw_model_accuracy_report.py
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "seiyuu-model-report-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs/figures/model_accuracy_20261103"

# Reference-matched rounded ML-paper palette (teal / mint / deep teal-blue / crimson / slate)
INK = "#111827"
MUTED = "#4B5563"
GRID = "#DCE3EC"
TRACK = "#F1F4F8"
BORDER = "#3B4A5E"
PLUM = "#4A2545"
TEAL_DEEP = "#127494"
TEAL_MID = "#58A6A3"
MINT = "#8ECBC4"
MINT_SOFT = "#C6EAE2"
SLATE_BORDER = "#A4B0C4"
RED = "#DC2626"
BLUSH = "#F8B4B4"
AMBER = "#E08E45"


def select_font(candidates):
    for family in candidates:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=[family]), fallback_to_default=False
            )
            face = FT2Font(path)
            if face.family_name.casefold() == family.casefold():
                return family, path, set(face.get_charmap())
        except (ValueError, OSError, RuntimeError):
            continue
    raise RuntimeError(f"No permitted font available: {candidates}")


def style():
    latin = select_font(["Comic Sans MS", "Chalkboard SE", "Arial Rounded MT Bold", "DejaVu Sans"])
    cjk = select_font(
        ["Resource Han Rounded CN", "Yuanti SC", "YouYuan", "Hiragino Sans GB", "STHeiti"]
    )
    plt.rcParams.update(
        {
            "font.family": [latin[0], cjk[0]],
            "font.size": 9.5,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.unicode_minus": False,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "seiyuu-model-accuracy-20261103-v3",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )
    print(f"Fonts: Latin={latin[0]}; Chinese={cjk[0]}")
    return latin, cjk


def axes_style(ax, *, horizontal=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)
    ax.spines["left"].set_color(BORDER)
    if horizontal:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    ax.grid(axis="x" if horizontal else "y", color=GRID, linewidth=0.8, linestyle="--", alpha=0.85)


def add_header_pill(fig, x, y, text, fill="#F3F5F9", edge=SLATE_BORDER):
    fig.text(
        x,
        y,
        text,
        va="top",
        ha="left",
        fontsize=9.6,
        fontweight="bold",
        color=INK,
        bbox={
            "boxstyle": "round,pad=0.35,rounding_size=0.35",
            "facecolor": fill,
            "edgecolor": edge,
            "linewidth": 1.8,
        },
    )


def draw_version_metrics(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.8))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.22, top=0.72, wspace=0.56)
    labels = ["Top-1 准确率", "Top-5 准确率", "自动接受准确率", "自动接受覆盖率"]
    keys = ["top1_accuracy", "top5_accuracy", "accepted_precision", "coverage"]
    versions = [
        ("old", TEAL_DEEP, "#DCEEFB", "a  历史模型：50 身份"),
        ("new", TEAL_MID, MINT_SOFT, "b  当前发布：606 身份"),
    ]
    y = np.arange(len(keys))
    for index, (key, color, pill_fill, heading) in enumerate(versions):
        model = data[key]
        ax = axes[index]
        values = [100 * model["metrics"][metric] for metric in keys]
        ax.barh(
            y,
            [100] * 4,
            height=0.56,
            color=TRACK,
            edgecolor=SLATE_BORDER,
            linewidth=1.1,
            linestyle="--",
            zorder=1,
        )
        ax.barh(y, values, height=0.56, color=color, edgecolor=PLUM, linewidth=1.35, zorder=2)
        for pos, value in zip(y, values, strict=True):
            ax.text(
                value - 3.0,
                pos,
                f"{value:.2f}%",
                va="center",
                ha="right",
                fontsize=9.0,
                fontweight="bold",
                color="white",
                zorder=3,
            )
        ax.set(yticks=y, yticklabels=labels, xlim=(0, 102), xticks=[0, 25, 50, 75, 100])
        ax.invert_yaxis()
        ax.set_xlabel("比例 (%)", color=INK)
        axes_style(ax, horizontal=True)
        x_head = 0.03 if index == 0 else 0.54
        add_header_pill(fig, x_head, 0.94, heading, fill=pill_fill, edge=color)
        fig.text(
            x_head + 0.005,
            0.825,
            f"{model['tag']}  ·  留出测试 {model['metrics']['samples']:,} 张",
            va="top",
            fontsize=8.2,
            color=MUTED,
        )
    fig.text(
        0.03,
        0.055,
        "注：两版身份集合、留出测试集与标签审核口径不同，各自独立统计"
        "（自动接受阈值均为 0.95），不构成同条件对比。",
        fontsize=8.0,
        color=MUTED,
    )
    return fig


def draw_threshold_outcomes(data):
    model = data["new"]
    metrics = model["metrics"]
    outcomes = metrics["outcomes"]
    fig, axes = plt.subplots(
        2, 1, figsize=(7.3, 4.45), gridspec_kw={"height_ratios": [1.0, 1.25]}
    )
    fig.subplots_adjust(left=0.23, right=0.95, bottom=0.14, top=0.81, hspace=1.35)
    add_header_pill(
        fig,
        0.03,
        0.96,
        f"606 身份模型（{model['tag']}）· 阈值 0.95 处置分解",
        fill="#F3F5F9",
        edge=SLATE_BORDER,
    )
    first, second = axes
    categories = [
        (outcomes["accepted_correct"], "正确自动接受", TEAL_MID),
        (outcomes["accepted_wrong"], "误接受", RED),
        (metrics["review"], "转人工复核", AMBER),
    ]
    left = 0.0
    handles, labels = [], []
    for count, name, color in categories:
        share = 100 * count / metrics["samples"]
        first.barh(0, share, left=left, color=color, edgecolor=PLUM, linewidth=1.3, height=0.52)
        left += share
        handles.append(Patch(facecolor=color, edgecolor=PLUM, linewidth=1.2))
        labels.append(f"{name}: {count:,} ({share:.2f}%)")
    first.text(
        48.0,
        0,
        f"正确自动接受  {outcomes['accepted_correct']:,} / {metrics['samples']:,} (97.93%)",
        va="center",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="white",
    )
    error_center = (
        100 * (outcomes["accepted_correct"] + outcomes["accepted_wrong"] / 2) / metrics["samples"]
    )
    first.annotate(
        "误接受 15 张 (0.17%)",
        xy=(error_center, 0.28),
        xytext=(70, 0.62),
        fontsize=8.6,
        fontweight="bold",
        color=RED,
        arrowprops={"arrowstyle": "-|>", "color": RED, "linewidth": 1.6, "mutation_scale": 12},
    )
    first.set(xlim=(0, 100), ylim=(-0.55, 0.78), yticks=[], xticks=[0, 20, 40, 60, 80, 100])
    first.set_xlabel("占全部留出测试人脸的比例 (%)", color=INK)
    first.text(
        -0.25,
        1.18,
        f"a  全部留出测试人脸处置 (n = {metrics['samples']:,})",
        transform=first.transAxes,
        fontsize=9.5,
        fontweight="bold",
    )
    leg = first.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.56),
        ncol=3,
        columnspacing=1.1,
        handlelength=1.1,
        handletextpad=0.45,
        facecolor="#F8F9FB",
        edgecolor="#1F2937",
        framealpha=1.0,
    )
    leg.get_frame().set_linestyle("--")
    leg.get_frame().set_linewidth(1.3)
    axes_style(first, horizontal=True)

    errors = [outcomes["accepted_wrong"], outcomes["review_wrong"]]
    second.barh(
        [0, 1],
        [54, 54],
        height=0.52,
        color=TRACK,
        edgecolor=SLATE_BORDER,
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    second.barh(
        [0, 1], errors, height=0.52, color=[RED, AMBER], edgecolor=PLUM, lw=1.35, zorder=2
    )
    for i, count in enumerate(errors):
        second.text(
            count + 1.1,
            i,
            f"{count} / 54  ({100 * count / 54:.2f}%)",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
            color=INK,
            zorder=3,
        )
    second.set(
        yticks=[0, 1],
        yticklabels=["自动接受中的错误", "转复核拦截的错误"],
        xlim=(0, 56),
        xticks=[0, 10, 20, 30, 40, 50],
    )
    second.invert_yaxis()
    second.set_xlabel("Top-1 错误人脸数 (张)", color=INK)
    second.text(
        -0.25,
        1.14,
        "b  54 张 Top-1 错误人脸的阈值拦截情况",
        transform=second.transAxes,
        fontsize=9.5,
        fontweight="bold",
    )
    axes_style(second, horizontal=True)
    fig.text(
        0.03,
        0.02,
        "注：转复核仅代表系统触发人工复核，不代表错误已被人工纠正。",
        fontsize=8.0,
        color=MUTED,
    )
    return fig


def draw_sample_support(data):
    support = data["new_support"]
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 4.05))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.28, top=0.75, wspace=0.22)
    add_header_pill(
        fig,
        0.03,
        0.96,
        f"606 身份模型（{data['new']['tag']}）· 单身份样本量分布",
        fill="#F3F5F9",
        edge=SLATE_BORDER,
    )
    ymax = 25 * math.ceil(max(max(support["fit_histogram"]), max(support["test_histogram"])) / 25)
    panels = [
        ("fit", TEAL_DEEP, "a  实际拟合样本 (中位数 49 张)"),
        ("test", TEAL_MID, "b  留出测试样本 (中位数 8 张)"),
    ]
    for index, (name, color, subtitle) in enumerate(panels):
        ax = axes[index]
        labels, counts = support[name + "_bin_labels"], support[name + "_histogram"]
        positions = np.arange(len(labels))
        ax.bar(
            positions, counts, color=color, edgecolor=PLUM, linewidth=1.25, width=0.68, zorder=2
        )
        for pos, count in zip(positions, counts, strict=True):
            ax.text(
                pos,
                count + 4.0,
                str(count),
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=INK,
            )
        ax.set(xticks=positions, xticklabels=labels, ylim=(0, ymax + 20))
        ax.tick_params(axis="x", labelrotation=35, labelsize=8.2)
        if index == 0:
            ax.set_ylabel("身份数 (个)", color=INK)
        ax.set_xlabel("每个身份的人脸数区间 (张)", color=INK)
        ax.text(0.0, 1.07, subtitle, transform=ax.transAxes, fontsize=9.3, fontweight="bold")
        axes_style(ax)
    # Keep FancyBboxPatch imported cleanly for consistent rounded primitives
    _ = FancyBboxPatch
    fig.text(
        0.03,
        0.035,
        "注：208 / 606 个身份（34.32%）的测试样本不超过 5 张，"
        "个别少样本身份的稳定性仍需更多独立来源样本验证。",
        fontsize=8.0,
        color=MUTED,
    )
    return fig


def export(fig, name, output, fonts):
    fig.canvas.draw()
    allowed = fonts[0][2] | fonts[1][2]
    glyphs = set()
    for text in fig.findobj(Text):
        if text.get_visible():
            glyphs.update(c for c in text.get_text() if not c.isspace())
    missing = glyphs - {chr(code) for code in allowed}
    if missing:
        raise ValueError(f"Uncovered figure glyphs: {missing}")
    outputs = {}
    for extension in ("png", "pdf", "svg"):
        path = output / f"{name}.{extension}"
        fig.savefig(
            path, dpi=400, bbox_inches="tight", pad_inches=0.08, transparent=extension == "svg"
        )
        outputs[extension] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    plt.close(fig)
    return {"outputs": outputs, "glyph_coverage": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_OUTPUT / "aggregate_metrics.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    assert data["new"]["metrics"]["top1_correct"] == 8705
    assert data["new"]["metrics"]["samples"] == 8759
    args.output.mkdir(parents=True, exist_ok=True)
    fonts = style()
    figures = {}
    for function, name in [
        (draw_version_metrics, "model_version_metrics"),
        (draw_threshold_outcomes, "model606_threshold_outcomes"),
        (draw_sample_support, "model606_sample_support"),
    ]:
        figures[name] = export(function(data), name, args.output, fonts)
    manifest = {
        "primary_model_tag": data["primary_model_tag"],
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "fonts": {
            key: {"family": font[0], "file": Path(font[1]).name}
            for key, font in zip(("latin", "chinese"), fonts, strict=True)
        },
        "figures": figures,
    }
    (args.output / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
