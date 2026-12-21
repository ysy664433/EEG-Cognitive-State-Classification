"""Export the twelve individual tuning plots as PNG and SVG files."""

from itertools import combinations
from xml.etree import ElementTree as ET

import matplotlib
import numpy as np
import pandas as pd
from inputs import OUTPUTS, TUN, chinese_font

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

OUT = OUTPUTS / "panels"
face = chinese_font()
plt.rcParams.update(
    {
        "font.family": face,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "svg.fonttype": "path",
        "svg.hashsalt": "eeg-training-panels",
        "path.simplify": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)
INK = "#102e44"
SLATE = "#49677c"
TEAL = "#006d64"
BLUE = "#215eaa"
FIRE = "#bc4c18"
GRID = "#d9e5ec"
PALETTE = ["#537eaf", TEAL, "#c17939", "#8265aa"]
DASH = ["-", "-", (0, (5, 2)), (0, (1.8, 1.5))]


def title(fig, left, right):
    fig.text(0.044, 0.934, left, fontsize=24, color=INK, ha="left", va="center", weight="bold")
    fig.text(0.962, 0.934, right, fontsize=15.2, color=SLATE, ha="right", va="center")


def new():
    return plt.figure(figsize=(12.8, 8), dpi=200)


def axes(fig, rect, yr, ticks, fmt):
    ax = fig.add_axes(rect)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a6bac9")
    ax.set_xlim(1, 100)
    ax.set_ylim(*yr)
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.set_yticks(ticks, [fmt(v) for v in ticks])
    ax.grid(axis="y", color=GRID, lw=0.96)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=16, colors=SLATE, length=0, pad=9)
    ax.set_xlabel("训练轮数", color=INK, fontsize=16.3, labelpad=10)
    return ax


def legend(fig, x, y, text, c, style="-", selected=False, size=15.3):
    line = Line2D(
        [x, x + 0.046],
        [y, y],
        linewidth=3.5 if selected else 2.7,
        linestyle=style,
        transform=fig.transFigure,
        color=c,
    )
    fig.add_artist(line)
    fig.text(
        x + 0.059,
        y,
        text,
        ha="left",
        va="center",
        fontsize=size,
        color=TEAL if selected else INK,
        weight="bold" if selected else "normal",
    )


def finish(fig, pos, slug, label):
    key = f"{pos:02d}-{slug}"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for item in fig.findobj(Text):
        if not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        assert 0 <= box.x0 < box.x1 <= 2560 and 0 <= box.y0 < box.y1 <= 1600, (key, item.get_text(), box)
        boxes.append((item.get_text(), box))
    for (name1, b1), (name2, b2) in combinations(boxes, 2):
        assert not b1.overlaps(b2), (key, "overlap", name1, name2)
    png = OUT / (key + ".png")
    fig.savefig(png, dpi=200, facecolor="white", metadata={"Software": "Matplotlib"})
    svg = OUT / (key + ".svg")
    fig.savefig(
        svg, format="svg", transparent=True, metadata={"Date": None, "Creator": "Matplotlib", "Title": label}
    )
    root = ET.parse(svg).getroot()
    assert root.attrib.get("viewBox") == "0 0 921.6 576"
    assert not root.findall(".//{http://www.w3.org/2000/svg}image")
    plt.close(fig)
    print("PASS", key, flush=True)


def selection(d, i, slug, name):
    sub = d[d.split == "r1f1"].sort_values(["candidate", "epoch"])
    assert len(sub) == 400 and sub.selected.sum() == 1
    w = sub[sub.selected == 1].iloc[0]
    assert w.val_subject_ba == sub.val_subject_ba.max()
    fig = new()
    title(fig, name + " · 验证集平衡准确率", "第一轮第一折 · 内层三折")
    ax = axes(
        fig, [0.10, 0.142, 0.856, 0.547], (0.48, 0.81), np.arange(0.50, 0.801, 0.05), lambda y: f"{y:.0%}"
    )
    for j in [2, 3, 0, 1]:
        q = sub[sub.candidate == j]
        r = q.iloc[0]
        chosen = j == w.candidate
        assert q.epoch.tolist() == list(range(1, 101))
        lab = (
            f"核 {r.time}   窗 {r.pool}   步长 {r.stride}" if not i else f"时间核 {r.time} 点"
        ) + f"   学习率 {r.lr:g}"
        xp = [0.067, 0.537] if not i else [0.14, 0.565]
        legend(
            fig, xp[j % 2], 0.839 - (j // 2) * 0.073, lab, PALETTE[j], DASH[j], chosen, 15.1 if not i else 16
        )
        (line,) = ax.plot(
            q.epoch,
            q.val_subject_ba,
            linewidth=3 if chosen else 1.95,
            color=PALETTE[j],
            alpha=1 if chosen else 0.86,
            linestyle=DASH[j],
        )
        assert np.array_equal(line.get_ydata(), q.val_subject_ba)
    x, y = int(w.epoch), w.val_subject_ba
    ax.vlines(x, 0.48, y, color=TEAL, ls=(0, (3, 3)), lw=1.5, alpha=0.65)
    ax.scatter(x, y, s=130, facecolor=TEAL, edgecolor="white", lw=2, zorder=9)
    ax.annotate(
        f"第 {x} 轮   {y:.2%}",
        xy=(x, y),
        xytext=(x - 0.5, 0.799),
        ha="center",
        va="center",
        color=TEAL,
        weight="bold",
        fontsize=16,
        bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor="none", alpha=0.96),
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=1.4, shrinkA=1, shrinkB=6),
    )
    finish(fig, i + 1, slug + "-selection", name + "-验证选参")


def learning(d, i, slug, name):
    keys = d.loc[d.selected == 1, ["split", "candidate"]]
    assert len(keys) == keys.split.nunique() == 15
    chosen = d.merge(keys, on=["split", "candidate"], validate="many_to_one")
    assert len(chosen) == 1500 and chosen.groupby("epoch").size().eq(15).all()
    curves = chosen.groupby("epoch").mean(numeric_only=True)
    for k, metric in enumerate(["accuracy", "loss"]):
        fig = new()
        label = "试次准确率" if k == 0 else "交叉熵损失"
        title(fig, name + " · " + label, "内层训练与验证 · 15 个划分均值")
        legend(fig, 0.349, 0.836, "训练集", BLUE, size=17)
        legend(fig, 0.53, 0.836, "验证集", FIRE, size=17)
        if not k:
            yr = (0.47, 1.0)
            ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            yformat = "{:.0%}".format
            value = "{:.1%}".format
        else:
            yr = (0.10, 1.4) if not i else (0.40, 0.75)
            ticks = [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4] if not i else np.arange(0.40, 0.751, 0.05)
            yformat = ("{:.1f}" if not i else "{:.2f}").format
            value = "{:.2f}".format
        ax = axes(fig, [0.102, 0.142, 0.773, 0.621], yr, ticks, yformat)
        for prefix, c in [("train", BLUE), ("val", FIRE)]:
            series = curves[prefix + "_" + metric]
            assert series.between(*yr).all()
            (line,) = ax.plot(series.index, series.values, color=c, lw=3.3)
            assert np.array_equal(line.get_ydata(), series)
            end = series.iloc[-1]
            drift = (0.011 if prefix == "train" else -0.011) if i and not k else 0.0
            ax.scatter(100, end, s=103, facecolor=c, edgecolor="white", lw=1.8, zorder=5, clip_on=False)
            ax.text(
                102.3,
                end + drift,
                value(end),
                fontsize=17.5,
                va="center",
                ha="left",
                color=c,
                weight="bold",
                clip_on=False,
            )
        finish(fig, 3 + i + 2 * k, slug + "-" + metric, name + "-" + label)


def grids(f):
    f = f[f.split == "r1f1"]
    assert len(f) == 120 and f.selected.sum() == 1
    cmap = LinearSegmentedColormap.from_list(
        "power",
        [
            (0, "#eff4f8"),
            (0.55, "#dbe9f1"),
            (0.74, "#b4deda"),
            (0.84, "#76c3bc"),
            (0.96, "#0b645d"),
            (1, "#004842"),
        ],
    )
    norm = Normalize(0.5, 0.67)
    cs = [0.01, 0.1, 1.0, 10.0, 100.0]
    comp = [2, 4, 6, 8]
    for i, (bank, bn) in enumerate(
        [("standard", "常用四频带"), ("equal4", "等宽九频带"), ("motor", "运动相关三频带")]
    ):
        for j, (kernel, kn) in enumerate([("linear", "线性核"), ("rbf", "RBF 核")]):
            part = f[(f.bank == bank) & (f.kernel == kernel)]
            data = part.pivot(index="components", columns="C", values="val_subject_ba").loc[comp, cs]
            assert data.notna().all().all() and data.size == len(part) == 20
            fig = new()
            title(fig, "FBCSP + SVM · " + bn + " · " + kn, "第一轮第一折 · 内层三折")
            fig.text(0.092, 0.830, "每带 CSP 分量数", ha="left", va="center", color=SLATE, fontsize=16)
            fig.text(0.828, 0.830, "验证集平衡准确率（%）", ha="right", va="center", color=SLATE, fontsize=16)
            ax = fig.add_axes([0.095, 0.151, 0.726, 0.627])
            ax.set_xticks(np.arange(5), [f"{x:g}" for x in cs])
            ax.set_yticks(np.arange(4), [str(x) for x in comp])
            ax.set_xlabel("惩罚参数 C", fontsize=16.3, color=INK, labelpad=10)
            ax.tick_params(axis="both", colors=INK, labelsize=16, pad=9, length=0)
            ax.spines[:].set_visible(False)
            ax.set_xlim(-0.5, 4.5)
            ax.set_ylim(3.5, -0.5)
            for y, m in enumerate(comp):
                for x, c in enumerate(cs):
                    score = data.at[m, c]
                    row = part.loc[(part.components == m) & (part.C == c)].iloc[0]
                    assert row.val_subject_ba == score
                    shade = cmap(norm(score))
                    rgb = np.array(shade[:3])
                    luma = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ [
                        0.2126,
                        0.7152,
                        0.0722,
                    ]
                    fg = "white" if luma < 0.179 else "#061e2b"
                    picked = bool(row.selected)
                    ax.add_patch(
                        Rectangle(
                            (x - 0.499, y - 0.499), 0.998, 0.998, facecolor=shade, edgecolor="white", lw=2.5
                        )
                    )
                    if picked:
                        assert score == f.val_subject_ba.max()
                        ax.add_patch(
                            Rectangle(
                                (x - 0.477, y - 0.468),
                                0.954,
                                0.936,
                                ec="#ffbd3b",
                                lw=3.7,
                                fc="none",
                                zorder=4,
                            )
                        )
                    ax.text(
                        x,
                        y,
                        f"{score * 100:.2f}",
                        ha="center",
                        va="center",
                        fontsize=20.5,
                        color=fg,
                        weight="bold" if picked else "normal",
                    )
            ca = fig.add_axes([0.855, 0.154, 0.021, 0.620])
            cb = fig.colorbar(
                matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
                cax=ca,
                ticks=[0.50, 0.55, 0.60, 0.65, 0.67],
                format=lambda x, pos: f"{x:.0%}",
            )
            cb.outline.set_visible(False)
            cb.ax.tick_params(colors=SLATE, length=0, pad=7, labelsize=14.4)
            cb.solids.set_rasterized(False)
            finish(fig, 7 + 2 * i + j, "fbcsp-" + bank + "-" + kernel, "FBCSP-" + bn + "-" + kn)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (slug, label) in enumerate([("shallow", "ShallowFBCSPNet"), ("eegnet", "EEGNet")]):
        d = pd.read_csv(TUN / "data" / (slug + ".csv"))
        selection(d, i, slug, label)
        learning(d, i, slug, label)
    grids(pd.read_csv(TUN / "data/fbcsp.csv"))
