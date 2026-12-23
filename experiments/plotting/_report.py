"""Shared styling and PNG export for the numbered report figures."""
from pathlib import Path
from _output import save_png, want_single
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import seaborn as sns
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "results" / "analysis"
TUN = ROOT / "tuning" / "data"
OUT = HERE / "outputs"
MODELS = ["Shallow", "EEGNet", "FBCSP + SVM"]
BLUE, PINK, GREEN = "#6488B8", "#D58D92", "#71A99A"
PALETTE = dict(zip(MODELS, [BLUE, PINK, GREEN]))
GRAY, INK = "#9096A5", "#303446"
DIVERGING = sns.blend_palette(["#426A9B", "#FAFAFC", "#C77580"], as_cmap=True)
fonts = {f.name for f in fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")
             if f in fonts), "DejaVu Sans")
sns.set_theme(style="whitegrid", font=font, rc={
    "axes.unicode_minus": False, "axes.edgecolor": "#B6BBC7", "axes.linewidth": .8,
    "text.color": INK, "axes.labelcolor": INK, "grid.color": "#E6E9EF",
    "grid.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
    "legend.fontsize": 9, "legend.framealpha": .9, "legend.edgecolor": "none",
})


def names(series):
    def short(value):
        key = str(value).lower().replace("-", "").replace("_", "").replace(" ", "")
        if key in ("shallow", "shallowfbcsp", "shallowfbcspnet"):
            return MODELS[0]
        if key in ("eegnet", "eegnetv4"):
            return MODELS[1]
        if key in ("fbcsp", "fbcspsvm", "fbcsp+svm"):
            return MODELS[2]
        return value
    return series.map(short)


def percent(s):
    return s * 100 if s.abs().max() <= 1.00001 else s


def save(fig, stem, *, single=False):
    save_png(fig, stem, single=single, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def export(stem, keys, draw, cols=2, size=(5.8, 4.3)):
    if len(keys) > 1:
        rows = len(keys) // cols
        fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                                 figsize=(size[0]*cols, size[1]*rows))
        for i, (ax, key) in enumerate(zip(axes.flat, keys)):
            draw(ax, key)
            ax.text(0, 1.035, f"({chr(97+i)})", transform=ax.transAxes,
                    weight="bold", va="bottom")
        save(fig, stem)
    for key in keys:
        name = f"{stem}-{key}" if len(keys) > 1 else stem
        if len(keys) > 1 and not want_single(name):
            continue
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        draw(ax, key)
        save(fig, name, single=True)


def tuning(model):
    data = pd.read_csv(TUN / f"{model}.csv")
    return data.loc[data.selected == 1].sort_values(["repeat", "fold"] if "fold" in data else "split")


def tests():
    d = pd.read_csv(ROOT / "data" / "main" / "outer_metrics.csv")
    d["model"] = names(d.model)
    d["ba"] = percent(d.subject_ba)
    return d


def grouped(ax, table, ylabel="平衡准确率（%）"):
    d = table.reindex(columns=MODELS).rename_axis("条件").reset_index().melt(
        id_vars="条件", var_name="模型", value_name="得分")
    sns.barplot(data=d, x="条件", y="得分", hue="模型", palette=PALETTE,
                saturation=1, errorbar=None, ax=ax)
    ax.set(xlabel="", ylabel=ylabel, ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    ax.axhline(50, color=GRAY, lw=.9, ls="--")
    ax.legend(loc="upper center", ncol=3, columnspacing=1, handlelength=1.2)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
