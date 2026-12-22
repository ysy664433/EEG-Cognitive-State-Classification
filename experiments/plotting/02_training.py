from pathlib import Path
from _output import save_png, want_single

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results" / "analysis" / "tuning" / "data"
OUT = HERE / "outputs"
COLORS = ["#6488B8", "#D58D92"]


def save(fig, name, *, single=False):
    save_png(fig, name, single=single)
    plt.close(fig)


def format_curve(ax, letter):
    ax.set(xlim=(1, 100), xticks=[1, 20, 40, 60, 80, 100], xlabel="Epoch")
    ax.grid(axis="x", visible=False)
    if letter:
        ax.text(0, 1.025, f"({letter})", transform=ax.transAxes, weight="bold", va="bottom")
    sns.despine(ax=ax)


def draw_curve(ax, selected, metric, letter=None):
    scale = 100 if metric == "accuracy" else 1
    for prefix, label, color in zip(("train", "val"), ("Training", "Validation"), COLORS):
        sns.lineplot(
            x=selected.epoch, y=selected[f"{prefix}_{metric}"] * scale,
            estimator="mean", errorbar="sd", err_kws={"alpha": .15},
            ax=ax, color=color, label=label, lw=1.0, legend=False,
        )
    format_curve(ax, letter)
    ax.set_ylabel("")


def training(networks):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    fig.subplots_adjust(left=.08, right=.975, bottom=.14, top=.95, hspace=.36, wspace=.10)
    panels = []
    for col, frame in enumerate(networks):
        # Keep all 100 epochs of the configuration selected in each outer split.
        keys = frame.loc[frame.selected == 1, ["split", "candidate"]]
        selected = frame.merge(keys, on=["split", "candidate"])
        for row, metric in enumerate(("accuracy", "loss")):
            ax = axes[row, col]
            draw_curve(ax, selected, metric, "abcd"[2 * row + col])
            panels.append((row, ("shallow", "eegnet")[col], selected, metric))
    axes[0, 0].set_ylabel("准确率（%）", fontfamily="Microsoft YaHei")
    axes[1, 0].set_ylabel("交叉熵损失", fontfamily="Microsoft YaHei")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    scales = [(ax.get_ylim(), ax.get_ylabel()) for ax in axes[:, 0]]
    save(fig, "02-training")

    for row, model, selected, metric in panels:
        if not want_single(f"02-{model}-{metric}"):
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        fig.subplots_adjust(left=.13, right=.965, bottom=.15, top=.95)
        draw_curve(ax, selected, metric)
        limits, ylabel = scales[row]
        ax.set_ylim(limits)
        ax.set_ylabel(ylabel, fontfamily="Microsoft YaHei")
        ax.legend(loc="best", fontsize=10, frameon=True, facecolor="white",
                  edgecolor="none", framealpha=.85)
        save(fig, f"02-{model}-{metric}", single=True)


def main():
    sns.set_theme(style="whitegrid", rc={
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.linewidth": 1, "axes.edgecolor": "#949AAA",
        "grid.color": "#E6E9EF", "grid.linewidth": .7,
        "text.color": "#303446", "axes.labelcolor": "#303446",
        "pdf.fonttype": 42,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    networks = [pd.read_csv(DATA / f"{name}.csv") for name in ("shallow", "eegnet")]
    training(networks)


if __name__ == "__main__":
    main()
