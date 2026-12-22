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
COLORS = ["#6488B8", "#D58D92", "#71A99A", "#A18AC2"]
SPLIT = "r1f1"


def save(fig, name, *, single=False):
    save_png(fig, name, single=single)
    plt.close(fig)


def format_curve(ax, letter):
    ax.set(xlim=(1, 100), xticks=[1, 20, 40, 60, 80, 100], xlabel="Epoch")
    ax.grid(axis="x", visible=False)
    if letter:
        ax.text(0, 1.025, f"({letter})", transform=ax.transAxes, weight="bold", va="bottom")
    sns.despine(ax=ax)


def selection(networks):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.975, bottom=.30, top=.91, wspace=.10)
    ylabel = "验证集平衡准确率（%）"
    for ax, frame, letter in zip(axes, networks, "ab"):
        draw_selection(ax, frame, letter)
    axes[0].set_ylabel(ylabel, fontfamily="Microsoft YaHei")
    limits = axes[0].get_ylim()
    save(fig, "01-hyperparameter")

    for frame, model in zip(networks, ("shallow", "eegnet")):
        if not want_single(f"01-{model}-selection"):
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        fig.subplots_adjust(left=.13, right=.965, bottom=.15, top=.96)
        draw_selection(ax, frame, None)
        ax.set_ylim(limits)
        ax.set_ylabel(ylabel, fontfamily="Microsoft YaHei")
        save(fig, f"01-{model}-selection", single=True)


def draw_selection(ax, frame, letter):
        fold = frame.loc[frame.split == SPLIT]
        best = fold.loc[fold.selected == 1].squeeze(axis=0)
        for candidate, group in fold.groupby("candidate"):
            row = group.iloc[0]
            label = f"K={row.time:.0f}"
            if "pool" in group:
                label += f", P={row.pool:.0f}, S={row.stride:.0f}"
            label += f", LR={row.lr:g}"
            chosen = candidate == best.candidate
            sns.lineplot(
                x=group.epoch, y=100 * group.val_subject_ba, ax=ax,
                estimator=None, errorbar=None, label=label, color=COLORS[candidate],
                lw=1.3 if chosen else 1.0, alpha=1 if chosen else .78,
                zorder=4 if chosen else 2,
            )
        x, y = int(best.epoch), 100 * best.val_subject_ba
        color = COLORS[int(best.candidate)]
        ax.scatter(x, y, s=26, color=color, edgecolors="white", linewidths=.7, zorder=5)
        ax.annotate(
            f"Epoch {x}  ·  {y:.2f}%", xy=(x, y), xytext=(0, 10),
            textcoords="offset points", ha="right" if x > 75 else "center",
            weight="bold", fontsize=10, color="#303446", zorder=6,
        )
        ax.margins(y=.17)
        format_curve(ax, letter)
        ax.set_ylabel("")
        if letter:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.21), ncol=2,
                      fontsize=9, frameon=False, columnspacing=1.2, handlelength=1.7)
        else:
            ax.legend(loc="best", fontsize=9, handlelength=1.7, frameon=True,
                      facecolor="white", edgecolor="none", framealpha=.85)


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
    selection(networks)


if __name__ == "__main__":
    main()
