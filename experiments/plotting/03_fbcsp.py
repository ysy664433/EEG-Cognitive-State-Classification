from pathlib import Path
from _output import save_png, want_single

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results" / "analysis" / "tuning" / "data"
OUT = HERE / "outputs"
KERNELS = ("linear", "rbf")
BANKS = ("standard", "equal4", "motor")
SPLIT = "r1f1"
FONT = "Microsoft YaHei"
CMAP = sns.blend_palette(["#F5F7FB", "#D7E2F0", "#A3BBD8", "#6688B0", "#344F74"], as_cmap=True)


def save(fig, name, *, single=False):
    save_png(fig, name, single=single)
    plt.close(fig)


def draw_grid(ax, part, limits, colorbar=None, letter=None):
    grid = part.pivot(index="components", columns="C", values="ba")
    grid = grid.loc[[2, 4, 6, 8], [.01, .1, 1, 10, 100]]
    sns.heatmap(
        grid, ax=ax, cmap=CMAP, **limits, annot=True, fmt=".2f",
        linewidths=1, linecolor="white", xticklabels=[f"{c:g}" for c in grid.columns],
        cbar=colorbar is not None, cbar_ax=colorbar,
    )
    if colorbar is not None:
        colorbar.set_ylabel("验证集平衡准确率（%）", fontfamily=FONT)
    for picked in part.loc[part.selected == 1].itertuples():
        x = grid.columns.get_loc(picked.C)
        y = grid.index.get_loc(picked.components)
        ax.add_patch(Rectangle((x + .025, y + .025), .95, .95,
                               fill=False, edgecolor="#E4A36B", lw=2))
    ax.set_xlabel("C")
    ax.set_ylabel("每频带 CSP 分量数" if letter in (None, "a", "d") else "", fontfamily=FONT)
    ax.tick_params(axis="both", labelrotation=0)
    if letter:
        ax.text(0, 1.025, f"({letter})", transform=ax.transAxes, weight="bold", va="bottom")


def main():
    sns.set_theme(style="white", rc={
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "text.color": "#303446", "axes.labelcolor": "#303446",
    })
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DATA / "fbcsp.csv")
    fold = frame.loc[frame.split == SPLIT].copy()
    fold["ba"] = 100 * fold.val_subject_ba
    limits = dict(vmin=fold.ba.min(), vmax=fold.ba.max())

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=.06, right=.91, bottom=.085, top=.95, wspace=.15, hspace=.32)
    colorbar = fig.add_axes([.926, .085, .012, .865])
    panels = []
    for row, kernel in enumerate(KERNELS):
        for col, bank in enumerate(BANKS):
            part = fold.loc[(fold.bank == bank) & (fold.kernel == kernel)]
            index = row * 3 + col
            draw_grid(axes[row, col], part, limits, colorbar if index == 0 else None, "abcdef"[index])
            panels.append((kernel, bank, part))
    save(fig, "03-fbcsp")

    for kernel, bank, part in panels:
        if not want_single(f"03-fbcsp-{kernel}-{bank}"):
            continue
        fig, ax = plt.subplots(figsize=(6, 4.5))
        fig.subplots_adjust(left=.12, right=.81, bottom=.15, top=.95)
        colorbar = fig.add_axes([.84, .15, .025, .80])
        draw_grid(ax, part, limits, colorbar)
        save(fig, f"03-fbcsp-{kernel}-{bank}", single=True)


if __name__ == "__main__":
    main()
