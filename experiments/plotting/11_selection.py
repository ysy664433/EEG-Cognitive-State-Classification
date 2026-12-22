import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from _report import tuning, export, BLUE, GREEN, PINK

keys = ["shallow", "eegnet", "fbcsp"]


def draw(ax, key):
    d = tuning(key).copy()
    d[["r", "f"]] = d.split.str.extract(r"r(\d+)f(\d+)").astype(int)
    ids = sorted(d.candidate.unique())
    palette = [BLUE, PINK, GREEN, "#A18AC2", "#E4A36B", "#95A8BC"]
    if len(ids) > len(palette):
        palette = sns.husl_palette(len(ids), s=.48, l=.7)
    d["idx"] = d.candidate.map(dict(zip(ids, range(len(ids)))))
    labels, handles = [], []
    for i, candidate in enumerate(ids):
        row = d.loc[d.candidate == candidate].iloc[0]
        if key == "fbcsp":
            desc = f"{row.bank} / {row.kernel} / C={row.C:g} / CSP={row.components}"
        else:
            desc = f"K={row.time}"
            if key == "shallow":
                desc += f" P={row.pool} S={row.stride}"
            desc += f" LR={row.lr:g}"
        handles.append(Patch(color=palette[i], label=f"{i+1}  {desc}"))
    d["label"] = (d.idx+1).astype(str)
    if key != "fbcsp":
        d["label"] += "\n" + d.epoch.astype(str) + " 轮"
    matrix = d.pivot(index="r", columns="f", values="idx")
    sns.heatmap(matrix, cmap=ListedColormap(palette[:len(ids)]), vmin=-.5, vmax=len(ids)-.5,
                annot=d.pivot(index="r", columns="f", values="label"), fmt="", cbar=False,
                linewidths=1.5, linecolor="white", ax=ax)
    ax.set(xlabel="外层折次", ylabel="重复轮次")
    ax.tick_params(axis="y", rotation=0)
    ax.legend(handles=handles, bbox_to_anchor=(.5, -.22), loc="upper center",
              fontsize=8, frameon=False, ncol=2 if len(ids)>6 else 1)


export("11-selection", keys, draw, cols=3, size=(5.4, 5.4))
