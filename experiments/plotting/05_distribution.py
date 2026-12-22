import numpy as np
import seaborn as sns
from _report import MODELS, PALETTE, GRAY, export
from _tables import subjects

scores = subjects()
pairs = [(0, 1), (0, 2), (1, 2)]
diff = {f"{MODELS[i]} − {MODELS[j]}": scores.iloc[:, i]-scores.iloc[:, j] for i,j in pairs}


def draw(ax, key):
    np.random.seed(113)
    vertical = key == "subjects"
    data = scores if vertical else scores.assign(**diff)[list(diff)]
    options = dict(data=data, orient="v" if vertical else "h", ax=ax)
    sns.violinplot(**options, palette=list(PALETTE.values()), cut=0, inner=None, alpha=.55, linewidth=1)
    sns.stripplot(**options, jitter=.18, size=2.7, color="#303446", alpha=.42)
    sns.boxplot(**options, width=.12, color="white", showfliers=False, linewidth=1)
    if vertical:
        ax.axhline(50, color=GRAY, ls="--", lw=1)
        ax.set(xlabel="", ylabel="被试平衡准确率（%）")
    else:
        ax.axvline(0, color=GRAY, ls="--", lw=1)
        ax.set(xlabel="配对平衡准确率差值（百分点）", ylabel="")


export("05-distribution", ["subjects", "paired"], draw, size=(6.6, 4.6))
