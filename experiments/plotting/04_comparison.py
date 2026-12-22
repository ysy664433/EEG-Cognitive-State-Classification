import seaborn as sns
import pandas as pd
from _report import ROOT, PALETTE, names, percent, export

data = pd.read_csv(ROOT / "comparison" / "models.csv")
data = data.rename(columns={"mean": "ba"} if "ba" not in data else {})
data["model"] = names(data["model"] if "model" in data else data["name"])
data = data.sort_values("ba", ascending=False).reset_index(drop=True)
labels = {"ba": "平衡准确率（%）", "acc": "准确率（%）",
          "f1": "宏平均 F1（%）", "auc": "ROC 曲线下面积（%）"}


def draw(ax, key):
    values = percent(data[key])
    colors = {m: PALETTE.get(m, "#C5CEDD") for m in data.model}
    sns.barplot(x=values, y=data.model, hue=data.model, palette=colors, dodge=False,
                legend=False, saturation=1, errorbar=None, order=list(data.model), ax=ax)
    ends = values
    lo, hi = ("low", "high") if key == "ba" else (key+"_low", key+"_high")
    if lo in data and hi in data:
        low, ends = percent(data[lo]), percent(data[hi])
        ax.errorbar(values, data.index, xerr=[values-low, ends-values],
                    fmt="none", ecolor="#303446", capsize=2, lw=.9)
    for i, score in values.items():
        ax.text(ends[i]+1, i, f"{score:.2f}", va="center", fontsize=9)
    ax.set(xlabel=labels[key], ylabel="", xlim=(0, max(100, ends.max()+12)))
    ax.grid(axis="y", visible=False)


export("04-comparison", list(labels), draw, size=(6.6, 4.8))
