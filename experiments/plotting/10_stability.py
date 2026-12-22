import seaborn as sns
from _report import tests, export, MODELS, PALETTE, INK

data = tests()
folds = data.groupby(["model", "split", "repeat"]).ba.agg(["mean", "min", "max", "count"]).reset_index()
folds["range"] = folds["max"] - folds["min"]


def draw(ax, key):
    d = folds if key == "mean" else folds.loc[folds["count"] > 1]
    order = [m for m in MODELS if m in set(d.model)]
    sns.boxplot(data=d, x="model", y=key, hue="model", order=order, palette=PALETTE,
                width=.48, dodge=False, legend=False, showfliers=False, linewidth=1,
                boxprops={"alpha": .55}, ax=ax)
    for r, marker in zip(sorted(d.repeat.unique()), ["o", "^", "s"]):
        part = d.loc[d.repeat == r]
        x = part.model.map(dict(zip(order, range(len(order))))) + (r-2)*.13
        ax.scatter(x, part[key], marker=marker, s=22, color=INK, alpha=.75, label=f"第 {r} 轮")
    ax.set(xlabel="", ylabel="外层测试平衡准确率（%）" if key == "mean" else "训练种子极差（百分点）")
    ax.legend(loc="best")
    ax.grid(axis="x", visible=False)


export("10-stability", ["mean", "range"], draw)
