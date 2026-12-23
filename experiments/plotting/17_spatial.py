"""两组空间对照。网络匹配可训练参数量，FBCSP 匹配输入 SVM 的特征数。"""
from _report import GRAY, GREEN, PALETTE, ROOT, pd, plt, save, sns

data = pd.read_csv(ROOT / "data/internal/summary.csv").set_index(["model", "condition"])
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.65), layout="constrained")


def draw(ax, groups, columns, colors, title):
    rows = [(name, label, 100 * data.loc[(model, key), "ba"])
            for name, pairs in groups.items()
            for label, (model, key) in zip(columns, pairs, strict=True)]
    scores = pd.DataFrame(rows, columns=["条件", "处理", "BA"])
    sns.barplot(data=scores, x="条件", y="BA", hue="处理", palette=colors,
                saturation=1, errorbar=None, ax=ax)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
    ax.set(xlabel="", ylabel="平衡准确率（%）", ylim=(0, 100))
    ax.set_title(title, pad=10)
    ax.legend(loc="upper center", ncol=len(columns), handlelength=1.2, columnspacing=1.3)
    ax.grid(axis="x", visible=False)
    ax.axhline(50, color=GRAY, lw=.9, ls="--")


draw(left, {label: [("shallow", key), ("eegnet", key)] for label, key in
            [("电极等权平均", "mean_space"), ("冻结空间卷积", "freeze_space"), ("学习空间卷积", "base")]},
     ["Shallow", "EEGNet"], PALETTE, "同一网络内，前两组可训练参数量相同")
draw(right, {"多频带": [("fbcsp_svm", "base"), ("fbcsp_svm", "random_space")],
             "单一宽带": [("fbcsp_svm", "wide"), ("fbcsp_svm", "wide_random")]},
     ["CSP", "随机投影"], [GREEN, GRAY], "FBCSP + SVM   |   同一折的特征数相同")
fig.suptitle("空间信息的提取方式   ·   第一轮五折", weight="bold")
save(fig, "17-spatial")
