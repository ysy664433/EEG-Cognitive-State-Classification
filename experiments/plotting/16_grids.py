"""同一行使用四种条件下相同受试者的成绩，最右侧显示差中之差。"""
from _report import BLUE, INK, MODELS, PALETTE, ROOT, names, pd, plt, save, sns

labels = {
    "wide": "单一宽带", "sensors": "电极方差替代 CSP", "random_space": "随机投影替代 CSP",
    "no_log": "去对数", "no_drop": "关 Dropout", "no_point": "去逐点卷积",
    "no_depth": "去逐通道卷积", "freeze_time": "冻结时间卷积", "freeze_space": "冻结空间卷积",
}
data = pd.read_csv(ROOT / "data/internal/interactions.csv")
data["name"] = pd.Categorical(names(data.model), categories=MODELS, ordered=True)
data = data.sort_values("name", kind="stable")
conditions = [f"{r.name}    {labels[r.factor_a]}   ×   {labels[r.factor_b]}" for r in data.itertuples()]

fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.25, 1]})
scores = data[["base", "a", "b", "both"]] * 100
sns.heatmap(scores, cmap=sns.light_palette(BLUE, as_cmap=True), vmin=50, vmax=80,
            annot=True, fmt=".2f", linewidths=1, cbar=False, ax=left,
            xticklabels=["完整", "仅改 A", "仅改 B", "同时改"], yticklabels=conditions)
left.tick_params(axis="both", rotation=0)
left.set_title("改动 A × 改动 B   |   平衡准确率（%）", pad=12)
right.axvline(0, color=INK, ls="--", lw=1)
for i, row in enumerate(data.itertuples()):
    x = 100 * row.interaction
    err = [[x - 100 * row.low], [100 * row.high - x]]
    right.errorbar(x, i + .5, xerr=err, fmt="o", color=PALETTE[row.name], ms=7, lw=2, capsize=4)
    right.text(1.02, i + .5, f"{x:+.2f}", transform=right.get_yaxis_transform(), va="center")
    if i and data.name.iloc[i-1] != row.name:
        left.axhline(i, color="#B6BBC7", lw=1.2)
        right.axhline(i, color="#B6BBC7", lw=1.2)
right.set(yticks=[], ylim=(len(data), 0), xlim=(-16, 7), xticks=[-15, -10, -5, 0, 5])
right.set_title("交互量及 95% 区间（百分点）", pad=12)
fig.suptitle("两项改动的联合消融   ·   第一轮五折", weight="bold")
save(fig, "16-grids")
