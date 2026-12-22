import seaborn as sns
from _report import export, BLUE, PINK, DIVERGING, MODELS
from _tables import bands as band_data, matrix, band_label

recall = band_data()
bands = matrix(recall, "condition", "mean").loc[recall.condition.unique()]
bands.index = [band_label(k) for k in bands.index]
recall["band_label"] = recall.condition.map(band_label)
recall = recall.loc[recall.band_label.isin(["8–13 Hz", "13–30 Hz"])].copy()
recall["label"] = recall.band_label + " · " + recall.model
long = recall.melt(id_vars="label", value_vars=["left_delta", "right_delta"])
long["value"] *= 100
long["hand"] = long.variable.map({"left_delta": "左手", "right_delta": "右手"})


def draw(ax, key):
    if key == "bands":
        limit = bands.abs().max().max()
        sns.heatmap(bands.T, cmap=DIVERGING, vmin=-limit, vmax=limit, annot=True,
                    fmt="+.2f", linewidths=1, cbar_kws={"label":"平衡准确率变化（百分点）"}, ax=ax)
        ax.set(xlabel="屏蔽频带", ylabel="")
        ax.tick_params(axis="both", rotation=0)
    else:
        sns.barplot(data=long, y="label", x="value", hue="hand", palette=[BLUE,PINK],
                    saturation=1, errorbar=None, ax=ax)
        ax.axvline(0, lw=.9, color="#303446")
        ax.set(xlabel="召回率变化（百分点）", ylabel="")
        ax.legend(loc="best")


export("08-frequency", ["bands", "recall"], draw, size=(6.8, 4.6))
