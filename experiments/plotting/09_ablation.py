import pandas as pd
import seaborn as sns
from _report import export, DIVERGING
from _tables import overview, electrodes, bands as band_data, matrix, band_label

data = overview()
shift = matrix(data.loc[data.test == "shift"], "test", "mean")
channels = matrix(electrodes(), "region", "mean").loc[["motor", "posterior", "central"]]
freq = band_data()
bands = matrix(freq, "condition", "mean").loc[freq.condition.unique()]
labels = {"shift":"三秒窗后移 1 秒", "motor":"运动区 15 通道", "posterior":"后部 15 通道",
          "central":"中央 3 通道"}
labels.update({k:"屏蔽 "+band_label(k) for k in bands.index})
matrix_values = pd.concat([shift, channels, bands]).rename(index=labels)


def draw(ax, key):
    limit = matrix_values.abs().max().max()
    sns.heatmap(matrix_values, annot=True, fmt="+.2f", cmap=DIVERGING, vmin=-limit, vmax=limit,
                linewidths=1, cbar_kws={"label":"平衡准确率变化（百分点）"}, ax=ax)
    ax.hlines([1, 1+len(channels)], 0, 3, color="#939FB1", lw=1.6)
    ax.set(xlabel="", ylabel="")
    ax.set_title("输入条件消融 · 第一轮五折", pad=12)
    ax.tick_params(axis="both", rotation=0)


export("09-ablation", ["all"], draw, size=(7.5, 5.6))
