import numpy as np
import seaborn as sns
from _report import export, MODELS, PALETTE, BLUE, PINK, INK
from _tables import read_csv

cost = read_csv("main/costs.csv").set_index("model").loc[MODELS]
median = "cpu_ms_median"
sizes = cost["file_KiB_median"]


def times():
    fields = {"local_seconds_median": "本机", "cloud_seconds_median": "云端 V100S"}
    return (cost[list(fields)].rename(columns=fields).reset_index()
            .melt(id_vars="model", var_name="device", value_name="seconds")
            .dropna(subset=["seconds"]))


def draw(ax, key):
    if key == "training":
        data = times()
        sns.barplot(data=data, y="model", x="seconds", hue="device", order=MODELS,
                    errorbar=None, palette={"本机":BLUE,"云端 V100S":PINK}, saturation=1, ax=ax)
        ax.legend(loc="best")
        ax.set_xlabel("训练耗时（秒）")
        values = data.seconds
    else:
        values = sizes if key == "size" else cost[median]
        sns.barplot(y=MODELS, x=values.to_numpy(), hue=MODELS, palette=PALETTE,
                    legend=False, dodge=False, saturation=1, errorbar=None, ax=ax)
        if key == "cpu":
            ax.errorbar(values, np.arange(len(MODELS)), fmt="o", ms=3, color=INK, capsize=3,
                        xerr=[values-cost.cpu_ms_p10, cost.cpu_ms_p90-values], lw=1)
        ax.set_xlabel("权重文件大小（KiB）" if key=="size" else "单试次 CPU 推理时间（毫秒）")
    if values.max() > 30*values.min() > 0:
        ax.set_xscale("log")
        ax.set_xlim(values.min()/3, values.max()*6)
    else:
        ax.set_xlim(0, max(values.max(),cost.cpu_ms_p90.max() if key=="cpu" else 0)*1.32)
    for container in ax.containers:
        if hasattr(container, "patches"):
            ax.bar_label(container, fmt="%.3g", padding=4, fontsize=9)
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)


export("12-efficiency", ["size","cpu","training"], draw, cols=3, size=(5.3,4))
