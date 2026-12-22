import numpy as np
import pandas as pd
import seaborn as sns
from _report import tests, export, MODELS, PALETTE, GRAY
from _tables import read_csv

keys = ["shallow", "eegnet", "fbcsp"]
test = tests().groupby(["split", "model"], as_index=False).ba.mean()
valid = read_csv("main/choices.csv")
valid["validation"] = valid.inner_subject_ba * 100
paired = valid.merge(test, on=["model", "split"])
panels = {key: paired.loc[paired.model == model] for key, model in zip(keys, MODELS)}
all_scores = pd.concat(panels.values())[["validation", "ba"]].to_numpy()
limits = (np.floor(all_scores.min()-1), np.ceil(all_scores.max()+1))


def draw(ax, key):
    model = MODELS[keys.index(key)]
    ax.plot(limits, limits, ls="--", lw=1, color=GRAY)
    sns.scatterplot(data=panels[key], x="validation", y="ba", color=PALETTE[model],
                    s=55, edgecolor="white", label=model, ax=ax)
    ax.set(xlim=limits, ylim=limits, xlabel="内层验证平衡准确率（%）", ylabel="外层测试平衡准确率（%）")
    ax.set_aspect("equal")
    ax.legend(loc="best")


export("13-generalization", keys, draw, cols=3, size=(4.8, 4.6))
