"""实验清单只依赖训练配置。所有变体沿用所在折的内层选参结果。"""
from dataclasses import dataclass
from pathlib import Path

from experiments.ablations.protocol import FOLDS, MODELS, SEEDS, TABLES

DATA = TABLES / "internal"
OUTPUT = Path(__file__).resolve().parent / "outputs"
INITIAL = {
    "fbcsp_svm": ("wide", "sensors", "no_log", "no_scale", "no_shrink", "no_trace", "wide_sensors"),
    "shallow": ("no_log", "relu_mean", "mean_space", "no_drop", "abs", "max_pool",
                "no_bn", "freeze_time", "no_log_drop"),
    "eegnet": ("no_point", "no_drop", "no_depth", "mean_space", "no_bn", "freeze_time",
               "no_elu", "no_point_drop", "no_sep"),
}
# 观察到电极平均使两个网络接近 50% 后，增加维度或可训练参数量相同的对照。
EXTRA = {"fbcsp_svm": ("random_space", "wide_random"),
         "shallow": ("freeze_space", "freeze_both"), "eegnet": ("freeze_space", "freeze_both")}
CONDITIONS = {m: ("base", *INITIAL[m], *EXTRA[m]) for m in MODELS}
GRIDS = {
    "fbcsp_svm": (("wide", "sensors", "wide_sensors"), ("wide", "random_space", "wide_random")),
    "shallow": (("no_log", "no_drop", "no_log_drop"), ("freeze_time", "freeze_space", "freeze_both")),
    "eegnet": (("no_point", "no_drop", "no_point_drop"), ("no_point", "no_depth", "no_sep"),
               ("freeze_time", "freeze_space", "freeze_both")),
}


def seeds(model, condition):
    # 经典 SVM 确定性拟合。只有随机投影对照需要生成三组投影方向。
    return SEEDS[:1] if model == "fbcsp_svm" and condition not in EXTRA[model] else SEEDS


@dataclass(frozen=True)
class Job:
    model: str
    condition: str
    split: str
    seed: int

    @property
    def path(self):
        return Path(self.model, self.condition, self.split, f"s{self.seed}")

    @property
    def file(self):
        return self.path / ("model.joblib" if self.model == "fbcsp_svm" else "model.pt")


def jobs(model="core", condition="all", fold="all", seed="all"):
    """一项消融总带上同折的基准。多组网格共用同一份单项与基准。"""
    names = tuple(MODELS) if model == "core" else (model,)
    if condition != "all" and (model == "core" or condition not in CONDITIONS[model][1:]):
        raise ValueError("指定改动时请同时填写对应的 --model 和有效的 --condition")
    if fold != "all" and fold not in FOLDS:
        raise ValueError("本组使用 r1f1 至 r1f5")
    if seed != "all" and int(seed) not in SEEDS:
        raise ValueError("训练种子应为 113、227 或 349")
    for split in FOLDS if fold == "all" else (fold,):
        for name in names:
            variants = CONDITIONS[name] if condition == "all" else ("base", condition)
            for c in variants:
                selected = seeds(name, c)
                if seed != "all" and len(selected) > 1:
                    selected = (int(seed),)
                for s in selected:
                    yield Job(name, c, split, s)
