"""从每人每次的混淆矩阵复算图中的 BA 与配对区间。不需要脑电、PyTorch 或模型文件。"""
import json

import numpy as np
import pandas as pd

from experiments.ablations.protocol import rows, selections
from .protocol import CONDITIONS, DATA, EXTRA, FOLDS, GRIDS, MODELS, jobs

ID = ["model", "condition", "split", "seed", "subject"]
CELLS = ["tn", "fp", "fn", "tp"]


def equal(actual, expected, name):
    if not np.allclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f"{name} 与逐人数据不符")


def verified_counts(path=DATA / "counts.csv", plan=None):
    """固定试次总数、每折人员及各模型的种子清单，防止少一次训练后仍能取均值。"""
    frame = pd.read_csv(path)
    if frame.duplicated(ID).any() or list(frame) != ID + CELLS:
        raise ValueError("逐人计数重复或列名有误")
    trials = {(r["split"], r["subject"]): int(r["trials"]) for r in rows("main/roles.csv")
              if r["split"] in FOLDS and r["outer"] == "test"}
    if len(trials) != 109 or len({s for _, s in trials}) != 109 or sum(trials.values()) != 4917:
        raise ValueError("主实验的第一轮测试名单不完整")
    expected = {(j.model, j.condition, j.split, j.seed, s): n
                for j in (jobs() if plan is None else plan) for (f, s), n in trials.items() if f == j.split}
    cells = frame[CELLS].to_numpy()
    if cells.dtype.kind not in "iu" or (cells < 0).any():
        raise ValueError("混淆矩阵必须为非负整数")
    counts = frame.set_index(ID)[CELLS].sum(axis=1).to_dict()
    if counts != expected:
        raise ValueError("试次数、测试人员、训练种子或划分不匹配")
    left = frame.tn + frame.fp
    right = frame.tp + frame.fn
    if min(left.min(), right.min()) == 0 or left.groupby(frame.subject).nunique().max() != 1:
        raise ValueError("逐人左右手标签数量发生变化")
    frame["left"], frame["right"] = frame.tn / left, frame.tp / right
    frame["ba"] = (frame.left + frame.right) / 2
    return frame


def overview(frame):
    """以人为单位配对。子集运行只汇总本次选定的折和种子。"""
    scores = frame.groupby(["model", "condition", "subject"]).ba.mean().reset_index()
    base = scores[scores.condition == "base"].drop(columns="condition").rename(columns={"ba": "base_ba"})
    pairs = scores.merge(base, on=["model", "subject"], how="left", validate="many_to_one")
    if pairs.base_ba.isna().any():
        raise ValueError("缺少同一人的完整模型成绩")
    pairs["delta"] = pairs.ba - pairs.base_ba
    return pairs.groupby(["model", "condition"], as_index=False).agg(
        people=("subject", "size"), base_ba=("base_ba", "mean"), ba=("ba", "mean"), delta=("delta", "mean"))


def check_weights():
    table = pd.read_csv(DATA / "weights.csv", keep_default_na=False)
    index = table.set_index("file").to_dict("index")
    choices = selections()
    expected = {job.file.as_posix(): job for job in jobs()}
    if set(index) != set(expected) or len(index) != len(table):
        raise ValueError("权重清单与运行计划不一致")
    for file, job in expected.items():
        r = index[file]
        params, epochs = choices[job.split, MODELS[job.model]]
        if (json.loads(r["settings"]) != params or int(r["epochs"] or 0) != (epochs or 0)
                or (r["model"], r["condition"], r["split"], r["seed"]) !=
                (job.model, job.condition, job.split, job.seed)
                or r["source"] != ("original" if job.condition == "base" else "refit")):
            raise ValueError(f"{file} 与选参记录或模型条件不同")


def check(counts=None):
    check_weights()
    frame = verified_counts()
    if counts:
        current = verified_counts(counts)
        if not current.set_index(ID)[CELLS].sort_index().equals(frame.set_index(ID)[CELLS].sort_index()):
            raise ValueError("当前预测与原记录的逐人混淆矩阵不同，请分开分析")
    # 必须先在同一人内平均训练种子，不能将 9,374 行当成独立受试者。
    people = frame.groupby(["model", "condition", "subject"])[["ba", "left", "right"]].mean()
    scores = people.ba.unstack(["model", "condition"])
    draw = np.random.default_rng(6803).integers(109, size=(20_000, 109))

    def paired(r, diff, field="delta"):
        equal(getattr(r, field), diff.mean(), field)
        lo, hi = np.quantile(diff.to_numpy()[draw].mean(axis=1), [.025, .975])
        equal([r.low, r.high], [lo, hi], "配对区间")

    summary = pd.read_csv(DATA / "summary.csv").set_index(["model", "condition"])
    keys = {(m, c) for m, names in CONDITIONS.items() for c in names}
    if not summary.index.is_unique or set(summary.index) != keys:
        raise ValueError("消融条件有重复或遗漏")
    main = pd.read_csv(DATA.parent / "main/models.csv").set_index("model")
    for m in MODELS:
        equal(scores[m, "base"].mean(), main.loc[MODELS[m], "r1"], "主实验第一轮 BA")
    for (m, c), r in summary.iterrows():
        before, after = scores[m, "base"], scores[m, c]
        d = after - before
        phase = "base" if c == "base" else "followup" if c in EXTRA[m] else "initial"
        if r.stage != phase:
            raise ValueError(f"{m} {c} 的实验阶段有误")
        equal(r.base_ba, before.mean(), "基准")
        equal([r.ba, r.left, r.right], people.loc[(m, c)].mean().to_numpy(), "BA 与左右手召回率")
        equal([r.declined, r.tied, r.improved],
              [(d < -1e-12).sum(), (d.abs() <= 1e-12).sum(), (d > 1e-12).sum()], "分差方向")
        paired(r, d)
    for column, name in [("split", "by_fold"), ("seed", "by_seed")]:
        s = frame.groupby(["model", "condition", column, "subject"]).ba.mean()
        v = s.groupby(level=[0, 1, 2]).mean()
        file = pd.read_csv(DATA / f"{name}.csv").set_index(["model", "condition", column])
        if not v.index.equals(file.sort_index().index):
            raise ValueError(f"{name} 的分组有误")
        equal(file.sort_index().ba, v, name)
    grid = pd.read_csv(DATA / "interactions.csv")
    expected = {(m, *p) for m, cases in GRIDS.items() for p in cases}
    for r in grid.itertuples():
        tag = (r.model, r.factor_a, r.factor_b, r.joint)
        if tag not in expected:
            raise ValueError(f"未知或重复的网格 {tag}")
        expected.remove(tag)
        full, a, b, both = (scores[r.model, c] for c in ("base", *tag[1:]))
        equal([r.base, r.a, r.b, r.both], [s.mean() for s in (full, a, b, both)], "网格四格")
        paired(r, (both - b) - (a - full), "interaction")
    if expected:
        raise ValueError("缺少联合对照")
    for name in ("spatial_controls", "shallow_followup", "eegnet_followup"):
        for r in pd.read_csv(DATA / f"{name}.csv").itertuples():
            a, b = scores[r.model, r.condition], scores[r.model, r.reference]
            equal([r.ba, r.base_ba], [a.mean(), b.mean()], name)
            paired(r, a - b)
    print(f"核对通过：{len(summary)-len(MODELS)} 项消融，{len(grid)} 组网格，"
          f"{len(scores)} 名受试者，{len(frame)} 行逐人计数。")
