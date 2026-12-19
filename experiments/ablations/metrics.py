"""先在同一人内平均训练种子，再配对比较条件，最后让每个人等权。"""
import csv
from collections import defaultdict

import numpy as np

from .protocol import MODELS, comparisons


def recalls(y, pred):
    """返回左、右手召回率。两者取平均即这名受试者的 BA。"""
    counts = np.bincount(y, minlength=2)
    if len(counts) != 2 or counts.min() == 0:
        raise ValueError("每名测试者都应包含左右手两种标签")
    return np.bincount(y[y == pred], minlength=2) / counts


def paired_scores(before, after, folds):
    """输入为人员顺序相同的两张 n × 2 召回率表。区间对受试者重采样。"""
    base = before.mean(axis=1)
    current = after.mean(axis=1)
    delta = current - base
    draw = np.random.default_rng(6803).integers(len(delta), size=(20000, len(delta)))
    low, high = np.quantile(delta[draw].mean(axis=1), [0.025, 0.975])
    by_fold = []
    for key in sorted(set(folds)):
        idx = folds == key
        by_fold.append(dict(split=key, people=int(idx.sum()), base_ba=base[idx].mean(),
                            ba=current[idx].mean(), difference=delta[idx].mean()))
    left, right = before.mean(axis=0)
    new_left, new_right = after.mean(axis=0)
    overview = dict(base_ba=base.mean(), ba=current.mean(), mean=delta.mean(), low=low, high=high,
                    improved=int((delta > 1e-12).sum()), tied=int((abs(delta) <= 1e-12).sum()),
                    declined=int((delta < -1e-12).sum()),
                    left_base=left, left_new=new_left, left_delta=new_left - left,
                    right_base=right, right_new=new_right, right_delta=new_right - right,
                    folds_down=sum(r["difference"] < 0 for r in by_fold))
    return overview, by_fold


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(scores, studies, folder):
    """按 (模型、条件、受试者) 汇总。保留每个条件的成绩，便于查到具体的人。"""
    records = []
    per_person = defaultdict(dict)
    for (model, condition, split, person), seeds in sorted(scores.items()):
        left, right = np.mean(list(seeds.values()), axis=0)
        key = (person, split, tuple(sorted(seeds)))
        per_person[model, condition][key] = (left, right)
        records.append(dict(
            model=MODELS[model], condition=condition, split=split, subject=person,
            seeds=len(seeds), left=left, right=right, ba=(left + right) / 2))
    write_csv(folder / "subjects.csv", records)

    overview, by_fold = [], []
    for model in MODELS:
        if (model, "base") not in per_person:
            continue
        # 所有条件都按受试者编号排列，两个条件必须来自同一折、同一人和同样的种子。
        expected = sorted(per_person[model, "base"])

        def matrix(condition):
            values = per_person[model, condition]
            if sorted(values) != expected:
                raise ValueError(f"{model} {condition} 的受试者、折号或训练种子不匹配")
            return np.array([values[key] for key in expected])

        folds = np.array([split for _, split, _ in expected])
        for test, baseline, condition in comparisons(studies, model):
            summary, parts = paired_scores(matrix(baseline), matrix(condition), folds)
            tag = dict(test=test, model=MODELS[model])
            overview.append(dict(**tag, baseline=baseline, condition=condition, **summary))
            by_fold.extend(dict(**tag, **part) for part in parts)
    # 与报告的表格顺序相同，同一项对照的三个模型放在一起。
    order = list(dict.fromkeys(row["test"] for row in overview))
    for table in (overview, by_fold):
        table.sort(key=lambda row: order.index(row["test"]))
    write_csv(folder / "overview.csv", overview)
    write_csv(folder / "by_fold.csv", by_fold)
    return overview
