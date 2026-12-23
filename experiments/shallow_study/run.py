"""Paired ShallowFBCSPNet interventions on the original outer test subjects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from models import api
from models.core_shallow.model import STUDY, ablate

OUT = Path(__file__).resolve().parent / "outputs"


def signal(data, meta):
    channels = list(data["channels"])
    order = [channels.index(name) for name in meta["channels"]]
    return api.inputs("shallow", data)[:, order, :]


def evaluate(key, split, seed, test, train):
    meta, original = api._load("shallow", api.folder("shallow", key, seed))
    for role in ("pool", "outer"):
        if sorted(meta[role]) != sorted(split[role]):
            raise ValueError(f"{key} s{seed}: checkpoint and {role} split differ")
    if set(meta["pool"]) & set(meta["outer"]) or set(test["subjects"]) != set(meta["outer"]):
        raise ValueError(f"{key}: invalid subject groups")
    x = signal(test, meta)
    variants = ["A0", "A1", "A2", "A3"]
    if train is not None:
        variants.append("A4")
        if list(meta["pool"]) != split["pool"] or set(train["subjects"]) != set(meta["pool"]):
            raise ValueError(f"{key}: training pool or ordering differs")
        tx = signal(train, meta)
    for variant in variants:
        params = dict(meta["params"])
        state = original
        if train is not None and variant != "A0":
            print(f"Training {key} s{seed} {variant}", flush=True)
            params["ablation"] = variant
            state = api.fit_net("shallow", params, seed, tx, train["y"], meta["epochs"])
        net = api.neural("shallow", *state["shape"], params)
        net.load_state_dict(state["weights"], strict=True)
        if train is None:
            ablate(net, variant)
        inputs = api.tensor(x, state["mean"].numpy(), state["std"].numpy())
        score = api.infer(net.to(api.DEVICE), inputs)
        if not np.isfinite(score).all():
            raise ValueError(f"Non-finite score: {key} s{seed} {variant}")
        for subject in meta["outer"]:
            mask = test["subjects"] == subject
            y = test["y"][mask]
            if len(np.unique(y)) != 2:
                raise ValueError(f"{subject}: missing class")
            ba = balanced_accuracy_score(y, score[mask] >= .5)
            yield dict(split=key, seed=seed, subject=subject, variant=variant, ba=ba)


def first_repeat(folds):
    """只为重训模式复用已完成的第一轮。固定权重干预没有经过这一步训练。"""
    from experiments.internal_ablations.check import check_weights, verified_counts
    from experiments.internal_ablations.protocol import FOLDS, SEEDS
    from experiments.ablations.protocol import rows

    roles = rows("main/roles.csv")
    if tuple(api.SEEDS) != SEEDS or set(folds) != {r["split"] for r in roles}:
        raise ValueError("当前划分或训练种子与已保存的实验不同")
    for key, split in folds.items():
        for field, role in (("pool", "pool"), ("outer", "test")):
            expected = sorted(r["subject"] for r in roles if r["split"] == key and r["outer"] == role)
            if expected != sorted(split[field]):
                raise ValueError(f"{key} 的 {role} 人员与原实验不符")
    check_weights()
    data = verified_counts()
    alias = {condition: code for code, condition in STUDY.items()}
    subset = data[(data.model == "shallow") & data.condition.isin(alias)].copy()
    subset["variant"] = subset.condition.map(alias)
    if set(subset.split) != set(FOLDS) or len(subset) != 109 * len(SEEDS) * len(STUDY):
        raise ValueError("Shallow 第一轮重训记录不完整")
    return subset[["split", "seed", "subject", "variant", "ba"]].to_dict("records")


def check_remaining(folds, completed):
    """开始补训前核对所有输入，防止三轮间混用不同预处理、入选参数或权重。"""
    from data.split import INPUT_DIR
    from experiments.ablations.protocol import MODELS, selections
    from experiments.internal_ablations.run import dataset

    choices = selections(folds)
    for key, split in folds.items():
        if key in completed:
            continue
        for seed in api.SEEDS:
            meta, _ = api._load("shallow", api.folder("shallow", key, seed))
            if ((meta["params"], meta["epochs"]) != choices[key, MODELS["shallow"]]
                    or any(meta[g] != split[g] for g in ("pool", "outer"))):
                raise ValueError(f"{key} s{seed} 的划分或入选配置与主实验不一致")
    dataset(INPUT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "retrain"], default="fixed")
    parser.add_argument("--reuse-first", action="store_true",
                        help="重训时沿用第一轮 A0 至 A4 的逐人成绩，只重新拟合第二、三轮")
    args = parser.parse_args()
    if args.reuse_first and args.mode != "retrain":
        parser.error("--reuse-first 只适用于 --mode retrain，固定权重的分数不能替代重训分数")
    folds = api.folds()
    if len(folds) != 15:
        raise ValueError("Expected 15 outer folds")
    path = OUT / args.mode / "all-all"
    records = first_repeat(folds) if args.reuse_first else []
    completed = {r["split"] for r in records}
    if args.reuse_first:
        check_remaining(folds, completed)
    for key, split in folds.items():
        if key in completed:
            print(f"Using saved first-repeat refits for {key}", flush=True)
            continue
        test = api.load_subjects(split["outer"])
        train = api.load_subjects(split["pool"]) if args.mode == "retrain" else None
        for seed in api.SEEDS:
            print(f"{args.mode} {key} s{seed}", flush=True)
            records.extend(evaluate(key, split, seed, test, train))
    scores = pd.DataFrame(records)
    if args.reuse_first:
        scores["source"] = np.where(scores.split.isin(completed), "saved_r1", "current_run")
    paired = scores.pivot(index=["subject", "split", "seed"], columns="variant", values="ba")
    if paired.isna().any().any():
        raise ValueError("Incomplete paired scores")
    counts = paired.groupby(level=["subject", "seed"]).size()
    if len(counts) != 109 * len(api.SEEDS) or not counts.eq(3).all():
        raise ValueError("Expected 109 subjects and three repeats per seed")
    people = paired.groupby(level="subject").mean()
    delta = people.sub(people.A0, axis=0) * 100
    summary = pd.DataFrame({"ba_percent": people.mean() * 100, "delta_pp": delta.mean(),
                            "subjects": len(people), "checkpoints": len(folds) * len(api.SEEDS)})
    path.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path / "scores.csv", index=False)
    people.to_csv(path / "subjects.csv")
    summary.to_csv(path / "summary.csv")
    print(summary.round(3), path, sep="\n")


if __name__ == "__main__":
    main()
