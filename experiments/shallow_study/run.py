"""Paired ShallowFBCSPNet interventions on the original outer test subjects."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from models import api
from models.core_shallow.model import ablate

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "retrain"], default="fixed")
    args = parser.parse_args()
    folds = api.folds()
    if len(folds) != 15:
        raise ValueError("Expected 15 outer folds")
    path = OUT / args.mode / "all-all"
    records = []
    for key, split in folds.items():
        test = api.load_subjects(split["outer"])
        train = api.load_subjects(split["pool"]) if args.mode == "retrain" else None
        for seed in api.SEEDS:
            print(f"{args.mode} {key} s{seed}", flush=True)
            records.extend(evaluate(key, split, seed, test, train))
    scores = pd.DataFrame(records)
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
