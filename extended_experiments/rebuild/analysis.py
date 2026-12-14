"""Subject-first aggregation for the registered repeated study and its matched contrasts."""
from collections import defaultdict
from functools import lru_cache
import csv
import json
import re

import numpy as np

from rebuild.replay import read, save, digest, check, OUT, WORK
from rebuild.plan import (STUDY, REG, SUBJECTS, ALL_MODELS, SPECIAL, DRAWS,
                          SIZES, PERTURB, SEARCH, seeds)
from rebuild.reconcile import csv_save

AUDIT = WORK / "audit"
PERSON_METRICS = ("ba", "acc", "precision", "recall", "f1", "left", "right")
METHODS = {"band_svm":"频带 SVM", "random_forest":"随机森林", "knn":"KNN", "csp_svm":"CSP-SVM",
           "ts_lr":"切空间 LR", "cnn":"CNN", "eegnet":"EEGNet", "shallow":"Shallow",
           "lstm":"LSTM", "cnn_lstm":"CNN-LSTM"}
DESCRIPTIONS = {
    "base":"64 通道 · 0–3 秒", "motor15":"运动区 15 通道", "posterior15":"后部 15 通道",
    "central3":"中央 3 通道", "t0_2":"0–2 秒", "t1_2":"1–2 秒", "t1_3":"1–3 秒",
    "t1_4":"1–4 秒", "pre":"提示前 −1.25 至 −0.25 秒", "early":"0–1 秒（独立截取）",
    "late":"1–2 秒（独立截取）", "size_full":"全部 87 或 88 人", "shuffle":"训练标签打乱",
    "noise20":"20 dB 噪声", "noise10":"10 dB 噪声", "drop1":"置零 1 通道",
    "drop4":"置零 4 通道", "read_last":"末时刻读出", "read_mean":"时间均值读出",
    **{f"size{n}":f"训练 {n} 人" for n in SIZES},
    **{f"omit{i}":f"去除 {band} Hz" for i,band in enumerate(("4–8","8–13","13–30","30–40"))},
}


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=1)
def resamples():
    return np.random.default_rng(6803).integers(0, len(SUBJECTS), (20000, len(SUBJECTS)))


def estimate(values):
    values = np.asarray(values, dtype=float)
    check(values.shape == (109,) and np.isfinite(values).all(), "Need 109 subject estimates")
    lo, hi = np.quantile(values[resamples()].mean(axis=1), [.025, .975])
    return {"mean":float(values.mean()), "low":float(lo), "high":float(hi)}


def paired(a,b):
    delta = np.asarray(a) - np.asarray(b)
    return {**estimate(delta), "positive":int((delta > 1e-12).sum()),
            "tie":int((np.abs(delta) <= 1e-12).sum()), "negative":int((delta < -1e-12).sum())}


def average_people(rows, col="ba", count=None):
    groups = defaultdict(list)
    for r in rows:
        groups[r["subject"]].append(float(r[col]))
    check(sorted(groups) == SUBJECTS, "Incomplete subject coverage")
    sizes = set(len(rows) for rows in groups.values())
    check(len(sizes) == 1 and (count is None or sizes == {count}), f"Missing repeat or seed: {sizes}")
    return np.asarray([np.mean(groups[person]) for person in SUBJECTS])


def selections(name, folds):
    choices, epochs, records = [], [], []
    for split in folds:
        d = STUDY / split["key"] / name
        selection = read(d / "selection.json")
        chosen = selection["selected"]
        spec = selection["spec"]
        choices.append(chosen)
        if spec["epochs"] is not None:
            epochs.append(spec["epochs"])
        for item in selection["candidates"]:
            records.append({"split":split["key"], "model":name, "candidate":item["index"],
                            "parameters":json.dumps(item["params"], sort_keys=True),
                            "chosen":int(chosen == item["index"]), "epoch":item["epochs"],
                            "inner_ba":item["ba"], "loss_tiebreak":item["loss"]})
    return {"counts":[choices.count(j) for j in range(len(SEARCH[name]))],
            "median_epoch":float(np.median(epochs)) if epochs else None,
            "at_cap":sum(x == 100 for x in epochs)}, records


def learning_gaps(names,folds):
    """Training accuracy is online with dropout. Treat the difference as a diagnostic only."""
    details,summary = [],{}
    for name in names:
        rows = []
        for fold in folds:
            path = STUDY/fold["key"]/name
            selected = read(path/"selection.json")
            chosen = selected["selected"]
            epoch = selected["spec"]["epochs"]
            if epoch is None:
                continue
            histories = [read(path/f"inner_{i}"/f"candidate_{chosen}"/"history.json") for i in range(3)]
            row = dict(model=name,split=fold["key"],candidate=chosen,epoch=epoch)
            for key in ("train_accuracy","val_accuracy","train_loss","val_loss","val_ba"):
                row[key] = float(np.mean([h[epoch-1][key] for h in histories]))
                row["last_"+key] = float(np.mean([h[-1][key] for h in histories]))
            row["gap"] = row["train_accuracy"]-row["val_accuracy"]
            row["last_gap"] = row["last_train_accuracy"]-row["last_val_accuracy"]
            rows.append(row)
        if rows:
            check(len(rows)==15, "Incomplete learning diagnostics")
            summary[name] = {k:float(np.median([r[k] for r in rows])) for k in
                             ("train_accuracy","val_accuracy","gap","last_gap","last_val_accuracy")}
            details.extend(rows)
    return summary, details


def model_summary(people, evaluations, fits, folds):
    models, main_subjects, reps, details, selection_rows = {}, {}, [], [], []
    for name in ALL_MODELS:
        subset = [r for r in people if r["model"] == name and r["condition"] == "base"]
        runs = [r for r in evaluations if r["model"] == name and r["condition"] == "base"]
        model_fits = [r for r in fits if r["model"] == name and r["condition"] == "base"]
        metrics = {k:average_people(subset,k,3*len(seeds(name))) for k in PERSON_METRICS}
        ba = main_subjects[name] = metrics["ba"]
        choices, sel = selections(name, folds)
        selection_rows += sel
        repeat_means, seed_ranges = [], []
        for repeat in range(1,4):
            group = [r for r in subset if r["split"].startswith(f"r{repeat}f")]
            means = []
            for seed in seeds(name):
                part = [r for r in group if int(r["seed"]) == seed]
                score = float(average_people(part, count=1).mean())
                means.append(score)
                reps.append(dict(model=name, repeat=repeat, seed=seed, subject_ba=score))
            repeat_means.append(float(np.mean(means)))
            seed_ranges.append(float(np.ptp(means)) if len(means)>1 else None)
        check(abs(ba.mean()-np.mean(repeat_means))<1e-12, "Incorrect repeat weighting")
        aux = {k:float(np.average([float(r[k]) for r in runs],weights=[int(r["people"]) for r in runs]))
               for k in ("auc","ap")}
        models[name] = {**estimate(ba), **{k:float(v.mean()) for k,v in metrics.items() if k != "ba"},
                        **aux, "repeat_means":repeat_means, "n_eval":len(runs), "n_seeds":len(seeds(name)),
                        "p10":float(np.quantile(ba,.1)), "median":float(np.median(ba)),
                        "p90":float(np.quantile(ba,.9)), "at_or_below_chance":int((ba <= .5).sum()),
                        "train_seconds_median":float(np.median([float(f["seconds"]) for f in model_fits])),
                        "repeat_range":float(np.ptp(repeat_means)),
                        "mean_seed_range":float(np.mean(seed_ranges)) if len(seeds(name))>1 else None,
                        "selection":choices}
        for i,person in enumerate(SUBJECTS):
            details.append(dict(model=name, subject=person, **{k:float(v[i]) for k,v in metrics.items()}))
    return models, main_subjects, reps, details, selection_rows


def canonical(condition):
    return re.sub(r"_[dp]\d+$", "", condition)


def effects(people):
    grouped = defaultdict(list)
    for r in people:
        if r["split"].startswith("r1f"):
            grouped[(r["model"],canonical(r["condition"]))].append(r)
    metrics = {k:average_people(v) for k,v in grouped.items()}
    estimates = []
    for (name, cond), ba in sorted(metrics.items()):
        estimates.append(dict(model=name, condition=cond, **estimate(ba),
                              observations_per_person=len(grouped[name,cond]) // len(SUBJECTS)))
    pairs = []
    def add(group, name, a, b):
        pairs.append(dict(group=group,model=name,condition=a,reference=b,
                          condition_ba=float(metrics[name,a].mean()), reference_ba=float(metrics[name,b].mean()),
                          **paired(metrics[name,a],metrics[name,b])))
    for band in range(4):
        add("E2","band_svm",f"omit{band}","base")
    for name in SPECIAL:
        for c in ("motor15","posterior15","central3"):
            add("E3",name,c,"base")
        add("E3",name,"posterior15","motor15")
        add("E4",name,"t1_4","base")
        add("E4",name,"t1_3","t0_2")
        add("E4",name,"t0_2","base")
        add("E4",name,"t1_4","t1_3")
        add("E4",name,"t1_3","t1_2")
        add("E4",name,"t1_4","t1_2")
        for n in SIZES:
            add("E5",name,f"size{n}","size_full")
        add("E5",name,"size40","size60")
        for c in PERTURB:
            add("E6",name,c,"base")
        add("control",name,"early","pre")
        add("control",name,"late","early")
        add("control",name,"shuffle","size_full")
    add("readout","lstm","read_mean","read_last")
    add("readout","cnn_lstm","size_full","read_last")
    # Crossed draws and initializations are kept separate. Only paired changes are summarized above.
    by_draw = []
    for name in SPECIAL:
        for size in SIZES:
            for draw in DRAWS:
                for seed in seeds(name)[:2]:
                    x = [r for r in grouped[name,f"size{size}"] if int(r["seed"]) == seed
                         and r["condition"] == f"size{size}_d{draw}"]
                    by_draw.append(dict(model=name,n=size,draw=draw,seed=seed,
                                        subject_ba=float(average_people(x,count=1).mean())))
    return estimates, pairs, by_draw


def main():
    verification = read(OUT/"verification.json")
    reg = read(REG)
    check(verification["state"] == "passed" and verification["design"] == reg["sha256"], "Audit required")
    for file, expected in verification["audit_files"].items():
        check(digest(AUDIT/file) == expected, "Changed audited inputs")
    people = load_csv(AUDIT/"subject_scores.csv")
    evaluations = load_csv(AUDIT/"evaluations.csv")
    fits = load_csv(AUDIT/"refits.csv")
    design = reg["protocol"]
    models, ba, reps, details, choices = model_summary(people, evaluations, fits, design["folds"])
    learning,learning_rows = learning_gaps(ALL_MODELS,design["folds"])
    comparisons = [dict(first=a, second=b, **paired(ba[a],ba[b])) for a,b in design["paired_comparisons"]]
    estimates, contrasts, samples = effects(people)
    ranked = sorted(models, key=lambda name:-models[name]["mean"])
    result = {"design":reg["sha256"], "n_people":109, "models":models, "ranked_by_mean":ranked,
              "comparisons":comparisons, "conditions":estimates, "contrasts":contrasts, "learning":learning,
              "metric":"Mean over subjects of BA, first averaged within each subject across runs",
              "auc_ap":"Trial-based within each fitted outer model, weighted by its evaluation subject count",
              "interpretation":"Retrospective, paired intervals conditional on shared training data"}
    save(OUT/"results.json", result)
    csv_save(OUT/"model_comparison.csv", [dict(model=n, **{k:v for k,v in models[n].items()
                                                     if k not in ("selection","repeat_means")}) for n in ranked])
    csv_save(OUT/"outer_metrics.csv", evaluations)
    csv_save(OUT/"training_curves.csv", learning_rows)
    csv_save(OUT/"refits.csv", fits)
    for name, table in (("selections",choices),("paired_models",comparisons),("repeats",reps),
                        ("subject_scores",details),("conditions",estimates),("paired_conditions",contrasts),
                        ("size_draws",samples)):
        csv_save(OUT/f"{name}.csv",table)
    print("Subject BA", {k:round(models[k]["mean"],5) for k in ranked})
    print(len(contrasts), "paired condition contrasts")


if __name__ == "__main__":
    main()
