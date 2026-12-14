"""Post-hoc checks of sampling-rate composition and recording run, without any model selection."""
from collections import defaultdict

import numpy as np

from rebuild.analysis import load_csv, paired
from rebuild.audit import confusion, stats
from rebuild.plan import ALL_MODELS, SUBJECTS, REG, STUDY, seeds
from rebuild.replay import REPLAY, OUT, read, save, check, digest
from rebuild.reconcile import csv_save

RUNS = (4,8,12)


def recordings():
    reg = read(REG)
    audit = REPLAY/"reports/data_audit.json"
    check(digest(audit)==reg["protocol"]["baseline_audit"], "Unexpected baseline audit")
    rates = {}
    for person in read(audit)["subjects"]:
        values = {int(row["original_fs"]) for row in person["records"]}
        check(len(values)==1 and values <= {128,160}, "Inconsistent sampling rates")
        rates[person["subject"]] = values.pop()
    check(sorted(rates)==SUBJECTS and list(rates.values()).count(160)==106,"Unexpected cohort")
    return rates


def by_run(name,folds,expected):
    rows = defaultdict(list)
    person_scores = defaultdict(list)
    for fold in folds:
        for seed in seeds(name):
            path = STUDY/fold["key"]/name/"base"/f"s{seed}"
            meta = read(path/"evaluation.json")
            check(digest(path/"predictions.npz")==meta["files"]["predictions.npz"],"Modified scores")
            with np.load(path/"predictions.npz",allow_pickle=False) as a:
                subjects,runs,y,pred = (a[k] for k in ("subjects","runs","truth","pred"))
            for person in fold["outer"]:
                idx = subjects==person
                person_scores[person].append(stats(confusion(y[idx],pred[idx]))["ba"])
                for run in RUNS:
                    take = idx & (runs == run)
                    cm = confusion(y[take],pred[take])
                    check(cm.sum(axis=1).min()>0,"Both classes needed for run BA")
                    rows[person,run].append(stats(cm)["ba"])
    n = 3*len(seeds(name))
    check(set(person_scores)==set(SUBJECTS) and all(len(v)==n for v in rows.values())
          and len(rows)==109*3,"Missing per-run observations")
    observed = np.array([np.mean(person_scores[p]) for p in SUBJECTS])
    np.testing.assert_allclose(observed,expected,atol=1e-12,rtol=0)
    return {k:np.array([np.mean(rows[p,k]) for p in SUBJECTS]) for k in RUNS}


def main():
    reg = read(REG)
    check(read(OUT/"verification.json")["design"] == reg["sha256"],"Incorrect evaluation")
    rates = recordings()
    native = np.array([rates[p]==160 for p in SUBJECTS])
    scores = load_csv(OUT/"subject_scores.csv")
    details,summary = [],[]
    for name in ALL_MODELS:
        people = {r["subject"]:float(r["ba"]) for r in scores if r["model"]==name}
        means = np.array([people[p] for p in SUBJECTS])
        runs = by_run(name,reg["protocol"]["folds"],means)
        diff = paired(runs[12],runs[4])
        summary.append(dict(model=name,all_ba=float(means.mean()),native_160_ba=float(means[native].mean()),
                            native_minus_all_pp=float(100*(means[native].mean()-means.mean())),
                            **{f"R{k:02d}":float(v.mean()) for k,v in runs.items()},
                            last_minus_first_pp=100*diff["mean"],low_pp=100*diff["low"],high_pp=100*diff["high"]))
        for j,person in enumerate(SUBJECTS):
            details.append(dict(model=name,subject=person,native_hz=rates[person],ba=means[j],
                                **{f"R{k:02d}":v[j] for k,v in runs.items()}))
    csv_save(OUT/"sensitivity.csv",summary)
    csv_save(OUT/"subject_runs.csv",details)
    save(OUT/"sensitivity.json",dict(design=reg["sha256"],native_160=106,native_128=3,
         analysis="Exploratory subset summaries only; training pools unchanged. No causal inference.",
         rows=summary))
    print("Checked",len(details),"person-model records across three runs")


if __name__=="__main__":
    main()
