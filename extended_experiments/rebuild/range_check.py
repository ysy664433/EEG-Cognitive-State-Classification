"""Post-hoc range check for two classical estimators, isolated from the registered study."""
import argparse
from pathlib import Path
import warnings

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.study_models import classical
from rebuild.plan import THREADS, SEEDS, SEARCH, REG, STUDY, fingerprint
from rebuild.replay import ROOT, WORK, OUT, digest, read, save, now, check
from rebuild.engine import Epochs, classical_input
from rebuild.fit import completed, evidence, refit, score_job
from rebuild.analysis import paired, estimate, average_people
from rebuild.reconcile import csv_save

DEST = WORK/"grid_r2"
PRIOR = OUT/"grid_design.json"
DESIGN = OUT/"grid_design_r2.json"
SEED = SEEDS[0]
EXTENDED = {
    "ts_lr": SEARCH["ts_lr"] + [{"C":c} for c in (.001,.0001,.00001)],
    "csp_svm": SEARCH["csp_svm"] + [{"C":c,"components":n}
        for c in (.1,1.,10.,100.) for n in (4,8,12,16) if c==100. or n>8],
}


def design(register):
    parent = read(REG)
    for path,h in parent["protocol"]["sources"].items():
        check(digest(ROOT/path)==h,"Main study changed")
    check(parent["sha256"] == fingerprint(parent["protocol"]), "Main grid changed")
    folds = parent["protocol"]["folds"]
    boundary = {}
    for name in EXTENDED:
        old = [read(STUDY/f["key"]/name/"selection.json")["spec"]["params"] for f in folds]
        boundary[name] = {"chosen":old,"outer_folds":len(old)}
    plan = dict(parent=parent["sha256"],inputs=boundary,grid=EXTENDED,seed=SEED,
                source=digest(Path(__file__)),subject_splits="all 15 main folds, original 3 inner splits",
                motivation="Original ts_lr C=.01 in 15/15 folds. Original CSP 8 components in 12/15 folds.",
                rule="Pooled inner subject BA; ties retain earliest grid entry, old candidates first.",
                refit="Reuse identical base configurations only. Otherwise fit full pool with seed 113.",
                scope="Post-hoc sensitivity after viewing classical results. Does not change the main study.")
    previous = read(PRIOR)
    check(fingerprint(previous["plan"]) == previous["sha256"], "Original grid registration changed")
    check({**previous["plan"], "source":plan["source"]} == plan, "Search protocol drift")
    plan["revision_of"] = previous["sha256"]
    plan["repair"] = "Remove a duplicate refit argument. First attempt stopped before any outer refit."
    identity = fingerprint(plan)
    if register and not DESIGN.exists():
        save(DESIGN,dict(created_utc=now(),plan=plan,sha256=identity))
    reg = read(DESIGN)
    check(reg["plan"]==plan and reg["sha256"]==identity,"Different range-check design")
    return identity, folds


def fit_inner(data, name, part, path, identity):
    train = data.load(part["train"])
    val = data.load(part["val"])
    check(set(part["train"]).isdisjoint(part["val"]), "Inner overlap")
    x,z = classical_input(train),classical_input(val)
    predictions, transforms = [],{}
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter("always")
        for params in EXTENDED[name]:
            model = classical(name,params,SEED)
            key = params.get("components",0)
            if key not in transforms:
                transform = model[:-1]
                transforms[key] = transform.fit_transform(x,train["y"]),transform.transform(z)
            tx,vx = transforms[key]
            predictions.append(model[-1].fit(tx,train["y"]).predict(vx))
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/"decisions.npz",trial_ids=val["trial_ids"],labels=np.stack(predictions))
    save(path/"fit.json",dict(identity=identity,files=evidence(path,["decisions.npz"]),
                              warnings=sorted(set(str(w.message) for w in logs)),completed=now()))


def person_ba(people, y, pred, expected):
    check(sorted(set(people))==expected,"Wrong participants")
    score = []
    for person in expected:
        mask = people==person
        hit = [np.mean(pred[:,mask & (y==i)]==i,axis=1) for i in (0,1)]
        score.append((hit[0]+hit[1])*.5)
    result = np.stack(score,axis=1)
    check(np.isfinite(result).all(),"Missing class")
    return result


def labels(data,people):
    return [np.concatenate([data.person(s)[k] for s in people]) for k in ("trial_ids","subjects","y")]


def choose(data,name,fold,tag,run):
    chunks = []
    old = STUDY/fold["key"]/name
    main = read(old/"selection.json")
    for j,part in enumerate(fold["inner"]):
        path = DEST/fold["key"]/name/f"inner_{j}"
        ident = dict(grid=tag,fold=fold["key"],name=name,part=part)
        if run and not completed(path/"fit.json",ident):
            fit_inner(data,name,part,path,ident)
        check(completed(path/"fit.json",ident),"Missing candidate validation")
        ids,subjects,y = labels(data,part["val"])
        with np.load(path/"decisions.npz",allow_pickle=False) as a, \
             np.load(old/f"inner_{j}"/"validation.npz",allow_pickle=False) as b:
            np.testing.assert_array_equal(a["trial_ids"],ids)
            np.testing.assert_array_equal(b["trial_ids"],ids)
            pred = a["labels"]
            np.testing.assert_array_equal(pred[:len(SEARCH[name])],b["labels"])
        chunks.append(person_ba(subjects,y,pred,part["val"]))
    scores = np.concatenate(chunks,axis=1).mean(axis=1)
    np.testing.assert_allclose(scores[:len(SEARCH[name])],[c["ba"] for c in main["candidates"]],atol=1.e-12,rtol=0)
    choice = max(range(len(scores)),key=lambda i:round(float(scores[i]),12))
    old_choice = max(range(len(SEARCH[name])),key=lambda i:round(float(scores[i]),12))
    check(main["selected"]==old_choice and (choice == old_choice or choice>=len(SEARCH[name])),
          "Different selection for original grid")
    return dict(candidate=choice,params=EXTENDED[name][choice],old=old_choice,
                old_params=EXTENDED[name][old_choice],scores=scores.tolist(),reused=choice==old_choice)


def evaluate(data,name,fold,choice,tag,run):
    main = STUDY/fold["key"]/name/"base"/f"s{SEED}"
    test = main if choice["reused"] else DEST/fold["key"]/name/"base"/f"s{SEED}"
    spec = dict(params=choice["params"],epochs=None)
    if run and not choice["reused"]:
        job = ("base",fold["pool"],SEED,"base",spec)
        refit(data,name,fold,job,test,selected=spec,registration=tag)
        score_job(data,name,fold,job,test,spec)
    ids,people,y = labels(data,fold["outer"])
    check(set(fold["outer"]).isdisjoint(fold["pool"]), "Outer overlap")
    scores = []
    for path,params in ((main,choice["old_params"]),(test,choice["params"])):
        mark = read(REG)["sha256"] if path==main else tag
        identity = dict(name=name,design=mark,split=fold["key"],subjects=fold["pool"],seed=SEED,
                        condition="base",variant="base",spec=dict(params=params,epochs=None))
        check(completed(path/"fit.json",identity), "Missing or changed refit")
        evaluation = dict(name=name,split=fold["key"],subjects=fold["outer"],seed=SEED,condition="base",
                          group="E1",fit=digest(path/"fit.json"))
        check(completed(path/"evaluation.json",evaluation),"Changed grid predictions")
        with np.load(path/"predictions.npz",allow_pickle=False) as a:
            np.testing.assert_array_equal(a["trial_ids"],ids)
            np.testing.assert_array_equal(a["truth"],y)
            np.testing.assert_array_equal(a["subjects"],people)
            np.testing.assert_array_equal(a["pred"],a["score"]>0 if name=="ts_lr" else a["score"]>=0)
            scores.append(person_ba(people,y,a["pred"][None],fold["outer"])[0])
        np.testing.assert_allclose(scores[-1].mean(),read(path/"evaluation.json")["ba"],atol=1e-12,rtol=0)
    return [dict(model=name,split=fold["key"],subject=s,old_ba=float(a),new_ba=float(b))
            for s,a,b in zip(fold["outer"],*scores,strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","fit","verify"))
    opts = p.parse_args()
    tag,folds = design(opts.action=="register")
    if opts.action=="register":
        print("Post-hoc grid fixed:",tag)
        return
    mne.set_log_level("WARNING")
    data = Epochs()
    run = opts.action=="fit"
    result,rows = {},[]
    with threadpool_limits(THREADS):
        for name in EXTENDED:
            selected,people = {},[]
            for fold in folds:
                key = fold["key"]
                print(now(),name,key,flush=True)
                selection = choose(data,name,fold,tag,run)
                path = DEST/key/name/"selection.json"
                if run and not path.exists():
                    save(path,selection)
                check(read(path)==selection,"Changed expanded selection")
                selected[key] = selection
                people.extend(evaluate(data,name,fold,selection,tag,run))
            a,b = [average_people(people,k,count=3) for k in ("old_ba","new_ba")]
            result[name] = dict(original=estimate(a),expanded=estimate(b),paired=paired(b,a),
                                new_refits=sum(not s["reused"] for s in selected.values()),by_fold=selected)
            rows.extend(people)
            print(name,result[name]["new_refits"],"changed choices; delta",result[name]["paired"],flush=True)
    record = {"sha256":tag,"scope":"Post-hoc. Main results unchanged.","models":result,
              "warnings":[read(p)["warnings"] for p in sorted(DEST.rglob("fit.json")) if read(p).get("warnings")]}
    if run:
        save(OUT/"grid_check.json",record)
        csv_save(OUT/"grid_people.csv",rows)
    else:
        check(record==read(OUT/"grid_check.json"),"Grid report changed")
        print("Verified original and expanded candidates and every outer trial")


if __name__ == "__main__":
    main()
