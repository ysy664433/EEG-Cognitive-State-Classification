"""Repeated, fully refitted subject validation with separately registered controls."""
import argparse

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from rebuild.plan import (STUDY, REG, CLASSICAL, NEURAL, SPECIAL, SEARCH, SEEDS, THREADS,
                          EPOCHS, PERTURB, PERTURB_SEEDS, jobs, register, group_for, fingerprint)
from rebuild.replay import save, read, digest, now, check
from rebuild.engine import (Epochs, POWER, train_neural, inner_classical, train_full,
                            predict, shuffled, perturb, classification_summary)


def evidence(folder, names):
    return {name: digest(folder / name) for name in names}


def completed(marker, identity):
    if not marker.is_file():
        return False
    previous = read(marker)
    check(previous["identity"] == identity, f"Unmatched inputs for {marker.name}")
    check(evidence(marker.parent, previous["files"]) == previous["files"], "Artifact hash mismatch")
    return True


def inner_part(data, name, part, path, registration):
    is_net = name in NEURAL
    inner = dict(name=name, subjects=part, design=registration, seed=SEEDS[0])
    train = val = None
    for i in range(len(SEARCH[name]) if is_net else 1):
        target = path / f"candidate_{i}" if is_net else path
        marker = target / "fit.json"
        ident = dict(inner, candidate=i if is_net else "all")
        if completed(marker, ident):
            continue
        if train is None:
            train, val = (data.load(part[k], power=name in POWER) for k in ("train", "val"))
        if is_net:
            result = train_neural(name, SEARCH[name][i], SEEDS[0], train, EPOCHS, target, val)
            files = ["validation.npz", "history.json"]
        else:
            result = inner_classical(name, train, val, target)
            files = ["validation.npz"]
        save(marker, dict(result, identity=ident, files=evidence(target, files),
                          val_n=len(val["y"]), completed=now()))


def select(name, split, root):
    # Pool by people, not by unequal fold sizes. Binary log loss only breaks neural ties.
    person_weights = [len(item["val"]) for item in split["inner"]]
    options = []
    for i, params in enumerate(SEARCH[name]):
        folder = [root / f"inner_{k}" for k in range(len(person_weights))]
        if name in NEURAL:
            folder = [d / f"candidate_{i}" for d in folder]
            trajectories = [read(d / "history.json") for d in folder]
            check(all(len(h) == EPOCHS for h in trajectories), "Incomplete learning curve")
            trial_counts = [read(d / "fit.json")["val_n"] for d in folder]
            pooled = np.average([[x["val_ba"] for x in h] for h in trajectories], axis=0, weights=person_weights)
            losses = np.average([[x["val_loss"] for x in h] for h in trajectories], axis=0, weights=trial_counts)
            best = min(range(EPOCHS), key=lambda k: (-round(pooled[k], 12), losses[k], k))
            score, loss, epoch = float(pooled[best]), float(losses[best]), best + 1
        else:
            scores = [read(d / "fit.json")["candidates"][i]["ba"] for d in folder]
            score = float(np.average(scores, weights=person_weights))
            loss, epoch = None, None
        options.append(dict(index=i, params=params, epochs=epoch, ba=score, loss=loss))
    choice = min(options, key=lambda x: (-round(x["ba"], 12), x["loss"] or 0, x["epochs"] or 0, x["index"]))
    result = {"candidates": options, "selected": choice["index"],
              "spec": {"params": choice["params"], "epochs": choice["epochs"]}}
    path = root / "selection.json"
    if path.exists():
        check(read(path) == result, "Inner selection drift")
    else:
        save(path, result)
    return result["spec"]


def job_spec(name, variant, selected, fixed):
    result = fixed or selected
    if name == "csp_svm" and variant == "central3":
        result = {**result, "params": {**result["params"], "components": 2}}
    return result


def refit(data, name, split, job, path, selected, registration):
    condition, persons, seed, variant, fixed = job
    check(set(persons) <= set(split["pool"]) and set(persons).isdisjoint(split["outer"]), "Refit overlap")
    spec = job_spec(name, variant, selected, fixed)
    ident = dict(name=name, design=registration, split=split["key"], subjects=persons,
                 seed=seed, condition=condition, variant=variant, spec=spec)
    marker = path / "fit.json"
    if not completed(marker, ident):
        train = data.load(persons, variant, power=name in POWER)
        if condition == "shuffle":
            train = shuffled(train, seed)
        files = ["weights.pt", "scaler.npz", "history.json"] if name in NEURAL else ["pipeline.joblib"]
        stats = train_full(name, spec, seed, train, path)
        save(marker, dict(stats, identity=ident, files=evidence(path, files), n_train=len(train["y"]),
                          shape=list(train["X"].shape[1:]), channels=train["channels"],
                          labels_sha256=fingerprint(train["y"].tolist()), completed=now()))
    return spec


def score_job(data, name, split, job, path, spec, alteration=None):
    condition, _, seed, variant, _ = job
    if alteration is None:
        output = path
    else:
        kind, draw = alteration
        condition = f"{kind}_p{draw}"
        output = path / condition
    marker = output / "evaluation.json"
    ident = dict(name=name, split=split["key"], subjects=split["outer"], seed=seed,
                 condition=condition, group=group_for(condition), fit=digest(path / "fit.json"))
    if completed(marker, ident):
        return
    test = data.load(split["outer"], "base" if variant == "shuffle" else variant, power=name in POWER)
    if alteration is not None:
        test = perturb(test, kind, draw, split["fold"])
    scores, pred = predict(name, spec, path, test)
    check(np.isfinite(scores).all() and pred.shape == test["y"].shape, "Invalid model output")
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / "predictions.npz", trial_ids=test["trial_ids"], score=scores, pred=pred,
                        subjects=test["subjects"], truth=test["y"], runs=test["runs"])
    result = classification_summary(test["y"], test["subjects"], pred)
    save(marker, dict(result, identity=ident, n_eval=len(pred), files=evidence(output, ["predictions.npz"]),
                      completed=now()))
    print(now(), "scored", name, split["key"], condition, seed, f"BA={result['ba']:.5f}", flush=True)


def fit_fold(data, name, split, phase, registration):
    model_root = STUDY / split["key"] / name
    print(now(), "start", phase, split["key"], name, flush=True)
    if phase == "main":
        for index, part in enumerate(split["inner"]):
            inner_part(data, name, part, model_root / f"inner_{index}", registration)
    check((model_root / "selection.json").exists() or phase == "main", "Run main before controls")
    selected = select(name, split, model_root)
    for job in jobs(split, name):
        condition, _, seed, _, _ = job
        if (condition == "base") != (phase in ("main", "perturb")):
            continue
        folder = model_root / condition / f"s{seed}"
        if phase == "perturb":
            check((folder / "evaluation.json").exists(), "No baseline for perturbation")
            for kind in PERTURB:
                for draw in PERTURB_SEEDS:
                    score_job(data, name, split, job, folder, selected, (kind, draw))
            continue
        print(now(), "fit", split["key"], name, condition, seed, flush=True)
        spec = refit(data, name, split, job, folder, selected, registration)
        score_job(data, name, split, job, folder, spec)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "gpu"))
    parser.add_argument("--phase", choices=("main", "extra", "perturb", "all"), default="all")
    args = parser.parse_args()
    registration = register()
    folds = read(REG)["protocol"]["folds"]
    names = CLASSICAL if args.device == "cpu" else NEURAL
    phases = ("main", "extra", "perturb") if args.phase == "all" else (args.phase,)
    mne.set_log_level("WARNING")
    data = Epochs()
    state = STUDY / f"{args.device}_progress.json"
    with threadpool_limits(THREADS):
        for phase in phases:
            for split in folds:
                if phase != "main" and split["repeat"]:
                    continue
                for name in names:
                    if phase == "perturb" and name not in SPECIAL:
                        continue
                    step = dict(design=registration, model=name, split=split["key"], phase=phase)
                    save(state, dict(step, state="running", updated=now()))
                    try:
                        fit_fold(data, name, split, phase, registration)
                    except Exception:
                        save(state, dict(step, state="failed", updated=now()))
                        raise
            save(STUDY / f"{args.device}_{phase}.json", dict(completed=now(), design=registration))
    save(state, dict(state="completed", phases=list(phases), design=registration, updated=now()))


if __name__ == "__main__":
    run()
