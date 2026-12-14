"""Design fixed before the first v2 fold. No test scores enter this module."""
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
from sklearn.model_selection import KFold

from rebuild.replay import ROOT, WORK, OUT, REPLAY, read, digest, check, save, now

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from experiments.models import ALL_MODELS, CLASSICAL, NEURAL
from experiments.study_models import SEARCH
from experiments.study_data import MOTOR_CHANNELS

STUDY = WORK / "nested"
REG = OUT / "design.json"
SEEDS = (113, 227, 349)
FOLD_SEEDS = (61031, 61033, 61051)
EPOCHS = 100
BATCH = 64
THREADS = 4
DECAY = 1e-4
SUBJECTS = [f"S{i:03d}" for i in range(1, 110)]
SPECIAL = ("csp_svm", "eegnet", "shallow", "cnn_lstm")
CHANNELS = {
    "motor15": MOTOR_CHANNELS,
    "posterior15": ["P5", "P3", "P1", "PZ", "P2", "P4", "P6",
                    "PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2"],
    "central3": ["C3", "CZ", "C4"],
}
WINDOWS = {"t0_2": (0, 2), "t1_2": (1, 2), "t1_3": (1, 3), "t1_4": (1, 4)}
CONTROL = ("pre", "early", "late")
SIZES = (10, 20, 40, 60)
DRAWS = (401, 701)
PERTURB = ("noise20", "noise10", "drop1", "drop4")
PERTURB_SEEDS = (1409, 1427, 1447)
FIXED = {
    "csp_svm": {"C": 1., "components": 4},
    "shallow": {"lr": 0.0003},
    "eegnet": {"lr": 0.001, "kernel": 40},
    "cnn_lstm": {"lr": 0.001, "readout": "mean"},
    "lstm": {"lr": 0.001, "readout": "mean"},
}
FIXED_EPOCHS = 50


def codes(items):
    return sorted(str(x) for x in items)


def partitions():
    for repeat, seed in enumerate(FOLD_SEEDS):
        people = np.array(SUBJECTS)
        outer = KFold(n_splits=5, random_state=seed, shuffle=True)
        for fold, (tr, ev) in enumerate(outer.split(people)):
            pool = people[tr]
            inner = KFold(n_splits=3, random_state=seed * 10 + fold, shuffle=True)
            splits = [{"train": codes(pool[a]), "val": codes(pool[b])} for a, b in inner.split(pool)]
            subsets = {}
            if repeat == 0:
                for draw in DRAWS:
                    order = np.random.default_rng(draw * 100 + fold).permutation(pool)
                    subsets[str(draw)] = {str(n): codes(order[:n]) for n in SIZES}
            yield {"key": f"r{repeat+1}f{fold+1}", "repeat": repeat, "fold": fold,
                   "pool": codes(pool), "outer": codes(people[ev]), "inner": splits, "subsets": subsets}


def seeds(name):
    return SEEDS if name in NEURAL or name == "random_forest" else SEEDS[:1]


def fixed_spec(name, readout=None):
    params = dict(FIXED[name])
    if readout is not None:
        params["readout"] = readout
    return {"params": params, "epochs": FIXED_EPOCHS if name in NEURAL else None}


def jobs(split, name):
    """(condition, training subjects, initialization, feature variant, fixed spec or None)."""
    pool = split["pool"]
    for seed in seeds(name):
        yield "base", pool, seed, "base", None
    if split["repeat"] != 0:
        return
    if name == "band_svm":
        for band in range(4):
            yield f"omit{band}", pool, SEEDS[0], f"omit{band}", None
    if name in SPECIAL:
        for kind in (*CHANNELS, *WINDOWS, *CONTROL):
            for seed in seeds(name):
                yield kind, pool, seed, kind, None
        # Two nested draws x two initializations. No subject outside each subset tunes it.
        for seed in seeds(name)[:2]:
            yield "size_full", pool, seed, "base", fixed_spec(name)
            for draw in DRAWS:
                for n in SIZES:
                    subset = split["subsets"][str(draw)][str(n)]
                    yield f"size{n}_d{draw}", subset, seed, "base", fixed_spec(name)
        # Shuffling is restricted to the fit labels of each subject and run.
        for seed in seeds(name)[:2]:
            yield "shuffle", pool, seed, "shuffle", fixed_spec(name)
    if name in ("lstm", "cnn_lstm"):
        for seed in seeds(name)[:2]:
            for readout in ("last", "mean"):
                # CNN-LSTM mean is already re-fitted in size_full under the exact same spec.
                if name == "cnn_lstm" and readout == "mean":
                    continue
                yield f"read_{readout}", pool, seed, "base", fixed_spec(name, readout)


def group_for(condition):
    if condition == "base":
        return "E1"
    if condition.startswith("omit"):
        return "E2"
    if condition in CHANNELS:
        return "E3"
    if condition in WINDOWS:
        return "E4"
    if condition.startswith("size"):
        return "E5"
    if condition.split("_")[0] in PERTURB:
        return "E6"
    if condition in CONTROL or condition == "shuffle":
        return "control"
    if condition.startswith("read_"):
        return "readout"
    raise KeyError(condition)


def fingerprint(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def build():
    from collections import Counter
    folds = list(partitions())
    total = Counter()
    for split in folds:
        for name in ALL_MODELS:
            total.update(group_for(j[0]) for j in jobs(split, name))
            if not split["repeat"] and name in SPECIAL:
                total["E6"] += len(PERTURB) * len(PERTURB_SEEDS) * len(seeds(name))
    ctx = read(OUT / "context_audit.json")
    check(ctx["trials"] == 4917 and len(ctx["subjects"]) == 109, "Context audit incomplete")
    code = ["rebuild/plan.py", "rebuild/contexts.py", "rebuild/engine.py", "rebuild/fit.py",
            "rebuild/replay.py", "experiments/models.py", "experiments/study_models.py",
            "experiments/study_data.py", "experiments/data.py", "experiments/run.py"]
    return json.loads(json.dumps({
        "study": "v2_repeated_nested_subject_cv", "people": 109, "epochs": EPOCHS,
        "batch_size": BATCH, "weight_decay": DECAY, "cpu_threads": THREADS,
        "scope": "retrospective on previously studied data, no new independent test",
        "models": list(ALL_MODELS), "search": SEARCH, "selection_seed": SEEDS[0],
        "refit_seeds": SEEDS, "fold_seeds": FOLD_SEEDS, "folds": folds,
        "selection": "Maximize pooled inner subject BA at a common epoch across all three validation folds. Tie: lower mean log loss for neural nets, earlier epoch, earlier candidate.",
        "refit": "Fresh fit on the complete outer training pool, no validation or outer-dependent stopping.",
        "metric": "Within-person BA averaged over initializations and partitions, then over 109 people",
        "paired_comparisons": [["shallow","eegnet"],["shallow","cnn_lstm"],["cnn_lstm","cnn"],
                               ["eegnet","csp_svm"],["ts_lr","csp_svm"]],
        "uncertainty": "20000 paired subject bootstrap samples (seed 6803), descriptive only",
        "extra_study": {"repeat": 0, "models": SPECIAL, "channel_sets": CHANNELS, "windows": WINDOWS,
                        "isolated_controls": ctx["one_second_windows_start"], "fixed_params": FIXED,
                        "fixed_epochs": FIXED_EPOCHS, "size_draws": DRAWS, "sizes": SIZES,
                        "perturbations": PERTURB, "perturbation_draws": PERTURB_SEEDS,
                        "fixed_budget_seeds": SEEDS[:2], "readout": ["last","mean"]},
        "expected_evaluations": dict(total),
        "versions": {n: version(n) for n in ("torch","mne","scikit-learn","numpy","scipy","pyriemann","joblib")},
        "sources": {name: digest(ROOT / name) for name in code},
        "baseline_audit": digest(REPLAY / "reports/data_audit.json"),
        "context_audit": digest(OUT / "context_audit.json"),
    }))


def register():
    check(not sys.flags.optimize, "Do not disable runtime assertions")
    design = build()
    if REG.exists():
        check(read(REG)["protocol"] == design, "Design or training inputs have changed")
    else:
        save(REG, {"registered_utc": now(), "protocol": design, "sha256": fingerprint(design)})
    check(read(REG)["sha256"] == fingerprint(design), "Bad registration digest")
    return read(REG)["sha256"]


if __name__ == "__main__":
    print(register(), read(REG)["protocol"]["expected_evaluations"])
