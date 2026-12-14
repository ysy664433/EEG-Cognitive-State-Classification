"""Rebuild the labels, split membership, selection scores and metrics from stored evidence."""
import argparse
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from rebuild.replay import OUT, ROOT, REPLAY, WORK, read, save, check, digest
from rebuild.plan import (REG, STUDY, ALL_MODELS, CLASSICAL, NEURAL, SPECIAL, SEARCH, SUBJECTS, SEEDS,
                          CHANNELS, WINDOWS, CONTROL, PERTURB, PERTURB_SEEDS, EPOCHS,
                          fingerprint, jobs, group_for)
from rebuild.reconcile import csv_save


def assert_close(a, b, msg="metric"):
    if not np.allclose(a, b, atol=2e-10, rtol=1e-10):
        raise AssertionError(f"Mismatch in {msg}")


def confusion(y, pred):
    return np.bincount(2 * y + pred, minlength=4).reshape(2, 2)


def stats(matrix):
    true_n = matrix.sum(axis=1)
    pred_n = matrix.sum(axis=0)
    hits = matrix.diagonal()
    recalls = hits / true_n
    return {"ba": float(recalls.mean()), "acc": float(hits.sum() / matrix.sum()),
            "precision": float((hits / np.maximum(1, pred_n)).mean()), "recall": float(recalls.mean()),
            "f1": float((2 * hits / (true_n + pred_n)).mean()),
            "left": float(recalls[0]), "right": float(recalls[1])}


def subject_ba(truth, predictions):
    """One column per subject and one row per checkpoint/parameter setting."""
    y, people = truth["y"], truth["subjects"]
    values = []
    for s in np.unique(people):
        left = (people == s) & (y == 0)
        right = (people == s) & (y == 1)
        check(left.any() and right.any(), s)
        values.append(((predictions[:, left] == 0).mean(axis=1) +
                       (predictions[:, right] == 1).mean(axis=1)) * .5)
    return np.stack(values, axis=1)


def verified_record(filename, identity, files):
    item = read(filename)
    check(identity == item["identity"], f"Identity mismatch: {filename.relative_to(STUDY)}")
    check(set(files) == set(item["files"]), f"Missing evidence: {filename.name}")
    for file in files:
        check(digest(filename.parent / file) == item["files"][file], file)
    return item


def sums(x):
    return (x.shape[0] * x.shape[2], np.sum(x, axis=(0,2), dtype=np.float64),
            np.einsum("nct,nct->c", x, x, dtype=np.float64))


class Evidence:
    def __init__(self):
        reg = read(REG)
        self.protocol = reg["protocol"]
        self.mark = fingerprint(self.protocol)
        check(reg["sha256"] == self.mark, "Changed study design")
        for filename, sha in self.protocol["sources"].items():
            check(digest(ROOT / filename) == sha, f"Changed source {filename}")
        self.truth, self.sums = {}, {}
        self.warn = []
        audit_path = REPLAY / "reports/data_audit.json"
        check(digest(audit_path) == self.protocol["baseline_audit"], "Changed input audit")
        check(digest(OUT / "context_audit.json") == self.protocol["context_audit"], "Changed control audit")
        baseline = read(audit_path)
        self.channels = baseline["channels"]
        context = read(OUT / "context_audit.json")
        context_hash = {r["subject"]: r["sha256"] for r in context["subjects"]}
        self.conditions = Counter()
        self.inner_values, self.epochs_checked = 0, 0
        self.path_hashes, self.fit_rows, self.eval_rows, self.person_rows = {}, [], [], []
        for person in SUBJECTS:
            path = REPLAY / f"data/processed/local_v1/{person}.npz"
            extra = WORK / f"contexts/{person}.npz"
            check(digest(path) == baseline["cache_hashes"][path.name] and digest(extra) == context_hash[person],
                  f"Source checksum failed: {person}")
            with np.load(path, allow_pickle=False) as d, np.load(extra, allow_pickle=False) as extra_data:
                self.truth[person] = {k:d[k] for k in ("subjects", "trial_ids", "y", "runs")}
                check(np.array_equal(d["trial_ids"], extra_data["trial_ids"]), person)
                continuous = extra_data["continuous"]
                check(np.array_equal(continuous[:, :, :480], d["X"]), person)
                self.sums[person] = {"base": sums(d["X"])}
                for variant, (a,b) in WINDOWS.items():
                    self.sums[person][variant] = sums(continuous[:, :, 160*a:160*b])
                for variant in CONTROL:
                    self.sums[person][variant] = sums(extra_data[variant])
        check(len(set(self.labels(SUBJECTS)["trial_ids"])) == 4917, "Trial count")
        for repeat in range(3):
            parts = [s for s in self.protocol["folds"] if s["repeat"] == repeat]
            check(len(parts) == 5 and sorted(p for f in parts for p in f["outer"]) == SUBJECTS, "Outer subjects")
            for s in parts:
                check(sorted(s["pool"] + s["outer"]) == SUBJECTS, s["key"])
                check(sorted(p for i in s["inner"] for p in i["val"]) == s["pool"], s["key"])
                check(all(sorted(i["train"] + i["val"]) == s["pool"] for i in s["inner"]), s["key"])
                for draw in s["subsets"].values():
                    prev = set()
                    for n in (10,20,40,60):
                        sample = set(draw[str(n)])
                        check(len(sample) == n and prev < sample < set(s["pool"]), s["key"])
                        prev = sample

    def labels(self, people):
        return {k:np.concatenate([self.truth[s][k] for s in people]) for k in ("subjects","runs","y","trial_ids")}

    def verify_scaler(self, people, variant, path, channels):
        key = variant if variant in WINDOWS or variant in CONTROL else "base"
        counts, raw, squared = zip(*(self.sums[s][key] for s in people))
        idx = [self.channels.index(ch) for ch in channels]
        mean = np.sum(raw, axis=0)[idx] / sum(counts)
        std = np.sqrt(np.maximum(0, np.sum(squared, axis=0)[idx] / sum(counts) - mean**2))
        with np.load(path / "scaler.npz", allow_pickle=False) as scale:
            check(scale["channels"].tolist() == channels, "Channel order")
            np.testing.assert_allclose(scale["mean"].ravel(), mean, atol=3e-7, rtol=2e-6)
            np.testing.assert_allclose(scale["std"].ravel(), np.maximum(1e-6, std), atol=3e-7, rtol=2e-6)

    def inner(self, name, split, folder):
        is_net = name in NEURAL
        records = []
        for index, params in enumerate(SEARCH[name]):
            per_person, losses = [], []
            for j, part in enumerate(split["inner"]):
                valid = self.labels(part["val"])
                base = folder / f"inner_{j}"
                identity = {"name":name, "subjects":part, "seed":SEEDS[0], "design":self.mark,
                            "candidate":index if is_net else "all"}
                if is_net:
                    base = base / f"candidate_{index}"
                files = ["validation.npz", "history.json"] if is_net else ["validation.npz"]
                fit = verified_record(base / "fit.json", identity, files)
                self.path_hashes[(base/"fit.json").relative_to(STUDY).as_posix()] = digest(base/"fit.json")
                check(fit["val_n"] == len(valid["y"]), "Wrong validation count")
                if fit.get("warnings") and (index == 0 or is_net):
                    self.warn.append([base.relative_to(STUDY).as_posix(),fit["warnings"]])
                with np.load(base / "validation.npz", allow_pickle=False) as v:
                    np.testing.assert_array_equal(v["trial_ids"], valid["trial_ids"])
                    score = v["scores"]
                    check(np.isfinite(score).all(), "Invalid validation scores")
                    if is_net:
                        check(score.shape == (EPOCHS, len(valid["y"])), "Checkpoint coverage")
                        pred = (score >= .5).astype(np.int64)
                        p = np.clip(score.astype(float), 1e-7, 1-1e-7)
                        loss = -np.log(np.where(valid["y"] == 1, p, 1-p))
                        losses.append(loss)
                        history = read(base/"history.json")
                        check([r["epoch"] for r in history] == list(range(1,EPOCHS+1)), "Inner epoch count")
                        check(np.isfinite([r["train_loss"] for r in history]).all(), "Invalid inner loss")
                        assert_close(loss.mean(axis=1), [r["val_loss"] for r in history], "val_loss")
                        assert_close((pred == valid["y"]).mean(axis=1), [r["val_accuracy"] for r in history])
                    else:
                        pred = v["labels"][index:index+1]
                        check(score.shape == (len(SEARCH[name]), len(valid["y"])), name)
                ba = subject_ba(valid, pred)
                self.inner_values += pred.size
                per_person.append(ba)
                if is_net:
                    assert_close(ba.mean(axis=1), [x["val_ba"] for x in history], "inner BA")
                else:
                    assert_close(ba.mean(), fit["candidates"][index]["ba"], "classical inner BA")
            ba = np.concatenate(per_person,axis=1).mean(axis=1)
            if is_net:
                loss = np.concatenate(losses,axis=1).mean(axis=1)
                k = int(np.lexsort((np.arange(len(ba)), loss, -np.round(ba,12)))[0])
                records.append((float(ba[k]), float(loss[k]), k+1, index))
            else:
                records.append((float(ba[0]), 0, 0, index))
        selected = read(folder / "selection.json")
        self.path_hashes[(folder/"selection.json").relative_to(STUDY).as_posix()] = digest(folder/"selection.json")
        for rec, meta in zip(records, selected["candidates"], strict=True):
            assert_close(rec[0], meta["ba"])
            if is_net:
                assert_close(rec[1], meta["loss"], "Tie-break loss")
            check(SEARCH[name][rec[3]] == meta["params"], "Wrong candidate parameters")
            check(rec[2] == (meta["epochs"] or 0) and rec[3] == meta["index"], "Candidate mismatch")
        choice = sorted(records, key=lambda r: (-round(r[0], 12), *r[1:]))[0]
        spec = {"params": SEARCH[name][choice[3]], "epochs": choice[2] or None}
        check(choice[3] == selected["selected"] and selected["spec"] == spec, f"Selection mismatch {name}")
        return spec

    def verify_fit(self, name, split, job, path, selected):
        cond, subjects, seed, variant, fixed = job
        spec = fixed or selected
        if name == "csp_svm" and variant == "central3":
            spec = {"params": {"C": spec["params"]["C"], "components":2}, "epochs":None}
        identity = {"name":name, "design":self.mark, "split":split["key"], "subjects":subjects,
                    "seed":seed, "condition":cond, "variant":variant, "spec":spec}
        check(set(subjects) <= set(split["pool"]) and set(subjects).isdisjoint(split["outer"]), "Outer leak")
        files = ["pipeline.joblib"] if name in CLASSICAL else ["weights.pt", "history.json", "scaler.npz"]
        fit = verified_record(path / "fit.json", identity, files)
        train = self.labels(subjects)
        labels = train["y"].copy()
        if variant == "shuffle":
            rng = np.random.default_rng(7393 + seed)
            for person in sorted(set(train["subjects"])):
                for run in (4, 8, 12):
                    ii = np.flatnonzero((train["subjects"] == person) & (train["runs"] == run))
                    counts = labels[ii].sum()
                    labels[ii] = labels[rng.permutation(ii)]
                    check(counts == labels[ii].sum(), "Class balance")
            check(not np.array_equal(labels, train["y"]), "No shuffling")
        check(fit["labels_sha256"] == fingerprint(labels.tolist()) and len(labels) == fit["n_train"], "Fit labels")
        channels = CHANNELS.get(variant, self.channels)
        check(channels == fit["channels"], "Channel metadata")
        samples = 160 if variant in CONTROL else 480
        if variant in WINDOWS:
            a,b = WINDOWS[variant]
            samples = (b - a) * 160
        required_shape = [len(channels),samples]
        if name in ("band_svm", "random_forest", "knn"):
            required_shape = [192 if cond.startswith("omit") else 256]
        check(fit["shape"] == required_shape, "Bad refit shape")
        if name in NEURAL:
            self.verify_scaler(subjects, variant, path, channels)
            history = read(path/"history.json")
            check([h["epoch"] for h in history] == list(range(1, spec["epochs"]+1)), "Refit epoch count")
            check(all(set(r) == {"epoch","train_loss","train_accuracy"} for r in history), "Validation in refit")
            check(np.isfinite([r["train_loss"] for r in history]).all(), "Bad loss")
            self.epochs_checked += len(history)
        if fit.get("warnings"):
            self.warn.append([path.relative_to(STUDY).as_posix(),fit["warnings"]])
        self.fit_rows.append({"split":split["key"], "model":name, "condition":cond, "seed":seed,
                              "people":len(subjects), "trials":len(labels), "epochs":fit["epochs"],
                              "seconds":fit["seconds"], "parameters":fit["parameters"],
                              "model_bytes":sum((path/f).stat().st_size for f in files if f != "history.json")})
        self.path_hashes[(path / "fit.json").relative_to(STUDY).as_posix()] = digest(path / "fit.json")

    def verify_eval(self, split, name, seed, cond, path, fit_path):
        truth = self.labels(split["outer"])
        identity = {"name":name, "split":split["key"], "subjects":split["outer"], "seed":seed,
                    "condition":cond, "group":group_for(cond), "fit":digest(fit_path / "fit.json")}
        result = verified_record(path / "evaluation.json", identity, ["predictions.npz"])
        with np.load(path / "predictions.npz", allow_pickle=False) as archive:
            for col in ("trial_ids","subjects","runs","truth"):
                np.testing.assert_array_equal(archive[col], truth["y" if col == "truth" else col])
            pred, score = archive["pred"], archive["score"]
        y = truth["y"]
        check(result["n_eval"] == len(y) and pred.shape == score.shape == y.shape, "Outer sample count")
        check(np.isfinite(score).all() and set(np.unique(pred)) <= {0,1}, "Invalid output")
        if name in NEURAL:
            np.testing.assert_array_equal(pred, score >= .5)
        elif name == "ts_lr":
            # LogisticRegression supplies signed decision values, not predict_proba.
            np.testing.assert_array_equal(pred, score > 0)
        elif name in ("band_svm", "csp_svm"):
            np.testing.assert_array_equal(pred, score >= 0)
        else:
            check(np.all((score >= 0) & (score <= 1)), "Probability range")
            far = np.abs(score - .5) > 1e-12
            np.testing.assert_array_equal(pred[far], score[far] > .5)
        cm = confusion(y, pred)
        self.conditions[group_for(cond)] += 1
        value = stats(cm)
        tag = {"split":split["key"], "model":name, "condition":cond, "seed":seed, "group":group_for(cond)}
        bas = []
        for person in split["outer"]:
            mask = truth["subjects"] == person
            info = stats(confusion(y[mask], pred[mask]))
            bas.append(info["ba"])
            self.person_rows.append(dict(tag, subject=person, trials=int(mask.sum()), **info))
        assert_close(np.mean(bas), result["ba"], "held-out BA")
        assert_close(value["acc"], result["accuracy"], "held-out accuracy")
        self.eval_rows.append(dict(tag, n=len(y), people=len(bas), subject_ba=float(np.mean(bas)), **value,
                                   auc=float(roc_auc_score(y,score)), ap=float(average_precision_score(y,score)),
                                   tn=int(cm[0,0]), fp=int(cm[0,1]), fn=int(cm[1,0]), tp=int(cm[1,1])))
        self.path_hashes[(path/"evaluation.json").relative_to(STUDY).as_posix()] = digest(path / "evaluation.json")

    def verify_method(self, split, name, main_only):
        folder = STUDY / split["key"] / name
        selected = self.inner(name, split, folder)
        for job in jobs(split, name):
            cond, _, seed, _, _ = job
            if main_only and cond != "base":
                continue
            path = folder / cond / f"s{seed}"
            self.verify_fit(name, split, job, path, selected)
            self.verify_eval(split, name, seed, cond, path, path)
            if not main_only and not split["repeat"] and name in SPECIAL and cond == "base":
                for kind in PERTURB:
                    for draw in PERTURB_SEEDS:
                        alt = f"{kind}_p{draw}"
                        self.verify_eval(split, name, seed, alt, path/alt, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-fold")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    a = Evidence()
    subset = args.check_fold or args.models or args.main_only
    for split in a.protocol["folds"]:
        if args.check_fold and split["key"] != args.check_fold:
            continue
        for name in (args.models or ALL_MODELS):
            a.verify_method(split, name, args.main_only)
        print("Verified", split["key"], sum(a.conditions.values()), "evaluations", flush=True)
    check(len(a.eval_rows)>0, "No matched evaluations")
    if subset:
        print("Partial check only", dict(a.conditions), "warnings", len(a.warn))
        return
    expected = a.protocol["expected_evaluations"]
    check(a.conditions == Counter(expected), f"Coverage {a.conditions}")
    check(len(a.eval_rows) == len(list(STUDY.rglob("evaluation.json"))), "Unexpected evaluations")
    target = WORK / "audit"
    csv_save(target / "subject_scores.csv", a.person_rows)
    csv_save(target / "refits.csv", a.fit_rows)
    csv_save(target / "evaluations.csv", a.eval_rows)
    save(target / "evidence.json", a.path_hashes)
    save(OUT / "verification.json", {
        "state":"passed", "design":a.mark, "groups":dict(a.conditions),
        "evaluations":len(a.eval_rows), "refits":len(a.fit_rows),
        "refit_epochs":a.epochs_checked, "inner_trial_scores":a.inner_values,
        "inner_neural_epochs":sum(EPOCHS for p in a.path_hashes
                                  if "candidate_" in p and p.endswith("/fit.json")),
        "inner_candidate_fits":sum(len(f["inner"])*sum(len(grid) for grid in SEARCH.values())
                                   for f in a.protocol["folds"]),
        "outer_trial_predictions":sum(row["n"] for row in a.eval_rows),
        "subject_records":len(a.person_rows), "warnings":a.warn,
        "audit_files":{n:digest(target/n) for n in ("subject_scores.csv","refits.csv","evaluations.csv","evidence.json")},
        "checks":["109 subjects per repeat, no overlap, every outer ID and label",
                  "selected candidates and epochs recomputed from all inner predictions",
                  "class-preserving shuffles and nested subject-count subsets",
                  "prediction, history, model and input hashes", "neural scalers from fitting subjects only",
                  "hard decisions, macro metrics, subject-mean balanced accuracy"]})
    print("Complete audit passed", len(a.eval_rows), len(a.fit_rows), flush=True)


if __name__ == "__main__":
    main()
