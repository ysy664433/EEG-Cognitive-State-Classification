"""Method checks independent of the outer scores; never report these as EEG results."""
import tempfile
from pathlib import Path
import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from rebuild.replay import save, OUT, check, read
from rebuild.plan import (partitions, SUBJECTS, FOLD_SEEDS, SEEDS, SEARCH, CLASSICAL,
                          NEURAL, jobs, build)
from rebuild.engine import (Epochs, POWER, train_neural, ba_weights, inner_classical, classical_input,
                            classical, classify, perturb, shuffled, predict)
from rebuild.fit import refit, score_job
from rebuild.contexts import isolated


def main():
    mne.set_log_level("WARNING")
    design = build()
    for r in range(len(FOLD_SEEDS)):
        folds = [s for s in partitions() if s["repeat"] == r]
        check(sorted(p for f in folds for p in f["outer"]) == SUBJECTS, "Outer coverage")
        for fold in folds:
            check(sorted(fold["pool"] + fold["outer"]) == SUBJECTS, "Outer disjointness")
            check(sorted(s for p in fold["inner"] for s in p["val"]) == fold["pool"], "Inner coverage")
            for part in fold["inner"]:
                check(sorted(part["train"] + part["val"]) == fold["pool"], "Inner overlap")
            for name in CLASSICAL + NEURAL:
                ids = [(j[0], j[2]) for j in jobs(fold, name)]
                check(len(ids) == len(set(ids)), "Duplicate fit")
    rng = np.random.default_rng(413)
    for rate in (128, 160):
        source = rng.normal(size=(3, 5 * rate))
        pre = isolated(source, rate, 2., -1.25)
        source[:, 2*rate:] += rng.normal(size=(3, 3*rate)) * 1000
        check(np.array_equal(pre, isolated(source, rate, 2., -1.25)), "Pre-cue data leak")
    people = np.array(["A"]*7 + ["B"]*4)
    labels = np.array([0,0,0,1,1,1,1,0,0,0,1])
    pred = rng.integers(2, size=len(people))
    ref = np.mean([balanced_accuracy_score(labels[people == p], pred[people == p]) for p in ("A","B")])
    np.testing.assert_allclose(np.dot(pred == labels, ba_weights(labels, people)), ref, rtol=1e-12)
    test_split = {"key":"smoke", "pool":SUBJECTS[1:5], "outer":SUBJECTS[5:7]}
    data = Epochs()
    with tempfile.TemporaryDirectory() as work, threadpool_limits(4):
        p = Path(work)
        train = data.load(test_split["pool"])
        noise = perturb(train, "noise10", 1409, 0)
        square = lambda x: np.mean(x**2, axis=2)
        np.testing.assert_allclose(10*np.log10(square(train["X"])/square(noise["X"]-train["X"])),10, atol=2e-5)
        missing = perturb(train, "drop4", 1409, 0)
        check(np.all(np.sum(square(missing["X"]) == 0, axis=1) == 4), "Channel corruption")
        alt = shuffled(train, SEEDS[0])
        for person in test_split["pool"]:
            for r in (4, 8, 12):
                idx = (train["subjects"] == person) & (train["runs"] == r)
                check(alt["y"][idx].sum() == train["y"][idx].sum(), "Shuffle imbalance")
        for name in CLASSICAL:
            a = data.load(test_split["pool"], power=name in POWER)
            b = data.load(test_split["outer"], power=name in POWER)
            inner_classical(name, a, b, p / name)
            # Verify transform sharing against independent complete sklearn pipelines.
            with np.load(p / name / "validation.npz") as outputs:
                for i, params in enumerate(SEARCH[name]):
                    model = classical(name, params, SEEDS[0]).fit(classical_input(a), a["y"])
                    score, pred = classify(model, classical_input(b))
                    np.testing.assert_allclose(score, outputs["scores"][i], atol=1e-7, rtol=1e-6)
                    np.testing.assert_array_equal(pred, outputs["labels"][i])
            print("PASS inner pipeline parity", name, flush=True)
        for name in NEURAL + ("csp_svm",):
            variant = {"eegnet":"pre", "shallow":"central3", "cnn_lstm":"t1_4"}.get(name, "base")
            params = SEARCH[name][0]
            spec = {"params":params,"epochs":2 if name in NEURAL else None}
            if name in NEURAL:
                train_neural(name, params, 113, data.load(test_split["pool"],variant), 2,
                             p / name / "inner", data.load(test_split["outer"], variant))
            job = ("base", test_split["pool"], 113, variant, spec)
            folder = p / name / "full"
            refit(data, name, test_split, job, folder, spec, "software-only")
            score_job(data, name, test_split, job, folder, spec)
            try:
                predict(name, spec, folder, data.load(test_split["pool"][:1], variant))
            except ValueError as error:
                check("overlap" in str(error), str(error))
            else:
                raise AssertionError("Training subjects allowed as outer data")
            if name in NEURAL:
                with np.load(folder / "predictions.npz") as a, np.load(p / name / "inner/validation.npz") as b:
                    np.testing.assert_allclose(a["score"], b["scores"][-1], atol=1e-6)
                check(all("val_loss" not in r for r in read(folder / "history.json")), "Validation in full fit")
            print("PASS refit reload and subject guard", name, flush=True)
    save(OUT / "software_checks.json", {
        "state":"passed", "scope":"short software checks only, no scores used in model selection",
        "checks":["15 outer and 45 inner partitions", "unique jobs", "BA parity on unequal trial counts",
                  "pre-cue unaffected by changing post-cue data at 128 and 160 Hz", "10 dB and four channels",
                  "per-run label shuffle", "all registered classical candidates vs complete pipelines",
                  "train-only refit, reloaded neural predictions, subject boundaries"],
        "expected_evaluations": design["expected_evaluations"]})
    print("All software checks passed", flush=True)


if __name__ == "__main__":
    main()
