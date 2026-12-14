"""Quantify rerun agreement with the original local study at trial level."""
from collections import defaultdict
import csv
import json
import numpy as np

from rebuild.replay import ROOT, REPLAY, OUT, read, save, check, digest, STAGES, ORIGINAL


def predictions(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {row["trial_id"]: row for row in rows}
    check(len(by_id) == len(rows) > 0, f"Trial ID collision: {path.name}")
    subjects = np.asarray([r["subject"] for _, r in sorted(by_id.items())])
    labels = np.asarray([int(r["y_true"]) for _, r in sorted(by_id.items())])
    pred = np.asarray([int(r["y_pred"]) for _, r in sorted(by_id.items())])
    scores = np.asarray([float(r["right_fist_score"]) for _, r in sorted(by_id.items())])
    check(np.isfinite(scores).all() and set(np.unique(pred)) <= {0, 1}, "Invalid predictions")
    bas = {}
    for s in np.unique(subjects):
        hit = [float(np.mean(pred[(subjects == s) & (labels == i)] == i)) for i in (0,1)]
        bas[str(s)] = float(np.mean(hit))
    return sorted(by_id), subjects, labels, pred, scores, bas


def compare(before, after, meta_file):
    a, b = predictions(before), predictions(after)
    for i in range(3):
        np.testing.assert_array_equal(a[i], b[i])
    first, second = (read(p.with_name(meta_file)) for p in (before, after))
    check(all(first.get(k) == second.get(k) for k in ("model","group","seed","fold","condition")), "Wrong pairing")
    ba_old, ba_new = [float(np.mean(list(p[-1].values()))) for p in (a, b)]
    for value, meta in ((ba_old, first), (ba_new, second)):
        check(abs(value - meta["subject_mean_balanced_accuracy"]) < 1e-12, "BA mismatch")
    result = {"path": before.relative_to(ROOT/"runs").as_posix(),
              "group": first.get("group","pilot"), "model": first["model"], "seed": first["seed"],
              "trials": len(a[0]), "hard_label_changes": int(np.sum(a[3] != b[3])),
              "scores_changed": int(np.sum(a[4] != b[4])),
              "max_score_change": float(np.max(np.abs(a[4] - b[4]))),
              "v1_ba": ba_old, "replay_ba": ba_new, "ba_change_pp": 100*(ba_new-ba_old)}
    return result, a[-1], b[-1]


def summarize(d):
    return {name: float(np.mean([np.mean(v) for v in people.values()])) for name, people in d.items()}


def csv_save(path, table):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=table[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(table)


def main():
    root, new = ROOT / "runs", REPLAY / "runs"
    status = read(REPLAY / "progress.json")
    check(status["state"] == "completed" and status["finished"] == list(STAGES), "Replay not finished")
    verification = read(REPLAY / "reports/final_verification.json")
    check(verification["state"] == "passed" and verification["prediction_rows_checked"] == 262410,
          "Replay did not pass independent evaluation checks")
    check(read(REPLAY/"reports/data_audit.json") == read(ROOT/"reports/data_audit.json"), "Audit drift")
    check(read(REPLAY/"reports/window_audit.json") == read(ROOT/"reports/window_audit.json"), "Window drift")
    sets = [
        ("pilot_seed42/*/validation_predictions.csv", "metrics.json", 10),
        ("study_v1/**/outer_predictions.csv", "metrics.json", 290),
        ("final_v1/*/seed_*/test_predictions.csv", "test_metrics.json", 34),
    ]
    comparisons = []
    pooled = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for pattern, meta, count in sets:
        files = sorted(p.relative_to(root) for p in root.glob(pattern))
        check(len(files) == count and files == sorted(p.relative_to(new) for p in new.glob(pattern)), pattern)
        for path in files:
            delta, old_ba, fresh_ba = compare(root/path, new/path, meta)
            comparisons.append(delta)
            if delta["group"] in ("pilot","E1","FINAL"):
                for stage, per_person in (("v1", old_ba), ("replay", fresh_ba)):
                    for person, ba in per_person.items():
                        pooled[stage+"_"+delta["group"]][delta["model"]][person].append(ba)
    overall = {k: summarize(v) for k,v in pooled.items()}
    selection = sorted(p.relative_to(root) for p in (root/"study_v1").rglob("selection.json"))
    check(len(selection) == 410 and all((new/p).is_file() for p in selection), "Inner model fits missing")
    epochs_changed = []
    for p in selection:
        old, fresh = read(root/p), read(new/p)
        if old["identity"] != fresh["identity"] or old.get("best_epoch") != fresh.get("best_epoch"):
            epochs_changed.append(p.as_posix())
    chosen = sorted(p.relative_to(root) for p in (root/"study_v1").rglob("selected.json"))
    changed = [p.as_posix() for p in chosen if read(root/p)["candidate"] != read(new/p)["candidate"]]
    frozen = [read(p/"final_v1/freeze.json") for p in (root, new)]
    # Keep the original configuration, chronological evidence and new observations distinguishable.
    fingerprint_files = {k: digest(REPLAY / k) for k in [
        "inputs.json","reports/data_audit.json","reports/window_audit.json","runs/study_v1/registration.json",
        "runs/study_v1/ablations_registration.json","runs/final_v1/freeze.json","runs/final_v1/all_training_complete.json",
        "runs/final_v1/test_opened.json", "reports/final_verification.json"]}
    per_group = {}
    for group in sorted({c["group"] for c in comparisons}):
        rows = [c for c in comparisons if c["group"] == group]
        per_group[group] = {
            "files": len(rows), "rows": sum(c["trials"] for c in rows),
            "labels_changed": sum(c["hard_label_changes"] for c in rows),
            "scores_changed": sum(c["scores_changed"] for c in rows),
            "max_abs_score_delta": max(c["max_score_change"] for c in rows),
            "max_abs_ba_delta_pp": max(abs(c["ba_change_pp"]) for c in rows)}
    all_records = sum(c["trials"] for c in comparisons)
    check(all_records == 269610, "Unexpected prediction count including pilot")
    report = {"baseline": ORIGINAL, "scope": "Repetition of the historical split, not a new blind test",
              "started_utc": status["started_utc"], "finished_utc": status["updated_utc"],
              "raw_match": True, "recomputed_files": len(comparisons), "trials_checked": all_records,
              "label_changes": sum(c["hard_label_changes"] for c in comparisons),
              "max_abs_score_delta": max(c["max_score_change"] for c in comparisons),
              "inner_fits": len(selection), "identity_or_best_epoch_changes": epochs_changed,
              "candidate_choices": len(chosen), "changed_candidate_paths": changed,
              "same_final_model_specs": frozen[0]["models"] == frozen[1]["models"],
              "same_declared_primary": frozen[0]["primary_model_selected_on_development"] == frozen[1]["primary_model_selected_on_development"],
              "group_checks": per_group, "overall": overall, "evidence": fingerprint_files}
    save(OUT/"replay.json", report)
    csv_save(OUT/"replay_pairs.csv", comparisons)
    print(json.dumps({k: report[k] for k in ("recomputed_files","trials_checked","label_changes",
                                             "max_abs_score_delta","same_final_model_specs")}), flush=True)


if __name__ == "__main__":
    main()
