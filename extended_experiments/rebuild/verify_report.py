"""Independently check numerical summaries, embedded predictions and local report artifacts."""
import argparse
from collections import Counter, defaultdict
import json
from html.parser import HTMLParser
import re

import numpy as np
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

from rebuild.analysis import load_csv
from rebuild.plan import ALL_MODELS, BATCH, NEURAL, SEARCH, REG, SEEDS, SUBJECTS, STUDY, fingerprint
from rebuild.replay import OUT, REPLAY, ROOT, WORK, check, read, digest, save
from rebuild.report import build

MANIFEST = OUT/"report_checks.json"


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key,value in attrs:
            if key in ("href","src"):
                check(not value.startswith(("//","/")) and ":" not in value,"Remote or absolute URL")
                if not value.startswith("#"):
                    check((OUT/value).resolve().is_relative_to(OUT.resolve()) and (OUT/value).is_file(),value)


def predictions(v):
    payload = build()
    html = (OUT/"index.html").read_text(encoding="utf-8")
    Links().feed(html)
    check(not re.search(r"https?://|fetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon",html),"Network reference")
    embedded = json.loads(html.split('<script id="evidence" type="application/json">')[1].split("</script>")[0])
    check(payload == embedded, "Report is stale")
    names = v["ranked_by_mean"]
    ids = [row[0] for row in embedded["trials"]]
    check(ids == sorted(set(ids)) and len(ids)==4917, "Trial explorer coverage")
    y = np.array([r[1] for r in embedded["trials"]])
    bits = np.array([r[3] for r in embedded["trials"]])
    check(np.bincount(y).tolist()==[2479,2438],"Label totals")
    people = np.asarray([key[:4] for key in ids])
    fold = np.array([r[2] for r in embedded["trials"]])
    columns = ["precision","recall","f1"]
    for j,name in enumerate(names):
        p = (bits >> j) & 1
        example = read(OUT/f"models/{name}/example.json")
        close(example["trial_metrics"]["ba"],balanced_accuracy_score(y,p))
        close([example["trial_metrics"][k] for k in columns],
              precision_recall_fscore_support(y,p,average="macro",zero_division=0)[:3])
        for f in range(1,6):
            path = STUDY/f"r1f{f}"/name/"base"/f"s{SEEDS[0]}"/"predictions.npz"
            indices = np.flatnonzero(fold==f)
            with np.load(path,allow_pickle=False) as a:
                ii = np.argsort(a["trial_ids"])
                np.testing.assert_array_equal(np.asarray(ids)[indices],a["trial_ids"][ii])
                np.testing.assert_array_equal(p[indices],a["pred"][ii])
                np.testing.assert_array_equal(y[indices],a["truth"][ii])
                np.testing.assert_array_equal([embedded["trials"][i][4][j] for i in indices],a["score"][ii])
    check(sorted(set(people)) == SUBJECTS, "Unexpected explorer subjects")
    return len(ids)*len(names)


def repeated(v):
    by_person = defaultdict(list)
    raw = load_csv(WORK/"audit/subject_scores.csv")
    for row in raw:
        if row["condition"]=="base":
            by_person[row["model"],row["subject"]].append(float(row["ba"]))
    means = {}
    for name in ALL_MODELS:
        means[name] = np.array([np.mean(by_person[name,subject]) for subject in SUBJECTS])
        close(np.mean(means[name]),v["models"][name]["mean"])
        close(v["models"][name]["mean"],v["models"][name]["recall"])
        close(v["models"][name]["mean"],np.mean(v["models"][name]["repeat_means"]))
        check(sum(v["models"][name]["selection"]["counts"])==15, "Wrong fold count")
    for row in v["comparisons"]:
        delta = means[row["first"]] - means[row["second"]]
        close(row["mean"],delta.mean())
        check([int((delta>1e-12).sum()),int((abs(delta)<=1e-12).sum()),int((delta< -1e-12).sum())]
              ==[row[k] for k in ("positive","tie","negative")],"Win counts")
    contrast = {(r["model"],r["condition"]):r["mean"] for r in v["conditions"]}
    for row in v["contrasts"]:
        a,b = [contrast[row["model"],row[k]] for k in ("condition","reference")]
        close([a,b,a-b],[row["condition_ba"],row["reference_ba"],row["mean"]])
        check(sum(row[k] for k in ("positive","tie","negative")) == 109,"Pair count")
    for section in ("comparisons","contrasts","conditions"):
        check(all(np.isfinite([r[k] for k in ("low","mean","high")]).all() and r["low"]<=r["high"]
                  for r in v[section]),"Nonfinite interval")
    for key,expected in (("subject_scores",1090),("selections",sum(len(g) for g in SEARCH.values())*15),
                         ("repeats",66),("refits",1230),("outer_metrics",1830),
                         ("paired_models",5),("model_comparison",10),("replay_pairs",334),
                         ("forest_features",256),("permutations",200),("subject_runs",1090),
                         ("sensitivity",10),("training_curves",75),("grid_people",654)):
        check(len(load_csv(OUT/f"{key}.csv"))==expected,"CSV coverage "+key)
    subset = [r for r in load_csv(OUT/"selections.csv") if int(r["chosen"])]
    check(Counter(r["model"] for r in subset)==Counter({n:15 for n in ALL_MODELS}),"Candidate selection")
    for r in load_csv(OUT/"model_comparison.csv"):
        close(float(r["mean"]),v["models"][r["model"]]["mean"])
    for r in load_csv(OUT/"sensitivity.csv"):
        close(float(r["all_ba"]),v["models"][r["model"]]["mean"])
        close(100*(float(r["R12"])-float(r["R04"])),float(r["last_minus_first_pp"]))
    grid = read(OUT/"grid_check.json")
    check(grid["sha256"] == read(OUT/"grid_design_r2.json")["sha256"],"Range study mismatch")
    for name in ("ts_lr","csp_svm"):
        row = grid["models"][name]
        close(row["original"]["mean"],v["models"][name]["mean"])
        close(row["expanded"]["mean"]-row["original"]["mean"],row["paired"]["mean"])


def numerical_checks(bench):
    records = {(x["model"],x["split"],x["device"]):x for x in bench["reload_checks"]}
    check(len(records)==len(bench["reload_checks"])==len(bench["reload_summary"])*5, "Reload fold count")
    splits = [s["key"] for s in read(REG)["protocol"]["folds"] if s["repeat"]==0]
    affected = set()
    for row in bench["reload_summary"]:
        name, device = row["model"],row["device"]
        parts = [records[name,k,device] for k in splits]
        check(all(len(r["changed_trials"])==r["label_changes"] for r in parts),"Missing changed trial")
        check(sum(r["label_changes"] for r in parts)==row["label_changes"]
              and sum(r["n"] for r in parts)==row["n"],"Reload totals")
        close(row["max_score_delta"],max(r["max_score_delta"] for r in parts))
        if row["label_changes"] and name in NEURAL:
            affected.add(name)
    num = read(OUT/"numerics.json")
    check(num["batch"]==BATCH and num["threshold"]==.5 and num["seed"]==SEEDS[0] and
          num["identical_passes"]==2, "Wrong numerical check settings")
    check(Counter((r["model"],r["split"]) for r in num["folds"])==
          Counter((n,k) for n in affected for k in splits), "Numerical fold coverage")
    for row in num["folds"]:
        name, split = row["model"],row["split"]
        path = STUDY/split/name/"base"/f"s{SEEDS[0]}"/"predictions.npz"
        with np.load(path,allow_pickle=False) as saved:
            original = dict(zip(saved["trial_ids"],zip(saved["truth"],saved["score"]),strict=True))
        check(len(original)==row["n"] and set(row["comparisons"])==set(num["modes"]),"Numerical modes")
        for ex in row["examples"]:
            check(original[ex["trial"]]==(ex["truth"],ex["reference"]), "Changed reference score")
            flips = {m for m,x in ex["scores"].items() if (x>=.5)!=(ex["reference"]>=.5)}
            check(set(ex["flipped"])==flips and set(ex["scores"])==set(num["modes"]), "Decision threshold")
        for mode,values in row["comparisons"].items():
            examples = row["examples"]
            ids = [x["trial"] for x in examples if mode in x["flipped"]]
            check(len(set(ids))==len(ids)==values["flips"], "Reload flip count")
            close(values["max_abs"],max((abs(x["scores"][mode]-x["reference"]) for x in examples),default=0))
            if mode in ("cpu","cuda"):
                first = records[name,split,mode]
                check(ids==first["changed_trials"], "Repeated reload disagreement")
                close(values["max_abs"],first["max_score_delta"])


def artifacts():
    overview = ("signals","spectra","cnn_response","importance","overview","paired","effects","metrics","controls")
    expected = {OUT/(name+".png") for name in overview}
    for name in ALL_MODELS:
        expected.update(OUT/"models"/name/(key+".png") for key in ("architecture","learning","diagnostics"))
    check(expected==set(OUT.rglob("*.png")), "Unexpected chart set")
    for path in expected:
        with Image.open(path) as frame:
            check(frame.width>=1500 and frame.height>=460,f"Small figure: {path.name}")
            frame.verify()
    replay = read(OUT/"replay.json")
    check(replay["raw_match"] and replay["trials_checked"]==269610 and replay["recomputed_files"]==334,"Replay")
    for k in ("v1_E1","v1_FINAL","replay_E1","replay_FINAL"):
        check(set(replay["overall"][k])==set(ALL_MODELS),"Historical model coverage")
    check(sum(r["rows"] for r in replay["group_checks"].values())==269610,"Historical trial coverage")
    for k,h in replay["evidence"].items():
        check(digest(REPLAY/k)==h,f"Changed replay {k}")
    bench = read(OUT/"benchmark.json")
    combinations = [(name,"cpu") for name in ALL_MODELS]
    if bench["gpu"]:
        combinations.extend((n,"cuda") for n in NEURAL)
    check(Counter((r["model"],r["device"]) for r in bench["reload_summary"])==Counter(combinations),
          "Reload coverage")
    check(all(r["n"]==4917 for r in bench["reload_summary"]), "Missing reload predictions")
    numerical_checks(bench)
    check(Counter((r["model"],r["device"],r["batch"]) for r in bench["timings"])
          ==Counter((n,d,b) for n,d in combinations for b in (1,64)),"Timing coverage")
    for row in bench["timings"]:
        check(len(row["samples"])==row["repeats"]==35 and min(row["samples"])>0,"Timing repeats")
        close(np.percentile(row["samples"],[10,50,90]),[row[k] for k in ("p10_ms","median_ms","p90_ms")])
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true",help="Record checksums after generating the report")
    args = parser.parse_args()
    reg = read(REG)
    check(fingerprint(reg["protocol"])==reg["sha256"],"Design changed")
    for key,value in reg["protocol"]["sources"].items():
        check(digest(ROOT/key)==value, f"Registered code changed {key}")
    audit = read(OUT/"verification.json")
    check(audit["state"]=="passed" and audit["evaluations"]==1830 and audit["refits"]==1230
          and audit["inner_candidate_fits"]==1305 and audit["inner_neural_epochs"]==45000,"Audit counts")
    for key,value in audit["audit_files"].items():
        check(digest(WORK/"audit"/key)==value,"Changed audit table")
    for extra in OUT.glob("recheck_*.json"):
        row = read(extra)
        check(row["design"]==reg["sha256"] and not row["changed_tensors"]
              and row["training_history_identical"] and row["class_changes"]==row["max_abs_score_change"]==0
              and all(all(v.values()) for v in row["arrays"].values()),"Interrupted run mismatch")
        for root,key in ((STUDY,"original_fit_sha256"),(WORK/"rechecks","repeat_fit_sha256")):
            record = root/row["refit"]/"fit.json"
            check(digest(record)==row[key],"Interrupted fit metadata changed")
            for k,sha in read(record)["files"].items():
                check(digest(record.parent/k)==sha,"Interrupted fit changed")
    refs = read(WORK/"audit/evidence.json")
    for name,value in refs.items():
        path = STUDY/name
        check(digest(path)==value,"Fitting or evaluation metadata changed")
        for key,sha in read(path).get("files",{}).items():
            check(digest(path.parent/key)==sha,f"Changed result: {name}/{key}")
    study = read(OUT/"results.json")
    repeated(study)
    n_labels = predictions(study)
    charts = artifacts()
    hashes = {p.relative_to(OUT).as_posix():digest(p) for p in sorted(OUT.rglob("*"))
              if p.is_file() and p!=MANIFEST and p.suffix!=".md"}
    record = {"state":"passed","design":reg["sha256"],"charts":charts,
              "embedded_label_score_pairs":n_labels, "local_records_rehashed":len(refs),
              "scope":"Generated machine outputs and images; excludes human-authored Markdown.",
              "sha256":hashes}
    if args.record:
        save(MANIFEST,record)
    else:
        check(read(MANIFEST)==record,"Generated files differ from the recorded checksums")
    print("Report checks passed",len(hashes),"files,",n_labels,"label-score pairs,",charts,"charts")


if __name__=="__main__":
    main()
