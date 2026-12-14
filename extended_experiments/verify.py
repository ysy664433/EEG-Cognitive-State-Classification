"""Offline integrity and metric checks for the published ten-model EEG results."""
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
from statistics import fmean
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/v2"
PEOPLE = {f"S{number:03d}" for number in range(1, 110)}


def check(value, message):
    if not value:
        raise ValueError(message)


def close(first, second, message):
    check(math.isclose(float(first), float(second), abs_tol=1e-12, rel_tol=0), message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(DictReader(handle))


def hashes(base, files):
    for name, expected in files.items():
        target = (base / name).resolve()
        check(target.is_relative_to(base) and target.is_file(), f"Missing or unsafe: {name}")
        check(sha256(target.read_bytes()).hexdigest() == expected, f"SHA-256 mismatch: {name}")


def link(base, reference, allow_web=False):
    address = urlsplit(reference)
    if allow_web and address.scheme == "https":
        return
    check(not address.scheme and not address.netloc, "Unexpected external resource")
    if address.path:
        target = (base / unquote(address.path)).resolve()
        check(target.is_relative_to(ROOT) and target.is_file(), f"Broken link: {reference}")


class LocalPage(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("src", "href") and value:
                link(OUT, value)


def verify_files():
    manifest = read(ROOT / "manifest.json")
    hashes(ROOT, manifest)
    for name in manifest:
        if name.endswith(".md"):
            source = ROOT / name
            for target in re.findall(r"\]\(([^)]+)\)", source.read_text(encoding="utf-8-sig")):
                link(source.parent, target, allow_web=True)
    registration = read(OUT / "design.json")
    protocol = registration["protocol"]
    encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False)
    check(sha256(encoded.encode()).hexdigest() == registration["sha256"], "Changed protocol")
    hashes(ROOT, protocol["sources"])
    hashes(ROOT, {"reports/data_audit.json": protocol["baseline_audit"],
                  "reports/v2/context_audit.json": protocol["context_audit"]})
    recorded = read(OUT / "report_checks.json")
    check(recorded["state"] == "passed" and len(recorded["sha256"]) == 84, "Report inventory")
    hashes(OUT, recorded["sha256"])
    for name in ("results.json", "verification.json", "report_checks.json"):
        check(read(OUT / name)["design"] == registration["sha256"], f"Protocol mismatch: {name}")
    print(f"OK: {len(manifest)} release files, 84 original outputs, protocol and source hashes")
    return protocol


def disjoint(first, second, expected):
    check(len(first) + len(second) == len(expected) and set(first + second) == expected,
          "Overlapping, repeated or missing subjects")


def verify_folds(protocol):
    folds = {fold["key"]: fold for fold in protocol["folds"]}
    check(len(folds) == len(protocol["folds"]) == 15, "Outer fold count")
    for repeat in range(1, 4):
        tested = []
        for number in range(1, 6):
            fold = folds[f"r{repeat}f{number}"]
            disjoint(fold["pool"], fold["outer"], PEOPLE)
            tested.extend(fold["outer"])
            check(len(fold["inner"]) == 3, "Inner fold count")
            validation = []
            for part in fold["inner"]:
                disjoint(part["train"], part["val"], set(fold["pool"]))
                validation.extend(part["val"])
            check(sorted(validation) == sorted(fold["pool"]), "Inner coverage")
        check(sorted(tested) == sorted(PEOPLE), "Outer coverage")
    return folds


def verify_results(protocol, folds):
    study = read(OUT / "results.json")
    names = study["ranked_by_mean"]
    check(len(names) == len(set(names)) == 10 and set(names) == set(protocol["models"]), "Models")
    evaluations = rows("outer_metrics.csv")
    check(Counter(row["group"] for row in evaluations) == protocol["expected_evaluations"],
          "Missing evaluation conditions")
    base = [row for row in evaluations if row["condition"] == "base"]
    scores = {(row["model"], row["split"], int(row["seed"])): row for row in base}
    check(len(scores) == len(base) == 330, "Baseline coverage")
    people = rows("subject_scores.csv")
    check(len(people) == 1090, "Subject table size")
    by_model = defaultdict(dict)
    for row in people:
        value = float(row["ba"])
        close(value, (float(row["left"]) + float(row["right"])) / 2, "Subject BA")
        by_model[row["model"]][row["subject"]] = value
    summary = rows("model_comparison.csv")
    check([row["model"] for row in summary] == names, "Model table order")
    for row in summary:
        model = row["model"]
        values = by_model[model]
        check(set(values) == PEOPLE, f"Missing subjects: {model}")
        seeds = protocol["refit_seeds"][:int(row["n_seeds"])]
        estimates = []
        for split, fold in folds.items():
            for seed in seeds:
                result = scores[model, split, seed]
                count = int(result["people"])
                check(count == len(fold["outer"]), f"Wrong fold size: {split}")
                estimates.extend([float(result["subject_ba"])] * count)
        close(row["mean"], fmean(estimates), f"Fold mean: {model}")
        close(row["mean"], fmean(values.values()), f"Subject mean: {model}")
        for metric in ("mean", "low", "high", "f1", "auc"):
            close(row[metric], study["models"][model][metric], f"Summary: {model}/{metric}")
        print(f"  {model:14} {float(row['mean']):7.2%}")
    pairs = rows("paired_models.csv")
    check([[row["first"], row["second"]] for row in pairs] == protocol["paired_comparisons"],
          "Paired comparisons changed")
    for row in pairs:
        first, second = by_model[row["first"]], by_model[row["second"]]
        close(row["mean"], fmean(first[person] - second[person] for person in PEOPLE), "Paired BA")
    print("OK: 15 outer / 45 inner folds, 330 baseline evaluations, 1,090 subject scores, 5 pairs")
    return study, scores


def verify_viewer(folds, study, scores):
    html = (OUT / "index.html").read_text(encoding="utf-8")
    page = LocalPage()
    page.feed(html)
    page.close()
    marker = '<script id="evidence" type="application/json">'
    check(html.count(marker) == 1, "Missing embedded results")
    content = json.loads(html.split(marker)[1].split("</script>")[0])
    check(content["study"] == study and content["seed"] == 113, "Stale report")
    trials = content["trials"]
    check(len(trials) == len({row[0] for row in trials}) == 4917, "Trial count or duplicate")
    counts = defaultdict(Counter)
    for trial, truth, fold, bits, values in trials:
        split = f"r1f{fold}"
        check(trial[:4] in folds[split]["outer"] and truth in (0, 1), "Trial membership")
        check(len(values) == 10 and all(map(math.isfinite, values)), "Invalid model scores")
        for index, model in enumerate(study["ranked_by_mean"]):
            predicted = (bits >> index) & 1
            counts[model, split][2 * truth + predicted] += 1
    check(len(counts) == 50, "Incomplete first repeat")
    for (model, split), observed in counts.items():
        result = scores[model, split, 113]
        check([observed[index] for index in range(4)] ==
              [int(result[key]) for key in ("tn", "fp", "fn", "tp")], f"Viewer: {model}/{split}")
    print("OK: local report links, 4,917 stored trials and 50 fold-level confusion matrices")


def main():
    protocol = verify_files()
    folds = verify_folds(protocol)
    study, scores = verify_results(protocol, folds)
    verify_viewer(folds, study, scores)


if __name__ == "__main__":
    main()
