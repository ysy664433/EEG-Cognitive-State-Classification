"""Check public inputs or prepare a separate V2 workspace without training."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from rebuild.replay import ROOT, check, digest, read


def inputs(raw):
    audit = read(ROOT / "reports/data_audit.json")
    check(len(audit["subjects"]) == 109, "Missing subjects in source list")
    expected = {}
    for person in audit["subjects"]:
        subject = person["subject"]
        for record in person["records"]:
            name = f"{subject}/{subject}R{record['run']:02d}.edf"
            expected[name] = record["source_sha256"]
    names = {f"S{subject:03d}/S{subject:03d}R{run:02d}.edf"
             for subject in range(1, 110) for run in (4, 8, 12)}
    check(set(expected) == names, "Unexpected EDF roster")
    missing = sorted(name for name in names if not (raw / name).is_file())
    check(not missing, f"{len(missing)} missing EDF files; first: {missing[:3]}")
    for name, checksum in expected.items():
        source = raw / name
        check(source.resolve().is_relative_to(raw) and digest(source) == checksum,
              f"EDF path or SHA-256 mismatch: {name}")
    print("327 EDF files verified (109 subjects, R04/R08/R12).", flush=True)
    return expected


def step(directory, module):
    subprocess.run([sys.executable, "-B", "-m", module], check=True, cwd=directory,
                   env={**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": ""})


def prepare(destination, raw, expected):
    check(not destination.exists() and destination.parent.is_dir(),
          "Specify a new directory with an existing parent")
    check(not destination.is_relative_to(ROOT) and not destination.is_relative_to(raw),
          "Keep the workspace outside the release and raw data")
    check(not any((parent / ".git").exists() for parent in destination.parents),
          "Choose a workspace outside Git repositories")
    release = read(ROOT / "manifest.json")
    replay = destination / "runs/v2/replay"
    destination.mkdir()
    for name, checksum in release.items():
        if not name.startswith(("experiments/", "configs/", "rebuild/")):
            continue
        if name == "rebuild/__main__.py" or not name.endswith((".py", ".json", ".html")):
            continue
        source = (ROOT / name).resolve()
        target = (destination / name).resolve()
        check(source.is_relative_to(ROOT) and target.is_relative_to(destination)
              and digest(source) == checksum, f"Invalid source file: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ("experiments/__init__.py", "experiments/data.py", "configs/split_manifest.json"):
        target = replay / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(destination / name, target)
    for name, checksum in expected.items():
        target = replay / "data/raw/eegmmidb" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw / name, target)
        check(digest(target) == checksum, f"Copy failed: {name}")
    step(replay, "experiments.data")
    baseline = replay / "reports/data_audit.json"
    fresh = read(baseline)
    reference = read(ROOT / "reports/data_audit.json")
    for field in ("preprocessing", "channels", "split_summary"):
        check(fresh[field] == reference[field], f"Data drift: {field}")
    for actual, prior in zip(fresh["subjects"], reference["subjects"], strict=True):
        for field in ("subject", "trials", "left_right"):
            check(actual[field] == prior[field], f"Subject drift: {field}")
    (destination / "reports").mkdir()
    shutil.copyfile(baseline, destination / "reports/data_audit.json")
    step(destination, "rebuild.contexts")
    step(destination, "rebuild.plan")
    original = read(ROOT / "reports/v2/design.json")["protocol"]
    current = read(destination / "reports/v2/design.json")["protocol"]
    changes = {key for key in original.keys() | current.keys() if original.get(key) != current.get(key)}
    check(changes <= {"versions", "baseline_audit", "context_audit"},
          f"Unexpected protocol changes: {sorted(changes)}")
    if changes:
        print("Environment or data fingerprints differ from the archive:", sorted(changes))
    print("Prepared 4,917 trials and 15 outer folds. No models trained.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="EEGMMIDB directory containing S001 through S109")
    parser.add_argument("--prepare", type=Path, metavar="NEW_DIRECTORY",
                        help="Copy sources and 327 EDFs, preprocess and register folds outside Git")
    args = parser.parse_args()
    if not args.raw:
        if args.prepare:
            parser.error("--prepare requires --raw")
        parser.print_help()
        return
    raw = args.raw.resolve()
    try:
        expected = inputs(raw)
        if args.prepare:
            prepare(args.prepare.resolve(), raw, expected)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
