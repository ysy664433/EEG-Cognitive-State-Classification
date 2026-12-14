"""Re-run the original pipeline from local EDFs in an isolated, resumable directory."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs/v2"
REPLAY = WORK / "replay"
OUT = ROOT / "reports/v2"
ORIGINAL = "191dda9596b706f0fcfe3a7c10ea8a05a2372bfd"
STAGES = (
    "data", "window_data", "selfcheck", "study_check", "final_check", "run",
    "report", "study", "ablations --groups E2 E3 E4 E5 E6",
    "study_report", "study_verify", "final_evaluation --stage freeze",
    "final_evaluation --stage train", "final_evaluation --stage evaluate",
    "study_verify --include-final", "benchmark",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(tmp, path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def snapshot():
    audit = read(ROOT / "reports/data_audit.json")
    raw = {f"data/raw/eegmmidb/{s['subject']}/{s['subject']}R{r['run']:02d}.edf": r["source_sha256"]
           for s in audit["subjects"] for r in s["records"]}
    check(len(raw) == 327, "Incomplete raw file manifest")
    # No archived predictions, processed epochs, scalers or checkpoints are copied.
    src = {p.relative_to(ROOT).as_posix(): digest(p)
           for folder, glob in [("experiments", "*.py"), ("configs", "*.json")]
           for p in sorted((ROOT / folder).glob(glob))}
    original = read(ROOT / "reports/final_v1/frozen_protocol.json")
    for name, old_hash in original["source_hashes"].items():
        check(src["experiments/" + name] == old_hash, f"Historical trainer changed: {name}")
    packages = ("numpy", "scipy", "mne", "torch", "scikit-learn", "pyriemann", "joblib", "matplotlib")
    spec = {"baseline_commit": ORIGINAL, "source": src, "edf_files": len(raw),
            "expected_audit": digest(ROOT / "reports/data_audit.json"),
            "versions": {n: version(n) for n in packages}, "stages": list(STAGES),
            "scope": "replay only; historical test results have been seen"}
    marker = REPLAY / "inputs.json"
    if marker.exists():
        check(read(marker) == spec, "Replay inputs changed")
    else:
        check(not (REPLAY / "runs").exists(), "Unexpected existing model files")
    for name, target_hash in {**src, **raw}.items():
        target = REPLAY / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        check(digest(target) == target_hash, f"Input checksum mismatch: {name}")
    save(marker, spec)


def run():
    check(sys.flags.optimize == 0, "Run without -O so the historical assertions stay active")
    snapshot()
    log_dir = WORK / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    state_file = REPLAY / "progress.json"
    state = read(state_file) if state_file.exists() else {"started_utc": now(), "finished": []}
    check(state["finished"] == list(STAGES[:len(state["finished"])]), "Invalid stage history")
    env = {**os.environ, "PYTHONUTF8": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    for idx, stage in enumerate(STAGES):
        if stage in state["finished"]:
            continue
        name = stage.split()[0]
        log = log_dir / f"replay_{idx:02d}_{name}.log"
        state.update(active=stage, state="running", updated_utc=now())
        save(state_file, state)
        print(now(), "begin", stage, flush=True)
        with log.open("a", encoding="utf-8") as stream:
            args = [sys.executable, "-u", "-m", "experiments." + name, *stage.split()[1:]]
            result = subprocess.run(args, cwd=REPLAY, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            state.update(state="failed", updated_utc=now())
            save(state_file, state)
            raise RuntimeError(f"Stage {stage} failed. See {log.name}")
        if stage == "data":
            check(read(REPLAY / "reports/data_audit.json") == read(ROOT / "reports/data_audit.json"),
                  "Raw reprocessing differed from v1, inspect before training")
        if stage == "window_data":
            check(read(REPLAY / "reports/window_audit.json") == read(ROOT / "reports/window_audit.json"),
                  "Common time-window cache differs from v1")
        state["finished"].append(stage)
        state.update(active=None, updated_utc=now())
        save(state_file, state)
    state.update(state="completed", updated_utc=now())
    save(state_file, state)
    print(now(), "all stages completed", flush=True)


if __name__ == "__main__":
    run()
