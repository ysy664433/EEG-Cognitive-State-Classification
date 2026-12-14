"""Audited preparation and train/validation-only loading for the local pilot."""
import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/local_v1"
MANIFEST = ROOT / "configs/split_manifest.json"
FS = 160
BANDS = ((4, 8), (8, 13), (13, 30), (30, 40))
VERSION = "continuous-butter4-4to40Hz-zero-phase_uv_0to3s_v1"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_manifest():
    subjects = [f"S{i:03d}" for i in range(1, 110)]
    train, rest = train_test_split(subjects, test_size=0.3, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, random_state=42)
    value = {"schema": 1, "seed": 42, "protocol": "upstream-compatible 76/16/17 subject split",
             "test_policy": "sealed; no test loading or evaluation in the pilot runner",
             "train": train, "val": val, "test": test}
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text(encoding="utf-8")) != value:
            raise ValueError("Existing split differs; refusing silent reassignment")
    else:
        write_json(MANIFEST, value)
    groups = [set(value[k]) for k in ("train", "val", "test")]
    assert len(set.union(*groups)) == 109
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    return value


def bandpower(x):
    freqs, psd = welch(x, fs=FS, nperseg=FS * 2, axis=-1)
    bands = []
    for low, high in BANDS:
        mask = (freqs >= low) & (freqs < high)
        bands.append(np.trapezoid(psd[..., mask], freqs[mask], axis=-1))
    features = np.log10(np.maximum(np.stack(bands, axis=-1), 1e-12))
    return features.reshape(len(x), -1).astype(np.float32)


def prepare_subject(subject, canonical):
    trials, labels, runs, ids, onsets = [], [], [], [], []
    records = []
    sos = butter(4, [4, 40], btype="bandpass", fs=FS, output="sos")
    for run in (4, 8, 12):
        path = ROOT / f"data/raw/eegmmidb/{subject}/{subject}R{run:02d}.edf"
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
        raw.pick("eeg")
        original_fs = float(raw.info["sfreq"])
        names = [name.rstrip(".").upper() for name in raw.ch_names]
        if len(names) != 64 or len(set(names)) != 64:
            raise ValueError(f"Unexpected channel count/duplicates: {subject} R{run}")
        if canonical is None:
            canonical = names
        if set(names) != set(canonical):
            raise ValueError(f"Inconsistent electrode set: {subject} R{run}")
        if original_fs != FS:
            raw.resample(FS, verbose="ERROR")
        signal = raw.get_data()[[names.index(name) for name in canonical]] * 1e6
        if not np.isfinite(signal).all():
            raise ValueError(f"Nonfinite raw signal: {subject} R{run}")
        raw_max = float(np.abs(signal).max())
        raw_flat = [canonical[i] for i in np.flatnonzero(np.std(signal, axis=1) < 1e-6)]
        signal = sosfiltfilt(sos, signal, axis=-1)
        kept, skipped = [0, 0], []
        durations = []
        for index, (onset, duration, desc) in enumerate(zip(
                raw.annotations.onset, raw.annotations.duration, raw.annotations.description)):
            if desc not in ("T1", "T2"):
                continue
            durations.append(float(duration))
            start = int(raw.time_as_index(onset - raw.first_time, use_rounding=True)[0])
            if duration < 3 or start < 0 or start + 480 > signal.shape[1]:
                skipped.append({"annotation_index": index, "duration": float(duration),
                                "reason": "duration_or_bounds", "label": desc})
                continue
            label = 0 if desc == "T1" else 1
            trials.append(signal[:, start:start + 480].astype(np.float32))
            labels.append(label)
            runs.append(run)
            ids.append(f"{subject}_R{run:02d}_E{index:03d}")
            onsets.append(float(onset))
            kept[label] += 1
        records.append({"run": run, "source_sha256": file_hash(path), "original_fs": original_fs,
                        "resampled": original_fs != FS, "channels_reordered": names != canonical,
                        "kept_left_right": kept, "skipped": skipped,
                        "task_duration_range": [min(durations), max(durations)] if durations else [],
                        "raw_max_abs_uv": raw_max, "raw_flat_channels": raw_flat})
    if not trials or len(set(labels)) != 2:
        raise ValueError(f"Missing data/classes: {subject}")
    x = np.stack(trials)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{subject}.npz", X=x, features=bandpower(x),
                        y=np.asarray(labels, dtype=np.int64), runs=np.asarray(runs),
                        subjects=np.full(len(x), subject), trial_ids=np.asarray(ids),
                        onsets=np.asarray(onsets), channels=np.asarray(canonical), fs=FS,
                        preprocessing=VERSION)
    return canonical, {"subject": subject, "trials": len(x), "left_right": np.bincount(labels).tolist(),
                       "records": records}


def load_split(name):
    if name not in ("train", "val"):
        raise ValueError("This development runner cannot load the sealed test set")
    split = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fields = {key: [] for key in ("X", "features", "y", "subjects", "runs", "trial_ids")}
    canonical = None
    for subject in split[name]:
        with np.load(CACHE / f"{subject}.npz", allow_pickle=False) as data:
            names = data["channels"].tolist()
            if canonical is None:
                canonical = names
            if canonical != names or int(data["fs"]) != FS or str(data["preprocessing"]) != VERSION:
                raise ValueError("Cache metadata mismatch")
            if not np.all(data["subjects"] == subject):
                raise ValueError("Subject identity mismatch")
            for key in fields:
                fields[key].append(data[key])
    result = {key: np.concatenate(values) for key, values in fields.items()}
    result["channels"] = canonical
    assert len(set(result["trial_ids"])) == len(result["y"])
    return result


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    split = make_manifest()
    canonical, records = None, []
    for number in range(1, 110):
        subject = f"S{number:03d}"
        canonical, record = prepare_subject(subject, canonical)
        records.append(record)
        print(f"Prepared {subject}: {record['trials']} trials", flush=True)
    by_subject = {x["subject"]: x for x in records}
    summary = {name: {"subjects": len(split[name]), "trials": sum(by_subject[s]["trials"] for s in split[name])}
               for name in ("train", "val", "test")}
    write_json(ROOT / "reports/data_audit.json", {
        "preprocessing": VERSION, "channels": canonical, "split_summary": summary,
        "quality_policy": "Metadata/finite/channel checks; amplitude and flat-channel flags only, no artifact rejection",
        "test_policy": "Label-independent preprocessing and structural QC only; no test model evaluation",
        "cache_hashes": {p.name: file_hash(p) for p in sorted(CACHE.glob("S*.npz"))},
        "subjects": records})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
