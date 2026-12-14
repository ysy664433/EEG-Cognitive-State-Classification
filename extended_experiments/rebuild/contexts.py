"""Independent EDF audit and matched windows for the retrospective v2 study."""
from collections import Counter
import hashlib
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from rebuild.replay import REPLAY, ROOT, OUT, WORK, read, save, digest, check

BASE = REPLAY / "data/processed/local_v1"
CONTEXT = WORK / "contexts"
ISOLATED = {"pre": -1.25, "early": 0.0, "late": 1.0}
FILTER = butter(4, (4., 40.), btype="bandpass", fs=160, output="sos")


def isolated(native, rate, onset, offset):
    """Slice one native second BEFORE either resampling or zero-phase filtering."""
    start = int(np.rint((onset + offset) * rate))
    stop = start + rate
    check(0 <= start < stop <= native.shape[1], "Isolated window outside recording")
    if offset < 0:
        check(stop <= int(np.floor(onset * rate)), "Post-cue sample in negative control")
    block = native[:, start:stop]
    if rate != 160:
        block = resample_poly(block, 160, rate, axis=-1)
    return sosfiltfilt(FILTER, block, axis=-1).astype(np.float32)


def main():
    audit = read(REPLAY / "reports/data_audit.json")
    check(audit == read(ROOT / "reports/data_audit.json"), "Unverified baseline")
    channels = audit["channels"]
    CONTEXT.mkdir(parents=True, exist_ok=True)
    seen, ids, records, flags, sequences = {}, set(), [], [], Counter()
    for row in audit["subjects"]:
        person = row["subject"]
        cache = BASE / f"{person}.npz"
        check(digest(cache) == audit["cache_hashes"][cache.name], person)
        with np.load(cache, allow_pickle=False) as loaded:
            baseline = {k: loaded[k] for k in loaded.files}
        items = {k: [] for k in ["continuous", *ISOLATED]}
        check(baseline["channels"].tolist() == channels, person)
        index = 0
        for rec in row["records"]:
            run = rec["run"]
            path = REPLAY / f"data/raw/eegmmidb/{person}/{person}R{run:02d}.edf"
            check(digest(path) == rec["source_sha256"], path.name)
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR").pick("eeg")
            order = [n.rstrip(".").upper() for n in raw.ch_names]
            take = [order.index(c) for c in channels]
            native = raw.get_data()[take] * 1e6
            rate = int(raw.info["sfreq"])
            check(rate in (128, 160) and rate == raw.info["sfreq"], path.name)
            if rate != 160:
                raw.resample(160, verbose="ERROR")
            signal = sosfiltfilt(FILTER, raw.get_data()[take] * 1e6, axis=-1)
            sequence = []
            for idx, (onset, length, desc) in enumerate(zip(
                    raw.annotations.onset, raw.annotations.duration, raw.annotations.description)):
                if desc not in ("T1", "T2"):
                    continue
                key = f"{person}_R{run:02d}_E{idx:03d}"
                t = float(onset - raw.first_time)
                start = int(np.rint(t * 160))
                label = int(desc[1]) - 1
                if length < 3 or start < 0 or start + 480 > signal.shape[1]:
                    flags.append({"trial": key, "duration": float(length)})
                    continue
                check(key not in ids and key == baseline["trial_ids"][index], key)
                check(label == baseline["y"][index] and run == baseline["runs"][index], key)
                check(abs(baseline["onsets"][index] - onset) < 1e-7, key)
                ids.add(key)
                block = signal[:, start:start + 640].astype(np.float32)
                check(length >= 4 and block.shape == (64, 640), f"No complete 4s: {key}")
                check(np.array_equal(block[:, :480], baseline["X"][index]), key)
                marker = hashlib.sha256(block[:, :480].tobytes()).hexdigest()
                check(marker not in seen, f"Duplicate 3s segment: {key}, {seen.get(marker)}")
                seen[marker] = key
                items["continuous"].append(block)
                for kind, offset in ISOLATED.items():
                    items[kind].append(isolated(native, rate, t, offset))
                index += 1
                sequence.append(str(label))
            sequences["".join(sequence)] += 1
        check(index == len(baseline["y"]), person)
        arrays = {k: np.stack(v) for k, v in items.items()}
        check(all(np.isfinite(arr).all() for arr in arrays.values()), person)
        dest = CONTEXT / f"{person}.npz"
        np.savez(dest, trial_ids=baseline["trial_ids"], **arrays)
        records.append({"subject": person, "trials": index, "sha256": digest(dest)})
        if len(records) % 10 == 0:
            print("Checked subjects", len(records), flush=True)
    check(len(seen) == 4917 and len(records) == 109, "Unexpected data coverage")
    save(OUT / "context_audit.json", {
        "subjects": records, "excluded": flags, "trials": len(ids), "unique_3s_signals": len(seen),
        "source_sha256": digest(Path(__file__)), "file_count": 327,
        "independent_annotation_and_3s_equality": True, "channels": channels,
        "common_4s_trial_count": len(ids), "distinct_label_sequences": len(sequences),
        "most_common_sequence_frequency": max(sequences.values()),
        "one_second_windows_start": ISOLATED,
        "control_processing": "Cut the native 1s block, resample it if necessary, then filter within that block only."
    })
    print("Validated context windows", len(ids), flush=True)


if __name__ == "__main__":
    main()
