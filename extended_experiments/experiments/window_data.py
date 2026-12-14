"""Prepare common 0-4 s epochs for development subjects only, preserving pilot IDs."""
import json
import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt
from experiments.data import ROOT, CACHE, MANIFEST, file_hash, write_json

OUTPUT = ROOT/"data/processed/windows4_v1"


def main():
    split=json.loads(MANIFEST.read_text(encoding="utf-8"))
    subjects=sorted(split["train"]+split["val"])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    audit=[]
    for subject in subjects:
        with np.load(CACHE/f"{subject}.npz") as old:
            names=old["channels"].tolist()
            mapping={identifier:i for i,identifier in enumerate(old["trial_ids"].tolist())}
            old_x=old["X"]
        trials,labels,ids,runs=[],[],[],[]
        skipped=[]
        for run in (4,8,12):
            raw=mne.io.read_raw_edf(ROOT/f"data/raw/eegmmidb/{subject}/{subject}R{run:02d}.edf",preload=True,verbose="ERROR")
            raw.pick("eeg")
            current=[n.rstrip(".").upper() for n in raw.ch_names]
            assert set(current)==set(names)
            if raw.info["sfreq"]!=160:
                raw.resample(160,verbose="ERROR")
            signal=raw.get_data()[[current.index(n) for n in names]]*1e6
            signal=sosfiltfilt(butter(4,[4,40],btype="bandpass",fs=160,output="sos"),signal,axis=-1)
            for index,(onset,duration,description) in enumerate(zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description)):
                identifier=f"{subject}_R{run:02d}_E{index:03d}"
                if identifier not in mapping:
                    continue
                start=int(raw.time_as_index(onset-raw.first_time,use_rounding=True)[0])
                if duration<4 or start<0 or start+640>signal.shape[1]:
                    skipped.append(identifier)
                    continue
                trial=signal[:,start:start+640].astype(np.float32)
                assert np.array_equal(trial[:,:480],old_x[mapping[identifier]]), "Common interval changed"
                trials.append(trial); labels.append(0 if description=="T1" else 1); ids.append(identifier); runs.append(run)
        np.savez_compressed(OUTPUT/f"{subject}.npz",X=np.stack(trials),y=np.array(labels),
                            trial_ids=np.array(ids),subjects=np.full(len(ids),subject),runs=np.array(runs),channels=np.array(names))
        audit.append({"subject":subject,"trials":len(ids),"excluded_from_common_set":skipped,
                      "sha256":file_hash(OUTPUT/f"{subject}.npz")})
        print(f"WINDOW {subject} n={len(ids)} excluded={len(skipped)}",flush=True)
    write_json(ROOT/"reports/window_audit.json",{"test_read":False,"first_3s_identical_to_baseline":True,"subjects":audit})


if __name__=="__main__":
    main()
