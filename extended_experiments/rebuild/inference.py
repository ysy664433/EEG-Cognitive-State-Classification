"""Reload one of the local v2 models and apply it to unseen subjects' offline trials."""
import argparse
from collections import defaultdict
import re

import joblib
import mne
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.data import bandpower
from experiments.study_models import neural
from rebuild.engine import Epochs, POWER, classify
from rebuild.plan import ALL_MODELS, NEURAL, STUDY, REG, THREADS, SEEDS, seeds, SUBJECTS
from rebuild.replay import check, digest, read


class Predictor:
    """Valid only for already filtered 64 x 480 arrays in the recorded channel order, in µV."""

    def __init__(self, name, split, seed, channels, device="cpu"):
        check(name in ALL_MODELS and seed in seeds(name), "Unknown model or seed")
        check(device == "cpu" or (device == "cuda" and name in NEURAL), "Unsupported device")
        reg = read(REG)
        check(split == next(s for s in reg["protocol"]["folds"] if s["key"] == split["key"]),
              "Unexpected split")
        self.path = STUDY / split["key"] / name / "base" / f"s{seed}"
        self.meta = meta = read(self.path/"fit.json")
        ident = meta["identity"]
        check(ident["split"] == split["key"] and ident["seed"] == seed and ident["name"] == name
              and ident["condition"] == ident["variant"] == "base" and ident["design"] == reg["sha256"],
              "Wrong fit identity")
        check(ident["subjects"] == split["pool"] and set(ident["subjects"]).isdisjoint(split["outer"]),
              "Subject leakage")
        check(channels == meta["channels"] and meta["shape"] == ([256] if name in POWER else [64,480]),
              "Wrong EEG layout")
        self.name, self.device = name, device
        artifacts = ["weights.pt","scaler.npz"] if name in NEURAL else ["pipeline.joblib"]
        for filename in artifacts:
            check(digest(self.path/filename) == meta["files"][filename], f"Changed {filename}")
        self.bytes = sum((self.path/f).stat().st_size for f in artifacts)
        if name in NEURAL:
            with np.load(self.path/"scaler.npz",allow_pickle=False) as z:
                check(channels == z["channels"].tolist(), "Wrong scaler layout")
                self.mean, self.std = z["mean"], z["std"]
            self.model = neural(name,64,480,ident["spec"]["params"])
            self.model.load_state_dict(torch.load(self.path/"weights.pt",map_location="cpu",weights_only=True))
            self.model.to(device).eval()
        else:
            # Only our own fitted, hashed, local estimators are accepted.
            self.model = joblib.load(self.path / "pipeline.joblib")

    @torch.inference_mode()
    def __call__(self, x, *, with_scores=False):
        check(x.ndim == 3 and x.shape[1:] == (64,480) and x.dtype == np.float32, "Need 64 x 480 float32")
        if self.name in NEURAL:
            z = np.ascontiguousarray((x - self.mean) / self.std)
            logits = self.model(torch.as_tensor(z,device=self.device))
            scores = logits.softmax(dim=1)[:,1].cpu().numpy()
            labels = (scores >= .5).astype(np.int64)
            return (scores, labels) if with_scores else labels
        features = bandpower(x) if self.name in POWER else x.astype(np.float64)
        if with_scores:
            return classify(self.model, features)
        return self.model.predict(features)

    def reference(self, trial_ids):
        meta = read(self.path/"evaluation.json")
        check(meta["identity"]["fit"] == digest(self.path/"fit.json"), "Evaluation points at different weights")
        fname = self.path / "predictions.npz"
        check(digest(fname) == meta["files"][fname.name], "Changed evaluation")
        with np.load(fname,allow_pickle=False) as z:
            indices = {key:i for i,key in enumerate(z["trial_ids"])}
            take = [indices[key] for key in trial_ids]
            return z["score"][take], z["pred"][take], z["truth"][take]

    def compare(self, x, trial_ids, truth, *, batch=64):
        score, pred, target = self.reference(trial_ids)
        check(np.array_equal(truth,target), "Wrong targets")
        pieces = [self(x[i:i+batch],with_scores=True) for i in range(0,len(x),batch)]
        fresh, label = (np.concatenate([part[k] for part in pieces]) for k in range(2))
        check(np.isfinite(fresh).all(), "Non-finite scores")
        changed = label != pred
        return fresh, label, dict(n=len(truth), max_score_delta=float(np.max(np.abs(fresh-score))),
                                 label_changes=int(changed.sum()), changed_trials=trial_ids[changed].tolist())


def find_fold(person, repeat=1):
    folds = [f for f in read(REG)["protocol"]["folds"]
             if person in f["outer"] and f["repeat"] == repeat - 1]
    check(len(folds) == 1 and person in SUBJECTS, "Unknown subject or repeat")
    return folds[0]


def demo(trial_ids, names, repeat, device):
    data = Epochs()
    grouped = defaultdict(list)
    lookup = {}
    for key in trial_ids:
        check(re.fullmatch(r"S\d{3}_R(04|08|12)_E\d{3}",key), "Use an ID such as S001_R04_E001")
        person = key[:4]
        split = find_fold(person,repeat)
        group = data.person(person)
        idx = np.flatnonzero(group["trial_ids"] == key)
        check(len(idx)==1,f"Not a retained trial: {key}")
        grouped[split["key"]].append(key)
        lookup[key] = (group["X"][idx[0]], int(group["y"][idx[0]]))
    print("split,seed,trial,model,truth,prediction,right_score,score_type,reference_label_match")
    for keys in grouped.values():
        split = find_fold(keys[0][:4],repeat)
        x = np.stack([lookup[k][0] for k in keys])
        y = np.array([lookup[k][1] for k in keys])
        for name in names:
            model = Predictor(name,split,SEEDS[0],data.channels,device if name in NEURAL else "cpu")
            score, label, info = model.compare(x,np.array(keys),y)
            kind = "decision" if name in ("csp_svm","band_svm","ts_lr") else "class_1_weight"
            for i,key in enumerate(keys):
                print(f"{split['key']},{SEEDS[0]},{key},{name},{y[i]},{label[i]},"
                      f"{score[i]:.8g},{kind},{int(key not in info['changed_trials'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", nargs="+", help="Trial ids, e.g. S001_R04_E001")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    parser.add_argument("--repeat", type=int, choices=(1,2,3), default=1)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    mne.set_log_level("WARNING")
    with threadpool_limits(THREADS):
        demo(args.trial,args.models,args.repeat,args.device)


if __name__ == "__main__":
    main()
