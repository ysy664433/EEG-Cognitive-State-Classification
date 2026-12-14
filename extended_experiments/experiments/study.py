"""Nested subject holdout study: selection NEVER sees outer evaluation data."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import copy
import json
import time
import traceback
import warnings
import subprocess
import importlib.metadata
from pathlib import Path

import joblib
import mne
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from experiments.data import ROOT, MANIFEST, file_hash, write_json
from experiments.models import ALL_MODELS, NEURAL, fit_channel_scaler
from experiments.run import seed_all, metrics, save_predictions
from experiments.study_models import classical, neural, SEARCH
from experiments.study_data import DataPool, folds

STUDY_ROOT = ROOT / "runs/study_v1"
SOURCE_NAMES = ("data.py", "models.py", "run.py", "study.py", "study_models.py", "study_data.py")


def seeds_for(name, config):
    return config["seeds"] if name in NEURAL or name == "random_forest" else [config["search_seed"]]


def metric_for(data, score, pred):
    return metrics(data["y"], pred, score, data["subjects"])


def input_for(name, data):
    return data["features"] if name in ("band_svm", "knn", "random_forest") else data["X"].astype(np.float64)


@torch.no_grad()
def infer_gpu(model, x, batch_size):
    model.eval()
    return torch.cat([model(x[i:i+batch_size]).softmax(1)[:, 1] for i in range(0, len(x), batch_size)]).cpu().numpy()


def train_candidate(name, train, val, params, seed, config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"model": name, "params": params, "seed": seed,
                "train_subjects": sorted(set(train["subjects"].tolist())),
                "val_subjects": sorted(set(val["subjects"].tolist())),
                "channels": train["channels"], "samples": train["X"].shape[2],
                "feature_count": train["features"].shape[1],
                "variant": train.get("variant", "baseline"),
                "training": {k: config[k] for k in ("batch_size", "max_epochs", "min_epochs", "patience", "weight_decay")}}
    result_file = folder / "selection.json"
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        assert result["identity"] == identity, "Incompatible existing candidate"
        return result
    assert not set(train["subjects"]) & set(val["subjects"])
    seed_all(seed, config["threads"])
    started = time.perf_counter()
    if name not in NEURAL:
        model = classical(name, params, seed)
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            model.fit(input_for(name, train), train["y"])
        joblib.dump(model, folder / "pipeline.joblib")
        score, pred = infer_classical(model, name, val)
        result = {"identity": identity, "validation": metric_for(val, score, pred),
                  "train_seconds": time.perf_counter()-started,
                  "warnings": sorted(set(str(w.message) for w in observed))}
    else:
        model = neural(name, train["X"].shape[1], train["X"].shape[2], params).cuda()
        mean, std = fit_channel_scaler(train["X"])
        np.savez(folder / "scaler.npz", mean=mean, std=std)
        x = torch.from_numpy(np.ascontiguousarray((train["X"]-mean)/std)).cuda()
        y = torch.from_numpy(train["y"]).cuda()
        vx = torch.from_numpy(np.ascontiguousarray((val["X"]-mean)/std)).cuda()
        vy = torch.from_numpy(val["y"]).cuda()
        counts = np.bincount(train["y"], minlength=2)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(2*counts), dtype=torch.float32, device="cuda"))
        optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=config["weight_decay"])
        generator = torch.Generator().manual_seed(seed)
        best, best_loss, best_epoch, stale = -1.0, float("inf"), 0, 0
        history = []
        for epoch in range(1, config["max_epochs"]+1):
            model.train()
            total_loss, correct = 0.0, 0
            permutation = torch.randperm(len(x), generator=generator).cuda()
            for indices in permutation.split(config["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = criterion(logits, y[indices])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                if hasattr(model, "constrain"):
                    model.constrain()
                total_loss += float(loss.detach())*len(indices)
                correct += int((logits.argmax(1)==y[indices]).sum())
            score = infer_gpu(model, vx, config["batch_size"])
            pred = (score>=0.5).astype(np.int64)
            value = metric_for(val, score, pred)
            # Binary log loss for tie-breaking; clamp only for numerical safety.
            clipped = np.clip(score.astype(np.float64), 1e-7, 1-1e-7)
            val_loss = float(-np.mean(val["y"]*np.log(clipped)+(1-val["y"])*np.log(1-clipped)))
            ba = value["subject_mean_balanced_accuracy"]
            history.append({"epoch": epoch, "train_accuracy": correct/len(y), "train_loss": total_loss/len(y),
                            "inner_val_subject_ba": ba, "inner_val_loss": val_loss})
            write_json(folder / "history.json", history)
            if ba>best+1e-9 or (abs(ba-best)<=1e-9 and val_loss<best_loss):
                best, best_loss, best_epoch, stale = ba, val_loss, epoch, 0
                torch.save(model.state_dict(), folder / "weights.pt")
            else:
                stale += 1
            if epoch%10==0:
                print(f"TRAIN {folder.relative_to(STUDY_ROOT)} epoch={epoch} inner_BA={ba:.3f}", flush=True)
            if epoch>=config["min_epochs"] and stale>=config["patience"]:
                break
        model.load_state_dict(torch.load(folder/"weights.pt", weights_only=True, map_location="cuda"))
        score = infer_gpu(model, vx, config["batch_size"])
        pred = (score>=0.5).astype(np.int64)
        result = {"identity": identity, "validation": metric_for(val, score, pred),
                  "best_epoch": best_epoch, "epochs_run": epoch,
                  "train_seconds": time.perf_counter()-started,
                  "trainable_parameters": sum(p.numel() for p in model.parameters()), "warnings": []}
        del model, optimizer, x, y, vx, vy
        torch.cuda.empty_cache()
    save_predictions(folder, val, pred, score)
    write_json(result_file, result)
    return result


def infer_classical(model, name, data):
    x = input_for(name, data)
    pred = model.predict(x)
    score = model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]
    return score, pred


def predict_checkpoint(name, folder, data, config):
    identity = json.loads((folder/"selection.json").read_text(encoding="utf-8"))["identity"]
    assert data["channels"] == identity["channels"]
    if name not in NEURAL:
        return infer_classical(joblib.load(folder/"pipeline.joblib"), name, data)
    model = neural(name, data["X"].shape[1], data["X"].shape[2], identity["params"]).cuda()
    model.load_state_dict(torch.load(folder/"weights.pt", weights_only=True, map_location="cuda"))
    with np.load(folder/"scaler.npz") as scaler:
        x = torch.from_numpy(np.ascontiguousarray((data["X"]-scaler["mean"])/scaler["std"])).cuda()
    score = infer_gpu(model, x, config["batch_size"])
    del model, x
    torch.cuda.empty_cache()
    return score, (score>=0.5).astype(np.int64)


def evaluate(name, checkpoint, outer, config, folder, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"metrics.json").exists():
        return json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
    identity = json.loads((checkpoint/"selection.json").read_text(encoding="utf-8"))["identity"]
    assert not set(outer["subjects"]) & set(identity["train_subjects"]+identity["val_subjects"])
    score, pred = predict_checkpoint(name, checkpoint, outer, config)
    result = metric_for(outer, score, pred)
    result.update(metadata)
    result.update({"model": name, "checkpoint": checkpoint.relative_to(STUDY_ROOT).as_posix(),
                   "seed": identity["seed"], "test_evaluated": False})
    save_predictions(folder, outer, pred, score)
    (folder/"validation_predictions.csv").replace(folder/"outer_predictions.csv")
    write_json(folder/"metrics.json", result)
    return result


def register(config):
    assert config["test_evaluation"] is False
    partition = folds(config)
    evidence = {"config": config, "search": SEARCH, "folds": partition,
                "source_hashes": {name: file_hash(ROOT/"experiments"/name) for name in SOURCE_NAMES},
                "split_sha256": file_hash(MANIFEST), "data_audit_sha256": file_hash(ROOT/"reports/data_audit.json"),
                "versions": {p: importlib.metadata.version(p) for p in
                             ("torch", "numpy", "scipy", "mne", "scikit-learn", "pyriemann")}}
    path = STUDY_ROOT/"registration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == evidence, "Study inputs changed; new study version required"
    else:
        write_json(path, evidence)
        for name in SOURCE_NAMES:
            target = STUDY_ROOT/"source_snapshot"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/"experiments"/name).read_bytes())
    return partition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, nargs="*")
    args = parser.parse_args()
    config = json.loads((ROOT/"configs/study.json").read_text(encoding="utf-8"))
    partition = register(config)
    if args.fold is not None:
        partition = [f for f in partition if f["fold"] in args.fold]
    mne.set_log_level("WARNING")
    pool = DataPool()
    with threadpool_limits(config["threads"]):
        for split in partition:
            train, val = pool.load(split["train"]), pool.load(split["val"])
            # Deliberately defer outer data loading until all model selection is complete per method.
            for name in ALL_MODELS:
                base = STUDY_ROOT/f"fold_{split['fold']}"/name
                print(f"START fold={split['fold']} model={name}", flush=True)
                write_json(STUDY_ROOT/"status.json", {"state": "running", "fold": split["fold"], "model": name})
                candidates = []
                for index, params in enumerate(SEARCH[name]):
                    folder = base/f"candidate_{index}"
                    result = train_candidate(name, train, val, params, config["search_seed"], config, folder)
                    candidates.append((result["validation"]["subject_mean_balanced_accuracy"], index, folder, result))
                _, best_index, checkpoint, selection = max(candidates, key=lambda r: (r[0], -r[1]))
                write_json(base/"selected.json", {"candidate": best_index, "params": SEARCH[name][best_index],
                                                 "inner_score": selection["validation"]["subject_mean_balanced_accuracy"]})
                for seed in seeds_for(name, config):
                    if seed != config["search_seed"]:
                        checkpoint = base/f"seed_{seed}"
                        train_candidate(name, train, val, SEARCH[name][best_index], seed, config, checkpoint)
                    else:
                        checkpoint = base/f"candidate_{best_index}"
                    outer = pool.load(split["outer"])
                    outcome = evaluate(name, checkpoint, outer, config, base/f"outer_seed_{seed}",
                                       {"fold": split["fold"], "group": "E1", "selection": "inner_only"})
                    print(f"OUTER fold={split['fold']} {name} seed={seed} BA={outcome['subject_mean_balanced_accuracy']:.4f}", flush=True)
                    del outer
            del train, val
    write_json(STUDY_ROOT/"status.json", {"state": "completed_requested_folds", "folds": [f["fold"] for f in partition],
                                         "test_evaluated": False})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        write_json(STUDY_ROOT/"failure.json", {"traceback": traceback.format_exc()})
        raise
