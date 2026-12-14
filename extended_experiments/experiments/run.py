"""Run the local development comparison. Test evaluation is intentionally absent."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import time
import traceback
import warnings

import joblib
import mne
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from experiments.data import ROOT, MANIFEST, VERSION, file_hash, load_split, write_json
from experiments.models import (ALL_MODELS, CLASSICAL, classical_model, fit_channel_scaler, neural_model)


def seed_all(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def metrics(y, pred, score, subjects):
    per_subject = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        per_subject.append({"subject": str(subject), "n": int(mask.sum()),
                            "balanced_accuracy": float(balanced_accuracy_score(y[mask], pred[mask])),
                            "accuracy": float(accuracy_score(y[mask], pred[mask])),
                            "macro_f1": float(f1_score(y[mask], pred[mask], average="macro", zero_division=0))})
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y, score)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "subject_mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in per_subject])),
            "per_subject": per_subject}


def save_predictions(folder, data, pred, score):
    with (folder / "validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial_id", "subject", "y_true", "y_pred", "right_fist_score"])
        writer.writerows(zip(data["trial_ids"], data["subjects"], data["y"].tolist(), pred.tolist(), score.tolist()))


def fit_classical(name, train, val, config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    key = "features" if name in ("band_svm", "random_forest", "knn") else "X"
    x_train, x_val = train[key], val[key]
    if key == "X":
        x_train, x_val = x_train.astype(np.float64), x_val.astype(np.float64)
    model = classical_model(name, config["seed"])
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        started = time.perf_counter()
        model.fit(x_train, train["y"])
        train_seconds = time.perf_counter() - started
    pred = model.predict(x_val)
    if hasattr(model, "decision_function"):
        score = model.decision_function(x_val)
        score_kind = "decision_function_for_class_1_not_calibrated_probability"
    else:
        score = model.predict_proba(x_val)[:, 1]
        score_kind = "predict_proba_class_1_not_calibration_validated"
    # Warmed, batched label prediction. Includes pipeline transforms, excludes
    # EDF preprocessing and precomputed bandpower. Not an end-to-end latency.
    inference = []
    for _ in range(3):
        started = time.perf_counter()
        model.predict(x_val)
        inference.append(time.perf_counter() - started)
    joblib.dump(model, folder / "pipeline.joblib")
    save_predictions(folder, val, pred, score)
    result = metrics(val["y"], pred, score, val["subjects"])
    result.update({"train_seconds": train_seconds,
                   "inference_ms_per_trial_batched": 1000 * float(np.median(inference)) / len(pred),
                   "score_kind": score_kind, "parameters": model.get_params(deep=False).__repr__(),
                   "trainable_parameters": None, "model_bytes": (folder / "pipeline.joblib").stat().st_size,
                   "warnings": sorted(set(str(w.message) for w in observed))})
    return result


@torch.no_grad()
def predict_neural(model, loader, device):
    model.eval()
    probabilities, losses = [], []
    for x, y in loader:
        logits = model(x.to(device))
        losses.append(float(torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum")))
        probabilities.append(logits.softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities), sum(losses) / len(loader.dataset)


def fit_neural(name, train, val, config, folder):
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["device"])
    started = time.perf_counter()
    mean, std = fit_channel_scaler(train["X"])
    np.savez(folder / "input_scaler.npz", mean=mean, std=std, channels=np.asarray(train["channels"]))
    x_train = np.ascontiguousarray((train["X"] - mean) / std)
    x_val = np.ascontiguousarray((val["X"] - mean) / std)
    training = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(train["y"]))
    validation = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(val["y"]))
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(training, batch_size=config["batch_size"], shuffle=True,
                              num_workers=0, generator=generator)
    val_loader = DataLoader(validation, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    model = neural_model(name, x_train.shape[1], x_train.shape[2]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    counts = np.bincount(train["y"], minlength=2)
    weights = torch.tensor(len(train["y"]) / (2 * counts), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    history, best, best_loss, stale, best_epoch = [], -1.0, float("inf"), 0, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum, correct = 0.0, 0
        epoch_start = time.perf_counter()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {name} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            if hasattr(model, "constrain"):
                model.constrain()
            loss_sum += float(loss.detach()) * len(y)
            correct += int((logits.argmax(1) == y).sum())
        score, val_loss = predict_neural(model, val_loader, device)
        pred = (score >= 0.5).astype(np.int64)
        validation_metrics = metrics(val["y"], pred, score, val["subjects"])
        selection = validation_metrics["subject_mean_balanced_accuracy"]
        row = {"epoch": epoch, "train_loss_weighted": loss_sum / len(training),
               "train_accuracy": correct / len(training), "val_loss_unweighted": val_loss,
               "val_accuracy": validation_metrics["accuracy"], "val_subject_mean_ba": selection,
               "epoch_seconds": time.perf_counter() - epoch_start}
        history.append(row)
        write_json(folder / "history.json", history)
        print(f"{name} epoch={epoch:02d} train_acc={row['train_accuracy']:.3f} val_subject_BA={selection:.3f}", flush=True)
        if selection > best + 1e-9 or (abs(selection - best) <= 1e-9 and val_loss < best_loss):
            best, best_loss, best_epoch, stale = selection, val_loss, epoch, 0
            torch.save(model.state_dict(), folder / "weights.pt")
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    train_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
    score, _ = predict_neural(model, val_loader, device)
    pred = (score >= 0.5).astype(np.int64)
    inference = []
    model.eval()
    # Same inference boundary as conventional pipelines: prediction after
    # reusable input preparation, including host/device copies for neural nets.
    with torch.no_grad():
        for _ in range(3):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_predict = time.perf_counter()
            for x, _ in val_loader:
                model(x.to(device)).argmax(1).cpu()
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference.append(time.perf_counter() - start_predict)
    save_predictions(folder, val, pred, score)
    result = metrics(val["y"], pred, score, val["subjects"])
    result.update({"best_epoch": best_epoch, "epochs_run": len(history), "train_seconds": train_seconds,
                   "inference_ms_per_trial_batched": 1000 * float(np.median(inference)) / len(pred),
                   "score_kind": "softmax_class_1_not_calibration_validated",
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                   "model_bytes": (folder / "weights.pt").stat().st_size,
                   "architecture": str(model), "warnings": []})
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def provenance(config):
    sources = sorted((ROOT / "experiments").glob("*.py"))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", True
    return {"config": config, "commit": commit, "working_tree_dirty": dirty,
            "source_hashes": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sources},
            "split_manifest_sha256": file_hash(MANIFEST),
            "data_audit_sha256": file_hash(ROOT / "reports/data_audit.json"),
            "preprocessing": VERSION,
            "versions": {p: importlib.metadata.version(p) for p in
                         ("numpy", "scipy", "scikit-learn", "mne", "pyriemann", "torch")},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "test_evaluated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot.json")
    parser.add_argument("--run-name", default="pilot_seed42")
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run-name must be one directory name")
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if config.get("test_evaluation") is not False:
        raise ValueError("Test evaluation is not supported by this development runner")
    if any(name not in ALL_MODELS for name in config["models"]):
        raise ValueError("Unknown model")
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    mne.set_log_level("WARNING")
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    evidence = provenance(config)
    if (run / "provenance.json").exists():
        previous = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        for key in ("config", "source_hashes", "split_manifest_sha256", "data_audit_sha256", "versions"):
            if previous[key] != evidence[key]:
                raise ValueError(f"Run inputs changed ({key}); choose a new run-name")
    else:
        write_json(run / "provenance.json", evidence)
        for source in (ROOT / "experiments").glob("*.py"):
            snapshot = run / "source_snapshot" / source.name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(source.read_bytes())
    train, val = load_split("train"), load_split("val")
    assert not set(train["subjects"]) & set(val["subjects"])
    print(f"Train={len(train['y'])}, validation={len(val['y'])}; test set sealed", flush=True)
    results, failures = [], []
    with threadpool_limits(limits=config["cpu_threads"]):
        for name in config["models"]:
            folder = run / name
            folder.mkdir(exist_ok=True)
            if (folder / "metrics.json").exists():
                results.append(json.loads((folder / "metrics.json").read_text(encoding="utf-8")))
                continue
            seed_all(config["seed"], config["cpu_threads"])
            print(f"START {name}", flush=True)
            write_json(run / "status.json", {"state": "running", "current_model": name,
                                             "completed": [r["model"] for r in results], "failures": failures})
            try:
                result = (fit_classical if name in CLASSICAL else fit_neural)(name, train, val, config, folder)
                result.update({"model": name, "seed": config["seed"], "split": "validation",
                               "stage": config["stage"], "n_train": len(train["y"]), "n_val": len(val["y"]),
                               "test_evaluated": False})
                write_json(folder / "metrics.json", result)
                results.append(result)
                print(f"DONE {name}: validation subject BA={result['subject_mean_balanced_accuracy']:.4f}", flush=True)
            except Exception as exc:
                failure = {"model": name, "error": str(exc), "traceback": traceback.format_exc()}
                write_json(folder / "error.json", failure)
                failures.append({"model": name, "error": str(exc)})
                print(f"FAILED {name}: {exc}", flush=True)
    write_json(run / "summary.json", results)
    write_json(run / "status.json", {"state": "failed" if failures else "completed",
                                     "completed": [r["model"] for r in results], "failures": failures,
                                     "test_evaluated": False})
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
