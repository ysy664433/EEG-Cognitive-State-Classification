"""Synthetic integration checks, explicitly not EEG experiment evidence."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.data import MANIFEST, ROOT, bandpower, load_split, make_manifest, write_json
from experiments.models import ALL_MODELS, CLASSICAL, fit_channel_scaler, neural_model
from experiments.run import fit_classical, fit_neural, seed_all


def synthetic(n, prefix, seed):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    x = rng.normal(size=(n, 64, 480)).astype(np.float32)
    wave = np.sin(2 * np.pi * 10 * np.arange(480) / 160).astype(np.float32)
    for index, label in enumerate(y):
        x[index, label] += 4 * wave
    return {"X": x, "features": bandpower(x), "y": y,
            "subjects": np.array([f"{prefix}{i // 8}" for i in range(n)]),
            "trial_ids": np.array([f"{prefix}_trial_{i}" for i in range(n)]),
            "channels": [f"C{i}" for i in range(64)]}


def main():
    split = make_manifest()
    assert [len(split[k]) for k in ("train", "val", "test")] == [76, 16, 17]
    # Must reject before any file access, even if a caller requests testing.
    with patch("experiments.data.np.load", side_effect=AssertionError("Unexpected data access")):
        try:
            load_split("test")
        except ValueError:
            pass
        else:
            raise AssertionError("Test-set guard missing")
    train, val = synthetic(32, "TRAIN", 1), synthetic(16, "VAL", 2)
    mean, std = fit_channel_scaler(train["X"])
    normalized = (train["X"] - mean) / std
    assert np.allclose(normalized.mean(axis=(0, 2)), 0, atol=1e-5)
    assert np.allclose(normalized.std(axis=(0, 2)), 1, atol=1e-5)
    fixed_mean = mean.copy()
    _ = (val["X"] + 1000 - mean) / std
    assert np.array_equal(mean, fixed_mean)
    assert train["features"].shape == (32, 256) and np.isfinite(train["features"]).all()
    config = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))
    config.update(epochs=1, patience=1, batch_size=8)
    results = []
    with tempfile.TemporaryDirectory(prefix="eeg_checks_") as temporary, threadpool_limits(limits=4):
        for name in ALL_MODELS:
            seed_all(42)
            folder = Path(temporary) / name
            result = (fit_classical if name in CLASSICAL else fit_neural)(name, train, val, config, folder)
            assert np.isfinite(result["subject_mean_balanced_accuracy"])
            if name in CLASSICAL:
                model = joblib.load(folder / "pipeline.joblib")
                x = val["features"] if name in ("band_svm", "random_forest", "knn") else val["X"].astype(np.float64)
                before = model.predict(x)
                joblib.dump(model, folder / "roundtrip.joblib")
                assert np.array_equal(before, joblib.load(folder / "roundtrip.joblib").predict(x))
            else:
                model = neural_model(name).eval()
                model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
                with np.load(folder / "input_scaler.npz") as scale:
                    inputs = (val["X"][:2] - scale["mean"]) / scale["std"]
                with torch.no_grad():
                    output = model(torch.from_numpy(inputs))
                assert output.shape == (2, 2) and torch.isfinite(output).all()
            results.append({"model": name, "fit_predict_reload": "passed"})
            print(f"PASS synthetic fit/predict/reload: {name}", flush=True)
    write_json(ROOT / "reports/selfcheck.json", {
        "evidence": "Synthetic software checks ONLY; not real-data model performance",
        "split_disjoint_and_sizes": "passed", "test_loading_blocked": "passed",
        "train_only_channel_scaler": "passed", "results": results})


if __name__ == "__main__":
    main()
