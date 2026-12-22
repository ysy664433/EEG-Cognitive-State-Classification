"""首轮单因素实验，固定 r1f1 的第一组内层训练/验证被试。"""
import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import config as cfg

DATA = cfg.DATA / "r1f1" / "inner1"
BASE = cfg.OUTPUT / "r1f1_inner1"
ROOT = cfg.OUTPUT / "tuning_round1"
# 每行仅覆盖一个超参数，其他设置继承已经完成的基准实验。
CASES = {
    "00_baseline": {},
    "01_lr_0.0001": {"lr": 0.0001},
    "02_lr_0.0005": {"lr": 0.0005},
    "03_batch_16": {"batch_size": 16},
    "04_batch_32": {"batch_size": 32},
    "05_dropout_0.25": {"drop_prob": 0.25},
    "06_dropout_0.75": {"drop_prob": 0.75},
    "07_kernel_15": {"filter_time_length": 15},
    "08_kernel_50": {"filter_time_length": 50},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(name):
    import numpy as np
    from train import train
    ref = read(BASE / "run.json")
    change = CASES[name]
    # 各子进程在每次训练前完整恢复基准参数，避免上一组设置残留。
    cfg.MODEL = {k: change.get(k, v) for k, v in ref["model"].items()}
    params = {k: change.get(k, v) for k, v in ref["train"].items()}
    out = ROOT / name
    if not out.exists():
        print("Starting", name, flush=True)
        if change:
            train(DATA, out, params, "braindecode")
        else:
            out.mkdir()
            for item in ("best.pth", "run.json", "history.csv"):
                shutil.copy2(BASE / item, out / item)
    if not (out / "run.json").exists():
        raise RuntimeError(f"Incomplete run: {out}. Preserve and rename it before retrying.")
    info = read(out / "run.json")
    assert info["model"] == cfg.MODEL and info["train"] == params
    for key in ("train_ids", "val_ids", "backend", "train_n", "val_n"):
        assert info[key] == ref[key]
    print("Finished", name, info["best_val_ba"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "6"
    import numpy as np
    ref = read(BASE / "run.json")
    assert ref["backend"] == "braindecode"
    assert (ref["train"]["lr"], ref["train"]["batch_size"], ref["model"]["drop_prob"],
            ref["model"]["filter_time_length"]) == (0.001, 64, 0.5, 25)
    fold = read(cfg.DATA / "splits/eegmmidb/binary/nested_cv.json")[0]
    assert fold["key"] == "r1f1"
    for split in ("train", "val"):
        with np.load(DATA / (split + ".npz")) as f:
            assert sorted(set(f["subject_ids"])) == ref[split+"_ids"] == sorted(fold["inner"][0][split])
            assert len(f["y"]) == ref[split+"_n"]
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, CASES))
