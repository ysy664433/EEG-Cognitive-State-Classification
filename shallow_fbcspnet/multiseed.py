"""Five independent initializations on the fixed 02 validation split."""
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "6"
from tune import DATA, ROOT, read, cfg

OUT = cfg.OUTPUT / "multiseed_02"
SEEDS = (42, 43, 44, 45, 46)


def run(seed):
    import torch
    from train import train
    from dataset import read_split
    torch.set_num_threads(6)
    ref = read(ROOT / "02_lr_0.0005/run.json")
    cfg.MODEL = ref["model"].copy()
    params = dict(ref["train"], seed=seed)
    folder = OUT / f"seed_{seed}"
    if not (folder / "run.json").exists():
        splits = []
        for key in ("train", "val"):
            x, y, ids = read_split(DATA, key, cfg.MODEL)
            if ids != ref[key+"_ids"] or len(y) != ref[key+"_n"]:
                raise ValueError("Split differs from 02")
            splits.append((x,y,ids))
        if folder.exists():
            folder.rename(OUT / f"partial_{seed}_{time.time_ns()}")
        train(None, folder, params, ref["backend"], splits=splits)
    info = read(folder / "run.json")
    for key in ("train_ids","val_ids","model","backend","sfreq","labels","train_n","val_n"):
        if info[key] != ref[key]:
            raise ValueError(key)
    if info["train"] != params:
        raise ValueError("Unexpected training settings")
    print("DONE", seed, info["best_val_ba"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, SEEDS))
    from tools.plot_multiseed import report
    report(OUT, SEEDS)
