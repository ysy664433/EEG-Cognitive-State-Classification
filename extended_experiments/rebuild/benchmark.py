"""Measure reload agreement and warm end-to-end classification time from filtered EEG arrays."""
import argparse
import platform
from time import perf_counter_ns

import mne
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.run import seed_all
from rebuild.inference import Predictor, Epochs
from rebuild.plan import STUDY, ALL_MODELS, NEURAL, REG, SEEDS, THREADS
from rebuild.replay import REPLAY, OUT, check, save, read, now
from rebuild.reconcile import csv_save


def batches(n, size, count):
    # Same fixed input order on every device, independent of the model's predictions.
    rng = np.random.default_rng(53142 + size)
    return [rng.choice(n, size=size, replace=False) for _ in range(count)]


def profile(model, x, size, warm=6, repeats=35):
    elapsed = []
    for i,indices in enumerate(batches(len(x),size,repeats+warm)):
        batch = x[indices]
        if model.device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter_ns()
        pred = model(batch)
        if model.device == "cuda":
            torch.cuda.synchronize()
        ms = (perf_counter_ns()-start)*1e-6
        check(pred.shape == (size,) and np.isin(pred,[0,1]).all(), "Invalid benchmark output")
        if i >= warm:
            elapsed.append(ms)
    lo, med, hi = np.percentile(elapsed,[10,50,90])
    return dict(model=model.name, device=model.device, batch=size, warmup=warm, repeats=repeats,
                p10_ms=float(lo), median_ms=float(med), p90_ms=float(hi), trials_per_second=float(size*1000/med),
                parameters=model.meta["parameters"], checkpoint_bytes=model.bytes, samples=elapsed)


def verify(data, folds, devices, *, measure):
    timings, comparisons = [], []
    for i,split in enumerate(folds):
        batch = data.load(split["outer"])
        for name,dev in devices:
            model = Predictor(name,split,SEEDS[0],data.channels,dev)
            _,_,record = model.compare(batch["X"],batch["trial_ids"],batch["y"])
            comparisons.append(dict(model=name,device=dev,split=split["key"],**record))
            print(split["key"],name,dev,record["label_changes"],record["max_score_delta"],flush=True)
            if i == 0 and measure:
                for size in [1,64]:
                    timings.append(profile(model,batch["X"],size))
            del model
    return timings, comparisons


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Check first fold only; writes no report")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, help="Only for preview")
    args = parser.parse_args()
    check(not args.models or args.preview,"Do not save a partial report")
    names = args.models or ALL_MODELS
    reg = read(REG)
    if not args.preview:
        for path in (REPLAY/"progress.json", STUDY/"cpu_progress.json", STUDY/"gpu_progress.json"):
            check(read(path)["state"] == "completed", "Finish training before measuring")
        verification = read(OUT/"verification.json")
        check(verification["state"] == "passed" and verification["design"] == reg["sha256"], "Audit first")
    folds = [row for row in reg["protocol"]["folds"] if row["repeat"] == 0]
    mne.set_log_level("WARNING")
    seed_all(SEEDS[0],THREADS)
    devices = [(name,"cpu") for name in names]
    devices.extend((name,"cuda") for name in names if name in NEURAL and torch.cuda.is_available())
    start = now()
    with threadpool_limits(THREADS):
        timings,checks = verify(Epochs(),folds[:1] if args.preview else folds,devices,measure=not args.preview)
    if args.preview:
        return
    agreement = []
    for name,device in devices:
        parts = [x for x in checks if (x["model"],x["device"]) == (name,device)]
        check(len(parts)==5 and sum(row["n"] for row in parts)==4917, "Incomplete reload evidence")
        agreement.append(dict(model=name,device=device,n=4917,label_changes=sum(x["label_changes"] for x in parts),
                              max_score_delta=max(x["max_score_delta"] for x in parts)))
    check(len(timings)==len(devices)*2, "Missing timings")
    report = {"design":reg["sha256"],"started":start,"finished":now(),"threads":THREADS,
              "system":platform.system(), "cpu":platform.processor(),
              "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "timed_input":"Contiguous in-memory float32 EEG, microvolts, 64 x 480, already filtered",
              "includes":"Welch or spatial transforms, scaling, prediction, device transfer and synchronization",
              "excludes":"Loading files, parsing EDF, filtering and model loading",
              "cohort":"r1f1 s113 for timings, all five r1 folds s113 for agreement",
              "timings":timings, "reload_summary":agreement, "reload_checks":checks}
    save(OUT/"benchmark.json",report)
    csv_save(OUT/"latency.csv",[{k:v for k,v in r.items() if k!="samples"} for r in timings])
    csv_save(OUT/"reload.csv",agreement)
    print("Total labels checked",sum(x["n"] for x in agreement),"changes",sum(x["label_changes"] for x in agreement))


if __name__=="__main__":
    run()
