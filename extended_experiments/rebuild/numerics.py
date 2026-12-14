"""Recheck neural label changes after reload, without refitting or changing stored predictions."""
import mne
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.run import seed_all
from rebuild.inference import Epochs, Predictor
from rebuild.plan import BATCH, NEURAL, REG, SEEDS, THREADS
from rebuild.replay import OUT, check, digest, read, save


def compare_fold(data, fold, name, checks, modes):
    b = data.load(fold["outer"])
    ids = b["trial_ids"]
    fresh = {}
    for mode in modes:
        device = mode.split("_")[0]
        with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                        allow_tf32=modes[mode]["cudnn_tf32"]):
            predictor = Predictor(name, fold, SEEDS[0], data.channels, device)
            ref, labels, truth = predictor.reference(ids)
            args = b["X"], ids, b["y"]
            scores, pred, info = predictor.compare(*args, batch=BATCH)
            again, repeated, _ = predictor.compare(*args, batch=BATCH)
            check(np.array_equal(scores, again) and np.array_equal(pred, repeated),
                  f"Unstable within device: {name} {fold['key']} {mode}")
            if mode in ("cpu","cuda"):
                original = checks[name, fold["key"], device]
                check(all(info[k] == original[k] for k in info), "Benchmark result changed")
            fresh[mode] = scores
    check(np.array_equal(labels, ref >= .5), "Unexpected neural threshold")
    diff = {mode: np.abs(a-ref) for mode,a in fresh.items()}
    changed = {mode: np.flatnonzero((a>=.5)!=labels).tolist() for mode,a in fresh.items()}
    selected = {i for indices in changed.values() for i in indices}
    selected.update(int(x.argmax()) for x in diff.values() if x.max()>0)
    examples = []
    for i in sorted(selected):
        examples.append(dict(trial=str(ids[i]), truth=int(truth[i]), reference=float(ref[i]),
                             scores={k:float(x[i]) for k,x in fresh.items()},
                             flipped=[k for k,v in changed.items() if i in v]))
    result = {"model":name, "split":fold["key"], "n":len(ids), "examples":examples,
              "comparisons":{m:{"flips":len(changed[m]),"max_abs":float(x.max()),
                                "median_abs":float(np.median(x)),"p99_abs":float(np.quantile(x,.99))}
                             for m,x in diff.items()}}
    print(name,fold["key"],{k:v["flips"] for k,v in result["comparisons"].items()},flush=True)
    return result


def main():
    reg = read(REG)
    bench = read(OUT/"benchmark.json")
    check(bench["design"]==reg["sha256"],"Run benchmark for the current design first")
    checks = {(x["model"],x["split"],x["device"]):x for x in bench["reload_checks"]}
    affected = sorted({n for (n,_,_),row in checks.items() if n in NEURAL and row["label_changes"]})
    modes = {"cpu":{"cudnn_tf32":False}}
    if bench["gpu"]:
        check(torch.cuda.is_available(),"Reproduce the original GPU checks on the same device")
        modes["cuda"] = {"cudnn_tf32":torch.backends.cudnn.allow_tf32}
        if torch.backends.cudnn.allow_tf32:
            modes["cuda_no_tf32"] = {"cudnn_tf32":False}
    mne.set_log_level("WARNING")
    seed_all(SEEDS[0], THREADS)
    folds = [s for s in reg["protocol"]["folds"] if s["repeat"]==0]
    with threadpool_limits(THREADS):
        data = Epochs()
        rows = [compare_fold(data,f,n,checks,modes) for n in affected for f in folds]
    save(OUT/"numerics.json", {"design":reg["sha256"], "benchmark_sha256":digest(OUT/"benchmark.json"),
                              "scope":"All first-repeat folds of neural models with any reload label change",
                              "examples":"Every changed decision and each nonzero largest fold deviation per mode",
                              "seed":SEEDS[0], "batch":BATCH, "threshold":.5, "identical_passes":2,
                              "cuda_matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                              "modes":modes, "folds":rows})


if __name__=="__main__":
    main()
