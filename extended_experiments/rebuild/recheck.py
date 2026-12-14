"""Recheck the exact EEGNet fit that spanned a system sleep. Never changes study outputs."""
import argparse

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from rebuild.engine import Epochs
from rebuild.fit import refit, score_job, completed
from rebuild.plan import STUDY, REG, THREADS, jobs, register
from rebuild.replay import WORK, OUT, read, save, check, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",default="r1f1")
    parser.add_argument("--model",default="eegnet")
    parser.add_argument("--condition",default="t1_4")
    parser.add_argument("--seed",type=int,default=113)
    args = parser.parse_args()
    mark = register()
    split = next(s for s in read(REG)["protocol"]["folds"] if s["key"]==args.split)
    check(args.model in ("eegnet","cnn","cnn_lstm","lstm","shallow"),"Only neural checkpoints")
    job = next(j for j in jobs(split,args.model) if j[0]==args.condition and j[2]==args.seed)
    sub = f"{args.split}/{args.model}/{job[0]}/s{job[2]}"
    original = STUDY/sub
    repeat = WORK/"rechecks"/sub
    base = read(original/"fit.json")
    check(completed(original/"fit.json",base["identity"]),"Original fit missing")
    selected = read(STUDY/args.split/args.model/"selection.json")["spec"]
    with threadpool_limits(THREADS):
        data = Epochs()
        spec = refit(data,args.model,split,job,repeat,selected,mark)
        score_job(data,args.model,split,job,repeat,spec)
    other = read(repeat/"fit.json")
    for key in ("identity","shape","parameters","channels","labels_sha256","epochs","n_train"):
        check(base[key]==other[key], "Training setup changed: "+key)
    original_params,new_params = [torch.load(path/"weights.pt",map_location="cpu",weights_only=True)
                                  for path in (original,repeat)]
    check(original_params.keys()==new_params.keys(),"Parameter mismatch")
    parameter_changes = [k for k in original_params if not torch.equal(original_params[k],new_params[k])]
    checks = {}
    for fname in ("scaler.npz","predictions.npz"):
        with np.load(original/fname,allow_pickle=False) as a, np.load(repeat/fname,allow_pickle=False) as b:
            check(set(a.files)==set(b.files),fname)
            checks[fname] = {k:bool(np.array_equal(a[k],b[k])) for k in a.files}
            if fname=="predictions.npz":
                delta = float(np.max(np.abs(a["score"]-b["score"])))
                changes = int((a["pred"]!=b["pred"]).sum())
                n = len(a["truth"])
    result = dict(design=mark,refit=sub,scope="Separate repeat of a sleep-interrupted training job; excluded from study counts.",
                  recorded_seconds=base["seconds"],repeat_seconds=other["seconds"],
                  original_fit_sha256=digest(original/"fit.json"),repeat_fit_sha256=digest(repeat/"fit.json"),
                  training_history_identical=read(original/"history.json")==read(repeat/"history.json"),
                  n_parameter_and_buffer_tensors=len(original_params),changed_tensors=parameter_changes,arrays=checks,
                  trials=n,class_changes=changes,max_abs_score_change=delta)
    save(OUT/("recheck_"+sub.replace("/","_")+".json"),result)
    print("Recheck",sub,n,"trials,",len(parameter_changes),"changed tensors,",changes,"changed labels,",delta)
    check(not parameter_changes and result["training_history_identical"]
          and all(all(v.values()) for v in checks.values()),"Inspect repeat discrepancy")


if __name__=="__main__":
    main()
