"""02 组跨被试验证。按重复、外层折和内层组保存，重启时跳过已完成的训练。"""
import argparse
import csv
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "6"
import numpy as np
import torch
from sklearn import metrics as m
import config as cfg
import sys
from config import ROOT as MODULE_DIR
sys.path.insert(0, str(MODULE_DIR.parent))  # 团队公共 data/split.py
from data.split import INPUT_DIR, OUTPUT_FILE, partitions
from dataset import check_x, loader
from train import train, run_epoch
from model import build
from predict import Predictor

ROOT = cfg.OUTPUT / "cv_02"
PARAMS = dict(lr=0.0005, batch_size=64, seed=42, epochs=100, patience=15, weight_decay=0.0001)
MODEL = dict(n_chans=64, n_times=480, n_outputs=2, n_filters_time=40,
             filter_time_length=25, n_filters_spat=40, pool_time_length=75,
             pool_time_stride=15, drop_prob=0.5)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def directory(fold):
    return ROOT / f"repeat_{fold['repeat']+1:02}" / f"fold_{fold['fold']+1:02}"


def samples(ids):
    xs, ys, ss = [], [], []
    for sid in ids:
        with np.load(INPUT_DIR / (sid + ".npz"), allow_pickle=False) as d:
            assert set(d["subjects"]) == {sid} and d["fs"] == cfg.SFREQ
            assert list(d["class_names"]) == ["left_fist","right_fist"]
            assert len(d["X"]) == len(d["y"]) == len(d["subjects"])
            xs.append(check_x(d["X"], MODEL))
            ys.append(d["y"].astype(np.int64))
            ss.append(d["subjects"])
    return (np.concatenate(xs), np.concatenate(ys), ids), np.concatenate(ss)


def refit(out, pool, epochs, meta):
    # 依据内层结果确定轮数，使用所有训练池被试重训，不读取外层测试集。
    seed = PARAMS["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (x,y,_), _subjects = samples(pool)
    batches = loader(x,y,PARAMS["batch_size"],shuffle=True)
    net, backend = build(MODEL,"braindecode")
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=PARAMS["lr"],weight_decay=PARAMS["weight_decay"])
    start = time.perf_counter()
    out.mkdir(parents=True)
    with (out/"history.csv").open("w",newline="",encoding="utf-8") as fp:
        log = csv.writer(fp)
        log.writerow(["epoch","train_loss","train_accuracy","train_balanced_accuracy"])
        for epoch in range(1,epochs+1):
            r = run_epoch(net,batches,device,opt)
            log.writerow([epoch,r["loss"],r["accuracy"],r["balanced_accuracy"]])
            fp.flush()
    info = dict(cv=meta,model=MODEL,train=dict(PARAMS,epochs=epochs,patience=None),
                labels=cfg.LABELS,sfreq=cfg.SFREQ,backend=backend,device=device,
                train_ids=pool,train_n=len(x),epochs_run=epochs,training_seconds=time.perf_counter()-start,
                parameters=sum(p.numel() for p in net.parameters()),torch_version=str(torch.__version__))
    torch.save(dict(state=net.state_dict(),info=info),out/"refit.pth")
    write(out/"run.json",info)


def execute(fold, i):
    cfg.MODEL = MODEL.copy()
    inner = i > 0
    stage = f"inner_{i:02}" if inner else "outer_test"
    out = directory(fold) / stage
    meta = dict(config="02", repeat=fold["repeat"]+1, fold=fold["fold"]+1,
                key=fold["key"], stage=stage, inner=i if inner else None)
    if (out/"summary.json").exists():
        return read(out/"summary.json")
    if out.exists() and not (out/"run.json").exists():
        # 保留被中断的日志，重跑该组。
        out.rename(out.with_name(stage+"_incomplete_"+str(time.time_ns())))
    if inner:
        group = fold["inner"][i-1]
        target = group["val"]
        (vx,vy,_), subjects = samples(target)
        if not (out/"run.json").exists():
            tx,_ = samples(group["train"])
            train(None,out,PARAMS.copy(),"braindecode",splits=(tx,(vx,vy,target)),metadata=meta)
            del tx
        weight, prefix = "best.pth","val_"
    else:
        selected = [read(directory(fold)/f"inner_{k:02}"/"summary.json")["epoch"] for k in (1,2,3)]
        epochs = int(np.median(selected))
        meta.update(inner_epochs=selected,rule="median",test_ids=fold["outer"])
        if not (out/"run.json").exists():
            refit(out,fold["pool"],epochs,meta)
        target = fold["outer"]
        (vx,vy,_), subjects = samples(target)
        weight, prefix = "refit.pth",""
    info = read(out/"run.json")
    assert info["cv"] == meta and info["model"] == MODEL and not set(info["train_ids"]) & set(target)
    predictor = Predictor(out/weight)
    pred, prob = predictor.predict(vx)
    scores = dict(accuracy=m.accuracy_score(vy,pred), balanced_accuracy=m.balanced_accuracy_score(vy,pred),
                  precision=m.precision_score(vy,pred,average="macro",zero_division=0),
                  recall=m.recall_score(vy,pred,average="macro",zero_division=0),
                  f1=m.f1_score(vy,pred,average="macro"),roc_auc=m.roc_auc_score(vy,prob[:,1]))
    if inner:
        assert abs(info["best_val_ba"] - scores["balanced_accuracy"]) < 1e-8
    np.savez(out/(prefix+"predictions.npz"),y=vy,pred=pred,prob=prob,subjects=subjects)
    write(out/(prefix+"metrics.json"),scores)
    selected_epoch = info.get("best_epoch",info["epochs_run"])
    label = f"02   /   R{meta['repeat']}  F{meta['fold']}   /   " + (f"Inner {i} validation" if inner else "Outer test")
    label += f"   /   Epoch {selected_epoch}   /   LR 0.0005   B64   D0.5   K25"
    (out/"figure_label.txt").write_text(label,encoding="utf-8")
    from tools import plot
    figs = out/"figures"
    plot.architecture(figs,MODEL)
    plot.history(out,figs,info)
    plot.filters(out,figs,info)
    plot.performance(out,figs,info,validation=inner)
    row = dict(config="02",repeat=meta["repeat"],fold=meta["fold"],stage=stage,
               train_subjects=len(info["train_ids"]),eval_subjects=len(target),
               train_n=info["train_n"],eval_n=len(vy),epoch=selected_epoch,
               epochs_run=info["epochs_run"],**scores,seconds=round(info["training_seconds"],2))
    write(out/"summary.json",row)
    print("DONE", label, scores["balanced_accuracy"],flush=True)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    folds=read(OUTPUT_FILE)
    assert folds==list(partitions([f"S{i:03d}" for i in range(1,110)]))
    ROOT.mkdir(exist_ok=True)
    plan=dict(model=MODEL,train=PARAMS,folds=folds,rule="median of three inner best epochs")
    if (ROOT/"plan.json").exists():
        assert read(ROOT/"plan.json")==plan
    else:
        write(ROOT/"plan.json",plan)
    from concurrent.futures import wait,FIRST_COMPLETED
    # 外层任务仅在该折全部内层验证完成后入队。
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo=[(f,i) for f in folds for i in (1,2,3)]
        pending={}
        completed={f["key"]:0 for f in folds}
        while todo or pending:
            while todo and len(pending)<args.workers:
                f,i=todo.pop(0)
                pending[pool.submit(execute,f,i)]=(f,i)
            for future in wait(pending,return_when=FIRST_COMPLETED).done:
                f,i=pending.pop(future)
                future.result()
                if i:
                    completed[f["key"]]+=1
                    if completed[f["key"]]==3:
                        todo.insert(0,(f,0))


if __name__=="__main__":
    main()
