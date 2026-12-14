"""Freeze all ten methods, refit development data, then open the holdout once.

No choices in this module depend on holdout performance. Evaluation is a
terminal stage: it cannot run until all required development groups and all
final model fits have completed.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from collections import Counter
import json
import time
import warnings
from pathlib import Path
import joblib
import mne
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from experiments.data import ROOT, CACHE, MANIFEST, file_hash, write_json
from experiments.models import ALL_MODELS, NEURAL, fit_channel_scaler
from experiments.run import seed_all, save_predictions, metrics
from experiments.study_models import SEARCH, neural, classical
from experiments.study_data import DataPool
from experiments.study import STUDY_ROOT, input_for, infer_classical, infer_gpu, SOURCE_NAMES

FINAL=ROOT/"runs/final_v1"
SEEDS=[17,42,73,101,137]
EXPECTED={"E1":110,"E2":20,"E3":40,"E4":16,"E5":24,"E6":80}


def freeze():
    from experiments.study_report import records, summarize
    development_records=records()
    counts={group:sum(r["group"]==group for r in development_records) for group in EXPECTED}
    assert counts==EXPECTED, "All registered development experiments must finish before freeze"
    config=json.loads((ROOT/"configs/study.json").read_text(encoding="utf-8"))
    original=json.loads(MANIFEST.read_text(encoding="utf-8"))
    models={}
    for name in ALL_MODELS:
        selections=[json.loads((STUDY_ROOT/f"fold_{fold}/{name}/selected.json").read_text(encoding="utf-8")) for fold in range(5)]
        votes=Counter(s["candidate"] for s in selections)
        chosen=max(votes,key=lambda index:(votes[index],-index))
        epochs=[]
        for fold,s in enumerate(selections):
            if s["candidate"]!=chosen:
                continue
            base=STUDY_ROOT/f"fold_{fold}"/name
            for seed in config["seeds"] if name in NEURAL else []:
                path=base/(f"candidate_{chosen}" if seed==config["search_seed"] else f"seed_{seed}")/"selection.json"
                epochs.append(json.loads(path.read_text(encoding="utf-8"))["best_epoch"])
        models[name]={"params":SEARCH[name][chosen],"candidate":chosen,"votes":dict(votes),
                      "epochs":int(np.round(np.median(epochs))) if epochs else None,
                      "seeds":SEEDS if name in NEURAL or name=="random_forest" else [17]}
    development_scores={name:summarize([r for r in development_records if r["group"]=="E1" and r["model"]==name])["subject_mean_ba"] for name in ALL_MODELS}
    primary=max(ALL_MODELS,key=lambda name:development_scores[name])
    record={"schema":1,"selection_rule":"modal inner-selected candidate across folds; tie=min candidate index; epochs=median inner-selected epochs of matching candidate",
            "primary_model_selected_on_development":primary,"representative_seed_selected_before_test":17,
            "development_scores_used_for_primary":development_scores,
            "models":models,"config":config,"development_subjects":sorted(original["train"]+original["val"]),
            "test_subjects":original["test"],"completed_development_evaluations":counts,
            "source_hashes":{n:file_hash(ROOT/"experiments"/n) for n in (*SOURCE_NAMES,"final_evaluation.py")},
            "study_registration_sha256":file_hash(STUDY_ROOT/"registration.json"),
            "ablation_registration_sha256":file_hash(STUDY_ROOT/"ablations_registration.json"),
            "data_audit_sha256":file_hash(ROOT/"reports/data_audit.json"),
            "test_scores_used_for_selection":False,"input":"baseline 64 channels, 0-3 s, fixed 4-40 Hz offline filter"}
    record=json.loads(json.dumps(record))
    path=FINAL/"freeze.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8"))==record,"Frozen protocol changed"
    else:
        write_json(path,record)
    return record


def fit_final_neural(name,train,spec,seed,config,folder):
    seed_all(seed,config["threads"])
    mean,std=fit_channel_scaler(train["X"])
    np.savez(folder/"scaler.npz",mean=mean,std=std)
    x=torch.from_numpy(np.ascontiguousarray((train["X"]-mean)/std)).cuda()
    y=torch.from_numpy(train["y"]).cuda()
    model=neural(name,x.shape[1],x.shape[2],spec["params"]).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=spec["params"]["lr"],weight_decay=config["weight_decay"])
    counts=np.bincount(train["y"],minlength=2)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(2*counts),device="cuda",dtype=torch.float32))
    generator=torch.Generator().manual_seed(seed)
    history=[]
    for epoch in range(1,spec["epochs"]+1):
        model.train(); total_loss=0.; correct=0
        order=torch.randperm(len(x),generator=generator).cuda()
        for indices in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[indices]); loss=criterion(logits,y[indices])
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite final training loss")
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if hasattr(model,"constrain"): model.constrain()
            total_loss+=float(loss.detach())*len(indices)
            correct+=int((logits.argmax(1)==y[indices]).sum())
        history.append({"epoch":epoch,"train_loss":total_loss/len(y),"train_accuracy":correct/len(y)})
        write_json(folder/"history.json",history)
        if epoch%10==0: print(f"FINAL FIT {name} seed={seed} epoch={epoch}/{spec['epochs']}",flush=True)
    torch.save(model.state_dict(),folder/"weights.pt")
    parameters=sum(p.numel() for p in model.parameters())
    del model,optimizer,x,y
    torch.cuda.empty_cache()
    return parameters


def train_all(record):
    if (FINAL/"test_opened.json").exists():
        assert all((FINAL/name/f"seed_{seed}/fit_complete.json").exists()
                   for name,spec in record["models"].items() for seed in spec["seeds"]), "Cannot retrain after opening holdout"
        return
    config=record["config"]
    train=DataPool().load(record["development_subjects"])
    for name,spec in record["models"].items():
        for seed in spec["seeds"]:
            folder=FINAL/name/f"seed_{seed}"; folder.mkdir(parents=True,exist_ok=True)
            if (folder/"fit_complete.json").exists(): continue
            seed_all(seed,config["threads"])
            print(f"FINAL TRAIN {name} seed={seed}; no test loaded",flush=True)
            started=time.perf_counter(); observed=[]
            if name in NEURAL:
                parameters=fit_final_neural(name,train,spec,seed,config,folder)
            else:
                model=classical(name,spec["params"],seed)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(input_for(name,train),train["y"])
                observed=sorted(set(str(w.message) for w in caught))
                joblib.dump(model,folder/"pipeline.joblib"); parameters=None
            write_json(folder/"fit_complete.json",{"model":name,"seed":seed,"train_seconds":time.perf_counter()-started,
                                                   "trainable_parameters":parameters,"n_train":len(train["y"]),
                                                   "freeze_sha256":file_hash(FINAL/"freeze.json"),"warnings":observed,
                                                   "test_loaded":False})
    write_json(FINAL/"all_training_complete.json",{"count":sum(len(s["seeds"]) for s in record["models"].values()),
                                                   "freeze_sha256":file_hash(FINAL/"freeze.json"),"test_loaded":False})


def load_terminal_holdout(record):
    assert (FINAL/"all_training_complete.json").exists(),"Fit all frozen methods before opening holdout"
    for name,spec in record["models"].items():
        for seed in spec["seeds"]:
            fitted=json.loads((FINAL/name/f"seed_{seed}/fit_complete.json").read_text(encoding="utf-8"))
            assert fitted["freeze_sha256"]==file_hash(FINAL/"freeze.json")
    audit=json.loads((ROOT/"reports/data_audit.json").read_text(encoding="utf-8"))
    fields={k:[] for k in ("X","features","y","subjects","runs","trial_ids")}
    assert not set(record["test_subjects"])&set(record["development_subjects"])
    for subject in record["test_subjects"]:
        path=CACHE/f"{subject}.npz"
        assert file_hash(path)==audit["cache_hashes"][path.name]
        with np.load(path,allow_pickle=False) as data:
            assert data["channels"].tolist()==audit["channels"]
            assert np.all(data["subjects"]==subject)
            for key in fields: fields[key].append(data[key])
    output={k:np.concatenate(v) for k,v in fields.items()}
    output["channels"]=audit["channels"]
    return output


def evaluate_all(record):
    data=load_terminal_holdout(record)
    write_json(FINAL/"test_opened.json",{"test_is_no_longer_blind":True,"freeze_sha256":file_hash(FINAL/"freeze.json"),
                                         "subjects":len(record["test_subjects"]),"trials":len(data["y"]),
                                         "policy":"terminal evaluation; no further selection based on these scores"})
    results=[]
    for name,spec in record["models"].items():
        for seed in spec["seeds"]:
            folder=FINAL/name/f"seed_{seed}"
            if (folder/"test_metrics.json").exists():
                results.append(json.loads((folder/"test_metrics.json").read_text(encoding="utf-8"))); continue
            if name in NEURAL:
                model=neural(name,data["X"].shape[1],data["X"].shape[2],spec["params"]).cuda()
                model.load_state_dict(torch.load(folder/"weights.pt",weights_only=True,map_location="cuda"))
                with np.load(folder/"scaler.npz") as scaler:
                    x=torch.from_numpy(np.ascontiguousarray((data["X"]-scaler["mean"])/scaler["std"])).cuda()
                score=infer_gpu(model,x,record["config"]["batch_size"])
                pred=(score>=.5).astype(np.int64)
                del model,x; torch.cuda.empty_cache()
            else:
                score,pred=infer_classical(joblib.load(folder/"pipeline.joblib"),name,data)
            result=metrics(data["y"],pred,score,data["subjects"])
            result.update(model=name,seed=seed,split="test",group="FINAL",frozen_before_test=True)
            save_predictions(folder,data,pred,score)
            (folder/"validation_predictions.csv").replace(folder/"test_predictions.csv")
            write_json(folder/"test_metrics.json",result); results.append(result)
            print(f"TERMINAL TEST {name} seed={seed} BA={result['subject_mean_balanced_accuracy']:.4f}",flush=True)
    write_json(FINAL/"summary.json",results)
    write_json(FINAL/"status.json",{"state":"completed","evaluations":len(results),"test_is_no_longer_blind":True})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["freeze","train","evaluate","all"],default="all")
    args=parser.parse_args()
    mne.set_log_level("WARNING")
    record=freeze()
    with threadpool_limits(record["config"]["threads"]):
        if args.stage in ("train","all"): train_all(record)
        if args.stage in ("evaluate","all"): evaluate_all(record)


if __name__=="__main__": main()
