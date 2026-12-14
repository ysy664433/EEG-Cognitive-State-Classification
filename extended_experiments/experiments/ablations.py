"""Registered E2-E6 development experiments; all test subjects remain sealed."""
import argparse
import copy
import json
from pathlib import Path
import mne
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.data import ROOT, MANIFEST, file_hash, write_json, bandpower
from experiments.models import NEURAL
from experiments.study import (STUDY_ROOT, register, train_candidate, seeds_for, evaluate, predict_checkpoint, metric_for)
from experiments.study_data import DataPool, MOTOR_CHANNELS
from experiments.study_models import SEARCH
from experiments.run import save_predictions
from experiments.window_data import OUTPUT as WINDOW_CACHE

WINDOWS={"start0_len2":(0,2),"start1_len1":(1,1),"start1_len2":(1,2),"start1_len3":(1,3)}


def tune_evaluate(name,train,val,outer,config,base,metadata,candidates=None,seeds=None):
    candidates=SEARCH[name] if candidates is None else candidates
    scores=[]
    for index,params in enumerate(candidates):
        path=base/f"candidate_{index}"
        result=train_candidate(name,train,val,params,config["search_seed"],config,path)
        scores.append(result["validation"]["subject_mean_balanced_accuracy"])
    chosen=int(np.argmax(scores))
    write_json(base/"selected.json",{"candidate":chosen,"params":candidates[chosen],"inner_score":scores[chosen]})
    for seed in seeds_for(name,config) if seeds is None else seeds:
        checkpoint=base/f"candidate_{chosen}" if seed==config["search_seed"] else base/f"seed_{seed}"
        if seed!=config["search_seed"]:
            train_candidate(name,train,val,candidates[chosen],seed,config,checkpoint)
        result=evaluate(name,checkpoint,outer,config,base/f"outer_seed_{seed}",metadata)
        print(f"ABLATION {base.relative_to(STUDY_ROOT)} seed={seed} BA={result['subject_mean_balanced_accuracy']:.4f}",flush=True)


def inner_split(original):
    # Sensitivity experiments use untouched outer pilot VAL subjects, with
    # selection on a fixed subset of the original TRAIN subjects only.
    from sklearn.model_selection import train_test_split
    train,val=train_test_split(sorted(original["train"]),test_size=0.2,random_state=20261212)
    return sorted(train),sorted(val),sorted(original["val"])


def window_load(subjects,start,length):
    original=json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert set(subjects)<=set(original["train"]+original["val"])
    fields={key:[] for key in ("X","y","subjects","runs","trial_ids")}
    channels=None
    for subject in subjects:
        with np.load(WINDOW_CACHE/f"{subject}.npz") as data:
            if channels is None:
                channels=data["channels"].tolist()
            assert channels==data["channels"].tolist()
            for key in fields:
                fields[key].append(data[key][:,:,start*160:(start+length)*160] if key=="X" else data[key])
    result={key:np.concatenate(value) for key,value in fields.items()}
    result["features"]=np.zeros((len(result["y"]),len(channels)*4),dtype=np.float32)  # unused by CSP/EEGNet
    result["channels"]=channels
    result["variant"]=f"window_start{start}_length{length}_common4s"
    return result


def fixed_evaluate(name,train,val,outer,params,config,base,metadata,seeds):
    for seed in seeds:
        path=base/f"seed_{seed}"
        train_candidate(name,train,val,params,seed,config,path)
        result=evaluate(name,path,outer,config,base/f"outer_seed_{seed}",metadata)
        print(f"SENSITIVITY {base.relative_to(STUDY_ROOT)} seed={seed} BA={result['subject_mean_balanced_accuracy']:.4f}",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--groups",nargs="+",default=["E2","E3","E4","E5","E6"])
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/study.json").read_text(encoding="utf-8"))
    partition=register(config)
    specification={"groups":["E2","E3","E4","E5","E6"],"motor_channels":MOTOR_CHANNELS,
                   "windows":WINDOWS,"data_sizes":[10,20,40,60],"subset_seeds":[17,42,73],
                   "E4_E5_fixed_params":{"csp_svm":{"C":1.0,"components":4},"eegnet":{"lr":.001,"kernel":80}},
                   "E6_noise_snr_db":[20,10],"E6_drop_channels":[1,4],"E6_seed":20261212,
                   "source_hash":file_hash(Path(__file__)),"window_source_hash":file_hash(ROOT/"experiments/window_data.py")}
    registration=STUDY_ROOT/"ablations_registration.json"
    # JSON roundtrip normalizes tuples in the window specification.
    specification=json.loads(json.dumps(specification))
    if registration.exists():
        assert json.loads(registration.read_text(encoding="utf-8"))==specification
    else:
        write_json(registration,specification)
    mne.set_log_level("WARNING")
    pool=DataPool()
    original=json.loads(MANIFEST.read_text(encoding="utf-8"))
    with threadpool_limits(config["threads"]):
        if "E2" in args.groups:
            for fold in partition:
                for band in range(4):
                    train,val,outer=[pool.load(fold[k],drop_band=band) for k in ("train","val","outer")]
                    for data in (train,val,outer): data["variant"]=f"drop_band_{band}"
                    tune_evaluate("band_svm",train,val,outer,config,STUDY_ROOT/f"ablations/E2/drop_{band}/fold_{fold['fold']}",
                                  {"group":"E2","fold":fold["fold"],"condition":f"drop_{band}"})
        if "E3" in args.groups:
            for label,channels in (("motor15",MOTOR_CHANNELS),("central3",["C3","CZ","C4"])):
                for fold in partition:
                    train,val,outer=[pool.load(fold[k],channels=channels) for k in ("train","val","outer")]
                    for data in (train,val,outer): data["variant"]=label
                    for name in ("csp_svm","eegnet"):
                        candidates=SEARCH[name]
                        if name=="csp_svm" and len(channels)==3:
                            candidates=[{"C":c,"components":2} for c in (.1,1.,10.)]
                        tune_evaluate(name,train,val,outer,config,STUDY_ROOT/f"ablations/E3/{label}/fold_{fold['fold']}/{name}",
                                      {"group":"E3","fold":fold["fold"],"condition":label},candidates)
        if "E4" in args.groups:
            train_names,val_names,outer_names=inner_split(original)
            for label,(start,length) in WINDOWS.items():
                train,val,outer=[window_load(names,start,length) for names in (train_names,val_names,outer_names)]
                for name in ("csp_svm","eegnet"):
                    fixed_evaluate(name,train,val,outer,specification["E4_E5_fixed_params"][name],config,
                                   STUDY_ROOT/f"ablations/E4/{label}/{name}",{"group":"E4","condition":label},seeds_for(name,config))
        if "E5" in args.groups:
            train_names,val_names,outer_names=inner_split(original)
            assert len(train_names)==60
            val,outer=pool.load(val_names),pool.load(outer_names)
            for draw_seed in config["seeds"]:
                ordered=np.random.default_rng(draw_seed).permutation(train_names).tolist()
                for count in (10,20,40,60):
                    train=pool.load(ordered[:count]); train["variant"]=f"subset_{count}_draw_{draw_seed}"
                    for name in ("csp_svm","eegnet"):
                        fixed_evaluate(name,train,val,outer,specification["E4_E5_fixed_params"][name],config,
                                       STUDY_ROOT/f"ablations/E5/n{count}_draw{draw_seed}/{name}",
                                       {"group":"E5","condition":f"n{count}","draw_seed":draw_seed},[draw_seed])
        if "E6" in args.groups:
            for fold in partition:
                clean=pool.load(fold["outer"])
                # Same perturbation realization across models and model seeds.
                rng=np.random.default_rng(specification["E6_seed"]+fold["fold"])
                noise=rng.normal(size=clean["X"].shape).astype(np.float32)
                channel_order=np.argsort(rng.random((len(clean["X"]),64)),axis=1)
                rms=np.sqrt(np.mean(clean["X"]**2,axis=-1,keepdims=True))
                for condition in ("noise20","noise10","drop1","drop4"):
                    data=dict(clean); data["X"]=clean["X"].copy()
                    if condition.startswith("noise"):
                        data["X"]+=noise*rms/(10**(int(condition[5:])/20))
                    else:
                        count=int(condition[4:])
                        for i in range(len(data["X"])): data["X"][i,channel_order[i,:count],:]=0
                    for name in ("csp_svm","eegnet"):
                        base=STUDY_ROOT/f"fold_{fold['fold']}"/name
                        for seed in seeds_for(name,config):
                            original_result=json.loads((base/f"outer_seed_{seed}/metrics.json").read_text(encoding="utf-8"))
                            checkpoint=STUDY_ROOT/original_result["checkpoint"]
                            target=STUDY_ROOT/f"ablations/E6/{condition}/fold_{fold['fold']}/{name}/outer_seed_{seed}"
                            evaluate(name,checkpoint,data,config,target,{"group":"E6","condition":condition,"fold":fold["fold"]})
                    print(f"PERTURBATION fold={fold['fold']} condition={condition}",flush=True)
    write_json(STUDY_ROOT/("completed_"+"_".join(args.groups)+".json"),{"groups":args.groups,"state":"completed","test_evaluated":False})


if __name__=="__main__":
    main()
