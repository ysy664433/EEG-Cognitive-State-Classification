"""Single-split ablation screen. Run from project root with python ablation.py."""
from cross_validate import (cfg, MODEL, PARAMS, ROOT, OUTPUT_FILE, samples, read, train,
                            ProcessPoolExecutor, torch, time)
OUT = cfg.OUTPUT / "ablation_screen"
BASE = ROOT / "repeat_01/fold_01/inner_01"
NAMES = {"A0":"full", "A1":"no_log", "A2":"relu_mean", "A3":"channel_mean", "A4":"no_dropout"}

def run(key):
    torch.set_num_threads(6)
    group = read(OUTPUT_FILE)[0]["inner"][0]
    base = read(BASE/"run.json")
    assert base["model"] == MODEL and base["train"] == PARAMS
    assert group["train"] == base["train_ids"] and group["val"] == base["val_ids"]
    out = OUT / (key+"_"+NAMES[key])
    if (out/"run.json").exists():
        return
    if out.exists():
        out.rename(out.with_name(out.name+"_partial_"+str(time.time_ns())))
    cfg.MODEL = dict(MODEL, ablation=key)
    if key == "A4":
        cfg.MODEL["drop_prob"] = 0.
    splits = [samples(group[s])[0] for s in ("train","val")]
    train(None,out,PARAMS.copy(),"braindecode",splits=splits,
          metadata=dict(base["cv"],ablation=key))

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, ["A1","A2","A4","A3"]))
    from tools.plot_ablation import report
    report()
