"""按训练计划执行。每份权重只在它未见过的受试者上评分。"""
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
import json

import numpy as np
from threadpoolctl import threadpool_limits

from models import api
from .metrics import recalls, summarize
from .protocol import BANDS, CONTROLS, OUTPUT
from .signals import Dataset, remove_band
from .train import action, load_or_fit, weight_sources


def evaluate(job, x, indices, data, fitted, folder, scores, aliases=()):
    meta, state = fitted
    # 电极名已在加载时做过大小写和尾点归一化，并核对过顺序。
    pred, score = api._predict(job.model, dict(X=x, channels=meta["channels"]), meta, state)
    if not np.isfinite(score).all():
        raise ValueError(f"{job.path} 的预测得分无效")
    subset = {k: data.trials[k][indices] for k in ("trial_ids", "subjects", "runs", "y")}
    path = folder / "predictions" / job.path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **subset, pred=pred, score=score)

    for person in np.unique(subset["subjects"]):
        mask = subset["subjects"] == person
        value = recalls(subset["y"][mask], pred[mask])
        for condition in (job.condition, *aliases):
            key = job.model, condition, job.split, str(person)
            scores[key][job.seed] = value


def test(job, data, choices, fitted, studies, folder, scores):
    idx, x = data.subset(job.condition, data.folds[job.split]["outer"])
    aliases = []
    if job.model == "fbcsp_svm" and "electrodes" in studies:
        # 原折已经选了两个分量时，复用同一份预测，不另训一份相同的权重。
        if job.config(choices)[0]["components"] == 2:
            aliases.extend(key for key, group in CONTROLS.items() if group == job.condition)
    mask_bands = job.condition == "base" and "bands" in studies
    if mask_bands:
        aliases.append("replay")

    api.seed_all(job.seed, threads=3)
    with threadpool_limits(limits=3):
        evaluate(job, x, idx, data, fitted, folder, scores, aliases)
        if mask_bands:
            for band, limits in BANDS.items():
                masked = remove_band(x, *limits)
                evaluate(replace(job, condition=band), masked, idx, data, fitted, folder, scores)


def run(args, studies, plan, choices):
    sources = weight_sources(plan, args.replay, args.train_base)
    data = Dataset()
    mode = "replay" if args.replay else "train-base" if args.train_base else "run"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = OUTPUT / "reports" / f"{stamp}-{mode}-{args.study}-{args.model}-{args.fold}-{args.seed}"
    folder.mkdir(parents=True)
    settings = dict(mode=mode, studies=studies, model=args.model, fold=args.fold,
                    seed=args.seed, network_device=api.DEVICE, inputs=data.hashes)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"本次输出 {folder}", flush=True)
    scores = defaultdict(dict)
    for number, job in enumerate(plan, 1):
        print(f"[{number}/{len(plan)}] {action(job, sources)} {job.path}", flush=True)
        fitted = load_or_fit(job, data, choices, sources)
        test(job, data, choices, fitted, studies, folder, scores)

    summary = summarize(scores, studies, folder)
    for row in summary:
        print(f"{row['model']:<16} {row['test']:<13} {row['base_ba']:.2%} → "
              f"{row['ba']:.2%}  {100 * row['mean']:+.2f} 个百分点")
    print(f"{len(summary)} 组对照，汇总见 {folder / 'overview.csv'}")
