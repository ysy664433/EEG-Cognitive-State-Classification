"""按外层划分运行。所有输入权重只读，模型训练和推理输出保存在本实验的 outputs 下。"""
import csv
import hashlib
import json
from itertools import groupby

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data.split import INPUT_DIR
from models import api
from experiments.ablations.protocol import electrodes, rows, selections
from experiments.ablations.signals import digest, first_round
from experiments.ablations.train import fit as fit_core
from . import features
from .check import overview, verified_counts
from .protocol import DATA, MODELS, OUTPUT


def dataset(folder):
    """读取项目已有的 0–3 秒试次。数据内容、标签顺序、通道和人员都应与主实验一致。"""
    people = sorted({r["subject"] for r in rows("main/roles.csv")})
    channels = electrodes()["base"]
    hashes = json.loads((DATA / "input.json").read_text(encoding="utf-8"))
    x = np.empty((4917, 64, 480), dtype=np.float32)
    subjects, y = [], []
    labels = hashlib.sha256()
    for who in people:
        path = folder / f"{who}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {path.name}，请先预处理数据或指定 --subjects")
        with np.load(path, allow_pickle=False) as z:
            names = [str(c).upper().rstrip(".") for c in z["channels"]]
            a, b, runs = z["X"], z["y"], z["runs"]
            if (names != channels or a.shape != (len(b), 64, 480) or int(z["fs"]) != 160
                    or z["class_names"].tolist() != ["left_fist", "right_fist"]
                    or z["subjects"].tolist() != [who] * len(b)):
                raise ValueError(f"{who} 的输入与主实验不匹配")
            x[len(y):len(y) + len(b)] = a
            for run, label in zip(runs, b, strict=True):
                labels.update(f"{who},{int(run)},{int(label)}\n".encode("ascii"))
            subjects.extend([who] * len(b))
            y.extend(b)
    if (len(y) != len(x) or hashes["labels"] != labels.hexdigest()
            or hashes["signal"] != hashlib.sha256(memoryview(x)).hexdigest()):
        raise ValueError("0–3 秒信号或试次顺序变化，不能与保存的成绩配对")
    return x, np.asarray(y), np.asarray(subjects), first_round(people), channels


def sources(plan, models, replay):
    """可直接用原始 430 份整包，或将主实验权重与单独的 395 份新增权重配合使用。"""
    index = {r["file"]: r["sha256"] for r in rows("internal/weights.csv")}
    files = {}
    for job in plan:
        key = job.file.as_posix()
        if job.condition == "base":
            if models is None and replay and (replay / "inputs/baseline").is_dir():
                path = replay / "inputs/baseline" / job.file
            else:
                path = (models or api.ROOT) / api.model_dir(job.model) / "weights" / job.split / f"s{job.seed}" / job.file.name
        elif replay:
            root = replay / "work" if (replay / "work/weights").is_dir() else replay
            path = root / "weights" / job.file
        else:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {key}，请检查 --models 或 --replay 的目录层级")
        if digest(path) != index.get(key):
            raise ValueError(f"文件与内部消融权重索引不匹配 {key}")
        files[job] = path
    return files


def fit(job, meta, x, y):
    if job.model == "fbcsp_svm":
        return features.fit(job, meta["params"], x, y)
    params = dict(meta["params"], ablation=job.condition)
    return fit_core(job, params, meta["epochs"], x, y)


def load_or_fit(job, files, split, channels, params, epochs, train):
    original = job in files
    path = files.get(job, OUTPUT / "weights" / job.file)
    expected = dict(pool=split["pool"], outer=split["outer"], params=params, epochs=epochs)
    if job.condition != "base":
        expected.update(model=job.model, condition=job.condition, seed=job.seed)
    if path.exists():
        meta, state = api._load(job.model, path.parent)
        names = [ch.upper().rstrip(".") for ch in meta["channels"]]
        if names != channels or any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{job.path} 与当前划分、通道或模型配置不一致")
        if not original and meta.get("source") != digest(DATA / "input.json"):
            raise ValueError(f"{job.path} 的数据与当前重训任务不一致")
        if job.model == "fbcsp_svm" and job.condition != "base":
            if state["options"] != features.setup(params, job.condition):
                raise ValueError(f"{job.path} 投影设置不匹配")
        return meta, state
    if original or job.condition == "base" or train is None:
        raise FileNotFoundError(job.file.as_posix())
    meta = dict(**expected, channels=channels, source=digest(DATA / "input.json"))
    state = fit(job, meta, *train)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    if job.model == "fbcsp_svm":
        joblib.dump((meta, state), tmp)
    else:
        torch.save((meta, state), tmp)
    tmp.replace(path)
    return meta, state


def predict(job, meta, state, x):
    api.seed_all(job.seed)
    if job.condition == "base":
        return api._predict(job.model, {"X": x}, meta, state)
    if job.model == "fbcsp_svm":
        return features.predict(state, x)
    modified = dict(meta, params=dict(meta["params"], ablation=job.condition))
    return api._predict(job.model, {"X": x}, modified, state)


def run(plan, subjects, models, replay, subset=None):
    files = sources(plan, models, replay)
    x, y, people, folds, channels = dataset(subjects or INPUT_DIR)
    choices = selections()
    output = OUTPUT / ("replay" if replay else "fit")
    if subset:
        output = output / "subsets" / subset
    total = done = 0
    counts = []
    with threadpool_limits(limits=4):
        for key, tasks in groupby(plan, key=lambda j: j.split):
            split = folds[key]
            test = np.flatnonzero(np.isin(people, split["outer"]))
            tx, ty, who = x[test], y[test], people[test]
            train = None
            if replay is None:
                mask = np.isin(people, split["pool"])
                if mask[test].any() or mask.sum() + len(test) != len(y):
                    raise ValueError("训练和留出人员未分离")
                train = (x[mask], y[mask])
            for job in tasks:
                params, epochs = choices[key, MODELS[job.model]]
                done += 1
                print(f"{done}/{len(plan)} {job.path}", flush=True)
                meta, state = load_or_fit(job, files, split, channels, params, epochs, train)
                with torch.no_grad():
                    pred, score = predict(job, meta, state, tx)
                if not np.isfinite(score).all() or score.shape != ty.shape:
                    raise ValueError(f"{job.path} 测试分数异常")
                dest = output / job.path
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / "predictions.npz", index=test, subject=who, y=ty, pred=pred, score=score)
                total += len(test)
                for person in split["outer"]:
                    select = who == person
                    cm = np.bincount(2 * ty[select] + pred[select], minlength=4)
                    counts.append([job.model, job.condition, key, job.seed, person, *cm])
                del state
    with (output / "counts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("model condition split seed subject tn fp fn tp".split())
        writer.writerows(counts)
    report = overview(verified_counts(output / "counts.csv", plan))
    report.to_csv(output / "overview.csv", index=False, encoding="utf-8-sig")
    for r in report.itertuples():
        if r.condition != "base":
            print(f"{r.model} {r.condition}   {r.base_ba:.2%} → {r.ba:.2%}   {100*r.delta:+.2f} 个百分点")
    print(f"{len(plan)} 份模型，{total:,} 条预测，逐人计数和本次汇总保存在 {output}")
