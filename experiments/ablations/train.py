"""复用主模型的训练函数。主实验目录和下载的补充包在这里始终只读。"""
from pathlib import Path

import joblib
import torch
from threadpoolctl import threadpool_limits

from models import api
from .protocol import MODELS, OUTPUT, rows
from .signals import digest


def filename(job):
    return "model.pt" if job.model in api.NEURAL else "model.joblib"


def weight_sources(plan, replay=None, train_base=False):
    """开跑前一次查齐输入。未指定来源的任务在 outputs 下拟合或续跑。"""
    sources = {}
    if replay:
        checksums = {row["file"]: row["sha256"] for row in rows("weights.csv")}
    for job in plan:
        if job.condition == "base":
            if train_base:
                continue
            folder = api.folder(job.model, job.split, job.seed)
            if not (folder / filename(job)).is_file():
                raise FileNotFoundError(
                    f"缺少主实验权重 {job.path}。请解压 330 份权重包，或用 --train-base 重新训练基准。"
                )
        elif replay:
            relative = Path(job.study, "runs") / job.path / filename(job)
            weight = replay / relative
            if not weight.is_file():
                raise FileNotFoundError(f"找不到 {relative}。--replay 应指向含 windows 和 electrodes 的目录")
            if digest(weight) != checksums.get(relative.as_posix()):
                raise ValueError(f"补充权重校验失败 {relative}")
            folder = weight.parent
        else:
            continue
        sources[job] = folder
    return sources


def action(job, sources):
    if job in sources:
        return "读取主实验权重" if job.condition == "base" else "读取补充权重"
    if (OUTPUT / "weights" / job.path / filename(job)).is_file():
        return "核对并复用本地权重"
    return "重新训练"


def fit(job, params, epochs, x, y):
    """沿用原折选参和轮数。标准化、CSP 和分类器在本折训练池上重新拟合。"""
    if job.model in api.NEURAL:
        state = api.fit_net(job.model, params, job.seed, x, y, epochs)
        if not all(torch.isfinite(t).all() for t in state["weights"].values()):
            raise ValueError(f"{job.path} 产生了无效的网络参数")
        return state
    with threadpool_limits(limits=4):
        model = api.classical(job.model, params, job.seed).fit(x, y)
    if model.classifier[-1].fit_status_ != 0:
        raise ValueError(f"{job.path} 的 SVM 未收敛")
    return model


def load_or_fit(job, data, choices, sources):
    """仅在参数、人员、电极、训练种子和数据均匹配时续用本地权重。"""
    fold = data.folds[job.split]
    params, epochs = job.config(choices)
    expected = dict(params=params, epochs=epochs, pool=fold["pool"], outer=fold["outer"])
    channels = data.channels(job.condition)
    signature = dict(condition=job.condition, seed=job.seed, model=job.model, inputs=data.hashes)
    folder = sources.get(job, OUTPUT / "weights" / job.path)
    path = folder / filename(job)
    if path.is_file():
        meta, state = api._load(job.model, folder)
        names = [ch.rstrip(".").upper() for ch in meta["channels"]]
        if names != channels or any(meta[k] != v for k, v in expected.items()):
            raise ValueError(f"{job.path} 的电极、分组或超参数不匹配")
        if job not in sources and meta.get("training") != signature:
            raise ValueError(f"{job.path} 与当前实验不符。请先移走该份本地权重。")
        return meta, state
    if job in sources:
        raise FileNotFoundError(f"输入权重缺失 {job.path}")

    idx, x = data.subset(job.condition, fold["pool"])
    state = fit(job, params, epochs, x, data.trials["y"][idx])
    meta = dict(**expected, channels=channels, classes=["left", "right"], training=signature)
    folder.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    if job.model in api.NEURAL:
        torch.save((meta, state), temp)
    else:
        joblib.dump((meta, state), temp)
    temp.replace(path)
    return meta, state
