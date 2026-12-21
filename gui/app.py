"""EEGMMIDB 试次回放。启动目录为仓库根目录。"""
from functools import lru_cache
import json
from threading import Lock
from pathlib import Path
from time import perf_counter
from typing import Literal

import mne
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from models import api

app = FastAPI()
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=2)
folds = {subject: key for key, fold in api.folds().items() if fold["repeat"] == 0
         for subject in fold["outer"] if (api.INPUT_DIR / f"{subject}.npz").is_file()}
montage = mne.channels.make_standard_montage("standard_1005")
positions = {name.upper(): xyz for name, xyz in montage.get_positions()["ch_pos"].items()}


@lru_cache(maxsize=3)
def data(subject):
    if subject not in folds:
        raise HTTPException(404, "找不到受试者数据")
    with np.load(api.INPUT_DIR / f"{subject}.npz") as d:
        return d["X"], d["y"], d["runs"], d["channels"].tolist(), int(d["fs"])


@app.get("/api/subjects")
def subjects():
    return sorted(folds)


@app.get("/api/session/{subject}")
def session(subject: str):
    x, _, runs, channels, fs = data(subject)
    names = [name.strip(".").upper() for name in channels]
    # 将标准电极坐标沿球面投影到俯视平面，前额朝上。
    xyz = np.array([positions[name] for name in names])
    xyz -= (xyz.min(0) + xyz.max(0)) / 2
    xy = xyz[:, :2]
    radius = np.linalg.norm(xy, axis=1)
    angle = np.arctan2(radius, xyz[:, 2])
    points = xy * (angle / angle.max() / np.maximum(radius, 1e-9))[:, None]
    return dict(names=names, points=points.tolist(), fs=fs, samples=x.shape[-1],
                fold=folds[subject], runs=runs.tolist())


@app.get("/api/signal/{subject}/{index}")
def signal(subject: str, index: int, include_wave: bool = True):
    x, _, _, _, fs = data(subject)
    trial = x[index].astype(float)
    # 每 250 ms 取一次最近一秒的频谱，不跨试次。
    frames = []
    for end in range(fs, trial.shape[-1] + 1, fs // 4):
        psd, hz = mne.time_frequency.psd_array_welch(
            trial[:, end-fs:end], sfreq=fs, fmin=4, fmax=40, n_fft=fs, verbose=False)
        def db(values):
            return (10 * np.log10(np.maximum(values, 1e-12))).round(2).tolist()
        bands = [db(psd[:, (hz >= lo) & (hz < hi)].sum(axis=1))
                 for lo, hi in [(8, 13), (13, 30), (4, 41)]]
        frames.append(dict(end=end, bands=bands, spectrum=db(psd.mean(axis=0))))
    return dict(wave=trial.round(3).tolist() if include_wave else None, frames=frames)


@lru_cache(maxsize=48)
def packet(subject, index, initial=False):
    """小端 uint32 头长度 + JSON 元数据 + 各通道 int16 波形。"""
    x = data(subject)[0][index].astype(float)
    scale = np.maximum(np.abs(x).max(axis=1), 1e-6) / 32767
    wave = np.rint(x / scale[:, None]).astype("<i2")
    header = dict(scale=scale.tolist(), frames=signal(subject, index, False)["frames"])
    if initial:
        header.update(subjects=subjects(), session=session(subject))
    info = json.dumps(header, separators=(",", ":")).encode()
    return len(info).to_bytes(4, "little") + info + wave.tobytes()


@app.get("/api/start")
def start(subject: str | None = None):
    if not folds:
        raise HTTPException(404, "没有匹配的受试者数据")
    return Response(packet(subject or min(folds), 0, True), media_type="application/octet-stream")


@app.get("/api/wave/{subject}/{index}")
def wave(subject: str, index: int):
    return Response(packet(subject, index), media_type="application/octet-stream")


model_lock = Lock()


@lru_cache(maxsize=15)
def predictor(name, key):
    """只缓存模型及训练集归一化参数，每个试次仍现场推理。"""
    meta, model = api._load(name, api.folder(name, key, 113))
    if name not in api.NEURAL:
        return lambda batch: api._predict(name, batch, meta, model)
    net = api.neural(name, *model["shape"], meta["params"])
    net.load_state_dict(model["weights"])
    net.to(api.DEVICE).eval()
    mean, std = model["mean"].numpy(), model["std"].numpy()

    def run(batch):
        order = [batch["channels"].index(c) for c in meta["channels"]]
        x = api.inputs(name, batch)[:, order, :]
        scores = api.infer(net, api.tensor(x, mean, std))
        return (scores >= .5).astype(int), scores
    return run


@app.get("/api/predict/{subject}/{index}")
def predict(subject: str, index: int, model: Literal["shallow", "eegnet", "fbcsp_svm", "all"]):
    x, y, _, channels, _ = data(subject)
    results = []
    for name in (["shallow", "eegnet", "fbcsp_svm"] if model == "all" else [model]):
        start = perf_counter()
        try:
            with model_lock:
                run = predictor(name, folds[subject])
            label, score = run({"X": x[index][None], "channels": channels})
        except FileNotFoundError as exc:
            raise HTTPException(503, str(exc)) from exc
        results.append(dict(name=name, label=int(label[0]), score=float(score[0]),
                            ms=round((perf_counter() - start) * 1000, 1)))
    return dict(truth=int(y[index]), results=results)


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
