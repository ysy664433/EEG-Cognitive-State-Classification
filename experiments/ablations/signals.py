"""从同一条 EDF 记录生成各个时间窗，在测试阶段单独处理频带。"""
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from data.preprocess import FS, RUNS
from data.split import partitions
from .protocol import CONTROLS, FOLDS, OUTPUT, WINDOWS, electrodes, rows

CACHE = OUTPUT / "data"
FILTER = butter(4, [4, 40], btype="bandpass", fs=FS, output="sos")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_trials(path, channels):
    """三秒窗在整段滤波后截取。一秒窗先截原始信号，避免提示后信号进入提示前。"""
    with mne.io.read_raw_edf(path, preload=True, verbose="ERROR") as raw:
        raw.pick("eeg")
        hz = int(raw.info["sfreq"])
        if hz not in (128, 160) or hz != raw.info["sfreq"]:
            raise ValueError(f"{path.name} 的采样率未经验证")
        names = [name.rstrip(".").upper() for name in raw.ch_names]
        if len(names) != len(channels) or set(names) != set(channels):
            raise ValueError(f"{path.name} 的电极名单不匹配")
        order = [names.index(ch) for ch in channels]
        native = raw.get_data()[order] * 1e6
        cues = [(i, a["onset"] - raw.first_time, a["duration"], a["description"])
                for i, a in enumerate(raw.annotations) if a["description"] in ("T1", "T2")]
        if hz != FS:
            raw.resample(FS, verbose="ERROR")
        long = sosfiltfilt(FILTER, raw.get_data()[order] * 1e6, axis=-1)

    for i, onset, duration, label in cues:
        first = round(onset * FS)
        if duration < 3 or first < 0 or first + 3 * FS > long.shape[1]:
            continue  # 与主实验使用相同的纳入规则
        trial = f"{path.stem[:4]}_{path.stem[4:]}_E{i:03d}"
        if duration < 4 or first + 4 * FS > long.shape[1]:
            raise ValueError(f"{trial} 缺少完整的 1–4 秒窗，不能做配对比较")
        windows = {}
        for name, (start, stop) in WINDOWS.items():
            if stop - start == 3:
                block = long[:, first + start * FS:first + stop * FS]
            else:
                begin = round((onset + start) * hz)
                if begin < 0 or begin + hz > native.shape[1]:
                    raise ValueError(f"{trial} 缺少 {name} 的完整一秒")
                block = native[:, begin:begin + hz]
                if hz != FS:
                    block = resample_poly(block, FS, hz, axis=-1)
                block = sosfiltfilt(FILTER, block, axis=-1)
            windows[name] = block.astype(np.float32)
        yield trial, int(label == "T2"), windows


def prepare(raw_dir):
    """逐记录写入磁盘，完整处理后才标记可用。训练时按条件和折读取。"""
    people = {r["subject"]: int(r["trials"]) for r in rows("main/roles.csv")
              if r["split"] == "r1f1"}
    channels = electrodes()["base"]
    total = sum(people.values())
    paths = {(p, r): Path(raw_dir) / p / f"{p}R{r:02d}.edf" for p in sorted(people) for r in RUNS}
    missing = [p for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少 {len(missing)} 份 EDF，例如 {missing[0].name}。请运行 python data/download.py")
    if (CACHE / "ready.json").exists():
        raise FileExistsError(f"{CACHE} 已准备好。要重建请先移走这个缓存目录。")

    CACHE.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.lib.format.open_memmap(CACHE / f"{key}.npy", mode="w+", dtype=np.float32,
                                             shape=(total, len(channels), round((end - start) * FS)))
              for key, (start, end) in WINDOWS.items()}
    ids, subjects, labels, runs = [], [], [], []
    for number, person in enumerate(sorted(people), 1):
        before = len(ids)
        for run in RUNS:
            for trial, label, windows in record_trials(paths[person, run], channels):
                if len(ids) - before >= people[person]:
                    raise ValueError(f"{person} 的试次数超过主实验记录")
                for key, wave in windows.items():
                    if not np.isfinite(wave).all():
                        raise ValueError(f"{trial} 的 {key} 含无效数值")
                    arrays[key][len(ids)] = wave
                ids.append(trial)
                subjects.append(person)
                labels.append(label)
                runs.append(run)
        if len(ids) - before != people[person]:
            raise ValueError(f"{person} 试次数与主实验不符")
        if number % 10 == 0 or number == len(people):
            print(f"已处理 {number}/{len(people)} 人，{len(ids)} 个试次", flush=True)
    if len(set(ids)) != total or np.bincount(labels).tolist() != [2479, 2438]:
        raise ValueError("试次编号或左右手标签数量与主实验不符")
    for array in arrays.values():
        array.flush()
    np.savez(CACHE / "trials.npz", trial_ids=ids, subjects=subjects, y=labels, runs=runs,
             channels=channels)
    files = ["trials.npz", *(f"{key}.npy" for key in WINDOWS)]
    manifest = {name: digest(CACHE / name) for name in files}
    (CACHE / "ready.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def first_round(subjects):
    """重新按人划分，逐折核对主实验的训练池和测试名单。"""
    people = sorted(set(subjects))
    folds = {f["key"]: f for f in partitions(people) if f["key"] in FOLDS}
    published = rows("main/roles.csv")
    for key in FOLDS:
        fold = folds[key]
        for group, role in (("pool", "pool"), ("outer", "test")):
            expected = sorted(r["subject"] for r in published
                              if r["split"] == key and r["outer"] == role)
            if fold[group] != expected:
                raise ValueError(f"{key} 的 {group} 与主实验名单不同")
        if set(fold["pool"]) & set(fold["outer"]):
            raise ValueError(f"{key} 的训练和测试受试者重叠")
    return folds


class Dataset:
    """按需映射时间窗文件。选出当前折的受试者后，再取当前条件的电极。"""

    def __init__(self):
        ready = CACHE / "ready.json"
        if not ready.is_file():
            raise FileNotFoundError("请先运行 python -m experiments.ablations prepare")
        self.hashes = json.loads(ready.read_text(encoding="utf-8"))
        if digest(CACHE / "trials.npz") != self.hashes["trials.npz"]:
            raise ValueError("试次记录已改变，请重新准备数据")
        with np.load(CACHE / "trials.npz") as archive:
            self.trials = dict(archive)
        self.groups = electrodes()
        if self.trials["channels"].tolist() != self.groups["base"]:
            raise ValueError("缓存的电极顺序与名单不符")
        self.folds = first_round(self.trials["subjects"].tolist())
        self.signals = {}

    def channels(self, condition):
        group = CONTROLS.get(condition, condition)
        return self.groups["base" if group in WINDOWS else group]

    def subset(self, condition, people):
        window = condition if condition in WINDOWS else "base"
        if window not in self.signals:
            path = CACHE / f"{window}.npy"
            if digest(path) != self.hashes[path.name]:
                raise ValueError(f"{path.name} 已改变，请重新准备数据")
            self.signals[window] = np.load(path, mmap_mode="r")
        idx = np.flatnonzero(np.isin(self.trials["subjects"], people))
        cols = [self.groups["base"].index(ch) for ch in self.channels(condition)]
        return idx, self.signals[window][np.ix_(idx, cols)]


def remove_band(x, low, high):
    """逐试次置零 [low, high) Hz 的傅里叶系数。只接收本折的测试信号。"""
    hz = np.fft.rfftfreq(x.shape[-1], d=1 / FS)
    mask = (hz >= low) & (hz < high)
    result = np.empty_like(x)
    for start in range(0, len(x), 32):
        batch = x[start:start + 32]
        spectrum = np.fft.rfft(batch.astype(np.float64), axis=-1)
        spectrum[..., mask] = 0
        result[start:start + 32] = np.fft.irfft(spectrum, n=x.shape[-1], axis=-1)
    return result
