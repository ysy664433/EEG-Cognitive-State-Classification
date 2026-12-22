"""公共数据适配层。更换团队文件格式时，优先修改 read_split。"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def check_x(x, params):
    x = np.asarray(x, dtype=np.float32)
    shape = (params["n_chans"], params["n_times"])
    if x.ndim != 3 or x.shape[1:] != shape or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"需要有限 EEG 数组 [N, {shape[0]}, {shape[1]}]，收到 {x.shape}")
    return x


def read_split(folder, split, params):
    with np.load(folder / f"{split}.npz", allow_pickle=False) as data:
        x = check_x(data["X"], params)
        y = data["y"].reshape(-1)
        if len(y) != len(x) or set(np.unique(y)) != {0, 1}:
            raise ValueError(f"{split} 需要每段一个标签，且包含 0、1 两类")
        ids = None
        if "subject_ids" in data:
            subjects = data["subject_ids"].reshape(-1)
            if len(subjects) != len(y):
                raise ValueError("subject_ids 与样本数不同")
            ids = sorted(set(subjects.astype(str).tolist()))
    return x, y.astype(np.int64), ids


def check_subjects(*groups):
    seen = set()
    for ids in groups:
        if ids is None:
            print("Warning: missing subject_ids; verify subject split manually.")
            continue
        if seen.intersection(ids):
            raise ValueError("不同集合有重复被试，请检查公共划分")
        seen.update(ids)


def loader(x, y, batch_size, shuffle=False):
    samples = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(samples, batch_size=batch_size, shuffle=shuffle)
