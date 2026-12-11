"""按受试者划分 EEGMMIDB 训练集、验证集和测试集。"""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "processed" / "eegmmidb" / "subjects"
OUTPUT_DIR = ROOT / "splits" / "eegmmidb" / "binary"
SEED = 42
SAMPLE_FIELDS = ("X", "features", "y", "subjects", "runs")
INFO_FIELDS = ("channels", "fs", "class_names", "bands")


def save_split(name, files):
    samples = {key: [] for key in SAMPLE_FIELDS}
    for path in files:
        with np.load(path) as data:
            for key in SAMPLE_FIELDS:
                samples[key].append(data[key])
            info = {key: data[key] for key in INFO_FIELDS}
    result = {key: np.concatenate(values) for key, values in samples.items()}
    np.savez_compressed(OUTPUT_DIR / f"{name}.npz", **result, **info)
    print(f"{name}: {len(files)} 名受试者，{len(result['y'])} 个试次")


def main():
    files = sorted(INPUT_DIR.glob("S[0-9][0-9][0-9].npz"))
    train, remaining = train_test_split(files, test_size=0.3, random_state=SEED)
    val, test = train_test_split(remaining, test_size=0.5, random_state=SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, group in (("train", train), ("val", val), ("test", test)):
        save_split(name, group)
    print(f"划分完成：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
