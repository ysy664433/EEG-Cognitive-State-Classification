"""按被试生成 EEGMMIDB 的 3 次重复、外层 5 折、内层 3 折划分。"""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "processed" / "eegmmidb" / "subjects"
OUTPUT_FILE = ROOT / "splits" / "eegmmidb" / "binary" / "nested_cv.json"
FOLD_SEEDS = (61031, 61033, 61051)
SAMPLE_FIELDS = ("X", "features", "y", "subjects", "runs")
INFO_FIELDS = ("channels", "fs", "class_names", "bands")


def partitions(subjects):
    """按编号排序受试者，再用固定种子生成三轮五折和各折的内层三折。"""
    people = np.array(sorted(subjects))
    for repeat, seed in enumerate(FOLD_SEEDS):
        outer = KFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(outer.split(people)):
            pool = people[train_idx]
            inner = KFold(n_splits=3, shuffle=True, random_state=seed * 10 + fold)
            # 内层选参后用完整 pool 重新训练，outer 只用于最终测试。
            yield {
                "key": f"r{repeat + 1}f{fold + 1}",
                "repeat": repeat,
                "fold": fold,
                "pool": pool.tolist(),
                "outer": people[test_idx].tolist(),
                "inner": [
                    {"train": pool[a].tolist(), "val": pool[b].tolist()}
                    for a, b in inner.split(pool)
                ],
            }


def load_subjects(subjects):
    """按被试编号读取一组数据，保留原 NPZ 的字段。"""
    samples = {key: [] for key in SAMPLE_FIELDS}
    for i, subject in enumerate(subjects):
        with np.load(INPUT_DIR / f"{subject}.npz") as data:
            if i == 0:
                info = {key: data[key] for key in INFO_FIELDS}
            for key in SAMPLE_FIELDS:
                samples[key].append(data[key])
    result = {key: np.concatenate(values) for key, values in samples.items()}
    return {**result, **info}


def main():
    subjects = sorted(path.stem for path in INPUT_DIR.glob("S[0-9][0-9][0-9].npz"))
    if len(subjects) < 5:
        raise ValueError(f"嵌套划分至少需要 5 名被试，请检查 {INPUT_DIR}")
    if subjects != [f"S{i:03d}" for i in range(1, 110)]:
        print("当前受试者名单与主实验的 S001 至 S109 不同，生成的分组也会不同。")

    # 只保存被试名单，避免在不同折中重复存储 EEG 信号。
    folds = list(partitions(subjects))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    print(f"{len(subjects)} 名被试，{len(folds)} 个外层折，每折含 3 个内层划分")
    print(f"划分已保存至 {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
