"""实验设计。训练计划只读取分组、选定的超参数和电极名单，不读取测试分数。"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / "results" / "analysis" / "data"
OUTPUT = HERE / "outputs"
MODELS = {"fbcsp_svm": "FBCSP_SVM", "shallow": "ShallowFBCSPNet", "eegnet": "EEGNet"}
FOLDS = tuple(f"r1f{i}" for i in range(1, 6))
SEEDS = (113, 227, 349)
STUDIES = ("windows", "electrodes", "bands")
WINDOWS = {"base": (0, 3), "t1_4": (1, 4), "pre": (-1.25, -0.25),
           "early": (0, 1), "late": (1, 2)}
REGIONS = ("motor15", "posterior15", "central3")
BANDS = {"stop4_8": (4, 8), "stop8_13": (8, 13), "stop13_30": (13, 30),
         "stop30_40": (30, 40)}
# 其余三个电极组也固定为两个空间分量，才便于与三个中央电极比较。
CONTROLS = {"base_c2": "base", "motor15_c2": "motor15", "posterior15_c2": "posterior15"}


def rows(relative_path):
    with (TABLES / relative_path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def selections(folds=FOLDS):
    """将内层验证已经选好的配置转回 models.api 的参数格式。"""
    choices = {}
    for row in rows("main/choices.csv"):
        if row["split"] not in folds:
            continue
        params = json.loads(row["parameters"])
        if row["model"] == MODELS["shallow"]:
            params["window"] = [params.pop(k) for k in ("time", "pool", "stride")]
        key = row["split"], row["model"]
        if key in choices:
            raise ValueError(f"选参记录重复 {key}")
        choices[key] = (params, int(row["epoch"]) if row["epoch"] else None)
    if set(choices) != {(fold, name) for fold in folds for name in MODELS.values()}:
        raise ValueError("缺少对应折的主模型选参记录")
    return choices


def electrodes():
    groups = {}
    for row in rows("effects/electrodes.csv"):
        names = groups.setdefault(row["group"], [])
        if int(row["position"]) != len(names) + 1 or row["electrode"] in names:
            raise ValueError(f"电极顺序或名称错误 {row}")
        names.append(row["electrode"])
    sizes = {"base": 64, "motor15": 15, "posterior15": 15, "central3": 3}
    if {g: len(names) for g, names in groups.items()} != sizes:
        raise ValueError("电极分组与实验设计不符")
    return groups


@dataclass(frozen=True)
class Job:
    model: str
    split: str
    seed: int
    condition: str

    @property
    def path(self):
        return Path(self.condition, self.split, MODELS[self.model], f"s{self.seed}")

    @property
    def study(self):
        if self.condition == "base":
            return "main"
        return "windows" if self.condition in WINDOWS else "electrodes"

    def config(self, choices):
        params, epochs = choices[self.split, MODELS[self.model]]
        if self.model == "fbcsp_svm" and (self.condition in CONTROLS or self.condition == "central3"):
            params = {**params, "components": 2}
        return params, epochs


def jobs(studies, model, fold, seed, choices):
    """每份权重只生成一次。频带屏蔽使用原始 base，不新增训练。"""
    names = tuple(MODELS) if model == "core" else (model,)
    splits = FOLDS if fold == "all" else (fold,)
    for name in names:
        seeds = SEEDS[:1] if name == "fbcsp_svm" else SEEDS
        if seed != "all":
            if int(seed) not in seeds:
                raise ValueError("FBCSP + SVM 每折仅使用 113。指定其他种子时请单独选网络。")
            seeds = [int(seed)]
        for split in splits:
            conditions = ["base"]
            if "windows" in studies:
                conditions.extend(k for k in WINDOWS if k != "base")
            if "electrodes" in studies:
                conditions.extend(REGIONS)
                if name == "fbcsp_svm" and choices[split, MODELS[name]][0]["components"] != 2:
                    conditions.extend(CONTROLS)
            for condition in conditions:
                for number in seeds:
                    yield Job(name, split, number, condition)


def comparisons(studies, model):
    """每项按「新条件减基准」报告，三个主模型共 33 组。"""
    if "windows" in studies:
        yield "shift", "base", "t1_4"
        yield "first", "pre", "early"
        yield "second", "early", "late"
    if "electrodes" in studies:
        suffix = "_c2" if model == "fbcsp_svm" else ""
        yield "central", "base" + suffix, "central3"
        yield "motor", "base" + suffix, "motor15" + suffix
        yield "posterior", "base" + suffix, "posterior15" + suffix
        yield "position", "posterior15" + suffix, "motor15" + suffix
    if "bands" in studies:
        for band in BANDS:
            yield band, "replay", band
