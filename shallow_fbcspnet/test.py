"""冻结配置后再执行。测试结果不参与反向传播、调参或选模。"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from sklearn import metrics as m
import config as cfg
from dataset import read_split, check_subjects
from predict import Predictor


def evaluate(folder, out):
    path = out / "best.pth"
    net = Predictor(path)
    info = net.info
    x, y, ids = read_split(folder, "test", info["model"])
    check_subjects(info["train_ids"], info["val_ids"], ids)
    pred, prob = net.predict(x)
    # 对单段 CPU 预测预热，计时包含输入检查和概率转换，不包含加载文件。
    net.predict(x[0])
    start = time.perf_counter()
    for i in range(100):
        net.predict(x[i % len(x)])
    ms = (time.perf_counter()-start)*1000 / 100
    precision, recall, f1, _ = m.precision_recall_fscore_support(
        y, pred, average="macro", zero_division=0)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    results = dict(accuracy=m.accuracy_score(y, pred), precision=precision, recall=recall,
                   f1=f1, balanced_accuracy=m.balanced_accuracy_score(y, pred),
                   roc_auc=m.roc_auc_score(y, prob[:, 1]), test_n=len(y),
                   training_seconds=run["training_seconds"], cpu_ms_per_trial=ms,
                   checkpoint_MB=path.stat().st_size/1e6, parameters=info["parameters"])
    # 保存每段预测，绘图时不必再次调用模型或加载测试数据。
    np.savez(out / "predictions.npz", y=y, pred=pred, prob=prob)
    report = json.dumps(results, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=cfg.DATA)
    parser.add_argument("--run", default="baseline")
    args = parser.parse_args()
    evaluate(args.data, cfg.OUTPUT / args.run)
