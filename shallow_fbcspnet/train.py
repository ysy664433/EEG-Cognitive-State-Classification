"""训练入口。超参数默认值见 config.py，命令行仅覆盖本次实验。"""
import argparse
import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
import config as cfg
from dataset import read_split, check_subjects, loader
from model import build


def run_epoch(model, batches, device, optimizer=None):
    # 训练时更新参数，验证时关闭 Dropout、冻结 BN 统计量和梯度计算。
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, truth, pred = 0., [], []
    with torch.set_grad_enabled(training):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)                     # 前向传播，不提前做 Softmax
            loss = criterion(logits, y)           # 比较预测分数与真实类别
            if not torch.isfinite(loss):
                raise ValueError("损失异常，请检查输入单位和学习率")
            if training:
                loss.backward()                   # 反向传播得到梯度
                optimizer.step()                  # Adam 更新卷积核等参数
            total_loss += loss.item() * len(y)     # 末批可能不足 batch_size
            truth.extend(y.cpu().tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
    return dict(loss=total_loss / len(truth), accuracy=np.mean(np.equal(truth, pred)).item(),
                balanced_accuracy=float(balanced_accuracy_score(truth, pred)))


def train(folder, out, params, backend, *, splits=None, metadata=None):
    # 1. 固定训练随机性。只读取训练、验证两份文件。
    seed = params["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if splits is None:
        splits = [read_split(folder, key, cfg.MODEL) for key in ("train","val")]
    (x, y, train_ids), (vx, vy, val_ids) = splits
    check_subjects(train_ids, val_ids)
    batches = loader(x, y, params["batch_size"], shuffle=True)
    validation = loader(vx, vy, params["batch_size"])

    # 2. 从头初始化网络。记录实际使用的实现，预测时按原结构恢复。
    model, backend = build(cfg.MODEL, backend)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    info = dict(model=cfg.MODEL, train=params, backend=backend, labels=cfg.LABELS,
                sfreq=cfg.SFREQ, device=device, train_ids=train_ids, val_ids=val_ids,
                train_n=len(x), val_n=len(vx), torch_version=str(torch.__version__),
                parameters=sum(p.numel() for p in model.parameters()))
    if metadata:
        info["cv"] = metadata
    out.mkdir(parents=True, exist_ok=False)  # 避免覆盖同名实验
    print(out, backend, device, flush=True)
    start = time.perf_counter()
    best = -1
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        for epoch in range(1, params["epochs"] + 1):
            # 3. 完整训练一轮后在验证集上评价，记录四条曲线和选模指标。
            tr = run_epoch(model, batches, device, opt)
            val = run_epoch(model, validation, device)
            row = {"epoch": epoch, **{"train_"+k: v for k,v in tr.items()},
                   **{"val_"+k: v for k,v in val.items()}}
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            score = val["balanced_accuracy"]
            print(f"Epoch {epoch}: train loss {tr['loss']:.4f}, val BA {score:.3f}", flush=True)
            # 4. 仅保留验证集平衡准确率最高的权重。平分时保留更早的一轮。
            if score > best:
                best = score
                info.update(best_epoch=epoch, best_val_ba=best)
                torch.save(dict(state=model.state_dict(), info=info), out / "best.pth")
            elif epoch - info["best_epoch"] >= params["patience"]:
                break
    info.update(training_seconds=time.perf_counter()-start, epochs_run=epoch)
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="baseline")
    parser.add_argument("--data", type=Path, default=cfg.DATA)
    parser.add_argument("--backend", default=cfg.BACKEND, choices=["auto","torch","braindecode"])
    for key, value in cfg.TRAIN.items():
        parser.add_argument("--"+key, type=type(value), default=value)
    args = parser.parse_args()
    options = {k: vars(args)[k] for k in cfg.TRAIN}
    if min(options[k] for k in ("epochs","batch_size","patience","lr")) <= 0:
        parser.error("epochs, batch_size, patience, lr must be positive")
    train(args.data, cfg.OUTPUT / args.run, options, args.backend)
