"""Create a local validation report from saved, completed pilot results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.data import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="pilot_seed42")
    args = parser.parse_args()
    run = ROOT / "runs" / args.run_name
    results = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    evidence = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    output = ROOT / "reports" / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    rows = sorted(results, key=lambda r: r["subject_mean_balanced_accuracy"], reverse=True)
    fields = ("model", "subject_mean_balanced_accuracy", "accuracy", "macro_f1", "roc_auc",
              "train_seconds", "inference_ms_per_trial_batched", "trainable_parameters", "model_bytes")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "metrics.json", rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(rows))
    ax.barh(positions, [r["subject_mean_balanced_accuracy"] for r in rows], color="#347aa4")
    for position, r in zip(positions, rows):
        ax.text(r["subject_mean_balanced_accuracy"] + .008, position,
                f"{r['subject_mean_balanced_accuracy']:.3f}", va="center")
    ax.set_yticks(positions, [r["model"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(.5, color="gray", linestyle="--", label="Chance BA = 0.5")
    ax.set_xlabel("Mean balanced accuracy across validation subjects")
    ax.set_title("Development pilot | one seed | test set sealed")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "validation_comparison.png", dpi=160)
    plt.close(fig)
    subjects = [r["subject"] for r in rows[0]["per_subject"]]
    matrix = np.asarray([[r["balanced_accuracy"] for r in row["per_subject"]] for row in rows])
    fig, ax = plt.subplots(figsize=(12, 5))
    heatmap = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(subjects)), subjects, rotation=45)
    ax.set_yticks(np.arange(len(rows)), [r["model"] for r in rows])
    ax.set_title("Validation balanced accuracy by subject (not independent trials)")
    fig.colorbar(heatmap, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "validation_subjects.png", dpi=160)
    plt.close(fig)
    for row in rows:
        history_path = run / row["model"] / "history.json"
        if not history_path.exists():
            continue
        history = json.loads(history_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_accuracy"] for h in history], label="Train accuracy")
        axes[0].plot(epochs, [h["val_accuracy"] for h in history], label="Validation accuracy")
        axes[0].axvline(row["best_epoch"], color="gray", linestyle="--", label="Selected epoch")
        axes[0].set_ylim(0, 1)
        axes[1].plot(epochs, [h["train_loss_weighted"] for h in history], label="Train CE (class weighted)")
        axes[1].plot(epochs, [h["val_loss_unweighted"] for h in history], label="Validation CE (unweighted)")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.legend(fontsize=8)
        fig.suptitle(f"{row['model']} | development pilot")
        fig.tight_layout()
        fig.savefig(output / f"{row['model']}_learning.png", dpi=150)
        plt.close(fig)
    text = ["# 本地初轮实验结果", "",
            "这是完整训练/验证数据上的单种子开发实验，不是最终多折、多种子结论。测试集未加载、未评价。",
            "", f"运行：`{args.run_name}`；源码提交：`{evidence['commit']}`；状态：`{status['state']}`。",
            "输入文件哈希、依赖版本、配置和源码快照见对应 runs 目录。", "",
            "| 方法 | 被试平均 BA | 总体 Accuracy | Macro-F1 | AUC | 训练秒数 |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        text.append(f"| {r['model']} | {r['subject_mean_balanced_accuracy']:.4f} | {r['accuracy']:.4f} | "
                    f"{r['macro_f1']:.4f} | {r['roc_auc']:.4f} | {r['train_seconds']:.1f} |")
    text += ["", "## 解释边界", "",
             "- 各方法尚未分别调参；统一优化器和轮数上限并不等于各模型都达到最佳状态。",
             "- 深度模型按验证被试平均 BA 选择轮数，表中验证结果带有模型选择影响，不能当作独立测试成绩。",
             "- 所有模型同一被试划分、相同 0–3 秒试次和 4–40 Hz 离线双向滤波；无 ICA/自动伪迹剔除。",
             "- CSP 使用收缩协方差；TS 使用 OAS 协方差与仅训练数据拟合的切空间参考点。",
             "- EEGNet/Shallow 是按160 Hz适配的本地实现，尚未逐层对照官方实现，不能宣称精确复现论文。",
             "- 推理时间是预处理后数据的批量标签预测；传统方法在 CPU，神经网络在 GPU，不能直接作为算法效率排名。",
             "- 所有指标均来自真实运行；不报告虚构置信区间或未执行的消融结果。", "",
             "![Validation comparison](validation_comparison.png)", "",
             "![Per-subject results](validation_subjects.png)"]
    (output / "RESULTS.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"Saved report: reports/{args.run_name}/RESULTS.md", flush=True)


if __name__ == "__main__":
    main()
