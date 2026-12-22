# 如何复核十模型成绩和重新训练

[回到扩展首页](../README.md) · [原实验计划](PROTOCOL.md) · [数据来源](../NOTICE.md) · [历史记录解读](../reports/v2/READOUT.md)

以下命令适用于[包含全部脚本的实验归档](https://github.com/ysy664433/EEG-Cognitive-State-Classification/tree/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments)。请在该提交的 `extended_experiments` 目录中打开 PowerShell。当前分支保留图表、结果和说明。下文的 requirements.txt 和 manifest.json 对应历史提交，当前主项目使用[仓库根目录依赖](../../requirements.txt)。复核已有结果只需要第一步。准备原始数据后才能执行第二步，第三步会重新训练。

## 1. 从预测记录复核表格和图

使用 Python 3.11 或更高版本的标准库即可，无需下载原始脑电或使用 GPU。

```powershell
python -B verify.py
```

[检查脚本](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/verify.py)依次核对文件、受试者分组和分类指标。

1. 比对[归档清单](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/manifest.json)中的文件校验值，检查说明文档中的本地链接和[输出清单](../reports/v2/report_checks.json)。
2. 检查 15 个外层折与 45 个内层折的人员隔离和覆盖。对每种模型，从 109 人的左右手召回率复算平均 BA，再用外层各折的被试人数加权交叉检查。复算五组配对均值差。
3. 读取交互页内置的 4,917 条记录，按模型、折数重建 50 张混淆矩阵，对照第一次划分、种子 113 的外层结果。

脚本成功时退出码为 0。它不重做模型预测，也不能从汇总表恢复训练权重。CSV 中 BA 和 F1 为 0–1 的比例；配对表中比例差乘以 100 才是百分点。

## 2. 有公开 EDF：准备隔离的运行目录

### 2.1 校验原始输入

自行从 [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) 准备 S001 至 S109 的 R04、R08、R12，每人三份 EDF，共 327 份。可复用小组仓库已有的 `data/raw/eegmmidb/`，不使用另一套实验预处理好的数组。传给 `--raw` 的目录应直接包含 `S001/S001R04.edf` 等相对路径。

```powershell
$raw = Resolve-Path ..\data\raw\eegmmidb
python -B -m rebuild --raw $raw
```

如果单独下载扩展，请将 `$raw` 改成真实数据位置。此命令只比较[输入记录](../reports/data_audit.json)中的 327 个 SHA-256，不下载、不写文件、不训练。它只能确认与原实验输入一致，不能代替上游真实性验证。

### 2.2 环境与预处理

以下示例在本目录创建已忽略的虚拟环境。原实验使用 Windows、Python 3.12.5、PyTorch 2.5.1+cu121。CPU 可用于数据准备和传统方法，归档中的神经网络训练代码需要可用的 NVIDIA CUDA 环境。安装包时需要连接相应软件源，或使用自备离线安装包。仅核对第一步无需安装。

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path .venv\Scripts\python.exe).Path
& $python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& $python -m pip install -r requirements.txt
& $python -m pip check
```

安装命令参考 [PyTorch 历史版本说明](https://pytorch.org/get-started/previous-versions/)。历史提交内的直接依赖与[原实验登记](../reports/v2/design.json)对应。驱动、CUDA 构建和系统库也会影响数值，不能保证不同机器逐位相同。

选择**仓库外一个不存在的新目录**，父目录必须存在。以下位置只是示例；切换 PowerShell 会话后需要重新定义 `$raw` 和 `$python`。

```powershell
$work = Join-Path $HOME "eeg-ten-model-run"
& $python -B -m rebuild --raw $raw --prepare $work
```

[准备程序](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/__main__.py)先验证所有 EDF，再将数据和实验代码复制到新目录，从原始记录重建基础输入及时间窗，核对各人试次数，登记三次五折与折内三折。它不复制已训练模型，不依赖此前的训练目录，也不训练。数据副本和预处理缓存需要数 GB，完整训练还会额外保留大量模型与中间记录。

正常结束时应显示 `Prepared 4,917 trials and 15 outer folds. No models trained.`。若提示环境或缓存摘要变化，请比对两份 `reports/v2/design.json`；划分、候选和训练代码不一致会直接失败。准备中断时选择另一个新目录，不复用未完成的副本。

## 3. 在新目录训练并汇总三轮五折结果

只有在明确需要复现实验且资源足够时执行。**以下命令会训练模型并写入缓存。** 先进入新目录，按顺序运行，每条成功后再执行下一条。不要直接从原始发布目录运行。

```powershell
Set-Location -LiteralPath $work
& $python -B -m rebuild.fit cpu
& $python -B -m rebuild.fit gpu
& $python -B -m rebuild.audit
& $python -B -m rebuild.analysis
```

- `cpu` 训练五种传统模型，`gpu` 训练五种网络。二者默认包括已登记的主实验和额外对照。中断后在同一工作目录、相同环境下重复相应命令，程序检查已完成记录及文件摘要。不要并发写同一个工作目录。
- 训练完成后，`audit` 核对划分、归一化、选择过程、预测及统计，`analysis` 生成 `reports/v2/model_comparison.csv` 等主表和对照表。汇总前需要两类模型都已完成。
- 在该工作目录中，`& $python -B -m rebuild.overview` 可重绘主要对比图，需要安装微软雅黑或 Noto Sans CJK SC 等支持的中文字体。`& $python -B -m rebuild.inference S001_R04_E001` 使用新训练的本地模型进行折外推理。只加载可信来源的权重。
- 新实验的原始缓存、预测及权重都在工作目录内，**整个工作目录都不应提交到 GitHub**。保留发布目录内的原成绩，不用一次复验覆盖。

## 复现范围

| 内容 | 入口 | 条件 |
|---|---|---|
| 结果阅读与离线交互 | [主表](../reports/v2/model_comparison.csv)、[交互页](../reports/v2/index.html) | 完整解压后用浏览器打开网页 |
| 主表及配对校验 | [verify.py](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/verify.py) | 标准库；不需要历史缓存 |
| 从原始信号重做三轮五折 | [数据](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/experiments/data.py)、[时间窗](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/contexts.py)、[划分](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/plan.py)、[拟合](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/fit.py)、[核验](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/audit.py)、[统计](https://github.com/ysy664433/EEG-Cognitive-State-Classification/blob/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments/rebuild/analysis.py) | 公开 EDF、对应依赖、训练资源 |
| 核对固定测试组的逐条预测 | [17 人测试成绩](../reports/final_v1/comparison.csv)、[逐文件核对记录](../reports/v2/replay_pairs.csv) | 此前的运行目录与预测文件未随仓库分发，无法在新副本逐文件重做核对 |

[完整实验归档](https://github.com/ysy664433/EEG-Cognitive-State-Classification/tree/ef56622fe919017e59fb1ae64cc70f471ae50c04/extended_experiments)保留模型实现和训练代码。`rebuild/replay.py`、`reconcile.py`、`verify_report.py` 和 `report.py` 记录了当时生成报告的过程。依赖原有缓存的检查、额外参数搜索、计时、结果解读和离线交互报告不会随主表重训自动生成。
