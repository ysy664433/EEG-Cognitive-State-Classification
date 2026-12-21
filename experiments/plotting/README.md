# EEG 实验绘图脚本

这组脚本从仓库里的汇总 CSV 重画 29 张实验图。只需要代码、[主实验与消融数据](../../results/analysis/data/)、[调参数据](../../results/analysis/tuning/data/)和[十模型对比表](../../results/analysis/comparison/models.csv)。无需下载原始脑电、加载权重或重新训练。

## 选一个入口

在仓库根目录运行。建议用 Python 3.12 的独立环境，先安装[绘图依赖](requirements.txt)。

```shell
python -m pip install -r experiments/plotting/requirements.txt
```

| 想得到的图 | 命令 | 输出到本目录下 |
| --- | --- | --- |
| [12 张 PPT 单图](../../results/analysis/tuning/figures/panels/)，含选参曲线、准确率、损失和 FBCSP 热力图 | `python experiments/plotting/panels.py` | `outputs/panels/`，每张有 PNG 和 SVG |
| [5 张调参整页图](../../results/analysis/tuning/README.md)，含选参、训练、折间差异和测试结果 | `python experiments/plotting/draw.py` | `outputs/tuning/`，PNG |
| [12 张汇报图](../../results/analysis/README.md)，含主结果、消融和十模型对比 | `python experiments/plotting/atlas.py` | `outputs/report/`，PNG、12 页完整 PDF 和 7 页消融 PDF |

三个入口相互独立。脚本只写入 `experiments/plotting/outputs/`，重复运行会更新其中的同名文件。仓库已忽略这个目录，已有的实验图保留在 `results/analysis/`。

## 字体与改图

- **单图和调参整页**使用 Matplotlib。需安装微软雅黑、Noto Sans CJK SC、思源黑体、苹方或文泉驿微米黑中的一种。做 PPT 时可先试 SVG，插入幻灯片后放大仍然清晰。
- **汇报图册**使用 ReportLab 和 PyMuPDF，排版按微软雅黑和 Arial 的字宽设计。默认读取 Windows 字体目录。其他环境可将 `EEG_FONT_DIR` 指向已有授权的字体目录，里面应有 `msyh.ttc`、`msyhbd.ttc`、`arial.ttf` 和 `arialbd.ttf`。字体或依赖版本变化可能影响排版。
- **修改样式**时，单图改 [panels.py](panels.py)，调参整页改 [draw.py](draw.py)，汇报页面改 [atlas.py](atlas.py) 和 [art.py](art.py)。[inputs.py](inputs.py) 管理路径、表格读取和数值格式。
- **更换数据**时请核对图题、说明文字、坐标范围和折数。脚本按本次 109 人、三轮五折实验编排，部分解读和数值注释是固定文案。训练曲线展示内层训练与验证，外层测试成绩另行汇总。
