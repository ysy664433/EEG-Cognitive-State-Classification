"""Assemble the offline interactive report from verified, local measurements."""
import json
from pathlib import Path

import numpy as np

from rebuild.analysis import METHODS, DESCRIPTIONS
from rebuild.plan import ALL_MODELS, NEURAL, REG, SEARCH, STUDY, SEEDS
from rebuild.plots import short_params, reference_predictions
from rebuild.replay import OUT, check, read, digest

HERE = Path(__file__).parent
DESCRIBE = {
    "band_svm": "每个通道提取四段对数功率，拼成 256 维向量，经标准化后训练 RBF 核支持向量机。频带消融用来检验去掉一组特征后，重新训练能否补回损失。",
    "random_forest": "输入同一套 256 维对数频带功率，训练 300 棵树后平均类别权重。树分裂贡献与测试时置换特征的影响分开记录。",
    "knn": "在标准化的频带功率空间内寻找邻居，按照距离加权投票。跨被试时，个体差异也可能影响样本间距离。",
    "csp_svm": "用训练人群的标签学习空间滤波器，提取分量的对数平均功率，再做标准化和 RBF 核分类。中央三通道组只保留两个空间分量。",
    "ts_lr": "先将每个试次表示成收缩协方差矩阵，再映射到训练人群定义的黎曼切空间，最后用标准化和逻辑回归分类。基点不会根据外评人群更新。",
    "cnn": "两级一维卷积与池化提取局部时间特征，时间均值送入线性分类器。和 CNN-LSTM 使用相同构造的卷积前端，独立训练。",
    "eegnet": "时间卷积后接分组空间卷积和可分离卷积。内层比较两种时间核长度。这是针对本项目采样率和输入长度适配的 EEGNet 实现。",
    "shallow": "ShallowFBCSPNet 用时间与空间卷积、平方、平均池化和对数提取类似功率的特征。两次线性卷积在计算时等价合并。它是原方案在历史测试前选定的主模型。",
    "lstm": "每一步输入 64 通道，经单层 LSTM 处理 480 个时间步。候选为末时刻或全序列均值读出，另有固定训练轮数的读出对照。",
    "cnn_lstm": "先用两级卷积把序列缩至 30 步，再用单层 LSTM 处理，比较末时刻和时间均值读出。与 CNN 的差异还包括分类头和训练动态。",
}


def trials(names):
    rows, order = {}, []
    for j,name in enumerate(names):
        counts = np.zeros((2,2),dtype=int)
        for fold,part in enumerate(reference_predictions(name),1):
            for trial,subject,run,y,p,s in zip(*(part[k] for k in ("trial_ids","subjects","runs","truth","pred","score")),
                                              strict=True):
                check(trial.startswith(f"{subject}_R{run:02d}_"),"Bad trial")
                if j==0:
                    rows[trial] = [str(trial),int(y),fold,0,[]]
                    order.append(trial)
                r = rows[trial]
                check(r[1]==y and r[2]==fold and len(r[-1])==j, "Different out-of-fold samples")
                counts[y,p] += 1
                r[3] |= int(p) << j
                r[4].append(float(s))
        expected = read(OUT/"models"/name/"example.json")
        check(counts.tolist()==expected["confusion"], "Confusion figures do not match trial explorer")
    check(len(set(order)) == len(order)==4917 and all(len(v[4])==10 for v in rows.values()),"Incomplete explorer")
    return [rows[t] for t in sorted(order)]


def build():
    reg = read(REG)
    study = read(OUT/"results.json")
    verify = read(OUT/"verification.json")
    bench = read(OUT/"benchmark.json")
    numeric = read(OUT/"numerics.json")
    check(numeric["benchmark_sha256"] == digest(OUT/"benchmark.json") and numeric["design"]==reg["sha256"],
          "Recheck changed classifications for this benchmark")
    replay = read(OUT/"replay.json")
    check(verify["state"]=="passed" and verify["design"]==study["design"]==reg["sha256"]==bench["design"],
          "Unverified results")
    check(verify["groups"]==reg["protocol"]["expected_evaluations"],"Wrong evaluation counts")
    names = study["ranked_by_mean"]
    check(set(names)==set(ALL_MODELS)==set(DESCRIBE)==set(METHODS) and len(names)==10,"Missing models")
    details = {}
    for name in names:
        spec = read(STUDY/"r1f1"/name/"selection.json")["spec"]
        selection = study["models"][name]["selection"]
        details[name] = {"name":METHODS[name],"neural":name in NEURAL,"text":DESCRIBE[name],
                         "params":short_params(spec["params"]),"epoch":spec["epochs"],
                         "chosen":[[short_params(p),n] for p,n in zip(SEARCH[name],selection["counts"],strict=True)],
                         "signed": name in ("band_svm","csp_svm","ts_lr")}
    return {"models":details,"conditions":DESCRIPTIONS,"study":study,"audit":verify,"replay":replay,
            "benchmark":bench, "numerics":numeric, "features":read(OUT/"features.json"), "trials":trials(names),
            "sensitivity":read(OUT/"sensitivity.json"),
            "grid":read(OUT/"grid_check.json")["models"],
            "examples":read(OUT/"signal_examples.json")["examples"], "seed":SEEDS[0]}


def render(payload, target=OUT/"index.html"):
    html = (HERE/"viewer.html").read_text("utf-8")
    encoded = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    check(html.count("/*EVIDENCE*/")==1,"Template marker")
    html = html.replace("/*EVIDENCE*/",encoded)
    with target.open("w",encoding="utf-8",newline="\n") as output:
        output.write(html)
    return digest(target)


if __name__ == "__main__":
    print("Offline report",render(build()))
