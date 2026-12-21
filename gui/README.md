# EEG Live · 运动想象识别

在仓库根目录用 Git Bash 启动。使用已经能运行三个主模型的 Python 环境，首次补装网页依赖即可。

```bash
cd /e/EEG-Cognitive-State-Classification
conda activate neuroworkload
python -m pip install -r gui/requirements.txt
python -m uvicorn gui.app:app --host 0.0.0.0 --port 8000 --reload
```

打开 [本地网页](http://127.0.0.1:8000/)，按 Ctrl+C 停止服务。前端由 FastAPI 直接提供，无需 Node.js 或构建。新环境需要先安装根目录的 requirements-course.txt。

## 使用 ngrok 进行公网演示

**当前演示网址**　[https://cascade-refute-plaything.ngrok-free.dev](https://cascade-refute-plaything.ngrok-free.dev)

该域名绑定当前 ngrok 账号。使用同一账号重启 ngrok 后可继续使用。其他组员使用自己的账号时，请分享各自终端中 `Forwarding` 一行箭头左侧的 HTTPS 地址。

### 首次配置（Windows）

已配置过 ngrok 的电脑可直接跳到下一节。在 PowerShell 中安装客户端。

```powershell
winget install ngrok -s msstore
```

重新打开 PowerShell，登录 [ngrok 控制台](https://dashboard.ngrok.com/get-started/your-authtoken)，用自己的 Authtoken 替换占位符并执行一次。不要把令牌写入仓库或发给访客。

```powershell
ngrok config add-authtoken "<YOUR_AUTHTOKEN>"
```

### 每次演示

1. 在第一个终端（Git Bash）进入仓库并启动 Uvicorn。若后端已在运行，保留该终端即可。

   ```bash
   cd /e/EEG-Cognitive-State-Classification
   conda activate neuroworkload
   python -m uvicorn gui.app:app --host 127.0.0.1 --port 8000
   ```

   打开 [本地网页](http://127.0.0.1:8000)，确认能够正常回放。

2. 在同一台电脑上另开一个 PowerShell，运行以下命令。

   ```powershell
   ngrok http 8000
   ```

3. 等待 `Session Status` 显示 `online`，核对 `Forwarding` 的目标端口为 `8000`。用手机移动数据打开公网网址，首次出现 ngrok 提示页时点击 **Visit Site**，播放一个试次确认能返回预测结果。

**演示期间保持电脑联网、不休眠，并让两个终端中的服务持续运行。** 访客无需安装软件或连接同一 Wi-Fi。关闭本机浏览器不会影响访客。关闭 Uvicorn 后，ngrok 即使仍显示在线也无法加载新数据。

### 停止与排查

- **结束分享**　在 ngrok 终端按 `Ctrl+C`，本地网页仍可使用。若也要停止后端，再到 Uvicorn 终端按 `Ctrl+C`。
- **公网打不开**　先检查本地网页，再核对 ngrok 状态和端口。若只重启了后端且隧道仍在线，刷新公网网页即可。
- **查看请求和流量**　在运行 ngrok 的电脑上打开 [本地请求面板](http://127.0.0.1:4040) 查看请求。登录 [Usage](https://dashboard.ngrok.com/usage) 查看当月出站流量（Data Transfer Out）和请求次数（HTTP Requests）。

当前应用未设置登录验证。隧道开启期间，持有网址的人可以访问网页和数据接口。若之后将同一域名用于其他项目，之前收到链接的人也可能访问新服务。

## 演示流程

1. 选择受试者、轮次和模型。初始波形预览第一个试次。开始后可以调整倍速、显示通道、波幅范围、时间范围和频段。重置会清空本次记录。
2. 浏览器逐试次请求预处理后的 NPZ 信号，按采样率回放。信号时间只累计有效试次，省略休息段和展示时间。波形在试次边界断开，超出所选幅度的部分仅在绘图时截断。
3. 播放满 3 秒后，后端用原始精度的预处理试次调用 models.api.predict。使用 nested_cv.json 中该受试者第一轮对应的外层测试折和种子 113。耗时含权重读取和模型构建。三个模型在同一试次依次推理，统一展示 1.5 秒。
4. 三模型模式可切换当前展示模型，手势、准确率、历史和混淆矩阵随之切换。取消“显示答案”可隐藏标签和统计。重新勾选后可导出本次全部模型的 CSV。切换受试者、轮次、模型模式或重新回放前请先导出。

## 数据与读数

- 依赖 data/processed/eegmmidb/subjects、data/splits/eegmmidb/binary/nested_cv.json 和 models/core_*/weights/r1f*/s113 下的对应权重。
- MNE 使用最近 1 秒信号计算 Welch 功率谱，每 250 ms 更新。头皮图使用标准电极位置和逆距离插值，蓝到粉表示当前帧内从低到高的功率。频段为 [8,13)、[13,30) 或 [4,40] Hz。
- 神经网络界面显示预测类别的 Softmax 值。SVM 决策值非负对应右手，负值对应左手。CSV 的 right_score 统一记录右手对应的原始输出，score_type 标明类型。
- 试次编号按受试者文件内的顺序从 1 开始。准确率按当前模型已完成试次计算。数据源是预处理好的离线记录，未连接采集设备。
