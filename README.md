# EasyCardAI — 斗地主多模式 & 掼蛋 AI 研究与训练工作区

本仓库（`easycardai`）采用 **“零手工特征因果 Transformer (TinyLM) + Next-Token Prediction + DMC 自博弈”** 路线，将所有外部开源项目统一作为 **Git Submodule** 收纳在 `thirdparty/` 目录下，根目录留给我们自己的多模式核心代码，便于在 **M4 Mac** 与 **NVIDIA Jetson Thor (ARM64 + CUDA)** 多机之间同步开发与训练。

## 1. 多台电脑克隆与同步命令

由于 `thirdparty/` 下的项目以 Git Submodule 方式关联，在其他机器（如 Jetson Thor 集群节点）首次拉取时请带上 `--recurse-submodules`：

```bash
# 首次完整克隆（自动拉取 thirdparty/ 下所有子仓库）
gh repo clone xxnuo/easycardai -- --recurse-submodules

# 如果已经克隆了主仓库但 thirdparty/ 子目录为空，补拉子仓库：
git submodule update --init --recursive

# 日常多机同步拉取主仓库及子仓库位置/指针更新：
git pull --recurse-submodules
```

## 2. 目录结构

```text
easycardai/
├── thirdparty/                   # 所有外部开源参考与基线子仓库（Git Submodules）
│   ├── DanLM/                    # 掼蛋评测 + 3 套预训练强权重（ckpts/）+ FastAPI 网页牌桌 UI
│   ├── FableDan/                 # 完整开源训练框架（Llama 风格 TinyLM + DMC + NTP + Oracle 信念头）
│   ├── AlphaDou/                 # 端到端含叫牌（Bidding + Cardplay）斗地主训练代码与基线
│   ├── DouZero/                  # 快手 ICML 2021 纯 Python 斗地主环境与 DMC 基线
│   └── PerfectDou/               # 网易互娱 NeurIPS 2022 斗地主预训练模型与评测代码
└── papers/                       # 奠基论文 PDF
    ├── 2106.06135_DouZero_ICML2021.pdf
    └── 2203.16406_PerfectDou_NeurIPS2022.pdf
```

## 3. 快速上手命令

### 在 M4 Mac 上体验现成最强开源权重（DanLM Web UI）
```bash
cd ~/projects/easycardai/thirdparty/DanLM
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy onnxruntime fastapi uvicorn

# 启动网页牌桌（支持选 DanLM V1 / DanZero V1T 对战并看 AI 实时 Q 值提示）
PYTHONPATH=. python ui/server.py
```

### 在 M4 Mac / Jetson Thor 上跑通 FableDan 参考训练管线
```bash
cd ~/projects/easycardai/thirdparty/FableDan
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy

# 1. 跑全套规则、编码与自博弈回路冒烟测试
python tests/test_all.py

# 2. 单卡 GPU 启动高速自博弈训练
python -m fabledan.train_fast --out ckpts/run1 --actors 16

# 3. 多卡 / Jetson Thor 双设备拆分（一张跑批量推理采样，一张跑梯度更新）
python -m fabledan.train_fast --out ckpts/run1 --actors 24 \
    --infer-device cuda:0 --device cuda:1
```
