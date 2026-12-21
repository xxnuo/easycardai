# EasyCardAI — 斗地主多模式 & 掼蛋 AI 研究与训练工作区

本仓库（`easycardai`）采用 **“零手工特征因果 Transformer (TinyLM) + Next-Token Prediction + DMC 自博弈”** 路线，通过 **Git Submodule** 统一管理带现成强权重与 Web UI 的 **DanLM**、完整开源训练框架 **FableDan**，以及斗地主三大经典基线仓库（DouZero / PerfectDou / AlphaDou），便于在 **M4 Mac** 与 **NVIDIA Jetson Thor (ARM64 + CUDA)** 多机之间同步开发与训练。

## 1. 多台电脑克隆与同步命令

由于子项目以 Git Submodule 方式关联，在其他机器（如 Jetson Thor 集群节点）首次拉取时请带上 `--recurse-submodules`：

```bash
# 首次完整克隆（使用 gh CLI 或 git clone 加上 --recurse-submodules）
gh repo clone xxnuo/easycardai -- --recurse-submodules

# 如果已经克隆了主仓库但子目录为空，补拉子仓库：
git submodule update --init --recursive

# 日常多机同步拉取主仓库及子仓库指针更新：
git pull --recurse-submodules
```

> **提示**：当前 5 个子仓库指向各自原作者的只读上游地址。如果你准备直接修改 `FableDan` 内部源码并在多机同步，建议要么在主仓库新建自己的包目录（例如 `easycard/`）导入或扩展，要么把 `FableDan` Fork 到自己账号下后用 `git submodule set-url FableDan <你的Fork仓库地址>` 切换远程地址。

## 2. 目录结构

```text
easycardai/
├── DanLM/                        # [Submodule] 评测 + 预训练强权重 + 本地网页对战 UI（原生支持 macOS ARM64）
│   ├── ckpts/                    # 内置 3 套预训练权重：DanLM_v1、DanZero_v3、DanZero_v3_rep_v1t
│   ├── baselines/                # 修复 Bug 后的 16 个首届全国掼蛋 AI 大赛参赛 Bot
│   ├── scripts/                  # 单局与整局对战评测脚本
│   └── ui/                       # FastAPI 本地网页牌桌（带实时 Q 值出牌提示）
├── FableDan/                     # [Submodule] 完整开源训练框架（Llama 风格 TinyLM + DMC + NTP + Oracle 信念头）
│   ├── fabledan/
│   │   ├── cards.py / combos.py  # 牌面编码与包含百搭牌（逢人配）的合法牌型枚举（极易迁移至癞子斗地主）
│   │   ├── engine.py / encode.py # 对局规则状态机与约 48 词表的原始历史 Tokenizer
│   │   ├── model_torch.py        # 训练网络：RoPE + QK-Norm + SwiGLU 因果 Transformer + NTP + Belief 辅助头
│   │   ├── model_np.py           # 零依赖纯 NumPy 极速推理实现
│   │   └── train_fast.py         # 多核 CPU 并发采样 + GPU 批量推理服务 + GPU Learner 训练器（支持断点续训）
│   ├── botzone/                  # 本地裁判模拟器与打包脚本
│   └── DESIGN.md                 # 训练架构与演进路线图
├── references/                   # [Submodules] 斗地主经典基线与规则参考仓库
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
cd ~/projects/easycardai/DanLM
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy onnxruntime fastapi uvicorn

# 启动网页牌桌（支持选 DanLM V1 / DanZero V1T 对战并看 AI 实时 Q 值提示）
PYTHONPATH=. python ui/server.py
```

### 在 M4 Mac / Jetson Thor 上跑通 FableDan 训练管线
```bash
cd ~/projects/easycardai/FableDan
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
