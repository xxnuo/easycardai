# EasyCardAI — 跨平台《欢乐斗地主》/ 掼蛋视觉对弈与自博弈循环训练底座

`easycardai` 采用严格的**“平台抽象层（PAL）+ 平台无关核心层”**架构：
- **平台层（`easycard/platform/`）**：目前 macOS 原生使用苹果官方 **`ScreenCaptureKit`**（无阴影后台单窗口高速截图）+ **`CoreGraphics` (`CGWindowListCopyWindowInfo` / `CGEvent`)** + **`AppKit`** + **`Vision` (`VNRecognizeTextRequest`)**；同时内置了跨平台 **`AndroidAdbPlatformAdapter`**（支持 Jetson Thor 上的 Redroid 云手机容器及真机 ADB），并预留了 Windows（Win32）和 Linux（X11/Wayland）适配器接口。
- **平台无关核心层（`vision` / `agents` / `recorder` / `runner`）**：
  - **视觉感知（`easycard/vision/`）**：基于纯 `onnxruntime` 运行《欢乐斗地主》预训练 **YOLOv11** 模型识别五区扑克牌、自动计算重叠手牌的安全点击窄条与**弹起（已选牌）状态**，配合自适应多尺度按钮模板匹配（兼容 Retina 2x 与不同窗口尺寸）。
  - **可插拔决策引擎（`easycard/agents/`）**：开箱内置现成强模型 **`DouZeroResNetAgent`**（整合 `BidModel` 叫牌/抢地主网络、局前加倍评估网络与三座位 `DouZero-ResNet` 出牌权重），同时预留 `TinyLMCardAgent` 桩位，后续在 Jetson Thor 上训出自己的多模式模型后只需 `--agent tinylm --checkpoint ...` 即可热切换。
  - **实盘轨迹回流（`easycard/recorder/`）**：每局自动在 `data/real_trajectories/hlddz_episodes.jsonl` 记录完整手牌、叫牌/加倍、每步候选 Q 值、对手真人出牌以及兼容 `FableDan / DanLM` 的原始 `token_stream`，直接用于后续**“90% 自博弈 + 10% 实盘真人数据”循环训练**。

## 1. 本地《欢乐斗地主》实战三步测试（虚拟环境 `.venv` 已配好）

首次运行前，请在 macOS **『系统设置 -> 隐私与安全性』** 中确认你当前使用的终端（Terminal / iTerm2 / Cursor / VS Code）已开启：
1. **屏幕录制（Screen Recording）**：允许读取《欢乐斗地主》窗口标题与画面；
2. **辅助功能（Accessibility）**：开启 `--mode auto` 全自动移动鼠标点牌时需要。

```bash
cd ~/projects/easycardai

# 第一步：列出当前桌面所有窗口，确认自动识别到的《欢乐斗地主》窗口 ID
.venv/bin/easycard list-surfaces

# 第二步：单帧抓拍诊断（不点鼠标，输出识别到的手牌/底牌/按钮及 AI 评分，并生成标注图）
.venv/bin/easycard inspect --out runs/inspect_annotated.png
# 如果有多个同名窗口，可指定具体窗口 ID 或标题关键词：
# .venv/bin/easycard inspect --surface-id <ID> --out runs/inspect_annotated.png

# 第三步 A（推荐先跑一局验证）：辅助观战 + 实时出牌推荐 + 真人牌谱采集（全程不接管鼠标）
.venv/bin/easycard run --mode assist

# 第三步 B：全自动对弈（自动开局/继续、自动叫抢地主、自动加倍、YOLO 弹起校验选牌出牌 + 采集牌谱）
.venv/bin/easycard run --mode auto
```

## 2. 工程目录结构

```text
easycardai/
├── easycard/                     # 自研跨平台实战对弈与数据回流核心包
│   ├── cards.py                  # 统一牌面 Token、DouZero 编码转换与合法牌型校验器
│   ├── cli.py                    # 统一命令行入口 (list-surfaces / inspect / run)
│   ├── platform/                 # 平台抽象层 (PAL) — 上层完全零平台耦合
│   │   ├── base.py               # PlatformAdapter 抽象接口与 TargetSurface / Frame 契约
│   │   ├── macos_bridge.swift    # 苹果官方 ScreenCaptureKit + CoreGraphics + Vision 原生实现
│   │   ├── macos.py              # MacOSPlatformAdapter
│   │   ├── android_adb.py        # AndroidAdbPlatformAdapter (适配真机与 Jetson Thor Redroid)
│   │   ├── windows.py            # WindowsPlatformAdapter 扩展骨架
│   │   └── linux.py              # LinuxPlatformAdapter 扩展骨架
│   ├── vision/                   # 平台无关视觉感知层
│   │   ├── yolo_cards.py         # ONNX Runtime YOLOv11 扑克检测、五区划分与手牌弹起/点击定位
│   │   └── ui_detector.py        # 多尺度 Retina 自适应按钮匹配、系统 OCR 融合与可视化渲染
│   ├── agents/                   # 可插拔 AI 决策层
│   │   ├── base.py               # BaseCardAgent 统一叫牌/加倍/出牌契约
│   │   ├── douzero_resnet_agent.py # 现成 DouZero-ResNet + BidModel 实战适配器
│   │   └── custom_tinylm_hook.py # 自研 TinyLM / FableDan 循环训练权重接入点
│   ├── recorder/                 # 实盘训练数据采集层
│   │   └── trajectory_logger.py  # 实时输出 JSONL 对局轨迹与因果 Transformer token_stream
│   └── runner/                   # 平台无关牌局状态机
│       └── auto_player.py        # 大厅/弹窗 -> 叫抢地主 -> 加倍 -> 出牌闭环状态机
├── tests/
│   └── test_easycard_base.py     # 全链路单元测试 (.venv/bin/pytest -v)
├── thirdparty/                   # 外部开源参考与预训练资产子仓库 (Git Submodules，精简保留 6 个)
│   ├── han-card-tracker/         # 运行时依赖：提供《欢乐斗地主》YOLOv11 (11s768/11s960) 预训练识牌权重
│   ├── DouZero_For_HLDDZ_FullAuto/ # 运行时依赖：提供 DouZero-ResNet / BidModel 预训练权重与按钮模板库
│   ├── DanLM/                    # 核心参考：零手工特征 TinyLM 评测、掼蛋强权重与网页 UI
│   ├── FableDan/                 # 核心参考：Llama 风格 TinyLM + DMC + NTP + Oracle Belief 训练框架
│   ├── Mortal/                   # 核心参考：Rust 高速麻将状态机与强化学习实现
│   └── REBEL/                    # 核心参考：通用不完全信息博弈递归信念搜索 + RL 框架
├── next/                         # 下一代零先验通用固定牌池博弈系统 (UniCard) 设计与源码
└── papers/                       # 奠基论文 PDF
```

## 3. 多台电脑克隆与同步命令

```bash
# 首次完整克隆（自动拉取 thirdparty/ 下全部 6 个子仓库）
gh repo clone xxnuo/easycardai -- --recurse-submodules

# 补拉新增的子模块与日常同步：
git pull --recurse-submodules
git submodule update --init --recursive
```
