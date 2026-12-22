# `unicard-vm` v0.2 架构定稿：四大一等对象（含内置 `Money`）与 LLVM 三段式编译设计

> 状态：架构确认落地（v0.2）
> 核心目标：在**零具体游戏 `if-else` 特判**的前提下，保持极简克制（KISS），全面支撑**自博弈强化学习训练场、实战任意半局切入树搜索、实盘识牌反向动作校验、零样本变体规则合成**四大场景，并保证 CPU（`AVX-512` / `AVX2` / `NEON`）与 GPU（`Vulkan` / `Metal`）语义与筹码收益 100% 对齐。

## 1. 四大使用场景与完备性要求

1. **自博弈强化学习训练场（RL Gym）**：完整覆盖随机/不洗牌聚簇发牌、翻牌定动态百搭（天地癞子/宝牌）、叫抢庄与全不叫重发、进还贡与抗贡、同步换牌、条件加倍（看豆子门槛/明牌）、春天/反春、5/10/K 赢墩抓分、血战多家胡牌与流局查叫，以及**真实筹码上下限（台费、单局封顶、破产保护、防以小博大）**。
2. **实战半局切入与实时搜索（Mid-Game IS-MCTS）**：通过 `load_snapshot` 直接将任意残局/半局（己方手牌、已出公共牌、对手剩余张数、当前底分/倍率/各家余额/桌面上手牌）注入 `VmState`，无需重放发牌即可枚举合法动作并做防作弊隐牌重采样。
3. **实盘识牌校验与合法动作护栏（Live Tracker Validator）**：通过 `parse_played_cards` 将视觉/抓包识别到的物理牌集合反向解析为规范动作，自动完成合法性核验与百搭多解消歧。
4. **零样本变体合成与跨平台评测（Procedural Rule Arena）**：纯 JSON 声明即可组合出上百种合法且有界停机的牌类变体。

## 2. 极度克制的四大内置一等对象（First-Class Objects）

参考 LLVM IR 的类型设计哲学，虚拟机不暴露繁琐的裸汇编跳转，也不硬编码任何玩法概念，仅内置每局牌天然存在的 4 个一等对象：

### 2.1 `Zone`（物理牌容器与可见性）
- 承载牌山、桌面、当前墩（Trick）、底牌、盲废牌堆、指示牌（Indicator）、换牌暂存区、各座位手牌/副露/得分牌堆。
- 内置两条硬件不变量：
  1. **全域粒子守恒**：所有容器内同种牌数量之和恒等于牌表初始总数；
  2. **按位可见性 `known_mask` 与可行域 `public_feasible`**：自动维护发牌暗知、明底牌/明牌公开、进还贡/换三张收发双方共知，以及必管过牌时的可行域自动排除。

### 2.2 `Money`（筹码与底池账本 —— 一等公民）
- 每局天然存在，积分赛与欢乐豆/金币场统一为同一对象的参数配置：
  - `initial_balance`：默认初始携带筹码（支持开局或半局快照按座位传入不同余额）；
  - `ante` + `ante_to_pot`：开局自动扣台费（销毁抽水）或押入公共底池 `pot`；
  - `allow_negative`：`true` 为纯积分赛；`false` 为金币/欢乐豆场（余额下限为 `0`，自动开启**破产保护**）；
  - `cap_win_by_own_money`：`true` 时自动开启**防以小博大**（单次结算某座位总净赢不超过自身入场携带上限 `entry_cap`）；
  - `max_payout` / `mult_cap`：单边最高赔付封顶与全局倍率上限。
- 规则仅通过 **4 个原子原语**操作 `Money`：
  1. `Money.require(seat, min_amount)`：携带筹码不足时自动屏蔽高风险选项（如豆子不足禁点超级加倍）；
  2. `Money.ante_or_pot(seats, amount, to_pot)`：扣台费或押入公共底池；
  3. `Money.scale(target, factor)`：叫抢庄、明牌、炸弹、春天/反春触发倍率乘算；
  4. `Money.transfer_matrix(raw_owed)`：单次确定性双边截断划账——先按 `max_payout` 封顶，再按各付款方当前余额等比例截断（破产保护），最后按各收款方 `entry_cap` 等比例截断（防以小博大），保证零和守恒且无任何迭代死循环。

### 2.3 `Pattern`（牌型、成牌与反向识别求解器）
- 支持动态有效牌力 `eff_power[t]` 与动态百搭掩码 `wild_mask`（统一支持级牌提权且顺子留原位、红桃逢人配、开局翻牌定天地双癞子）。
- 同时提供**正向合法出牌生成**、**成牌/听牌（`is_ready_hand` 查叫）判定**与**物理牌反向动作识别（`parse_played_cards`）**。

### 2.4 `Turn`（行动调度器）
- 仅包含三种正交调度模式：**单人顺序（`Sequential`）**、**多人同步盲选屏障（`SimultaneousBarrier`）**、**越序优先级抢占窗口（`PriorityClaimWindow`）**。

## 3. 参考 LLVM 的三段式编译与异构执行架构（内嵌强类型 TypeScript 前端）

```text
[ 强类型 TypeScript 规则源码 (rules/*.ts + unicard.d.ts 严格类型约束) ]
              │
              ▼  Embedded Pure-Rust Frontend (Oxc TS AST 校验/剥离 + Boa 沙箱求值, ~1 ms, 零 Node 依赖)
[ 强类型中间表示 UniCardIR (操作 Zone / Money / Pattern / Turn) ]
              │
              ├─► Pass 1: Conservation & Termination Verification (牌数/筹码/有界停机静态校验)
              ├─► Pass 2: Canonicalization & 16-Dim Rule Probe (等价规则唯一编码)
              └─► Pass 3: Target Lowering (拍平为 CPU/GPU 共享的定长 LoweredProgram 常量包)
              │
      ┌───────┴───────────────────────────┐
      ▼                                   ▼
[ CPU SIMD Backend ]                [ GPU wgpu Compute Backend ]
x86 AVX-512 / AVX2                  Vulkan (Intel / AMD / NVIDIA / Adreno)
ARM64 NEON (Apple M4 / 骁龙)        Metal  (Apple Silicon M1..M4)
      └───────┬───────────────────────────┘
              ▼
[ Auto-Fastest / Simultaneous Hybrid Scheduler ]
```

- **强类型 + 强约束 + 零运行时损耗**：规则以标准 TypeScript 编写（提供 `rules/unicard.d.ts` 与 `tsconfig.json` 支持编辑器/IDE 完整类型提示与约束检查，并在内嵌前端中对未知字段、越界牌种 ID 引用、非法外部模块导入做双重拦截）。TypeScript 仅在加载规则时运行约 `1 ms` 生成原生 IR，对局推演、树搜索与 GPU 计算 100% 运行原生机器码/着色器。
- **规则只写一次，CPU 与 GPU 100% 同构结算**：`Pass 3` 生成的扁平 `GpuProgramPackage` 将完整阶段参数、动态百搭、春天/炸弹倍率触发器及 `Money` 破产/以小博大截断参数完整下发到 WGSL 内核，彻底消除 CPU 与 GPU 推演的规则与收益偏差。
