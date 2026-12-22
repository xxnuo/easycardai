# `next/docs/references/` — 通用卡牌数学描述与不完全信息博弈本地文献库

本目录归档了支撑 **EasyCardAI Next (`UniCard`)** 零游戏先验通用规则虚拟机（`unicard-vm`）、因果序列世界模型（`UniCardLM`）及 `0 ~ 9s` 贝叶斯信息集搜索的 **11 篇核心学术论文全文 PDF**（另可结合仓库根目录 `papers/` 下的 `DouZero` 与 `PerfectDou` 论文对照查阅）。

---

## 1. 本地论文清单与核心落地映射表

| 本地 PDF 文件 | 作者与发表年份 | 核心理论 / 算法贡献 | 落地到 `UniCard` 的具体模块与章节 |
| --- | --- | --- | --- |
| [`2013_Font_CGDL_Card_Game_Description_Language.pdf`](./2013_Font_CGDL_Card_Game_Description_Language.pdf) | Font, Mahlmann, Manrique, Togelius (2013) | 提出首个纸牌上下文无关文法 `G_cardgame`（牌位置 `L`、双筹码位置 `Stash/Bet`、玩家阶段状态 `next/done/out`）及演化生成纸牌思想 | `03_vm` §3.1 阶段内玩家配平状态机（`Next / Done / Out`）及 `Rule Fuzzer` 语法变异约束；同时规避其静态优先级与单向阶段的局限 |
| [`2016_Bell_Goadrich_RECYCLE_CardStock.pdf`](./2016_Bell_Goadrich_RECYCLE_CardStock.pdf) | Bell & Goadrich (*Game & Puzzle Design*, 2016) | 提出专职纸牌描述语言 `RECYCLE` 与引擎 `CardStock`：树状属性牌库、**物理位置与虚拟记忆槽 `mem` 分离**、**嵌套循环 `stage` 与 `cycle` 中断**、动态条件赋分 `PRECEDENCE` | `03_vm` §2.3 虚拟引用记忆槽 `MemSlots`、§2.5 动态上下文加权 `Precedence` 算子、§3.1 嵌套循环阶段栈 `StageStack[4]`；并用位图可见性与抢牌窗口补齐其 §7.1 指出的三大原生局限 |
| [`2016_Schofield_Thielscher_GGP_Imperfect_Information_GDL_II.pdf`](./2016_Schofield_Thielscher_GGP_Imperfect_Information_GDL_II.pdf) | Schofield & Thielscher (*JAIR*, 2016) | 给出 `GDL-II` 状态转移形式化定义与 `HyperPlay` 信息集粒子滤波采样，严格证明 **`ChoiceFactor`（合法分支数倒数加权，Eq. 3–8）** 对消除非均匀分支采样偏差的必要性 | `03_vm` §4.2 & `02_unicardlm` §3.2：重采样暗牌世界时必须纳入对手历史决策点的分支策略归一化因子，防止三门问题式（Monty Hall）统计偏差 |
| [`2018_Kowalski_RBG_Regular_Boardgames.pdf`](./2018_Kowalski_RBG_Regular_Boardgames.pdf) | Kowalski, Mika, Sutowicz, Szykuła (*AAAI*, 2019 / arXiv 2018) | 提出正则博弈语言 `RBG`：基于 Brzozowski 正则导数的指令下标状态机、**`Keeper` 确定性裁判自动推进闭包（`Keeper Completion`）** 及 **`k-straightness` 多项式复杂度良定性定理（Theorem 3）** | `03_vm` §3.2 将玩家 `Choice Selection` 与虚拟机 `Keeper Completion` 强制切分（MCTS 枚举合法动作无需预跑后续清场结算），以及编译期有限步长校验 |
| [`2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf`](./2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf) | Kovařík, Schmid, Burch, Bowling, Lisý (*AIJ*, 2022) | 提出 **分解观测随机博弈（FOSG）**：证明经典 EFG 不可逆地丢失了公共常识结构；给出公/私观测分解、**子集共同知识推广 $(O_P)_{P \subseteq N}$（Footnote 8）** 与 `1-Timeable` 完美记忆等价定理（Theorem 3.6, 3.10） | `01_vm` §2.2 & `03_vm` §1.1：将每张牌的 `known_mask` $N$-bit 位图严格对齐到 FOSG 子集观测格 $(O_P)_{P \subseteq N}$，每次转移全员发射公共事件以保证 `1-Timeability` 与无厚公共集 |
| [`2024_Soemers_Piette_Ludii_GDL_is_Universal.pdf`](./2024_Soemers_Piette_Ludii_GDL_is_Universal.pdf) | Soemers, Piette, Stephenson, Browne (*IEEE CoG*, 2024) | 形式化证明模块化 `Ludeme` 语法树（`Players + Equipment + Start/Play/End Rules`）对任意有限不完全信息随机扩展式博弈的图灵/博弈普适性 | `01_vm` & `03_vm`：确立用有限组合算子树（而非图灵完备任意脚本）覆盖全部传统有限牌类博弈的完备性理论依据 |
| [`2024_Morenville_Piette_Belief_Stochastic_Game.pdf`](./2024_Morenville_Piette_Belief_Stochastic_Game.pdf) | Morenville & Piette (*Computers and Games*, 2024) | 提出 **信念随机博弈（Belief-SG）**：针对“位置已知、仅牌面身份未知”的卡牌类博弈，将确定性状态估计（逐实例类型约束 $\theta(p)$ 与可行值分布 $\phi(p, v)$ 更新）下沉到游戏模型层统一维护 | `03_vm` §2.2：在 `VmState` 内建逐物理牌实例的**演绎可行牌种位掩码 `feasible_mask: u128`**，玩家触发否定前置条件分支时由 VM 自动硬性削减不可能牌种 |
| [`2024_GO_MCTS_Observation_Space_Card_Games.pdf`](./2024_GO_MCTS_Observation_Space_Card_Games.pdf) | Dalgaard et al. (arXiv:2404.13150, 2024) | 提出紧凑观测序列 Transformer + 观测空间 MCTS：提出 **`ArgmaxVal*` 先验概率阈值截断（Eq. 3）** 与 **离散结局分布价值头 $V(O) = \sum_o p(o\mid O)v(o)$（Eq. 1）**；同时暴露纯 Transformer 树内展开单步耗时 `25.6s` 的算力瓶颈 | `02_unicardlm` §2.3 & §3.1：采用**离散得分分布价值头**零误差适配推理期任意动态非线性 `Utility`（克服琴生不等式偏差），吸收 `ArgmaxVal*` 合法先验门槛防价值幻觉，并用编译态 Rust VM + `0.5M Fast Leaf Head` 将 `25.6s` 压入 `0 ~ 7.5s` |
| [`2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf`](./2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf) | Verlaine & Piette (UCLouvain, 2025) | 在 Ludii 中构建 11 个卡牌核心原语（含动态 `SetTrump`、`ValuePot`、`IsMaxAttribute/IsMinAttribute`）；实测规则语法仅需 `120 ~ 407` Token（Table 4.2），并揭示 **32-bit 位集上限在 >32 种牌时退化为慢速列表的工程教训（§5.1.1）** | `03_vm` §2.1 直接采用原生 **`u128` 牌种位掩码（`MAX_TYPES = 96`）** 彻底规避 32-bit 溢出退化；纳入 `IsMax/IsMin` 极值过滤算子；定量支撑 `Canonical IR <= 512 Tokens` 预算 |
| [`2025_Can_LLMs_Master_Complex_Card_Games.pdf`](./2025_Can_LLMs_Master_Complex_Card_Games.pdf) | 清华 / 北邮 / 智谱 / 博世团队 (arXiv:2509.01328, 2025) | 在斗地主、掼蛋、立直麻将、UNO、金拉米、德扑等 8 款复杂牌类上验证单一自回归 Transformer 跨角色与跨游戏联合微调可行性，指出规则相近牌类正向迁移、纯文本异构混训存在冲突及仅筛胜方数据导致农民搭便车噪声 | `02_unicardlm` §4：抛弃自然语言文本提示词改用纯数学规则头 + `256` 原子词表消除文本混训冲突，并用 `R-NaD` 逐座位反事实优势更新消除团队胜方“猪队友搭便车”低质样本污染 |
| [`2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf`](./2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf) | Goadrich, Morenville, Piette (*CG* 2026 / arXiv:2603.03252) | 发布 21 款跨文化传统暗牌基准集 **Valet**，归纳 **7 种信息隐藏/暴露机制（Table 2：`Public / Hidden / Private / Back / Taken / Shared / Deduction`）**，实测指出仅按可见性采样而不追踪历史动作演绎（`Deduction`）会导致 MCTS 性能崩溃（§3.4） | `03_vm` §1.2 & §5：以 `Valet` 7 维信息流矩阵 + 东亚组合/抢牌扩展作为 `unicard-vm` 的完备性验收标准，通过 `known_mask` + `back_tag` + `feasible_mask` 实现 7 维信息流 100% 硬件级追踪 |

---

## 2. 补充说明

- 除上述 11 篇本地 PDF 外，单游戏自博弈强化学习与完美信息蒸馏基线论文已存放于仓库根目录 `papers/`：
  - `papers/2106.06135_DouZero_ICML2021.pdf`（Zha et al., ICML 2021）
  - `papers/2203.16406_PerfectDou_NeurIPS2022.pdf`（Yang et al., NeurIPS 2022）
- 开源实现对照代码位于 `thirdparty/`（已精简保留 `DanLM`、`FableDan`、`Mortal`、`REBEL`、`han-card-tracker`、`DouZero_For_HLDDZ_FullAuto`）。
