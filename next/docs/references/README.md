# `next/docs/references/` — 通用博弈描述语言（GGP）与不完全信息虚拟机本地文献库

本目录归档了支撑 **EasyCardAI Next (`unigame-vm` & `UniGameLM`)** 零游戏先验通用博弈虚拟机、纯整数序列世界模型及贝叶斯信息集搜索的 **16 篇核心学术论文全文 PDF**（另可结合仓库根目录 `papers/` 下的 `DouZero` 与 `PerfectDou` 论文对照查阅）。

---

## 1. 本地论文清单与核心落地映射表

| 本地 PDF 文件 | 作者与发表年份 | 核心理论 / 算法贡献 | 落地到 `unigame-vm` 的具体模块与章节 |
| --- | --- | --- | --- |
| [`2011_Thielscher_GDL_II_Incomplete_Information_Games.pdf`](./2011_Thielscher_GDL_II_Incomplete_Information_Games.pdf) | Thielscher (*KI / AAAI*, 2010–2011) | 提出 `GDL-II` 不完全信息通用博弈描述语言：引入虚拟自然角色 **`random`**（统一洗牌/掷骰随机源）、观测谓词 **`sees(r, p)`** 与同步联合动作 `M` 语义 | `05_unigame` §2.1 & §3.5：确立 `random` 角色与“客观状态转移 vs 权限观测投影分离”底层模型 |
| [`2013_Font_CGDL_Card_Game_Description_Language.pdf`](./2013_Font_CGDL_Card_Game_Description_Language.pdf) | Font, Mahlmann, Manrique, Togelius (2013) | 提出首个纸牌上下文无关文法 `G_cardgame`（牌位置 `L`、双筹码位置 `Stash/Bet`、玩家阶段状态 `next/done/out`）及演化生成纸牌思想 | `03_vm` §3.1 阶段内玩家配平状态机及语法变异约束；规避其静态优先级与单向阶段的局限 |
| [`2016_Bell_Goadrich_RECYCLE_CardStock.pdf`](./2016_Bell_Goadrich_RECYCLE_CardStock.pdf) | Bell & Goadrich (*Game & Puzzle Design*, 2016) | 提出纸牌描述语言 `RECYCLE` 与引擎 `CardStock`：**物理位置与虚拟记忆槽 `mem` 分离**、嵌套循环 `stage` 与动态赋分 `PRECEDENCE` | `03_vm` §2.3 虚拟记忆槽、动态权重算子与嵌套阶段栈；并用位图可见性与抢占窗口补齐其三大局限 |
| [`2016_Schofield_Thielscher_GGP_Imperfect_Information_GDL_II.pdf`](./2016_Schofield_Thielscher_GGP_Imperfect_Information_GDL_II.pdf) | Schofield & Thielscher (*JAIR*, 2016) | 给出 `GDL-II` 信息集粒子滤波采样，严格证明 **`ChoiceFactor`（合法分支数倒数加权，Eq. 3–8）** 对消除非均匀分支采样偏差的必要性 | `03_vm` §4.2 & `02_unicardlm` §3.2：暗牌重采样纳入历史分支策略归一化因子，防止三门问题式统计偏差 |
| [`2017_Thielscher_GDL_III_Epistemic_General_Game_Playing.pdf`](./2017_Thielscher_GDL_III_Epistemic_General_Game_Playing.pdf) | Thielscher (*IJCAI*, 2017) | 提出认知博弈语言 `GDL-III`（`knows` 谓词），并严格证明**一旦游戏规则直接依赖玩家高阶认知结构，即使在有限状态空间上停机判定也变为不可判定（§4 图灵机归约）** | `05_unigame` §2.1：确立红线——VM 状态转移仅允许依赖客观物理状态（保证 100% 静态可证停机），认知演绎留在 `feasible_mask` 与搜索层 |
| [`2018_Kowalski_RBG_Regular_Boardgames.pdf`](./2018_Kowalski_RBG_Regular_Boardgames.pdf) | Kowalski, Mika, Sutowicz, Szykuła (*AAAI*, 2019) | 提出正则棋盘语言 `RBG`：**`Keeper` 确定性裁判自动闭包** 及 **`k-straightness` 多项式复杂度良定性定理（Theorem 3）** | `03_vm` §3.2 & `05_unigame` §3.5：将玩家决策挂起与 `keeper` 确定性结算强制切分，编译期做静态有界步长校验 |
| [`2020_Piette_Browne_Ludii_Ludemic_General_Game_System.pdf`](./2020_Piette_Browne_Ludii_Ludemic_General_Game_System.pdf) | Piette, Soemers, Stephenson, Sironi, Winands, Browne (*ECAI*, 2020) | 提出 `Ludii` 系统：将一切棋盘/手牌/牌堆/骰盅统一建模为**图容器 `Container = <V, E>`** 与物件 `Component`，每格存 `(what, who, count, state, hidden, playable)` 位压缩 `ChunkSet` | `05_unigame` §2.2 & §3.2：用统一带权限图容器 **`Box(sites, edges, vis_mask)`** 消除“手牌/底牌/暗盒/棋盘”专用概念，同时规避其 Java 类语法关键字爆炸 |
| [`2021_Piette_Browne_Ludii_Game_Logic_Guide.pdf`](./2021_Piette_Browne_Ludii_Game_Logic_Guide.pdf) | Piette, Soemers, Stephenson, Browne (2021) | 详述 `Ludii` 底层实现：7 种 `ContainerState` 变体与 **6 维细粒度隐藏向量（`hidden / hiddenWhat / hiddenWho / hiddenCount / hiddenState / hiddenValue`，§3.1 p.13,37）** | `05_unigame` §3.2：在通用容器 `Box` 中拆解“位置存在可见（牌背/暗棋）”与“物件身份可见（牌面）”，原生统一卡牌与军棋/暗棋 |
| [`2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf`](./2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf) | Kovařík, Schmid, Burch, Bowling, Lisý (*AIJ*, 2022) | 提出 **分解观测随机博弈（FOSG）**：公/私观测分解、子集共同知识 $(O_P)_{P \subseteq N}$ 与 `1-Timeable` 完美记忆等价定理 | `01_vm` & `05_unigame` §3.2：将容器与变量的 `vis_mask: u16` 严格对齐到 FOSG 子集观测格，自动保证完美记忆 |
| [`2024_Soemers_Piette_Ludii_GDL_is_Universal.pdf`](./2024_Soemers_Piette_Ludii_GDL_is_Universal.pdf) | Soemers, Piette, Stephenson, Browne (*IEEE CoG*, 2024) | 证明 `Ludii` 对任意有限不完全信息随机博弈的普适性，同时暴露其需复制 $(k+1)|S|$ 节点子图并手动重置空位 `Hidden` 的底层笨重性（Fig. 3–4） | `05_unigame` §2.2：揭示为何可见性必须是容器与变量的原生硬件权限位，而非手工打补丁 |
| [`2024_Morenville_Piette_Belief_Stochastic_Game.pdf`](./2024_Morenville_Piette_Belief_Stochastic_Game.pdf) | Morenville & Piette (*CG*, 2024) | 提出 **信念随机博弈（Belief-SG）**：将逐实例可行类型域 $\theta(p)$ 更新下沉到游戏引擎统一维护 | `03_vm` & `05_unigame` §3.2：保留逐实体 `public_feasible: u128` 硬件演绎掩码，实现 $O(N)$ 中局无冲突重采样 |
| [`2024_GO_MCTS_Observation_Space_Card_Games.pdf`](./2024_GO_MCTS_Observation_Space_Card_Games.pdf) | Dalgaard et al. (arXiv:2404.13150, 2024) | 提出观测空间 MCTS、`ArgmaxVal*` 先验截断与离散结局分布价值头 | `02_unicardlm` §2.3 & §3.1：离散分布价值头与高速编译态叶节点推演 |
| [`2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf`](./2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf) | Verlaine & Piette (UCLouvain, 2025) | 在 `Ludii` 中实验卡牌原语，实测暴露 **32-bit `ChunkSet` 超过 32 种牌退化为 `Largepieces` 列表且与 `Stacks` 冲突（§5.1.1）**，德扑/红心大战仍因暗信息复杂列为未实现未来工作（§5.2–5.3） | `05_unigame` §2.2 & §3.1：直接以原生 `u128`（128 种物件位宽）+ 统一 `Escrow` 账本与权限容器攻克 `Ludii` 卡牌瓶颈 |
| [`2025_Can_LLMs_Master_Complex_Card_Games.pdf`](./2025_Can_LLMs_Master_Complex_Card_Games.pdf) | 清华 / 北邮 / 智谱团队 (arXiv:2509.01328, 2025) | 验证单一 Transformer 在 8 款复杂牌类跨游戏联合训练可行性，指出纯文本混训冲突与团队搭便车噪声 | `02_unicardlm` §4：采用 `|V|=1024` 纯整数对称置换分词彻底消除自然语言文本先验冲突 |
| [`2025_Miernik_Kowalski_Szykula_Regular_Games_Automata_GGP.pdf`](./2025_Miernik_Kowalski_Szykula_Regular_Games_Automata_GGP.pdf) | Miernik, Szykuła, Kowalski et al. (*AAAI*, 2026 / arXiv:2511.10593) | 提出最新自动机通用博弈系统 **Regular Games (RG)**：**高层 `HRG`/DSL -> 底层极简 NFA 状态机（仅 `const/type/var` + `keeper/random`）** 双层编译架构，比 `Ludii` 快 10~20 倍；同时证明无约束步内循环导致合法步判定 **EXPSPACE-complete（Theorem 2/4）** 且尚未支持卡牌位棋盘（§5） | `05_unigame` §2.3 & §3：全面吸收“高层 TS 标准库 -> 底层极简 `keeper/random/player` 自动机”双层编译范式，并用**守恒 `Box` + 静态无环步长证明 + 128-bit 向量匹配协处理器**解决其 EXPSPACE 爆炸与卡牌组合空白 |
| [`2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf`](./2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf) | Goadrich, Morenville, Piette (*CG*, 2026) | 发布 21 款传统暗牌基准集 **Valet**，归纳 **7 种信息暴露/演绎机制（`Public / Hidden / Private / Back / Taken / Shared / Deduction`）** | `05_unigame` §3.2 & §5：作为 `unigame-vm` 容器与变量权限系统的 7 维信息流完备性检验基准 |

---

## 2. 补充说明

- 除上述 16 篇本地 PDF 外，单游戏自博弈强化学习与完美信息蒸馏基线论文已存放于仓库根目录 `papers/`：
  - `papers/2106.06135_DouZero_ICML2021.pdf`（Zha et al., ICML 2021）
  - `papers/2203.16406_PerfectDou_NeurIPS2022.pdf`（Yang et al., NeurIPS 2022）
- 开源实现对照代码位于 `thirdparty/`（已精简保留 `DanLM`、`FableDan`、`Mortal`、`REBEL`、`han-card-tracker`、`DouZero_For_HLDDZ_FullAuto`）。
