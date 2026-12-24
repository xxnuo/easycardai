# 通用规则虚拟机（`unicard-vm`）形式化理论基础、内存布局与字节码指令集规范

> 状态：文献精读落地定稿（v0.2）
> 所在模块：`easycardai/next/vm/`（Rust 核心 + `PyO3` 零拷贝绑定）
> 理论溯源：见 [`references/README.md`](./references/README.md) 归档的 11 篇核心论文全文

---

## 1. 形式化数学地基：融合 `FOSG`、`Belief-SG` 与 `RBG`

传统游戏引擎要么像 `OpenSpiel` 那样每款游戏手写一个 C++ 类（丧失零先验规则泛化能力），要么像 `GDL-II` 那样依赖一阶逻辑Datalog求值（推理复杂度高达 `EXPTIME-complete`，无法满足 `0 ~ 9s` 树搜索吞吐 `[Kowalski2018, Table 1]`）。

`unicard-vm` 建立在以下三项经过严格证明的现代博弈论形式化结合点之上：

### 1.1 子集分解观测随机博弈（Coalition-Factored `FOSG`）
依据 **Kovařík, Schmid, Burch, Bowling, Lisý (2022)** [`2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf`, §2.2 & Footnote 8, Theorem 3.6/3.10]：
- 经典扩展式博弈（EFG）将不可区分历史粗暴打包，不可逆地丢失了「公共常识（Common Knowledge）」与「非行动玩家在回合外获得的观测」（§3.3），导致无法通用地划分子博弈。
- `unicard-vm` 直接实现 **FOSG 子集分解推广模型** $\mathcal{G} = \langle \mathcal{N}, \mathcal{W}, w_{\text{init}}, \mathcal{A}, \mathcal{T}, \mathcal{R}, (\mathcal{O}_P)_{P \subseteq \mathcal{N}} \rangle$：
  1. 任意非空玩家子集 $P \subseteq \{0, \dots, N-1\}$ 唯一对应一个 $N$-bit 观察者位图 `mask` $\in [1, 2^N - 1]$；
  2. `mask == (1 << N) - 1` 对应全体公共观测 $\mathcal{O}_{\text{pub}}$，唯一诱导公共状态树 $\mathcal{S}_{\text{pub}}$（Definition 3.4）；
  3. `mask == (1 << i)` 对应纯私有观测 $\mathcal{O}_{\text{priv}}(i)$；多 bit 置位（如 `0b0011`）精确表达换三张、进贡还贡中的**子集共同知识**（Footnote 8）；
  4. **严格 `1-Timeability` 保证（Theorem 3.10）**：每次世界状态发生原子转移，VM 必定生成一条全员可见的 $\mathcal{O}_{\text{pub}}$ 事件头（即使牌面隐藏，搬运源容器、目标容器与粒子数量也公开同步），从数学上杜绝病态的「厚公共集（Thick Public Sets）」与记忆失步。

### 1.2 虚拟机内建确定性信念削减（`Belief-SG` + `Valet` 7 维信息完备性）
依据 **Morenville & Piette (2024)** [`2024_Morenville_Piette_Belief_Stochastic_Game.pdf`, §3.1–3.2] 与 **Goadrich, Morenville, Piette (2026)** [`2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf`, Table 2 & §3.4]：
- 传统固定牌池博弈属于典型的**「位置/归属容器已知，仅粒子具体类型值未知（Known Positions, Unknown Identities）」**博弈（`Belief-SG` §3.1）。
- `Valet (2026)` Table 2 总结了传统纸牌隐藏与揭露信息的 **7 大完备原语**，并在 §3.4 实测中发出关键警示：CardStock 的 MCTS 在 `Go Fish`、`Crazy Eights` 等游戏上表现不佳，根因在于**重采样仅考虑了静态可见性，忽略了由历史动作前置条件暴露出的演绎信息（`Deduction`）**。
- `unicard-vm` 将这 7 种信息机制全部硬件化为物理粒子实例上的两个位图（零外部手工编码）：

| `Valet (2026)` 信息机制 | `unicard-vm` 底层状态实现 | 自动更新触发条件 |
| --- | --- | --- |
| **1. Public**（明牌打出/翻开） | `known_mask = (1 << N) - 1`, `feasible_mask = 1 << type_id` | 移入公开区或执行明牌指令 |
| **2. Hidden**（牌山/盲废牌堆） | `known_mask = 0`, `feasible_mask` 保留当前未锁定牌种域 | 洗牌初始化 |
| **3. Private**（发入私有手牌） | `known_mask \|= (1 << owner)` | 发牌或暗摸（本人已知，他人未知） |
| **4. Back**（多牌背/子牌堆区分） | 初始化 `feasible_mask = back_domain_lut[back_tag]` | 开局实例化牌堆时按牌背类型收缩初始可行域 $\theta(p)$ |
| **5. Taken**（公开牌收入暗手牌） | 保留原 `known_mask = ALL_PUBLIC` 不清零！ | 斗地主明底牌入地主手、麻将副露/金拉米捡弃牌；仅当容器被显式 `Shuffle` 时才退化回容器级未知 |
| **6. Shared**（私有牌暗传他人） | `known_mask \|= (1 << receiver)`（原 `sender` 位保留！） | 换三张、进贡还贡、Cribbage Crib、Cuckoo 换牌 |
| **7. Deduction**（动作演绎排除） | **自动位与削减 `feasible_mask &= !excluded_types`** | 玩家走入带否定容器谓词（如 `Count(HAND where Suit==Lead) == 0` 断门垫牌，或必管规则下 `Pass`）的分支时，VM 自动对该容器当时在场的所有实例永久清零被排除牌种位！ |

### 1.3 `RBG` 有界直线性（`k-straightness`）与确定性裁判闭包（`Keeper Completion`）
依据 **Kowalski et al. (2018)** [`2018_Kowalski_RBG_Regular_Boardgames.pdf`, §2 `Keeper`, Proposition 1 & Theorem 3]：
- **避免 `Ludii` 32-bit 位集溢出坑**：**Verlaine & Piette (2025)** [`2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf`, §5.1.1] 指出 Ludii 默认采用 32-bit chunk 优化棋子类型，一旦牌种超过 32 种就退化为慢速 `Largepieces` 动态列表并与堆叠冲突。`unicard-vm` 原生采用 **`u128` 牌种位掩码（支持 `MAX_TYPES = 96 <= 128`，单指令位运算）**。
- **`Player Choice` 与 `Keeper Completion` 严格切分**：玩家动作仅包含纯粹的「选择（Selection）」，选择一旦提交，控制权立即切入确定性裁判 **`Keeper`（`->>`）**，由 VM 连续自动执行后续所有的牌面转移、记忆槽更新、吃墩赢家判定、发牌补牌、流局/终局检查与账本划账，直至停在下一个需要玩家做非平凡选择（或随机发牌）的暂停点。
  - **MCTS 极速红利**：在任意搜索节点调用 `legal_actions()` 仅需评估当前决策点的选择谓词（多项式复杂度 $O((|R|\cdot|S|)^k)$，Theorem 3），**完全不需要为未选中的分支预跑后续 `Keeper` 结算**！

---

## 2. 零堆分配双视图状态帧 `VmState`（Rust 栈内存规格）

整个运行时可变状态严格禁用 `Vec`、`Box`、`HashMap` 等任何堆指针，实现 `#[derive(Clone, Copy)]`，使 MCTS 节点分叉克隆降为几十纳秒的连续栈拷贝：

```rust
pub const MAX_CARDS: usize = 256;      // 覆盖 1~3 副扑克 (54~162) 与全花麻将 (144)
pub const MAX_TYPES: usize = 96;       // <= 128，完美契合原生 u128 位运算
pub const MAX_ZONES: usize = 24;       // 牌山、废牌堆、公共桌面及最多 10 名玩家的手牌/副露/得分墩
pub const MAX_SEATS: usize = 10;       // 支持 2..=9 人可变人数对局与虚拟自然随机源
pub const MAX_MEM_SLOTS: usize = 8;    // RECYCLE 风格虚拟引用记忆槽 (LEAD / LAST_PLAY / WILD 等)
pub const MAX_STAGE_DEPTH: usize = 4;  // RECYCLE 风格嵌套循环阶段栈深度
pub const MAX_POTS: usize = 10;        // 分段托管底池/边池/立直供托池

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CardInst {
    pub type_id: u8,           // 真实物理牌种 (仅上帝视角与 known_mask 命中者可读)
    pub zone_id: u8,           // 当前所在物理容器 ID
    pub back_tag: u8,          // 牌背子牌堆标签 (Valet "Back" 原语)
    pub order_idx: u8,         // 有序栈容器 (如牌山 FIFO) 内的相对层序
    pub known_mask: u16,       // FOSG 子集观察者位图 (bit i == 1 表示座位 i 知晓 type_id)
    pub public_feasible: u128, // Belief-SG 公共演绎可行牌种位图 (断门/必管过牌自动清零对应位)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemPlaySlot {
    pub occupied: bool,
    pub owner_seat: u8,
    pub tier: u8,              // 声明压制层级 (0=普通牌型, 1+=软炸/硬炸/同花顺/天王炸)
    pub primary_key: i16,      // 声明主序数比较键 (解决百搭牌多解歧义)
    pub shape_sig: u32,        // 规范化形状签名 (模板 ID + 长度 L + 翼参数)
    pub lead_attr0: i16,       // 领出花色/门类属性 (服务于 RECYCLE 跟花色与吃墩判定)
    pub card_count: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct StageFrame {
    pub stage_pc: u16,         // 当前阶段字节码入口偏移 (RBG Brzozowski 索引 r)
    pub current_seat: u8,      // 当前焦点座位
    pub next_override: i8,     // RECYCLE (cycle next target) 覆写寄存器 (-1 表示默认步进)
    pub step_dir: i8,          // +1 顺轮转 / -1 逆轮转
    pub seat_status: [u8; MAX_SEATS], // CGDL 状态: 0=Next(待行动), 1=Done(本阶段配平), 2=Out(弃牌/已胡离场)
    pub consecutive_passes: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EscrowPot {
    pub amount: i64,
    pub eligible_mask: u16,    // 有资格争夺该主池/边池的座位位图
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VmState {
    // 1. 双视图粒子区：实例表 (服务于发牌、可见性与重采样) + 直方图/位图镜像 (服务于微秒级模式求解)
    pub num_cards: u16,
    pub instances: [CardInst; MAX_CARDS],
    pub zone_counts: [[u8; MAX_TYPES]; MAX_ZONES],
    pub zone_presence: [u128; MAX_ZONES],
    pub zone_totals: [u16; MAX_ZONES],

    // 2. RECYCLE 虚拟记忆槽 (不占物理牌守恒配额)
    pub mem_slots: [MemPlaySlot; MAX_MEM_SLOTS],

    // 3. 动态座位、阵营与会计账本
    pub num_seats: u8,
    pub active_mask: u16,
    pub team_id: [u8; MAX_SEATS],
    pub team_known_mask: [u16; MAX_SEATS], // 支持找朋友/保皇暗盟友动态揭晓
    pub stack: [i64; MAX_SEATS],           // 当前筹码/积分余额
    pub cap: [i64; MAX_SEATS],             // 破产保护/封顶上限
    pub current_bet: [i64; MAX_SEATS],     // CGDL KJ1 当前街累计下注额
    pub seat_mult: [i32; MAX_SEATS],       // 个人独立乘数 (如单农民超级加倍)
    pub global_mult: i32,                  // 全局乘数 (抢庄/炸弹翻倍)
    pub counters: [i32; 16],               // 通用规则寄存器 (如 trump_suit, level_rank, handicap 让牌数)
    pub pots: [EscrowPot; MAX_POTS],

    // 4. 控制流栈与同步屏障缓冲
    pub stage_sp: u8,
    pub stage_stack: [StageFrame; MAX_STAGE_DEPTH],
    pub pending_mode: u8,                  // 0=Keeper, 1=Sequential, 2=SimultaneousBarrier, 3=PriorityClaim
    pub barrier_submitted_mask: u16,       // 同步盲选已提交座位掩码
    pub step_count: u16,                   // 防合成规则死循环步数计数器 (max_steps_guard)
}
```

### 静态牌种属性表 `CompiledCardMeta`（编译期只读共享，不占 `VmState` 拷贝体积）
为彻底解决「掼蛋级牌提权比大小但仍留原位凑顺子」与「`A` 在 `A-2-3-4-5` 和 `T-J-Q-K-A` 双端成顺」的冲突，静态属性与动态比较分离：
- `attr_suit: i16`（等价门类/花色维度）；
- `base_power: i16`（基础大小序，运行时可通过 `Precedence` 规则叠加级牌或主花色动态提权权重）；
- `seq_coords: [i8; 2]`（顺子连续轴坐标，无连续性字牌设为 `[-1, -1]`，单坐标普通数牌如 `7` 设为 `[7, -1]`，双端牌 `A` 设为 `[1, 14]`）；
- `intrinsic_points: i16`（牌面内禀分值，如升级中的 `5/10/K` 分、红心大战中的红桃 `1` 分与黑桃 Q `13` 分）；
- `wild_flag_expr: u8`（指向规则寄存器中的动态百搭判定条件，支持固定红中百搭、翻牌定天地双癞子、红桃当前级牌逢人配）。

---

## 3. `unicard-vm` 核心字节码指令集（24 条正交 ISA）

外部声明式 JSON/TOML 规则经 `Canonical IR` 标准化后，编译为以下四组共 **24 条零游戏先验字节码指令**：

### A. 随机源与物理准备指令（Chance / Setup Ops）
1. `OP_SHUFFLE(zone_id, cluster_kappa_q8)`：洗混指定容器（`kappa=0` 标准均匀 Fisher-Yates；`kappa>0` 按同点数团簇切牌模拟《欢乐斗地主》不洗牌高炸弹分布），并重置该容器内实例的 `known_mask = 0`。
2. `OP_DEAL(from_zone, target_selector, count_expr, visibility_mode)`：支持单发或全员轮发（`PrivateOwner` / `AllPublic` / `BlindAllZero`），`dead_wall_reserve` 参数可保护牌山尾部死墙。
3. `OP_REVEAL_ZONE(zone_selector, target_mask_expr)`：动态修改指定容器内所有粒子的 `known_mask |= target_mask`（一行实现斗地主「明牌 ×5」、亮底牌或终局摊牌 Showdown）。
4. `OP_PEEK_ATTR_TO_REG(zone_id, pos, attr_idx, dst_reg)`：读取指定位置牌的属性写入寄存器（如翻牌定主花色 `Ludii SetTrump`、翻天地癞子点数）。

### B. 嵌套阶段与回合控制指令（Control & Stage Ops —— 源自 `RECYCLE` + `CGDL` + `RBG`）
5. `OP_STAGE_PUSH(loop_kind, start_seat_expr, end_pred_id)`：压入新循环阶段帧（如一轮竞价、一条下注街、一墩吃牌或主出牌循环）。
6. `OP_STAGE_POP_IF(cond_expr)`：满足终止谓词（如 `AllSeatsDoneOrOut`、手牌达让牌线、牌山耗尽）时弹出当前阶段帧。
7. `OP_CYCLE_SET(timing: Current|Next, target_seat_expr)`：`RECYCLE` 循环覆写原语——实现赢墩者接下一墩先手 `(cycle next (owner (max TRICK)))`、UNO 跳过 `(cycle current next)` 与反转 `step_dir *= -1`。
8. `OP_SEAT_STATUS(seat_expr, status: Next|Done|Out)`：更新座位阶段状态（德扑跟平置 `Done`、加注将其他在局者重置为 `Next`、弃牌或川麻血战胡牌置 `Out`）。
9. `OP_BRANCH_IF(bool_expr, jump_pc)` / `OP_HALT_TERMINAL`：确定性 `Keeper` 条件跳转与终局停机。

### C. 三类玩家决策与可行域演绎指令（Decision & `Belief-SG` Deduction Ops）
10. `OP_PROMPT_SEQ(actor_expr, choice_table_id)`：单玩家顺序决策暂停点。
11. `OP_PROMPT_SIMULTANEOUS(seat_mask_expr, choice_table_id)`：同步盲选屏障（换三张、定缺、Goofspiel 同步暗出牌），集齐所有座位选择后一次性由 `Keeper` 原子提交。
12. `OP_PROMPT_CLAIM_WINDOW(exclude_actor, claim_priority_table_id)`：越序抢牌优先级窗口（如麻将弃牌后并发检测各家 `荣和(P3) > 杠/碰(P2) > 下家吃(P1)`，最高优先级非 Pass 动作截胡并跳转阶段）。
13. `OP_CHOICE_GUARD(precond_expr, action_gen_spec, deduction_neg_mask_expr)`：
    - `choice_table` 中的单条受保护规则分支：当 `precond_expr` 成立时向合法动作列表贡献候选集；
    - **自动演绎钩子**：当玩家实际选中某分支，且该分支互斥于某个缺牌条件（如吃墩未能跟 `mem[LEAD].suit` 或必管局选择 `Pass`）时，`Keeper` 自动对该座位手牌全部物理实例执行 `inst.public_feasible &= !deduction_neg_mask`！
14. `OP_APPLY_SELECTED_MOVE(dst_zone_expr, visibility_delta, record_mem_slot)`：将玩家选定的物理牌子集移入目标容器，按规则更新 `known_mask`（如换三张 `Shared` 保留发送者位并置位接收者位），并可选写入虚拟记忆槽 `mem_slots[id]`。

### D. 记忆槽、动态偏序、阵营与账本划账指令（Memory, Precedence & Ledger Ops）
15. `OP_MEM_REMEMBER(mem_id, source_spec)` / `16. OP_MEM_FORGET(mem_id)`：`RECYCLE` 虚拟引用槽写入与清空（如一轮连续 `N-1` 家 Pass 后 `Forget(LAST_PLAY)` 开启自由领出）。
17. `OP_EVAL_TRICK_WINNER(trick_zone_mask, precedence_fn_id, dst_seat_reg)`：按动态加权函数 `Precedence(card | reg.TRUMP, mem[LEAD])` 找出本墩最大牌拥有者。
18. `OP_SET_TEAM(seat_expr, team_val_expr, team_vis_mask)`：动态阵营绑定（竞价胜出生成 `1v2`，或暗身份牌持有者绑定暗盟友）。
19. `OP_REG_ARITH(dst_reg, op, lhs_expr, rhs_expr, clamp_max)`：通用寄存器/倍率更新（如抢庄 `global_mult *= 2`、二人斗地主让牌线 `handicap = min(4, handicap + 1)`、单农民超级加倍 `seat_mult[actor] *= 4`）。
20. `OP_POT_ESCROW(seat_expr, amount_expr)` / `21. OP_POT_SLICE_SIDE_POTS()`：筹码押入托管池，并在有人 All-in 时自动按投入额切分主池与边池 `eligible_mask`。
22. `OP_POT_AWARD(pot_selector, winner_mask_expr)`：将托管池/立直供托棒划归获胜座位集合均分。
23. `OP_LEDGER_SETTLE(payer_mask_expr, payee_mask_expr, formula_ast_id)`：触发式零和划账（统一支持斗地主双方 `seat_mult` 乘积并受携带余额 `cap[i]` 破产截断、麻将点炮者单赔 vs 自摸三家均赔、吃墩 `ScorePile` 分牌差额结算）。
24. `OP_CHECK_PARTITION_WIN(zone_expr, extra_card_mem, partition_ast_id, dst_bool_reg)`：调用 `ExactPartitionMatcher` 校验容器（含点炮待响应牌）是否满足完全面子划分/七对/十三幺等成牌结构及附加役种门槛（如川麻定缺花色张数必须为 0）。

---

## 4. 模式求解与无偏暗牌重采样数学保证

### 4.1 动作表示二元组（消除百搭多解歧义）
VM 枚举出的每个合法动作固定为 16 字节紧凑值类型：
```rust
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct VmAction {
    pub kind: u8,              // Pass / PlaySubset / BetBucket / ClaimMeld / SetChoiceReg
    pub macro_bucket: u8,      // 0..31 宏观形状桶 ID (供 UniCardLM 2ms Top-16 粗筛)
    pub declared_tier: u8,     // 声明炸弹/特权层级
    pub declared_key: i16,     // 声明主比较序数
    pub declared_shape: u16,   // 模板与长度签名
    pub physical_spec: u64,    // 紧凑编码打出的物理牌种及张数 (或下注数值)
}
```

### 4.2 融合 `Belief-SG` 硬掩码、`Pointer Belief` 软先验与 `HyperPlay ChoiceFactor` 的暗牌重采样
在 `0 ~ 9s` 信息集树搜索（IS-MCTS）根节点，为当前观察者 `obs_seat` 采样暗牌世界 $w$ 时，分两步严格保证**逻辑零矛盾**与**统计无偏性**：

1. **硬可行域弧相容采样（Hard Feasibility via `Belief-SG`）**：
   - 收集所有 `(inst.known_mask & (1 << obs_seat)) == 0` 的未知物理牌实例集合 $U_{\text{inst}}$（已通过 `Taken` 或 `Shared` 换三张被 `obs_seat` 知晓的牌自动原位锁定！）；
   - 未知牌种精确余量多重集由守恒律 $\mathbf{u}_{\text{rem}} = \mathbf{u} - \mathbf{m}_{\text{known\_to\_obs}}$ 确定给出；
   - 每个未知实例槽位 $p \in U_{\text{inst}}$ 仅允许填入满足 `(p.public_feasible & (1 << type_id)) != 0` 的牌种，并以 `UniCardLM` 的 `Pointer Belief` 矩阵 $B(\text{type\_id}, p.\text{zone\_id})$ 为采样提议分布（优先分配可行域最窄的受限容器，必要时做一步增广路交换保证 100% 满足全部断门/牌背硬约束）。
2. **`ChoiceFactor` 与策略似然重要性权重（源自 `Schofield & Thielscher 2016` Eq. 5–8）**：
   - 对每个采样出的相容历史世界 $w$，回放或抽查关键信号步 $\tau \in \mathcal{H}_{\text{sig}}$（竞价、抢庄、加倍、立直、大额加注及关键弃牌），权重由归一化策略概率给出：
     $$\omega(w) \propto \prod_{\tau \in \mathcal{H}_{\text{sig}}} \Bigl((1 - \varepsilon_{j_\tau})\,\pi_{\text{fast}}\bigl(a_\tau \mid s_{j_\tau}(w, \tau)\bigr) + \frac{\varepsilon_{j_\tau}}{|\mathcal{A}_{\text{legal}}(w, \tau)|}\Bigr)$$
   - 注意第二项分母正是 **`HyperPlay` 的 `ChoiceFactor` $|\lambda(d_j)| = |\mathcal{A}_{\text{legal}}(w, \tau)|$** [`2016_Schofield_Thielscher`, Eq. 3–4]：即使在冷启动尚未训练好神经网络策略（$\varepsilon = 1$）时，该公式也自动退化为无偏的 `1 / ChoiceFactor` 粒子滤波权重，从数学上根除三门问题式（Monty Hall）分支数量不对称偏差！

---

## 5. `unicard-vm` 原型验收基准矩阵

结合 `Valet (2026)` 的 7 维信息流与东亚核心牌类，VM 完工验收必须通过以下 **6 个零游戏名纯字节码测试集（Golden Fixtures）**：
1. **Fixture-A（动态 `1v2` + 单边独立倍率）**：54 张牌，竞价移交 3 张明底牌（验证 `Taken`），单边 `×4` 超级加倍，多牌组合压制（验证 `SubsetGenerator`）；
2. **Fixture-B（可变 $N=2$ + 盲废牌堆 + 动态让牌线）**：46 张牌，9 张盲废牌容器（验证 `Hidden Dead Pool`），抢庄递增 `handicap` 且 `Count(Hand) <= handicap` 终局；
3. **Fixture-C（双副牌 `2×54` + 动态级牌百搭 + 进贡暗传）**：108 张牌，级牌 `power_rank` 提权且保留自然 `seq_coords` 组同花顺，进贡还贡（验证 `Shared` 双位 `known_mask`）；
4. **Fixture-D（吃墩跟花色 + 动态主花色 + 断门演绎）**：52 张牌，`MemSlot[LEAD]` 跟花色约束與 `Precedence` 赢墩（验证未跟花色时 `Belief-SG` `public_feasible` 自动抹零该花色位）；
5. **Fixture-E（同步屏障 + 摸打抢牌中断 + 完全覆盖划分）**：108/136 张牌，开局同步盲换 3 张（`SimultaneousBarrier`），`胡 > 杠/碰 > 吃` 抢牌窗口（`PriorityClaimWindow`）与 `ExactPartitionMatcher` + 点炮单赔/自摸众赔；
6. **Fixture-F（多人筹码托管池 + All-in 边池切分）**：`2..9` 可变人数，`EscrowPot` 主/边池自动切分与 `Out` 弃牌状态机。


## 6. `v1.0.0` 冻结版指令集与零拷贝张量桥接定型记录

1. **指令集最终收敛（7 RISC 基本块 + 4 标量/关系交互域 + 3 数学集合 VPU）**：
   - 控制流层仅保留 `GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`（8 层 `FrameStack`，`SeatRef::FromGlobalVar` 寄存器间接座位寻址，`dyn_attr_regs_mask` O(1) 动态属性刷新短路与空容器 O(1) 位点查询短路）。
   - 彻底删除 `src/machine_targeted.rs`、`CardBehaviorKind` 与 `ResponseFrame` 影子栈，卡牌静态扩展属性统一为 `CardDef.attrs: [i16; 4]` 整数 ROM 列，配合通用关系选择域 `YieldDomain::BoxItemTarget` 与容器抽样回收指令 `RandomMicroOp::DrawBox` 在外部 TypeScript 完成全部定向交互、装备落位与多级响应栈。
2. **零拷贝批量张量 C-ABI（`libunigame_vm.so`）**：
   - `unigame_batch_encode` 并行编码 `[B, max_seq_len]` `uint16` 观测序列（严格落于闭集 `0..1024`）、`[B, max_actions, 16]` `uint16` 候选动作 Token 与 `[B, max_actions]` `uint8` 合法掩码，零字符串分配，供 PyTorch / NumPy / C++ 搜索器直连。
