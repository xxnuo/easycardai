# 零游戏标签通用规则虚拟机（Zone-Multiset VM）与 Canonical IR 数学规范

> 状态：阶段性设计定稿（v0.2 文献落地版，底层字节码与栈内存结构详参 [`03_vm_formal_theory_and_isa.md`](./03_vm_formal_theory_and_isa.md)）
> 职责定位：**无需训练的纯确定性代码程序**（「牌桌合规裁判 + 0~9s 树搜索推演沙盘 + 自博弈发牌结算器」），严禁硬编码任何具体游戏的名称或专属分支。
> 核心文献引用：本地 [`references/`](./references/README.md) 下的 `FOSG` (Kovařík et al., 2022)、`Belief-SG` (Morenville & Piette, 2024)、`RECYCLE/CardStock` (Bell & Goadrich, 2016)、`RBG` (Kowalski et al., 2018)、`Ludii-Card` (Verlaine & Piette, 2025) 与 `Valet` (Goadrich et al., 2026)。

---

## 1. 固定牌池粒子与严格守恒定律

### 1.1 二维/多维离散粒子多重集 $\mathcal{U}$
系统不内置“黑桃”“红中”“大王”等概念。任何游戏的整副牌由输入牌表 $\mathcal{U}$ 定义（规避 `Ludii` 32-bit 位集在 >32 种牌时退化为慢速动态列表的缺陷 [`2025_Verlaine_Piette_Introducing_Card_Games_in_Ludii.pdf`, §5.1.1]，统一采用原生 `u128` 牌种位掩码支持 $K \le 96$，并将「压制大小序 `base_power`」与「双端顺子连续坐标 `seq_coords`」解耦）：

```text
CardDef := (type_id: u16, attr_suit: i16, base_power: i16, seq_coords: [i8; 2], points: i16, total_count: u8)
```

- `type_id`：`0 .. K-1`（封闭连续编号，通常 $K \le 96$）；
- **全域守恒不变量**：任意时刻 $t$，所有物理容器 $z \in \mathcal{Z}$ 内的粒子多重集向量之和恒等于常量 $\mathbf{u}$（跨回合上下文引用另由不占物理配额的 `RECYCLE` 风格虚拟记忆槽 `MemSlots` 承载 [`2016_Bell_Goadrich_RECYCLE_CardStock.pdf`, §3.2.1]）：
  $$\sum_{z \in \mathcal{Z}} \mathbf{m}_z(t) \equiv \mathbf{u}$$

---

## 2. 容器（Zones）、`FOSG` 位图可见性与 `Belief-SG` 演绎可行域

### 2.1 容器结构
每个物理容器 $z \in \mathcal{Z}$ 由 `(zone_id, owner_seat: Option<u8>, ordering: Unordered | FIFO_Stack)` 定义，可承载任意游戏的牌山、手牌、底牌、弃牌河、副露区、吃墩得分牌堆或**整局不发的桌下盲废牌堆（如二人斗地主 9/17 张死牌池）**。

### 2.2 观察者位图 `known_mask` 与可行域位掩码 `public_feasible`
严格对齐 **FOSG 子集分解观测理论** $(O_P)_{P \subseteq \mathcal{N}}$ [`2022_Kovarik_Lanctot_FOSG_Factored_Observation_Stochastic_Games.pdf`, §2.2 Footnote 8 & Theorem 3.10] 与 **Belief-SG 内建状态估计模型** [`2024_Morenville_Piette_Belief_Stochastic_Game.pdf`, §3.1]，每个物理粒子实例同时携带：
1. **`known_mask: u16`**：第 $i$ 位为 `1` 当且仅当座位 $i$ 确切观察到了该粒子实例的 `type_id`；
2. **`public_feasible: u128`**：公共确定性可行牌种位掩码（初始由牌背标签 `back_tag` 设定，当玩家触发断门垫牌或必管局 `Pass` 等否定前置条件分支时，由 VM 自动位与抹零被排除的牌种位，彻底解决 `Valet 2026` 实测指出的仅按静态可见性采样导致 MCTS 失效的痛点 [`2026_Goadrich_Morenville_Piette_Valet_Card_Games_Testbed.pdf`, Table 2 & §3.4]）：

| 典型博弈场景 | `known_mask`（4 人局示例） | 物理与信息含义 |
| --- | --- | --- |
| 未摸牌山 / 二人场桌下盲废牌堆 / 炸金花闷牌 | `0b0000` | 全场无人知晓具体牌面（但 `public_feasible` 持续受牌背与演绎约束收缩） |
| 座位 0 的常规私有手牌 / 庄家 0 暗扣的底牌 | `0b0001` | 仅座位 0 知晓具体身份，其余座位仅见数量与可行域 |
| **换三张 / 进贡还贡**（座位 0 暗传给座位 1 的牌） | `0b0011` | 牌已在座位 1 手中，**座位 0 和 1 均确切知晓（FOSG 子集共同知识），座位 2、3 不知晓** |
| 桌面公开出牌 / 明底牌入地主手（`Taken`）/ 明牌 ×5 | `0b1111` | 全员公开可见（即使并入暗手牌，在未显式洗混前 `known_mask` 保持全 1 自动记牌） |

- **信息集投影算子 `Observe(State, seat=i)`**：通用虚拟机向座位 $i$ 暴露信息集时，自动将所有 `(known_mask & (1 << i)) == 0` 的粒子抹除 `type_id`，仅暴露容器未知容量计数与 `public_feasible` 硬可行域，从根源上通过防作弊校验（Anti-Cheating Guarantee）。

---

## 3. 动态座位寄存器与通用会计守恒账本

为无差别覆盖动态抢庄结盟、暗盟友、单边独立加倍、德扑分段边池、麻将点炮/自摸与跨局破产封顶，虚拟机维护以下标准寄存器组：

### 3.1 座位与阵营状态（支持任意可变人数 $N \in [2..9]$）
- `num_seats: u8`：本局参与座位数 $N$；
- `active[0..N-1]: bool`：在局标志（德扑弃牌 Fold、川麻血战胡牌离场后置 `false`）；
- `turn_dir: i8`：轮转步进方向（`+1` 或 `-1`，支持 UNO 反转与跳步）；
- `team[0..N-1]: u8` + `team_known_mask[0..N-1]: u16`：
  - 各自为战初始化为 `[0, 1, ..., N-1]`，固定对家初始化为 `[0, 1, 0, 1]`；
  - 动态 1 打 2（如斗地主）初始为 `UNSET`，竞价阶段胜出者 $k$ 触发赋值 `team[k]=0, others=1` 且 `team_known_mask = ALL_PUBLIC`；
  - 暗盟友（如保皇、五人找朋友升级）初始绑定到特定身份粒子的持有者，`team_known_mask` 仅对知情者置 `1`，亮出该粒子时自动转为 `ALL_PUBLIC`。

### 3.2 托管池（Escrow Pots）与触发式划账账本（Ledger）
- **数值寄存器**：
  - `stack[0..N-1]: i64`：各座位携带筹码/积分余额（含破产截断上限 `cap[i]`）；
  - `mult[0..N-1]: i64` + `global_mult: i64`：个人独立乘数（如单农民点超级加倍 `mult[i] *= 4`）与全局乘数（抢庄/炸弹翻倍，受 `mult_cap` 封顶限制）；
  - `counters[0..C-1]: i64`：规则自定义整数计数器（如二人斗地主抢庄触发的**让牌计数器 `handicap += 1`**、连庄本场数等）；
  - `pots: Vec<EscrowPot>`：公共托管池列表，每个池记录 `(amount, eligible_seats_mask)`（原生自动处理德扑多人 All-in 主池/边池切分，以及麻将立直 1000 点供托棒跨流局留存）。
- **原子划账指令**：
  - `Escrow(seat, pot_id, amount)`：从 `stack[seat]` 押入托管池；
  - `Settle(from_set, to_set, amount_ast)`：按规则公式（如 `base * global_mult * mult[winner] * mult[loser]`，并在两端按 `cap[i]` 截断）执行零和划账；原生区分「全体在局者均摊赔付（麻将自摸）」与「最后动作触发者单家包赔（麻将点炮）」。
- **跨局终局非线性效用函数 `Utility(final_stacks)`**：
  - 支持 `Linear`（常规现金/积分局）、`CappedLinear`（欢乐豆破产保护局）、`RankStep / ICM`（立直麻将 All-Last 顺位马点与锦标赛名次奖励）。

---

## 4. 阶段流转与多重集模式代数（Rule AST）

### 4.1 三种标准阶段调度原语（Phase Scheduling）
规则阶段图中的每个节点指定以下三种行动调度模式之一：
1. **`Sequential(actor_expr)`**：单座位行动（常规出牌、摸牌、下注、顺序叫分）；
2. **`SimultaneousBarrier(seat_mask)`**：多座位同时盲选提交（如开局换三张、川麻定缺、同时盲选加倍），集齐所有应答后一次性原子执行转移；
3. **`PriorityClaimWindow(candidate_seats, priority_order)`**：非顺序抢占响应窗口（如某家弃牌后，其余各家按 `终局成牌(胡) > 四张组(杠) > 三张组(碰) > 下家顺组(吃)` 优先级裁决，获胜者直接夺取下一阶段行动权）。

### 4.2 多重集组合谓词树（Pattern AST）与分层偏序
合法动作筛选与成牌判定共享同一套多重集代数算子（开局预编译为位图查找表与紧凑字节码）：
- **百搭展开算子 `WildMap(W_predicate -> Target_domain)`**：声明当前哪些粒子可作为万能牌替代目标域（统一覆盖无癞子、天地双癞子、红桃级牌逢人配、红中癞子麻将）；
- **基础块算子 `RunBlock(len=L, mult=r, step=Δ, attr_eq=mask)`**：
  - 单张 `(1,1,0)`、对子 `(1,2,0)`、刻子/三张 `(1,3,0)`、四炸/杠 `(1,4,0)`、顺子 `(L,1,1)`、连对/钢板 `(L,2/3,1)`、同花顺 `(L,1,1, attr0_eq)`；
- **复合算子 `Compose(blocks, wing_constraints)` / `RecursiveMeld(k_melds, pair_head)`**：
  - 统一表达三带一/二、飞机带翅膀（要求翼牌不与主轴同点或禁带王）、德扑最佳 5 张成牌，以及麻将 $k \times \text{面子} + 1 \times \text{雀头}$ / 七对 / 十三幺；
- **分层偏序比较 `(Tier: u8, PrimaryKey: i32, ShapeSignature: u32)`**：
  - `Tier == 0`：要求 `ShapeSignature` 完全一致且 `PrimaryKey` 严格递增；
  - `Tier >= 1`（特权/炸弹层）：高 `Tier` 无条件压制低 `Tier`，同 `Tier` 内比 `PrimaryKey`（原生支持 `软炸 < 硬炸 < 纯癞子炸 < 王炸` 或 `四炸 < 五炸 < 同花顺 < 六炸` 任意配置）。

---

## 5. 规则规范化编译器（Canonical IR）与 16 维静态探针

为防止同义规则不同写法干扰模型理解，并解决长尾计分细则（如国标麻将 81 番）导致规则序列过长的问题，建立两级编译前端：

1. **Canonical IR 标准化**：
   - 对所有布尔交换律分支（`OR / AND`）、无序模式列表按抽象语法树哈希字典序唯一重排、折叠常量并消去冗余节点，确保**语义等价的规则 100% 编译为同一串 Canonical Rule Tokens**。
2. **核心机制与长尾算分解耦 + 16 维 VM 规则探针**：
   - 全部精确番种/役种计分表编译为 VM 内部字节码，在树搜索终局节点以微秒级零误差求值；
   - 开局编译完成后，VM 自动执行一次毫秒级静态结构分析与极速随机模拟（100 局微采样），生成 **16 维归一化规则特征探针（Rule Probe Vector）** 注入模型前缀（包含：初始手牌占总池比、隐藏盲池占比、百搭牌密度、平均每步合法分支因子对数、可否主动过牌、单次动作最大赔率放大倍数、终局触发类型分布与得分偏度）。

---

## 6. 跨牌类表达完备性对照表

| 代表玩法（仅作人工核对，不输入系统） | $N$ 与隐藏容器配置 | 阵营与账本特征 | 阶段与终局谓词表达 |
| --- | --- | --- | --- |
| **三人经典 / 天地癞子 / 不洗牌斗地主** | $N=3$；暗区：2 个对手手牌（发牌分布可设高聚拢度 $\kappa$） | 竞价动态生成 `1v2`；个人 `mult` 独立超级加倍 + 炸弹 `global_mult` | 顺序轮转，`PASS` 可选；任一成员 `Count(Hand) == 0` 触发所属 `team` 获胜 |
| **二人斗地主（含让牌与废牌池）** | $N=2$；暗区：**1 个对手手牌 + 1 个 9/17 张盲废牌容器** | `1v1`；抢庄递增计数器 `handicap`（上限 4）并翻倍 `global_mult` | 庄家 `Count(Hand) == 0` 胜；非庄家 **`Count(Hand) <= handicap`** 即胜 |
| **掼蛋 / 升级 / 五人找朋友** | $N=4\text{ 或 }5$；`2×54` 牌池；暗扣底牌 `known_mask` 仅庄家置 1 | 固定 `2v2` 或身份牌触发 `Hidden -> Public` 暗盟友 | 进贡同步屏障 + 顺序跑牌或每墩赢家收分牌入 `ScorePile` 对比定约线 |
| **立直 / 川麻血战 / 红中麻将** | $N=4$；暗区：3 个对手手牌 + 未摸牌山容器 | 各自独立；立直押入 `Pot`，点炮单赔 / 自摸众赔；All-Last 顺位 `Utility` | 换三张/定缺同步屏障 + 摸打与 `胡 > 杠/碰 > 吃` 抢牌窗口；血战胡牌置 `active=false` 继续 |
| **无限注德州扑克（2~9 人桌）** | $N \in [2..9]$；暗区：$N-1$ 家底牌 + 剩余牌堆 | 各自独立；下注注入分段主/边池 `EscrowPot`，弃牌置 `active=false` | 4 轮下注与发公共牌；唯一 `active` 存活者或摊牌最大 5 张 `Pattern` 赢对应池 |


## `v1.0.0` 指令集冻结总结（Frozen ISA Closure）

`unigame-vm v1.0.0` 完成全栈去宏化与零游戏先验封板（非测试内核与 `stdlib/core.ts` 含文档注释 `KERNEL_LEAK_HITS == 0`）：
- **7 种纯 RISC 基本块（`BlockKind`）**：`GuardJump`、`KeeperOp`、`RandomOp`、`PlayerSelect`、`CallSub`、`RetSub`、`PlayerYield`（`MAX_BLOCKS = 240`，8 层硬件 `FrameStack`，`SeatRef::FromGlobalVar` 寄存器间接座位寻址）。
- **零复合宏块与零特化行为枚举**：彻底移除早期 10 种复合宏块及 `src/machine_targeted.rs`（`1,173` 行）、12 种 `CardBehaviorKind` 与 `ResponseFrame` 影子栈；卡牌扩展静态属性统一为 4 列整数 ROM 元组 `CardDef.attrs: [i16; 4]`，通过 `VarOperand::CardAttr` 与通用关系选择域 `YieldDomain::BoxItemTarget` 查询。
- **仅保留 3 类纯数学集合求解 VPU**：子集偏序压制 `VpuSubsetCompare`、精确覆盖划分 `VpuPartitionTurn / VpuPartitionClaim`、同组跟牌约束过滤 `VpuGroupTrickPlay`。
- **零拷贝 C-ABI 与 Python / PyTorch 批量张量桥接（`src/ffi.rs` + `python/unigame_vm.py`）**：编译产出 `libunigame_vm.so`（`cdylib`），`BatchEnv` 基于 `rayon` 多核并行直接向调用方连续内存写入 `|V| = 1024` 闭集 `uint16` 观测序列 `[B, max_seq_len]`、候选动作序列 `[B, max_actions, 16]`、合法掩码 `[B, max_actions]` 与零和终局收益 `[B, 10]`，支持 `torch.frombuffer` 零拷贝直读。
