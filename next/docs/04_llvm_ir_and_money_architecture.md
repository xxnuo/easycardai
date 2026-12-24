# 04. UniCard-VM v0.4 架构定稿：零玩法先验五大一等公民与外部 TypeScript 标准库

本文档记录 `next/vm` v0.4 的核心架构边界：**虚拟机内核（Rust + SIMD + WGSL）完全剥离一切具体牌类玩法概念与内置预设，仅支持 5 个纯数学/物理一等公民；所有基础牌组、牌型模板与玩法流程均移至外部 100% 源码可见的 TypeScript 标准库（`stdlib/*.ts`）与外部玩法脚本（`games/*.ts`）。**

## 1. 三层彻底解耦架构（参考 LLVM Core / Stdlib 分离）

1. **VM 内核层（`src/{ir,state,money,pattern,compiler,machine,snapshot,gpu_wgpu,shader_vm}.rs/wgsl`）**：
   - **零内置游戏**：移除了 `presets.rs` 和一切扑克/麻将/斗地主/掼蛋专有名词（内核中不存在 `poker`、`mahjong`、`landlord`、`bomb`、`rocket`、`tribute`、`chi/peng/gang` 等概念）。
   - **零隐藏脚本**：`src/ts_frontend.rs` 不再内嵌任何隐藏 JS SDK 代码，而是基于 `Oxc`（TypeScript 语法解析 + 类型擦除）+ `Boa`（原生 ES Module 沙箱加载器 `SandboxedTsModuleLoader`）构成纯粹的多文件 `.ts` 编译器。
2. **外部 TypeScript 标准库层（`next/vm/stdlib/*.ts`）**：
   - `stdlib/core.ts`：**唯一与 VM 内核 `RuleSpec` 1:1 对接的强类型底层原语契约**，带完整静态类型与运行期参数边界断言。
   - `stdlib/cards.ts`：通用牌元表构造函数（一维点数牌组、多副二维花色牌组、数字+字牌矩阵牌组等）。
   - `stdlib/patterns.ts`：通用多重集子集提取与全集划分代数模板。
   - `stdlib/flows.ts`：用纯基本块跳转拼装的常见流程组合器（例如将“进还贡+抗贡”完全编译为 4 个 `GuardJump` + `SequentialTransfer` 基本块）。
3. **外部玩法与变体层（`next/vm/games/*.ts`）**：
   - 用户与训练场直接引用 `../stdlib`（或直接调用 `../stdlib/core` 裸原语）编写任意玩法或程序化变体；加载期 `~3–15 ms` 编译为扁平 IR 与 32-bit GPU 字节码，对局运行期 **0 JS 开销**。

## 2. VM 内核唯一的五大一等公民（5 First-Class Primitives）

| 一等公民 | 内核表示 | 职责与原子能力 |
| :--- | :--- | :--- |
| **1. `Card`（离散牌元）** | `CardDef { id, label, group, rank, coords, score, count, back_group }` + `WildSelector` / `RankRemap` / `MarkerWildSpec` | 纯整数属性表；花色、大小、相邻坐标、分值、牌背等价类均为通用列属性，支持寄存器驱动动态重映射与随机翻牌掩码。 |
| **2. `Zone`（牌容器与可见性）** | `Source`, `Public`, `Aux[0..1]`, `SeatPrivate[0..N)`, `SeatPublic[0..N)`, `Staging`, `Marker` | 物理牌实例全集严格守恒；每张物理牌携带 `known_mask: u16`（FOSG 观测投影）与 `public_feasible: u128`（公共可行域信念掩码）。 |
| **3. `Money`（账本与寄存器）** | `MoneyLedger` + `regs[0..16]` | 统一积分场（`allow_negative: true`）与筹码/豆场（`allow_negative: false` 破产保护、`cap_win_by_own_money` 防以小博大、`max_payout` 封顶、`ante` 台费/底池），提供 `require`、`scale`、`transfer_matrix` 零和矩阵划转。 |
| **4. `Pattern`（多重集代数算子）** | `SubsetPatternSpec`（`AdjacencyChain` / `UniformTupleScale` / `ExactMultiset`）+ `PartitionPatternSpec` | 基于 `u128` 位棋盘与 SIMD 阈值掩码的正向合法子集枚举、逆向物理牌动作消歧解析（`parse_played_cards`）与 `O(1 us)` 全集划分/听牌判定。 |
| **5. `Block`（基本块控制流与调度）** | `BlockSpec { id, kind }` + `ActionOp`（6 种通用原子动作） | 带符号标签的基本块有向图（Pass 1 静态校验无悬空跳转、零步 `GuardJump` 子图严格无环并链接为 `O(1)` `block_pc` 跳转表），支持 `Sequential`、`SimultaneousBarrier`、`PriorityInterrupt` 三种回合调度。 |

## 3. 多模块沙箱约束与静态编译校验

1. **沙箱多文件 `import` 隔离**：`SandboxedTsModuleLoader` 仅允许工作区目录（`next/vm/`）内的相对路径导入（`./` 或 `../`），任何外部包（如 `node:fs`）或逃逸工作区根目录的路径（如 `../../../../etc/passwd`）均在编译期直接拒绝。
2. **双重强类型与 Schema 拦截**：
   - TypeScript 层：`tsconfig.json` 开启 `strict: true` 与 `exactOptionalPropertyTypes: true`，配合 `stdlib/core.ts` 运行期键值白名单检查。
   - Rust IR 层：全部 `RuleSpec` 结构体开启 `#[serde(deny_unknown_fields)]`，Pass 1 静态证明牌数守恒、牌 ID 引用不越界、基本块标签唯一且 `GuardJump` 无死循环。

## 4. v0.5 物理容量上限与 `|V| = 1024` 纯整数无先验模型分词层

1. **物理容量上限（6 副牌 / 全 `u128` 向量对齐）**：
   - `MAX_TYPES = 128`：吃满 `u128` 全部 128 个比特位，与 `2×AVX-512`（`2×64B`）、`4×AVX2`（`4×32B`）、`8×ARM64 NEON`（`8×16B`）及 WGSL 每座位 `32×u32` 打包手牌精确对齐。
   - `MAX_CARDS = 384`：`SetupSpec` 与 WGSL 牌堆模板扩至 `384` 张实体牌，完整覆盖 1~6 副牌体系（含 4~6 副牌够级、保皇 324 张、以及 108 张两副扑克坐标无武将版《三国杀》）。
2. **`src/tokenizer.rs`（`|V| = 1024` `u16` 纯整数闭集词表 + 单局随机对称双射）**：
   - **零文本泄露数学保证**：完全不读取 `RuleSpec.title`、`CardDef.label`、`Pattern.name` 或 `Block.id`；所有牌型经单局种子 `SymmetryPermuter` 随机双射至 `0..127` 且等价 `group` 随机置换，静态牌表行与多集对均按置换后 `card_tok` 升序排列。
   - **`max_seq_len: Option<usize>`（默认 `Some(2048)`）头尾保留动态滑窗**：超长局超出 `2048` 时 100% 锁定头部静态前缀（完整规则+牌表）与尾部当前决策帧（本人暗牌+精确未知牌池守恒向量+座位/资金锚点），仅整步滑出最早历史事件并标记 `TOK_HISTORY_TRUNCATED`。

## 5. v0.6 通用吃墩跟牌、隐藏阵营、锁牌/对头路由与多目标响应栈扩展

在不向 Rust/WGSL 内核或 `stdlib/core.ts` 引入任何玩法专有名词（零先验泄漏审计 `KERNEL_LEAK_HITS = 0`）的前提下，`v0.6` 在五大一等公民上补齐了 4 组纯数学原语，使外部脚本完整覆盖 9 款跨范式牌类（新增双升拖拉机、6 人山东够级、5 人山东保皇、108 张无武将双副扑克版《三国杀》）：

1. **动态门类归并（`GroupRemap::MergeToTarget`）+ 底牌交换与强制跟牌吃墩（`Aux0Exchange` + `TrickFollowLoop`）**：
   - 将大小王、当前级牌（主级牌 > 副级牌）与主花色动态合并至同一 `eff_group`，原副牌门内的级牌缺口自动闭合形成隔级连续序数，天然支持双升 80 分（`games/tractor_108.ts`）的强制跟门/跟对/跟拖拉机、主牌毙牌超吃与终墩 `Aux0` 底牌单×2/对×4 抠底零和结算。
2. **憋尾锁牌与对头优先路由（`SubsetCompareLoop` 的 `locked_card_ids` + `opposite_priority_offset`）**：
   - `locked_mask: u128` 约束指定牌元在手牌尚存非锁牌时禁止打出，仅允许最后一手收尾；`opposite_priority_offset` 在首引出牌后优先路由至 `(actor + offset) % N` 座位迎战，完整支撑 6 人 4 副牌 216 张山东够级（`games/gouji_216.ts`）的憋三与对头优先机制。
3. **隐藏阵营分配与出牌亮身份（`SecretPartitionAssign` + `reveal_partition_on_emit_ids`）**：
   - 支持按特殊标记牌持有者（`ByCardHolders`，同人双持自动触发独保全局倍率翻倍）或洗牌隐藏角色组（`ShuffledRoles`）初始化 `partition_group` 与逐座位可见掩码 `partition_known_mask`；FOSG `observe_state` 与 `tokenizer.rs` 严格遮罩未公开阵营，并在打出指定亮明牌时向全场公开身份，完整支撑 5 人 216 张山东保皇（`games/baohuang_216.ts`）。
4. **声明式多目标响应栈与持久槽寄存器循环（`TargetedRuleLoop` + `seat_regs[seat][0..8]` + 3 层 `ResponseFrame`）**：
   - 以 12 种纯整数行为算子（限频距离打击、响应拦截、寄存器恢复、4 类持久装备槽重算 `reach_range / defense_mode / ±1 距离 / 无限频次`、抽牌、距离抽取/拆除、交替对抗、全场广播响应、翻牌轮抽、借槽委托打击、延时翻牌判定 `AttachDelayedFlip`）及 `Source` 耗尽自动洗回守恒机制，驱动 108 张原版两副扑克花色点数坐标无武将版《三国杀》（`games/sanguosha_poker_108.ts`，5 人主忠反内、主 5 血/其余 4 血）。
5. **词表零膨胀兼容（`|V| = 1024` 闭集保持不变）**：
   - 新增原语、目标座位 `target_seat`、逐座位寄存器 `seat_regs`、活跃响应栈帧与翻牌判定事件仅占用预留区间 `784..=803`（20 个新槽位），最高已用词元 ID 为 `803 < 1024`。


## `v1.0.0` 账本与编译管线冻结补充

- **编译期图灵完备沙箱硬配额（`src/ts_frontend.rs`）**：Oxc 语法/语义/转换三阶段输出精确 `file:line:col` + 出错源码行回显；Boa 模块求值强制开启 `RuntimeLimits`（`loop_iteration_limit = 500,000`、`recursion_limit = 128`、`stack_size_limit = 4,096`、`backtrace_limit = 32`），毫秒级拦截任何死循环或无限递归脚本。
- **多阵营零和矩阵结算扩展**：`MatrixSettleSpec::WinningGroupZeroSum` 支持任意动态获胜阵营 `winning_group: VarOperand` 对其余阵营执行守恒零和划账并自动分配公共底池 `pot`。
