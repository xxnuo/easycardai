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
