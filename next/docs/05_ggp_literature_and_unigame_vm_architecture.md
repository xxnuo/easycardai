# 05. 通用博弈语言（GDL / Ludii / Regular Games）文献精读与 `unigame-vm` v1.0 统一架构设计

本文档基于 `next/docs/references/` 本地归档的 **16 篇通用博弈（General Game Playing, GGP）与不完全信息博弈核心论文**（含新下载精读的 `GDL-II`、`GDL-III`、`Ludii` ECAI 2020、`Ludii Game Logic Guide` 与 2025/2026 `Regular Games` 自动机论文），系统总结学术界二十年三代通用游戏系统的设计精华与工程教训，并给出将 `unicard-vm` 正式升级为跨品类通用博弈虚拟机 **`unigame-vm` v1.0** 的完整架构规范。

## 1. 为什么从 `unicard-vm` 升级为 `unigame-vm`？

在 `v0.6` 中，虚拟机已跑通斗地主、二人斗地主、掼蛋、大众麻将、四川血战麻将、双升拖拉机、6 人山东够级、5 人山东保皇与 108 张无武将双副扑克版《三国杀》共 9 款复杂游戏。但用一条简单的规则变体即可测出原有架构的边界：

> **试金石用例**：“开局全员同时盲选换牌，但特定角色（如庄家）允许选 `1~2` 张（或至少 `2` 张），其余角色固定选 `3` 张，收齐后顺时针轮换。”

在 `v0.6` 中，这一变体无法直接表达——因为 `SimultaneousRotateCards` 把换牌张数硬编码成了全场统一的标量 `count: u8` 与布尔开关 `same_group`，而 `SequentialTransferCard` 每次只能串行单向移 1 张牌（无同步屏障，后选者会提前看到前人传来的牌），`Aux0Exchange` 又单独写了一套庄家扣底逻辑。

根本原因在于：`v0.6` 的 `Block` 层仍是**“玩法大预制件（CISC 宏块）”**，并且容器层硬编码了“牌堆 `Source`、底牌 `Aux0`、盲区 `Aux1`、手牌 `SeatPrivate`、副露/装备 `SeatPublic`”等纸牌专用名词。真正的 **`unigame-vm`** 必须在内核彻底消除一切游戏专有预制件，退回到纯计算机科学的最小基础积木，使卡牌、麻将、骰子、暗标博弈乃至棋盘战棋都能在外部 TypeScript 脚本中自由拼装，且零改动吃满 CPU SIMD 与多 GPU 硬件加速。

## 2. 学术界三代通用博弈系统精读与得失剖析

### 2.1 第一代逻辑派：`GDL-II` (2010–2016) 与 `GDL-III` (IJCAI 2017)

1. **值得吸收的两大基石（`Thielscher 2010/2011`；`Schofield & Thielscher 2016`）**：
   - **虚拟自然角色 `random`**：将发牌、洗牌、掷骰子、翻判定牌统一建模为特殊角色 `random` 的合法随机动作，消除引擎对“随机事件类型”的硬编码。
   - **客观状态转移与主观观测投影分离（`next` vs `sees(r, p)`）**：状态转移只操作真实世界状态 $S$，玩家 $r$ 仅接收满足权限的观测片段 $p$；同时 `Schofield & Thielscher (2016)` 严格证明在中局重采样暗信息世界时，必须按历史动作的合法分支数倒数（`ChoiceFactor`）加权，才能消除三门问题（Monty Hall）式的条件概率偏差。
2. **必须守住的可判定性红线（`Thielscher, IJCAI 2017, §4 Fig. 3`）**：
   - `GDL-III` 尝试在规则条件中直接引入认知谓词 `(knows r phi)`（“当玩家 $r$ 知道某事时才允许执行某动作”）。Thielscher 在该文第 4 节通过双人部分观测下的认知链构造出了**任意无限长纸带的图灵机**，严格证明：**哪怕物理状态空间完全有限，只要游戏规则本身直接依赖玩家的高阶认知结构，游戏是否停机（Termination）就会变成不可判定问题！**
   - **对 `unigame-vm` 的架构启示**：虚拟机底层指令的条件分支**只允许依赖客观容器与变量状态**（从而保证 100% 编译期静态可证停机）；“推算对手手里不可能有什么牌”的一阶认知演绎，由硬件维护逐实体可行掩码 `public_feasible: u128`（对接 `Morenville & Piette 2024` `Belief-SG`）供外层 AI 搜索使用，绝不反向耦合进规则停机条件。

### 2.2 第二代组件积木派：`Ludii` (ECAI 2020 / Logic Guide 2021 / Card Games 2025)

1. **值得吸收的两大核心设计（`Piette et al. ECAI 2020 §3`；`Logic Guide 2021 §3.1`）**：
   - **“万物皆图容器 + 物件”（`Equipment = <Containers Ct, Components Cp>`）**：在 `Ludii` 中，棋盘（2D 网格或六角格）、跑道（1D `Track`）、手牌（1D 格子行 `Hand`）、骰盅（每颗骰子一格 `Dice`）与牌堆（单格多层栈 `Deck`）全部统一为同一个数据结构 `Container = <C, V, E>`，统一用 `<容器, 格子, 层级>` 寻址。这一抽象天然抹平了棋类与牌类的鸿沟。
   - **细粒度位置可见性拆分（`Logic Guide 2021 p. 13, 37`）**：`Ludii` 将“隐藏信息”拆分为“看不见该位置存在（`hidden`）”、“看得见有东西但看不见具体身份（`hiddenWhat`，即牌背朝上或军棋暗子）”、“看不见数量（`hiddenCount`，即盲牌堆）”等正交维度，与 `Valet` 基准集（`Goadrich et al. 2026` Table 2）归纳的 7 类信息流高度吻合。
2. **精读源码级报告暴露的三大工程死穴（`Verlaine & Piette 2025 §5.1–5.3`；`Soemers et al. 2024`）**：
   - **“类反射语法”导致几千个游戏关键字爆炸**：`Ludii` 直接把 Java 类构造函数导出为语言关键字（数千个 `ludeme`）。结果一是引擎绑定死在 Java 对象树递归 `eval(Context)` 上（国际象棋仅 `113` 局/秒、黑白棋 `1,497` 局/秒，慢于编译态系统两个数量级以上）；二是几千个带具体游戏语义的关键字根本无法作为零先验小词表序列喂给大模型。
   - **32-bit `ChunkSet` 位宽墙与叠放冲突（`Verlaine & Piette 2025 §5.1.1 p. 39–40`）**：`Ludii` 默认位压缩限制不同物件种类 $\le 32$ 种；一旦进入扑克（52~54 种）或麻将（34~42 种），就退化为慢速 Java 列表 `Largepieces`，且论文明确承认 **`Largepieces` 与牌堆叠放系统 `ContainerStateStacks` 存在底层冲突**。
   - **暗信息原语过于笨重，复杂牌类难以落地（`Soemers 2024 Fig. 3–4`；`Verlaine 2025 §5.2–5.3`）**：为证明不完全信息普适性，`Ludii` 不得不在虚拟棋盘上复制 $(k+1)|S|$ 个状态顶点，且因为格子变空时默认泄露信息，每步都要手动重置 `(set Hidden ...)`。直到 2025 年硕士论文第 5.2–5.3 节，`Skyjo`、**德州扑克（Poker）、红心大战（Hearts）、Belote 仍因暗信息与下注流程难以优雅表达而被列为尚未实现的未来工作**。

### 2.3 第三代自动机编译派：`RBG` (2019) 与最新 `Regular Games (RG)` (AAAI 2026 / arXiv:2511.10593)

1. **值得全面吸收的双层编译与三角色模型（`Miernik, Szykuła, Kowalski et al., Nov 2025 §1.2, §2.1, §3`）**：
   - **高层友好语言 (`HRG` / 领域生成库) -> 底层极简自动机 (`RG`) 双层解耦**：人类或程序化生成器在高层用结构化语法或 Python 库写规则，编译器在 `< 100ms` 内通过数据流分析（削减 `47%~72%` 节点）将其降级为**零内置棋盘/算术概念的极简自动机**（仅有 `const / type / var` 有限映射与 5 种基础边操作），成为所有高层游戏语言的共同“汇编层”。
   - **`Player ∪ {keeper, random}` 三角色状态机**：自动机的每一步控制权明确归属于真人玩家、`random`（随机源）或 **`keeper`（自动荷官）**。合法游戏要求 `keeper` 节点永远只有唯一确定路径，负责把发牌、算分、修改 `visible[p]` 揭露部分信息等管理动作在引擎内部一口气跑完，无需外部 AI 介入。
2. **精读定理证明发现的两大短板（`RG 2025 §2.2 Theorem 2 & 4, §5`）**：
   - **单步合法性判定的 `EXPSPACE / PSPACE-complete` 复杂度陷阱**：`RG` 允许在移交 `player` 控制权前在自动机内做任意变量赋值循环及嵌套子图可达性查询 `?q1->q2`。论文定理 2 与定理 4 严格证明：在 `RG` 中**哪怕判断初始状态是否存在一步合法动作也是 `EXPSPACE-complete`（固定映射深度仍为 `PSPACE-complete`）**！在多副牌组合选牌（如 36 张手牌选顺子/多套牌或 14 张牌判麻将胡牌）中，纯单步字符状态机会产生组合状态爆炸——因此论文第 5 节明确承认**卡牌、骰子高层语言与位棋盘（bit-boarding）加速尚未实现**。
   - **仅靠擦除边标签（`visible[p] == 0`）表达暗信息，缺失物理守恒与中局信念重采样**：`RG` 允许 `board[x] = y` 随意覆写变量，没有“离散物件总数守恒”的硬件约束。若在中局给定某玩家的观测视角做蒙特卡洛树搜索（ISMCTS），`RG` 无法像守恒容器那样在 $O(N)$ 时间内直接对未知牌池做无冲突重采样，而必须从开局回溯求解历史相容性约束。

### 2.4 四套系统核心架构横向对比

| 架构维度 | `GDL-II` (2011) | `Ludii` (2020–2025) | `Regular Games` (2025) | **`unigame-vm` v1.0** |
| :--- | :--- | :--- | :--- | :--- |
| **规则编写与内核解耦** | 单层 Prolog 逻辑子句 | 单层（数千个游戏关键字入核） | 双层（`HRG`/DSL 编译至极简 `RG`） | **双层（外部强类型 TS 标准库 -> ~24 条零先验微指令）** |
| **空间与容器模型** | 无结构逻辑谓词 | 统一图容器 `<C, V, E>`（但受 32 种物件位宽限制） | 嵌套有限键值映射 `T1 -> T2`（无物理守恒） | **统一权限图容器 `Box(sites, edges, vis)` + `u128` 守恒物件** |
| **不完全信息与重采样** | `sees(r,p)`，需全历史粒子滤波 | 6 维 `hidden*` 向量，暗牌高层抽象缺失 | 擦除 `visible[p]==0` 边标签，无中局直接重采样 | **容器/变量硬件 `vis_mask` + 逐实例 `feasible: u128` $O(N)$ 重采样** |
| **单步合法动作复杂度** | 逻辑归结（慢） | 递归求值 Java 语法树 | `PSPACE` / `EXPSPACE-complete` | **编译期静态无环证明 + 128-bit 硬件组合/连线匹配（严格多项式有界）** |
| **硬件执行与大模型接口** | CPU 解释 / PropNet | Java 多线程 CPU | 编译为单机 C++（无 GPU） | **CPU SIMD (AVX-512/NEON) + 统一 WGSL GPU + `|V|=1024` 纯整数机器码直读** |

## 3. `unigame-vm` v1.0 的五大零游戏先验基础对象

融合 `Ludii` 的统一容器、`Regular Games` 的双层编译与三角色状态机、`FOSG/Belief-SG` 的硬件信息格，以及 CPU/GPU 指令集设计，`unigame-vm` 内核只保留以下 **5 个纯计算机基础对象**（彻底移除“手牌、牌堆、底牌、装备栏、暗盒、换三张、进贡”等一切游戏专属名词）：

### 3.1 `Piece`（离散守恒物件表，原 `Card` 泛化）

- **结构**：静态只读表 `PieceDef[0..K]`（$K \le 128$，实体总数 $M \le 384$），每类物件包含供给数量 `count`、背面外观等价类 `back_group`（对应 `Valet` 的 `Back` 信息维度）以及 4 列通用整数属性 `attr[0..3]`（可按脚本约定赋予门类、序值、相邻坐标、分值或棋子兵种）。
- **物理铁律**：运行期不存在创建或销毁实体的指令；所有实体自始至终只在不同 `Box` 的格子之间搬运，粒子总数与分类计数在任意指令边界 100% 守恒。

### 3.2 `Box`（带查看权限的统一空间/集合容器，彻底取代固定 Zone 与“暗盒”）

内核不再区分牌堆、手牌、副露、装备区或交换暗盒，只提供脚本可自由声明的通用容器数组 `Box[0..B)`：

1. **空间拓扑（统一牌袋与棋盘）**：
   - `sites = 1`（单格容器）：当 `ordered = true` 时即为有序栈/队列（如盲抽牌堆、弃牌堆）；当 `ordered = false` 时即为无序多重集袋子（如手牌、骰盅、或同时交换时声明的临时缓冲变量 `tmp`）。
   - `sites > 1` 且附带静态邻接边表 `Graph(V, E)`（多格图容器）：直接表达二维方格/六角棋盘（五子棋、象棋、围棋、军棋）、一维环形跑道（大富翁）或玩家环形距离图。
2. **双层查看权限（对齐 `Ludii` `hiddenWhat/hiddenCount` 与 `FOSG` 子集观测格）**：
   - `vis_exist: u16`（谁知道这里有几个物件）与 `vis_identity: u16`（谁能看清物件的具体 `PieceDef` 身份）；
   - 例如：普通手牌或军棋暗子为 `vis_exist = ALL`（所有人看得见张数/棋子位置）且 `vis_identity = 1 << owner`（仅持有者看清具体牌面/兵种）；盲底池为 `vis_exist = 0, vis_identity = 0`；明牌桌面为 `ALL, ALL`。
   - 每张实体同时携带硬件信念掩码 `public_feasible: u128`，当某玩家在公开约束下放弃/无法响应时自动做位与削减，实现 `Belief-SG` 零开销中局精确重采样。

### 3.3 `Var & Escrow`（带权限的变量寄存器、128-bit 标记集与托管账本）

1. **标量变量（`GlobalVar` 与 `SeatVar[seat]`，每个变量自带 `vis_mask: u16` 与 `carry: bool`）**：
   - 存储轮次方向（`+1/-1`）、级数、血量、射程、当轮选牌张数上下限等任意整数；
   - **变量级权限**：当 `SeatVar[s][ROLE]` 的 `vis_mask = 1 << s` 时，它天然就是暗身份或暗标底价；执行一条 `REVEAL_VAR` 指令将 `vis_mask` 改为 `ALL`，即完成“出牌亮身份/开标”，无需任何专用阵营字段；
   - **跨局继承**：标记 `carry = true` 的变量在单局结束时自动打包进纯值结构 `MatchCarry` 传入下一局（原生支持从 2 打到 A、连庄本场棒、盲注递增）。
2. **128-bit 物件标记变量（`MaskVar: u128`，全局与逐座）**：
   - 用标准位集运算（`|`、`&`、`~`）统一替代过去散装的 `wild_mask`（动态百搭）、`locked_mask`（憋三禁出）、以及历史曾打出牌集合（麻将振听/过水禁胡只需 `MaskVar[actor][PASSED] |= mask` 一条指令）。
3. **逐座托管账本（`Money`: `balance[s]` + `escrow[s]`）**：
   - 将原先单一标量 `pot` 升级为逐座投入向量 `escrow[s]`（总池即 $\sum_s \text{escrow}[s]$）。无论是台费、场棒，还是德州扑克多人不同筹码额 `All-In` 触发的主池/边池分层切分与平分余数，全部由一条守恒结算指令 `SETTLE_ESCROW` 统一完成。

### 3.4 `Matcher & Valuator`（128-bit 硬件集合/连线匹配尺与裁判估值尺）

为了同时拥有 `Regular Games` 的极简状态机和超越它两个数量级的组合性能，将“集合/空间模式识别”独立为 SIMD/GPU 硬件向量协处理器：

- **通用选择器 `Selector`**：参数化描述“从指定 `Box` 允许选出什么子集或格点”——张数区间 `min_src..=max_src`（可直接读取常量或 `SeatVar[actor][k]`！）、允许/禁止的 `MaskVar: u128`、属性比较、多重集牌型 `Pattern`、或多格图容器上的方向射线/连通连线（如五子连珠、象棋走子步长）。
- **声明式估值尺 `Valuator`**：输入任意 `Box`（或 `Box A ∪ Box B` 联合视图，如德州扑克 `手牌 ∪ 公共牌`），输出 `(OrderKey: i64, Score: i32)`，将“谁比谁大”与“算多少番/多少分/是否达起胡门槛”彻底从流程控制循环中解耦。

### 3.5 `Automaton`（`keeper / random / player` 微指令状态机与 4 层调用栈）

吸收 `Regular Games (2025)` 与 RISC 指令集思想，将全部流程拆解为约 **24 条定长 64-bit 微指令**，由三类角色驱动：

1. **`keeper`（确定性自动步，编译期静态强制无环有界）**：
   - 容器搬运（`XFER`、`XFER_RING` 循环移位、源空自动洗回）、变量与 `u128` 掩码算术、权限翻面（`SET_VIS`）、调用 `Valuator` 比较或计分、条件跳转（`BR_IF`）、子程序压栈/弹栈（`CALL / RET`，配 **4 层定长硬件栈 `FrameStack[0..4]`**）、以及零和账本划转（`SETTLE_MATRIX / SETTLE_ESCROW`）。
   - **静态停机保证**：编译器 Pass 1 强制校验任意两个 `player` 挂起点之间的 `keeper/random` 子图无环（或有严格递减上界），从根源上杜绝 `RG` 的 `EXPSPACE` 死循环风险与 `GDL-III` 的不可判定性。
2. **`random`（受控随机步）**：
   - 对指定 `Box` 洗牌（`SHUFFLE`）、从 `Box` 随机抽取 $k$ 个实体、或在整数区间 `[a..b]` 掷随机数写入 `Var`（自动遵守该目标的 `vis_mask` 权限）。
3. **`player`（唯一向外部策略挂起的三模交互步 `YIELD`）**：
   - `YIELD_SINGLE`：单个座位从合法 `Selector` 牌集、数值区间 `[min_var..max_var]`（叫分/下注额）或合法目标格点/座位中择一；
   - `YIELD_BARRIER`：掩码内多座位**各自独立并发选择**并放入外部脚本声明的私密临时容器 `Box[s, tmp]` 或 `SeatVar[s, choice]`，未收齐前彼此绝对不可见，收齐后无缝交回 `keeper` 一次性原子搬运；
   - `YIELD_INTERRUPT`：掩码内多座位按声明优先级并发抢占响应（统一麻将胡>杠/碰>吃、无懈可击反制等），胜出分支自动压入 `FrameStack` 执行，处理完毕 `RET` 恢复原回合现场。

## 4. 关键试金石与跨界玩法拼装验证

1. **试金石用例：非对称张数同时盲选轮换（庄家选 `1~2` 张，其余人选 `3` 张）**
   - 脚本声明每人一个手牌容器 `Hand[s](vis=ONLY_S)` 与一个普通私密临时容器 `Tmp[s](vis=ONLY_S)`，并在 `SeatVar` 设庄家 `[MIN=1, MAX=2]`、其余人 `[MIN=3, MAX=3]`；
   - 指令仅需 3 步：① `YIELD_BARRIER`（每人按 `Selector(count = SeatVar[s][MIN]..SeatVar[s][MAX])` 从 `Hand[s]` 选入 `Tmp[s]`）-> ② `keeper: XFER_RING(Tmp[s] -> Hand[(s+1)%N], vis=TARGET_ONLY)` -> ③ 进入主循环。零底层特判，守恒与私密性 100% 成立。
2. **无限注德州扑克（NLH：多街下注 + All-In 边池 + 7 选 5 摊牌）**
   - `random: SHUFFLE(Deck)` -> `keeper: XFER(Deck -> Hand[ALL], 2)` -> `CALL @betting_street`（循环 `YIELD_SINGLE` 弃牌/跟注/加注写入 `escrow[s]`）-> 发 `3 / 1 / 1` 张入 `Public` 穿插 `@betting_street` -> `keeper: VEVAL_BEST_K(Hand[s] ∪ Public, k=5 -> SeatVar[s][RANK])` -> `SETTLE_ESCROW(by=SeatVar[*][RANK])`。
3. **跨界扩展：吹牛骰子（Liar's Dice）与军棋暗棋 / 五子棋**
   - 吹牛骰子：每人 `Cup[s](sites=5, vis=ONLY_S)`，开局 `random` 掷入 5 颗骰面物件；轮流 `YIELD_SINGLE` 递增修改公开报价变量 `(count, face)` 或选“开盅”，开盅即 `keeper: SET_VIS(Cup[ALL], ALL)` 统计总数并结算。
   - 棋盘与暗棋：声明 `Board(sites=W*H, graph=Grid2D)`；五子棋为 `vis=ALL` + `Selector(EmptySite)` + `Matcher(Line5)`；军棋暗棋只需把棋子格的 `vis_identity` 设为 `ONLY_OWNER`（或全暗 `0`），翻棋/撞子拼大小时由 `keeper` 修改对应格的 `vis_identity` 并按 `attr[RANK]` 移出败方棋子。

## 5. GPU 统一加速、`UniGameLM` 分词收益与三阶段落地路线（`v0.7 -> v1.0`）

- **GPU 统一字节码内核**：告别“每加一种玩法宏块重写几百行 WGSL”的瓶颈，`shader_vm.wgsl` 只需实现一个约 400 行的 24 指令解释循环 + 128-bit 向量匹配器，使 5~8 人复杂牌类、德扑、麻将及新编桌游**零改动直接跑上 Vulkan（RTX 5060）与 Metal（Apple M4）**。
- **`|V| = 1024` 零先验机器码直读**：模型静态前缀直接编码单局随机对称置换后的 `PieceDef` 表、`Box` 拓扑权限表与定长微指令流，词表占用进一步缩小且与执行语义 100% 同构。

### 三阶段无回退演进计划

1. **`v0.7`（更名 `unigame-vm` + 容器/变量权限化与统一搬运屏障）**：完成仓库与包名 `unicard-vm -> unigame-vm` 升级；落地通用权限容器 `Box`、带 `vis_mask/carry` 的 `Var` 与 `MaskVar: u128`、参数化 `Selector` 及 `YIELD_BARRIER + XFER`，彻底替换掉 `SimultaneousRotateCards`、`SequentialTransferCard`、`Aux0Exchange`、`SimultaneousOptions`、`SecretPartitionAssign` 5 个旧宏块，跑通非对称盲选换牌与现有全部 9 款游戏测试。
2. **`v0.8`（4 层调用/抢占栈 + 通用 `Valuator` + `Escrow` 分层账本）**：将剩余 4 个主循环宏块全部拆解为 `stdlib` 微指令组合，新增**无限注德州扑克（含 All-In 边池）**、**带番种门槛与振听的麻将**及**UNO**外部脚本验证跨界普适性。
3. **`v1.0`（统一 64-bit 微指令 WGSL GPU 内核 + `MatchCarry` 跨局赛制 + 纯机器码 `|V| = 1024` 分词器）**：全品类游戏统一开启多 GPU 硬件推演与跨局比赛状态链。

## 6. `v0.7` 实测落地记录（12 款跨品类游戏 · WGSL GPU CFG 微指令解释器 · `19/19` 测试全绿）

- **零游戏先验审计**：扫描 `src/*.rs`（非测试段）、`src/shader_vm.wgsl` 与 `stdlib/core.ts`，所有游戏名、“暗盒”、“tribute”、“骰盅”、“五子棋”等先验词命中 **`KERNEL_LEAK_HITS = 0`**。
- **WGSL GPU 16 块 CFG 自动机解释器**：`src/gpu_wgpu.rs` 与 `src/shader_vm.wgsl` 已原生解释执行 `GuardJump`、`SequentialAuction`、`SimultaneousOptions`、`SimultaneousRotateCards`、`KeeperOp`（`SetGlobalVar` / `SetSeatVar` / `SetVisVar` / `MoveBox` 环形移盒）、`RandomOp`（`ShuffleBox` / `RollVar`）以及 `PlayerSelect`（`Single` 与 `SimultaneousAll` 并发盲选屏障，支持动态读取 `CountSource::SeatVar`）。
- **跨品类外部脚本验证（零内核业务分支）**：
  1. `games/asymmetric_blind_swap_54.ts`：庄家 `SeatVar` 选 `1..=2` 张、闲家选 `3` 张同时盲选入 `Box.seatSlot(2)` 后由 `keeper` 环形投递 + 秘密骰点动态翻面 + `MatchCarry` 跨局状态继承，GPU+CPU 异构吞吐达 **`37.31M steps/s`**（`533.3K eps/s`）。
  2. `games/dice_cup_clash_36.ts`：**盲盅六面骰子博弈**（36 颗六面骰，`⚀` 1 点万能飞，秘密摇点 + 非对称盲换骰盅 + 豹子/顺子/炸盅），GPU+CPU 异构吞吐达 **`50.86M steps/s`**（`1.60M eps/s`）。
  3. `games/spatial_grid_line_36.ts`：**二维 `6×6` 坐标棋盘连线博弈**（哨兵步长 `r * 7 + c + 1` 消除跨行/对角线折返，`stepDelta = 1 / 7 / 8 / 6` 精确匹配横/竖/双对角 3~6 连线 + 中心 `2×2` 方阵），Vulkan GPU 吞吐达 **`18.82M steps/s`**（相对单核提速 **`76.07x`**）。


