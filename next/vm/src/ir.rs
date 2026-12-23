//! Pure Zero-Prior Universal Game Virtual Machine IR (`unigame-vm` `RuleSpec` & `IrOp`).
//!
//! Built strictly on 5 universal computer-science primitives with ZERO game-specific priors:
//! 1. `Piece` (`CardDef`, `WildSelector`, `RankRemap`, `GroupRemap`): Conserved discrete item attribute table.
//! 2. `Box` (`BoxDecl`, `BoxAddr`, `BoxVisSpec`, `SiteSel`): Permissioned indexed/graph containers & FOSG visibility.
//! 3. `Var & Money` (`MoneyRuleSpec`, `regs`, `seat_regs`, `ALU`): Permissioned variables, `carry` state & zero-sum ledger.
//! 4. `Matcher` (`ItemSelector`, `SubsetPatternSpec`, `PartitionPatternSpec`): 128-bit hardware subset & partition selectors.
//! 5. `Automaton` (`BlockSpec` with `FrameStack`, `KeeperOp`, `RandomOp`, `PlayerYield`, `GuardJump`): 3-role state machine.

use serde::{Deserialize, Serialize};

use crate::money::MoneyRuleSpec;

pub const MAX_CARDS: usize = 384;
pub const MAX_TYPES: usize = 128;
pub const MAX_ZONES: usize = 40;
pub const MAX_SEATS: usize = 10;
pub const MAX_MEM_SLOTS: usize = 8;
pub const MAX_REGS: usize = 16;
pub const MAX_BLOCKS: usize = 128;

fn default_max_steps() -> u16 {
    600
}

fn default_one_u8() -> u8 {
    1
}

/// Top-level compiled VM program specification emitted by `stdlib/core.ts` (or custom `.ts` frontends).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleSpec {
    /// Human-readable program label for inspector UI only (ignored by VM execution).
    #[serde(default)]
    pub title: String,
    pub num_seats: u8,
    #[serde(default = "default_max_steps")]
    pub max_steps_guard: u16,
    /// Citizen 1: Discrete `Card` attribute table (`0..K`).
    pub cards: Vec<CardDef>,
    /// Seat partition topology (`Independent`, `AlternatingPairs`, or `DynamicPivotVsRest`).
    pub partition_mode: PartitionMode,
    /// Citizen 3: `Money` ledger configuration.
    #[serde(default)]
    pub money: MoneyRuleSpec,
    /// Dynamic runtime wildcard selector over `Card` attributes / registers.
    #[serde(default)]
    pub wild_selector: WildSelector,
    /// Dynamic runtime rank remapping over `Card` attributes / registers.
    #[serde(default)]
    pub rank_remap: RankRemap,
    /// Dynamic runtime group merging & rank elevation over `Card` attributes / registers.
    #[serde(default)]
    pub group_remap: GroupRemap,
    /// Citizen 4a: Multiset subset extraction & partial-order comparison operators.
    #[serde(default)]
    pub subset_patterns: Vec<SubsetPatternSpec>,
    /// Citizen 4b: Multiset exact-partition predicates.
    #[serde(default)]
    pub partition_patterns: Vec<PartitionPatternSpec>,
    /// Citizen 2: Initial `Zone` distribution & visibility configuration.
    pub setup: SetupSpec,
    /// Citizen 5: Labeled Basic-Block Control-Flow Graph (`blocks[0]` is the entry block).
    pub blocks: Vec<BlockSpec>,
}

/// Citizen 1 (`Card`): Pure discrete card type row with generic integer attributes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardDef {
    pub id: u8,
    pub label: String,
    /// Partition group attribute (e.g., `0..G-1`, or `-1` for ungrouped).
    pub group: i16,
    /// Primary comparison rank attribute.
    pub rank: i16,
    /// Up to 2 integer adjacency coordinates (`-1` = non-adjacent).
    pub coords: [i8; 2],
    /// Scalar point attribute attached to each copy of this card type.
    #[serde(default)]
    pub score: i16,
    /// Physical multiplicity in the closed universe `U`.
    pub count: u8,
    /// Physical card-back equivalence class (`0..15`).
    #[serde(default)]
    pub back_group: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartitionMode {
    Independent,
    AlternatingPairs,
    DynamicPivotVsRest,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum WildSelector {
    #[default]
    None,
    FixedIds(Vec<u8>),
    MatchGroupAndRankReg { group: i16, reg: u8 },
    MatchRankReg { reg: u8 },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum RankRemap {
    #[default]
    None,
    MatchRankReg { reg: u8, mapped_rank: i16 },
}

/// Dynamic runtime `eff_group` merging & hierarchical `eff_rank` elevation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum GroupRemap {
    #[default]
    None,
    MergeToTarget {
        target_group: i16,
        #[serde(default)]
        match_group_reg: Option<u8>,
        #[serde(default)]
        match_rank_reg: Option<u8>,
        #[serde(default)]
        fixed_ranks: Vec<i16>,
        #[serde(default)]
        group_rank_boost: i16,
        #[serde(default)]
        fixed_rank_base: i16,
        #[serde(default)]
        level_rank_base: i16,
    },
}

/// Optional episode-opening random `Marker` card reveal driving wildcard activation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarkerWildSpec {
    #[default]
    None,
    RevealSourceTopMatchRank {
        cyclic_next: bool,
        min_rank: i16,
        max_rank: i16,
    },
}

/// Declarative initial actor selection policy after `Zone` initialization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InitialActorPolicy {
    #[default]
    Random,
    FixedSeat(u8),
    HolderOfCard(u8),
}

/// Universal container/variable visibility permission specification (`Box` & `Var`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoxVisSpec {
    HiddenNone,
    OwnerOnly,
    SharedPair,
    #[default]
    PublicAll,
    SeatMask(u16),
}

fn default_one_u16() -> u16 {
    1
}

/// User-declared container (`Box`) with site count, ordering, graph adjacency edges, and dual visibility masks.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxDecl {
    pub slot: u8,
    #[serde(default)]
    pub per_seat: bool,
    #[serde(default = "default_one_u16")]
    pub sites: u16,
    #[serde(default)]
    pub ordered: bool,
    #[serde(default)]
    pub vis_exist: BoxVisSpec,
    #[serde(default)]
    pub vis_identity: BoxVisSpec,
    #[serde(default)]
    pub edges: Vec<(u16, u16)>,
}

/// Addressable container (`Box`) reference — either a global box (`0..10`) or a per-seat box slot (`0..=2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoxAddr {
    Global(u8),
    SeatSlot { slot: u8, seat: SeatRef },
}

/// Target seat group for `KeeperOp` / `SetupSpec` per-seat variable writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeatTarget {
    AllSeats,
    OneSeat(SeatRef),
    OtherThan(SeatRef),
}

/// Initial per-seat variable declaration `(target, reg_idx, value, visibility)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitSeatVarSpec {
    pub target: SeatTarget,
    pub reg: u8,
    pub val: i32,
    #[serde(default)]
    pub vis: BoxVisSpec,
}

/// Citizen 2 (`Box` & `Var` initialization): Shuffles universe `U` into `Box[0]` and initializes containers & variables.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetupSpec {
    #[serde(default)]
    pub shuffle_cluster_kappa: u8,
    pub deal_per_seat: u16,
    #[serde(default)]
    pub aux0_cards: u16,
    #[serde(default)]
    pub aux1_cards: u16,
    #[serde(default)]
    pub source_tail_reserve: u16,
    /// User-declared containers (`Box`: `sites`, `edges`, `vis_exist`, `vis_identity`).
    #[serde(default)]
    pub boxes: Vec<BoxDecl>,
    /// Initial global scalar variable assignments `(reg_idx, value)`.
    #[serde(default)]
    pub init_regs: Vec<(u8, i32)>,
    /// Initial per-seat scalar variable assignments with per-variable visibility permissions.
    #[serde(default)]
    pub init_seat_vars: Vec<InitSeatVarSpec>,
    /// Global variable indices marked `carry = true` for cross-episode `MatchCarry` persistence.
    #[serde(default)]
    pub carry_global_vars: Vec<u8>,
    /// Per-seat variable indices marked `carry = true` for cross-episode `MatchCarry` persistence.
    #[serde(default)]
    pub carry_seat_vars: Vec<u8>,
    #[serde(default)]
    pub marker_wild: MarkerWildSpec,
    #[serde(default)]
    pub initial_actor: InitialActorPolicy,
    #[serde(default)]
    pub prior_order: Vec<u8>,
}

/// Secondary tuple attachment mode for `SubsetPatternKind::AdjacencyChain`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttachmentSpec {
    #[default]
    None,
    SinglePerStep,
    TwoSinglesTotal,
    PairPerStep,
    TwoPairsTotal,
}

/// Citizen 4a (`SubsetPattern`): Algebraic multiset subset extractor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SubsetPatternKind {
    AdjacencyChain {
        len_min: u8,
        len_max: u8,
        tuple_size: u8,
        step_delta: u8,
        use_coords: bool,
        max_rank: i16,
        same_group: bool,
        allow_wild: bool,
        pure_only: bool,
        attach: AttachmentSpec,
    },
    UniformTupleScale {
        min_len: u8,
        max_len: u8,
        max_rank: i16,
        tier_base: u8,
        tier_step: u8,
        allow_wild: bool,
        wild_tier_offset: u8,
    },
    ExactMultiset {
        required: Vec<(u8, u8)>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubsetPatternSpec {
    pub id: u8,
    pub name: String,
    pub macro_bucket: u8,
    pub tier: u8,
    pub kind: SubsetPatternKind,
}

/// Citizen 4b (`PartitionPattern`): Exact multiset cover predicate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PartitionPatternSpec {
    ChainTuplePlusPair {
        name: String,
        chain_groups_mask: u16,
        allow_triplets: bool,
    },
    UniformPairs {
        name: String,
        pair_count: u8,
        allow_quad_as_two: bool,
    },
    CoverSetPlusOneDup {
        name: String,
        required_ids: Vec<u8>,
    },
}

/// Indirect seat reference resolved dynamically at block runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeatRef {
    Fixed(u8),
    CurrentActor,
    PivotSeat,
    /// Indexes into `setup.prior_order`: `0` = first, `1` = second, `-1` = last, `-2` = second-last.
    PriorOrderIndex(i8),
}

/// Boolean predicate evaluated by `BlockKind::GuardJump`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuardCond {
    PriorOrderMinLen(u8),
    SamePartitionGroup { a: SeatRef, b: SeatRef },
    PartitionCardCountAtLeast {
        seat: SeatRef,
        card_id: u8,
        min_count: u8,
    },
    SeatCardCountAtLeast {
        seat: SeatRef,
        card_id: u8,
        min_count: u8,
    },
    RegAtLeast {
        reg: u8,
        min_val: i32,
    },
    SeatVarAtLeast {
        seat: SeatRef,
        reg: u8,
        min_val: i32,
    },
    /// Universal CPU-style comparison between any two scalar/variable/box/money operands.
    CmpVars {
        op: CmpOp,
        lhs: VarOperand,
        rhs: VarOperand,
    },
    /// True iff `box_addr` currently has an item occupying physical `site_id == eval(site)`.
    BoxSiteOccupied {
        box_addr: BoxAddr,
        site: VarOperand,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarOperand {
    Const(i32),
    GlobalVar(u8),
    SeatVar { seat: SeatRef, reg: u8 },
    MoneyBalance(SeatRef),
    MoneyPot,
    BoxCount(BoxAddr),
    NumSeats,
    SeatIndex(SeatRef),
    FrameDepth,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarDest {
    GlobalVar(u8),
    SeatVar { target: SeatTarget, reg: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AluBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Min,
    Max,
    BitAnd,
    BitOr,
    CmpEq,
    CmpGt,
    CmpGe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReduceMode {
    Sum,
    Max,
    Min,
    CountNonZero,
    ArgMaxSeat,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SiteSel {
    #[default]
    Any,
    Top,
    Bottom,
    Exact(u16),
    FromVar(u8),
}

/// Filter selecting legal cards from a seat's private `Zone` in `SequentialTransferCard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardSelectFilter {
    HighestEffRankNonWild,
    BaseRankAtMost(i16),
    AnyCount { count: u8, same_group: bool },
}

/// FOSG visibility rule applied when transferring cards between `Zone`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisibilityMode {
    PublicAll,
    SharedPair,
    TargetOnly,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptionChoiceSpec {
    pub scale_factor: i32,
    #[serde(default)]
    pub min_money: i64,
    #[serde(default)]
    pub expose_private_zone: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopTerminationSpec {
    FirstReachesThreshold {
        non_pivot_threshold_reg: Option<u8>,
    },
    PartitionGroupAllFinished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaleTriggerSpec {
    PivotWonAndOthersZeroEmits { factor: i32 },
    NonPivotWonAndPivotAtMostOneEmit { factor: i32 },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum LoopTransferSpec {
    PivotAsymmetricZeroSum {
        unit_stake: i64,
    },
    PartitionFinishOrder {
        both_top_stake: i64,
        first_third_stake: i64,
        first_last_stake: i64,
    },
    CapturedScoreDiff {
        stake_per_point: i64,
    },
}

/// Secret partition assignment mode for `BlockKind::SecretPartitionAssign`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SecretAssignMode {
    ByCardHolders {
        pivot_card: u8,
        ally_card: u8,
        #[serde(default = "default_i32_two")]
        solo_stake_scale: i32,
    },
    ShuffledRoles {
        pivot_public: bool,
        role_groups: Vec<u8>,
        #[serde(default)]
        pivot_init_seat_regs: Vec<(u8, i32)>,
        #[serde(default)]
        other_init_seat_regs: Vec<(u8, i32)>,
    },
}

/// Pure declarative card behavior opcode for `BlockKind::TargetedRuleLoop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardBehaviorKind {
    LimitedStrike {
        rate_limit: u8,
        blocked_by_defense2_groups_mask: u16,
        prompt_tag: u8,
        delta_reg0: i16,
    },
    ResponseOnly {
        response_tag: u8,
    },
    RestoreReg0 {
        delta_reg0: i16,
        rescue_tag: u8,
    },
    InstallPersistentSlot {
        slot_id: u8,
        reg_idx: u8,
        reg_val: i16,
        unlimited_rate: bool,
    },
    DrawCards {
        count: u8,
        counter_tag: u8,
    },
    ExtractFromTarget {
        max_distance: u8,
        take_to_actor: bool,
        counter_tag: u8,
    },
    AlternatingContest {
        prompt_tag: u8,
        delta_reg0: i16,
        counter_tag: u8,
    },
    BroadcastPromptOthers {
        prompt_tag: u8,
        delta_reg0: i16,
        counter_tag: u8,
    },
    BroadcastRestoreAll {
        delta_reg0: i16,
        counter_tag: u8,
    },
    RevealAndDraftAll {
        counter_tag: u8,
    },
    DelegateSlot0Strike {
        prompt_tag: u8,
        delta_reg0: i16,
        counter_tag: u8,
    },
    AttachDelayedFlip {
        slot_id: u8,
        self_target: bool,
        max_distance: u8,
        trigger_groups_mask: u16,
        trigger_min_rank: i16,
        trigger_max_rank: i16,
        skip_play_phase: bool,
        trigger_delta_reg0: i16,
        rotate_on_no_trigger: bool,
        counter_tag: u8,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardBehaviorRule {
    pub card_id: u8,
    pub behavior: CardBehaviorKind,
}

/// Citizen 5 (`Block`): Labeled Basic-Block node in the VM control-flow graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockSpec {
    pub id: String,
    pub kind: BlockKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BlockKind {
    /// Zero-step conditional branch over `Zone` / `reg` predicates.
    GuardJump {
        cond: GuardCond,
        #[serde(default)]
        set_pivot_on_true: Option<SeatRef>,
        then_block: String,
        else_block: String,
    },

    /// Single-actor `Zone` card selection & transfer (`SeatPrivate[from] -> SeatPrivate[to]`).
    SequentialTransferCard {
        from_seat: SeatRef,
        to_seat: SeatRef,
        filter: CardSelectFilter,
        visibility: VisibilityMode,
        #[serde(default)]
        set_pivot_to: Option<SeatRef>,
        next_block: String,
    },

    /// Simultaneous multi-seat blind `k`-card rotation (`SeatPrivate[s] -> SeatPrivate[(s + offset) % N]`).
    SimultaneousRotateCards {
        count: u8,
        #[serde(default)]
        same_group: bool,
        #[serde(default = "default_one_u8")]
        offset: u8,
        next_block: String,
    },

    /// Sequential competitive threshold auction assigning `PivotSeat` & transferring `Aux[0]`.
    SequentialAuction {
        max_level: u8,
        #[serde(default = "default_i32_one")]
        overbid_scale: i32,
        #[serde(default)]
        overbid_inc_reg: Option<(u8, i32)>,
        #[serde(default = "default_true")]
        expose_aux0_public: bool,
        #[serde(default)]
        redeal_on_all_pass_max: u8,
        #[serde(default)]
        expose_private_scale: Option<i32>,
        #[serde(default)]
        instant_max_if_card_count: Option<(u8, u8)>,
        next_block: String,
    },

    /// Simultaneous discrete option barrier gated by `Money.require(min_money)`.
    SimultaneousOptions {
        options: Vec<OptionChoiceSpec>,
        next_block: String,
    },

    /// Zero-step secret/partial-information partition & per-seat register assignment.
    SecretPartitionAssign {
        mode: SecretAssignMode,
        next_block: String,
    },

    /// Transfers `Aux[0]` to `PivotSeat` and runs `deposit_count` sequential 1-card deposits back into `Aux[0]`.
    Aux0Exchange {
        deposit_count: u8,
        #[serde(default)]
        set_group_reg_from_last: Option<u8>,
        next_block: String,
    },

    /// Sequential subset-comparison & staging-clear loop terminating via `Money.transfer_matrix`.
    SubsetCompareLoop {
        allow_pass: bool,
        #[serde(default)]
        scale_min_tier: Option<u8>,
        #[serde(default)]
        collect_staging_score: bool,
        #[serde(default)]
        scale_triggers: Vec<ScaleTriggerSpec>,
        #[serde(default)]
        locked_card_ids: Vec<u8>,
        #[serde(default)]
        reveal_partition_on_emit_ids: Vec<u8>,
        #[serde(default)]
        opposite_priority_offset: Option<u8>,
        termination: LoopTerminationSpec,
        transfer: LoopTransferSpec,
    },

    /// Sequential `Source` draw + `PriorityInterrupt` claim/partition loop terminating via `Money.transfer_matrix`.
    DrawInterruptLoop {
        chain_groups_mask: u16,
        chain_next_seat_only: bool,
        allow_triplet_claim: bool,
        allow_quad_claim: bool,
        self_partition_stake: i64,
        claim_partition_stake: i64,
        #[serde(default)]
        quad_instant_stake: i64,
        #[serde(default = "default_one_u8")]
        max_completions: u8,
        #[serde(default)]
        source_empty_ready_stake: i64,
    },

    /// Fixed-round trick-following & `eff_group` dominance loop with final `Aux[0]` score multiplier.
    TrickFollowLoop {
        trump_group: i16,
        #[serde(default = "default_i32_two")]
        aux0_mult_single: i32,
        #[serde(default = "default_i32_four")]
        aux0_mult_pair: i32,
        non_pivot_target_score: i32,
        #[serde(default = "default_score_step")]
        score_step: i32,
        unit_stake: i64,
    },

    /// Declarative table-driven targeted action, persistent-slot, 2-level response & flip-check loop.
    TargetedRuleLoop {
        #[serde(default = "default_two_u8")]
        turn_draw_count: u8,
        #[serde(default = "default_one_u8")]
        dying_rescue_tag: u8,
        #[serde(default)]
        bounty_draw_on_group1_elim: u8,
        #[serde(default)]
        wipe_pivot_on_group0_elim: bool,
        unit_stake: i64,
        rules: Vec<CardBehaviorRule>,
    },

    /// Universal zero-yield `keeper` automatic transition (box move/ring-swap, variable arithmetic, permission flip).
    KeeperOp {
        op: KeeperMicroOp,
        next_block: String,
    },

    /// Universal zero-yield `random` Nature transition (box shuffle or uniform bounded roll into a permissioned variable).
    RandomOp {
        op: RandomMicroOp,
        next_block: String,
    },

    /// Universal `player` decision step (`Single` or `SimultaneousAll` barrier) selecting items via `ItemSelector` into a target `Box`.
    PlayerSelect {
        mode: PlayerScheduleMode,
        from_box: BoxAddr,
        to_box: BoxAddr,
        selector: ItemSelector,
        #[serde(default)]
        vis: BoxVisSpec,
        #[serde(default)]
        set_group_reg_from_last: Option<u8>,
        #[serde(default)]
        set_pivot_to: Option<SeatRef>,
        #[serde(default)]
        record_to_seat_mask_var: Option<u8>,
        next_block: String,
    },

    /// Pushes `(return_block, current_seat, restore_actor)` onto 4-frame `FrameStack` and jumps to `target_block`.
    CallSub {
        target_block: String,
        return_block: String,
        #[serde(default)]
        restore_actor: bool,
    },

    /// Pops top frame from `FrameStack` and resumes at `return_pc` (or `fallback_block` / `HALT` if depth == 0).
    RetSub {
        #[serde(default)]
        fallback_block: String,
    },

    /// Multi-domain `player` input (`IntRange` or `BoardSite`) with `Single`, `SimultaneousAll`, or `PriorityInterrupt` scheduling.
    PlayerYield {
        schedule: YieldSchedule,
        domain: YieldDomain,
        next_block: String,
    },
}

/// Dynamic quantity bound (`Fixed(k)`, `GlobalVar(reg)`, or `SeatVar(reg)` evaluated per acting seat).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CountSource {
    Fixed(u8),
    GlobalVar(u8),
    SeatVar(u8),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectorExtremum {
    #[default]
    Any,
    HighestEffRankNonWild,
    LowestEffRankNonWild,
}

fn default_all_groups_mask() -> u16 {
    0xFFFF
}
fn default_min_i16() -> i16 {
    -32000
}
fn default_max_i16() -> i16 {
    32000
}

/// Parameterized item multiset predicate decoupling "how many & which items" from control flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ItemSelector {
    pub min_count: CountSource,
    pub max_count: CountSource,
    #[serde(default)]
    pub same_group: bool,
    #[serde(default = "default_all_groups_mask")]
    pub groups_mask: u16,
    #[serde(default = "default_min_i16")]
    pub min_base_rank: i16,
    #[serde(default = "default_max_i16")]
    pub max_base_rank: i16,
    #[serde(default)]
    pub extremum: SelectorExtremum,
    #[serde(default)]
    pub forbid_seat_mask_var: Option<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayerScheduleMode {
    Single(SeatRef),
    SimultaneousAll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeeperMicroOp {
    SetGlobalVar {
        reg: u8,
        val: i32,
        #[serde(default)]
        add: bool,
        #[serde(default)]
        vis: BoxVisSpec,
    },
    SetSeatVar {
        target: SeatTarget,
        reg: u8,
        val: i32,
        #[serde(default)]
        add: bool,
        #[serde(default)]
        vis: BoxVisSpec,
    },
    SetVisVar {
        is_seat: bool,
        target: SeatTarget,
        reg: u8,
        vis: BoxVisSpec,
    },
    MoveBox {
        from_box: BoxAddr,
        to_box: BoxAddr,
        #[serde(default)]
        from_site: SiteSel,
        #[serde(default)]
        to_site: SiteSel,
        #[serde(default)]
        ring_offset: Option<i8>,
        #[serde(default)]
        max_items: Option<CountSource>,
        #[serde(default)]
        vis: BoxVisSpec,
        #[serde(default)]
        set_group_reg_from_last: Option<u8>,
        #[serde(default)]
        set_pivot_to: Option<SeatRef>,
    },
    AluCompute {
        dst: VarDest,
        op: AluBinOp,
        lhs: VarOperand,
        rhs: VarOperand,
        #[serde(default)]
        vis: BoxVisSpec,
    },
    ReduceSeats {
        dst: VarDest,
        reg: u8,
        mode: ReduceMode,
        #[serde(default)]
        filter_nonzero_reg: Option<u8>,
    },
    TransferMoneyVar {
        #[serde(default)]
        from_seat: Option<SeatRef>,
        #[serde(default)]
        to_seat: Option<SeatRef>,
        amount: VarOperand,
    },
    QueryBestPattern {
        box_a: BoxAddr,
        #[serde(default)]
        box_b: Option<BoxAddr>,
        out_score_var: VarDest,
    },
    QuerySitePiece {
        box_addr: BoxAddr,
        site: VarOperand,
        #[serde(default)]
        out_type_var: Option<VarDest>,
        #[serde(default)]
        out_rank_var: Option<VarDest>,
    },
    SetCurrentSeat {
        seat: SeatRef,
        #[serde(default)]
        step_offset: i8,
    },
    SetTerminal {
        #[serde(default)]
        winning_group_var: Option<VarOperand>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum YieldSchedule {
    Single(SeatRef),
    SimultaneousAll,
    PriorityInterrupt {
        origin_seat: SeatRef,
        on_all_pass_block: String,
        #[serde(default)]
        push_return_block: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SiteFilter {
    EmptyOnly,
    OccupiedOnly,
    AdjacentAlongEdges {
        box_decl_slot: u8,
        #[serde(default)]
        per_seat: bool,
        from_site_var: VarOperand,
        #[serde(default)]
        allow_occupied: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum YieldDomain {
    IntRange {
        min_val: VarOperand,
        max_val: VarOperand,
        #[serde(default = "default_i32_one")]
        step_unit: i32,
        #[serde(default)]
        allow_pass: bool,
        out_var: VarDest,
    },
    BoardSite {
        target_box: BoxAddr,
        site_filter: SiteFilter,
        #[serde(default)]
        move_from_box: Option<BoxAddr>,
        #[serde(default)]
        move_from_site: SiteSel,
        #[serde(default)]
        allow_pass: bool,
        out_site_var: VarDest,
        #[serde(default)]
        vis: BoxVisSpec,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RandomMicroOp {
    ShuffleBox {
        target_box: BoxAddr,
    },
    RollVar {
        #[serde(default)]
        seat: Option<SeatRef>,
        reg: u8,
        min_val: i32,
        max_val: i32,
        #[serde(default)]
        vis: BoxVisSpec,
    },
}

fn default_i32_one() -> i32 {
    1
}
fn default_i32_two() -> i32 {
    2
}
fn default_i32_four() -> i32 {
    4
}
fn default_two_u8() -> u8 {
    2
}
fn default_score_step() -> i32 {
    40
}
fn default_true() -> bool {
    true
}

/// Flattened, target-independent Mid-Level IR instructions emitted by Pass 3 for inspection & analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IrOp {
    MoneyInit {
        initial: i64,
        ante: i64,
        ante_to_pot: bool,
        allow_negative: bool,
        cap_win_by_own_money: bool,
        max_payout: Option<i64>,
    },
    ZoneDeal {
        per_seat: u16,
        aux0: u16,
        aux1: u16,
        source_tail_reserve: u16,
    },
    BlockLabel {
        pc: u8,
        id: String,
    },
    BranchCond {
        cond: String,
        then_pc: u8,
        else_pc: u8,
    },
    ZoneTransferStep {
        mode: String,
        next_pc: u8,
    },
    TurnOptionBarrier {
        mode: String,
        next_pc: u8,
    },
    SubsetLoopKernel {
        allow_pass: bool,
        patterns: usize,
    },
    InterruptLoopKernel {
        max_completions: u8,
        partitions: usize,
    },
    TrickFollowKernel {
        trump_group: i16,
        target_score: i32,
    },
    TargetedRuleKernel {
        rules: usize,
        turn_draw: u8,
    },
    KeeperMicroStep {
        op: String,
        next_pc: u8,
    },
    RandomMicroStep {
        op: String,
        next_pc: u8,
    },
    PlayerSelectStep {
        mode: String,
        next_pc: u8,
    },
    CallSubStep {
        target_pc: u8,
        return_pc: u8,
    },
    RetSubStep {
        fallback_pc: u8,
    },
    PlayerYieldStep {
        schedule: String,
        domain: String,
        next_pc: u8,
    },
}
