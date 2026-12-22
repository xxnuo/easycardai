//! Declarative Rule Frontend (`RuleSpec`) & Typed Mid-Level IR (`UniCardIrProgram`).
//!
//! Built around 4 restrained First-Class Objects (`Zone`, `Money`, `Pattern`, `Turn`)
//! following an LLVM-inspired 3-stage design (`Frontend -> Typed IR & Passes -> Multi-Target Backends`).

use serde::{Deserialize, Serialize};

use crate::money::MoneyRuleSpec;

pub const MAX_CARDS: usize = 256;
pub const MAX_TYPES: usize = 96;
pub const MAX_ZONES: usize = 28;
pub const MAX_SEATS: usize = 10;
pub const MAX_MEM_SLOTS: usize = 8;
pub const MAX_COUNTERS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleSpec {
    /// Human-readable rule title for debugger display only (ignored by VM execution).
    #[serde(default)]
    pub title: String,
    pub num_seats: u8,
    #[serde(default = "default_max_steps")]
    pub max_steps_guard: u16,
    pub deck: Vec<CardTypeSpec>,
    pub team_mode: TeamModeSpec,

    /// First-class `Money` ledger configuration (replaces ad-hoc stack/cap fields).
    #[serde(default)]
    pub money: MoneyRuleSpec,

    /// Legacy compatibility aliases (if present in v0.1 JSON, folded into `money` during Pass 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_stack: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_cap: Option<i64>,

    #[serde(default)]
    pub wild_rule: WildRuleSpec,
    #[serde(default)]
    pub rank_boost: RankBoostSpec,
    #[serde(default)]
    pub subset_melds: Vec<SubsetMeldSpec>,
    #[serde(default)]
    pub partition_wins: Vec<PartitionWinSpec>,
    pub setup: SetupPhaseSpec,
    pub phases: Vec<PhaseSpec>,
}

fn default_max_steps() -> u16 {
    600
}

fn default_one_u8() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CardTypeSpec {
    pub id: u8,
    pub label: String,
    pub suit: i16,
    pub base_power: i16,
    pub seq_coords: [i8; 2],
    #[serde(default)]
    pub points: i16,
    pub count: u8,
    #[serde(default)]
    pub back_tag: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TeamModeSpec {
    FreeForAll,
    FixedAlternating2Teams,
    DynamicAuction1vRest,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum WildRuleSpec {
    #[default]
    None,
    FixedTypes(Vec<u8>),
    SuitAndPowerReg { suit: i16, rank_reg: u8 },
    PowerRegOnly { rank_reg: u8 },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub enum RankBoostSpec {
    #[default]
    None,
    MatchBasePowerReg { rank_reg: u8, boosted_power: i16 },
}

/// Dynamic setup-time random indicator flip -> wildcard activation (e.g. 天地癞子 / 翻混牌).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndicatorWildSpec {
    #[default]
    None,
    /// Peeks 1 random indicator card from `Stock` (into public `Indicator` zone or revealed top)
    /// and marks all cards matching its `base_power` (and optionally cyclic `next_power` in `min_power..=max_power`) as wild!
    FlipMatchBasePower {
        include_cyclic_next: bool,
        min_power: i16,
        max_power: i16,
    },
}

/// Declarative first-seat selection policy after dealing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FirstSeatPolicy {
    #[default]
    Random,
    FixedSeat(u8),
    /// Seat holding at least 1 copy of `type_id` leads first (e.g., holder of ♥3 / ♦3 leads!).
    HolderOfCardType(u8),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WingSpec {
    #[default]
    None,
    SinglePerGroup,
    TwoSinglesForOneGroup,
    PairPerGroup,
    TwoPairsForOneGroup,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SubsetMeldKind {
    Run {
        len_min: u8,
        len_max: u8,
        count_per_step: u8,
        step_delta: u8,
        use_seq_coords: bool,
        max_power_allowed: i16,
        same_suit: bool,
        allow_wild: bool,
        pure_no_wild_only: bool,
        wing: WingSpec,
    },
    ScaledMultiplicityBomb {
        min_count: u8,
        max_count: u8,
        max_power_allowed: i16,
        tier_base: u8,
        tier_step: u8,
        allow_wild: bool,
        wild_tier_penalty: u8,
    },
    ExactTypeCounts {
        required: Vec<(u8, u8)>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsetMeldSpec {
    pub id: u8,
    pub name: String,
    pub macro_bucket: u8,
    pub tier: u8,
    pub kind: SubsetMeldKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PartitionWinSpec {
    StandardMeldsAndPair {
        name: String,
        sequence_suits_mask: u16,
        allow_triplets: bool,
    },
    ExactPairs {
        name: String,
        total_pairs: u8,
        allow_four_as_two_pairs: bool,
    },
    UniqueSetPlusOneDup {
        name: String,
        required_types: Vec<u8>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupPhaseSpec {
    #[serde(default)]
    pub shuffle_cluster_kappa: u8,
    pub deal_per_seat: u8,
    #[serde(default)]
    pub bonus_zone_cards: u8,
    #[serde(default)]
    pub dead_pool_cards: u8,
    #[serde(default)]
    pub dead_wall_reserve: u8,
    #[serde(default)]
    pub init_counters: Vec<(u8, i32)>,
    #[serde(default)]
    pub indicator_wild: IndicatorWildSpec,
    #[serde(default)]
    pub first_seat_policy: FirstSeatPolicy,
    /// Optional previous-round finish order (`[1st_seat, ..., last_seat]`) driving Tribute stages.
    #[serde(default)]
    pub previous_finish_order: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClimbingTerminationSpec {
    FirstSeatReachesThreshold {
        non_leader_handicap_reg: Option<u8>,
    },
    TeamCompleteFinish,
}

/// Declarative end-of-game `Money.scale` multiplier triggers (e.g. Spring / Anti-Spring).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoneyMultTriggerSpec {
    /// Leader won and all non-leader seats played 0 hands (春天).
    LeaderWinAndOpponentsZeroPlays { factor: i32 },
    /// Non-leader team won and leader played <= 1 hand (反春天).
    NonLeaderWinAndLeaderAtMostOnePlay { factor: i32 },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum ClimbingSettlementSpec {
    /// Winner team collects `base_score * global_mult * mult[leader] * mult[peasant]` via `Money.transfer_matrix`.
    AsymmetricMultiplierZeroSum {
        base_score: i64,
    },
    /// Partnership finish-order settlement via `Money.transfer_matrix`.
    PartnershipFinishOrder {
        double_down_points: i64,
        single_down_points: i64,
        split_down_points: i64,
    },
    /// Captured card points (`5/10/K`) differential settlement via `Money.transfer_matrix`.
    CapturedPointDifferential {
        stake_per_point: i64,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MultiplierOptionSpec {
    pub multiplier: i32,
    /// Minimum `Money` balance required to unlock this multiplier option (`Money.require`).
    #[serde(default)]
    pub min_money: i64,
    /// If `true`, choosing this option exposes the actor's hand publicly (`ExposeZone`).
    #[serde(default)]
    pub expose_hand: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PhaseSpec {
    /// Tribute & Return-Tribute stage between last-round loser(s) and winner(s), with optional resist condition.
    TributeExchange {
        /// E.g. `Some((53, 2))` -> if loser (or losing team in double-down) holds 2 copies of card 53 (大王), tribute is resisted!
        #[serde(default)]
        resist_card_count: Option<(u8, u8)>,
        /// Max `base_power` allowed when winner returns a card back to loser (e.g. `10` for `<= 10`).
        return_max_base_power: i16,
    },

    /// Simultaneous blind `k`-card swap barrier (e.g. 川麻换三张 / 红心大战传三张).
    SwapCardsBarrier {
        card_count: u8,
        #[serde(default)]
        same_suit_only: bool,
        /// `1` = pass to `(seat + 1) % N`, `2` = across, `0` = random offset `1..N`.
        #[serde(default = "default_one_u8")]
        pass_offset: u8,
    },

    /// Dynamic role/bonus auction with optional redeal on all-pass and optional show-hand multiplier.
    Auction1vRest {
        max_bid: u8,
        grab_multiplier: i32,
        grab_handicap_reg: Option<(u8, i32)>,
        reveal_bonus_public: bool,
        /// If everyone passes auction and `redeal_count < redeal_on_all_pass_max`, automatically reshuffles & redeals!
        #[serde(default)]
        redeal_on_all_pass_max: u8,
        /// Optional show-hand multiplier option (`ExposeZone(Hand) + Money.scale_global`).
        #[serde(default)]
        allow_show_hand_mult: Option<i32>,
    },

    /// Simultaneous blind multiplier choice gated by `Money.require(min_money)`.
    SimultaneousMultiplier {
        #[serde(default)]
        multipliers: Vec<i32>,
        #[serde(default)]
        options: Vec<MultiplierOptionSpec>,
    },

    /// Shedding / climbing trick-play loop operating on `Zone`, `Pattern`, `Turn`, and `Money`.
    ClimbingLoop {
        allow_pass: bool,
        bomb_mult_min_tier: Option<u8>,
        #[serde(default)]
        mult_cap: i32,
        #[serde(default)]
        capture_trick_points: bool,
        #[serde(default)]
        mult_triggers: Vec<MoneyMultTriggerSpec>,
        termination: ClimbingTerminationSpec,
        settlement: ClimbingSettlementSpec,
    },

    /// Draw-discard-claim loop with `PriorityClaimWindow`, instant `Money` gang transfers,
    /// optional multi-winner bloody continuation (`max_winners`), and wall-exhaust tenpai settlement.
    DrawDiscardClaimLoop {
        sequence_suits_mask: u16,
        allow_chi_next_only: bool,
        allow_peng: bool,
        allow_gang: bool,
        self_draw_points: i64,
        discard_win_points: i64,
        gang_instant_points: i64,
        #[serde(default = "default_one_u8")]
        max_winners: u8,
        #[serde(default)]
        wall_exhaust_tenpai_penalty: i64,
    },
}

/// Strongly-typed Mid-Level IR instructions generated by LLVM-style Lowering Pass (`Pass 3`).
/// Every instruction operates strictly on the 4 First-Class Objects: `Zone`, `Money`, `Pattern`, `Turn`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IrOp {
    MoneyInitAndAnte {
        ante: i64,
        to_pot: bool,
    },
    ZoneDealAndSetup {
        deal_per_seat: u8,
        bonus_cards: u8,
        dead_pool_cards: u8,
        dead_wall_reserve: u8,
        cluster_kappa: u8,
        indicator_wild: IndicatorWildSpec,
        first_seat_policy: FirstSeatPolicy,
    },
    TurnPhase {
        phase_index: u8,
        op_tag: &'static str,
    },
    MoneyFinalSettleAndAwardPot,
}
