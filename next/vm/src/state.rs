//! Zero-heap-allocation dual-view `VmState` (`Copy`, cache-line aligned)
//! embedding the 4 First-Class Objects: `Zone`, `Money`, `Pattern` slots, and `Turn` state.

use serde::{Deserialize, Serialize};

use crate::ir::{MAX_CARDS, MAX_COUNTERS, MAX_MEM_SLOTS, MAX_SEATS, MAX_TYPES, MAX_ZONES};
use crate::money::MoneyLedger;

pub const ZONE_STOCK: u8 = 0;
pub const ZONE_TABLE: u8 = 1;
pub const ZONE_BONUS: u8 = 2;
pub const ZONE_DEAD_POOL: u8 = 3;
pub const ZONE_TRICK: u8 = 24;
pub const ZONE_INDICATOR: u8 = 25;

#[inline(always)]
pub const fn zone_hand(seat: u8) -> u8 {
    4 + seat
}

#[inline(always)]
pub const fn zone_meld(seat: u8) -> u8 {
    14 + seat
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardInst {
    pub type_id: u8,
    pub zone_id: u8,
    pub back_tag: u8,
    pub order_idx: u8,
    /// FOSG subset observer bitmask: bit `i` == 1 iff seat `i` knows exact `type_id`.
    pub known_mask: u16,
    /// Belief-SG public deductive feasibility mask over card types `0..MAX_TYPES`.
    pub public_feasible: u128,
}

impl Default for CardInst {
    fn default() -> Self {
        Self {
            type_id: 0,
            zone_id: 0,
            back_tag: 0,
            order_idx: 0,
            known_mask: 0,
            public_feasible: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemPlaySlot {
    pub occupied: bool,
    pub owner_seat: u8,
    pub tier: u8,
    pub primary_key: i16,
    pub shape_sig: u32,
    pub lead_suit: i16,
    pub card_count: u8,
    pub single_type_id: u8,
}

pub const MEM_LAST_PLAY: usize = 0;
pub const MEM_LAST_DISCARD: usize = 1;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionKind {
    Pass = 0,
    BidOrGrab = 1,
    SetMultiplier = 2,
    PlaySubset = 3,
    DiscardSingle = 4,
    DeclareSelfWin = 5,
    DeclareConcealedQuad = 6,
    ClaimDiscardWin = 7,
    ClaimOpenQuad = 8,
    ClaimTriplet = 9,
    ClaimSequence = 10,
    ShowHandBid = 11,
    GiveTribute = 12,
    ReturnTribute = 13,
    SelectSwapCards = 14,
}

/// Compact zero-heap action descriptor (`Copy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VmAction {
    pub kind: ActionKind,
    pub actor: u8,
    pub macro_bucket: u8,
    pub declared_tier: u8,
    pub declared_key: i16,
    pub param: i16,
    pub declared_shape: u32,
    pub num_pairs: u8,
    pub total_cards: u8,
    pub pairs: [(u8, u8); 14],
}

impl VmAction {
    #[inline(always)]
    pub const fn empty(kind: ActionKind, actor: u8) -> Self {
        Self {
            kind,
            actor,
            macro_bucket: 0,
            declared_tier: 0,
            declared_key: 0,
            param: 0,
            declared_shape: 0,
            num_pairs: 0,
            total_cards: 0,
            pairs: [(0, 0); 14],
        }
    }

    #[inline(always)]
    pub fn push_card(&mut self, type_id: u8, count: u8) {
        if count == 0 {
            return;
        }
        for i in 0..(self.num_pairs as usize) {
            if self.pairs[i].0 == type_id {
                self.pairs[i].1 += count;
                self.total_cards += count;
                return;
            }
        }
        let idx = self.num_pairs as usize;
        if idx < self.pairs.len() {
            self.pairs[idx] = (type_id, count);
            self.num_pairs += 1;
            self.total_cards += count;
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PendingMode {
    Sequential = 0,
    SimultaneousBarrier = 1,
    PriorityClaimWindow = 2,
    Terminal = 3,
}

/// Cache-line aligned, 100% stack-allocated dual-view virtual machine state (`Copy`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct VmState {
    // 1. Zone & Particle Multiset Object
    pub num_cards: u16,
    pub stock_cursor: u16,
    pub stock_end: u16,
    pub instances: [CardInst; MAX_CARDS],
    pub zone_counts: [[u8; MAX_TYPES]; MAX_ZONES],
    pub zone_presence: [u128; MAX_ZONES],
    pub zone_totals: [u16; MAX_ZONES],

    // Dynamic runtime card attributes (supports level boost & flipped random laizi/indicator!)
    pub eff_power: [i16; MAX_TYPES],
    pub wild_mask: u128,
    pub indicator_type_id: i16,

    // 2. Pattern Memory Object
    pub mem_slots: [MemPlaySlot; MAX_MEM_SLOTS],

    // 3. First-Class Money Ledger Object
    pub money: MoneyLedger,

    // 4. Turn, Coalition & Stage Registers
    pub num_seats: u8,
    pub active_mask: u16,
    pub finished_mask: u16,
    pub finish_order: [u8; MAX_SEATS],
    pub finish_count: u8,

    pub team_id: [u8; MAX_SEATS],
    pub team_known_mask: [u16; MAX_SEATS],
    pub leader_seat: u8,
    pub counters: [i32; MAX_COUNTERS],

    // Play & point capture counters (drives Spring/Anti-Spring & 5/10/K trick points)
    pub play_counts: [u16; MAX_SEATS],
    pub captured_points: [i32; MAX_SEATS],
    pub trick_points_acc: i32,

    pub phase_idx: u8,
    pub pending_mode: PendingMode,
    pub current_seat: u8,
    pub step_dir: i8,
    pub consecutive_passes: u8,

    // Auction & Redeal tracking
    pub auction_highest_bid: u8,
    pub auction_winner: i8,
    pub auction_turns_taken: u8,
    pub auction_can_bid_mask: u16,
    pub redeal_count: u8,

    // Tribute & Swap-Cards barrier tracking
    pub tribute_giver: i8,
    pub tribute_receiver: i8,
    pub tribute_waiting_return: bool,
    pub swap_picks: [[(u8, u8); 4]; MAX_SEATS],

    // Simultaneous multiplier barrier tracking
    pub barrier_pending_mask: u16,
    pub barrier_choices: [i16; MAX_SEATS],
    pub barrier_expose: [bool; MAX_SEATS],

    // Priority claim window tracking
    pub claim_source_seat: u8,
    pub claim_tile_type: u8,
    pub claim_pending_mask: u16,
    pub claim_best_prio: u8,
    pub claim_best_action: VmAction,
    pub has_drawn_this_turn: bool,

    pub step_count: u16,
    pub winner_team: i8,
}

impl VmState {
    pub fn zeroed() -> Self {
        Self {
            num_cards: 0,
            stock_cursor: 0,
            stock_end: 0,
            instances: [CardInst::default(); MAX_CARDS],
            zone_counts: [[0; MAX_TYPES]; MAX_ZONES],
            zone_presence: [0; MAX_ZONES],
            zone_totals: [0; MAX_ZONES],
            eff_power: [0; MAX_TYPES],
            wild_mask: 0,
            indicator_type_id: -1,
            mem_slots: [MemPlaySlot::default(); MAX_MEM_SLOTS],
            money: MoneyLedger::zeroed(),
            num_seats: 0,
            active_mask: 0,
            finished_mask: 0,
            finish_order: [0; MAX_SEATS],
            finish_count: 0,
            team_id: [0; MAX_SEATS],
            team_known_mask: [0; MAX_SEATS],
            leader_seat: 0,
            counters: [0; MAX_COUNTERS],
            play_counts: [0; MAX_SEATS],
            captured_points: [0; MAX_SEATS],
            trick_points_acc: 0,
            phase_idx: 0,
            pending_mode: PendingMode::Sequential,
            current_seat: 0,
            step_dir: 1,
            consecutive_passes: 0,
            auction_highest_bid: 0,
            auction_winner: -1,
            auction_turns_taken: 0,
            auction_can_bid_mask: 0,
            redeal_count: 0,
            tribute_giver: -1,
            tribute_receiver: -1,
            tribute_waiting_return: false,
            swap_picks: [[(0, 0); 4]; MAX_SEATS],
            barrier_pending_mask: 0,
            barrier_choices: [1; MAX_SEATS],
            barrier_expose: [false; MAX_SEATS],
            claim_source_seat: 0,
            claim_tile_type: 0,
            claim_pending_mask: 0,
            claim_best_prio: 0,
            claim_best_action: VmAction::empty(ActionKind::Pass, 0),
            has_drawn_this_turn: false,
            step_count: 0,
            winner_team: -1,
        }
    }

    #[inline(always)]
    pub fn is_terminal(&self) -> bool {
        self.pending_mode == PendingMode::Terminal
    }

    #[inline(always)]
    pub fn public_mask_all(&self) -> u16 {
        (1u16 << self.num_seats) - 1
    }

    /// Verifies exact multiset conservation law across all physical zones.
    pub fn verify_conservation(&self, expected_totals: &[u8; MAX_TYPES]) -> bool {
        let mut sum_cards = 0u16;
        for (t, &exp) in expected_totals.iter().enumerate() {
            let mut c_sum = 0u16;
            for z in 0..MAX_ZONES {
                c_sum += self.zone_counts[z][t] as u16;
            }
            if c_sum != exp as u16 {
                return false;
            }
            sum_cards += c_sum;
        }
        sum_cards == self.num_cards
    }
}

/// Factored Observation event entry emitted by `step()`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FosgEvent {
    pub step: u16,
    pub actor: u8,
    pub summary_pub: String,
    pub known_mask: u16,
    pub moved_cards: Vec<(u8, u8)>,
}

/// Mid-game external state injection descriptor (`load_snapshot`) for online IS-MCTS & live tracker integration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MidGameSnapshot {
    pub observer_seat: u8,
    /// Exact `(type_id, count)` cards held in `observer_seat`'s hand.
    pub observer_hand: Vec<(u8, u8)>,
    /// Any publicly revealed cards known to still sit inside specific seats' hands (e.g. unplayed Taken landlord bonus cards or shown hand).
    #[serde(default)]
    pub public_known_in_hands: Vec<(u8, Vec<(u8, u8)>)>,
    /// Total remaining hand card count for each seat `0..num_seats`.
    pub seat_hand_totals: Vec<u16>,
    /// Publicly played/discarded cards on `ZONE_TABLE`.
    #[serde(default)]
    pub table_played: Vec<(u8, u8)>,
    /// Open melds `(seat, Vec<(type_id, count)>)` on `zone_meld(seat)`.
    #[serde(default)]
    pub open_melds: Vec<(u8, Vec<(u8, u8)>)>,
    /// Unplayable dead pool count (e.g. 9 blind cards in 2p DouDiZhu).
    #[serde(default)]
    pub dead_pool_count: u16,
    /// Current `Money` balances per seat (optional; defaults to `rule.spec.money.initial_balance`).
    #[serde(default)]
    pub money_balances: Vec<i64>,
    pub global_mult: i32,
    #[serde(default)]
    pub seat_mult: Vec<i32>,
    pub leader_seat: u8,
    pub team_id: Vec<u8>,
    pub current_seat: u8,
    pub phase_idx: u8,
    #[serde(default)]
    pub last_play: Option<MemPlaySlot>,
    #[serde(default)]
    pub counters: Vec<(u8, i32)>,
    #[serde(default)]
    pub seed: u64,
}
