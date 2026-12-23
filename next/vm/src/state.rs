//! Zero-heap-allocation dual-view `VmState` (`Copy`, cache-line aligned)
//! embedding the 5 pure First-Class Citizens: `Card` instances, `Zone` containers,
//! `Money` ledger & registers, `Pattern` memory slots, and `Block` execution state.

use serde::{Deserialize, Serialize};

use crate::ir::{MAX_CARDS, MAX_MEM_SLOTS, MAX_REGS, MAX_SEATS, MAX_TYPES, MAX_ZONES};
use crate::money::MoneyLedger;

pub const ZONE_SOURCE: u8 = 0;
pub const ZONE_PUBLIC: u8 = 1;
pub const ZONE_AUX0: u8 = 2;
pub const ZONE_AUX1: u8 = 3;
pub const ZONE_STAGING: u8 = 24;
pub const ZONE_MARKER: u8 = 25;

#[inline(always)]
pub const fn zone_seat_private(seat: u8) -> u8 {
    4 + seat
}

#[inline(always)]
pub const fn zone_seat_public(seat: u8) -> u8 {
    14 + seat
}

#[inline(always)]
pub const fn zone_seat_box(slot: u8, seat: u8) -> u8 {
    match slot {
        0 => 4 + seat,
        1 => 14 + seat,
        _ => 26 + seat,
    }
}

#[inline(always)]
pub const fn zone_global_box(box_id: u8) -> u8 {
    match box_id {
        0..=3 => box_id,
        4 => ZONE_STAGING,
        5 => ZONE_MARKER,
        _ => 36 + ((box_id.saturating_sub(6)) & 3),
    }
}

/// Pure-value cross-episode state packet exported at `Terminal` for multi-game series (`MatchCarry`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchCarry {
    pub carried_global_vars: Vec<(u8, i32)>,
    pub carried_seat_vars: Vec<(u8, Vec<i32>)>,
    pub finish_order: Vec<u8>,
    pub winning_group: i8,
    pub money_balances: Vec<i64>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardInst {
    pub type_id: u8,
    pub zone_id: u8,
    pub back_group: u8,
    pub order_idx: u8,
    /// FOSG observer bitmask: bit `i` == 1 iff seat `i` knows exact `type_id`.
    pub known_mask: u16,
    /// Physical site/slot index (`0..sites`) inside `zone_id` (board coordinate or ordered stack slot; sits in free `#[repr(C)]` padding!).
    pub site_id: u16,
    /// Belief-SG public deductive feasibility mask over card types `0..MAX_TYPES`.
    pub public_feasible: u128,
}

impl Default for CardInst {
    fn default() -> Self {
        Self {
            type_id: 0,
            zone_id: 0,
            back_group: 0,
            order_idx: 0,
            known_mask: 0,
            site_id: 0,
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
    pub lead_group: i16,
    pub card_count: u8,
    pub single_type_id: u8,
}

pub const MEM_ACTIVE_SUBSET: usize = 0;
pub const MEM_LAST_SINGLE: usize = 1;

/// Pure game-agnostic VM atomic action opcodes (6 universal primitives).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActionOp {
    /// Decline / yield current decision or interrupt window.
    Pass = 0,
    /// Choose discrete integer option (`param` = level/scale, `declared_tier` = expose private zone flag).
    SelectOption = 1,
    /// Transfer selected card(s) between `Zone`s (`SeatPrivate -> Public/Staging/SeatPrivate`).
    TransferCards = 2,
    /// Emit a multiset matching a `SubsetPattern` (beating `MEM_ACTIVE_SUBSET` when occupied).
    EmitSubset = 3,
    /// Expose a matched tuple/chain into `SeatPublic[actor]` (`param`: 0=self4, 1=claim2_adj, 2=claim2_eq, 3=claim3_eq).
    ExposeTuple = 4,
    /// Prove `SeatPrivate[actor]` (+ optional claimed card when `param == 1`) satisfies `PartitionPattern`.
    DeclarePartition = 5,
}

pub const MAX_SEAT_REGS: usize = 8;
pub const MAX_CALL_FRAMES: usize = 4;

/// Fixed 4-byte subroutine / interrupt return frame (`FrameStack[0..4]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallFrame {
    pub return_pc: u8,
    pub saved_actor: u8,
    pub restore_actor: bool,
    pub pad: u8,
}

/// Generic stack frame for bounded response, counter, rescue, draft & end-turn discard prompts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseFrame {
    pub kind: u8,
    pub required_tag: u8,
    pub source_seat: u8,
    pub responder_seat: u8,
    pub victim_seat: u8,
    pub pending_card_id: u8,
    pub pending_seats_mask: u16,
    pub delta_reg0: i16,
}

/// Compact zero-heap action descriptor (`Copy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VmAction {
    pub op: ActionOp,
    pub actor: u8,
    pub target_seat: i8,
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
    pub const fn empty(op: ActionOp, actor: u8) -> Self {
        Self {
            op,
            actor,
            target_seat: -1,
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
    PriorityInterrupt = 2,
    Terminal = 3,
}

/// Cache-line aligned, 100% stack-allocated dual-view virtual machine state (`Copy`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct VmState {
    // 1. Zone & Card Particle Multiset Object
    pub num_cards: u16,
    pub source_cursor: u16,
    pub source_end: u16,
    pub instances: [CardInst; MAX_CARDS],
    pub zone_counts: [[u8; MAX_TYPES]; MAX_ZONES],
    pub zone_presence: [u128; MAX_ZONES],
    pub zone_totals: [u16; MAX_ZONES],

    // Dynamic runtime card attributes
    pub eff_rank: [i16; MAX_TYPES],
    pub eff_group: [i16; MAX_TYPES],
    pub wild_mask: u128,
    pub locked_mask: u128,
    pub reveal_emit_mask: u128,
    pub marker_type_id: i16,

    // 2. Pattern Memory Slots
    pub mem_slots: [MemPlaySlot; MAX_MEM_SLOTS],

    // 3. First-Class Money Ledger, Permissioned Variables & 128-bit Mask Variables
    pub money: MoneyLedger,
    pub regs: [i32; MAX_REGS],
    pub reg_vis: [u16; MAX_REGS],
    pub seat_regs: [[i32; MAX_SEAT_REGS]; MAX_SEATS],
    pub seat_reg_vis: [[u16; MAX_SEAT_REGS]; MAX_SEATS],
    pub seat_masks: [u128; MAX_SEATS],
    pub box_vis_exist: [u16; MAX_ZONES],
    pub box_vis_identity: [u16; MAX_ZONES],
    pub box_sites: [u16; MAX_ZONES],
    pub box_ordered: [bool; MAX_ZONES],

    // 4. Seat Partition & Completion State
    pub num_seats: u8,
    pub active_mask: u16,
    pub finished_mask: u16,
    pub eliminated_mask: u16,
    pub finish_order: [u8; MAX_SEATS],
    pub finish_count: u8,

    pub partition_group: [u8; MAX_SEATS],
    pub partition_known_mask: [u16; MAX_SEATS],
    pub pivot_seat: u8,

    // Emit & score accumulators
    pub emit_counts: [u16; MAX_SEATS],
    pub captured_scores: [i32; MAX_SEATS],
    pub staging_score_acc: i32,

    // 5. Basic-Block Program Counter & Turn Scheduler State
    pub block_pc: u8,
    pub pending_mode: PendingMode,
    pub current_seat: u8,
    pub step_dir: i8,
    pub consecutive_passes: u8,
    pub opposite_tried: bool,

    // Auction & Aux0Exchange block runtime state
    pub auction_high_level: u8,
    pub auction_winner: i8,
    pub auction_turns_taken: u8,
    pub auction_active_mask: u16,
    pub redeal_count: u8,
    pub aux0_deposited: u8,

    // Simultaneous barrier runtime state (options or card rotation)
    pub barrier_pending_mask: u16,
    pub barrier_choices: [i16; MAX_SEATS],
    pub barrier_expose: [bool; MAX_SEATS],
    pub rotate_picks: [[(u8, u8); 4]; MAX_SEATS],

    // Priority interrupt window runtime state
    pub interrupt_source_seat: u8,
    pub interrupt_card_type: u8,
    pub interrupt_pending_mask: u16,
    pub interrupt_best_prio: u8,
    pub interrupt_best_action: VmAction,
    pub drawn_this_turn: bool,

    // TrickFollowLoop runtime state
    pub trick_plays_taken: u8,
    pub trick_leader: u8,
    pub trick_lead_group: i16,
    pub trick_tuple_size: u8,
    pub trick_chain_len: u8,
    pub trick_card_count: u8,
    pub trick_best_seat: u8,
    pub trick_best_is_trump: bool,
    pub trick_best_key: i16,

    // TargetedRuleLoop bounded 3-frame response stack & turn owner
    pub turn_owner: u8,
    pub resp_depth: u8,
    pub resp_stack: [ResponseFrame; 3],
    pub last_flip_card: i16,

    // Universal 4-level fixed Call / Interrupt Return Stack (`FrameStack[0..4]`)
    pub frame_depth: u8,
    pub frame_stack: [CallFrame; MAX_CALL_FRAMES],

    pub step_count: u16,
    pub winning_group: i8,
}

impl VmState {
    pub fn zeroed() -> Self {
        Self {
            num_cards: 0,
            source_cursor: 0,
            source_end: 0,
            instances: [CardInst::default(); MAX_CARDS],
            zone_counts: [[0; MAX_TYPES]; MAX_ZONES],
            zone_presence: [0; MAX_ZONES],
            zone_totals: [0; MAX_ZONES],
            eff_rank: [0; MAX_TYPES],
            eff_group: [0; MAX_TYPES],
            wild_mask: 0,
            locked_mask: 0,
            reveal_emit_mask: 0,
            marker_type_id: -1,
            mem_slots: [MemPlaySlot::default(); MAX_MEM_SLOTS],
            money: MoneyLedger::zeroed(),
            regs: [0; MAX_REGS],
            reg_vis: [0xFFFF; MAX_REGS],
            seat_regs: [[0; MAX_SEAT_REGS]; MAX_SEATS],
            seat_reg_vis: [[0xFFFF; MAX_SEAT_REGS]; MAX_SEATS],
            seat_masks: [0; MAX_SEATS],
            box_vis_exist: [0xFFFF; MAX_ZONES],
            box_vis_identity: [0xFFFF; MAX_ZONES],
            box_sites: [1; MAX_ZONES],
            box_ordered: [false; MAX_ZONES],
            num_seats: 0,
            active_mask: 0,
            finished_mask: 0,
            eliminated_mask: 0,
            finish_order: [0; MAX_SEATS],
            finish_count: 0,
            partition_group: [0; MAX_SEATS],
            partition_known_mask: [0; MAX_SEATS],
            pivot_seat: 0,
            emit_counts: [0; MAX_SEATS],
            captured_scores: [0; MAX_SEATS],
            staging_score_acc: 0,
            block_pc: 0,
            pending_mode: PendingMode::Sequential,
            current_seat: 0,
            step_dir: 1,
            consecutive_passes: 0,
            opposite_tried: false,
            auction_high_level: 0,
            auction_winner: -1,
            auction_turns_taken: 0,
            auction_active_mask: 0,
            redeal_count: 0,
            aux0_deposited: 0,
            barrier_pending_mask: 0,
            barrier_choices: [1; MAX_SEATS],
            barrier_expose: [false; MAX_SEATS],
            rotate_picks: [[(0, 0); 4]; MAX_SEATS],
            interrupt_source_seat: 0,
            interrupt_card_type: 0,
            interrupt_pending_mask: 0,
            interrupt_best_prio: 0,
            interrupt_best_action: VmAction::empty(ActionOp::Pass, 0),
            drawn_this_turn: false,
            trick_plays_taken: 0,
            trick_leader: 0,
            trick_lead_group: -1,
            trick_tuple_size: 1,
            trick_chain_len: 1,
            trick_card_count: 1,
            trick_best_seat: 0,
            trick_best_is_trump: false,
            trick_best_key: -999,
            turn_owner: 0,
            resp_depth: 0,
            resp_stack: [ResponseFrame::default(); 3],
            last_flip_card: -1,
            frame_depth: 0,
            frame_stack: [CallFrame::default(); MAX_CALL_FRAMES],
            step_count: 0,
            winning_group: -1,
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
    pub observer_private_cards: Vec<(u8, u8)>,
    #[serde(default)]
    pub public_known_in_private: Vec<(u8, Vec<(u8, u8)>)>,
    pub seat_private_totals: Vec<u16>,
    #[serde(default)]
    pub public_zone_cards: Vec<(u8, u8)>,
    #[serde(default)]
    pub seat_public_zones: Vec<(u8, Vec<(u8, u8)>)>,
    #[serde(default)]
    pub aux1_hidden_count: u16,
    #[serde(default)]
    pub money_balances: Vec<i64>,
    pub global_mult: i32,
    #[serde(default)]
    pub seat_mult: Vec<i32>,
    pub pivot_seat: u8,
    pub partition_group: Vec<u8>,
    pub current_seat: u8,
    pub block_pc: u8,
    #[serde(default)]
    pub active_subset: Option<MemPlaySlot>,
    #[serde(default)]
    pub regs: Vec<(u8, i32)>,
    #[serde(default)]
    pub seed: u64,
}
