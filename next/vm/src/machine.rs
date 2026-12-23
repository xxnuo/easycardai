//! Universal Basic-Block Execution Engine operating strictly on the 5 First-Class Citizens:
//! `Card`, `Zone`, `Money`, `Pattern`, and `Block` (`GuardJump`, `SequentialTransferCard`,
//! `SimultaneousRotateCards`, `SequentialAuction`, `SimultaneousOptions`, `SubsetCompareLoop`, `DrawInterruptLoop`).

use crate::compiler::{CompiledRule, BLOCK_HALT};
use crate::ir::*;
use crate::money::MoneyLedger;
use crate::pattern::{generate_subset_actions, is_ready_for_partition, matches_any_partition};
use crate::simd_ops::FastRng;
use crate::state::*;

pub use crate::snapshot::{
    load_snapshot, observe_state, resample_hidden_for_observer, ObservedCard, PlayerObservation,
    SeatObservation,
};

pub fn new_episode(rule: &CompiledRule, seed: u64) -> VmState {
    new_episode_with_balances(rule, seed, None)
}

pub fn new_episode_with_carry(rule: &CompiledRule, seed: u64, carry: &MatchCarry) -> VmState {
    let bal = (!carry.money_balances.is_empty()).then_some(carry.money_balances.as_slice());
    let mut rng = FastRng::from_seed(seed);
    let mut st = VmState::zeroed();
    let n = rule.spec.num_seats;
    st.num_seats = n;
    st.active_mask = (1u16 << n) - 1;
    st.step_dir = 1;
    st.money = MoneyLedger::init(&rule.spec.money, n, bal);
    for &(reg, val) in &rule.spec.setup.init_regs {
        if (reg as usize) < MAX_REGS {
            st.regs[reg as usize] = val;
        }
    }
    deal_and_reset_zones(rule, &mut st, &mut rng);
    crate::machine_automaton::apply_match_carry(&mut st, carry);
    refresh_dynamic_attrs(rule, &mut st);
    st.block_pc = 0;
    enter_block(rule, &mut st, 0);
    keeper_complete(rule, &mut st);
    st
}

pub fn new_episode_with_balances(
    rule: &CompiledRule,
    seed: u64,
    custom_balances: Option<&[i64]>,
) -> VmState {
    let mut rng = FastRng::from_seed(seed);
    let mut st = VmState::zeroed();
    let n = rule.spec.num_seats;
    st.num_seats = n;
    st.active_mask = (1u16 << n) - 1;
    st.step_dir = 1;

    st.money = MoneyLedger::init(&rule.spec.money, n, custom_balances);

    for &(reg, val) in &rule.spec.setup.init_regs {
        if (reg as usize) < MAX_REGS {
            st.regs[reg as usize] = val;
        }
    }

    deal_and_reset_zones(rule, &mut st, &mut rng);

    st.block_pc = 0;
    enter_block(rule, &mut st, 0);
    keeper_complete(rule, &mut st);
    st
}

fn deal_and_reset_zones(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) {
    let n = rule.spec.num_seats;
    st.zone_counts = [[0; MAX_TYPES]; MAX_ZONES];
    st.zone_presence = [0; MAX_ZONES];
    st.zone_totals = [0; MAX_ZONES];
    st.mem_slots = [MemPlaySlot::default(); MAX_MEM_SLOTS];
    st.finished_mask = 0;
    st.finish_count = 0;
    st.emit_counts = [0; MAX_SEATS];
    st.captured_scores = [0; MAX_SEATS];
    st.staging_score_acc = 0;
    st.marker_type_id = -1;
    crate::machine_automaton::init_boxes_and_vars(rule, st);

    for s in 0..(n as usize) {
        match rule.spec.partition_mode {
            PartitionMode::Independent => {
                st.partition_group[s] = s as u8;
                st.partition_known_mask[s] = st.active_mask;
            }
            PartitionMode::AlternatingPairs => {
                st.partition_group[s] = (s % 2) as u8;
                st.partition_known_mask[s] = st.active_mask;
            }
            PartitionMode::DynamicPivotVsRest => {
                st.partition_group[s] = 255;
                st.partition_known_mask[s] = 0;
            }
        }
    }

    let mut idx: usize = 0;
    for c in &rule.spec.cards {
        let feas = rule.back_domain_masks[(c.back_group as usize).min(15)];
        for _ in 0..c.count {
            st.instances[idx] = CardInst {
                type_id: c.id,
                zone_id: ZONE_SOURCE,
                back_group: c.back_group,
                order_idx: (idx & 0xFF) as u8,
                known_mask: 0,
                site_id: idx as u16,
                public_feasible: feas,
            };
            idx += 1;
        }
    }
    st.num_cards = idx as u16;

    shuffle_instances(
        &mut st.instances[..idx],
        rule.spec.setup.shuffle_cluster_kappa,
        rng,
    );

    for (pos, inst) in st.instances[..idx].iter_mut().enumerate() {
        inst.order_idx = (pos & 0xFF) as u8;
        inst.site_id = pos as u16;
    }
    for pos in 0..idx {
        let tid = st.instances[pos].type_id;
        add_histogram(st, ZONE_SOURCE, tid, 1);
    }

    let mut cur: usize = 0;
    let deal_each = rule.spec.setup.deal_per_seat as usize;
    for seat in 0..n {
        let hz = zone_seat_private(seat);
        let seat_bit = 1u16 << seat;
        for _ in 0..deal_each {
            move_inst_direct(st, cur, hz, seat_bit);
            cur += 1;
        }
    }

    for _ in 0..(rule.spec.setup.aux0_cards as usize) {
        move_inst_direct(st, cur, ZONE_AUX0, 0);
        cur += 1;
    }
    for _ in 0..(rule.spec.setup.aux1_cards as usize) {
        move_inst_direct(st, cur, ZONE_AUX1, 0);
        cur += 1;
    }

    st.source_cursor = cur as u16;
    let tail_res = rule.spec.setup.source_tail_reserve as usize;
    st.source_end = (idx.saturating_sub(tail_res).max(cur)) as u16;

    match rule.spec.setup.initial_actor {
        InitialActorPolicy::Random => {
            let s = (rng.next_bounded(n as usize)) as u8;
            st.pivot_seat = s;
            st.current_seat = s;
        }
        InitialActorPolicy::FixedSeat(s) => {
            let clamped = s.min(n - 1);
            st.pivot_seat = clamped;
            st.current_seat = clamped;
        }
        InitialActorPolicy::HolderOfCard(target_tid) => {
            let mut found = 0u8;
            if (target_tid as usize) < MAX_TYPES {
                for s in 0..n {
                    if st.zone_counts[zone_seat_private(s) as usize][target_tid as usize] > 0 {
                        found = s;
                        break;
                    }
                }
            }
            st.pivot_seat = found;
            st.current_seat = found;
        }
    }

    refresh_dynamic_attrs(rule, st);

    if let MarkerWildSpec::RevealSourceTopMatchRank {
        cyclic_next,
        min_rank,
        max_rank,
    } = rule.spec.setup.marker_wild
    {
        let ind_tid = if (st.source_cursor as usize) < (st.num_cards as usize) {
            let p = st.source_cursor as usize;
            let pub_all = st.public_mask_all();
            st.instances[p].known_mask |= pub_all;
            st.instances[p].public_feasible = 1u128 << st.instances[p].type_id;
            st.instances[p].type_id
        } else {
            (rng.next_bounded(rule.num_types)) as u8
        };
        st.marker_type_id = ind_tid as i16;
        let p0 = rule.spec.cards[ind_tid as usize].rank.clamp(min_rank, max_rank);
        let span = (max_rank - min_rank + 1).max(1);
        let p1 = if cyclic_next {
            min_rank + ((p0 - min_rank + 1).rem_euclid(span))
        } else {
            p0
        };
        for c in &rule.spec.cards {
            if c.rank == p0 || c.rank == p1 {
                st.wild_mask |= 1u128 << c.id;
            }
        }
    }
}

fn shuffle_instances(slice: &mut [CardInst], kappa: u8, rng: &mut FastRng) {
    let len = slice.len();
    if len <= 1 {
        return;
    }
    if kappa == 0 {
        for i in (1..len).rev() {
            let j = rng.next_bounded(i + 1);
            slice.swap(i, j);
        }
    } else {
        slice.sort_unstable_by_key(|c| c.type_id);
        let swaps = ((255usize - kappa as usize) * len) / 128 + 4;
        for _ in 0..swaps {
            let bsize = rng.next_bounded(6) + 1;
            let a = rng.next_bounded(len.saturating_sub(bsize).max(1));
            let b = rng.next_bounded(len.saturating_sub(bsize).max(1));
            if a.abs_diff(b) >= bsize {
                for k in 0..bsize {
                    slice.swap(a + k, b + k);
                }
            }
        }
    }
}

#[inline(always)]
pub(crate) fn add_histogram(st: &mut VmState, zone: u8, tid: u8, delta: u8) {
    let z = zone as usize;
    let t = tid as usize;
    st.zone_counts[z][t] += delta;
    st.zone_totals[z] += delta as u16;
    st.zone_presence[z] |= 1u128 << t;
}

#[inline(always)]
pub(crate) fn sub_histogram(st: &mut VmState, zone: u8, tid: u8, delta: u8) {
    let z = zone as usize;
    let t = tid as usize;
    st.zone_counts[z][t] -= delta;
    st.zone_totals[z] -= delta as u16;
    if st.zone_counts[z][t] == 0 {
        st.zone_presence[z] &= !(1u128 << t);
    }
}

#[inline(always)]
fn move_inst_direct(st: &mut VmState, idx: usize, dst_zone: u8, or_known_mask: u16) {
    let old_zone = st.instances[idx].zone_id;
    let tid = st.instances[idx].type_id;
    if old_zone != dst_zone {
        sub_histogram(st, old_zone, tid, 1);
        add_histogram(st, dst_zone, tid, 1);
        st.instances[idx].zone_id = dst_zone;
    }
    st.instances[idx].known_mask |= or_known_mask;
    if st.instances[idx].known_mask == st.public_mask_all() {
        st.instances[idx].public_feasible = 1u128 << tid;
    }
}

fn expose_zone_to_mask(st: &mut VmState, zone: u8, viewer_mask: u16) {
    let pub_all = st.public_mask_all();
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == zone {
            st.instances[idx].known_mask |= viewer_mask;
            if st.instances[idx].known_mask == pub_all {
                let tid = st.instances[idx].type_id;
                st.instances[idx].public_feasible = 1u128 << tid;
            }
        }
    }
}

fn move_cards_by_type(
    st: &mut VmState,
    src_zone: u8,
    dst_zone: u8,
    tid: u8,
    mut count: u8,
    or_known_mask: u16,
) {
    if count == 0 {
        return;
    }
    for idx in 0..(st.num_cards as usize) {
        if count == 0 {
            break;
        }
        let inst = &st.instances[idx];
        if inst.zone_id == src_zone && inst.type_id == tid {
            move_inst_direct(st, idx, dst_zone, or_known_mask);
            count -= 1;
        }
    }
}

#[inline(always)]
pub fn refresh_dynamic_attrs(rule: &CompiledRule, st: &mut VmState) {
    for tid in 0..rule.num_types {
        let (eg, er) = rule.compute_dynamic_group_and_rank(tid, &st.regs);
        st.eff_group[tid] = eg;
        st.eff_rank[tid] = er;
    }
    st.wild_mask = rule.compute_base_wild_mask(&st.regs);
}

#[inline(always)]
pub fn move_inst_direct_public(st: &mut VmState, idx: usize, dst_zone: u8, or_known_mask: u16) {
    move_inst_direct(st, idx, dst_zone, or_known_mask);
}

#[inline(always)]
pub fn expose_zone_to_mask_public(st: &mut VmState, zone: u8, viewer_mask: u16) {
    expose_zone_to_mask(st, zone, viewer_mask);
}

#[inline(always)]
pub fn move_cards_by_type_public(
    st: &mut VmState,
    src_zone: u8,
    dst_zone: u8,
    tid: u8,
    count: u8,
    or_known_mask: u16,
) {
    move_cards_by_type(st, src_zone, dst_zone, tid, count, or_known_mask);
}

#[inline(always)]
pub fn enter_block_public(rule: &CompiledRule, st: &mut VmState, target_pc: u8) {
    enter_block(rule, st, target_pc);
}

#[inline(always)]
pub fn resolve_seat_ref_public(rule: &CompiledRule, st: &VmState, sr: SeatRef) -> u8 {
    resolve_seat_ref(rule, st, sr)
}

#[inline(always)]
fn resolve_seat_ref(rule: &CompiledRule, st: &VmState, sr: SeatRef) -> u8 {
    let n = st.num_seats.max(1);
    match sr {
        SeatRef::Fixed(s) => s.min(n - 1),
        SeatRef::CurrentActor => st.current_seat.min(n - 1),
        SeatRef::PivotSeat => st.pivot_seat.min(n - 1),
        SeatRef::PriorOrderIndex(rel) => {
            let order = &rule.spec.setup.prior_order;
            if order.is_empty() {
                return 0;
            }
            let len = order.len() as isize;
            let idx = if rel >= 0 {
                (rel as isize).min(len - 1)
            } else {
                (len + rel as isize).max(0)
            };
            order[idx as usize].min(n - 1)
        }
    }
}

fn eval_guard_cond(rule: &CompiledRule, st: &VmState, cond: GuardCond) -> bool {
    match cond {
        GuardCond::PriorOrderMinLen(min_len) => {
            rule.spec.setup.prior_order.len() >= (min_len as usize)
        }
        GuardCond::SamePartitionGroup { a, b } => {
            let sa = resolve_seat_ref(rule, st, a) as usize;
            let sb = resolve_seat_ref(rule, st, b) as usize;
            st.partition_group[sa] != 255 && st.partition_group[sa] == st.partition_group[sb]
        }
        GuardCond::PartitionCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            if (card_id as usize) >= MAX_TYPES {
                return false;
            }
            let s0 = resolve_seat_ref(rule, st, seat);
            let grp = st.partition_group[s0 as usize];
            let mut sum = 0u8;
            for s in 0..st.num_seats {
                if s == s0 || (grp != 255 && st.partition_group[s as usize] == grp) {
                    sum = sum.saturating_add(
                        st.zone_counts[zone_seat_private(s) as usize][card_id as usize],
                    );
                }
            }
            sum >= min_count
        }
        GuardCond::SeatCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            if (card_id as usize) >= MAX_TYPES {
                return false;
            }
            let s0 = resolve_seat_ref(rule, st, seat);
            st.zone_counts[zone_seat_private(s0) as usize][card_id as usize] >= min_count
        }
        GuardCond::RegAtLeast { reg, min_val } => {
            (reg as usize) < MAX_REGS && st.regs[reg as usize] >= min_val
        }
        GuardCond::SeatVarAtLeast { seat, reg, min_val } => {
            let s = resolve_seat_ref(rule, st, seat) as usize;
            (reg as usize) < MAX_SEAT_REGS && st.seat_regs[s][reg as usize] >= min_val
        }
        GuardCond::CmpVars { op, lhs, rhs } => {
            let a = crate::machine_isa::eval_var_operand(rule, st, lhs, None);
            let b = crate::machine_isa::eval_var_operand(rule, st, rhs, None);
            crate::machine_isa::eval_cmp_op(op, a, b)
        }
        GuardCond::BoxSiteOccupied { box_addr, site } => {
            let sv = crate::machine_isa::eval_var_operand(rule, st, site, None);
            crate::machine_isa::is_box_site_occupied(rule, st, box_addr, sv)
        }
    }
}

fn enter_block(rule: &CompiledRule, st: &mut VmState, mut target_pc: u8) {
    let mut hops = 0usize;
    loop {
        if target_pc == BLOCK_HALT || (target_pc as usize) >= rule.spec.blocks.len() || hops > 512 {
            st.pending_mode = PendingMode::Terminal;
            return;
        }
        st.block_pc = target_pc;
        let pc_usize = target_pc as usize;
        let (e_then, e_else) = rule.block_edges[pc_usize];

        match &rule.spec.blocks[pc_usize].kind {
            BlockKind::GuardJump {
                cond,
                set_pivot_on_true,
                ..
            } => {
                if eval_guard_cond(rule, st, *cond) {
                    if let Some(sr) = *set_pivot_on_true {
                        let p = resolve_seat_ref(rule, st, sr);
                        st.pivot_seat = p;
                        st.current_seat = p;
                    }
                    target_pc = e_then;
                } else {
                    target_pc = e_else;
                }
                hops += 1;
            }
            BlockKind::SequentialTransferCard {
                from_seat, to_seat, ..
            } => {
                let giver = resolve_seat_ref(rule, st, *from_seat);
                let receiver = resolve_seat_ref(rule, st, *to_seat);
                if giver == receiver {
                    target_pc = e_then;
                    hops += 1;
                    continue;
                }
                st.pending_mode = PendingMode::Sequential;
                st.current_seat = giver;
                return;
            }
            BlockKind::SimultaneousRotateCards { .. } => {
                st.pending_mode = PendingMode::SimultaneousBarrier;
                st.barrier_pending_mask = st.active_mask;
                st.rotate_picks = [[(0, 0); 4]; MAX_SEATS];
                st.current_seat = 0;
                return;
            }
            BlockKind::SequentialAuction { .. } => {
                st.pending_mode = PendingMode::Sequential;
                st.auction_high_level = 0;
                st.auction_winner = -1;
                st.auction_turns_taken = 0;
                st.auction_active_mask = st.active_mask;
                return;
            }
            BlockKind::SimultaneousOptions { .. } => {
                st.pending_mode = PendingMode::SimultaneousBarrier;
                st.barrier_pending_mask = st.active_mask;
                st.barrier_choices = [1; MAX_SEATS];
                st.barrier_expose = [false; MAX_SEATS];
                st.current_seat = 0;
                return;
            }
            BlockKind::SecretPartitionAssign { mode, .. } => {
                crate::machine_trick::exec_secret_partition_assign(rule, st, mode);
                target_pc = e_then;
                hops += 1;
            }
            BlockKind::Aux0Exchange { .. } => {
                crate::machine_trick::enter_aux0_exchange(st);
                return;
            }
            BlockKind::SubsetCompareLoop {
                locked_card_ids,
                reveal_partition_on_emit_ids,
                ..
            } => {
                let mut lmask = 0u128;
                for &id in locked_card_ids {
                    if (id as usize) < MAX_TYPES {
                        lmask |= 1u128 << id;
                    }
                }
                let mut rmask = 0u128;
                for &id in reveal_partition_on_emit_ids {
                    if (id as usize) < MAX_TYPES {
                        rmask |= 1u128 << id;
                    }
                }
                st.locked_mask = lmask;
                st.reveal_emit_mask = rmask;
                st.opposite_tried = false;
                st.pending_mode = PendingMode::Sequential;
                st.current_seat = st.pivot_seat;
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
                st.consecutive_passes = 0;
                return;
            }
            BlockKind::DrawInterruptLoop { .. } => {
                st.pending_mode = PendingMode::Sequential;
                st.current_seat = st.pivot_seat;
                st.interrupt_pending_mask = 0;
                st.drawn_this_turn = false;
                return;
            }
            BlockKind::TrickFollowLoop { .. } => {
                crate::machine_trick::enter_trick_follow(st);
                return;
            }
            BlockKind::TargetedRuleLoop {
                turn_draw_count,
                dying_rescue_tag,
                bounty_draw_on_group1_elim,
                wipe_pivot_on_group0_elim,
                unit_stake,
                ..
            } => {
                crate::machine_targeted::enter_targeted_loop(
                    rule,
                    st,
                    *turn_draw_count,
                    *dying_rescue_tag,
                    *bounty_draw_on_group1_elim,
                    *wipe_pivot_on_group0_elim,
                    *unit_stake,
                );
                return;
            }
            BlockKind::KeeperOp { op, .. } => {
                crate::machine_automaton::exec_keeper_op(rule, st, op);
                target_pc = e_then;
                hops += 1;
            }
            BlockKind::RandomOp { op, .. } => {
                crate::machine_automaton::exec_random_op(rule, st, op);
                target_pc = e_then;
                hops += 1;
            }
            BlockKind::PlayerSelect { mode, .. } => {
                crate::machine_automaton::enter_player_select(rule, st, *mode);
                return;
            }
            BlockKind::CallSub { restore_actor, .. } => {
                target_pc = crate::machine_isa::exec_call_sub(st, e_then, e_else, *restore_actor);
                hops += 1;
            }
            BlockKind::RetSub { .. } => {
                target_pc = crate::machine_isa::exec_ret_sub(st, e_then);
                hops += 1;
            }
            BlockKind::PlayerYield { schedule, .. } => {
                crate::machine_isa::enter_player_yield(rule, st, schedule);
                return;
            }
        }
    }
}

pub fn keeper_complete(rule: &CompiledRule, st: &mut VmState) {
    loop {
        if st.pending_mode == PendingMode::Terminal || st.step_count >= rule.spec.max_steps_guard {
            st.pending_mode = PendingMode::Terminal;
            return;
        }
        let pc = st.block_pc as usize;
        if pc >= rule.spec.blocks.len() {
            st.pending_mode = PendingMode::Terminal;
            return;
        }
        let next_pc = rule.block_edges[pc].0;

        match &rule.spec.blocks[pc].kind {
            BlockKind::PlayerSelect {
                mode: PlayerScheduleMode::SimultaneousAll,
                ..
            }
            | BlockKind::PlayerYield {
                schedule: YieldSchedule::SimultaneousAll,
                ..
            } => {
                if st.barrier_pending_mask == 0 {
                    enter_block(rule, st, next_pc);
                    continue;
                }
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
                return;
            }
            BlockKind::SimultaneousRotateCards { offset, .. } => {
                if st.barrier_pending_mask == 0 {
                    let n = st.num_seats;
                    let off = if *offset == 0 { 1 } else { (*offset) % n.max(2) }.max(1);
                    let picks = st.rotate_picks;
                    for s in 0..n {
                        let src = zone_seat_private(s);
                        for &(tid, cnt) in &picks[s as usize] {
                            if cnt > 0 {
                                move_cards_by_type(st, src, ZONE_STAGING, tid, cnt, 1u16 << s);
                            }
                        }
                    }
                    for s in 0..n {
                        let dst_seat = (s + off) % n;
                        let dst = zone_seat_private(dst_seat);
                        let shared_vis = (1u16 << s) | (1u16 << dst_seat);
                        for &(tid, cnt) in &picks[s as usize] {
                            if cnt > 0 {
                                move_cards_by_type(st, ZONE_STAGING, dst, tid, cnt, shared_vis);
                            }
                        }
                    }
                    enter_block(rule, st, next_pc);
                    continue;
                }
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
                return;
            }
            BlockKind::SimultaneousOptions { .. } => {
                if st.barrier_pending_mask == 0 {
                    let pub_all = st.public_mask_all();
                    for s in 0..(st.num_seats as usize) {
                        st.money.scale_seat(s as u8, st.barrier_choices[s] as i32);
                        if st.barrier_expose[s] {
                            expose_zone_to_mask(st, zone_seat_private(s as u8), pub_all);
                        }
                    }
                    enter_block(rule, st, next_pc);
                    continue;
                }
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
                return;
            }
            BlockKind::DrawInterruptLoop {
                source_empty_ready_stake,
                ..
            } => {
                if st.pending_mode == PendingMode::Sequential && !st.drawn_this_turn {
                    if st.source_cursor >= st.source_end {
                        if *source_empty_ready_stake > 0 {
                            let mut ready_mask = 0u16;
                            let mut unready_mask = 0u16;
                            for s in 0..st.num_seats {
                                if (st.finished_mask & (1u16 << s)) != 0 {
                                    continue;
                                }
                                let hz = zone_seat_private(s) as usize;
                                if is_ready_for_partition(rule, &st.zone_counts[hz], st.wild_mask) {
                                    ready_mask |= 1u16 << s;
                                } else {
                                    unready_mask |= 1u16 << s;
                                }
                            }
                            if ready_mask != 0 && unready_mask != 0 {
                                let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                                for u in 0..(st.num_seats as usize) {
                                    if (unready_mask & (1u16 << u)) != 0 {
                                        for r in 0..(st.num_seats as usize) {
                                            if (ready_mask & (1u16 << r)) != 0 {
                                                mat[u][r] = *source_empty_ready_stake;
                                            }
                                        }
                                    }
                                }
                                st.money.transfer_matrix(&rule.spec.money, &mat);
                            }
                        }
                        st.pending_mode = PendingMode::Terminal;
                        if st.finish_count == 0 {
                            st.winning_group = -1;
                        }
                        return;
                    }
                    let draw_idx = st.source_cursor as usize;
                    st.source_cursor += 1;
                    let seat = st.current_seat;
                    move_inst_direct(st, draw_idx, zone_seat_private(seat), 1u16 << seat);
                    st.drawn_this_turn = true;
                }
                return;
            }
            _ => return,
        }
    }
}

pub fn legal_actions(rule: &CompiledRule, st: &VmState, out: &mut Vec<VmAction>) {
    out.clear();
    if st.is_terminal() {
        return;
    }
    let pc = st.block_pc as usize;
    match &rule.spec.blocks[pc].kind {
        BlockKind::GuardJump { .. } => {}
        BlockKind::SequentialTransferCard { filter, .. } => {
            let actor = st.current_seat;
            let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
            match *filter {
                CardSelectFilter::HighestEffRankNonWild => {
                    let mut max_ep = i16::MIN;
                    for tid in 0..rule.num_types {
                        if hcounts[tid] > 0 && (st.wild_mask & (1u128 << tid)) == 0 {
                            max_ep = max_ep.max(st.eff_rank[tid]);
                        }
                    }
                    for tid in 0..rule.num_types {
                        if hcounts[tid] > 0 && (st.wild_mask & (1u128 << tid)) == 0 && st.eff_rank[tid] == max_ep {
                            let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                            a.declared_key = max_ep;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        }
                    }
                    if out.is_empty() {
                        for tid in 0..rule.num_types {
                            if hcounts[tid] > 0 {
                                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                                a.push_card(tid as u8, 1);
                                out.push(a);
                                break;
                            }
                        }
                    }
                }
                CardSelectFilter::BaseRankAtMost(max_br) => {
                    let mut min_br = i16::MAX;
                    for tid in 0..rule.num_types {
                        if hcounts[tid] > 0 {
                            let br = rule.spec.cards[tid].rank;
                            min_br = min_br.min(br);
                            if br <= max_br {
                                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                                a.declared_key = br;
                                a.push_card(tid as u8, 1);
                                out.push(a);
                            }
                        }
                    }
                    if out.is_empty() {
                        for tid in 0..rule.num_types {
                            if hcounts[tid] > 0 && rule.spec.cards[tid].rank == min_br {
                                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                                a.declared_key = min_br;
                                a.push_card(tid as u8, 1);
                                out.push(a);
                            }
                        }
                    }
                }
                CardSelectFilter::AnyCount { count, same_group } => {
                    emit_k_card_selections(rule, actor, hcounts, count.clamp(1, 4), same_group, out);
                }
            }
        }
        BlockKind::SimultaneousRotateCards { count, same_group, .. } => {
            let actor = st.barrier_pending_mask.trailing_zeros() as u8;
            let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
            emit_k_card_selections(rule, actor, hcounts, (*count).clamp(1, 4), *same_group, out);
        }
        BlockKind::SequentialAuction { max_level, expose_private_scale, instant_max_if_card_count, .. } => {
            let actor = st.current_seat;
            let mut must_max = false;
            if let Some((cid, req_c)) = *instant_max_if_card_count {
                if (cid as usize) < MAX_TYPES
                    && st.zone_counts[zone_seat_private(actor) as usize][cid as usize] >= req_c
                    && st.auction_high_level < *max_level
                {
                    must_max = true;
                }
            }
            if !must_max {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let start_lvl = if must_max { *max_level } else { st.auction_high_level + 1 };
            for lvl in start_lvl..=*max_level {
                let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                a.param = lvl as i16;
                a.macro_bucket = lvl;
                out.push(a);
            }
            if let Some(exp_scale) = *expose_private_scale {
                if st.auction_high_level < *max_level {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = (*max_level) as i16;
                    a.declared_tier = 1;
                    a.declared_key = exp_scale as i16;
                    a.macro_bucket = *max_level;
                    out.push(a);
                }
            }
        }
        BlockKind::SimultaneousOptions { options, .. } => {
            let actor = st.barrier_pending_mask.trailing_zeros() as u8;
            for opt in options {
                if st.money.require(actor, opt.min_money) {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = opt.scale_factor.max(1) as i16;
                    a.declared_tier = if opt.expose_private_zone { 1 } else { 0 };
                    a.macro_bucket = (opt.scale_factor.max(1) as u8).min(31);
                    out.push(a);
                }
            }
            if out.is_empty() {
                let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                a.param = 1;
                a.macro_bucket = 1;
                out.push(a);
            }
        }
        BlockKind::SubsetCompareLoop { allow_pass, .. } => {
            let actor = st.current_seat;
            let hz = zone_seat_private(actor) as usize;
            generate_subset_actions(
                rule, actor, &st.zone_counts[hz], st.zone_totals[hz], &st.eff_rank,
                st.wild_mask, Some(&st.mem_slots[MEM_ACTIVE_SUBSET]), *allow_pass, out,
            );
            if st.locked_mask != 0 && (st.zone_presence[hz] & !st.locked_mask) != 0 {
                out.retain(|a| {
                    a.op == ActionOp::Pass
                        || (0..(a.num_pairs as usize))
                            .all(|i| (st.locked_mask & (1u128 << a.pairs[i].0)) == 0)
                });
            }
            if out.is_empty() && st.mem_slots[MEM_ACTIVE_SUBSET].occupied {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        BlockKind::DrawInterruptLoop { chain_groups_mask, chain_next_seat_only, allow_triplet_claim, allow_quad_claim, .. } => {
            if st.pending_mode == PendingMode::Sequential {
                let actor = st.current_seat;
                let hz = zone_seat_private(actor) as usize;
                let hcounts = &st.zone_counts[hz];
                if matches_any_partition(rule, hcounts, None, st.wild_mask) {
                    let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                    a.param = 0;
                    a.macro_bucket = 31;
                    out.push(a);
                }
                if *allow_quad_claim && st.source_cursor < st.source_end {
                    let mut pm = st.zone_presence[hz];
                    while pm != 0 {
                        let tid = pm.trailing_zeros() as usize;
                        if hcounts[tid] == 4 {
                            let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                            a.param = 0;
                            a.macro_bucket = 30;
                            a.push_card(tid as u8, 4);
                            out.push(a);
                        }
                        pm &= pm - 1;
                    }
                }
                let mut pm = st.zone_presence[hz];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as u8;
                    let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                    a.macro_bucket = 1;
                    a.declared_key = rule.spec.cards[tid as usize].rank;
                    a.push_card(tid, 1);
                    out.push(a);
                    pm &= pm - 1;
                }
            } else if st.pending_mode == PendingMode::PriorityInterrupt {
                let actor = st.interrupt_pending_mask.trailing_zeros() as u8;
                let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
                let card = st.interrupt_card_type;
                out.push(VmAction::empty(ActionOp::Pass, actor));
                if matches_any_partition(rule, hcounts, Some(card), st.wild_mask) {
                    let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                    a.param = 1;
                    a.macro_bucket = 31;
                    a.push_card(card, 1);
                    out.push(a);
                }
                if *allow_quad_claim && hcounts[card as usize] >= 3 && st.source_cursor < st.source_end {
                    let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                    a.param = 3;
                    a.macro_bucket = 29;
                    a.push_card(card, 3);
                    out.push(a);
                }
                if *allow_triplet_claim && hcounts[card as usize] >= 2 {
                    let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                    a.param = 2;
                    a.macro_bucket = 28;
                    a.push_card(card, 2);
                    out.push(a);
                }
                let is_next = actor == next_unfinished_seat(st, st.interrupt_source_seat);
                if (!*chain_next_seat_only || is_next) && *chain_groups_mask != 0 {
                    let cdef = &rule.spec.cards[card as usize];
                    if cdef.group >= 0 && (cdef.group as u16) < 16 && (*chain_groups_mask & (1u16 << cdef.group)) != 0 {
                        let sc = cdef.coords[0];
                        if let Ok(g_idx) = rule.distinct_groups.binary_search(&cdef.group) {
                            let gmap = &rule.group_coord_mask[g_idx];
                            for (d1, d2) in [(-2i8, -1i8), (-1, 1), (1, 2)] {
                                let (c1, c2) = (sc + d1, sc + d2);
                                if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                                    let (m1, m2) = (gmap[c1 as usize], gmap[c2 as usize]);
                                    if m1 != 0 && m2 != 0 {
                                        let (t1, t2) = (m1.trailing_zeros() as usize, m2.trailing_zeros() as usize);
                                        if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                            let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                                            a.param = 1;
                                            a.macro_bucket = 27;
                                            a.push_card(t1 as u8, 1);
                                            a.push_card(t2 as u8, 1);
                                            out.push(a);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        BlockKind::SecretPartitionAssign { .. } => {}
        BlockKind::Aux0Exchange { .. } => {
            crate::machine_trick::legal_actions_aux0_exchange(rule, st, out);
        }
        BlockKind::TrickFollowLoop { trump_group, .. } => {
            crate::machine_trick::legal_actions_trick_follow(rule, st, *trump_group, out);
        }
        BlockKind::TargetedRuleLoop { .. } => {
            crate::machine_targeted::legal_actions_targeted_loop(rule, st, out);
        }
        BlockKind::KeeperOp { .. }
        | BlockKind::RandomOp { .. }
        | BlockKind::CallSub { .. }
        | BlockKind::RetSub { .. } => {}
        BlockKind::PlayerSelect {
            mode,
            from_box,
            selector,
            ..
        } => {
            crate::machine_automaton::legal_actions_player_select(
                rule, st, *mode, *from_box, selector, out,
            );
        }
        BlockKind::PlayerYield {
            schedule, domain, ..
        } => {
            crate::machine_isa::legal_actions_player_yield(rule, st, schedule, domain, out);
        }
    }
}

fn emit_k_card_selections(rule: &CompiledRule, actor: u8, hcounts: &[u8; MAX_TYPES], k: u8, same_group: bool, out: &mut Vec<VmAction>) {
    if same_group {
        for &g_val in &rule.distinct_groups {
            let grp_sum: u8 = (0..rule.num_types)
                .filter(|&t| rule.spec.cards[t].group == g_val)
                .fold(0u8, |acc, t| acc.saturating_add(hcounts[t]));
            if grp_sum >= k {
                let mut a_low = VmAction::empty(ActionOp::TransferCards, actor);
                let mut need = k;
                for tid in 0..rule.num_types {
                    if need == 0 { break; }
                    if rule.spec.cards[tid].group == g_val && hcounts[tid] > 0 {
                        let take = hcounts[tid].min(need);
                        a_low.push_card(tid as u8, take);
                        need -= take;
                    }
                }
                if a_low.total_cards == k { out.push(a_low); }
            }
        }
    }
    if out.is_empty() {
        let mut a = VmAction::empty(ActionOp::TransferCards, actor);
        let mut need = k;
        for tid in 0..rule.num_types {
            if need == 0 { break; }
            if hcounts[tid] > 0 {
                let take = hcounts[tid].min(need);
                a.push_card(tid as u8, take);
                need -= take;
            }
        }
        if a.total_cards > 0 { out.push(a); }
    }
}

pub fn step(rule: &CompiledRule, st: &mut VmState, action: VmAction) -> Option<FosgEvent> {
    if st.is_terminal() { return None; }
    st.step_count += 1;
    let pc = st.block_pc as usize;
    let next_pc = rule.block_edges[pc].0;
    let pub_all = st.public_mask_all();
    let mut ev_summary = String::new();
    let mut ev_cards = Vec::new();

    match &rule.spec.blocks[pc].kind {
        BlockKind::GuardJump { .. } => {}
        BlockKind::SequentialTransferCard { from_seat, to_seat, visibility, set_pivot_to, .. } => {
            let src_seat = resolve_seat_ref(rule, st, *from_seat);
            let dst_seat = resolve_seat_ref(rule, st, *to_seat);
            let vis_mask = match *visibility {
                VisibilityMode::PublicAll => pub_all,
                VisibilityMode::SharedPair => (1u16 << src_seat) | (1u16 << dst_seat),
                VisibilityMode::TargetOnly => 1u16 << dst_seat,
            };
            for i in 0..(action.num_pairs as usize) {
                let (tid, cnt) = action.pairs[i];
                move_cards_by_type(st, zone_seat_private(src_seat), zone_seat_private(dst_seat), tid, cnt, vis_mask);
                ev_cards.push((tid, cnt));
            }
            if let Some(sr) = *set_pivot_to {
                let p = resolve_seat_ref(rule, st, sr);
                st.pivot_seat = p;
                st.current_seat = p;
            }
            ev_summary = format!("Zone transfer Seat {} -> Seat {}", src_seat, dst_seat);
            enter_block(rule, st, next_pc);
        }
        BlockKind::SimultaneousRotateCards { .. } => {
            let actor = action.actor;
            let mut slot_arr = [(0u8, 0u8); 4];
            for (i, slot) in slot_arr.iter_mut().enumerate().take((action.num_pairs as usize).min(4)) {
                *slot = action.pairs[i];
            }
            st.rotate_picks[actor as usize] = slot_arr;
            st.barrier_pending_mask &= !(1u16 << actor);
            ev_summary = format!("Seat {} committed {} cards", actor, action.total_cards);
        }
        BlockKind::SequentialAuction { max_level, overbid_scale, overbid_inc_reg, expose_aux0_public, redeal_on_all_pass_max, expose_private_scale, .. } => {
            let actor = st.current_seat;
            if action.op == ActionOp::SelectOption {
                let lvl = action.param as u8;
                if st.auction_high_level > 0 && *overbid_scale > 1 {
                    st.money.scale_global(&rule.spec.money, *overbid_scale);
                    if let Some((hreg, hmax)) = *overbid_inc_reg {
                        st.regs[hreg as usize] = (st.regs[hreg as usize] + 1).min(hmax);
                    }
                } else {
                    let base_lvl = (lvl as i32).max(1);
                    if base_lvl > st.money.global_mult {
                        st.money.global_mult = base_lvl.min(rule.spec.money.mult_cap.max(1));
                    }
                }
                if action.declared_tier > 0 {
                    let sh_m = expose_private_scale.unwrap_or(2);
                    expose_zone_to_mask(st, zone_seat_private(actor), pub_all);
                    st.money.scale_global(&rule.spec.money, sh_m);
                    ev_summary = format!("Seat {} exposed private zone & level {} (x{})", actor, lvl, sh_m);
                } else {
                    ev_summary = format!("Seat {} selected level {}", actor, lvl);
                }
                st.auction_high_level = lvl;
                st.auction_winner = actor as i8;
            } else {
                st.auction_active_mask &= !(1u16 << actor);
                ev_summary = format!("Seat {} passed auction", actor);
            }
            st.auction_turns_taken += 1;

            if st.auction_high_level >= *max_level || st.auction_turns_taken >= st.num_seats || st.auction_active_mask == 0 {
                if st.auction_winner < 0 && st.redeal_count < *redeal_on_all_pass_max {
                    st.redeal_count += 1;
                    let mut rng = FastRng::from_seed((st.step_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (st.redeal_count as u64 * 0xBF58_476D));
                    deal_and_reset_zones(rule, st, &mut rng);
                    enter_block(rule, st, pc as u8);
                    ev_summary = format!("All passed -> Redeal #{}", st.redeal_count);
                } else {
                    let winner = if st.auction_winner >= 0 { st.auction_winner as u8 } else { st.pivot_seat };
                    st.pivot_seat = winner;
                    if rule.spec.partition_mode == PartitionMode::DynamicPivotVsRest {
                        for s in 0..(st.num_seats as usize) {
                            st.partition_group[s] = if s as u8 == winner { 0 } else { 1 };
                            st.partition_known_mask[s] = pub_all;
                        }
                    }
                    let vis = if *expose_aux0_public { pub_all } else { 1u16 << winner };
                    let dst = zone_seat_private(winner);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == ZONE_AUX0 {
                            ev_cards.push((st.instances[idx].type_id, 1));
                            move_inst_direct(st, idx, dst, vis);
                        }
                    }
                    enter_block(rule, st, next_pc);
                }
            } else {
                st.current_seat = next_active_seat(st, actor);
            }
        }
        BlockKind::SimultaneousOptions { .. } => {
            let actor = action.actor;
            st.barrier_choices[actor as usize] = action.param.max(1);
            st.barrier_expose[actor as usize] = action.declared_tier > 0;
            st.barrier_pending_mask &= !(1u16 << actor);
            ev_summary = format!("Seat {} committed scale x{}", actor, action.param.max(1));
        }
        BlockKind::SubsetCompareLoop {
            allow_pass,
            scale_min_tier,
            collect_staging_score,
            scale_triggers,
            opposite_priority_offset,
            termination,
            transfer,
            ..
        } => {
            let actor = st.current_seat;
            if action.op == ActionOp::Pass {
                if !*allow_pass && st.mem_slots[MEM_ACTIVE_SUBSET].occupied && st.mem_slots[MEM_ACTIVE_SUBSET].card_count == 1 && st.mem_slots[MEM_ACTIVE_SUBSET].tier == 0 {
                    let target_key = st.mem_slots[MEM_ACTIVE_SUBSET].primary_key;
                    let mut elim_mask = 0u128;
                    for tid in 0..rule.num_types {
                        if st.eff_rank[tid] > target_key { elim_mask |= 1u128 << tid; }
                    }
                    let hz = zone_seat_private(actor);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == hz { st.instances[idx].public_feasible &= !elim_mask; }
                    }
                }
                st.consecutive_passes += 1;
                ev_summary = format!("Seat {} PASS", actor);
                let active_not_finished = count_unfinished_seats(st);
                let owner = st.mem_slots[MEM_ACTIVE_SUBSET].owner_seat;
                let needed_passes = if (st.finished_mask & (1u16 << owner)) != 0 { active_not_finished } else { active_not_finished.saturating_sub(1) };

                if st.consecutive_passes >= needed_passes {
                    if *collect_staging_score && st.staging_score_acc != 0 {
                        st.captured_scores[owner as usize] += st.staging_score_acc;
                        st.staging_score_acc = 0;
                    }
                    st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
                    st.consecutive_passes = 0;
                    st.opposite_tried = false;
                    st.current_seat = if (st.finished_mask & (1u16 << owner)) != 0 { find_partner_or_next_unfinished(st, owner) } else { owner };
                } else if st.opposite_tried && st.consecutive_passes == 1 {
                    let mut nxt = next_unfinished_seat(st, owner);
                    if nxt == actor {
                        nxt = next_unfinished_seat(st, actor);
                    }
                    st.current_seat = nxt;
                } else {
                    let mut nxt = next_unfinished_seat(st, actor);
                    if st.opposite_tried {
                        if let Some(off) = *opposite_priority_offset {
                            let opp = (owner + off) % st.num_seats;
                            if nxt == opp {
                                nxt = next_unfinished_seat(st, opp);
                            }
                        }
                    }
                    st.current_seat = nxt;
                }
            } else {
                let src = zone_seat_private(actor);
                let mut lead_group = -1i16;
                for i in 0..(action.num_pairs as usize) {
                    let (tid, cnt) = action.pairs[i];
                    if i == 0 { lead_group = rule.spec.cards[tid as usize].group; }
                    if (st.reveal_emit_mask & (1u128 << tid)) != 0 {
                        st.partition_known_mask[actor as usize] = pub_all;
                    }
                    if *collect_staging_score {
                        st.staging_score_acc += (rule.spec.cards[tid as usize].score as i32) * (cnt as i32);
                    }
                    move_cards_by_type(st, src, ZONE_PUBLIC, tid, cnt, pub_all);
                    ev_cards.push((tid, cnt));
                }
                st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
                if let Some(min_t) = *scale_min_tier {
                    if action.declared_tier >= min_t { st.money.scale_global(&rule.spec.money, 2); }
                }
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
                    occupied: true, owner_seat: actor, tier: action.declared_tier, primary_key: action.declared_key,
                    shape_sig: action.declared_shape, lead_group, card_count: action.total_cards, single_type_id: action.pairs[0].0,
                };
                st.consecutive_passes = 0;
                st.opposite_tried = false;
                ev_summary = format!("Seat {} EMIT (tier={}, key={}, cards={})", actor, action.declared_tier, action.declared_key, action.total_cards);

                let route_next = |st_ref: &mut VmState, act_seat: u8| -> u8 {
                    if let Some(off) = *opposite_priority_offset {
                        let opp = (act_seat + off) % st_ref.num_seats;
                        if opp != act_seat && (st_ref.finished_mask & (1u16 << opp)) == 0 {
                            st_ref.opposite_tried = true;
                            return opp;
                        }
                    }
                    next_unfinished_seat(st_ref, act_seat)
                };

                let rem_cards = st.zone_totals[src as usize];
                let thresh = match *termination {
                    LoopTerminationSpec::FirstReachesThreshold { non_pivot_threshold_reg: Some(hreg) } if actor != st.pivot_seat => st.regs[hreg as usize].max(0) as u16,
                    _ => 0u16,
                };
                if rem_cards <= thresh {
                    st.finished_mask |= 1u16 << actor;
                    st.finish_order[st.finish_count as usize] = actor;
                    st.finish_count += 1;
                    let should_end = match *termination {
                        LoopTerminationSpec::FirstReachesThreshold { .. } => true,
                        LoopTerminationSpec::PartitionGroupAllFinished => {
                            let my_grp = st.partition_group[actor as usize];
                            let all_done = (0..(st.num_seats as usize)).all(|s| st.partition_group[s] != my_grp || (st.finished_mask & (1u16 << s)) != 0);
                            all_done || (st.finish_count + 1 >= st.num_seats)
                        }
                    };
                    if should_end {
                        if *collect_staging_score && st.staging_score_acc != 0 {
                            st.captured_scores[actor as usize] += st.staging_score_acc;
                            st.staging_score_acc = 0;
                        }
                        settle_subset_loop_money(rule, st, scale_triggers, *transfer);
                        st.pending_mode = PendingMode::Terminal;
                    } else {
                        st.current_seat = route_next(st, actor);
                    }
                } else {
                    st.current_seat = route_next(st, actor);
                }
            }
        }
        BlockKind::DrawInterruptLoop { self_partition_stake, claim_partition_stake, quad_instant_stake, max_completions, .. } => {
            if st.pending_mode == PendingMode::Sequential {
                let actor = st.current_seat;
                match action.op {
                    ActionOp::DeclarePartition => {
                        if st.finish_count == 0 { st.winning_group = st.partition_group[actor as usize] as i8; }
                        let pts = *self_partition_stake * (st.money.global_mult as i64);
                        let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                        for s in 0..(st.num_seats as usize) {
                            if s as u8 != actor && (st.finished_mask & (1u16 << s)) == 0 { mat[s][actor as usize] = pts; }
                        }
                        st.money.transfer_matrix(&rule.spec.money, &mat);
                        st.money.award_pot(1u16 << actor);
                        st.finished_mask |= 1u16 << actor;
                        st.finish_order[st.finish_count as usize] = actor;
                        st.finish_count += 1;
                        if st.finish_count >= (*max_completions).max(1) || count_unfinished_seats(st) <= 1 {
                            st.pending_mode = PendingMode::Terminal;
                        } else {
                            st.current_seat = next_unfinished_seat(st, actor);
                            st.drawn_this_turn = false;
                        }
                        ev_summary = format!("Seat {} completed self-partition", actor);
                    }
                    ActionOp::ExposeTuple => {
                        let tid = action.pairs[0].0;
                        move_cards_by_type(st, zone_seat_private(actor), zone_seat_public(actor), tid, 4, pub_all);
                        ev_cards.push((tid, 4));
                        if *quad_instant_stake > 0 {
                            let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                            for s in 0..(st.num_seats as usize) {
                                if s as u8 != actor && (st.finished_mask & (1u16 << s)) == 0 { mat[s][actor as usize] = *quad_instant_stake; }
                            }
                            st.money.transfer_matrix(&rule.spec.money, &mat);
                        }
                        st.drawn_this_turn = false;
                        ev_summary = format!("Seat {} exposed 4-tuple", actor);
                    }
                    ActionOp::TransferCards => {
                        let tid = action.pairs[0].0;
                        move_cards_by_type(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                        ev_cards.push((tid, 1));
                        st.mem_slots[MEM_LAST_SINGLE] = MemPlaySlot {
                            occupied: true, owner_seat: actor, tier: 0, primary_key: rule.spec.cards[tid as usize].rank,
                            shape_sig: 1, lead_group: rule.spec.cards[tid as usize].group, card_count: 1, single_type_id: tid,
                        };
                        ev_summary = format!("Seat {} moved card {} to Public", actor, tid);
                        st.interrupt_source_seat = actor;
                        st.interrupt_card_type = tid;
                        st.interrupt_best_prio = 0;
                        let mut cand_mask = 0u16;
                        let mut scratch = Vec::with_capacity(8);
                        for s in 0..st.num_seats {
                            if s == actor || (st.finished_mask & (1u16 << s)) != 0 { continue; }
                            let mut probe = *st;
                            probe.pending_mode = PendingMode::PriorityInterrupt;
                            probe.interrupt_pending_mask = 1u16 << s;
                            legal_actions(rule, &probe, &mut scratch);
                            if scratch.len() > 1 { cand_mask |= 1u16 << s; }
                        }
                        if cand_mask != 0 {
                            st.pending_mode = PendingMode::PriorityInterrupt;
                            st.interrupt_pending_mask = cand_mask;
                            st.current_seat = cand_mask.trailing_zeros() as u8;
                        } else {
                            st.current_seat = next_unfinished_seat(st, actor);
                            st.drawn_this_turn = false;
                        }
                    }
                    _ => {}
                }
            } else if st.pending_mode == PendingMode::PriorityInterrupt {
                let responder = action.actor;
                st.interrupt_pending_mask &= !(1u16 << responder);
                let prio = match (action.op, action.param) {
                    (ActionOp::DeclarePartition, _) => 3u8,
                    (ActionOp::ExposeTuple, 3) | (ActionOp::ExposeTuple, 2) => 2u8,
                    (ActionOp::ExposeTuple, 1) => 1u8,
                    _ => 0u8,
                };
                if prio == 0 {
                    ev_summary = format!("Seat {} passed interrupt", responder);
                } else {
                    ev_summary = format!("Seat {} submitted interrupt prio {}", responder, prio);
                    if prio > st.interrupt_best_prio {
                        st.interrupt_best_prio = prio;
                        st.interrupt_best_action = action;
                    }
                }
                if st.interrupt_pending_mask != 0 {
                    st.current_seat = st.interrupt_pending_mask.trailing_zeros() as u8;
                } else if st.interrupt_best_prio == 0 {
                    st.pending_mode = PendingMode::Sequential;
                    st.current_seat = next_unfinished_seat(st, st.interrupt_source_seat);
                    st.drawn_this_turn = false;
                } else {
                    let win_act = st.interrupt_best_action;
                    let winner = win_act.actor;
                    let claimed_card = st.interrupt_card_type;
                    let emitter = st.interrupt_source_seat;
                    match (win_act.op, win_act.param) {
                        (ActionOp::DeclarePartition, _) => {
                            move_cards_by_type(st, ZONE_PUBLIC, zone_seat_public(winner), claimed_card, 1, pub_all);
                            if st.finish_count == 0 { st.winning_group = st.partition_group[winner as usize] as i8; }
                            let pts = *claim_partition_stake * (st.money.global_mult as i64);
                            st.money.transfer_single(&rule.spec.money, emitter, winner, pts);
                            st.money.award_pot(1u16 << winner);
                            st.finished_mask |= 1u16 << winner;
                            st.finish_order[st.finish_count as usize] = winner;
                            st.finish_count += 1;
                            if st.finish_count >= (*max_completions).max(1) || count_unfinished_seats(st) <= 1 {
                                st.pending_mode = PendingMode::Terminal;
                            } else {
                                st.pending_mode = PendingMode::Sequential;
                                st.current_seat = next_unfinished_seat(st, winner);
                                st.drawn_this_turn = false;
                            }
                            ev_summary = format!("Seat {} completed claimed-partition off Seat {}", winner, emitter);
                        }
                        (ActionOp::ExposeTuple, 3) => {
                            move_cards_by_type(st, ZONE_PUBLIC, zone_seat_public(winner), claimed_card, 1, pub_all);
                            move_cards_by_type(st, zone_seat_private(winner), zone_seat_public(winner), claimed_card, 3, pub_all);
                            if *quad_instant_stake > 0 {
                                st.money.transfer_single(&rule.spec.money, emitter, winner, *quad_instant_stake);
                            }
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.drawn_this_turn = false;
                            ev_summary = format!("Seat {} claimed 4-tuple", winner);
                        }
                        (ActionOp::ExposeTuple, 2) => {
                            move_cards_by_type(st, ZONE_PUBLIC, zone_seat_public(winner), claimed_card, 1, pub_all);
                            move_cards_by_type(st, zone_seat_private(winner), zone_seat_public(winner), claimed_card, 2, pub_all);
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.drawn_this_turn = true;
                            ev_summary = format!("Seat {} claimed 3-tuple", winner);
                        }
                        (ActionOp::ExposeTuple, 1) => {
                            move_cards_by_type(st, ZONE_PUBLIC, zone_seat_public(winner), claimed_card, 1, pub_all);
                            for i in 0..(win_act.num_pairs as usize) {
                                let (tid, cnt) = win_act.pairs[i];
                                move_cards_by_type(st, zone_seat_private(winner), zone_seat_public(winner), tid, cnt, pub_all);
                            }
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.drawn_this_turn = true;
                            ev_summary = format!("Seat {} claimed 3-chain", winner);
                        }
                        _ => {}
                    }
                }
            }
        }
        BlockKind::SecretPartitionAssign { .. } => {}
        BlockKind::Aux0Exchange { deposit_count, set_group_reg_from_last, .. } => {
            ev_summary = crate::machine_trick::step_aux0_exchange(
                rule, st, action, *deposit_count, *set_group_reg_from_last, next_pc, &mut ev_cards,
            );
        }
        BlockKind::TrickFollowLoop {
            trump_group, aux0_mult_single, aux0_mult_pair, non_pivot_target_score, score_step, unit_stake,
        } => {
            ev_summary = crate::machine_trick::step_trick_follow(
                rule, st, action, *trump_group, *aux0_mult_single, *aux0_mult_pair,
                *non_pivot_target_score, *score_step, *unit_stake, &mut ev_cards,
            );
        }
        BlockKind::TargetedRuleLoop {
            turn_draw_count, dying_rescue_tag, bounty_draw_on_group1_elim, wipe_pivot_on_group0_elim, unit_stake, ..
        } => {
            ev_summary = crate::machine_targeted::step_targeted_loop(
                rule, st, action, *turn_draw_count, *dying_rescue_tag,
                *bounty_draw_on_group1_elim, *wipe_pivot_on_group0_elim, *unit_stake, &mut ev_cards,
            );
        }
        BlockKind::KeeperOp { .. }
        | BlockKind::RandomOp { .. }
        | BlockKind::CallSub { .. }
        | BlockKind::RetSub { .. } => {}
        BlockKind::PlayerSelect {
            mode,
            from_box,
            to_box,
            vis,
            set_group_reg_from_last,
            set_pivot_to,
            record_to_seat_mask_var,
            ..
        } => {
            ev_summary = crate::machine_automaton::step_player_select(
                rule,
                st,
                action,
                *mode,
                *from_box,
                *to_box,
                *vis,
                *set_group_reg_from_last,
                *set_pivot_to,
                *record_to_seat_mask_var,
                next_pc,
                &mut ev_cards,
            );
        }
        BlockKind::PlayerYield {
            schedule, domain, ..
        } => {
            let alt_pc = rule.block_edges[pc].1;
            ev_summary = crate::machine_isa::step_player_yield(
                rule,
                st,
                action,
                schedule,
                domain,
                next_pc,
                alt_pc,
                &mut ev_cards,
            );
        }
    }

    keeper_complete(rule, st);
    Some(FosgEvent { step: st.step_count, actor: action.actor, summary_pub: ev_summary, known_mask: pub_all, moved_cards: ev_cards })
}

fn settle_subset_loop_money(rule: &CompiledRule, st: &mut VmState, scale_triggers: &[ScaleTriggerSpec], transfer: LoopTransferSpec) {
    let first_winner = st.finish_order[0];
    let win_grp = st.partition_group[first_winner as usize];
    st.winning_group = win_grp as i8;
    let pivot = st.pivot_seat as usize;
    let pivot_won = st.partition_group[pivot] == win_grp;

    for trig in scale_triggers {
        match *trig {
            ScaleTriggerSpec::PivotWonAndOthersZeroEmits { factor } => {
                if pivot_won {
                    let opp_emits: u32 = (0..(st.num_seats as usize)).filter(|&s| s != pivot).map(|s| st.emit_counts[s] as u32).sum();
                    if opp_emits == 0 { st.money.scale_global(&rule.spec.money, factor); }
                }
            }
            ScaleTriggerSpec::NonPivotWonAndPivotAtMostOneEmit { factor } => {
                if !pivot_won && st.emit_counts[pivot] <= 1 { st.money.scale_global(&rule.spec.money, factor); }
            }
        }
    }

    let mut raw_owed = [[0i64; MAX_SEATS]; MAX_SEATS];
    let mut winner_mask = 0u16;
    for s in 0..(st.num_seats as usize) {
        if st.partition_group[s] == win_grp { winner_mask |= 1u16 << s; }
    }

    match transfer {
        LoopTransferSpec::PivotAsymmetricZeroSum { unit_stake } => {
            for s in 0..(st.num_seats as usize) {
                if s == pivot { continue; }
                let edge_stake = unit_stake.saturating_mul(st.money.global_mult as i64).saturating_mul(st.money.seat_mult[pivot] as i64).saturating_mul(st.money.seat_mult[s] as i64);
                if pivot_won { raw_owed[s][pivot] = edge_stake; } else { raw_owed[pivot][s] = edge_stake; }
            }
        }
        LoopTransferSpec::PartitionFinishOrder { both_top_stake, first_third_stake, first_last_stake } => {
            let mut partner_rank = 3usize;
            for r in 1..(st.finish_count as usize) {
                if st.partition_group[st.finish_order[r] as usize] == win_grp { partner_rank = r; break; }
            }
            let pts = (match partner_rank { 1 => both_top_stake, 2 => first_third_stake, _ => first_last_stake }).saturating_mul(st.money.global_mult as i64);
            let mut winners = Vec::with_capacity(st.num_seats as usize);
            let mut losers = Vec::with_capacity(st.num_seats as usize);
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == win_grp { winners.push(s); } else { losers.push(s); }
            }
            if winners.len() == losers.len() {
                for (l, w) in losers.into_iter().zip(winners.into_iter()) { raw_owed[l][w] = pts; }
            } else if !winners.is_empty() {
                let each = (pts / (winners.len() as i64)).max(1);
                for l in losers { for &w in &winners { raw_owed[l][w] = each; } }
            }
        }
        LoopTransferSpec::CapturedScoreDiff { stake_per_point } => {
            let (mut win_pts, mut lose_pts) = (0i64, 0i64);
            let (mut winners, mut losers) = (Vec::new(), Vec::new());
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == win_grp { win_pts += st.captured_scores[s] as i64; winners.push(s); }
                else { lose_pts += st.captured_scores[s] as i64; losers.push(s); }
            }
            let stake = (win_pts - lose_pts).max(1).saturating_mul(stake_per_point).saturating_mul(st.money.global_mult as i64);
            if !winners.is_empty() {
                for (idx, l) in losers.into_iter().enumerate() { raw_owed[l][winners[idx % winners.len()]] = stake; }
            }
        }
    }
    st.money.transfer_matrix(&rule.spec.money, &raw_owed);
    st.money.award_pot(winner_mask);
}

#[inline(always)]
fn next_active_seat(st: &VmState, from: u8) -> u8 {
    let n = st.num_seats as i8;
    let mut cur = from as i8;
    for _ in 0..st.num_seats {
        cur = (cur + st.step_dir).rem_euclid(n);
        if (st.active_mask & (1u16 << cur)) != 0 { return cur as u8; }
    }
    from
}

#[inline(always)]
fn count_unfinished_seats(st: &VmState) -> u8 {
    (st.active_mask & !st.finished_mask).count_ones() as u8
}

#[inline(always)]
fn next_unfinished_seat(st: &VmState, from: u8) -> u8 {
    let n = st.num_seats as i8;
    let mut cur = from as i8;
    let avail = st.active_mask & !st.finished_mask;
    for _ in 0..st.num_seats {
        cur = (cur + st.step_dir).rem_euclid(n);
        if (avail & (1u16 << cur)) != 0 { return cur as u8; }
    }
    from
}

#[inline(always)]
fn find_partner_or_next_unfinished(st: &VmState, finished_seat: u8) -> u8 {
    let my_grp = st.partition_group[finished_seat as usize];
    let avail = st.active_mask & !st.finished_mask;
    for s in 0..st.num_seats {
        if st.partition_group[s as usize] == my_grp && (avail & (1u16 << s)) != 0 { return s; }
    }
    next_unfinished_seat(st, finished_seat)
}

#[inline]
pub fn rollout_to_end(rule: &CompiledRule, mut st: VmState, rng: &mut FastRng, scratch_actions: &mut Vec<VmAction>) -> (u32, VmState) {
    let mut steps = 0u32;
    while !st.is_terminal() {
        legal_actions(rule, &st, scratch_actions);
        if scratch_actions.is_empty() { st.pending_mode = PendingMode::Terminal; break; }
        let pick_idx = pick_heuristic_or_random_idx(scratch_actions, rng);
        let act = scratch_actions[pick_idx];
        let _ = step(rule, &mut st, act);
        steps += 1;
    }
    (steps, st)
}

#[inline(always)]
fn pick_heuristic_or_random_idx(actions: &[VmAction], rng: &mut FastRng) -> usize {
    for (idx, a) in actions.iter().enumerate() {
        if a.op == ActionOp::DeclarePartition && (rng.next_u64() & 15) != 0 {
            return idx;
        }
    }
    rng.next_bounded(actions.len())
}
