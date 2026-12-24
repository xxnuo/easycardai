//! Pure 7-Instruction RISC/VPU Execution Engine (`unigame-vm` v0.9):
//! Dispatches strictly over `GuardJump`, `KeeperOp`, `RandomOp`, `PlayerSelect`, `CallSub`, `RetSub`, and `PlayerYield`
//! with ZERO composite game-loop macro blocks and ZERO heap allocations on `step_fast` / `rollout_to_end`.

use crate::compiler::{CompiledRule, BLOCK_HALT};
use crate::ir::*;
use crate::money::MoneyLedger;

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
    if st.marker_type_id >= 0 && (st.marker_type_id as usize) < rule.num_types {
        if let MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next,
            min_rank,
            max_rank,
        } = rule.spec.setup.marker_wild
        {
            let p0 = rule.spec.cards[st.marker_type_id as usize]
                .rank
                .clamp(min_rank, max_rank);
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
        SeatRef::FromGlobalVar(r) => {
            let v = st.regs.get(r as usize).copied().unwrap_or(0);
            v.rem_euclid(n as i32) as u8
        }
    }
}

#[inline(always)]
pub fn deal_and_reset_zones_public(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) {
    deal_and_reset_zones(rule, st, rng);
}

#[inline(always)]
pub fn count_unfinished_seats_public(st: &VmState) -> u8 {
    (st.active_mask & !st.finished_mask).count_ones() as u8
}

#[inline(always)]
pub fn next_unfinished_seat_public(st: &VmState, from: u8) -> u8 {
    let n = st.num_seats as i8;
    let mut cur = from as i8;
    let avail = st.active_mask & !st.finished_mask;
    for _ in 0..st.num_seats {
        cur = (cur + st.step_dir).rem_euclid(n);
        if (avail & (1u16 << cur)) != 0 {
            return cur as u8;
        }
    }
    from
}

#[inline(always)]
pub fn find_partner_or_next_unfinished_public(st: &VmState, finished_seat: u8) -> u8 {
    let my_grp = st.partition_group[finished_seat as usize];
    let avail = st.active_mask & !st.finished_mask;
    for s in 0..st.num_seats {
        if st.partition_group[s as usize] == my_grp && (avail & (1u16 << s)) != 0 {
            return s;
        }
    }
    next_unfinished_seat_public(st, finished_seat)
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
        if st.pending_mode == PendingMode::Terminal
            || target_pc == BLOCK_HALT
            || (target_pc as usize) >= rule.spec.blocks.len()
            || hops > 4096
        {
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
            BlockKind::KeeperOp { op, .. } => {
                crate::machine_automaton::exec_keeper_op(rule, st, op);
                if st.pending_mode == PendingMode::Terminal {
                    return;
                }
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
            BlockKind::PlayerYield {
                schedule, domain, ..
            } => {
                crate::machine_isa::enter_player_yield(rule, st, schedule, domain);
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
        BlockKind::GuardJump { .. }
        | BlockKind::KeeperOp { .. }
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

#[inline]
pub fn step_fast(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    ev_cards: Option<&mut Vec<(u8, u8)>>,
) -> bool {
    if st.is_terminal() {
        return false;
    }
    st.step_count += 1;
    st.last_action_op = action.op;
    st.last_action_actor = action.actor;
    st.last_action_tier = action.declared_tier;
    st.last_action_param = action.param;

    let pc = st.block_pc as usize;
    let (next_pc, alt_pc) = rule.block_edges[pc];

    match &rule.spec.blocks[pc].kind {
        BlockKind::GuardJump { .. }
        | BlockKind::KeeperOp { .. }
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
            crate::machine_automaton::step_player_select(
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
                ev_cards,
            );
        }
        BlockKind::PlayerYield {
            schedule, domain, ..
        } => {
            crate::machine_isa::step_player_yield(
                rule, st, action, schedule, domain, next_pc, alt_pc, ev_cards,
            );
        }
    }

    keeper_complete(rule, st);
    true
}

pub fn step(rule: &CompiledRule, st: &mut VmState, action: VmAction) -> Option<FosgEvent> {
    let mut ev_cards = Vec::new();
    if !step_fast(rule, st, action, Some(&mut ev_cards)) {
        return None;
    }
    let pub_all = st.public_mask_all();
    let summary_pub = format!(
        "Seat {} {:?} (tier={}, param={}, cards={})",
        action.actor, action.op, action.declared_tier, action.param, action.total_cards
    );
    Some(FosgEvent {
        step: st.step_count,
        actor: action.actor,
        summary_pub,
        known_mask: pub_all,
        moved_cards: ev_cards,
    })
}

#[inline]
pub fn rollout_to_end(
    rule: &CompiledRule,
    mut st: VmState,
    rng: &mut FastRng,
    scratch_actions: &mut Vec<VmAction>,
) -> (u32, VmState) {
    let mut steps = 0u32;
    while !st.is_terminal() {
        legal_actions(rule, &st, scratch_actions);
        if scratch_actions.is_empty() {
            st.pending_mode = PendingMode::Terminal;
            break;
        }
        let pick_idx = pick_heuristic_or_random_idx(scratch_actions, rng);
        let act = scratch_actions[pick_idx];
        let _ = step_fast(rule, &mut st, act, None);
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
