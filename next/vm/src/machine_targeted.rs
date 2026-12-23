//! Pure Zero-Prior Extended Basic-Block Kernels (Part B):
//! `TargetedRuleLoop` — Declarative Table-Driven Multi-Card Interaction, Persistent Slots,
//! 3-Frame Bounded Response Stack & Source Flip-Check Automaton.

use crate::compiler::CompiledRule;
use crate::ir::{CardBehaviorKind, MAX_SEATS};
use crate::machine::{add_histogram, move_cards_by_type_public, move_inst_direct_public, sub_histogram};
use crate::machine_trick::state_rng;
use crate::simd_ops::FastRng;
use crate::state::{
    zone_seat_private, zone_seat_public, ActionOp, PendingMode, ResponseFrame, VmAction, VmState,
    MAX_SEAT_REGS, ZONE_PUBLIC, ZONE_SOURCE, ZONE_STAGING,
};

const RF_SINGLE_PROMPT: u8 = 1;
const RF_ALT_CONTEST: u8 = 2;
const RF_BROADCAST_PROMPT: u8 = 3;
const RF_DYING_RESCUE: u8 = 4;
const RF_COUNTER_WINDOW: u8 = 5;
const RF_DRAFT_PICK: u8 = 6;
const RF_DELEGATE_SLOT0: u8 = 7;
const RF_DISCARD_EXCESS: u8 = 8;

#[inline(always)]
fn is_alive(st: &VmState, seat: u8) -> bool {
    seat < st.num_seats && (st.eliminated_mask & (1u16 << seat)) == 0
}

fn next_alive_seat(st: &VmState, from: u8) -> u8 {
    for off in 1..=st.num_seats {
        let cand = (from + off) % st.num_seats;
        if is_alive(st, cand) {
            return cand;
        }
    }
    from
}

fn alive_distance(st: &VmState, from: u8, to: u8) -> i32 {
    if from == to {
        return 0;
    }
    let mut cw = 0i32;
    let mut cur = from;
    for _ in 0..st.num_seats {
        cur = (cur + 1) % st.num_seats;
        if is_alive(st, cur) {
            cw += 1;
            if cur == to {
                break;
            }
        }
    }
    let alive_cnt = ((st.active_mask & !st.eliminated_mask).count_ones() as i32).max(1);
    let base = cw.min(alive_cnt - cw).max(1);
    (base + st.seat_regs[from as usize][4] + st.seat_regs[to as usize][5]).max(1)
}

fn recycle_public_to_source(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) {
    let mut pub_indices = [0u16; 384];
    let mut cnt = 0usize;
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == ZONE_PUBLIC {
            pub_indices[cnt] = idx as u16;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return;
    }
    for i in (1..cnt).rev() {
        let j = rng.next_bounded(i + 1);
        pub_indices.swap(i, j);
    }
    for (ord, &inst_u16) in pub_indices[..cnt].iter().enumerate() {
        let idx = inst_u16 as usize;
        let tid = st.instances[idx].type_id;
        let bgrp = (st.instances[idx].back_group as usize).min(15);
        sub_histogram(st, ZONE_PUBLIC, tid, 1);
        add_histogram(st, ZONE_SOURCE, tid, 1);
        st.instances[idx].zone_id = ZONE_SOURCE;
        st.instances[idx].order_idx = (ord & 0xFF) as u8;
        st.instances[idx].known_mask = 0;
        st.instances[idx].public_feasible = rule.back_domain_masks[bgrp];
    }
}

fn draw_one_card_from_source(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) -> Option<usize> {
    if (st.source_cursor as usize) < (st.source_end as usize) {
        let idx = st.source_cursor as usize;
        st.source_cursor += 1;
        if st.instances[idx].zone_id == ZONE_SOURCE {
            return Some(idx);
        }
    }
    if st.zone_totals[ZONE_SOURCE as usize] == 0 {
        recycle_public_to_source(rule, st, rng);
    }
    let avail = st.zone_totals[ZONE_SOURCE as usize] as usize;
    if avail == 0 {
        return None;
    }
    let pick_nth = rng.next_bounded(avail);
    let mut seen = 0usize;
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == ZONE_SOURCE {
            if seen == pick_nth {
                return Some(idx);
            }
            seen += 1;
        }
    }
    None
}

fn draw_n_to_seat(rule: &CompiledRule, st: &mut VmState, seat: u8, count: u8, rng: &mut FastRng) {
    let dst = zone_seat_private(seat);
    let vis = 1u16 << seat;
    for _ in 0..count {
        if let Some(idx) = draw_one_card_from_source(rule, st, rng) {
            move_inst_direct_public(st, idx, dst, vis);
        }
    }
}

fn flip_one_from_source_to_public(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) -> Option<u8> {
    let pub_all = st.public_mask_all();
    let idx = draw_one_card_from_source(rule, st, rng)?;
    let tid = st.instances[idx].type_id;
    move_inst_direct_public(st, idx, ZONE_PUBLIC, pub_all);
    st.last_flip_card = tid as i16;
    Some(tid)
}

fn has_public_slot(st: &VmState, seat: u8, slot_id: u8) -> Option<usize> {
    let pz = zone_seat_public(seat);
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == pz && st.instances[idx].order_idx == slot_id {
            return Some(idx);
        }
    }
    None
}

fn recompute_seat_persistent_regs(rule: &CompiledRule, st: &mut VmState, seat: u8) {
    let s = seat as usize;
    st.seat_regs[s][2] = 1;
    st.seat_regs[s][3] = 0;
    st.seat_regs[s][4] = 0;
    st.seat_regs[s][5] = 0;
    st.seat_regs[s][7] = 0;
    let pz = zone_seat_public(seat);
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == pz && st.instances[idx].order_idx < 4 {
            let tid = st.instances[idx].type_id as usize;
            if let Some(CardBehaviorKind::InstallPersistentSlot {
                reg_idx,
                reg_val,
                unlimited_rate,
                ..
            }) = rule.behavior_table[tid]
            {
                if (reg_idx as usize) < MAX_SEAT_REGS && reg_idx >= 2 {
                    st.seat_regs[s][reg_idx as usize] = reg_val as i32;
                }
                if unlimited_rate {
                    st.seat_regs[s][7] = 1;
                }
            }
        }
    }
}

fn card_matches_response_tag(rule: &CompiledRule, tid: usize, req_tag: u8) -> bool {
    match rule.behavior_table[tid] {
        Some(CardBehaviorKind::ResponseOnly { response_tag }) => response_tag == req_tag,
        Some(CardBehaviorKind::RestoreReg0 { rescue_tag, .. }) => rescue_tag == req_tag,
        Some(CardBehaviorKind::LimitedStrike { .. }) => req_tag == 10,
        _ => false,
    }
}

fn seat_holds_response_tag(rule: &CompiledRule, st: &VmState, seat: u8, tag: u8) -> bool {
    let hz = zone_seat_private(seat) as usize;
    let mut pm = st.zone_presence[hz];
    while pm != 0 {
        let tid = pm.trailing_zeros() as usize;
        if card_matches_response_tag(rule, tid, tag) {
            return true;
        }
        pm &= pm - 1;
    }
    false
}

fn push_resp_frame(st: &mut VmState, frame: ResponseFrame) {
    let d = st.resp_depth as usize;
    if d < st.resp_stack.len() {
        st.current_seat = frame.responder_seat;
        st.resp_stack[d] = frame;
        st.resp_depth += 1;
    }
}

fn pop_resp_frame(st: &mut VmState) {
    if st.resp_depth > 0 {
        st.resp_depth -= 1;
        st.resp_stack[st.resp_depth as usize] = ResponseFrame::default();
        st.current_seat = if st.resp_depth > 0 {
            st.resp_stack[(st.resp_depth - 1) as usize].responder_seat
        } else {
            st.turn_owner
        };
    }
}

fn check_victory_and_settle(rule: &CompiledRule, st: &mut VmState, unit_stake: i64) -> bool {
    let pivot = st.pivot_seat;
    let pivot_alive = is_alive(st, pivot);
    let (mut alive_g1, mut alive_g2, mut alive_total) = (0u8, 0u8, 0u8);
    for s in 0..st.num_seats {
        if is_alive(st, s) {
            alive_total += 1;
            match st.partition_group[s as usize] {
                1 => alive_g1 += 1,
                2 => alive_g2 += 1,
                _ => {}
            }
        }
    }
    let win_grp = if !pivot_alive {
        if alive_total == 1 && alive_g2 == 1 {
            Some(2u8)
        } else {
            Some(1u8)
        }
    } else if alive_g1 == 0 && alive_g2 == 0 {
        Some(0u8)
    } else {
        None
    };

    if let Some(wg) = win_grp {
        let pub_all = st.public_mask_all();
        for s in 0..(st.num_seats as usize) {
            st.partition_known_mask[s] = pub_all;
        }
        st.winning_group = wg as i8;
        let stake = unit_stake.saturating_mul(st.money.global_mult as i64);
        let mut owed = [[0i64; MAX_SEATS]; MAX_SEATS];
        let (mut winners, mut losers) = (Vec::new(), Vec::new());
        for s in 0..(st.num_seats as usize) {
            if st.partition_group[s] == wg {
                winners.push(s);
            } else {
                losers.push(s);
            }
        }
        if !winners.is_empty() {
            let each = (stake / (winners.len() as i64)).max(1);
            for l in losers {
                for &w in &winners {
                    owed[l][w] = each;
                }
            }
        }
        st.money.transfer_matrix(&rule.spec.money, &owed);
        st.pending_mode = PendingMode::Terminal;
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn apply_reg0_damage_or_dying(
    rule: &CompiledRule,
    st: &mut VmState,
    source: u8,
    victim: u8,
    delta: i16,
    dying_rescue_tag: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
    rng: &mut FastRng,
) {
    st.seat_regs[victim as usize][0] += delta as i32;
    if st.seat_regs[victim as usize][0] > 0 {
        return;
    }
    let mut mask = 0u16;
    let mut first_resp = None;
    for off in 0..st.num_seats {
        let s = (st.turn_owner + off) % st.num_seats;
        if is_alive(st, s) && seat_holds_response_tag(rule, st, s, dying_rescue_tag) {
            mask |= 1u16 << s;
            if first_resp.is_none() {
                first_resp = Some(s);
            }
        }
    }
    if let Some(r0) = first_resp {
        if (st.resp_depth as usize) < st.resp_stack.len() {
            push_resp_frame(
                st,
                ResponseFrame {
                    kind: RF_DYING_RESCUE,
                    required_tag: dying_rescue_tag,
                    source_seat: source,
                    responder_seat: r0,
                    victim_seat: victim,
                    pending_card_id: 0,
                    pending_seats_mask: mask,
                    delta_reg0: 0,
                },
            );
            return;
        }
    }
    eliminate_seat(rule, st, source, victim, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
}

#[allow(clippy::too_many_arguments)]
fn eliminate_seat(
    rule: &CompiledRule,
    st: &mut VmState,
    killer: u8,
    victim: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
    rng: &mut FastRng,
) {
    let pub_all = st.public_mask_all();
    st.eliminated_mask |= 1u16 << victim;
    st.finished_mask |= 1u16 << victim;
    st.partition_known_mask[victim as usize] = pub_all;
    let (hz, pz) = (zone_seat_private(victim), zone_seat_public(victim));
    for idx in 0..(st.num_cards as usize) {
        let z = st.instances[idx].zone_id;
        if z == hz || z == pz {
            move_inst_direct_public(st, idx, ZONE_PUBLIC, pub_all);
        }
    }
    if check_victory_and_settle(rule, st, unit_stake) {
        return;
    }
    if is_alive(st, killer) && killer != victim {
        let v_grp = st.partition_group[victim as usize];
        if v_grp == 1 && bounty_draw_g1 > 0 {
            draw_n_to_seat(rule, st, killer, bounty_draw_g1, rng);
        } else if v_grp == 0 && killer == st.pivot_seat && wipe_pivot_g0 {
            let (khz, kpz) = (zone_seat_private(killer), zone_seat_public(killer));
            for idx in 0..(st.num_cards as usize) {
                let z = st.instances[idx].zone_id;
                if z == khz || z == kpz {
                    move_inst_direct_public(st, idx, ZONE_PUBLIC, pub_all);
                }
            }
            recompute_seat_persistent_regs(rule, st, killer);
        }
    }
}

pub fn enter_targeted_loop(
    rule: &CompiledRule,
    st: &mut VmState,
    turn_draw_count: u8,
    dying_rescue_tag: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
) {
    st.pending_mode = PendingMode::Sequential;
    st.resp_depth = 0;
    for s in 0..st.num_seats {
        if st.seat_regs[s as usize][0] <= 0 {
            st.seat_regs[s as usize][0] = 4;
            st.seat_regs[s as usize][1] = 4;
        }
        recompute_seat_persistent_regs(rule, st, s);
    }
    let mut rng = state_rng(st, 0x7A26_E7ED_1009_0001);
    start_seat_turn(rule, st, st.pivot_seat, turn_draw_count, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
}

#[allow(clippy::too_many_arguments)]
fn start_seat_turn(
    rule: &CompiledRule,
    st: &mut VmState,
    seat: u8,
    turn_draw_count: u8,
    dying_rescue_tag: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
    rng: &mut FastRng,
) {
    let mut cur = seat;
    for _ in 0..st.num_seats {
        if st.is_terminal() {
            return;
        }
        if !is_alive(st, cur) {
            cur = next_alive_seat(st, cur);
            continue;
        }
        st.turn_owner = cur;
        st.current_seat = cur;
        st.resp_depth = 0;
        st.seat_regs[cur as usize][6] = 0;
        let pub_all = st.public_mask_all();
        let pz = zone_seat_public(cur);
        let mut skip_play = false;

        let mut delayed_idxs = Vec::new();
        for idx in 0..(st.num_cards as usize) {
            if st.instances[idx].zone_id == pz && st.instances[idx].order_idx >= 4 {
                delayed_idxs.push((st.instances[idx].order_idx, idx));
            }
        }
        delayed_idxs.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        for (slot_id, d_idx) in delayed_idxs {
            if !is_alive(st, cur) || st.is_terminal() {
                break;
            }
            let d_tid = st.instances[d_idx].type_id as usize;
            if let Some(CardBehaviorKind::AttachDelayedFlip {
                trigger_groups_mask,
                trigger_min_rank,
                trigger_max_rank,
                skip_play_phase,
                trigger_delta_reg0,
                rotate_on_no_trigger,
                ..
            }) = rule.behavior_table[d_tid]
            {
                let flipped_opt = flip_one_from_source_to_public(rule, st, rng);
                let triggered = flipped_opt.is_some_and(|ftid| {
                    let fc = &rule.spec.cards[ftid as usize];
                    fc.group >= 0
                        && (fc.group as u16) < 16
                        && (trigger_groups_mask & (1u16 << fc.group)) != 0
                        && fc.rank >= trigger_min_rank
                        && fc.rank <= trigger_max_rank
                });
                if triggered {
                    move_inst_direct_public(st, d_idx, ZONE_PUBLIC, pub_all);
                    if skip_play_phase {
                        skip_play = true;
                    }
                    if trigger_delta_reg0 != 0 {
                        apply_reg0_damage_or_dying(rule, st, cur, cur, trigger_delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
                    }
                } else if rotate_on_no_trigger {
                    let mut dst_seat = next_alive_seat(st, cur);
                    for _ in 0..st.num_seats {
                        if has_public_slot(st, dst_seat, slot_id).is_none() || dst_seat == cur {
                            break;
                        }
                        dst_seat = next_alive_seat(st, dst_seat);
                    }
                    move_inst_direct_public(st, d_idx, zone_seat_public(dst_seat), pub_all);
                    st.instances[d_idx].order_idx = slot_id;
                } else {
                    move_inst_direct_public(st, d_idx, ZONE_PUBLIC, pub_all);
                }
            }
        }
        if st.is_terminal() || st.resp_depth > 0 {
            return;
        }
        if !is_alive(st, cur) {
            cur = next_alive_seat(st, cur);
            continue;
        }
        draw_n_to_seat(rule, st, cur, turn_draw_count, rng);
        if skip_play {
            if maybe_push_end_discard(st, cur) {
                return;
            }
            cur = next_alive_seat(st, cur);
            continue;
        }
        return;
    }
}

fn maybe_push_end_discard(st: &mut VmState, seat: u8) -> bool {
    let cap = st.seat_regs[seat as usize][0].max(0) as u16;
    let htot = st.zone_totals[zone_seat_private(seat) as usize];
    if htot > cap {
        push_resp_frame(
            st,
            ResponseFrame {
                kind: RF_DISCARD_EXCESS,
                required_tag: 0,
                source_seat: seat,
                responder_seat: seat,
                victim_seat: seat,
                pending_card_id: 0,
                pending_seats_mask: 1u16 << seat,
                delta_reg0: (htot - cap) as i16,
            },
        );
        true
    } else {
        false
    }
}

pub fn legal_actions_targeted_loop(rule: &CompiledRule, st: &VmState, out: &mut Vec<VmAction>) {
    if st.resp_depth > 0 {
        let rf = st.resp_stack[(st.resp_depth - 1) as usize];
        let actor = rf.responder_seat;
        let hz = zone_seat_private(actor) as usize;
        let hcounts = &st.zone_counts[hz];

        match rf.kind {
            RF_DRAFT_PICK => {
                let mut pm = st.zone_presence[ZONE_STAGING as usize];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as u8;
                    let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                    a.macro_bucket = 6;
                    a.declared_key = rule.spec.cards[tid as usize].rank;
                    a.push_card(tid, 1);
                    out.push(a);
                    pm &= pm - 1;
                }
                if out.is_empty() {
                    out.push(VmAction::empty(ActionOp::Pass, actor));
                }
            }
            RF_DISCARD_EXCESS => {
                let mut pm = st.zone_presence[hz];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as u8;
                    let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                    a.macro_bucket = 7;
                    a.declared_key = rule.spec.cards[tid as usize].rank;
                    a.push_card(tid, 1);
                    out.push(a);
                    pm &= pm - 1;
                }
                if out.is_empty() {
                    out.push(VmAction::empty(ActionOp::Pass, actor));
                }
            }
            RF_DELEGATE_SLOT0 => {
                out.push(VmAction::empty(ActionOp::Pass, actor));
                for tid in 0..rule.num_types {
                    if hcounts[tid] > 0 && card_matches_response_tag(rule, tid, rf.required_tag) {
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.target_seat = rf.victim_seat as i8;
                        a.macro_bucket = 8;
                        a.declared_key = rule.spec.cards[tid].rank;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            }
            _ => {
                out.push(VmAction::empty(ActionOp::Pass, actor));
                for tid in 0..rule.num_types {
                    if hcounts[tid] > 0 && card_matches_response_tag(rule, tid, rf.required_tag) {
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.target_seat = rf.victim_seat as i8;
                        a.macro_bucket = 9;
                        a.declared_key = rule.spec.cards[tid].rank;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            }
        }
        return;
    }

    let actor = st.current_seat;
    out.push(VmAction::empty(ActionOp::Pass, actor));
    let hz = zone_seat_private(actor) as usize;
    let mut pm = st.zone_presence[hz];

    while pm != 0 {
        let tid = pm.trailing_zeros() as usize;
        pm &= pm - 1;
        let Some(beh) = rule.behavior_table[tid] else {
            continue;
        };
        let rnk = rule.spec.cards[tid].rank;
        match beh {
            CardBehaviorKind::ResponseOnly { .. } => {}
            CardBehaviorKind::LimitedStrike { rate_limit, .. } => {
                let ok = st.seat_regs[actor as usize][7] > 0
                    || st.seat_regs[actor as usize][6] < rate_limit as i32;
                if ok {
                    let reach = st.seat_regs[actor as usize][2].max(1);
                    for t in 0..st.num_seats {
                        if t != actor && is_alive(st, t) && alive_distance(st, actor, t) <= reach {
                            let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                            a.target_seat = t as i8;
                            a.macro_bucket = 1;
                            a.declared_key = rnk;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        }
                    }
                }
            }
            CardBehaviorKind::RestoreReg0 { .. } => {
                if st.seat_regs[actor as usize][0] < st.seat_regs[actor as usize][1] {
                    let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                    a.target_seat = actor as i8;
                    a.macro_bucket = 2;
                    a.declared_key = rnk;
                    a.push_card(tid as u8, 1);
                    out.push(a);
                }
            }
            CardBehaviorKind::InstallPersistentSlot { slot_id, .. } => {
                let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                a.target_seat = actor as i8;
                a.param = slot_id as i16;
                a.macro_bucket = 3;
                a.declared_key = rnk;
                a.push_card(tid as u8, 1);
                out.push(a);
            }
            CardBehaviorKind::DrawCards { .. }
            | CardBehaviorKind::BroadcastPromptOthers { .. }
            | CardBehaviorKind::BroadcastRestoreAll { .. }
            | CardBehaviorKind::RevealAndDraftAll { .. } => {
                let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                a.macro_bucket = 4;
                a.declared_key = rnk;
                a.push_card(tid as u8, 1);
                out.push(a);
            }
            CardBehaviorKind::ExtractFromTarget { max_distance, .. } => {
                for t in 0..st.num_seats {
                    if t == actor || !is_alive(st, t) {
                        continue;
                    }
                    if max_distance > 0 && alive_distance(st, actor, t) > max_distance as i32 {
                        continue;
                    }
                    let has_any = st.zone_totals[zone_seat_private(t) as usize] > 0
                        || st.zone_totals[zone_seat_public(t) as usize] > 0;
                    if has_any {
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.target_seat = t as i8;
                        a.macro_bucket = 5;
                        a.declared_key = rnk;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            }
            CardBehaviorKind::AlternatingContest { .. } => {
                for t in 0..st.num_seats {
                    if t != actor && is_alive(st, t) {
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.target_seat = t as i8;
                        a.macro_bucket = 5;
                        a.declared_key = rnk;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            }
            CardBehaviorKind::DelegateSlot0Strike { .. } => {
                for t in 0..st.num_seats {
                    if t != actor && is_alive(st, t) && has_public_slot(st, t, 0).is_some() {
                        let reach = st.seat_regs[t as usize][2].max(1);
                        if let Some(v) = (0..st.num_seats)
                            .find(|&v| v != t && is_alive(st, v) && alive_distance(st, t, v) <= reach)
                        {
                            let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                            a.target_seat = t as i8;
                            a.param = v as i16;
                            a.macro_bucket = 5;
                            a.declared_key = rnk;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        }
                    }
                }
            }
            CardBehaviorKind::AttachDelayedFlip {
                slot_id,
                self_target,
                max_distance,
                ..
            } => {
                if self_target {
                    if has_public_slot(st, actor, slot_id).is_none() {
                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                        a.target_seat = actor as i8;
                        a.param = slot_id as i16;
                        a.macro_bucket = 3;
                        a.declared_key = rnk;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                } else {
                    for t in 0..st.num_seats {
                        if t == actor || !is_alive(st, t) || has_public_slot(st, t, slot_id).is_some() {
                            continue;
                        }
                        if max_distance > 0 && alive_distance(st, actor, t) > max_distance as i32 {
                            continue;
                        }
                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                        a.target_seat = t as i8;
                        a.param = slot_id as i16;
                        a.macro_bucket = 3;
                        a.declared_key = rnk;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_targeted_loop(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    turn_draw_count: u8,
    dying_rescue_tag: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
    ev_cards: &mut Vec<(u8, u8)>,
) -> String {
    let pub_all = st.public_mask_all();
    let mut rng = state_rng(st, 0x9911_2233_4455_6677);

    if st.resp_depth > 0 {
        let rf = st.resp_stack[(st.resp_depth - 1) as usize];
        let actor = rf.responder_seat;
        match rf.kind {
            RF_DRAFT_PICK => {
                if action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, ZONE_STAGING, zone_seat_private(actor), tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                }
                advance_mask_or_pop(st, actor, ZONE_STAGING, pub_all);
                return format!("Seat {} drafted 1 card from Staging", actor);
            }
            RF_DISCARD_EXCESS => {
                if action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                }
                let rem = rf.delta_reg0 - 1;
                if rem > 0 && st.zone_totals[zone_seat_private(actor) as usize] > 0 {
                    st.resp_stack[(st.resp_depth - 1) as usize].delta_reg0 = rem;
                } else {
                    pop_resp_frame(st);
                    let nxt = next_alive_seat(st, st.turn_owner);
                    start_seat_turn(rule, st, nxt, turn_draw_count, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                }
                return format!("Seat {} discarded 1 excess card", actor);
            }
            RF_DYING_RESCUE => {
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    let v = rf.victim_seat as usize;
                    st.seat_regs[v][0] = (st.seat_regs[v][0] + 1).min(st.seat_regs[v][1]);
                    if st.seat_regs[v][0] >= 1 {
                        pop_resp_frame(st);
                        return format!("Seat {} rescued Seat {}", actor, rf.victim_seat);
                    }
                    if !seat_holds_response_tag(rule, st, actor, rf.required_tag) {
                        advance_rescue_or_eliminate(rule, st, actor, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                    }
                    return format!("Seat {} recovered +1 on Seat {}", actor, rf.victim_seat);
                }
                advance_rescue_or_eliminate(rule, st, actor, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                return format!("Seat {} declined rescue for Seat {}", actor, rf.victim_seat);
            }
            RF_COUNTER_WINDOW => {
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    pop_resp_frame(st);
                    return format!("Seat {} countered effect", actor);
                }
                let rem_mask = rf.pending_seats_mask & !(1u16 << actor);
                if rem_mask != 0 {
                    let nxt = rem_mask.trailing_zeros() as u8;
                    st.resp_stack[(st.resp_depth - 1) as usize].pending_seats_mask = rem_mask;
                    st.resp_stack[(st.resp_depth - 1) as usize].responder_seat = nxt;
                    st.current_seat = nxt;
                    return format!("Seat {} passed counter window", actor);
                }
                pop_resp_frame(st);
                execute_scroll_effect(rule, st, rf.source_seat, rf.victim_seat, rf.pending_card_id, rf.delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                return "Counter window passed -> resolved".into();
            }
            RF_SINGLE_PROMPT => {
                pop_resp_frame(st);
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    return format!("Seat {} responded to prompt", actor);
                }
                apply_reg0_damage_or_dying(rule, st, rf.source_seat, actor, rf.delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                return format!("Seat {} took {} reg0 delta", actor, rf.delta_reg0);
            }
            RF_ALT_CONTEST => {
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    let other = rf.source_seat;
                    st.resp_stack[(st.resp_depth - 1) as usize].source_seat = actor;
                    st.resp_stack[(st.resp_depth - 1) as usize].responder_seat = other;
                    st.current_seat = other;
                    return format!("Seat {} contested -> Seat {}", actor, other);
                }
                pop_resp_frame(st);
                apply_reg0_damage_or_dying(rule, st, rf.source_seat, actor, rf.delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                return format!("Seat {} yielded contest ({} reg0)", actor, rf.delta_reg0);
            }
            RF_BROADCAST_PROMPT => {
                let rem_mask = (rf.pending_seats_mask & !(1u16 << actor)) & !st.eliminated_mask;
                if rem_mask != 0 {
                    let nxt = next_in_mask_from(st, actor, rem_mask);
                    st.resp_stack[(st.resp_depth - 1) as usize].pending_seats_mask = rem_mask;
                    st.resp_stack[(st.resp_depth - 1) as usize].responder_seat = nxt;
                    st.current_seat = nxt;
                } else {
                    pop_resp_frame(st);
                }
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    return format!("Seat {} answered broadcast", actor);
                }
                apply_reg0_damage_or_dying(rule, st, rf.source_seat, actor, rf.delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                return format!("Seat {} hit by broadcast ({} reg0)", actor, rf.delta_reg0);
            }
            RF_DELEGATE_SLOT0 => {
                pop_resp_frame(st);
                if action.op == ActionOp::EmitSubset && action.num_pairs > 0 {
                    let tid = action.pairs[0].0;
                    move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                    ev_cards.push((tid, 1));
                    resolve_strike_on_target(rule, st, actor, rf.victim_seat, tid, rf.delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, &mut rng);
                    return format!("Seat {} delegated strike -> Seat {}", actor, rf.victim_seat);
                }
                if let Some(w_idx) = has_public_slot(st, actor, 0) {
                    let w_tid = st.instances[w_idx].type_id;
                    move_inst_direct_public(st, w_idx, zone_seat_private(rf.source_seat), pub_all);
                    ev_cards.push((w_tid, 1));
                    recompute_seat_persistent_regs(rule, st, actor);
                }
                return format!("Seat {} surrendered slot-0 -> Seat {}", actor, rf.source_seat);
            }
            _ => {
                pop_resp_frame(st);
                return "Cleared frame".into();
            }
        }
    }

    dispatch_active_turn_action(rule, st, action, turn_draw_count, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, ev_cards, &mut rng)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_active_turn_action(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    turn_draw_count: u8,
    dying_rescue_tag: u8,
    bounty_draw_g1: u8,
    wipe_pivot_g0: bool,
    unit_stake: i64,
    ev_cards: &mut Vec<(u8, u8)>,
    rng: &mut FastRng,
) -> String {
    let pub_all = st.public_mask_all();
    let actor = st.current_seat;
    if action.op == ActionOp::Pass || action.num_pairs == 0 {
        if !maybe_push_end_discard(st, actor) {
            let nxt = next_alive_seat(st, actor);
            start_seat_turn(rule, st, nxt, turn_draw_count, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
        }
        return format!("Seat {} ended play phase", actor);
    }

    let tid = action.pairs[0].0;
    ev_cards.push((tid, 1));
    st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
    let Some(beh) = rule.behavior_table[tid as usize] else {
        move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
        return format!("Seat {} played card {}", actor, tid);
    };

    match beh {
        CardBehaviorKind::InstallPersistentSlot { slot_id, .. } => {
            if let Some(old_idx) = has_public_slot(st, actor, slot_id) {
                move_inst_direct_public(st, old_idx, ZONE_PUBLIC, pub_all);
            }
            move_one_with_order(st, zone_seat_private(actor), zone_seat_public(actor), tid, slot_id, pub_all);
            recompute_seat_persistent_regs(rule, st, actor);
            format!("Seat {} installed slot {}", actor, slot_id)
        }
        CardBehaviorKind::AttachDelayedFlip { slot_id, .. } => {
            let dst = (action.target_seat.max(0) as u8).min(st.num_seats - 1);
            move_one_with_order(st, zone_seat_private(actor), zone_seat_public(dst), tid, slot_id, pub_all);
            format!("Seat {} attached delayed slot {} -> Seat {}", actor, slot_id, dst)
        }
        CardBehaviorKind::LimitedStrike { delta_reg0, .. } => {
            move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
            st.seat_regs[actor as usize][6] += 1;
            let victim = (action.target_seat.max(0) as u8).min(st.num_seats - 1);
            resolve_strike_on_target(rule, st, actor, victim, tid, delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
            format!("Seat {} struck Seat {}", actor, victim)
        }
        CardBehaviorKind::RestoreReg0 { delta_reg0, .. } => {
            move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
            let s = actor as usize;
            st.seat_regs[s][0] = (st.seat_regs[s][0] + delta_reg0 as i32).min(st.seat_regs[s][1]);
            format!("Seat {} restored +{} reg0", actor, delta_reg0)
        }
        CardBehaviorKind::DrawCards { counter_tag, .. }
        | CardBehaviorKind::ExtractFromTarget { counter_tag, .. }
        | CardBehaviorKind::AlternatingContest { counter_tag, .. }
        | CardBehaviorKind::BroadcastPromptOthers { counter_tag, .. }
        | CardBehaviorKind::BroadcastRestoreAll { counter_tag, .. }
        | CardBehaviorKind::RevealAndDraftAll { counter_tag }
        | CardBehaviorKind::DelegateSlot0Strike { counter_tag, .. } => {
            move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
            let tgt = if action.target_seat >= 0 { action.target_seat as u8 } else { actor };
            let mut cmask = 0u16;
            if counter_tag > 0 {
                for s in 0..st.num_seats {
                    if is_alive(st, s) && seat_holds_response_tag(rule, st, s, counter_tag) {
                        cmask |= 1u16 << s;
                    }
                }
            }
            if cmask != 0 {
                let first = cmask.trailing_zeros() as u8;
                push_resp_frame(st, ResponseFrame {
                    kind: RF_COUNTER_WINDOW, required_tag: counter_tag, source_seat: actor,
                    responder_seat: first, victim_seat: tgt, pending_card_id: tid,
                    pending_seats_mask: cmask, delta_reg0: action.param,
                });
            } else {
                execute_scroll_effect(rule, st, actor, tgt, tid, action.param, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
            }
            format!("Seat {} invoked rule card {} -> target {}", actor, tid, tgt)
        }
        CardBehaviorKind::ResponseOnly { .. } => {
            move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
            "Response card discarded".into()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_strike_on_target(
    rule: &CompiledRule, st: &mut VmState, attacker: u8, victim: u8, strike_tid: u8,
    delta_reg0: i16, dying_rescue_tag: u8, bounty_draw_g1: u8, wipe_pivot_g0: bool, unit_stake: i64, rng: &mut FastRng,
) {
    let (blocked_mask, prompt_tag) = match rule.behavior_table[strike_tid as usize] {
        Some(CardBehaviorKind::LimitedStrike { blocked_by_defense2_groups_mask, prompt_tag, .. }) => (blocked_by_defense2_groups_mask, prompt_tag),
        _ => (0u16, 1u8),
    };
    let def_mode = st.seat_regs[victim as usize][3];
    let s_grp = rule.spec.cards[strike_tid as usize].group;
    if def_mode == 2 && s_grp >= 0 && (blocked_mask & (1u16 << s_grp)) != 0 { return; }
    if def_mode == 1 {
        if let Some(ftid) = flip_one_from_source_to_public(rule, st, rng) {
            let fg = rule.spec.cards[ftid as usize].group;
            if fg == 1 || fg == 3 { return; }
        }
    }
    if seat_holds_response_tag(rule, st, victim, prompt_tag) {
        push_resp_frame(st, ResponseFrame {
            kind: RF_SINGLE_PROMPT, required_tag: prompt_tag, source_seat: attacker,
            responder_seat: victim, victim_seat: victim, pending_card_id: strike_tid,
            pending_seats_mask: 1u16 << victim, delta_reg0,
        });
    } else {
        apply_reg0_damage_or_dying(rule, st, attacker, victim, delta_reg0, dying_rescue_tag, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_scroll_effect(
    rule: &CompiledRule, st: &mut VmState, actor: u8, target: u8, card_tid: u8, aux_param: i16,
    dying_rescue_tag: u8, _bounty_draw_g1: u8, _wipe_pivot_g0: bool, _unit_stake: i64, rng: &mut FastRng,
) {
    let pub_all = st.public_mask_all();
    let _ = dying_rescue_tag;
    let Some(beh) = rule.behavior_table[card_tid as usize] else { return; };
    match beh {
        CardBehaviorKind::DrawCards { count, .. } => {
            draw_n_to_seat(rule, st, actor, count, rng);
        }
        CardBehaviorKind::ExtractFromTarget { take_to_actor, .. } => {
            let dst = if take_to_actor { zone_seat_private(actor) } else { ZONE_PUBLIC };
            let vis = if take_to_actor { 1u16 << actor } else { pub_all };
            let pz = zone_seat_public(target);
            if let Some(p_idx) = (0..(st.num_cards as usize)).find(|&i| st.instances[i].zone_id == pz) {
                move_inst_direct_public(st, p_idx, dst, vis);
                recompute_seat_persistent_regs(rule, st, target);
            } else {
                let hz = zone_seat_private(target);
                let hcnt = st.zone_totals[hz as usize] as usize;
                if hcnt > 0 {
                    let pick = rng.next_bounded(hcnt);
                    let mut seen = 0usize;
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == hz {
                            if seen == pick {
                                move_inst_direct_public(st, idx, dst, vis);
                                break;
                            }
                            seen += 1;
                        }
                    }
                }
            }
        }
        CardBehaviorKind::AlternatingContest { prompt_tag, delta_reg0, .. } => {
            push_resp_frame(st, ResponseFrame {
                kind: RF_ALT_CONTEST, required_tag: prompt_tag, source_seat: actor,
                responder_seat: target, victim_seat: target, pending_card_id: card_tid,
                pending_seats_mask: (1u16 << actor) | (1u16 << target), delta_reg0,
            });
        }
        CardBehaviorKind::BroadcastPromptOthers { prompt_tag, delta_reg0, .. } => {
            let mut mask = 0u16;
            let mut first = None;
            for off in 1..st.num_seats {
                let s = (actor + off) % st.num_seats;
                if is_alive(st, s) {
                    mask |= 1u16 << s;
                    if first.is_none() { first = Some(s); }
                }
            }
            if let Some(r0) = first {
                push_resp_frame(st, ResponseFrame {
                    kind: RF_BROADCAST_PROMPT, required_tag: prompt_tag, source_seat: actor,
                    responder_seat: r0, victim_seat: r0, pending_card_id: card_tid,
                    pending_seats_mask: mask, delta_reg0,
                });
            }
        }
        CardBehaviorKind::BroadcastRestoreAll { delta_reg0, .. } => {
            for off in 0..st.num_seats {
                let s = ((actor + off) % st.num_seats) as usize;
                if is_alive(st, s as u8) {
                    st.seat_regs[s][0] = (st.seat_regs[s][0] + delta_reg0 as i32).min(st.seat_regs[s][1]);
                }
            }
        }
        CardBehaviorKind::RevealAndDraftAll { .. } => {
            let mut mask = 0u16;
            let mut cnt = 0u8;
            for off in 0..st.num_seats {
                let s = (actor + off) % st.num_seats;
                if is_alive(st, s) { mask |= 1u16 << s; cnt += 1; }
            }
            for _ in 0..cnt {
                if let Some(idx) = draw_one_card_from_source(rule, st, rng) {
                    move_inst_direct_public(st, idx, ZONE_STAGING, pub_all);
                }
            }
            if st.zone_totals[ZONE_STAGING as usize] > 0 && mask != 0 {
                push_resp_frame(st, ResponseFrame {
                    kind: RF_DRAFT_PICK, required_tag: 0, source_seat: actor,
                    responder_seat: actor, victim_seat: actor, pending_card_id: card_tid,
                    pending_seats_mask: mask, delta_reg0: 0,
                });
            }
        }
        CardBehaviorKind::DelegateSlot0Strike { prompt_tag, delta_reg0, .. } => {
            let victim = (aux_param.max(0) as u8).min(st.num_seats - 1);
            push_resp_frame(st, ResponseFrame {
                kind: RF_DELEGATE_SLOT0, required_tag: prompt_tag, source_seat: actor,
                responder_seat: target, victim_seat: victim, pending_card_id: card_tid,
                pending_seats_mask: 1u16 << target, delta_reg0,
            });
        }
        _ => {}
    }
}

fn move_one_with_order(st: &mut VmState, src_zone: u8, dst_zone: u8, tid: u8, order_slot: u8, vis: u16) {
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == src_zone && st.instances[idx].type_id == tid {
            move_inst_direct_public(st, idx, dst_zone, vis);
            st.instances[idx].order_idx = order_slot;
            return;
        }
    }
}

fn next_in_mask_from(st: &VmState, from: u8, mask: u16) -> u8 {
    for off in 1..=st.num_seats {
        let s = (from + off) % st.num_seats;
        if (mask & (1u16 << s)) != 0 { return s; }
    }
    mask.trailing_zeros() as u8
}

fn advance_mask_or_pop(st: &mut VmState, done_seat: u8, clear_zone: u8, pub_all: u16) {
    let rf = st.resp_stack[(st.resp_depth - 1) as usize];
    let rem_mask = (rf.pending_seats_mask & !(1u16 << done_seat)) & !st.eliminated_mask;
    if rem_mask != 0 && st.zone_totals[clear_zone as usize] > 0 {
        let nxt = next_in_mask_from(st, done_seat, rem_mask);
        st.resp_stack[(st.resp_depth - 1) as usize].pending_seats_mask = rem_mask;
        st.resp_stack[(st.resp_depth - 1) as usize].responder_seat = nxt;
        st.current_seat = nxt;
    } else {
        for idx in 0..(st.num_cards as usize) {
            if st.instances[idx].zone_id == clear_zone {
                move_inst_direct_public(st, idx, ZONE_PUBLIC, pub_all);
            }
        }
        pop_resp_frame(st);
    }
}

fn advance_rescue_or_eliminate(
    rule: &CompiledRule, st: &mut VmState, done_seat: u8,
    bounty_draw_g1: u8, wipe_pivot_g0: bool, unit_stake: i64, rng: &mut FastRng,
) {
    let rf = st.resp_stack[(st.resp_depth - 1) as usize];
    let rem_mask = (rf.pending_seats_mask & !(1u16 << done_seat)) & !st.eliminated_mask;
    if rem_mask != 0 {
        let nxt = next_in_mask_from(st, done_seat, rem_mask);
        st.resp_stack[(st.resp_depth - 1) as usize].pending_seats_mask = rem_mask;
        st.resp_stack[(st.resp_depth - 1) as usize].responder_seat = nxt;
        st.current_seat = nxt;
    } else {
        pop_resp_frame(st);
        eliminate_seat(rule, st, rf.source_seat, rf.victim_seat, bounty_draw_g1, wipe_pivot_g0, unit_stake, rng);
    }
}
