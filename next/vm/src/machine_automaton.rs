//! Universal `unigame-vm` v0.7 Permissioned-Box, Scoped-Var, `ItemSelector`, & 3-Role (`keeper`/`random`/`player`) Automaton Ops.

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::machine::{
    deal_and_reset_zones_public, enter_block_public, move_cards_by_type_public,
    move_inst_direct_public, refresh_dynamic_attrs, resolve_seat_ref_public,
};
use crate::machine_trick::state_rng;
use crate::state::*;

#[inline]
pub fn resolve_vis_mask(
    st: &VmState,
    vis: BoxVisSpec,
    src_owner: Option<u8>,
    dst_owner: Option<u8>,
) -> u16 {
    let pub_all = st.public_mask_all();
    match vis {
        BoxVisSpec::HiddenNone => 0,
        BoxVisSpec::OwnerOnly => dst_owner
            .or(src_owner)
            .map_or(0, |s| (1u16 << s) & pub_all),
        BoxVisSpec::SharedPair => {
            let a = src_owner.map_or(0, |s| 1u16 << s);
            let b = dst_owner.map_or(0, |s| 1u16 << s);
            (a | b) & pub_all
        }
        BoxVisSpec::PublicAll => pub_all,
        BoxVisSpec::SeatMask(m) => m & pub_all,
    }
}

#[inline]
pub fn resolve_box_addr(
    rule: &CompiledRule,
    st: &VmState,
    addr: BoxAddr,
    actor_override: Option<u8>,
) -> (u8, Option<u8>) {
    match addr {
        BoxAddr::Global(gid) => (zone_global_box(gid), None),
        BoxAddr::SeatSlot { slot, seat } => {
            let s = match (seat, actor_override) {
                (SeatRef::CurrentActor, Some(ov)) => ov.min(st.num_seats.saturating_sub(1)),
                _ => resolve_seat_ref_public(rule, st, seat),
            };
            (zone_seat_box(slot, s), Some(s))
        }
    }
}

#[inline]
pub fn resolve_seat_targets(rule: &CompiledRule, st: &VmState, target: SeatTarget) -> u16 {
    let all = st.public_mask_all();
    match target {
        SeatTarget::AllSeats => all,
        SeatTarget::OneSeat(sr) => 1u16 << resolve_seat_ref_public(rule, st, sr),
        SeatTarget::OtherThan(sr) => all & !(1u16 << resolve_seat_ref_public(rule, st, sr)),
    }
}

#[inline]
pub fn eval_count_source(st: &VmState, actor: u8, src: CountSource) -> u8 {
    let raw = match src {
        CountSource::Fixed(k) => k as i32,
        CountSource::GlobalVar(r) => st.regs.get(r as usize).copied().unwrap_or(0),
        CountSource::SeatVar(r) => st
            .seat_regs
            .get(actor as usize)
            .and_then(|row| row.get(r as usize))
            .copied()
            .unwrap_or(0),
    };
    raw.clamp(0, 64) as u8
}

pub fn init_boxes_and_vars(rule: &CompiledRule, st: &mut VmState) {
    let pub_all = st.public_mask_all();
    st.reg_vis = [pub_all; MAX_REGS];
    st.seat_reg_vis = [[pub_all; MAX_SEAT_REGS]; MAX_SEATS];
    st.seat_masks = [0; MAX_SEATS];
    st.box_vis_exist = [pub_all; MAX_ZONES];
    st.box_vis_identity = [pub_all; MAX_ZONES];
    st.box_sites = [1; MAX_ZONES];
    st.box_ordered = [false; MAX_ZONES];
    st.box_ordered[ZONE_SOURCE as usize] = true;

    st.box_vis_identity[ZONE_SOURCE as usize] = 0;
    st.box_vis_identity[ZONE_AUX0 as usize] = 0;
    st.box_vis_identity[ZONE_AUX1 as usize] = 0;
    for s in 0..st.num_seats {
        let sbit = 1u16 << s;
        st.box_vis_identity[zone_seat_box(0, s) as usize] = sbit;
        st.box_vis_identity[zone_seat_box(1, s) as usize] = pub_all;
        st.box_vis_identity[zone_seat_box(2, s) as usize] = sbit;
    }

    for b in &rule.spec.setup.boxes {
        if b.per_seat {
            for s in 0..st.num_seats {
                let z = zone_seat_box(b.slot, s) as usize;
                st.box_vis_exist[z] = resolve_vis_mask(st, b.vis_exist, Some(s), Some(s));
                st.box_vis_identity[z] = resolve_vis_mask(st, b.vis_identity, Some(s), Some(s));
                st.box_sites[z] = b.sites.max(1);
                st.box_ordered[z] = b.ordered;
            }
        } else {
            let z = zone_global_box(b.slot) as usize;
            st.box_vis_exist[z] = resolve_vis_mask(st, b.vis_exist, None, None);
            st.box_vis_identity[z] = resolve_vis_mask(st, b.vis_identity, None, None);
            st.box_sites[z] = b.sites.max(1);
            st.box_ordered[z] = b.ordered;
        }
    }

    for iv in &rule.spec.setup.init_seat_vars {
        if (iv.reg as usize) >= MAX_SEAT_REGS {
            continue;
        }
        let mask = resolve_seat_targets(rule, st, iv.target);
        for s in 0..st.num_seats {
            if (mask & (1u16 << s)) != 0 {
                st.seat_regs[s as usize][iv.reg as usize] = iv.val;
                st.seat_reg_vis[s as usize][iv.reg as usize] =
                    resolve_vis_mask(st, iv.vis, Some(s), Some(s));
            }
        }
    }
}

pub fn export_match_carry(rule: &CompiledRule, st: &VmState) -> MatchCarry {
    let n = st.num_seats as usize;
    let carried_global_vars = rule
        .spec
        .setup
        .carry_global_vars
        .iter()
        .filter(|&&r| (r as usize) < MAX_REGS)
        .map(|&r| (r, st.regs[r as usize]))
        .collect();
    let carried_seat_vars = rule
        .spec
        .setup
        .carry_seat_vars
        .iter()
        .filter(|&&r| (r as usize) < MAX_SEAT_REGS)
        .map(|&r| {
            let vals = (0..n).map(|s| st.seat_regs[s][r as usize]).collect();
            (r, vals)
        })
        .collect();
    MatchCarry {
        carried_global_vars,
        carried_seat_vars,
        finish_order: st.finish_order[..(st.finish_count as usize)].to_vec(),
        winning_group: st.winning_group,
        money_balances: st.money.balance[..n].to_vec(),
    }
}

pub fn apply_match_carry(st: &mut VmState, carry: &MatchCarry) {
    for &(r, val) in &carry.carried_global_vars {
        if (r as usize) < MAX_REGS {
            st.regs[r as usize] = val;
        }
    }
    for (r, vals) in &carry.carried_seat_vars {
        if (*r as usize) < MAX_SEAT_REGS {
            for (s, &v) in vals.iter().enumerate().take(st.num_seats as usize) {
                st.seat_regs[s][*r as usize] = v;
            }
        }
    }
}
pub fn exec_keeper_op(rule: &CompiledRule, st: &mut VmState, op: &KeeperMicroOp) {
    match *op {
        KeeperMicroOp::SetGlobalVar { reg, val, add, vis } => {
            if (reg as usize) < MAX_REGS {
                st.regs[reg as usize] = if add {
                    st.regs[reg as usize].saturating_add(val)
                } else {
                    val
                };
                st.reg_vis[reg as usize] = resolve_vis_mask(st, vis, None, None);
                if (rule.dyn_attr_regs_mask & (1u16 << reg)) != 0 {
                    refresh_dynamic_attrs(rule, st);
                }
            }
        }
        KeeperMicroOp::SetSeatVar {
            target,
            reg,
            val,
            add,
            vis,
        } => {
            if (reg as usize) < MAX_SEAT_REGS {
                let mask = resolve_seat_targets(rule, st, target);
                for s in 0..st.num_seats {
                    if (mask & (1u16 << s)) != 0 {
                        let cur = st.seat_regs[s as usize][reg as usize];
                        st.seat_regs[s as usize][reg as usize] =
                            if add { cur.saturating_add(val) } else { val };
                        st.seat_reg_vis[s as usize][reg as usize] =
                            resolve_vis_mask(st, vis, Some(s), Some(s));
                    }
                }
            }
        }
        KeeperMicroOp::SetVisVar {
            is_seat,
            target,
            reg,
            vis,
        } => {
            if is_seat {
                if (reg as usize) < MAX_SEAT_REGS {
                    let mask = resolve_seat_targets(rule, st, target);
                    for s in 0..st.num_seats {
                        if (mask & (1u16 << s)) != 0 {
                            st.seat_reg_vis[s as usize][reg as usize] =
                                resolve_vis_mask(st, vis, Some(s), Some(s));
                        }
                    }
                }
            } else if (reg as usize) < MAX_REGS {
                st.reg_vis[reg as usize] = resolve_vis_mask(st, vis, None, None);
            }
        }
        KeeperMicroOp::MoveBox {
            from_box,
            to_box,
            from_site,
            to_site,
            ring_offset,
            max_items,
            vis,
            set_group_reg_from_last,
            set_pivot_to,
        } => {
            if let Some(off) = ring_offset {
                let n = st.num_seats as i32;
                if n > 0 {
                    let dir = if st.step_dir < 0 { -1 } else { 1 };
                    let mut staged = [(0usize, 0u8, 0u16); MAX_CARDS];
                    let mut slen = 0usize;
                    for s in 0..st.num_seats {
                        let (src_z, _) = resolve_box_addr(rule, st, from_box, Some(s));
                        let dst_s = ((s as i32) + dir * (off as i32)).rem_euclid(n) as u8;
                        let (dst_z, _) = resolve_box_addr(rule, st, to_box, Some(dst_s));
                        let kmask = resolve_vis_mask(st, vis, Some(s), Some(dst_s));
                        let cap = max_items
                            .map(|c| eval_count_source(st, s, c) as usize)
                            .unwrap_or(MAX_CARDS);
                        let mut taken = 0usize;
                        for idx in 0..(st.num_cards as usize) {
                            if taken >= cap {
                                break;
                            }
                            if st.instances[idx].zone_id == src_z {
                                staged[slen] = (idx, dst_z, kmask);
                                slen += 1;
                                taken += 1;
                            }
                        }
                    }
                    for &(idx, dst_z, kmask) in &staged[..slen] {
                        move_inst_direct_public(st, idx, dst_z, kmask);
                    }
                }
            } else {
                let (src_z, src_owner) = resolve_box_addr(rule, st, from_box, None);
                let (dst_z, dst_owner) = resolve_box_addr(rule, st, to_box, None);
                let kmask = resolve_vis_mask(st, vis, src_owner, dst_owner);
                let actor = src_owner.or(dst_owner).unwrap_or(st.current_seat);
                let cap = max_items
                    .map(|c| eval_count_source(st, actor, c) as usize)
                    .unwrap_or(MAX_CARDS);
                let mut taken = 0usize;
                let mut last_tid: Option<u8> = None;
                while taken < cap {
                    let Some(idx) = crate::machine_isa::pick_inst_in_zone(st, src_z, from_site) else {
                        break;
                    };
                    let dst_site = crate::machine_isa::compute_dst_site_id(st, dst_z, to_site);
                    last_tid = Some(st.instances[idx].type_id);
                    if src_z == ZONE_SOURCE && idx == (st.source_cursor as usize) {
                        st.source_cursor = st.source_cursor.saturating_add(1);
                    }
                    move_inst_direct_public(st, idx, dst_z, kmask);
                    st.instances[idx].site_id = dst_site;
                    taken += 1;
                    if src_z == dst_z {
                        break;
                    }
                }
                if let (Some(greg), Some(ltid)) = (set_group_reg_from_last, last_tid) {
                    if (greg as usize) < MAX_REGS && st.regs[greg as usize] < 0 {
                        let g = rule.spec.cards[ltid as usize].group;
                        if g >= 0 {
                            st.regs[greg as usize] = g as i32;
                            refresh_dynamic_attrs(rule, st);
                        }
                    }
                }
            }
            if let Some(piv_ref) = set_pivot_to {
                let p = resolve_seat_ref_public(rule, st, piv_ref);
                st.pivot_seat = p;
                st.current_seat = p;
            }
        }
        _ => crate::machine_isa::exec_keeper_v08_op(rule, st, op),
    }
}

pub fn exec_random_op(rule: &CompiledRule, st: &mut VmState, op: &RandomMicroOp) {
    let mut rng = state_rng(st, 0x24A1_D04E_5EE7_7711);
    match op {
        RandomMicroOp::RedealEpisode => {
            st.redeal_count = st.redeal_count.saturating_add(1);
            let mut rrng = crate::simd_ops::FastRng::from_seed(
                (st.step_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ ((st.redeal_count as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
            );
            for &(reg, val) in &rule.spec.setup.init_regs {
                if (reg as usize) < MAX_REGS {
                    st.regs[reg as usize] = val;
                }
            }
            deal_and_reset_zones_public(rule, st, &mut rrng);
        }
        RandomMicroOp::PermutePartitions {
            role_groups,
            pivot_public,
        } => {
            let n = st.num_seats as usize;
            let pub_all = st.public_mask_all();
            let mut perm: [usize; MAX_SEATS] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
            for i in (1..n).rev() {
                let j = rng.next_bounded(i + 1);
                perm.swap(i, j);
            }
            let pivot = perm[0] as u8;
            st.pivot_seat = pivot;
            st.current_seat = pivot;
            for (role_idx, &seat_usize) in perm[..n].iter().enumerate() {
                st.partition_group[seat_usize] = role_groups.get(role_idx).copied().unwrap_or(0);
                st.partition_known_mask[seat_usize] = if role_idx == 0 && *pivot_public {
                    pub_all
                } else {
                    1u16 << seat_usize
                };
            }
        }
        &RandomMicroOp::ShuffleBox { target_box } => {
            let (z, _) = resolve_box_addr(rule, st, target_box, None);
            let mut idxs = [0usize; MAX_CARDS];
            let mut len = 0usize;
            for idx in 0..(st.num_cards as usize) {
                if st.instances[idx].zone_id == z {
                    idxs[len] = idx;
                    len += 1;
                }
            }
            for i in (1..len).rev() {
                let j = rng.next_bounded(i + 1);
                st.instances.swap(idxs[i], idxs[j]);
            }
        }
        &RandomMicroOp::RollVar {
            seat,
            reg,
            min_val,
            max_val,
            vis,
        } => {
            let lo = min_val.min(max_val);
            let hi = min_val.max(max_val);
            let span = ((hi as i64 - lo as i64) + 1).max(1) as usize;
            let rolled = lo + (rng.next_bounded(span) as i32);
            if let Some(sr) = seat {
                let s = resolve_seat_ref_public(rule, st, sr);
                if (reg as usize) < MAX_SEAT_REGS {
                    st.seat_regs[s as usize][reg as usize] = rolled;
                    st.seat_reg_vis[s as usize][reg as usize] =
                        resolve_vis_mask(st, vis, Some(s), Some(s));
                }
            } else if (reg as usize) < MAX_REGS {
                st.regs[reg as usize] = rolled;
                st.reg_vis[reg as usize] = resolve_vis_mask(st, vis, None, None);
                if (rule.dyn_attr_regs_mask & (1u16 << reg)) != 0 {
                    refresh_dynamic_attrs(rule, st);
                }
            }
        }
        &RandomMicroOp::DrawBox {
            from_box,
            to_box,
            recycle_from_box,
            count,
            vis,
            out_last_type_var,
        } => {
            let cnt = crate::machine_isa::eval_var_operand(rule, st, count, None)
                .clamp(0, MAX_CARDS as i32) as usize;
            let (src_z, src_owner) = resolve_box_addr(rule, st, from_box, None);
            let (dst_z, dst_owner) = resolve_box_addr(rule, st, to_box, None);
            let kmask = resolve_vis_mask(st, vis, src_owner, dst_owner);
            let mut last_tid: Option<u8> = None;

            for _ in 0..cnt {
                let mut picked: Option<usize> = None;
                if src_z == ZONE_SOURCE && (st.source_cursor as usize) < (st.source_end as usize) {
                    let cur = st.source_cursor as usize;
                    st.source_cursor += 1;
                    if st.instances[cur].zone_id == ZONE_SOURCE {
                        picked = Some(cur);
                    }
                }
                if picked.is_none() {
                    if st.zone_totals[src_z as usize] == 0 {
                        if let Some(rbox) = recycle_from_box {
                            let (rz, _) = resolve_box_addr(rule, st, rbox, None);
                            if rz != src_z && st.zone_totals[rz as usize] > 0 {
                                let mut r_idxs = [0u16; MAX_CARDS];
                                let mut r_len = 0usize;
                                for idx in 0..(st.num_cards as usize) {
                                    if st.instances[idx].zone_id == rz {
                                        r_idxs[r_len] = idx as u16;
                                        r_len += 1;
                                    }
                                }
                                for i in (1..r_len).rev() {
                                    let j = rng.next_bounded(i + 1);
                                    r_idxs.swap(i, j);
                                }
                                for (ord, &iu16) in r_idxs[..r_len].iter().enumerate() {
                                    let idx = iu16 as usize;
                                    let bgrp = (st.instances[idx].back_group as usize).min(15);
                                    move_inst_direct_public(st, idx, src_z, 0);
                                    st.instances[idx].site_id = ord as u16;
                                    st.instances[idx].known_mask = 0;
                                    st.instances[idx].public_feasible = rule.back_domain_masks[bgrp];
                                }
                            }
                        }
                    }
                    let avail = st.zone_totals[src_z as usize] as usize;
                    if avail > 0 {
                        let nth = rng.next_bounded(avail);
                        let mut seen = 0usize;
                        for idx in 0..(st.num_cards as usize) {
                            if st.instances[idx].zone_id == src_z {
                                if seen == nth {
                                    picked = Some(idx);
                                    break;
                                }
                                seen += 1;
                            }
                        }
                    }
                }
                let Some(idx) = picked else {
                    break;
                };
                last_tid = Some(st.instances[idx].type_id);
                if src_z != dst_z {
                    let dst_site =
                        crate::machine_isa::compute_dst_site_id(st, dst_z, SiteSel::Any);
                    move_inst_direct_public(st, idx, dst_z, kmask);
                    st.instances[idx].site_id = dst_site;
                } else {
                    st.instances[idx].known_mask |= kmask;
                }
            }
            if let Some(out_var) = out_last_type_var {
                crate::machine_isa::write_var_dest(
                    rule,
                    st,
                    out_var,
                    last_tid.map_or(-1, |t| t as i32),
                    None,
                    None,
                );
            }
        }
    }
}
pub fn enter_player_select(
    rule: &CompiledRule,
    st: &mut VmState,
    mode: PlayerScheduleMode,
) {
    match mode {
        PlayerScheduleMode::Single(sr) => {
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = resolve_seat_ref_public(rule, st, sr);
        }
        PlayerScheduleMode::SimultaneousAll => {
            st.pending_mode = PendingMode::SimultaneousBarrier;
            st.barrier_pending_mask = st.active_mask;
            st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
        }
    }
}

fn collect_combos(
    cands: &[(u8, u8)],
    idx: usize,
    rem: u8,
    cur: &mut VmAction,
    cap: usize,
    out: &mut Vec<VmAction>,
) {
    if out.len() >= cap {
        return;
    }
    if rem == 0 {
        out.push(*cur);
        return;
    }
    if idx >= cands.len() {
        return;
    }
    let (tid, avail) = cands[idx];
    let max_take = avail.min(rem);
    for take in (0..=max_take).rev() {
        let saved = *cur;
        if take > 0 {
            cur.push_card(tid, take);
        }
        collect_combos(cands, idx + 1, rem - take, cur, cap, out);
        *cur = saved;
        if out.len() >= cap {
            return;
        }
    }
}

pub fn legal_actions_player_select(
    rule: &CompiledRule,
    st: &VmState,
    mode: PlayerScheduleMode,
    from_box: BoxAddr,
    selector: &ItemSelector,
    out: &mut Vec<VmAction>,
) {
    let actor = match mode {
        PlayerScheduleMode::Single(_) => st.current_seat,
        PlayerScheduleMode::SimultaneousAll => st.barrier_pending_mask.trailing_zeros() as u8,
    };
    let (src_z, _) = resolve_box_addr(rule, st, from_box, Some(actor));
    let hcounts = &st.zone_counts[src_z as usize];
    let forbid = selector
        .forbid_seat_mask_var
        .map(|_| st.seat_masks[actor as usize])
        .unwrap_or(0);

    let mut matching = [(0u8, 0u8); MAX_TYPES];
    let mut mlen = 0usize;
    for tid in 0..rule.num_types {
        let cnt = hcounts[tid];
        if cnt == 0 || (forbid & (1u128 << tid)) != 0 {
            continue;
        }
        let c = &rule.spec.cards[tid];
        if c.group >= 0 && c.group < 16 && (selector.groups_mask & (1u16 << c.group)) == 0 {
            continue;
        }
        if c.rank < selector.min_base_rank || c.rank > selector.max_base_rank {
            continue;
        }
        matching[mlen] = (tid as u8, cnt);
        mlen += 1;
    }

    if mlen == 0 {
        for tid in 0..rule.num_types {
            if hcounts[tid] > 0 {
                matching[mlen] = (tid as u8, hcounts[tid]);
                mlen += 1;
            }
        }
    }

    let filtered_len = match selector.extremum {
        SelectorExtremum::Any => mlen,
        SelectorExtremum::HighestEffRankNonWild | SelectorExtremum::LowestEffRankNonWild => {
            let highest = matches!(selector.extremum, SelectorExtremum::HighestEffRankNonWild);
            let has_non_wild = matching[..mlen]
                .iter()
                .any(|&(t, _)| (st.wild_mask & (1u128 << t)) == 0);
            let mut best = if highest { i16::MIN } else { i16::MAX };
            for &(t, _) in &matching[..mlen] {
                if has_non_wild && (st.wild_mask & (1u128 << t)) != 0 {
                    continue;
                }
                let r = st.eff_rank[t as usize];
                best = if highest { best.max(r) } else { best.min(r) };
            }
            let mut w = 0usize;
            for i in 0..mlen {
                let (t, c) = matching[i];
                if (!has_non_wild || (st.wild_mask & (1u128 << t)) == 0)
                    && st.eff_rank[t as usize] == best
                {
                    matching[w] = (t, c);
                    w += 1;
                }
            }
            w
        }
    };

    let total_avail: u16 = matching[..filtered_len].iter().map(|&(_, c)| c as u16).sum();
    let raw_min = eval_count_source(st, actor, selector.min_count);
    let raw_max = eval_count_source(st, actor, selector.max_count).max(raw_min);
    if total_avail == 0 {
        out.push(VmAction::empty(ActionOp::Pass, actor));
        return;
    }
    let eff_min = (raw_min as u16).min(total_avail) as u8;
    let eff_max = (raw_max as u16).min(total_avail).max(eff_min as u16) as u8;

    for need in eff_min..=eff_max {
        if need == 0 {
            out.push(VmAction::empty(ActionOp::Pass, actor));
        } else if need == 1 {
            for &(tid, _) in &matching[..filtered_len] {
                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                a.macro_bucket = 1;
                a.declared_key = st.eff_rank[tid as usize];
                a.push_card(tid, 1);
                out.push(a);
            }
        } else {
            let before = out.len();
            if selector.same_group {
                for g in 0..16i16 {
                    let mut gcands = [(0u8, 0u8); MAX_TYPES];
                    let mut glen = 0usize;
                    let mut gsum = 0u16;
                    for &(t, c) in &matching[..filtered_len] {
                        if rule.spec.cards[t as usize].group == g {
                            gcands[glen] = (t, c);
                            glen += 1;
                            gsum += c as u16;
                        }
                    }
                    if gsum >= (need as u16) {
                        let mut base = VmAction::empty(ActionOp::TransferCards, actor);
                        base.macro_bucket = need;
                        collect_combos(&gcands[..glen], 0, need, &mut base, before + 24, out);
                    }
                }
            }
            if out.len() == before {
                let mut base = VmAction::empty(ActionOp::TransferCards, actor);
                base.macro_bucket = need;
                collect_combos(&matching[..filtered_len], 0, need, &mut base, before + 24, out);
            }
        }
    }
    if out.is_empty() {
        out.push(VmAction::empty(ActionOp::Pass, actor));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_player_select(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    mode: PlayerScheduleMode,
    from_box: BoxAddr,
    to_box: BoxAddr,
    vis: BoxVisSpec,
    set_group_reg_from_last: Option<u8>,
    set_pivot_to: Option<SeatRef>,
    record_to_seat_mask_var: Option<u8>,
    next_pc: u8,
    mut ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    let actor = action.actor;
    let (src_z, src_owner) = resolve_box_addr(rule, st, from_box, Some(actor));
    let (dst_z, dst_owner) = resolve_box_addr(rule, st, to_box, Some(actor));
    let kmask = resolve_vis_mask(st, vis, src_owner, dst_owner);

    let mut last_tid: Option<u8> = None;
    for i in 0..(action.num_pairs as usize) {
        let (tid, cnt) = action.pairs[i];
        if cnt == 0 {
            continue;
        }
        last_tid = Some(tid);
        move_cards_by_type_public(st, src_z, dst_z, tid, cnt, kmask);
        if let Some(ev) = ev_cards.as_deref_mut() {
            ev.push((tid, cnt));
        }
        if record_to_seat_mask_var.is_some() {
            st.seat_masks[actor as usize] |= 1u128 << tid;
        }
    }

    if let (Some(greg), Some(ltid)) = (set_group_reg_from_last, last_tid) {
        if (greg as usize) < MAX_REGS && st.regs[greg as usize] < 0 {
            let g = rule.spec.cards[ltid as usize].group;
            if g >= 0 {
                st.regs[greg as usize] = g as i32;
                refresh_dynamic_attrs(rule, st);
            }
        }
    }
    if let Some(piv_ref) = set_pivot_to {
        let p = resolve_seat_ref_public(rule, st, piv_ref);
        st.pivot_seat = p;
        st.current_seat = p;
    }

    match mode {
        PlayerScheduleMode::Single(_) => {
            enter_block_public(rule, st, next_pc);
        }
        PlayerScheduleMode::SimultaneousAll => {
            st.barrier_pending_mask &= !(1u16 << actor);
        }
    }
}
