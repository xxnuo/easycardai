//! Pure Zero-Prior Extended Basic-Block Kernels (Part A):
//! `SecretPartitionAssign`, `Aux0Exchange`, and `TrickFollowLoop`.

use crate::compiler::CompiledRule;
use crate::ir::{SecretAssignMode, MAX_REGS, MAX_SEATS, MAX_TYPES};
use crate::machine::{
    enter_block_public, expose_zone_to_mask_public, move_cards_by_type_public,
    move_inst_direct_public, refresh_dynamic_attrs,
};
use crate::simd_ops::FastRng;
use crate::state::{
    zone_seat_private, ActionOp, MemPlaySlot, PendingMode, VmAction, VmState, MAX_SEAT_REGS,
    MEM_ACTIVE_SUBSET, ZONE_AUX0, ZONE_PUBLIC,
};

pub(crate) fn state_rng(st: &VmState, salt: u64) -> FastRng {
    let mut h = (st.step_count as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt);
    let lim = (st.num_cards as usize).min(12);
    for i in 0..lim {
        let inst = &st.instances[i];
        h ^= ((inst.type_id as u64) << ((i * 5) & 55))
            ^ ((inst.zone_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    }
    FastRng::from_seed(h)
}

pub fn exec_secret_partition_assign(
    rule: &CompiledRule,
    st: &mut VmState,
    mode: &SecretAssignMode,
) {
    let n = st.num_seats as usize;
    let pub_all = st.public_mask_all();

    match mode {
        SecretAssignMode::ByCardHolders {
            pivot_card,
            ally_card,
            solo_stake_scale,
        } => {
            let mut pivot = st.pivot_seat;
            for s in 0..st.num_seats {
                if st.zone_counts[zone_seat_private(s) as usize][*pivot_card as usize] > 0 {
                    pivot = s;
                    break;
                }
            }
            let mut ally = pivot;
            for s in 0..st.num_seats {
                if st.zone_counts[zone_seat_private(s) as usize][*ally_card as usize] > 0 {
                    ally = s;
                    break;
                }
            }
            st.pivot_seat = pivot;
            st.current_seat = pivot;
            for s in 0..n {
                if s as u8 == pivot {
                    st.partition_group[s] = 0;
                    st.partition_known_mask[s] = pub_all;
                } else if s as u8 == ally {
                    st.partition_group[s] = 0;
                    st.partition_known_mask[s] = 1u16 << s;
                } else {
                    st.partition_group[s] = 1;
                    st.partition_known_mask[s] = 1u16 << s;
                }
            }
            if ally == pivot && *solo_stake_scale > 1 {
                st.money.scale_global(&rule.spec.money, *solo_stake_scale);
            }
        }
        SecretAssignMode::ShuffledRoles {
            pivot_public,
            role_groups,
            pivot_init_seat_regs,
            other_init_seat_regs,
        } => {
            let mut rng = state_rng(st, 0x5EC2_E701_A551_6B00);
            let mut perm: [usize; MAX_SEATS] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
            for i in (1..n).rev() {
                let j = rng.next_bounded(i + 1);
                perm.swap(i, j);
            }
            let pivot = perm[0] as u8;
            st.pivot_seat = pivot;
            st.current_seat = pivot;
            st.turn_owner = pivot;

            for (role_idx, &seat_usize) in perm[..n].iter().enumerate() {
                st.partition_group[seat_usize] = role_groups[role_idx];
                st.partition_known_mask[seat_usize] = if role_idx == 0 && *pivot_public {
                    pub_all
                } else {
                    1u16 << seat_usize
                };
                let inits = if role_idx == 0 {
                    pivot_init_seat_regs
                } else {
                    other_init_seat_regs
                };
                for &(r, val) in inits {
                    if (r as usize) < MAX_SEAT_REGS {
                        st.seat_regs[seat_usize][r as usize] = val;
                    }
                }
            }
        }
    }
}

pub fn enter_aux0_exchange(st: &mut VmState) {
    let pivot = st.pivot_seat;
    let dst = zone_seat_private(pivot);
    let vis = 1u16 << pivot;
    for idx in 0..(st.num_cards as usize) {
        if st.instances[idx].zone_id == ZONE_AUX0 {
            move_inst_direct_public(st, idx, dst, vis);
        }
    }
    st.aux0_deposited = 0;
    st.pending_mode = PendingMode::Sequential;
    st.current_seat = pivot;
}

pub fn legal_actions_aux0_exchange(rule: &CompiledRule, st: &VmState, out: &mut Vec<VmAction>) {
    let actor = st.current_seat;
    let hz = zone_seat_private(actor) as usize;
    let mut pm = st.zone_presence[hz];
    while pm != 0 {
        let tid = pm.trailing_zeros() as u8;
        let mut a = VmAction::empty(ActionOp::TransferCards, actor);
        a.macro_bucket = 1;
        a.declared_key = st.eff_rank[tid as usize];
        a.push_card(tid, 1);
        out.push(a);
        pm &= pm - 1;
    }
    if out.is_empty() && rule.num_types > 0 {
        out.push(VmAction::empty(ActionOp::Pass, actor));
    }
}

pub fn step_aux0_exchange(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    deposit_count: u8,
    set_group_reg_from_last: Option<u8>,
    next_pc: u8,
    ev_cards: &mut Vec<(u8, u8)>,
) -> String {
    let actor = st.current_seat;
    if action.num_pairs > 0 {
        let (tid, cnt) = action.pairs[0];
        let take = cnt.max(1);
        move_cards_by_type_public(st, zone_seat_private(actor), ZONE_AUX0, tid, take, 1u16 << actor);
        ev_cards.push((tid, take));
        st.aux0_deposited = st.aux0_deposited.saturating_add(take);
        if st.aux0_deposited >= deposit_count {
            if let Some(greg) = set_group_reg_from_last {
                if (greg as usize) < MAX_REGS && st.regs[greg as usize] < 0 {
                    let g = rule.spec.cards[tid as usize].group;
                    if g >= 0 {
                        st.regs[greg as usize] = g as i32;
                        refresh_dynamic_attrs(rule, st);
                    }
                }
            }
            enter_block_public(rule, st, next_pc);
            return format!("Seat {} completed Aux0 deposit ({}/{})", actor, st.aux0_deposited, deposit_count);
        }
    } else {
        enter_block_public(rule, st, next_pc);
    }
    format!("Seat {} deposited card into Aux0 ({}/{})", actor, st.aux0_deposited, deposit_count)
}

pub fn enter_trick_follow(st: &mut VmState) {
    st.pending_mode = PendingMode::Sequential;
    st.trick_leader = st.pivot_seat;
    st.current_seat = st.pivot_seat;
    st.trick_plays_taken = 0;
    st.staging_score_acc = 0;
}

fn group_sorted_ranks(rule: &CompiledRule, st: &VmState, target_eff_group: i16) -> ([i16; 48], usize) {
    let mut ranks = [0i16; 48];
    let mut len = 0usize;
    for tid in 0..rule.num_types {
        if st.eff_group[tid] == target_eff_group {
            let er = st.eff_rank[tid];
            if let Err(pos) = ranks[..len].binary_search(&er) {
                if len < 48 {
                    ranks.copy_within(pos..len, pos + 1);
                    ranks[pos] = er;
                    len += 1;
                }
            }
        }
    }
    (ranks, len)
}

fn emit_group_pair_chains(
    rule: &CompiledRule,
    st: &VmState,
    actor: u8,
    hcounts: &[u8; MAX_TYPES],
    target_eff_group: i16,
    chain_len: u8,
    out: &mut Vec<VmAction>,
) {
    let l_usize = chain_len as usize;
    if l_usize < 2 {
        return;
    }
    let (granks, glen) = group_sorted_ranks(rule, st, target_eff_group);
    if glen < l_usize {
        return;
    }
    let mut pair_tid = [-1i16; 48];
    for tid in 0..rule.num_types {
        if hcounts[tid] >= 2 && st.eff_group[tid] == target_eff_group {
            if let Ok(r_idx) = granks[..glen].binary_search(&st.eff_rank[tid]) {
                if pair_tid[r_idx] < 0 {
                    pair_tid[r_idx] = tid as i16;
                }
            }
        }
    }
    for start in 0..=(glen - l_usize) {
        if (0..l_usize).all(|off| pair_tid[start + off] >= 0) {
            let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
            a.macro_bucket = 4;
            a.declared_tier = 2;
            a.declared_key = granks[start + l_usize - 1];
            a.param = chain_len as i16;
            for off in 0..l_usize {
                a.push_card(pair_tid[start + off] as u8, 2);
            }
            out.push(a);
        }
    }
}

pub fn legal_actions_trick_follow(
    rule: &CompiledRule,
    st: &VmState,
    trump_group: i16,
    out: &mut Vec<VmAction>,
) {
    let actor = st.current_seat;
    let hz = zone_seat_private(actor) as usize;
    let hcounts = &st.zone_counts[hz];
    let htotal = st.zone_totals[hz];
    if htotal == 0 {
        return;
    }

    if st.trick_plays_taken == 0 {
        let mut seen_groups = [0i16; 16];
        let mut ng = 0usize;
        for tid in 0..rule.num_types {
            let c = hcounts[tid];
            if c == 0 {
                continue;
            }
            let eg = st.eff_group[tid];
            if !seen_groups[..ng].contains(&eg) && ng < 16 {
                seen_groups[ng] = eg;
                ng += 1;
            }
            let mut a1 = VmAction::empty(ActionOp::EmitSubset, actor);
            a1.macro_bucket = 1;
            a1.declared_tier = 1;
            a1.declared_key = st.eff_rank[tid];
            a1.param = 1;
            a1.push_card(tid as u8, 1);
            out.push(a1);

            if c >= 2 {
                let mut a2 = VmAction::empty(ActionOp::EmitSubset, actor);
                a2.macro_bucket = 2;
                a2.declared_tier = 2;
                a2.declared_key = st.eff_rank[tid];
                a2.param = 1;
                a2.push_card(tid as u8, 2);
                out.push(a2);
            }
        }
        for &g in &seen_groups[..ng] {
            for clen in 2..=4u8 {
                if (clen as u16) * 2 <= htotal {
                    emit_group_pair_chains(rule, st, actor, hcounts, g, clen, out);
                }
            }
        }
        return;
    }

    let g_lead = st.trick_lead_group;
    let k_req = (st.trick_card_count as u16).min(htotal) as u8;
    let tup = st.trick_tuple_size;
    let clen = st.trick_chain_len;

    let mut avail_g = 0u8;
    let mut pairs_g = 0u8;
    let mut g_tids = [0u8; 64];
    let mut g_tids_len = 0usize;
    for tid in 0..rule.num_types {
        let c = hcounts[tid];
        if c > 0 && st.eff_group[tid] == g_lead {
            avail_g = avail_g.saturating_add(c);
            if c >= 2 {
                pairs_g = pairs_g.saturating_add(1);
            }
            if g_tids_len < 64 {
                g_tids[g_tids_len] = tid as u8;
                g_tids_len += 1;
            }
        }
    }

    if avail_g >= k_req {
        if k_req == 1 {
            for &tid in &g_tids[..g_tids_len] {
                let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                a.macro_bucket = 1;
                a.declared_tier = 1;
                a.declared_key = st.eff_rank[tid as usize];
                a.param = 1;
                a.push_card(tid, 1);
                out.push(a);
            }
        } else if tup == 2 && clen == 1 {
            if pairs_g >= 1 {
                for &tid in &g_tids[..g_tids_len] {
                    if hcounts[tid as usize] >= 2 {
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.macro_bucket = 2;
                        a.declared_tier = 2;
                        a.declared_key = st.eff_rank[tid as usize];
                        a.param = 1;
                        a.push_card(tid, 2);
                        out.push(a);
                    }
                }
            } else {
                for i in 0..g_tids_len {
                    for j in (i + 1)..g_tids_len {
                        if out.len() >= 20 {
                            break;
                        }
                        let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                        a.declared_key = -1;
                        a.push_card(g_tids[i], 1);
                        a.push_card(g_tids[j], 1);
                        out.push(a);
                    }
                }
            }
        } else {
            emit_group_pair_chains(rule, st, actor, hcounts, g_lead, clen, out);
            if out.is_empty() {
                let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                a.declared_key = -1;
                let mut rem = k_req;
                for &tid in &g_tids[..g_tids_len] {
                    if rem >= 2 && hcounts[tid as usize] >= 2 {
                        a.push_card(tid, 2);
                        rem -= 2;
                    }
                }
                for &tid in &g_tids[..g_tids_len] {
                    if rem == 0 {
                        break;
                    }
                    let left = if hcounts[tid as usize] >= 2 {
                        hcounts[tid as usize] - 2
                    } else {
                        hcounts[tid as usize]
                    };
                    if left > 0 {
                        let take = left.min(rem);
                        a.push_card(tid, take);
                        rem -= take;
                    }
                }
                if a.total_cards == k_req {
                    out.push(a);
                }
            }
        }
        return;
    }

    if avail_g > 0 {
        let mut base = VmAction::empty(ActionOp::EmitSubset, actor);
        base.declared_key = -1;
        for &tid in &g_tids[..g_tids_len] {
            base.push_card(tid, hcounts[tid as usize]);
        }
        emit_tactical_fillers(rule, st, hcounts, g_lead, base, k_req - avail_g, out);
        return;
    }

    if g_lead != trump_group {
        if k_req == 1 {
            for tid in 0..rule.num_types {
                if hcounts[tid] > 0 && st.eff_group[tid] == trump_group {
                    let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                    a.macro_bucket = 1;
                    a.declared_tier = 1;
                    a.declared_key = st.eff_rank[tid];
                    a.param = 1;
                    a.push_card(tid as u8, 1);
                    out.push(a);
                }
            }
        } else if tup == 2 && clen == 1 {
            for tid in 0..rule.num_types {
                if hcounts[tid] >= 2 && st.eff_group[tid] == trump_group {
                    let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                    a.macro_bucket = 2;
                    a.declared_tier = 2;
                    a.declared_key = st.eff_rank[tid];
                    a.param = 1;
                    a.push_card(tid as u8, 2);
                    out.push(a);
                }
            }
        } else if tup == 2 && clen >= 2 {
            emit_group_pair_chains(rule, st, actor, hcounts, trump_group, clen, out);
        }
    }

    if k_req == 1 {
        for tid in 0..rule.num_types {
            if hcounts[tid] > 0 && (g_lead == trump_group || st.eff_group[tid] != trump_group) {
                let mut a = VmAction::empty(ActionOp::EmitSubset, actor);
                a.declared_key = -1;
                a.push_card(tid as u8, 1);
                out.push(a);
            }
        }
    } else {
        let base = VmAction::empty(ActionOp::EmitSubset, actor);
        emit_tactical_fillers(rule, st, hcounts, g_lead, base, k_req, out);
    }
}

fn emit_tactical_fillers(
    rule: &CompiledRule,
    st: &VmState,
    hcounts: &[u8; MAX_TYPES],
    exclude_group: i16,
    base: VmAction,
    need: u8,
    out: &mut Vec<VmAction>,
) {
    let mut cands: Vec<usize> = (0..rule.num_types)
        .filter(|&t| hcounts[t] > 0 && st.eff_group[t] != exclude_group)
        .collect();
    cands.sort_unstable_by_key(|&t| (rule.spec.cards[t].score > 0, st.eff_rank[t]));
    let mut a_trash = base;
    let mut rem = need;
    for &t in &cands {
        if rem == 0 {
            break;
        }
        let take = hcounts[t].min(rem);
        a_trash.push_card(t as u8, take);
        rem -= take;
    }
    if a_trash.total_cards == base.total_cards + need {
        out.push(a_trash);
    }

    cands.sort_unstable_by_key(|&t| (-rule.spec.cards[t].score, st.eff_rank[t]));
    let mut a_pts = base;
    let mut rem2 = need;
    for &t in &cands {
        if rem2 == 0 {
            break;
        }
        let take = hcounts[t].min(rem2);
        a_pts.push_card(t as u8, take);
        rem2 -= take;
    }
    if a_pts.total_cards == base.total_cards + need && a_pts.pairs != a_trash.pairs {
        out.push(a_pts);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_trick_follow(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    trump_group: i16,
    aux0_mult_single: i32,
    aux0_mult_pair: i32,
    non_pivot_target_score: i32,
    score_step: i32,
    unit_stake: i64,
    ev_cards: &mut Vec<(u8, u8)>,
) -> String {
    let actor = st.current_seat;
    let pub_all = st.public_mask_all();
    let src = zone_seat_private(actor);

    let mut all_same_group = true;
    let mut play_grp = -1i16;
    for i in 0..(action.num_pairs as usize) {
        let (tid, cnt) = action.pairs[i];
        let g = st.eff_group[tid as usize];
        if i == 0 {
            play_grp = g;
        } else if g != play_grp {
            all_same_group = false;
        }
        st.staging_score_acc += (rule.spec.cards[tid as usize].score as i32) * (cnt as i32);
        move_cards_by_type_public(st, src, ZONE_PUBLIC, tid, cnt, pub_all);
        ev_cards.push((tid, cnt));
    }
    st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);

    if st.trick_plays_taken == 0 {
        st.trick_leader = actor;
        st.trick_lead_group = play_grp;
        st.trick_tuple_size = action.declared_tier.max(1);
        st.trick_chain_len = (action.param.max(1)) as u8;
        st.trick_card_count = action.total_cards;
        st.trick_best_seat = actor;
        st.trick_best_is_trump = play_grp == trump_group;
        st.trick_best_key = action.declared_key;
        st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
            occupied: true,
            owner_seat: actor,
            tier: st.trick_tuple_size,
            primary_key: action.declared_key,
            shape_sig: st.trick_chain_len as u32,
            lead_group: play_grp,
            card_count: action.total_cards,
            single_type_id: action.pairs[0].0,
        };
    } else if all_same_group
        && action.declared_tier == st.trick_tuple_size
        && (action.param as u8) == st.trick_chain_len
        && (play_grp == st.trick_lead_group || play_grp == trump_group)
    {
        let is_trump = play_grp == trump_group;
        if (is_trump && !st.trick_best_is_trump)
            || (is_trump == st.trick_best_is_trump && action.declared_key > st.trick_best_key)
        {
            st.trick_best_seat = actor;
            st.trick_best_is_trump = is_trump;
            st.trick_best_key = action.declared_key;
            st.mem_slots[MEM_ACTIVE_SUBSET].owner_seat = actor;
            st.mem_slots[MEM_ACTIVE_SUBSET].primary_key = action.declared_key;
        }
    }

    st.trick_plays_taken += 1;
    if st.trick_plays_taken < st.num_seats {
        st.current_seat = (actor + 1) % st.num_seats;
        return format!("Seat {} trick play ({}/{})", actor, st.trick_plays_taken, st.num_seats);
    }

    let winner = st.trick_best_seat;
    let pts_won = st.staging_score_acc;
    st.captured_scores[winner as usize] += pts_won;
    st.staging_score_acc = 0;
    st.trick_plays_taken = 0;
    st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();

    if (0..st.num_seats).any(|s| st.zone_totals[zone_seat_private(s) as usize] > 0) {
        st.trick_leader = winner;
        st.current_seat = winner;
        return format!("Seat {} won trick (+{} pts)", winner, pts_won);
    }

    expose_zone_to_mask_public(st, ZONE_AUX0, pub_all);
    let mut aux0_pts = 0i32;
    for tid in 0..rule.num_types {
        let c = st.zone_counts[ZONE_AUX0 as usize][tid];
        if c > 0 {
            aux0_pts += (rule.spec.cards[tid].score as i32) * (c as i32);
        }
    }
    let pivot_grp = st.partition_group[st.pivot_seat as usize];
    if aux0_pts > 0 && st.partition_group[winner as usize] != pivot_grp {
        let mult = if st.trick_tuple_size >= 2 {
            aux0_mult_pair * (st.trick_chain_len.max(1) as i32)
        } else {
            aux0_mult_single
        };
        st.captured_scores[winner as usize] += aux0_pts * mult;
    }

    let non_pivot_total: i32 = (0..(st.num_seats as usize))
        .filter(|&s| st.partition_group[s] != pivot_grp)
        .map(|s| st.captured_scores[s])
        .sum();
    let step_div = score_step.max(1);
    let (pivot_won, levels) = if non_pivot_total >= non_pivot_target_score {
        (false, 1 + (non_pivot_total - non_pivot_target_score) / step_div)
    } else {
        let bonus = i32::from(non_pivot_total == 0);
        (true, 1 + bonus + (non_pivot_target_score - 1 - non_pivot_total).max(0) / step_div)
    };
    let win_grp = if pivot_won {
        pivot_grp
    } else {
        (0..(st.num_seats as usize))
            .map(|s| st.partition_group[s])
            .find(|&g| g != pivot_grp)
            .unwrap_or(1)
    };
    st.winning_group = win_grp as i8;

    let stake = unit_stake
        .saturating_mul(levels.max(1) as i64)
        .saturating_mul(st.money.global_mult as i64);
    let mut owed = [[0i64; MAX_SEATS]; MAX_SEATS];
    let (mut winners, mut losers) = (Vec::new(), Vec::new());
    for s in 0..(st.num_seats as usize) {
        if st.partition_group[s] == win_grp {
            winners.push(s);
        } else {
            losers.push(s);
        }
    }
    if !winners.is_empty() {
        for (i, l) in losers.into_iter().enumerate() {
            owed[l][winners[i % winners.len()]] = stake;
        }
    }
    st.money.transfer_matrix(&rule.spec.money, &owed);
    st.pending_mode = PendingMode::Terminal;
    format!("Final trick Seat {} | non-pivot score={} -> group {} wins ({}x)", winner, non_pivot_total, win_grp, levels)
}
