//! Pure Zero-Prior VPU Group-Follow & Trick-Round Kernel Helpers
//! (invoked by `KeeperMicroOp::{ResetTrickRound, CompleteTrickRound, SettleMatrix}` & `YieldDomain::VpuGroupTrickPlay`).

use crate::compiler::CompiledRule;
use crate::ir::{MAX_SEATS, MAX_TYPES};
use crate::machine::{expose_zone_to_mask_public, move_cards_by_type_public};
use crate::simd_ops::FastRng;
use crate::state::{
    zone_seat_private, ActionOp, MemPlaySlot, VmAction, VmState, MEM_ACTIVE_SUBSET, ZONE_AUX0,
    ZONE_PUBLIC,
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

pub fn reset_trick_round(st: &mut VmState, set_leader_to_pivot: bool) {
    if set_leader_to_pivot {
        st.trick_leader = st.pivot_seat;
        st.current_seat = st.pivot_seat;
    }
    st.trick_plays_taken = 0;
    st.staging_score_acc = 0;
    st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
}

pub fn complete_trick_round(st: &mut VmState) {
    let winner = st.trick_best_seat;
    st.captured_scores[winner as usize] += st.staging_score_acc;
    st.staging_score_acc = 0;
    st.trick_plays_taken = 0;
    st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
    st.trick_leader = winner;
    st.current_seat = winner;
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
    dominant_group: i16,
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

    if g_lead != dominant_group {
        if k_req == 1 {
            for tid in 0..rule.num_types {
                if hcounts[tid] > 0 && st.eff_group[tid] == dominant_group {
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
                if hcounts[tid] >= 2 && st.eff_group[tid] == dominant_group {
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
            emit_group_pair_chains(rule, st, actor, hcounts, dominant_group, clen, out);
        }
    }

    if k_req == 1 {
        for tid in 0..rule.num_types {
            if hcounts[tid] > 0 && (g_lead == dominant_group || st.eff_group[tid] != dominant_group) {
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

#[inline]
pub fn apply_vpu_group_trick_play(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    dominant_group: i16,
    mut ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    let actor = action.actor;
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
        if let Some(ev) = ev_cards.as_deref_mut() {
            ev.push((tid, cnt));
        }
    }
    st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);

    if st.trick_plays_taken == 0 {
        st.trick_leader = actor;
        st.trick_lead_group = play_grp;
        st.trick_tuple_size = action.declared_tier.max(1);
        st.trick_chain_len = (action.param.max(1)) as u8;
        st.trick_card_count = action.total_cards;
        st.trick_best_seat = actor;
        st.trick_best_is_dom = play_grp == dominant_group;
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
        && (play_grp == st.trick_lead_group || play_grp == dominant_group)
    {
        let is_dom = play_grp == dominant_group;
        if (is_dom && !st.trick_best_is_dom)
            || (is_dom == st.trick_best_is_dom && action.declared_key > st.trick_best_key)
        {
            st.trick_best_seat = actor;
            st.trick_best_is_dom = is_dom;
            st.trick_best_key = action.declared_key;
            st.mem_slots[MEM_ACTIVE_SUBSET].owner_seat = actor;
            st.mem_slots[MEM_ACTIVE_SUBSET].primary_key = action.declared_key;
        }
    }

    st.trick_plays_taken += 1;
}

pub fn settle_captured_trick_scores(
    rule: &CompiledRule,
    st: &mut VmState,
    aux0_mult_single: i32,
    aux0_mult_pair: i32,
    non_pivot_target_score: i32,
    score_step: i32,
    unit_stake: i64,
) {
    let pub_all = st.public_mask_all();
    expose_zone_to_mask_public(st, ZONE_AUX0, pub_all);
    let mut aux0_pts = 0i32;
    for tid in 0..rule.num_types {
        let c = st.zone_counts[ZONE_AUX0 as usize][tid];
        if c > 0 {
            aux0_pts += (rule.spec.cards[tid].score as i32) * (c as i32);
        }
    }
    let winner = st.trick_best_seat;
    let pivot_grp = st.partition_group[st.pivot_seat as usize];
    if aux0_pts > 0 && st.partition_group[winner as usize] != pivot_grp {
        let mult = if st.trick_tuple_size >= 2 {
            aux0_mult_pair * (st.trick_chain_len.max(1) as i32)
        } else {
            aux0_mult_single
        };
        st.captured_scores[winner as usize] += aux0_pts * mult.max(1);
    }

    let mut non_pivot_pts = 0i32;
    let mut non_pivot_grp = 1u8;
    for s in 0..(st.num_seats as usize) {
        if st.partition_group[s] != pivot_grp {
            non_pivot_pts += st.captured_scores[s];
            non_pivot_grp = st.partition_group[s];
        }
    }

    let step = score_step.max(1);
    let (win_grp, levels) = if non_pivot_pts >= non_pivot_target_score {
        (non_pivot_grp, 1 + (non_pivot_pts - non_pivot_target_score) / step)
    } else {
        let diff = non_pivot_target_score - non_pivot_pts;
        let lv = if non_pivot_pts == 0 { 3 } else { 1 + (diff - 1) / step };
        (pivot_grp, lv)
    };
    st.winning_group = win_grp as i8;

    let stake = unit_stake
        .saturating_mul(levels.max(1) as i64)
        .saturating_mul(st.money.global_mult.max(1) as i64);
    let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
    let mut winners = [0usize; MAX_SEATS];
    let mut losers = [0usize; MAX_SEATS];
    let (mut nw, mut nl) = (0usize, 0usize);
    let mut win_mask = 0u16;
    for s in 0..(st.num_seats as usize) {
        if st.partition_group[s] == win_grp {
            winners[nw] = s;
            nw += 1;
            win_mask |= 1u16 << s;
        } else {
            losers[nl] = s;
            nl += 1;
        }
    }
    if nw > 0 {
        if nw == nl {
            for i in 0..nl {
                mat[losers[i]][winners[i]] = stake;
            }
        } else {
            let each = (stake / (nw as i64)).max(1);
            for &l in &losers[..nl] {
                for &w in &winners[..nw] {
                    mat[l][w] = each;
                }
            }
        }
    }
    st.money.transfer_matrix(&rule.spec.money, &mat);
    st.money.award_pot(win_mask);
}
