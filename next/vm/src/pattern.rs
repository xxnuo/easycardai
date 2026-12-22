//! First-Class `Pattern` Object:
//! 1. `generate_climbing_actions` — forward legal move enumeration with dynamic `eff_power` & `wild_mask`
//! 2. `parse_played_cards` — reverse physical-card-to-action parser & wildcard disambiguator (for live trackers)
//! 3. `matches_any_partition_win` & `is_ready_hand` — O(1 us) winning hand & tenpai ready-hand solver

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::simd_ops::mask_counts_ge;
use crate::state::{ActionKind, MemPlaySlot, VmAction};

#[inline(always)]
pub const fn encode_shape_sig(meld_id: u8, len: u8, count_per_step: u8, wing: WingSpec) -> u32 {
    ((meld_id as u32) << 24)
        | ((len as u32) << 16)
        | ((count_per_step as u32) << 8)
        | (wing as u32)
}

/// Forward enumerator: generates all legal `PlaySubset` (and optional `Pass`) actions from `hand_counts`
/// using the current state's dynamic `eff_of_type` and `wild_mask`.
#[allow(clippy::too_many_arguments)]
pub fn generate_climbing_actions(
    rule: &CompiledRule,
    actor: u8,
    hand_counts: &[u8; MAX_TYPES],
    hand_total: u16,
    eff_of_type: &[i16; MAX_TYPES],
    wild_mask: u128,
    target: Option<&MemPlaySlot>,
    allow_pass: bool,
    out: &mut Vec<VmAction>,
) {
    out.clear();
    if hand_total == 0 {
        return;
    }

    if let Some(t) = target {
        if t.occupied && allow_pass {
            out.push(VmAction::empty(ActionKind::Pass, actor));
        }
    }
    let active_target = target.filter(|t| t.occupied);
    let present_mask = mask_counts_ge(hand_counts, 1);

    // Collect available wildcard types and total wildcard budget in hand.
    let mut wild_types = [(0u8, 0u8); 8];
    let mut num_wild_types = 0usize;
    let mut wild_total = 0u8;
    let mut wm = wild_mask & present_mask;
    while wm != 0 {
        let tid = wm.trailing_zeros() as usize;
        let c = hand_counts[tid];
        if c > 0 && num_wild_types < 8 {
            wild_types[num_wild_types] = (tid as u8, c);
            num_wild_types += 1;
            wild_total = wild_total.saturating_add(c);
        }
        wm &= wm - 1;
    }

    // Distinct effective powers sorted ascending
    let mut power_levels = [0i16; 32];
    let mut num_powers = 0usize;
    for &ep in &eff_of_type[..rule.num_types] {
        if let Err(pos) = power_levels[..num_powers].binary_search(&ep) {
            if num_powers < 32 {
                power_levels.copy_within(pos..num_powers, pos + 1);
                power_levels[pos] = ep;
                num_powers += 1;
            }
        }
    }

    let mut nonwild_by_p = [0u8; 32];
    let mut all_by_p = [0u8; 32];
    let mut p_types_nonwild = [[0u8; 8]; 32];
    let mut p_types_nonwild_len = [0u8; 32];
    let mut p_types_all = [[0u8; 8]; 32];
    let mut p_types_all_len = [0u8; 32];

    let mut pm = present_mask;
    while pm != 0 {
        let tid = pm.trailing_zeros() as usize;
        let c = hand_counts[tid];
        let ep = eff_of_type[tid];
        if let Ok(p_idx) = power_levels[..num_powers].binary_search(&ep) {
            all_by_p[p_idx] = all_by_p[p_idx].saturating_add(c);
            let al = p_types_all_len[p_idx] as usize;
            if al < 8 {
                p_types_all[p_idx][al] = tid as u8;
                p_types_all_len[p_idx] += 1;
            }
            if (wild_mask & (1u128 << tid)) == 0 {
                nonwild_by_p[p_idx] = nonwild_by_p[p_idx].saturating_add(c);
                let nl = p_types_nonwild_len[p_idx] as usize;
                if nl < 8 {
                    p_types_nonwild[p_idx][nl] = tid as u8;
                    p_types_nonwild_len[p_idx] += 1;
                }
            }
        }
        pm &= pm - 1;
    }

    for meld in &rule.spec.subset_melds {
        match &meld.kind {
            SubsetMeldKind::ExactTypeCounts { required } => {
                if let Some(t) = active_target {
                    if meld.tier < t.tier || (meld.tier == t.tier && (i16::MAX <= t.primary_key)) {
                        continue;
                    }
                }
                let mut ok = true;
                let mut act = VmAction::empty(ActionKind::PlaySubset, actor);
                act.macro_bucket = meld.macro_bucket;
                act.declared_tier = meld.tier;
                act.declared_key = i16::MAX;
                act.declared_shape =
                    encode_shape_sig(meld.id, 1, required.len() as u8, WingSpec::None);
                for &(tid, req_c) in required {
                    if hand_counts[tid as usize] < req_c {
                        ok = false;
                        break;
                    }
                    act.push_card(tid, req_c);
                }
                if ok {
                    out.push(act);
                }
            }

            SubsetMeldKind::ScaledMultiplicityBomb {
                min_count,
                max_count,
                max_power_allowed,
                tier_base,
                tier_step,
                allow_wild,
                wild_tier_penalty,
            } => {
                for p_idx in 0..num_powers {
                    let ep = power_levels[p_idx];
                    if ep > *max_power_allowed {
                        continue;
                    }
                    let nw = nonwild_by_p[p_idx];
                    let max_here = if *allow_wild {
                        if nw == 0 {
                            all_by_p[p_idx]
                        } else {
                            nw.saturating_add(wild_total)
                        }
                    } else {
                        all_by_p[p_idx]
                    };
                    let hi = max_here.min(*max_count);
                    if hi < *min_count {
                        continue;
                    }
                    for cnt in *min_count..=hi {
                        let used_wild = if *allow_wild && cnt > nw {
                            let wild_at_this_p = all_by_p[p_idx].saturating_sub(nw);
                            let external_wild_avail = wild_total.saturating_sub(wild_at_this_p);
                            let total_avail = all_by_p[p_idx].saturating_add(external_wild_avail);
                            if cnt > total_avail {
                                continue;
                            }
                            cnt.saturating_sub(all_by_p[p_idx])
                        } else {
                            if cnt > all_by_p[p_idx] {
                                continue;
                            }
                            0
                        };

                        let raw_tier =
                            tier_base.saturating_add((cnt - *min_count).saturating_mul(*tier_step));
                        let eff_tier = if used_wild > 0 {
                            raw_tier.saturating_sub(*wild_tier_penalty).max(1)
                        } else {
                            raw_tier
                        };
                        let shape_sig = encode_shape_sig(meld.id, 1, cnt, WingSpec::None);

                        if let Some(t) = active_target {
                            if eff_tier < t.tier || (eff_tier == t.tier && ep <= t.primary_key) {
                                continue;
                            }
                        }

                        let mut act = VmAction::empty(ActionKind::PlaySubset, actor);
                        act.macro_bucket = meld.macro_bucket;
                        act.declared_tier = eff_tier;
                        act.declared_key = ep;
                        act.declared_shape = shape_sig;

                        let mut need = cnt - used_wild;
                        for k in 0..(p_types_all_len[p_idx] as usize) {
                            if need == 0 {
                                break;
                            }
                            let tid = p_types_all[p_idx][k];
                            let take = hand_counts[tid as usize].min(need);
                            act.push_card(tid, take);
                            need -= take;
                        }
                        if used_wild > 0 {
                            let mut w_need = used_wild;
                            for &(wtid, wc) in &wild_types[..num_wild_types] {
                                if w_need == 0 {
                                    break;
                                }
                                if eff_of_type[wtid as usize] == ep {
                                    continue;
                                }
                                let take = wc.min(w_need);
                                act.push_card(wtid, take);
                                w_need -= take;
                            }
                        }
                        if act.total_cards == cnt {
                            out.push(act);
                        }
                    }
                }
            }

            SubsetMeldKind::Run {
                len_min,
                len_max,
                count_per_step,
                step_delta,
                use_seq_coords,
                max_power_allowed,
                same_suit,
                allow_wild,
                pure_no_wild_only,
                wing,
            } => {
                if let Some(t) = active_target {
                    if meld.tier < t.tier {
                        continue;
                    }
                }
                let can_use_wild = *allow_wild && !*pure_no_wild_only && wild_total > 0;

                if *step_delta == 0 {
                    let shape_sig = encode_shape_sig(meld.id, 1, *count_per_step, *wing);
                    if let Some(t) = active_target {
                        if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                            continue;
                        }
                    }

                    for p_idx in 0..num_powers {
                        let ep = power_levels[p_idx];
                        if ep > *max_power_allowed {
                            continue;
                        }
                        if let Some(t) = active_target {
                            if meld.tier == t.tier && ep <= t.primary_key {
                                continue;
                            }
                        }

                        let wild_at_p = all_by_p[p_idx].saturating_sub(nonwild_by_p[p_idx]);
                        let ext_wild = if can_use_wild {
                            wild_total.saturating_sub(wild_at_p)
                        } else {
                            0
                        };
                        let avail = if *pure_no_wild_only {
                            nonwild_by_p[p_idx]
                        } else {
                            all_by_p[p_idx].saturating_add(ext_wild)
                        };
                        if avail < *count_per_step {
                            continue;
                        }

                        let mut base_act = VmAction::empty(ActionKind::PlaySubset, actor);
                        base_act.macro_bucket = meld.macro_bucket;
                        base_act.declared_tier = meld.tier;
                        base_act.declared_key = ep;
                        base_act.declared_shape = shape_sig;

                        let mut need = *count_per_step;
                        for k in 0..(p_types_nonwild_len[p_idx] as usize) {
                            if need == 0 {
                                break;
                            }
                            let tid = p_types_nonwild[p_idx][k];
                            let take = hand_counts[tid as usize].min(need);
                            base_act.push_card(tid, take);
                            need -= take;
                        }
                        if !*pure_no_wild_only && need > 0 {
                            for k in 0..(p_types_all_len[p_idx] as usize) {
                                if need == 0 {
                                    break;
                                }
                                let tid = p_types_all[p_idx][k];
                                if (wild_mask & (1u128 << tid)) != 0 {
                                    let take = hand_counts[tid as usize].min(need);
                                    base_act.push_card(tid, take);
                                    need -= take;
                                }
                            }
                        }
                        if can_use_wild && need > 0 {
                            for &(wtid, wc) in &wild_types[..num_wild_types] {
                                if need == 0 {
                                    break;
                                }
                                if eff_of_type[wtid as usize] == ep {
                                    continue;
                                }
                                let take = wc.min(need);
                                base_act.push_card(wtid, take);
                                need -= take;
                            }
                        }
                        if base_act.total_cards != *count_per_step {
                            continue;
                        }

                        attach_wings_and_emit(
                            base_act,
                            *wing,
                            1,
                            hand_counts,
                            hand_total,
                            eff_of_type,
                            &power_levels[..num_powers],
                            if can_use_wild { wild_mask } else { 0 },
                            out,
                        );
                    }
                } else if *use_seq_coords {
                    let num_suit_views = if *same_suit {
                        rule.distinct_suits.len()
                    } else {
                        1
                    };

                    for s_view in 0..num_suit_views {
                        let coord_table = if *same_suit {
                            &rule.suit_seq_mask[s_view]
                        } else {
                            &rule.any_seq_mask
                        };

                        for len in *len_min..=*len_max {
                            let shape_sig =
                                encode_shape_sig(meld.id, len, *count_per_step, *wing);
                            if let Some(t) = active_target {
                                if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                                    continue;
                                }
                            }

                            let max_start = 15usize.saturating_sub(len as usize);
                            for start_c in 1..=max_start {
                                let end_c = (start_c + len as usize - 1) as i16;
                                if end_c > *max_power_allowed {
                                    continue;
                                }
                                if let Some(t) = active_target {
                                    if meld.tier == t.tier && end_c <= t.primary_key {
                                        continue;
                                    }
                                }

                                let mut used_counts = [0u8; MAX_TYPES];
                                let mut deficit = 0u8;
                                let mut possible = true;
                                let mut base_act = VmAction::empty(ActionKind::PlaySubset, actor);
                                base_act.macro_bucket = meld.macro_bucket;
                                base_act.declared_tier = meld.tier;
                                base_act.declared_key = end_c;
                                base_act.declared_shape = shape_sig;

                                for sc in start_c..(start_c + len as usize) {
                                    let mut cand_mask =
                                        coord_table[sc] & present_mask & !wild_mask;
                                    let mut need = *count_per_step;
                                    while cand_mask != 0 && need > 0 {
                                        let tid = cand_mask.trailing_zeros() as usize;
                                        let rem = hand_counts[tid].saturating_sub(used_counts[tid]);
                                        if rem > 0 {
                                            let take = rem.min(need);
                                            used_counts[tid] += take;
                                            base_act.push_card(tid as u8, take);
                                            need -= take;
                                        }
                                        cand_mask &= cand_mask - 1;
                                    }
                                    if need > 0 && !*pure_no_wild_only {
                                        let mut in_wild =
                                            coord_table[sc] & present_mask & wild_mask;
                                        while in_wild != 0 && need > 0 {
                                            let tid = in_wild.trailing_zeros() as usize;
                                            let rem =
                                                hand_counts[tid].saturating_sub(used_counts[tid]);
                                            if rem > 0 {
                                                let take = rem.min(need);
                                                used_counts[tid] += take;
                                                base_act.push_card(tid as u8, take);
                                                need -= take;
                                            }
                                            in_wild &= in_wild - 1;
                                        }
                                    }
                                    if need > 0 {
                                        if !can_use_wild {
                                            possible = false;
                                            break;
                                        }
                                        deficit = deficit.saturating_add(need);
                                    }
                                }

                                if !possible {
                                    continue;
                                }
                                if deficit > 0 {
                                    let mut w_need = deficit;
                                    for &(wtid, wc) in &wild_types[..num_wild_types] {
                                        if w_need == 0 {
                                            break;
                                        }
                                        let rem = wc.saturating_sub(used_counts[wtid as usize]);
                                        if rem > 0 {
                                            let take = rem.min(w_need);
                                            used_counts[wtid as usize] += take;
                                            base_act.push_card(wtid, take);
                                            w_need -= take;
                                        }
                                    }
                                    if w_need > 0 {
                                        continue;
                                    }
                                }

                                attach_wings_and_emit(
                                    base_act,
                                    *wing,
                                    len,
                                    hand_counts,
                                    hand_total,
                                    eff_of_type,
                                    &power_levels[..num_powers],
                                    if can_use_wild { wild_mask } else { 0 },
                                    out,
                                );
                            }
                        }
                    }
                } else {
                    for len in *len_min..=*len_max {
                        let shape_sig = encode_shape_sig(meld.id, len, *count_per_step, *wing);
                        if let Some(t) = active_target {
                            if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                                continue;
                            }
                        }
                        if num_powers == 0 {
                            continue;
                        }
                        let min_ep = rule.distinct_base_powers[0];
                        let max_ep = (*max_power_allowed)
                            .min(*rule.distinct_base_powers.last().unwrap_or(&0));
                        let max_start = max_ep - (len as i16 - 1);
                        if max_start < min_ep {
                            continue;
                        }

                        for start_ep in min_ep..=max_start {
                            let end_ep = start_ep + (len as i16 - 1);
                            if let Some(t) = active_target {
                                if meld.tier == t.tier && end_ep <= t.primary_key {
                                    continue;
                                }
                            }

                            let mut used_counts = [0u8; MAX_TYPES];
                            let mut deficit = 0u8;
                            let mut possible = true;
                            let mut base_act = VmAction::empty(ActionKind::PlaySubset, actor);
                            base_act.macro_bucket = meld.macro_bucket;
                            base_act.declared_tier = meld.tier;
                            base_act.declared_key = end_ep;
                            base_act.declared_shape = shape_sig;

                            for ep in start_ep..=end_ep {
                                let mut need = *count_per_step;
                                if let Ok(p_idx) = power_levels[..num_powers].binary_search(&ep) {
                                    for k in 0..(p_types_nonwild_len[p_idx] as usize) {
                                        if need == 0 {
                                            break;
                                        }
                                        let tid = p_types_nonwild[p_idx][k] as usize;
                                        let rem = hand_counts[tid] - used_counts[tid];
                                        let take = rem.min(need);
                                        used_counts[tid] += take;
                                        base_act.push_card(tid as u8, take);
                                        need -= take;
                                    }
                                }
                                if need > 0 {
                                    if !can_use_wild {
                                        possible = false;
                                        break;
                                    }
                                    deficit = deficit.saturating_add(need);
                                }
                            }
                            if !possible {
                                continue;
                            }
                            if deficit > 0 {
                                let mut w_need = deficit;
                                for &(wtid, wc) in &wild_types[..num_wild_types] {
                                    if w_need == 0 {
                                        break;
                                    }
                                    let rem = wc.saturating_sub(used_counts[wtid as usize]);
                                    if rem > 0 {
                                        let take = rem.min(w_need);
                                        used_counts[wtid as usize] += take;
                                        base_act.push_card(wtid, take);
                                        w_need -= take;
                                    }
                                }
                                if w_need > 0 {
                                    continue;
                                }
                            }

                            attach_wings_and_emit(
                                base_act,
                                *wing,
                                len,
                                hand_counts,
                                hand_total,
                                eff_of_type,
                                &power_levels[..num_powers],
                                if can_use_wild { wild_mask } else { 0 },
                                out,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attach_wings_and_emit(
    base_act: VmAction,
    wing: WingSpec,
    group_len: u8,
    hand_counts: &[u8; MAX_TYPES],
    hand_total: u16,
    eff_of_type: &[i16; MAX_TYPES],
    power_levels: &[i16],
    wild_mask_for_wings: u128,
    out: &mut Vec<VmAction>,
) {
    if wing == WingSpec::None {
        out.push(base_act);
        return;
    }

    let (wing_slots, wing_mult) = match wing {
        WingSpec::None => return,
        WingSpec::SinglePerGroup => (group_len as usize, 1u8),
        WingSpec::TwoSinglesForOneGroup => (2usize, 1u8),
        WingSpec::PairPerGroup => (group_len as usize, 2u8),
        WingSpec::TwoPairsForOneGroup => (2usize, 2u8),
    };

    let needed_wing_cards = (wing_slots as u16) * (wing_mult as u16);
    if (base_act.total_cards as u16) + needed_wing_cards > hand_total {
        return;
    }

    let mut rem = *hand_counts;
    let mut main_powers_mask = 0u64;
    for i in 0..(base_act.num_pairs as usize) {
        let (tid, c) = base_act.pairs[i];
        rem[tid as usize] = rem[tid as usize].saturating_sub(c);
        // Only exclude non-wild power or primary declared key so leftover wildcards don't block their rank unnecessarily
        if (wild_mask_for_wings & (1u128 << tid)) == 0 {
            if let Ok(p_idx) = power_levels.binary_search(&eff_of_type[tid as usize]) {
                main_powers_mask |= 1u64 << p_idx;
            }
        }
    }
    if let Ok(main_p_idx) = power_levels.binary_search(&base_act.declared_key) {
        main_powers_mask |= 1u64 << main_p_idx;
    }

    let mut rem_wild_list = [(0u8, 0u8); 8];
    let mut rem_wild_len = 0usize;
    let mut rem_wild_total = 0u8;
    if wild_mask_for_wings != 0 && wing_mult >= 2 {
        let mut wm = wild_mask_for_wings;
        while wm != 0 {
            let tid = wm.trailing_zeros() as usize;
            if rem[tid] > 0 && rem_wild_len < 8 {
                rem_wild_list[rem_wild_len] = (tid as u8, rem[tid]);
                rem_wild_len += 1;
                rem_wild_total = rem_wild_total.saturating_add(rem[tid]);
            }
            wm &= wm - 1;
        }
    }

    let mut cand_first_tid = [[0u8; 4]; 32];
    let mut cand_tid_len = [0u8; 32];
    let mut cand_avail = [0u8; 32];
    let mut num_cands = 0usize;

    for (p_idx, &ep) in power_levels.iter().enumerate() {
        if (main_powers_mask & (1u64 << p_idx)) != 0 {
            continue;
        }
        let mut sum_c = 0u8;
        let mut tids = [0u8; 4];
        let mut tlen = 0usize;
        for (tid, &rc) in rem.iter().enumerate() {
            if rc > 0 && eff_of_type[tid] == ep && (wild_mask_for_wings & (1u128 << tid)) == 0 {
                sum_c = sum_c.saturating_add(rc);
                if tlen < 4 {
                    tids[tlen] = tid as u8;
                    tlen += 1;
                }
            }
        }
        if sum_c > 0 && sum_c.saturating_add(rem_wild_total) >= wing_mult && num_cands < 32 {
            cand_first_tid[num_cands] = tids;
            cand_tid_len[num_cands] = tlen as u8;
            cand_avail[num_cands] = sum_c;
            num_cands += 1;
        }
    }

    if num_cands < wing_slots {
        return;
    }

    let mut idxs = [0usize; 8];
    for (i, slot) in idxs.iter_mut().enumerate().take(wing_slots) {
        *slot = i;
    }
    let mut emitted_for_base = 0usize;
    let emit_cap = if wing_slots <= 2 { 64 } else { 16 };

    loop {
        let mut act = base_act;
        let mut ok = true;
        let mut wild_used = [0u8; 8];

        for &c_i in &idxs[..wing_slots] {
            let mut need = wing_mult;
            let mut avail_here = cand_avail[c_i];
            for k in 0..(cand_tid_len[c_i] as usize) {
                if need == 0 || avail_here == 0 {
                    break;
                }
                let tid = cand_first_tid[c_i][k];
                let take = rem[tid as usize].min(need);
                act.push_card(tid, take);
                need -= take;
                avail_here = avail_here.saturating_sub(take);
            }
            if need > 0 {
                for w_i in 0..rem_wild_len {
                    if need == 0 {
                        break;
                    }
                    let (wtid, wtot) = rem_wild_list[w_i];
                    let wrem = wtot.saturating_sub(wild_used[w_i]);
                    if wrem > 0 {
                        let take = wrem.min(need);
                        wild_used[w_i] += take;
                        act.push_card(wtid, take);
                        need -= take;
                    }
                }
            }
            if need > 0 {
                ok = false;
                break;
            }
        }
        if ok {
            out.push(act);
            emitted_for_base += 1;
            if emitted_for_base >= emit_cap {
                break;
            }
        }

        let mut pos = wing_slots;
        while pos > 0 {
            pos -= 1;
            if idxs[pos] + (wing_slots - pos) < num_cands {
                idxs[pos] += 1;
                for j in (pos + 1)..wing_slots {
                    idxs[j] = idxs[j - 1] + 1;
                }
                break;
            }
            if pos == 0 {
                return;
            }
        }
    }
}

/// Reverse physical-card-to-action parser & wildcard disambiguator (`Live Tracker Validator`).
/// Given exact physical cards `(type_id, count)` played on the table, returns all legal `VmAction`
/// interpretations that consume the exact multiset (sorted highest `(declared_tier, declared_key)` first).
pub fn parse_played_cards(
    rule: &CompiledRule,
    actor: u8,
    eff_of_type: &[i16; MAX_TYPES],
    wild_mask: u128,
    target: Option<&MemPlaySlot>,
    played_cards: &[(u8, u8)],
) -> Vec<VmAction> {
    let mut exact_hand = [0u8; MAX_TYPES];
    let mut total = 0u16;
    for &(tid, cnt) in played_cards {
        if (tid as usize) >= rule.num_types {
            return Vec::new();
        }
        exact_hand[tid as usize] = exact_hand[tid as usize].saturating_add(cnt);
        total += cnt as u16;
    }
    if total == 0 {
        return Vec::new();
    }

    let mut raw = Vec::with_capacity(16);
    generate_climbing_actions(
        rule,
        actor,
        &exact_hand,
        total,
        eff_of_type,
        wild_mask,
        target,
        false,
        &mut raw,
    );

    let mut matches: Vec<VmAction> = raw
        .into_iter()
        .filter(|a| {
            if a.kind != ActionKind::PlaySubset || (a.total_cards as u16) != total {
                return false;
            }
            let mut check = [0u8; MAX_TYPES];
            for i in 0..(a.num_pairs as usize) {
                let (t, c) = a.pairs[i];
                check[t as usize] = check[t as usize].saturating_add(c);
            }
            check == exact_hand
        })
        .collect();

    matches.sort_by(|a, b| {
        b.declared_tier
            .cmp(&a.declared_tier)
            .then_with(|| b.declared_key.cmp(&a.declared_key))
            .then_with(|| b.macro_bucket.cmp(&a.macro_bucket))
    });
    matches.dedup_by(|a, b| {
        a.declared_tier == b.declared_tier
            && a.declared_key == b.declared_key
            && a.declared_shape == b.declared_shape
    });
    matches
}

/// Checks whether `hand_counts` (+ optional `extra_tile`) satisfies ANY `PartitionWinSpec` under `wild_mask`.
pub fn matches_any_partition_win(
    rule: &CompiledRule,
    hand_counts: &[u8; MAX_TYPES],
    extra_tile: Option<u8>,
    wild_mask: u128,
) -> bool {
    if rule.spec.partition_wins.is_empty() {
        return false;
    }

    let mut counts = *hand_counts;
    if let Some(et) = extra_tile {
        counts[et as usize] += 1;
    }

    let mut total_tiles = 0u16;
    for &c in &counts[..rule.num_types] {
        total_tiles += c as u16;
    }

    let mut wild_budget = 0u8;
    let mut nonwild = counts;
    if wild_mask != 0 {
        let mut wm = wild_mask;
        while wm != 0 {
            let tid = wm.trailing_zeros() as usize;
            if tid < rule.num_types {
                wild_budget = wild_budget.saturating_add(nonwild[tid]);
                nonwild[tid] = 0;
            }
            wm &= wm - 1;
        }
    }

    for pw in &rule.spec.partition_wins {
        match pw {
            PartitionWinSpec::ExactPairs {
                total_pairs,
                allow_four_as_two_pairs,
                ..
            } => {
                if total_tiles != (*total_pairs as u16) * 2 {
                    continue;
                }
                let mut odd_deficit = 0u8;
                let mut valid = true;
                for &c in &nonwild[..rule.num_types] {
                    if !*allow_four_as_two_pairs && c > 2 {
                        valid = false;
                        break;
                    }
                    odd_deficit += c & 1;
                }
                if valid && odd_deficit <= wild_budget {
                    return true;
                }
            }

            PartitionWinSpec::UniqueSetPlusOneDup { required_types, .. } => {
                let req_total = (required_types.len() + 1) as u16;
                if total_tiles != req_total {
                    continue;
                }
                let mut req_mask = 0u128;
                for &rt in required_types {
                    req_mask |= 1u128 << rt;
                }
                let mut has_foreign = false;
                for (tid, &c) in nonwild[..rule.num_types].iter().enumerate() {
                    if c > 0 && (req_mask & (1u128 << tid)) == 0 {
                        has_foreign = true;
                        break;
                    }
                }
                if has_foreign {
                    continue;
                }
                let mut missing = 0u8;
                let mut has_dup = false;
                for &rt in required_types {
                    let c = nonwild[rt as usize];
                    if c == 0 {
                        missing += 1;
                    } else if c >= 2 {
                        if has_dup || c > 2 {
                            has_foreign = true;
                            break;
                        }
                        has_dup = true;
                    }
                }
                if has_foreign {
                    continue;
                }
                let needed_wild = missing + if has_dup { 0 } else { 1 };
                if needed_wild <= wild_budget {
                    return true;
                }
            }

            PartitionWinSpec::StandardMeldsAndPair {
                sequence_suits_mask,
                allow_triplets,
                ..
            } => {
                if total_tiles < 2 || (total_tiles - 2) % 3 != 0 {
                    continue;
                }
                for tid in 0..rule.num_types {
                    if nonwild[tid] >= 2 {
                        let mut rem = nonwild;
                        rem[tid] -= 2;
                        if can_partition_melds(
                            rule,
                            &mut rem,
                            wild_budget,
                            0,
                            *sequence_suits_mask,
                            *allow_triplets,
                        ) {
                            return true;
                        }
                    } else if nonwild[tid] == 1 && wild_budget >= 1 {
                        let mut rem = nonwild;
                        rem[tid] -= 1;
                        if can_partition_melds(
                            rule,
                            &mut rem,
                            wild_budget - 1,
                            0,
                            *sequence_suits_mask,
                            *allow_triplets,
                        ) {
                            return true;
                        }
                    }
                }
                if wild_budget >= 2 {
                    let mut rem = nonwild;
                    if can_partition_melds(
                        rule,
                        &mut rem,
                        wild_budget - 2,
                        0,
                        *sequence_suits_mask,
                        *allow_triplets,
                    ) {
                        return true;
                    }
                }
            }
        }
    }

    false
}

/// Checks whether a waiting hand (`hand_counts`, e.g. 13/10/7/4/1 tiles) is Tenpai (ready to win on at least 1 tile).
pub fn is_ready_hand(
    rule: &CompiledRule,
    hand_counts: &[u8; MAX_TYPES],
    wild_mask: u128,
) -> bool {
    for tid in 0..(rule.num_types as u8) {
        if matches_any_partition_win(rule, hand_counts, Some(tid), wild_mask) {
            return true;
        }
    }
    false
}

fn can_partition_melds(
    rule: &CompiledRule,
    rem: &mut [u8; MAX_TYPES],
    wild_left: u8,
    start_idx: usize,
    sequence_suits_mask: u16,
    allow_triplets: bool,
) -> bool {
    let mut i = start_idx;
    while i < rule.num_types && rem[i] == 0 {
        i += 1;
    }
    if i >= rule.num_types {
        return true;
    }

    if allow_triplets {
        let take = rem[i].min(3);
        let need_w = 3 - take;
        if need_w <= wild_left {
            rem[i] -= take;
            if can_partition_melds(
                rule,
                rem,
                wild_left - need_w,
                i,
                sequence_suits_mask,
                allow_triplets,
            ) {
                rem[i] += take;
                return true;
            }
            rem[i] += take;
        }
    }

    let card_i = &rule.spec.deck[i];
    if card_i.suit >= 0
        && (card_i.suit as u16) < 16
        && (sequence_suits_mask & (1u16 << card_i.suit)) != 0
    {
        let sc = card_i.seq_coords[0];
        if sc >= 1 {
            if let Ok(s_idx) = rule.distinct_suits.binary_search(&card_i.suit) {
                let s_map = &rule.suit_seq_mask[s_idx];

                if (sc as usize + 2) < 32 {
                    let m1 = s_map[sc as usize + 1];
                    let m2 = s_map[sc as usize + 2];
                    if m1 != 0 && m2 != 0 {
                        let t1 = m1.trailing_zeros() as usize;
                        let t2 = m2.trailing_zeros() as usize;
                        let take1 = rem[t1].min(1);
                        let take2 = rem[t2].min(1);
                        let need_w = (1 - take1) + (1 - take2);
                        if need_w <= wild_left {
                            rem[i] -= 1;
                            rem[t1] -= take1;
                            rem[t2] -= take2;
                            if can_partition_melds(
                                rule,
                                rem,
                                wild_left - need_w,
                                i,
                                sequence_suits_mask,
                                allow_triplets,
                            ) {
                                rem[i] += 1;
                                rem[t1] += take1;
                                rem[t2] += take2;
                                return true;
                            }
                            rem[i] += 1;
                            rem[t1] += take1;
                            rem[t2] += take2;
                        }
                    }
                }

                if wild_left >= 1 && sc >= 2 && (sc as usize + 1) < 32 {
                    let m0 = s_map[sc as usize - 1];
                    let m1 = s_map[sc as usize + 1];
                    if m0 != 0 && m1 != 0 {
                        let t1 = m1.trailing_zeros() as usize;
                        if rem[t1] >= 1 {
                            rem[i] -= 1;
                            rem[t1] -= 1;
                            if can_partition_melds(
                                rule,
                                rem,
                                wild_left - 1,
                                i,
                                sequence_suits_mask,
                                allow_triplets,
                            ) {
                                rem[i] += 1;
                                rem[t1] += 1;
                                return true;
                            }
                            rem[i] += 1;
                            rem[t1] += 1;
                        }
                    }
                }
            }
        }
    }

    false
}
