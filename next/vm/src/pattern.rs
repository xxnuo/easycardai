//! First-Class `Pattern` Object:
//! 1. `generate_subset_actions` — forward legal subset enumeration with dynamic `eff_rank` & `wild_mask`
//! 2. `parse_played_cards` — reverse physical-card-to-action parser & wildcard disambiguator
//! 3. `matches_any_partition` & `is_ready_for_partition` — O(1 us) exact multiset partition solver

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::simd_ops::mask_counts_ge;
use crate::state::{ActionOp, MemPlaySlot, VmAction};

#[inline(always)]
pub const fn encode_shape_sig(pat_id: u8, len: u8, tuple_size: u8, attach: AttachmentSpec) -> u32 {
    ((pat_id as u32) << 24)
        | ((len as u32) << 16)
        | ((tuple_size as u32) << 8)
        | (attach as u32)
}

/// Forward enumerator: generates all legal `EmitSubset` (and optional `Pass`) actions from `zone_counts`
/// using the current state's dynamic `eff_of_type` and `wild_mask`.
#[allow(clippy::too_many_arguments)]
pub fn generate_subset_actions(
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
            out.push(VmAction::empty(ActionOp::Pass, actor));
        }
    }
    let active_target = target.filter(|t| t.occupied);
    let present_mask = mask_counts_ge(hand_counts, 1);

    // Collect available wildcard types and total wildcard budget.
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

    // Distinct effective ranks sorted ascending
    let mut power_levels = [0i16; MAX_TYPES];
    let mut num_powers = 0usize;
    for &ep in &eff_of_type[..rule.num_types] {
        if let Err(pos) = power_levels[..num_powers].binary_search(&ep) {
            if num_powers < MAX_TYPES {
                power_levels.copy_within(pos..num_powers, pos + 1);
                power_levels[pos] = ep;
                num_powers += 1;
            }
        }
    }

    let mut nonwild_by_p = [0u8; MAX_TYPES];
    let mut all_by_p = [0u8; MAX_TYPES];
    let mut p_types_nonwild = [[0u8; 8]; MAX_TYPES];
    let mut p_types_nonwild_len = [0u8; MAX_TYPES];
    let mut p_types_all = [[0u8; 8]; MAX_TYPES];
    let mut p_types_all_len = [0u8; MAX_TYPES];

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

    for meld in &rule.spec.subset_patterns {
        match &meld.kind {
            SubsetPatternKind::ExactMultiset { required } => {
                if let Some(t) = active_target {
                    if meld.tier < t.tier || (meld.tier == t.tier && (i16::MAX <= t.primary_key)) {
                        continue;
                    }
                }
                let mut ok = true;
                let mut act = VmAction::empty(ActionOp::EmitSubset, actor);
                act.macro_bucket = meld.macro_bucket;
                act.declared_tier = meld.tier;
                act.declared_key = i16::MAX;
                act.declared_shape =
                    encode_shape_sig(meld.id, 1, required.len() as u8, AttachmentSpec::None);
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

            SubsetPatternKind::UniformTupleScale {
                min_len,
                max_len,
                max_rank,
                tier_base,
                tier_step,
                allow_wild,
                wild_tier_offset,
            } => {
                for p_idx in 0..num_powers {
                    let ep = power_levels[p_idx];
                    if ep > *max_rank {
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
                    let hi = max_here.min(*max_len);
                    if hi < *min_len {
                        continue;
                    }
                    for cnt in *min_len..=hi {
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
                            tier_base.saturating_add((cnt - *min_len).saturating_mul(*tier_step));
                        let eff_tier = if used_wild > 0 {
                            raw_tier.saturating_sub(*wild_tier_offset).max(1)
                        } else {
                            raw_tier
                        };
                        let shape_sig = encode_shape_sig(meld.id, 1, cnt, AttachmentSpec::None);

                        if let Some(t) = active_target {
                            if eff_tier < t.tier || (eff_tier == t.tier && ep <= t.primary_key) {
                                continue;
                            }
                        }

                        let mut act = VmAction::empty(ActionOp::EmitSubset, actor);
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

            SubsetPatternKind::AdjacencyChain {
                len_min,
                len_max,
                tuple_size,
                step_delta,
                use_coords,
                max_rank,
                same_group,
                allow_wild,
                pure_only,
                attach,
            } => {
                if let Some(t) = active_target {
                    if meld.tier < t.tier {
                        continue;
                    }
                }
                let can_use_wild = *allow_wild && !*pure_only && wild_total > 0;

                if *step_delta == 0 {
                    let shape_sig = encode_shape_sig(meld.id, 1, *tuple_size, *attach);
                    if let Some(t) = active_target {
                        if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                            continue;
                        }
                    }

                    for p_idx in 0..num_powers {
                        let ep = power_levels[p_idx];
                        if ep > *max_rank {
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
                        let avail = if *pure_only {
                            nonwild_by_p[p_idx]
                        } else {
                            all_by_p[p_idx].saturating_add(ext_wild)
                        };
                        if avail < *tuple_size {
                            continue;
                        }

                        let mut base_act = VmAction::empty(ActionOp::EmitSubset, actor);
                        base_act.macro_bucket = meld.macro_bucket;
                        base_act.declared_tier = meld.tier;
                        base_act.declared_key = ep;
                        base_act.declared_shape = shape_sig;

                        let mut need = *tuple_size;
                        for k in 0..(p_types_nonwild_len[p_idx] as usize) {
                            if need == 0 {
                                break;
                            }
                            let tid = p_types_nonwild[p_idx][k];
                            let take = hand_counts[tid as usize].min(need);
                            base_act.push_card(tid, take);
                            need -= take;
                        }
                        if !*pure_only && need > 0 {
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
                        if base_act.total_cards != *tuple_size {
                            continue;
                        }

                        attach_secondary_and_emit(
                            base_act,
                            *attach,
                            1,
                            hand_counts,
                            hand_total,
                            eff_of_type,
                            &power_levels[..num_powers],
                            if can_use_wild { wild_mask } else { 0 },
                            out,
                        );
                    }
                } else if *use_coords {
                    let num_group_views = if *same_group {
                        rule.distinct_groups.len()
                    } else {
                        1
                    };

                    for g_view in 0..num_group_views {
                        let coord_table = if *same_group {
                            &rule.group_coord_mask[g_view]
                        } else {
                            &rule.any_coord_mask
                        };

                        for len in *len_min..=*len_max {
                            let shape_sig =
                                encode_shape_sig(meld.id, len, *tuple_size, *attach);
                            if let Some(t) = active_target {
                                if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                                    continue;
                                }
                            }

                            let max_start = 15usize.saturating_sub(len as usize);
                            for start_c in 1..=max_start {
                                let end_c = (start_c + len as usize - 1) as i16;
                                if end_c > *max_rank {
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
                                let mut base_act = VmAction::empty(ActionOp::EmitSubset, actor);
                                base_act.macro_bucket = meld.macro_bucket;
                                base_act.declared_tier = meld.tier;
                                base_act.declared_key = end_c;
                                base_act.declared_shape = shape_sig;

                                for sc in start_c..(start_c + len as usize) {
                                    let mut cand_mask =
                                        coord_table[sc] & present_mask & !wild_mask;
                                    let mut need = *tuple_size;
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
                                    if need > 0 && !*pure_only {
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

                                attach_secondary_and_emit(
                                    base_act,
                                    *attach,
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
                        let shape_sig = encode_shape_sig(meld.id, len, *tuple_size, *attach);
                        if let Some(t) = active_target {
                            if meld.tier == t.tier && t.tier == 0 && t.shape_sig != shape_sig {
                                continue;
                            }
                        }
                        if num_powers == 0 {
                            continue;
                        }
                        let step = (*step_delta as i16).max(1);
                        let min_ep = rule.distinct_ranks[0];
                        let max_ep =
                            (*max_rank).min(*rule.distinct_ranks.last().unwrap_or(&0));
                        let span = (len as i16 - 1).saturating_mul(step);
                        let max_start = max_ep - span;
                        if max_start < min_ep {
                            continue;
                        }

                        for start_ep in min_ep..=max_start {
                            let end_ep = start_ep + span;
                            if let Some(t) = active_target {
                                if meld.tier == t.tier && end_ep <= t.primary_key {
                                    continue;
                                }
                            }

                            let mut used_counts = [0u8; MAX_TYPES];
                            let mut deficit = 0u8;
                            let mut possible = true;
                            let mut base_act = VmAction::empty(ActionOp::EmitSubset, actor);
                            base_act.macro_bucket = meld.macro_bucket;
                            base_act.declared_tier = meld.tier;
                            base_act.declared_key = end_ep;
                            base_act.declared_shape = shape_sig;

                            for step_idx in 0..(len as i16) {
                                let ep = start_ep + step_idx * step;
                                let mut need = *tuple_size;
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

                            attach_secondary_and_emit(
                                base_act,
                                *attach,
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
fn attach_secondary_and_emit(
    base_act: VmAction,
    attach: AttachmentSpec,
    group_len: u8,
    hand_counts: &[u8; MAX_TYPES],
    hand_total: u16,
    eff_of_type: &[i16; MAX_TYPES],
    power_levels: &[i16],
    wild_mask_for_wings: u128,
    out: &mut Vec<VmAction>,
) {
    if attach == AttachmentSpec::None {
        out.push(base_act);
        return;
    }

    let (wing_slots, wing_mult) = match attach {
        AttachmentSpec::None => return,
        AttachmentSpec::SinglePerStep => (group_len as usize, 1u8),
        AttachmentSpec::TwoSinglesTotal => (2usize, 1u8),
        AttachmentSpec::PairPerStep => (group_len as usize, 2u8),
        AttachmentSpec::TwoPairsTotal => (2usize, 2u8),
    };

    let needed_wing_cards = (wing_slots as u16) * (wing_mult as u16);
    if (base_act.total_cards as u16) + needed_wing_cards > hand_total {
        return;
    }

    let mut rem = *hand_counts;
    let mut main_powers_mask = 0u128;
    for i in 0..(base_act.num_pairs as usize) {
        let (tid, c) = base_act.pairs[i];
        rem[tid as usize] = rem[tid as usize].saturating_sub(c);
        if (wild_mask_for_wings & (1u128 << tid)) == 0 {
            if let Ok(p_idx) = power_levels.binary_search(&eff_of_type[tid as usize]) {
                main_powers_mask |= 1u128 << p_idx;
            }
        }
    }
    if let Ok(main_p_idx) = power_levels.binary_search(&base_act.declared_key) {
        main_powers_mask |= 1u128 << main_p_idx;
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
        if (main_powers_mask & (1u128 << p_idx)) != 0 {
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
    generate_subset_actions(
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
            if a.op != ActionOp::EmitSubset || (a.total_cards as u16) != total {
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

/// Checks whether `hand_counts` (+ optional `extra_card`) satisfies ANY `PartitionPatternSpec` under `wild_mask`.
pub fn matches_any_partition(
    rule: &CompiledRule,
    hand_counts: &[u8; MAX_TYPES],
    extra_card: Option<u8>,
    wild_mask: u128,
) -> bool {
    if rule.spec.partition_patterns.is_empty() {
        return false;
    }

    let mut counts = *hand_counts;
    if let Some(et) = extra_card {
        counts[et as usize] += 1;
    }

    let mut total_cards = 0u16;
    for &c in &counts[..rule.num_types] {
        total_cards += c as u16;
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

    for pw in &rule.spec.partition_patterns {
        match pw {
            PartitionPatternSpec::UniformPairs {
                pair_count,
                allow_quad_as_two,
                ..
            } => {
                if total_cards != (*pair_count as u16) * 2 {
                    continue;
                }
                let mut odd_deficit = 0u8;
                let mut valid = true;
                for &c in &nonwild[..rule.num_types] {
                    if !*allow_quad_as_two && c > 2 {
                        valid = false;
                        break;
                    }
                    odd_deficit += c & 1;
                }
                if valid && odd_deficit <= wild_budget {
                    return true;
                }
            }

            PartitionPatternSpec::CoverSetPlusOneDup { required_ids, .. } => {
                let req_total = (required_ids.len() + 1) as u16;
                if total_cards != req_total {
                    continue;
                }
                let mut req_mask = 0u128;
                for &rt in required_ids {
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
                for &rt in required_ids {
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

            PartitionPatternSpec::ChainTuplePlusPair {
                chain_groups_mask,
                allow_triplets,
                ..
            } => {
                if total_cards < 2 || (total_cards - 2) % 3 != 0 {
                    continue;
                }
                for tid in 0..rule.num_types {
                    if nonwild[tid] >= 2 {
                        let mut rem = nonwild;
                        rem[tid] -= 2;
                        if can_partition_tuples(
                            rule,
                            &mut rem,
                            wild_budget,
                            0,
                            *chain_groups_mask,
                            *allow_triplets,
                        ) {
                            return true;
                        }
                    } else if nonwild[tid] == 1 && wild_budget >= 1 {
                        let mut rem = nonwild;
                        rem[tid] -= 1;
                        if can_partition_tuples(
                            rule,
                            &mut rem,
                            wild_budget - 1,
                            0,
                            *chain_groups_mask,
                            *allow_triplets,
                        ) {
                            return true;
                        }
                    }
                }
                if wild_budget >= 2 {
                    let mut rem = nonwild;
                    if can_partition_tuples(
                        rule,
                        &mut rem,
                        wild_budget - 2,
                        0,
                        *chain_groups_mask,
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

/// Checks whether a waiting multiset `hand_counts` is 1 card away from satisfying ANY `PartitionPatternSpec`.
pub fn is_ready_for_partition(
    rule: &CompiledRule,
    hand_counts: &[u8; MAX_TYPES],
    wild_mask: u128,
) -> bool {
    for tid in 0..(rule.num_types as u8) {
        if matches_any_partition(rule, hand_counts, Some(tid), wild_mask) {
            return true;
        }
    }
    false
}

fn can_partition_tuples(
    rule: &CompiledRule,
    rem: &mut [u8; MAX_TYPES],
    wild_left: u8,
    start_idx: usize,
    chain_groups_mask: u16,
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
            if can_partition_tuples(
                rule,
                rem,
                wild_left - need_w,
                i,
                chain_groups_mask,
                allow_triplets,
            ) {
                rem[i] += take;
                return true;
            }
            rem[i] += take;
        }
    }

    let card_i = &rule.spec.cards[i];
    if card_i.group >= 0
        && (card_i.group as u16) < 16
        && (chain_groups_mask & (1u16 << card_i.group)) != 0
    {
        let sc = card_i.coords[0];
        if sc >= 1 {
            if let Ok(g_idx) = rule.distinct_groups.binary_search(&card_i.group) {
                let g_map = &rule.group_coord_mask[g_idx];

                if (sc as usize + 2) < 32 {
                    let m1 = g_map[sc as usize + 1];
                    let m2 = g_map[sc as usize + 2];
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
                            if can_partition_tuples(
                                rule,
                                rem,
                                wild_left - need_w,
                                i,
                                chain_groups_mask,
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
                    let m0 = g_map[sc as usize - 1];
                    let m1 = g_map[sc as usize + 1];
                    if m0 != 0 && m1 != 0 {
                        let t1 = m1.trailing_zeros() as usize;
                        if rem[t1] >= 1 {
                            rem[i] -= 1;
                            rem[t1] -= 1;
                            if can_partition_tuples(
                                rule,
                                rem,
                                wild_left - 1,
                                i,
                                chain_groups_mask,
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
