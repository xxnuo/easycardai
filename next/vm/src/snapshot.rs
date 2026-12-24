//! FOSG State Projection (`observe_state`), Mid-Game Hydration (`load_snapshot`), & Hidden Resampling.

use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::machine::{add_histogram, sub_histogram};
use crate::money::MoneyLedger;
use crate::simd_ops::FastRng;
use crate::state::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservedCallFrame {
    pub depth: u8,
    pub return_pc: u8,
    pub return_block_id: String,
    pub saved_actor: u8,
    pub restore_actor: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerObservation {
    pub observer_seat: Option<u8>,
    pub phase_idx: u8,
    pub block_id: String,
    pub pending_mode: PendingMode,
    pub current_seat: u8,
    pub pivot_seat: u8,
    pub consecutive_passes: u8,
    pub frame_depth: u8,
    pub frame_stack: Vec<ObservedCallFrame>,
    pub step_count: u16,
    pub redeal_count: u8,
    pub indicator_label: Option<String>,
    pub global_mult: i32,
    pub seat_mult: Vec<i32>,
    pub team_id: Vec<u8>,
    pub money_balance: Vec<i64>,
    pub money_entry_cap: Vec<i64>,
    pub money_net_delta: Vec<i64>,
    pub money_pot: i64,
    pub money_rake: i64,
    pub stack: Vec<i64>,
    pub payoff_delta: Vec<i64>,
    pub play_counts: Vec<u16>,
    pub captured_points: Vec<i32>,
    pub trick_points_acc: i32,
    pub winner_team: i8,
    pub counters: Vec<i32>,
    pub mem_last_play: MemPlaySlot,
    pub mem_last_discard: MemPlaySlot,
    pub stock_remaining: u16,
    pub dead_pool_count: u16,
    pub public_box_sites: u16,
    pub bonus_cards: Vec<ObservedCard>,
    pub staging_cards: Vec<ObservedCard>,
    pub table_cards: Vec<ObservedCard>,
    pub extra_global_boxes: Vec<(u8, u16, Vec<ObservedCard>)>,
    pub seats: Vec<SeatObservation>,
    pub unknown_type_pool: Vec<(u8, String, u8)>,
    pub eff_ranks: Vec<i16>,
    pub eff_groups: Vec<i16>,
    pub wild_type_ids: Vec<u8>,
    pub conservation_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservedCard {
    pub inst_idx: u16,
    pub site_id: u16,
    pub known: bool,
    pub is_public_known_in_hand: bool,
    pub type_id: Option<u8>,
    pub label: String,
    pub suit: i16,
    pub eff_group: i16,
    pub eff_rank: i16,
    pub score: i16,
    pub is_wild: bool,
    pub known_mask: u16,
    pub feasible_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeatObservation {
    pub seat: u8,
    pub team: u8,
    pub seat_regs: [i32; MAX_SEAT_REGS],
    pub eliminated: bool,
    pub finished: bool,
    pub finish_rank: Option<u8>,
    pub hand_count: u16,
    pub seat_public_sites: u16,
    pub hand_cards: Vec<ObservedCard>,
    pub open_meld_cards: Vec<ObservedCard>,
    pub seat_slot2_cards: Vec<ObservedCard>,
    pub feasible_union_mask_hex: String,
    pub deduced_eliminated_labels: Vec<String>,
}

pub fn load_snapshot(rule: &CompiledRule, snap: &MidGameSnapshot) -> Result<VmState, String> {
    let n = rule.spec.num_seats;
    if snap.observer_seat >= n || snap.seat_private_totals.len() != n as usize {
        return Err("Invalid snapshot seat bounds".into());
    }
    let mut st = VmState::zeroed();
    st.num_seats = n;
    st.active_mask = (1u16 << n) - 1;
    st.step_dir = 1;

    let custom_bal = (snap.money_balances.len() == n as usize).then_some(snap.money_balances.as_slice());
    st.money = MoneyLedger::init(&rule.spec.money, n, custom_bal);
    if custom_bal.is_some() {
        for s in 0..(n as usize) {
            st.money.balance[s] = snap.money_balances[s];
            st.money.entry_cap[s] = snap.money_balances[s].max(0);
            st.money.net_delta[s] = 0;
        }
        st.money.pot = 0;
        st.money.rake_collected = 0;
    }
    st.money.global_mult = snap.global_mult.max(1);
    for (s, &m) in snap.seat_mult.iter().enumerate().take(n as usize) {
        st.money.seat_mult[s] = m.max(1);
    }
    for &(r, v) in rule.spec.setup.init_regs.iter().chain(snap.regs.iter()) {
        if (r as usize) < MAX_REGS {
            st.regs[r as usize] = v;
        }
    }

    let mut dummy_rng = FastRng::from_seed(snap.seed ^ 0x55AA_55AA);
    for tid in 0..rule.num_types {
        let (eg, er) = rule.compute_dynamic_group_and_rank(tid, &st.regs);
        st.eff_group[tid] = eg;
        st.eff_rank[tid] = er;
    }
    st.wild_mask = rule.compute_base_wild_mask(&st.regs);

    let mut rem_deck = rule.expected_type_counts;
    let pub_all = (1u16 << n) - 1;
    let mut inst_idx = 0usize;

    let emit_known = |st: &mut VmState, cur: &mut usize, rem: &mut [u8; MAX_TYPES], zone: u8, tid: u8, cnt: u8, kmask: u16| -> Result<(), String> {
        if (tid as usize) >= rule.num_types || rem[tid as usize] < cnt {
            return Err(format!("Snapshot card conservation violation on type {}", tid));
        }
        rem[tid as usize] -= cnt;
        let cdef = &rule.spec.cards[tid as usize];
        let feas = if kmask == pub_all { 1u128 << tid } else { rule.back_domain_masks[(cdef.back_group as usize).min(15)] };
        for _ in 0..cnt {
            st.instances[*cur] = CardInst {
                type_id: tid,
                zone_id: zone,
                back_group: cdef.back_group,
                order_idx: (*cur & 0xFF) as u8,
                known_mask: kmask,
                site_id: *cur as u16,
                public_feasible: feas,
            };
            add_histogram(st, zone, tid, 1);
            *cur += 1;
        }
        Ok(())
    };

    let obs_zone = zone_seat_private(snap.observer_seat);
    let mut placed = vec![0u16; n as usize];
    for &(tid, cnt) in &snap.observer_private_cards {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, obs_zone, tid, cnt, 1u16 << snap.observer_seat)?;
        placed[snap.observer_seat as usize] += cnt as u16;
    }
    if placed[snap.observer_seat as usize] != snap.seat_private_totals[snap.observer_seat as usize] {
        return Err("Observer private cards sum mismatch".into());
    }

    for (seat, cards) in &snap.public_known_in_private {
        if *seat >= n { continue; }
        if *seat == snap.observer_seat {
            for &(tid, mut cnt) in cards {
                for inst in &mut st.instances[..inst_idx] {
                    if cnt == 0 { break; }
                    if inst.zone_id == obs_zone && inst.type_id == tid && inst.known_mask != pub_all {
                        inst.known_mask = pub_all;
                        inst.public_feasible = 1u128 << tid;
                        cnt -= 1;
                    }
                }
            }
        } else {
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, zone_seat_private(*seat), tid, cnt, pub_all)?;
                placed[*seat as usize] += cnt as u16;
            }
        }
    }

    for &(tid, cnt) in &snap.public_zone_cards {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, ZONE_PUBLIC, tid, cnt, pub_all)?;
    }
    for (seat, cards) in &snap.seat_public_zones {
        if *seat < n {
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, zone_seat_public(*seat), tid, cnt, pub_all)?;
            }
        }
    }

    let mut unseen_pool = Vec::with_capacity(MAX_CARDS);
    for tid in 0..rule.num_types {
        for _ in 0..rem_deck[tid] { unseen_pool.push(tid as u8); }
    }
    for i in (1..unseen_pool.len()).rev() {
        unseen_pool.swap(i, dummy_rng.next_bounded(i + 1));
    }

    let mut pool_cur = 0usize;
    for s in 0..n {
        if s == snap.observer_seat { continue; }
        let tot = snap.seat_private_totals[s as usize];
        if placed[s as usize] > tot { return Err("Public known exceeds private total".into()); }
        let need = (tot - placed[s as usize]) as usize;
        if pool_cur + need > unseen_pool.len() { return Err("Not enough unseen cards".into()); }
        let hz = zone_seat_private(s);
        for _ in 0..need {
            let tid = unseen_pool[pool_cur];
            pool_cur += 1;
            let cdef = &rule.spec.cards[tid as usize];
            st.instances[inst_idx] = CardInst {
                type_id: tid, zone_id: hz, back_group: cdef.back_group,
                order_idx: (inst_idx & 0xFF) as u8, known_mask: 1u16 << s,
                site_id: inst_idx as u16,
                public_feasible: rule.back_domain_masks[(cdef.back_group as usize).min(15)],
            };
            add_histogram(&mut st, hz, tid, 1);
            inst_idx += 1;
        }
        if tot == 0 {
            st.finished_mask |= 1u16 << s;
            st.finish_order[st.finish_count as usize] = s;
            st.finish_count += 1;
        }
    }

    let aux1_n = snap.aux1_hidden_count as usize;
    if pool_cur + aux1_n > unseen_pool.len() { return Err("Not enough unseen cards for aux1".into()); }
    for _ in 0..aux1_n {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.spec.cards[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid, zone_id: ZONE_AUX1, back_group: cdef.back_group,
            order_idx: (inst_idx & 0xFF) as u8, known_mask: 0,
            site_id: inst_idx as u16,
            public_feasible: rule.back_domain_masks[(cdef.back_group as usize).min(15)],
        };
        add_histogram(&mut st, ZONE_AUX1, tid, 1);
        inst_idx += 1;
    }

    let src_start = inst_idx as u16;
    while pool_cur < unseen_pool.len() {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.spec.cards[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid, zone_id: ZONE_SOURCE, back_group: cdef.back_group,
            order_idx: (inst_idx & 0xFF) as u8, known_mask: 0,
            site_id: inst_idx as u16,
            public_feasible: rule.back_domain_masks[(cdef.back_group as usize).min(15)],
        };
        add_histogram(&mut st, ZONE_SOURCE, tid, 1);
        inst_idx += 1;
    }

    st.num_cards = inst_idx as u16;
    st.source_cursor = src_start;
    st.source_end = (inst_idx.saturating_sub(rule.spec.setup.source_tail_reserve as usize).max(src_start as usize)) as u16;
    st.pivot_seat = snap.pivot_seat.min(n - 1);
    for (s, &g) in snap.partition_group.iter().enumerate().take(n as usize) {
        st.partition_group[s] = g;
        st.partition_known_mask[s] = pub_all;
    }
    st.block_pc = snap.block_pc.min((rule.spec.blocks.len() - 1) as u8);
    st.pending_mode = PendingMode::Sequential;
    st.current_seat = snap.current_seat.min(n - 1);
    if let Some(lp) = snap.active_subset {
        st.mem_slots[MEM_ACTIVE_SUBSET] = lp;
    }
    Ok(st)
}

pub fn resample_hidden_for_observer(_rule: &CompiledRule, st: &VmState, observer_seat: u8, rng: &mut FastRng) -> VmState {
    let mut cloned = *st;
    let obs_bit = 1u16 << observer_seat;
    let mut unknown_indices = [0u16; MAX_CARDS];
    let mut unknown_types = [0u8; MAX_CARDS];
    let mut u_len = 0usize;

    for idx in 0..(cloned.num_cards as usize) {
        if (cloned.instances[idx].known_mask & obs_bit) == 0 {
            let z = cloned.instances[idx].zone_id;
            let t = cloned.instances[idx].type_id;
            sub_histogram(&mut cloned, z, t, 1);
            unknown_indices[u_len] = idx as u16;
            unknown_types[u_len] = t;
            u_len += 1;
        }
    }
    for i in (1..u_len).rev() {
        unknown_types.swap(i, rng.next_bounded(i + 1));
    }
    unknown_indices[..u_len].sort_unstable_by_key(|&idx| cloned.instances[idx as usize].public_feasible.count_ones());

    for slot_pos in 0..u_len {
        let inst_idx = unknown_indices[slot_pos] as usize;
        let feas = cloned.instances[inst_idx].public_feasible;
        let mut chosen_pos = slot_pos;
        for cand_pos in slot_pos..u_len {
            if (feas & (1u128 << unknown_types[cand_pos])) != 0 {
                chosen_pos = cand_pos;
                break;
            }
        }
        unknown_types.swap(slot_pos, chosen_pos);
        let tid = unknown_types[slot_pos];
        cloned.instances[inst_idx].type_id = tid;
        let z = cloned.instances[inst_idx].zone_id;
        add_histogram(&mut cloned, z, tid, 1);
    }
    cloned
}

pub fn observe_state(rule: &CompiledRule, st: &VmState, observer_seat: Option<u8>) -> PlayerObservation {
    let wild_mask = st.wild_mask;
    let pub_all = st.public_mask_all();

    let project_zone = |zone_id: u8| -> Vec<ObservedCard> {
        let mut list = Vec::new();
        let sites_cap = st.box_sites[zone_id as usize];
        for idx in 0..(st.num_cards as usize) {
            let inst = &st.instances[idx];
            if inst.zone_id != zone_id { continue; }
            let visible = observer_seat.is_none_or(|s| (inst.known_mask & (1u16 << s)) != 0);
            if visible {
                let tid = inst.type_id as usize;
                let cdef = &rule.spec.cards[tid];
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    site_id: inst.site_id,
                    known: true,
                    is_public_known_in_hand: inst.known_mask == pub_all,
                    type_id: Some(inst.type_id),
                    label: cdef.label.clone(),
                    suit: cdef.group,
                    eff_group: st.eff_group[tid],
                    eff_rank: st.eff_rank[tid],
                    score: cdef.score,
                    is_wild: (wild_mask & (1u128 << inst.type_id)) != 0,
                    known_mask: inst.known_mask,
                    feasible_count: inst.public_feasible.count_ones(),
                });
            } else {
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    site_id: inst.site_id,
                    known: false,
                    is_public_known_in_hand: false,
                    type_id: None,
                    label: "🂠 ?".into(),
                    suit: -1,
                    eff_group: -1,
                    eff_rank: -1,
                    score: 0,
                    is_wild: false,
                    known_mask: inst.known_mask,
                    feasible_count: inst.public_feasible.count_ones(),
                });
            }
        }
        if sites_cap > 1 || st.box_ordered[zone_id as usize] {
            list.sort_by(|a, b| a.site_id.cmp(&b.site_id).then_with(|| a.inst_idx.cmp(&b.inst_idx)));
        } else {
            list.sort_by(|a, b| match (a.type_id, b.type_id) {
                (Some(ta), Some(tb)) => st.eff_rank[tb as usize].cmp(&st.eff_rank[ta as usize]).then_with(|| ta.cmp(&tb)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.inst_idx.cmp(&b.inst_idx),
            });
        }
        list
    };

    let mut unknown_counts = rule.expected_type_counts;
    if let Some(s) = observer_seat {
        let sbit = 1u16 << s;
        for inst in &st.instances[..(st.num_cards as usize)] {
            if (inst.known_mask & sbit) != 0 {
                unknown_counts[inst.type_id as usize] = unknown_counts[inst.type_id as usize].saturating_sub(1);
            }
        }
    } else {
        unknown_counts = [0; MAX_TYPES];
    }
    let unknown_type_pool: Vec<(u8, String, u8)> = (0..rule.num_types)
        .filter(|&t| unknown_counts[t] > 0)
        .map(|t| (t as u8, rule.spec.cards[t].label.clone(), unknown_counts[t]))
        .collect();

    let proj_team = |s: usize| -> u8 {
        match observer_seat {
            None => st.partition_group[s],
            Some(obs) => {
                if (st.partition_known_mask[s] & (1u16 << obs)) != 0 {
                    st.partition_group[s]
                } else {
                    255
                }
            }
        }
    };

    let mut seats = Vec::with_capacity(st.num_seats as usize);
    for s in 0..st.num_seats {
        let hz = zone_seat_private(s);
        let mz = zone_seat_public(s);
        let mut feas_union = 0u128;
        let mut has_hidden = false;
        for inst in &st.instances[..(st.num_cards as usize)] {
            if inst.zone_id == hz && inst.known_mask != pub_all {
                feas_union |= inst.public_feasible;
                has_hidden = true;
            }
        }
        let mut deduced_eliminated_labels = Vec::new();
        if has_hidden {
            let elim = rule.all_types_mask & !feas_union;
            for tid in 0..rule.num_types {
                if (elim & (1u128 << tid)) != 0 {
                    deduced_eliminated_labels.push(rule.spec.cards[tid].label.clone());
                }
            }
        }
        let mut proj_sregs = st.seat_regs[s as usize];
        if let Some(obs) = observer_seat {
            let obit = 1u16 << obs;
            for r in 0..MAX_SEAT_REGS {
                if (st.seat_reg_vis[s as usize][r] & obit) == 0 {
                    proj_sregs[r] = i32::MIN;
                }
            }
        }
        let s2z = zone_seat_box(2, s);
        let is_fin = (st.finished_mask & (1u16 << s)) != 0;
        let fin_rank = is_fin.then(|| {
            st.finish_order[..(st.finish_count as usize)]
                .iter()
                .position(|&fs| fs == s)
                .map(|p| (p + 1) as u8)
                .unwrap_or(1)
        });
        seats.push(SeatObservation {
            seat: s,
            team: proj_team(s as usize),
            seat_regs: proj_sregs,
            eliminated: (st.eliminated_mask & (1u16 << s)) != 0,
            finished: is_fin,
            finish_rank: fin_rank,
            hand_count: st.zone_totals[hz as usize],
            seat_public_sites: st.box_sites[mz as usize],
            hand_cards: project_zone(hz),
            open_meld_cards: project_zone(mz),
            seat_slot2_cards: project_zone(s2z),
            feasible_union_mask_hex: format!("0x{:032x}", feas_union),
            deduced_eliminated_labels,
        });
    }

    let n_usize = st.num_seats as usize;
    let indicator_label = (st.marker_type_id >= 0 && (st.marker_type_id as usize) < rule.spec.cards.len())
        .then(|| rule.spec.cards[st.marker_type_id as usize].label.clone());
    let block_id = rule.spec.blocks.get(st.block_pc as usize).map(|b| b.id.clone()).unwrap_or_else(|| "HALT".into());
    let money_bal = st.money.balance[..n_usize].to_vec();
    let money_delta = st.money.net_delta[..n_usize].to_vec();
    let team_id_vec: Vec<u8> = (0..n_usize).map(&proj_team).collect();
    let mut proj_gregs = st.regs.to_vec();
    if let Some(obs) = observer_seat {
        let obit = 1u16 << obs;
        for (r, slot) in proj_gregs.iter_mut().enumerate() {
            if (st.reg_vis[r] & obit) == 0 {
                *slot = i32::MIN;
            }
        }
    }

    let frame_stack: Vec<ObservedCallFrame> = (0..(st.frame_depth as usize).min(MAX_CALL_FRAMES))
        .map(|d| {
            let f = st.frame_stack[d];
            let ret_lbl = rule
                .spec
                .blocks
                .get(f.return_pc as usize)
                .map(|b| b.id.clone())
                .unwrap_or_else(|| "HALT".into());
            ObservedCallFrame {
                depth: d as u8,
                return_pc: f.return_pc,
                return_block_id: ret_lbl,
                saved_actor: f.saved_actor,
                restore_actor: f.restore_actor,
            }
        })
        .collect();

    let mut extra_global_boxes = Vec::new();
    for box_id in 6u8..=9u8 {
        let zid = zone_global_box(box_id);
        let sites_n = st.box_sites[zid as usize];
        if st.zone_totals[zid as usize] > 0 || sites_n > 1 {
            extra_global_boxes.push((box_id, sites_n, project_zone(zid)));
        }
    }

    let eff_ranks = st.eff_rank[..rule.num_types].to_vec();
    let eff_groups = st.eff_group[..rule.num_types].to_vec();
    let wild_type_ids: Vec<u8> = (0..rule.num_types)
        .filter(|&t| (wild_mask & (1u128 << t)) != 0)
        .map(|t| t as u8)
        .collect();

    PlayerObservation {
        observer_seat, phase_idx: st.block_pc, block_id, pending_mode: st.pending_mode,
        current_seat: st.current_seat, pivot_seat: st.pivot_seat,
        consecutive_passes: st.consecutive_passes, frame_depth: st.frame_depth, frame_stack,
        step_count: st.step_count, redeal_count: st.redeal_count,
        indicator_label, global_mult: st.money.global_mult, seat_mult: st.money.seat_mult[..n_usize].to_vec(),
        team_id: team_id_vec, money_balance: money_bal.clone(),
        money_entry_cap: st.money.entry_cap[..n_usize].to_vec(), money_net_delta: money_delta.clone(),
        money_pot: st.money.pot, money_rake: st.money.rake_collected, stack: money_bal, payoff_delta: money_delta,
        play_counts: st.emit_counts[..n_usize].to_vec(), captured_points: st.captured_scores[..n_usize].to_vec(),
        trick_points_acc: st.staging_score_acc, winner_team: st.winning_group, counters: proj_gregs,
        mem_last_play: st.mem_slots[MEM_ACTIVE_SUBSET], mem_last_discard: st.mem_slots[MEM_LAST_SINGLE],
        stock_remaining: st.source_end.saturating_sub(st.source_cursor),
        dead_pool_count: st.zone_totals[ZONE_AUX1 as usize],
        public_box_sites: st.box_sites[ZONE_PUBLIC as usize],
        bonus_cards: project_zone(ZONE_AUX0),
        staging_cards: project_zone(ZONE_STAGING),
        table_cards: project_zone(ZONE_PUBLIC),
        extra_global_boxes,
        seats, unknown_type_pool, eff_ranks, eff_groups, wild_type_ids,
        conservation_ok: st.verify_conservation(&rule.expected_type_counts),
    }
}
