//! Universal Execution Engine operating on the 4 First-Class Objects (`Zone`, `Money`, `Pattern`, `Turn`),
//! plus `load_snapshot` (Mid-Game Hydration), `observe_state` (FOSG Projection), and `resample_hidden_for_observer`.

use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::money::MoneyLedger;
use crate::pattern::{generate_climbing_actions, is_ready_hand, matches_any_partition_win};
use crate::simd_ops::FastRng;
use crate::state::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerObservation {
    pub observer_seat: Option<u8>,
    pub phase_idx: u8,
    pub pending_mode: PendingMode,
    pub current_seat: u8,
    pub step_count: u16,
    pub redeal_count: u8,
    pub indicator_label: Option<String>,
    pub global_mult: i32,
    pub seat_mult: Vec<i32>,
    pub team_id: Vec<u8>,
    /// First-class `Money` ledger snapshot
    pub money_balance: Vec<i64>,
    pub money_entry_cap: Vec<i64>,
    pub money_net_delta: Vec<i64>,
    pub money_pot: i64,
    pub money_rake: i64,
    /// Legacy convenience aliases (`stack == money_balance`, `payoff_delta == money_net_delta`)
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
    pub bonus_cards: Vec<ObservedCard>,
    pub table_cards: Vec<ObservedCard>,
    pub seats: Vec<SeatObservation>,
    pub unknown_type_pool: Vec<(u8, String, u8)>,
    pub conservation_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservedCard {
    pub inst_idx: u16,
    pub known: bool,
    pub is_public_known_in_hand: bool,
    pub type_id: Option<u8>,
    pub label: String,
    pub suit: i16,
    pub is_wild: bool,
    pub known_mask: u16,
    pub feasible_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeatObservation {
    pub seat: u8,
    pub team: u8,
    pub hand_count: u16,
    pub hand_cards: Vec<ObservedCard>,
    pub open_meld_cards: Vec<ObservedCard>,
    pub feasible_union_mask_hex: String,
    pub deduced_eliminated_labels: Vec<String>,
}

/// Initializes a fresh episode with default `rule.spec.money.initial_balance`.
pub fn new_episode(rule: &CompiledRule, seed: u64) -> VmState {
    new_episode_with_balances(rule, seed, None)
}

/// Initializes a fresh episode with optional custom per-seat `Money` balances (for real bean/coin rooms!).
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

    // 1. Initialize First-Class `Money` Ledger (automatically handles `ante` & locks `entry_cap`)
    st.money = MoneyLedger::init(&rule.spec.money, n, custom_balances);

    for &(reg, val) in &rule.spec.setup.init_counters {
        if (reg as usize) < MAX_COUNTERS {
            st.counters[reg as usize] = val;
        }
    }

    // 2. Deal physical `Zone` particles & apply dynamic card attributes
    deal_and_reset_zones(rule, &mut st, &mut rng);

    st.phase_idx = 0;
    enter_phase(rule, &mut st, 0);
    keeper_complete(rule, &mut st);
    st
}

/// Deals (or re-deals on all-pass auction!) all physical card particles while preserving `st.money` and `st.redeal_count`.
fn deal_and_reset_zones(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) {
    let n = rule.spec.num_seats;
    st.zone_counts = [[0; MAX_TYPES]; MAX_ZONES];
    st.zone_presence = [0; MAX_ZONES];
    st.zone_totals = [0; MAX_ZONES];
    st.mem_slots = [MemPlaySlot::default(); MAX_MEM_SLOTS];
    st.finished_mask = 0;
    st.finish_count = 0;
    st.play_counts = [0; MAX_SEATS];
    st.captured_points = [0; MAX_SEATS];
    st.trick_points_acc = 0;
    st.indicator_type_id = -1;

    for s in 0..(n as usize) {
        match rule.spec.team_mode {
            TeamModeSpec::FreeForAll => {
                st.team_id[s] = s as u8;
                st.team_known_mask[s] = st.active_mask;
            }
            TeamModeSpec::FixedAlternating2Teams => {
                st.team_id[s] = (s % 2) as u8;
                st.team_known_mask[s] = st.active_mask;
            }
            TeamModeSpec::DynamicAuction1vRest => {
                st.team_id[s] = 255;
                st.team_known_mask[s] = 0;
            }
        }
    }

    let mut inst_cursor = 0usize;
    for c in &rule.spec.deck {
        let domain = rule.back_domain_masks[(c.back_tag as usize).min(15)];
        for _ in 0..c.count {
            st.instances[inst_cursor] = CardInst {
                type_id: c.id,
                zone_id: ZONE_STOCK,
                back_tag: c.back_tag,
                order_idx: 0,
                known_mask: 0,
                public_feasible: domain,
            };
            inst_cursor += 1;
        }
    }
    st.num_cards = inst_cursor as u16;

    shuffle_instances(
        &mut st.instances[..inst_cursor],
        rule.spec.setup.shuffle_cluster_kappa,
        rng,
    );
    for idx in 0..inst_cursor {
        st.instances[idx].order_idx = (idx & 0xFF) as u8;
        let tid = st.instances[idx].type_id;
        add_histogram(st, ZONE_STOCK, tid, 1);
    }

    let mut cur = 0usize;
    let deal_each = rule.spec.setup.deal_per_seat as usize;
    for s in 0..(n as usize) {
        let hz = zone_hand(s as u8);
        let owner_bit = 1u16 << s;
        for _ in 0..deal_each {
            if cur < inst_cursor {
                move_inst_direct(st, cur, hz, owner_bit);
                cur += 1;
            }
        }
    }

    let bonus_n = rule.spec.setup.bonus_zone_cards as usize;
    for _ in 0..bonus_n {
        if cur < inst_cursor {
            move_inst_direct(st, cur, ZONE_BONUS, 0);
            cur += 1;
        }
    }

    let dead_n = rule.spec.setup.dead_pool_cards as usize;
    for _ in 0..dead_n {
        if cur < inst_cursor {
            move_inst_direct(st, cur, ZONE_DEAD_POOL, 0);
            cur += 1;
        }
    }

    st.stock_cursor = cur as u16;
    st.stock_end = inst_cursor
        .saturating_sub(rule.spec.setup.dead_wall_reserve as usize)
        .max(cur) as u16;

    // Refresh runtime `eff_power` and `wild_mask` (including optional random indicator flip!)
    refresh_dynamic_card_attrs(rule, st, rng);

    // Apply `FirstSeatPolicy`
    let start_seat = match rule.spec.setup.first_seat_policy {
        FirstSeatPolicy::Random => (rng.next_bounded(n as usize)) as u8,
        FirstSeatPolicy::FixedSeat(fs) => fs.min(n - 1),
        FirstSeatPolicy::HolderOfCardType(target_tid) => {
            let mut found = 0u8;
            for s in 0..n {
                if (target_tid as usize) < MAX_TYPES
                    && st.zone_counts[zone_hand(s) as usize][target_tid as usize] > 0
                {
                    found = s;
                    break;
                }
            }
            found
        }
    };
    st.current_seat = start_seat;
    st.leader_seat = start_seat;
}

pub fn refresh_dynamic_card_attrs(rule: &CompiledRule, st: &mut VmState, rng: &mut FastRng) {
    for tid in 0..rule.num_types {
        st.eff_power[tid] = rule.compute_static_eff_power(tid, &st.counters);
    }
    st.wild_mask = rule.compute_base_wild_mask(&st.counters);

    if let IndicatorWildSpec::FlipMatchBasePower {
        include_cyclic_next,
        min_power,
        max_power,
    } = rule.spec.setup.indicator_wild
    {
        // Peek a card from remaining stock/bonus/deck to determine indicator rank!
        let ind_tid = if (st.stock_cursor as usize) < (st.num_cards as usize) {
            let idx = st.stock_cursor as usize;
            let pub_all = st.public_mask_all();
            st.instances[idx].known_mask |= pub_all;
            st.instances[idx].public_feasible = 1u128 << st.instances[idx].type_id;
            st.instances[idx].type_id
        } else {
            (rng.next_bounded(rule.num_types)) as u8
        };
        st.indicator_type_id = ind_tid as i16;
        let p0 = rule.spec.deck[ind_tid as usize].base_power.clamp(min_power, max_power);
        let span = (max_power - min_power + 1).max(1);
        let p1 = if include_cyclic_next {
            min_power + ((p0 - min_power + 1).rem_euclid(span))
        } else {
            p0
        };
        for c in &rule.spec.deck {
            if c.base_power == p0 || c.base_power == p1 {
                st.wild_mask |= 1u128 << c.id;
            }
        }
    }
}

/// Hydrates a complete conservation-valid `VmState` directly from a mid-game observation snapshot!
pub fn load_snapshot(rule: &CompiledRule, snap: &MidGameSnapshot) -> Result<VmState, String> {
    let n = rule.spec.num_seats;
    if snap.observer_seat >= n {
        return Err(format!("observer_seat {} >= num_seats {}", snap.observer_seat, n));
    }
    if snap.seat_hand_totals.len() != n as usize {
        return Err(format!(
            "seat_hand_totals length {} != num_seats {}",
            snap.seat_hand_totals.len(),
            n
        ));
    }

    let mut st = VmState::zeroed();
    st.num_seats = n;
    st.active_mask = (1u16 << n) - 1;
    st.step_dir = 1;

    // 1. Hydrate `Money` ledger
    let custom_bal = if snap.money_balances.len() == n as usize {
        Some(snap.money_balances.as_slice())
    } else {
        None
    };
    st.money = MoneyLedger::init(&rule.spec.money, n, custom_bal);
    // Reset ante delta since snapshot already provides live mid-game balances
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

    for &(r, v) in &rule.spec.setup.init_counters {
        if (r as usize) < MAX_COUNTERS {
            st.counters[r as usize] = v;
        }
    }
    for &(r, v) in &snap.counters {
        if (r as usize) < MAX_COUNTERS {
            st.counters[r as usize] = v;
        }
    }

    let mut dummy_rng = FastRng::from_seed(snap.seed ^ 0x55AA_55AA);
    for tid in 0..rule.num_types {
        st.eff_power[tid] = rule.compute_static_eff_power(tid, &st.counters);
    }
    st.wild_mask = rule.compute_base_wild_mask(&st.counters);

    // 2. Track remaining card copies from deck `U` to guarantee 100% particle conservation!
    let mut rem_deck = rule.expected_type_counts;
    let pub_all = (1u16 << n) - 1;
    let mut inst_idx = 0usize;

    let emit_known = |st: &mut VmState,
                      idx_cur: &mut usize,
                      rem: &mut [u8; MAX_TYPES],
                      zone: u8,
                      tid: u8,
                      cnt: u8,
                      kmask: u16|
     -> Result<(), String> {
        if (tid as usize) >= rule.num_types {
            return Err(format!("Snapshot card type_id {} out of range", tid));
        }
        if rem[tid as usize] < cnt {
            return Err(format!(
                "Snapshot conservation violation on card '{}': needed {}, only {} left in deck",
                rule.spec.deck[tid as usize].label, cnt, rem[tid as usize]
            ));
        }
        rem[tid as usize] -= cnt;
        let cdef = &rule.spec.deck[tid as usize];
        let feas = if kmask == pub_all {
            1u128 << tid
        } else {
            rule.back_domain_masks[(cdef.back_tag as usize).min(15)]
        };
        for _ in 0..cnt {
            st.instances[*idx_cur] = CardInst {
                type_id: tid,
                zone_id: zone,
                back_tag: cdef.back_tag,
                order_idx: (*idx_cur & 0xFF) as u8,
                known_mask: kmask,
                public_feasible: feas,
            };
            add_histogram(st, zone, tid, 1);
            *idx_cur += 1;
        }
        Ok(())
    };

    // Place observer's own hand
    let obs_zone = zone_hand(snap.observer_seat);
    let obs_bit = 1u16 << snap.observer_seat;
    let mut placed_in_hand = vec![0u16; n as usize];
    for &(tid, cnt) in &snap.observer_hand {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, obs_zone, tid, cnt, obs_bit)?;
        placed_in_hand[snap.observer_seat as usize] += cnt as u16;
    }
    if placed_in_hand[snap.observer_seat as usize] != snap.seat_hand_totals[snap.observer_seat as usize] {
        return Err(format!(
            "Observer seat {} hand cards sum ({}) != seat_hand_totals ({})",
            snap.observer_seat,
            placed_in_hand[snap.observer_seat as usize],
            snap.seat_hand_totals[snap.observer_seat as usize]
        ));
    }

    // Place any publicly revealed cards known inside seats' hands (e.g. Taken bonus cards)
    for (seat, cards) in &snap.public_known_in_hands {
        if *seat >= n {
            continue;
        }
        if *seat == snap.observer_seat {
            for &(tid, mut cnt) in cards {
                for inst in &mut st.instances[..inst_idx] {
                    if cnt == 0 {
                        break;
                    }
                    if inst.zone_id == obs_zone && inst.type_id == tid && inst.known_mask != pub_all {
                        inst.known_mask = pub_all;
                        inst.public_feasible = 1u128 << tid;
                        cnt -= 1;
                    }
                }
            }
        } else {
            let hz = zone_hand(*seat);
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, hz, tid, cnt, pub_all)?;
                placed_in_hand[*seat as usize] += cnt as u16;
            }
        }
    }

    // Place table played cards & open melds
    for &(tid, cnt) in &snap.table_played {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, ZONE_TABLE, tid, cnt, pub_all)?;
    }
    for (seat, cards) in &snap.open_melds {
        if *seat < n {
            let mz = zone_meld(*seat);
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, mz, tid, cnt, pub_all)?;
            }
        }
    }

    // Collect all remaining unseen cards into a pool and shuffle them deterministically
    let mut unseen_pool = Vec::with_capacity(MAX_CARDS);
    for tid in 0..rule.num_types {
        for _ in 0..rem_deck[tid] {
            unseen_pool.push(tid as u8);
        }
    }
    for i in (1..unseen_pool.len()).rev() {
        let j = dummy_rng.next_bounded(i + 1);
        unseen_pool.swap(i, j);
    }

    let mut pool_cur = 0usize;
    // Fill opponents' remaining hidden hand slots
    for s in 0..n {
        if s == snap.observer_seat {
            continue;
        }
        let target_tot = snap.seat_hand_totals[s as usize];
        if placed_in_hand[s as usize] > target_tot {
            return Err(format!(
                "Seat {} public_known_in_hands ({}) exceeds seat_hand_totals ({})",
                s, placed_in_hand[s as usize], target_tot
            ));
        }
        let need_hidden = (target_tot - placed_in_hand[s as usize]) as usize;
        if pool_cur + need_hidden > unseen_pool.len() {
            return Err("Not enough unseen cards left in deck to fill opponent hands".into());
        }
        let hz = zone_hand(s);
        let s_bit = 1u16 << s;
        for _ in 0..need_hidden {
            let tid = unseen_pool[pool_cur];
            pool_cur += 1;
            let cdef = &rule.spec.deck[tid as usize];
            st.instances[inst_idx] = CardInst {
                type_id: tid,
                zone_id: hz,
                back_tag: cdef.back_tag,
                order_idx: (inst_idx & 0xFF) as u8,
                known_mask: s_bit,
                public_feasible: rule.back_domain_masks[(cdef.back_tag as usize).min(15)],
            };
            add_histogram(&mut st, hz, tid, 1);
            inst_idx += 1;
        }
        if target_tot == 0 {
            st.finished_mask |= 1u16 << s;
            st.finish_order[st.finish_count as usize] = s;
            st.finish_count += 1;
        }
    }

    // Fill dead pool slots
    let dead_n = snap.dead_pool_count as usize;
    if pool_cur + dead_n > unseen_pool.len() {
        return Err("Not enough unseen cards left in deck to fill dead_pool_count".into());
    }
    for _ in 0..dead_n {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.spec.deck[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid,
            zone_id: ZONE_DEAD_POOL,
            back_tag: cdef.back_tag,
            order_idx: (inst_idx & 0xFF) as u8,
            known_mask: 0,
            public_feasible: rule.back_domain_masks[(cdef.back_tag as usize).min(15)],
        };
        add_histogram(&mut st, ZONE_DEAD_POOL, tid, 1);
        inst_idx += 1;
    }

    // Remaining unseen cards go into `ZONE_STOCK` (`stock_cursor..stock_end`)
    let stock_start = inst_idx as u16;
    while pool_cur < unseen_pool.len() {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.spec.deck[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid,
            zone_id: ZONE_STOCK,
            back_tag: cdef.back_tag,
            order_idx: (inst_idx & 0xFF) as u8,
            known_mask: 0,
            public_feasible: rule.back_domain_masks[(cdef.back_tag as usize).min(15)],
        };
        add_histogram(&mut st, ZONE_STOCK, tid, 1);
        inst_idx += 1;
    }

    st.num_cards = inst_idx as u16;
    st.stock_cursor = stock_start;
    st.stock_end = (inst_idx
        .saturating_sub(rule.spec.setup.dead_wall_reserve as usize)
        .max(stock_start as usize)) as u16;

    st.leader_seat = snap.leader_seat.min(n - 1);
    for (s, &t) in snap.team_id.iter().enumerate().take(n as usize) {
        st.team_id[s] = t;
        st.team_known_mask[s] = pub_all;
    }
    st.phase_idx = snap.phase_idx.min((rule.spec.phases.len() - 1) as u8);
    st.pending_mode = PendingMode::Sequential;
    st.current_seat = snap.current_seat.min(n - 1);
    if let Some(lp) = snap.last_play {
        st.mem_slots[MEM_LAST_PLAY] = lp;
    }
    st.has_drawn_this_turn = st.zone_totals[zone_hand(st.current_seat) as usize] % 3 == 2;

    Ok(st)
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
fn add_histogram(st: &mut VmState, zone: u8, tid: u8, delta: u8) {
    let z = zone as usize;
    let t = tid as usize;
    st.zone_counts[z][t] += delta;
    st.zone_totals[z] += delta as u16;
    st.zone_presence[z] |= 1u128 << t;
}

#[inline(always)]
fn sub_histogram(st: &mut VmState, zone: u8, tid: u8, delta: u8) {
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
    let n_cards = st.num_cards as usize;
    for idx in 0..n_cards {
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

fn enter_phase(rule: &CompiledRule, st: &mut VmState, phase_idx: usize) {
    if phase_idx >= rule.spec.phases.len() {
        st.pending_mode = PendingMode::Terminal;
        return;
    }
    st.phase_idx = phase_idx as u8;
    match &rule.spec.phases[phase_idx] {
        PhaseSpec::TributeExchange {
            resist_card_count, ..
        } => {
            let prev = &rule.spec.setup.previous_finish_order;
            if prev.len() < 2 {
                // No prior round loser/winner -> auto-advance to next stage!
                enter_phase(rule, st, phase_idx + 1);
                return;
            }
            let winner = prev[0].min(st.num_seats - 1);
            let loser = (*prev.last().unwrap()).min(st.num_seats - 1);
            if winner == loser {
                enter_phase(rule, st, phase_idx + 1);
                return;
            }
            // Check Tribute Resistance (e.g. 双大王抗贡!)
            if let Some((resist_tid, req_cnt)) = *resist_card_count {
                if (resist_tid as usize) < MAX_TYPES {
                    let loser_team = st.team_id[loser as usize];
                    let mut held = 0u8;
                    for s in 0..st.num_seats {
                        if s == loser || (loser_team != 255 && st.team_id[s as usize] == loser_team) {
                            held = held.saturating_add(
                                st.zone_counts[zone_hand(s) as usize][resist_tid as usize],
                            );
                        }
                    }
                    if held >= req_cnt {
                        // Tribute resisted! Loser keeps cards, winner leads!
                        st.leader_seat = winner;
                        st.current_seat = winner;
                        enter_phase(rule, st, phase_idx + 1);
                        return;
                    }
                }
            }
            st.tribute_giver = loser as i8;
            st.tribute_receiver = winner as i8;
            st.tribute_waiting_return = false;
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = loser;
        }

        PhaseSpec::SwapCardsBarrier { .. } => {
            st.pending_mode = PendingMode::SimultaneousBarrier;
            st.barrier_pending_mask = st.active_mask;
            st.swap_picks = [[(0, 0); 4]; MAX_SEATS];
            st.current_seat = 0;
        }

        PhaseSpec::Auction1vRest { .. } => {
            st.pending_mode = PendingMode::Sequential;
            st.auction_highest_bid = 0;
            st.auction_winner = -1;
            st.auction_turns_taken = 0;
            st.auction_can_bid_mask = st.active_mask;
        }

        PhaseSpec::SimultaneousMultiplier { .. } => {
            st.pending_mode = PendingMode::SimultaneousBarrier;
            st.barrier_pending_mask = st.active_mask;
            st.barrier_choices = [1; MAX_SEATS];
            st.barrier_expose = [false; MAX_SEATS];
            st.current_seat = 0;
        }

        PhaseSpec::ClimbingLoop { .. } => {
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = st.leader_seat;
            st.mem_slots[MEM_LAST_PLAY] = MemPlaySlot::default();
            st.consecutive_passes = 0;
        }

        PhaseSpec::DrawDiscardClaimLoop { .. } => {
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = st.leader_seat;
            st.claim_pending_mask = 0;
            st.has_drawn_this_turn = false;
        }
    }
}

pub fn keeper_complete(rule: &CompiledRule, st: &mut VmState) {
    loop {
        if st.pending_mode == PendingMode::Terminal {
            return;
        }
        if st.step_count >= rule.spec.max_steps_guard {
            st.pending_mode = PendingMode::Terminal;
            return;
        }

        let p_idx = st.phase_idx as usize;
        if p_idx >= rule.spec.phases.len() {
            st.pending_mode = PendingMode::Terminal;
            return;
        }

        match &rule.spec.phases[p_idx] {
            PhaseSpec::SwapCardsBarrier { pass_offset, .. } => {
                if st.barrier_pending_mask == 0 {
                    // Atomically execute simultaneous `k`-card transfer with `Shared` visibility!
                    let n = st.num_seats;
                    let off = if *pass_offset == 0 {
                        1
                    } else {
                        (*pass_offset) % n.max(2)
                    }
                    .max(1);
                    let picks = st.swap_picks;
                    for s in 0..n {
                        let src = zone_hand(s);
                        for &(tid, cnt) in &picks[s as usize] {
                            if cnt > 0 {
                                move_cards_by_type(st, src, ZONE_TRICK, tid, cnt, 1u16 << s);
                            }
                        }
                    }
                    for s in 0..n {
                        let dst_seat = (s + off) % n;
                        let dst = zone_hand(dst_seat);
                        let shared_vis = (1u16 << s) | (1u16 << dst_seat);
                        for &(tid, cnt) in &picks[s as usize] {
                            if cnt > 0 {
                                move_cards_by_type(st, ZONE_TRICK, dst, tid, cnt, shared_vis);
                            }
                        }
                    }
                    enter_phase(rule, st, p_idx + 1);
                    continue;
                }
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
                return;
            }

            PhaseSpec::SimultaneousMultiplier { .. } => {
                if st.barrier_pending_mask == 0 {
                    let pub_all = st.public_mask_all();
                    for s in 0..(st.num_seats as usize) {
                        st.money.scale_seat(s as u8, st.barrier_choices[s] as i32);
                        if st.barrier_expose[s] {
                            expose_zone_to_mask(st, zone_hand(s as u8), pub_all);
                        }
                    }
                    enter_phase(rule, st, p_idx + 1);
                    continue;
                }
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
                return;
            }

            PhaseSpec::DrawDiscardClaimLoop {
                wall_exhaust_tenpai_penalty,
                ..
            } => {
                if st.pending_mode == PendingMode::Sequential && !st.has_drawn_this_turn {
                    if st.stock_cursor >= st.stock_end {
                        // Wall exhausted! Optional Tenpai Ready-Hand settlement (流局查叫) via `Money.transfer_matrix`!
                        if *wall_exhaust_tenpai_penalty > 0 {
                            let mut ready_mask = 0u16;
                            let mut unready_mask = 0u16;
                            for s in 0..st.num_seats {
                                if (st.finished_mask & (1u16 << s)) != 0 {
                                    continue;
                                }
                                let hz = zone_hand(s) as usize;
                                if is_ready_hand(rule, &st.zone_counts[hz], st.wild_mask) {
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
                                                mat[u][r] = *wall_exhaust_tenpai_penalty;
                                            }
                                        }
                                    }
                                }
                                st.money.transfer_matrix(&rule.spec.money, &mat);
                            }
                        }
                        st.pending_mode = PendingMode::Terminal;
                        if st.finish_count == 0 {
                            st.winner_team = -1;
                        }
                        return;
                    }
                    let draw_idx = st.stock_cursor as usize;
                    st.stock_cursor += 1;
                    let seat = st.current_seat;
                    move_inst_direct(st, draw_idx, zone_hand(seat), 1u16 << seat);
                    st.has_drawn_this_turn = true;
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

    let p_idx = st.phase_idx as usize;
    match &rule.spec.phases[p_idx] {
        PhaseSpec::TributeExchange {
            return_max_base_power,
            ..
        } => {
            let actor = st.current_seat;
            let hz = zone_hand(actor) as usize;
            let hcounts = &st.zone_counts[hz];
            if !st.tribute_waiting_return {
                // Giver must offer their highest `eff_power` non-wild card!
                let mut max_ep = i16::MIN;
                for tid in 0..rule.num_types {
                    if hcounts[tid] > 0 && (st.wild_mask & (1u128 << tid)) == 0 {
                        max_ep = max_ep.max(st.eff_power[tid]);
                    }
                }
                for tid in 0..rule.num_types {
                    if hcounts[tid] > 0
                        && (st.wild_mask & (1u128 << tid)) == 0
                        && st.eff_power[tid] == max_ep
                    {
                        let mut a = VmAction::empty(ActionKind::GiveTribute, actor);
                        a.declared_key = max_ep;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
                if out.is_empty() {
                    // Fallback if hand only contains wildcards
                    for tid in 0..rule.num_types {
                        if hcounts[tid] > 0 {
                            let mut a = VmAction::empty(ActionKind::GiveTribute, actor);
                            a.push_card(tid as u8, 1);
                            out.push(a);
                            break;
                        }
                    }
                }
            } else {
                // Receiver returns any card with `base_power <= return_max_base_power` (fallback to lowest base_power card)
                let mut min_bp = i16::MAX;
                for tid in 0..rule.num_types {
                    if hcounts[tid] > 0 {
                        let bp = rule.spec.deck[tid].base_power;
                        min_bp = min_bp.min(bp);
                        if bp <= *return_max_base_power {
                            let mut a = VmAction::empty(ActionKind::ReturnTribute, actor);
                            a.declared_key = bp;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        }
                    }
                }
                if out.is_empty() {
                    for tid in 0..rule.num_types {
                        if hcounts[tid] > 0 && rule.spec.deck[tid].base_power == min_bp {
                            let mut a = VmAction::empty(ActionKind::ReturnTribute, actor);
                            a.declared_key = min_bp;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        }
                    }
                }
            }
        }

        PhaseSpec::SwapCardsBarrier {
            card_count,
            same_suit_only,
            ..
        } => {
            let actor = st.barrier_pending_mask.trailing_zeros() as u8;
            let hz = zone_hand(actor) as usize;
            let hcounts = &st.zone_counts[hz];
            let k = (*card_count).clamp(1, 4);
            if *same_suit_only {
                for &s_val in &rule.distinct_suits {
                    let mut suit_sum = 0u8;
                    for tid in 0..rule.num_types {
                        if rule.spec.deck[tid].suit == s_val {
                            suit_sum = suit_sum.saturating_add(hcounts[tid]);
                        }
                    }
                    if suit_sum >= k {
                        // Emit lowest `k` cards in this suit and highest `k` cards in this suit as concise options
                        let mut a_low = VmAction::empty(ActionKind::SelectSwapCards, actor);
                        let mut need = k;
                        for tid in 0..rule.num_types {
                            if need == 0 {
                                break;
                            }
                            if rule.spec.deck[tid].suit == s_val && hcounts[tid] > 0 {
                                let take = hcounts[tid].min(need);
                                a_low.push_card(tid as u8, take);
                                need -= take;
                            }
                        }
                        if a_low.total_cards == k {
                            out.push(a_low);
                        }
                    }
                }
            }
            if out.is_empty() {
                let mut a = VmAction::empty(ActionKind::SelectSwapCards, actor);
                let mut need = k;
                for tid in 0..rule.num_types {
                    if need == 0 {
                        break;
                    }
                    if hcounts[tid] > 0 {
                        let take = hcounts[tid].min(need);
                        a.push_card(tid as u8, take);
                        need -= take;
                    }
                }
                if a.total_cards > 0 {
                    out.push(a);
                }
            }
        }

        PhaseSpec::Auction1vRest {
            max_bid,
            allow_show_hand_mult,
            ..
        } => {
            let actor = st.current_seat;
            out.push(VmAction::empty(ActionKind::Pass, actor));
            for lvl in (st.auction_highest_bid + 1)..=*max_bid {
                let mut a = VmAction::empty(ActionKind::BidOrGrab, actor);
                a.param = lvl as i16;
                a.macro_bucket = lvl;
                out.push(a);
            }
            if let Some(sh_mult) = *allow_show_hand_mult {
                if st.auction_highest_bid < *max_bid {
                    let mut a = VmAction::empty(ActionKind::ShowHandBid, actor);
                    a.param = (*max_bid) as i16;
                    a.declared_key = sh_mult as i16;
                    a.macro_bucket = *max_bid;
                    out.push(a);
                }
            }
        }

        PhaseSpec::SimultaneousMultiplier {
            options,
            multipliers,
        } => {
            let actor = st.barrier_pending_mask.trailing_zeros() as u8;
            if !options.is_empty() {
                for opt in options {
                    // First-Class `Money.require(actor, opt.min_money)` gate!
                    if st.money.require(actor, opt.min_money) {
                        let mut a = VmAction::empty(ActionKind::SetMultiplier, actor);
                        a.param = opt.multiplier.max(1) as i16;
                        a.declared_tier = if opt.expose_hand { 1 } else { 0 };
                        a.macro_bucket = (opt.multiplier.max(1) as u8).min(31);
                        out.push(a);
                    }
                }
            } else {
                for &m in multipliers {
                    let mut a = VmAction::empty(ActionKind::SetMultiplier, actor);
                    a.param = m.max(1) as i16;
                    a.macro_bucket = (m.max(1) as u8).min(31);
                    out.push(a);
                }
            }
            if out.is_empty() {
                let mut a = VmAction::empty(ActionKind::SetMultiplier, actor);
                a.param = 1;
                a.macro_bucket = 1;
                out.push(a);
            }
        }

        PhaseSpec::ClimbingLoop { allow_pass, .. } => {
            let actor = st.current_seat;
            let hz = zone_hand(actor) as usize;
            generate_climbing_actions(
                rule,
                actor,
                &st.zone_counts[hz],
                st.zone_totals[hz],
                &st.eff_power,
                st.wild_mask,
                Some(&st.mem_slots[MEM_LAST_PLAY]),
                *allow_pass,
                out,
            );
            if out.is_empty() && st.mem_slots[MEM_LAST_PLAY].occupied {
                out.push(VmAction::empty(ActionKind::Pass, actor));
            }
        }

        PhaseSpec::DrawDiscardClaimLoop {
            sequence_suits_mask,
            allow_chi_next_only,
            allow_peng,
            allow_gang,
            ..
        } => {
            if st.pending_mode == PendingMode::Sequential {
                let actor = st.current_seat;
                let hz = zone_hand(actor) as usize;
                let hcounts = &st.zone_counts[hz];

                if matches_any_partition_win(rule, hcounts, None, st.wild_mask) {
                    let mut a = VmAction::empty(ActionKind::DeclareSelfWin, actor);
                    a.macro_bucket = 31;
                    out.push(a);
                }

                if *allow_gang && st.stock_cursor < st.stock_end {
                    let mut pm = st.zone_presence[hz];
                    while pm != 0 {
                        let tid = pm.trailing_zeros() as usize;
                        if hcounts[tid] == 4 {
                            let mut a = VmAction::empty(ActionKind::DeclareConcealedQuad, actor);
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
                    let mut a = VmAction::empty(ActionKind::DiscardSingle, actor);
                    a.macro_bucket = 1;
                    a.declared_key = rule.spec.deck[tid as usize].base_power;
                    a.push_card(tid, 1);
                    out.push(a);
                    pm &= pm - 1;
                }
            } else if st.pending_mode == PendingMode::PriorityClaimWindow {
                let actor = st.claim_pending_mask.trailing_zeros() as u8;
                let hz = zone_hand(actor) as usize;
                let hcounts = &st.zone_counts[hz];
                let tile = st.claim_tile_type;

                out.push(VmAction::empty(ActionKind::Pass, actor));

                if matches_any_partition_win(rule, hcounts, Some(tile), st.wild_mask) {
                    let mut a = VmAction::empty(ActionKind::ClaimDiscardWin, actor);
                    a.macro_bucket = 31;
                    a.param = 3;
                    a.push_card(tile, 1);
                    out.push(a);
                }

                if *allow_gang && hcounts[tile as usize] >= 3 && st.stock_cursor < st.stock_end {
                    let mut a = VmAction::empty(ActionKind::ClaimOpenQuad, actor);
                    a.macro_bucket = 29;
                    a.param = 2;
                    a.push_card(tile, 3);
                    out.push(a);
                }
                if *allow_peng && hcounts[tile as usize] >= 2 {
                    let mut a = VmAction::empty(ActionKind::ClaimTriplet, actor);
                    a.macro_bucket = 28;
                    a.param = 2;
                    a.push_card(tile, 2);
                    out.push(a);
                }

                let next_unfin = next_unfinished_seat(st, st.claim_source_seat);
                let is_next = actor == next_unfin;
                if (!*allow_chi_next_only || is_next) && *sequence_suits_mask != 0 {
                    let cdef = &rule.spec.deck[tile as usize];
                    if cdef.suit >= 0
                        && (cdef.suit as u16) < 16
                        && (*sequence_suits_mask & (1u16 << cdef.suit)) != 0
                    {
                        let sc = cdef.seq_coords[0];
                        if let Ok(s_idx) = rule.distinct_suits.binary_search(&cdef.suit) {
                            let smap = &rule.suit_seq_mask[s_idx];
                            let offsets: [(i8, i8); 3] = [(-2, -1), (-1, 1), (1, 2)];
                            for (d1, d2) in offsets {
                                let c1 = sc + d1;
                                let c2 = sc + d2;
                                if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                                    let m1 = smap[c1 as usize];
                                    let m2 = smap[c2 as usize];
                                    if m1 != 0 && m2 != 0 {
                                        let t1 = m1.trailing_zeros() as usize;
                                        let t2 = m2.trailing_zeros() as usize;
                                        if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                            let mut a =
                                                VmAction::empty(ActionKind::ClaimSequence, actor);
                                            a.macro_bucket = 27;
                                            a.param = 1;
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
    }
}

pub fn step(rule: &CompiledRule, st: &mut VmState, action: VmAction) -> Option<FosgEvent> {
    if st.is_terminal() {
        return None;
    }
    st.step_count += 1;
    let p_idx = st.phase_idx as usize;
    let pub_all = st.public_mask_all();
    let mut ev_summary = String::new();
    let mut ev_cards = Vec::new();

    match &rule.spec.phases[p_idx] {
        PhaseSpec::TributeExchange { .. } => {
            let giver = st.tribute_giver as u8;
            let receiver = st.tribute_receiver as u8;
            let tid = action.pairs[0].0;
            if !st.tribute_waiting_return {
                // Tribute card transferred publicly (`known_mask = pub_all`)!
                move_cards_by_type(st, zone_hand(giver), zone_hand(receiver), tid, 1, pub_all);
                ev_cards.push((tid, 1));
                st.tribute_waiting_return = true;
                st.current_seat = receiver;
                ev_summary = format!("Seat {} gave public tribute to Seat {}", giver, receiver);
            } else {
                // Return tribute card transferred with `Shared` 2-player visibility!
                let shared_vis = (1u16 << giver) | (1u16 << receiver);
                move_cards_by_type(
                    st,
                    zone_hand(receiver),
                    zone_hand(giver),
                    tid,
                    1,
                    shared_vis,
                );
                ev_cards.push((tid, 1));
                // Giver leads first after tribute!
                st.leader_seat = giver;
                st.current_seat = giver;
                ev_summary = format!("Seat {} returned private tribute to Seat {}", receiver, giver);
                enter_phase(rule, st, p_idx + 1);
            }
        }

        PhaseSpec::SwapCardsBarrier { .. } => {
            let actor = action.actor;
            let mut slot_arr = [(0u8, 0u8); 4];
            for (i, slot) in slot_arr
                .iter_mut()
                .enumerate()
                .take((action.num_pairs as usize).min(4))
            {
                *slot = action.pairs[i];
            }
            st.swap_picks[actor as usize] = slot_arr;
            st.barrier_pending_mask &= !(1u16 << actor);
            ev_summary = format!("Seat {} selected {} swap cards", actor, action.total_cards);
        }

        PhaseSpec::Auction1vRest {
            max_bid,
            grab_multiplier,
            grab_handicap_reg,
            reveal_bonus_public,
            redeal_on_all_pass_max,
            allow_show_hand_mult,
        } => {
            let actor = st.current_seat;
            match action.kind {
                ActionKind::BidOrGrab | ActionKind::ShowHandBid => {
                    let lvl = action.param as u8;
                    if st.auction_highest_bid > 0 && *grab_multiplier > 1 {
                        st.money.scale_global(&rule.spec.money, *grab_multiplier);
                        if let Some((hreg, hmax)) = *grab_handicap_reg {
                            let v = (st.counters[hreg as usize] + 1).min(hmax);
                            st.counters[hreg as usize] = v;
                        }
                    } else {
                        let base_lvl = (lvl as i32).max(1);
                        if base_lvl > st.money.global_mult {
                            st.money.global_mult = base_lvl.min(rule.spec.money.mult_cap.max(1));
                        }
                    }
                    if action.kind == ActionKind::ShowHandBid {
                        let sh_m = allow_show_hand_mult.unwrap_or(2);
                        expose_zone_to_mask(st, zone_hand(actor), pub_all);
                        st.money.scale_global(&rule.spec.money, sh_m);
                        ev_summary = format!("Seat {} SHOW HAND & bid {} (x{})", actor, lvl, sh_m);
                    } else {
                        ev_summary = format!("Seat {} bid/grab level {}", actor, lvl);
                    }
                    st.auction_highest_bid = lvl;
                    st.auction_winner = actor as i8;
                }
                _ => {
                    st.auction_can_bid_mask &= !(1u16 << actor);
                    ev_summary = format!("Seat {} pass auction", actor);
                }
            }
            st.auction_turns_taken += 1;

            let auction_done = st.auction_highest_bid >= *max_bid
                || st.auction_turns_taken >= st.num_seats
                || st.auction_can_bid_mask == 0;

            if auction_done {
                if st.auction_winner < 0 && st.redeal_count < *redeal_on_all_pass_max {
                    // Everyone passed auction -> automatically reshuffle & redeal!
                    st.redeal_count += 1;
                    let mut rng = FastRng::from_seed(
                        (st.step_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (st.redeal_count as u64 * 0xBF58_476D),
                    );
                    deal_and_reset_zones(rule, st, &mut rng);
                    enter_phase(rule, st, p_idx);
                    ev_summary = format!("All passed auction -> Redeal #{}", st.redeal_count);
                } else {
                    let winner = if st.auction_winner >= 0 {
                        st.auction_winner as u8
                    } else {
                        st.leader_seat
                    };
                    st.leader_seat = winner;
                    for s in 0..(st.num_seats as usize) {
                        st.team_id[s] = if s as u8 == winner { 0 } else { 1 };
                        st.team_known_mask[s] = pub_all;
                    }
                    let vis = if *reveal_bonus_public {
                        pub_all
                    } else {
                        1u16 << winner
                    };
                    let dst = zone_hand(winner);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == ZONE_BONUS {
                            ev_cards.push((st.instances[idx].type_id, 1));
                            move_inst_direct(st, idx, dst, vis);
                        }
                    }
                    enter_phase(rule, st, p_idx + 1);
                }
            } else {
                st.current_seat = next_active_seat(st, actor);
            }
        }

        PhaseSpec::SimultaneousMultiplier { .. } => {
            let actor = action.actor;
            st.barrier_choices[actor as usize] = action.param.max(1);
            st.barrier_expose[actor as usize] = action.declared_tier > 0;
            st.barrier_pending_mask &= !(1u16 << actor);
            ev_summary = format!(
                "Seat {} committed multiplier x{}",
                actor,
                action.param.max(1)
            );
        }

        PhaseSpec::ClimbingLoop {
            allow_pass,
            bomb_mult_min_tier,
            capture_trick_points,
            mult_triggers,
            termination,
            settlement,
            ..
        } => {
            let actor = st.current_seat;
            if action.kind == ActionKind::Pass {
                if !*allow_pass
                    && st.mem_slots[MEM_LAST_PLAY].occupied
                    && st.mem_slots[MEM_LAST_PLAY].card_count == 1
                    && st.mem_slots[MEM_LAST_PLAY].tier == 0
                {
                    let target_key = st.mem_slots[MEM_LAST_PLAY].primary_key;
                    let mut elim_mask = 0u128;
                    for tid in 0..rule.num_types {
                        if st.eff_power[tid] > target_key {
                            elim_mask |= 1u128 << tid;
                        }
                    }
                    let hz = zone_hand(actor);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == hz {
                            st.instances[idx].public_feasible &= !elim_mask;
                        }
                    }
                }

                st.consecutive_passes += 1;
                ev_summary = format!("Seat {} PASS", actor);
                let active_not_finished = count_unfinished_seats(st);
                let trick_owner = st.mem_slots[MEM_LAST_PLAY].owner_seat;
                let needed_passes = if (st.finished_mask & (1u16 << trick_owner)) != 0 {
                    active_not_finished
                } else {
                    active_not_finished.saturating_sub(1)
                };

                if st.consecutive_passes >= needed_passes {
                    if *capture_trick_points && st.trick_points_acc != 0 {
                        st.captured_points[trick_owner as usize] += st.trick_points_acc;
                        st.trick_points_acc = 0;
                    }
                    st.mem_slots[MEM_LAST_PLAY] = MemPlaySlot::default();
                    st.consecutive_passes = 0;
                    if (st.finished_mask & (1u16 << trick_owner)) != 0 {
                        st.current_seat = find_partner_or_next_unfinished(st, trick_owner);
                    } else {
                        st.current_seat = trick_owner;
                    }
                } else {
                    st.current_seat = next_unfinished_seat(st, actor);
                }
            } else {
                let src = zone_hand(actor);
                let mut lead_suit = -1i16;
                for i in 0..(action.num_pairs as usize) {
                    let (tid, cnt) = action.pairs[i];
                    if i == 0 {
                        lead_suit = rule.spec.deck[tid as usize].suit;
                    }
                    if *capture_trick_points {
                        st.trick_points_acc +=
                            (rule.spec.deck[tid as usize].points as i32) * (cnt as i32);
                    }
                    move_cards_by_type(st, src, ZONE_TABLE, tid, cnt, pub_all);
                    ev_cards.push((tid, cnt));
                }

                st.play_counts[actor as usize] = st.play_counts[actor as usize].saturating_add(1);

                if let Some(min_btier) = *bomb_mult_min_tier {
                    if action.declared_tier >= min_btier {
                        st.money.scale_global(&rule.spec.money, 2);
                    }
                }

                st.mem_slots[MEM_LAST_PLAY] = MemPlaySlot {
                    occupied: true,
                    owner_seat: actor,
                    tier: action.declared_tier,
                    primary_key: action.declared_key,
                    shape_sig: action.declared_shape,
                    lead_suit,
                    card_count: action.total_cards,
                    single_type_id: action.pairs[0].0,
                };
                st.consecutive_passes = 0;
                ev_summary = format!(
                    "Seat {} PLAY (tier={}, key={}, cards={})",
                    actor, action.declared_tier, action.declared_key, action.total_cards
                );

                let rem_hand = st.zone_totals[src as usize];
                let thresh = match *termination {
                    ClimbingTerminationSpec::FirstSeatReachesThreshold {
                        non_leader_handicap_reg: Some(hreg),
                    } if actor != st.leader_seat => st.counters[hreg as usize].max(0) as u16,
                    _ => 0u16,
                };

                if rem_hand <= thresh {
                    st.finished_mask |= 1u16 << actor;
                    st.finish_order[st.finish_count as usize] = actor;
                    st.finish_count += 1;

                    let should_end = match *termination {
                        ClimbingTerminationSpec::FirstSeatReachesThreshold { .. } => true,
                        ClimbingTerminationSpec::TeamCompleteFinish => {
                            let my_team = st.team_id[actor as usize];
                            let mut all_my_team_done = true;
                            for s in 0..(st.num_seats as usize) {
                                if st.team_id[s] == my_team
                                    && (st.finished_mask & (1u16 << s)) == 0
                                {
                                    all_my_team_done = false;
                                    break;
                                }
                            }
                            all_my_team_done || (st.finish_count + 1 >= st.num_seats)
                        }
                    };

                    if should_end {
                        if *capture_trick_points && st.trick_points_acc != 0 {
                            st.captured_points[actor as usize] += st.trick_points_acc;
                            st.trick_points_acc = 0;
                        }
                        settle_climbing_money(rule, st, mult_triggers, *settlement);
                        st.pending_mode = PendingMode::Terminal;
                    } else {
                        st.current_seat = next_unfinished_seat(st, actor);
                    }
                } else {
                    st.current_seat = next_unfinished_seat(st, actor);
                }
            }
        }

        PhaseSpec::DrawDiscardClaimLoop {
            self_draw_points,
            discard_win_points,
            gang_instant_points,
            max_winners,
            ..
        } => {
            if st.pending_mode == PendingMode::Sequential {
                let actor = st.current_seat;
                match action.kind {
                    ActionKind::DeclareSelfWin => {
                        let win_team = st.team_id[actor as usize];
                        if st.finish_count == 0 {
                            st.winner_team = win_team as i8;
                        }
                        let pts = *self_draw_points * (st.money.global_mult as i64);
                        let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                        for s in 0..(st.num_seats as usize) {
                            if s as u8 != actor && (st.finished_mask & (1u16 << s)) == 0 {
                                mat[s][actor as usize] = pts;
                            }
                        }
                        st.money.transfer_matrix(&rule.spec.money, &mat);
                        st.money.award_pot(1u16 << actor);

                        st.finished_mask |= 1u16 << actor;
                        st.finish_order[st.finish_count as usize] = actor;
                        st.finish_count += 1;

                        let cap_w = (*max_winners).max(1);
                        if st.finish_count >= cap_w || count_unfinished_seats(st) <= 1 {
                            st.pending_mode = PendingMode::Terminal;
                        } else {
                            // Bloody Mahjong continuation: next unfinished seat draws!
                            st.current_seat = next_unfinished_seat(st, actor);
                            st.has_drawn_this_turn = false;
                        }
                        ev_summary = format!("Seat {} TSUMO (Self-Draw Win!)", actor);
                    }

                    ActionKind::DeclareConcealedQuad => {
                        let tid = action.pairs[0].0;
                        move_cards_by_type(st, zone_hand(actor), zone_meld(actor), tid, 4, pub_all);
                        ev_cards.push((tid, 4));
                        if *gang_instant_points > 0 {
                            let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                            for s in 0..(st.num_seats as usize) {
                                if s as u8 != actor && (st.finished_mask & (1u16 << s)) == 0 {
                                    mat[s][actor as usize] = *gang_instant_points;
                                }
                            }
                            st.money.transfer_matrix(&rule.spec.money, &mat);
                        }
                        st.has_drawn_this_turn = false;
                        ev_summary = format!("Seat {} Concealed Quad (AnGang)", actor);
                    }

                    ActionKind::DiscardSingle => {
                        let tid = action.pairs[0].0;
                        move_cards_by_type(st, zone_hand(actor), ZONE_TABLE, tid, 1, pub_all);
                        ev_cards.push((tid, 1));
                        st.mem_slots[MEM_LAST_DISCARD] = MemPlaySlot {
                            occupied: true,
                            owner_seat: actor,
                            tier: 0,
                            primary_key: rule.spec.deck[tid as usize].base_power,
                            shape_sig: 1,
                            lead_suit: rule.spec.deck[tid as usize].suit,
                            card_count: 1,
                            single_type_id: tid,
                        };
                        ev_summary = format!("Seat {} DISCARD type {}", actor, tid);

                        st.claim_source_seat = actor;
                        st.claim_tile_type = tid;
                        st.claim_best_prio = 0;
                        let mut cand_mask = 0u16;
                        let mut scratch = Vec::with_capacity(8);
                        for s in 0..st.num_seats {
                            if s == actor || (st.finished_mask & (1u16 << s)) != 0 {
                                continue;
                            }
                            let mut probe = *st;
                            probe.pending_mode = PendingMode::PriorityClaimWindow;
                            probe.claim_pending_mask = 1u16 << s;
                            legal_actions(rule, &probe, &mut scratch);
                            if scratch.len() > 1 {
                                cand_mask |= 1u16 << s;
                            }
                        }

                        if cand_mask != 0 {
                            st.pending_mode = PendingMode::PriorityClaimWindow;
                            st.claim_pending_mask = cand_mask;
                            st.current_seat = cand_mask.trailing_zeros() as u8;
                        } else {
                            st.current_seat = next_unfinished_seat(st, actor);
                            st.has_drawn_this_turn = false;
                        }
                    }
                    _ => {}
                }
            } else if st.pending_mode == PendingMode::PriorityClaimWindow {
                let responder = action.actor;
                st.claim_pending_mask &= !(1u16 << responder);
                let prio = match action.kind {
                    ActionKind::ClaimDiscardWin => 3u8,
                    ActionKind::ClaimOpenQuad | ActionKind::ClaimTriplet => 2u8,
                    ActionKind::ClaimSequence => 1u8,
                    _ => 0u8,
                };
                if prio == 0 {
                    ev_summary = format!("Seat {} pass claim", responder);
                } else {
                    ev_summary = format!("Seat {} submitted claim prio {}", responder, prio);
                    if prio > st.claim_best_prio {
                        st.claim_best_prio = prio;
                        st.claim_best_action = action;
                    }
                }

                if st.claim_pending_mask != 0 {
                    st.current_seat = st.claim_pending_mask.trailing_zeros() as u8;
                } else if st.claim_best_prio == 0 {
                    st.pending_mode = PendingMode::Sequential;
                    st.current_seat = next_unfinished_seat(st, st.claim_source_seat);
                    st.has_drawn_this_turn = false;
                } else {
                    let win_act = st.claim_best_action;
                    let winner = win_act.actor;
                    let disc_tile = st.claim_tile_type;
                    let discarder = st.claim_source_seat;

                    match win_act.kind {
                        ActionKind::ClaimDiscardWin => {
                            move_cards_by_type(
                                st,
                                ZONE_TABLE,
                                zone_meld(winner),
                                disc_tile,
                                1,
                                pub_all,
                            );
                            if st.finish_count == 0 {
                                st.winner_team = st.team_id[winner as usize] as i8;
                            }
                            let pts = *discard_win_points * (st.money.global_mult as i64);
                            st.money.transfer_single(&rule.spec.money, discarder, winner, pts);
                            st.money.award_pot(1u16 << winner);

                            st.finished_mask |= 1u16 << winner;
                            st.finish_order[st.finish_count as usize] = winner;
                            st.finish_count += 1;

                            let cap_w = (*max_winners).max(1);
                            if st.finish_count >= cap_w || count_unfinished_seats(st) <= 1 {
                                st.pending_mode = PendingMode::Terminal;
                            } else {
                                st.pending_mode = PendingMode::Sequential;
                                st.current_seat = next_unfinished_seat(st, winner);
                                st.has_drawn_this_turn = false;
                            }
                            ev_summary =
                                format!("Seat {} RON (Win off Seat {}!)", winner, discarder);
                        }

                        ActionKind::ClaimOpenQuad => {
                            move_cards_by_type(
                                st,
                                ZONE_TABLE,
                                zone_meld(winner),
                                disc_tile,
                                1,
                                pub_all,
                            );
                            move_cards_by_type(
                                st,
                                zone_hand(winner),
                                zone_meld(winner),
                                disc_tile,
                                3,
                                pub_all,
                            );
                            if *gang_instant_points > 0 {
                                st.money.transfer_single(
                                    &rule.spec.money,
                                    discarder,
                                    winner,
                                    *gang_instant_points,
                                );
                            }
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.has_drawn_this_turn = false;
                            ev_summary = format!("Seat {} Open Quad (MingGang)", winner);
                        }

                        ActionKind::ClaimTriplet => {
                            move_cards_by_type(
                                st,
                                ZONE_TABLE,
                                zone_meld(winner),
                                disc_tile,
                                1,
                                pub_all,
                            );
                            move_cards_by_type(
                                st,
                                zone_hand(winner),
                                zone_meld(winner),
                                disc_tile,
                                2,
                                pub_all,
                            );
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.has_drawn_this_turn = true;
                            ev_summary = format!("Seat {} PENG", winner);
                        }

                        ActionKind::ClaimSequence => {
                            move_cards_by_type(
                                st,
                                ZONE_TABLE,
                                zone_meld(winner),
                                disc_tile,
                                1,
                                pub_all,
                            );
                            for i in 0..(win_act.num_pairs as usize) {
                                let (tid, cnt) = win_act.pairs[i];
                                move_cards_by_type(
                                    st,
                                    zone_hand(winner),
                                    zone_meld(winner),
                                    tid,
                                    cnt,
                                    pub_all,
                                );
                            }
                            st.pending_mode = PendingMode::Sequential;
                            st.current_seat = winner;
                            st.has_drawn_this_turn = true;
                            ev_summary = format!("Seat {} CHI", winner);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    keeper_complete(rule, st);

    Some(FosgEvent {
        step: st.step_count,
        actor: action.actor,
        summary_pub: ev_summary,
        known_mask: pub_all,
        moved_cards: ev_cards,
    })
}

fn settle_climbing_money(
    rule: &CompiledRule,
    st: &mut VmState,
    mult_triggers: &[MoneyMultTriggerSpec],
    settlement: ClimbingSettlementSpec,
) {
    let first_winner = st.finish_order[0];
    let win_team = st.team_id[first_winner as usize];
    st.winner_team = win_team as i8;
    let leader = st.leader_seat as usize;
    let leader_won = st.team_id[leader] == win_team;

    // 1. Evaluate declarative `Money.scale` end-of-game triggers (e.g. Spring / Anti-Spring!)
    for trig in mult_triggers {
        match *trig {
            MoneyMultTriggerSpec::LeaderWinAndOpponentsZeroPlays { factor } => {
                if leader_won {
                    let opp_plays: u32 = (0..(st.num_seats as usize))
                        .filter(|&s| s != leader)
                        .map(|s| st.play_counts[s] as u32)
                        .sum();
                    if opp_plays == 0 {
                        st.money.scale_global(&rule.spec.money, factor);
                    }
                }
            }
            MoneyMultTriggerSpec::NonLeaderWinAndLeaderAtMostOnePlay { factor } => {
                if !leader_won && st.play_counts[leader] <= 1 {
                    st.money.scale_global(&rule.spec.money, factor);
                }
            }
        }
    }

    // 2. Build raw owed matrix `raw_owed[payer][payee]` and commit via `Money.transfer_matrix`!
    let mut raw_owed = [[0i64; MAX_SEATS]; MAX_SEATS];
    let mut winner_mask = 0u16;
    for s in 0..(st.num_seats as usize) {
        if st.team_id[s] == win_team {
            winner_mask |= 1u16 << s;
        }
    }

    match settlement {
        ClimbingSettlementSpec::AsymmetricMultiplierZeroSum { base_score } => {
            for s in 0..(st.num_seats as usize) {
                if s == leader {
                    continue;
                }
                let edge_stake = base_score
                    .saturating_mul(st.money.global_mult as i64)
                    .saturating_mul(st.money.seat_mult[leader] as i64)
                    .saturating_mul(st.money.seat_mult[s] as i64);
                if leader_won {
                    raw_owed[s][leader] = edge_stake;
                } else {
                    raw_owed[leader][s] = edge_stake;
                }
            }
        }

        ClimbingSettlementSpec::PartnershipFinishOrder {
            double_down_points,
            single_down_points,
            split_down_points,
        } => {
            let mut partner_rank = 3usize;
            for r in 1..(st.finish_count as usize) {
                let s = st.finish_order[r] as usize;
                if st.team_id[s] == win_team {
                    partner_rank = r;
                    break;
                }
            }
            let pts = match partner_rank {
                1 => double_down_points,
                2 => single_down_points,
                _ => split_down_points,
            }
            .saturating_mul(st.money.global_mult as i64);

            // Pair each losing seat 1-to-1 with a winning seat (or split evenly across winning team)
            let mut winners = Vec::with_capacity(st.num_seats as usize);
            let mut losers = Vec::with_capacity(st.num_seats as usize);
            for s in 0..(st.num_seats as usize) {
                if st.team_id[s] == win_team {
                    winners.push(s);
                } else {
                    losers.push(s);
                }
            }
            if winners.len() == losers.len() {
                for (l, w) in losers.into_iter().zip(winners.into_iter()) {
                    raw_owed[l][w] = pts;
                }
            } else if !winners.is_empty() {
                let each = (pts / (winners.len() as i64)).max(1);
                for l in losers {
                    for &w in &winners {
                        raw_owed[l][w] = each;
                    }
                }
            }
        }

        ClimbingSettlementSpec::CapturedPointDifferential { stake_per_point } => {
            // Team total points comparison
            let mut win_pts = 0i64;
            let mut lose_pts = 0i64;
            let mut winners = Vec::new();
            let mut losers = Vec::new();
            for s in 0..(st.num_seats as usize) {
                if st.team_id[s] == win_team {
                    win_pts += st.captured_points[s] as i64;
                    winners.push(s);
                } else {
                    lose_pts += st.captured_points[s] as i64;
                    losers.push(s);
                }
            }
            let diff = (win_pts - lose_pts).max(1);
            let stake = diff
                .saturating_mul(stake_per_point)
                .saturating_mul(st.money.global_mult as i64);
            for (idx, l) in losers.into_iter().enumerate() {
                let w = winners[idx % winners.len()];
                raw_owed[l][w] = stake;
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
        if (st.active_mask & (1u16 << cur)) != 0 {
            return cur as u8;
        }
    }
    from
}

#[inline(always)]
fn count_unfinished_seats(st: &VmState) -> u8 {
    let mask = st.active_mask & !st.finished_mask;
    mask.count_ones() as u8
}

#[inline(always)]
fn next_unfinished_seat(st: &VmState, from: u8) -> u8 {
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
fn find_partner_or_next_unfinished(st: &VmState, finished_seat: u8) -> u8 {
    let my_team = st.team_id[finished_seat as usize];
    let avail = st.active_mask & !st.finished_mask;
    for s in 0..st.num_seats {
        if st.team_id[s as usize] == my_team && (avail & (1u16 << s)) != 0 {
            return s;
        }
    }
    next_unfinished_seat(st, finished_seat)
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
        let _ = step(rule, &mut st, act);
        steps += 1;
    }
    (steps, st)
}

#[inline(always)]
fn pick_heuristic_or_random_idx(actions: &[VmAction], rng: &mut FastRng) -> usize {
    for (idx, a) in actions.iter().enumerate() {
        if matches!(
            a.kind,
            ActionKind::DeclareSelfWin | ActionKind::ClaimDiscardWin
        ) && (rng.next_u64() & 15) != 0
        {
            return idx;
        }
    }
    rng.next_bounded(actions.len())
}

pub fn resample_hidden_for_observer(
    _rule: &CompiledRule,
    st: &VmState,
    observer_seat: u8,
    rng: &mut FastRng,
) -> VmState {
    let mut cloned = *st;
    let obs_bit = 1u16 << observer_seat;
    let n_cards = cloned.num_cards as usize;

    let mut unknown_indices = [0u16; MAX_CARDS];
    let mut unknown_types = [0u8; MAX_CARDS];
    let mut u_len = 0usize;

    for idx in 0..n_cards {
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
        let j = rng.next_bounded(i + 1);
        unknown_types.swap(i, j);
    }

    unknown_indices[..u_len]
        .sort_unstable_by_key(|&idx| cloned.instances[idx as usize].public_feasible.count_ones());

    for slot_pos in 0..u_len {
        let inst_idx = unknown_indices[slot_pos] as usize;
        let feas = cloned.instances[inst_idx].public_feasible;
        let mut chosen_pos = slot_pos;
        for cand_pos in slot_pos..u_len {
            let tid = unknown_types[cand_pos];
            if (feas & (1u128 << tid)) != 0 {
                chosen_pos = cand_pos;
                break;
            }
        }
        unknown_types.swap(slot_pos, chosen_pos);
        let assigned_tid = unknown_types[slot_pos];
        cloned.instances[inst_idx].type_id = assigned_tid;
        let z = cloned.instances[inst_idx].zone_id;
        add_histogram(&mut cloned, z, assigned_tid, 1);
    }

    cloned
}

pub fn observe_state(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: Option<u8>,
) -> PlayerObservation {
    let wild_mask = st.wild_mask;
    let pub_all = st.public_mask_all();

    let project_zone = |zone_id: u8| -> Vec<ObservedCard> {
        let mut list = Vec::new();
        for idx in 0..(st.num_cards as usize) {
            let inst = &st.instances[idx];
            if inst.zone_id != zone_id {
                continue;
            }
            let visible = match observer_seat {
                None => true,
                Some(s) => (inst.known_mask & (1u16 << s)) != 0,
            };
            let pub_known = inst.known_mask == pub_all;
            if visible {
                let cdef = &rule.spec.deck[inst.type_id as usize];
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    known: true,
                    is_public_known_in_hand: pub_known,
                    type_id: Some(inst.type_id),
                    label: cdef.label.clone(),
                    suit: cdef.suit,
                    is_wild: (wild_mask & (1u128 << inst.type_id)) != 0,
                    known_mask: inst.known_mask,
                    feasible_count: inst.public_feasible.count_ones(),
                });
            } else {
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    known: false,
                    is_public_known_in_hand: false,
                    type_id: None,
                    label: "🂠 ?".to_string(),
                    suit: -1,
                    is_wild: false,
                    known_mask: inst.known_mask,
                    feasible_count: inst.public_feasible.count_ones(),
                });
            }
        }
        list.sort_by(|a, b| match (a.type_id, b.type_id) {
            (Some(ta), Some(tb)) => st.eff_power[tb as usize]
                .cmp(&st.eff_power[ta as usize])
                .then_with(|| ta.cmp(&tb)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.inst_idx.cmp(&b.inst_idx),
        });
        list
    };

    let mut unknown_counts = rule.expected_type_counts;
    if let Some(s) = observer_seat {
        let sbit = 1u16 << s;
        for idx in 0..(st.num_cards as usize) {
            let inst = &st.instances[idx];
            if (inst.known_mask & sbit) != 0 {
                unknown_counts[inst.type_id as usize] =
                    unknown_counts[inst.type_id as usize].saturating_sub(1);
            }
        }
    } else {
        unknown_counts = [0; MAX_TYPES];
    }

    let mut unknown_type_pool = Vec::new();
    for tid in 0..rule.num_types {
        if unknown_counts[tid] > 0 {
            unknown_type_pool.push((
                tid as u8,
                rule.spec.deck[tid].label.clone(),
                unknown_counts[tid],
            ));
        }
    }

    let mut seats = Vec::with_capacity(st.num_seats as usize);
    for s in 0..st.num_seats {
        let hz = zone_hand(s);
        let mz = zone_meld(s);
        let mut feas_union = 0u128;
        let mut has_hidden = false;
        for idx in 0..(st.num_cards as usize) {
            let inst = &st.instances[idx];
            if inst.zone_id == hz && inst.known_mask != pub_all {
                feas_union |= inst.public_feasible;
                has_hidden = true;
            }
        }
        let mut deduced_eliminated_labels = Vec::new();
        if has_hidden {
            let elim = rule.all_types_mask & !feas_union;
            if elim != 0 {
                for tid in 0..rule.num_types {
                    if (elim & (1u128 << tid)) != 0 {
                        deduced_eliminated_labels.push(rule.spec.deck[tid].label.clone());
                    }
                }
            }
        }

        seats.push(SeatObservation {
            seat: s,
            team: st.team_id[s as usize],
            hand_count: st.zone_totals[hz as usize],
            hand_cards: project_zone(hz),
            open_meld_cards: project_zone(mz),
            feasible_union_mask_hex: format!("0x{:024x}", feas_union),
            deduced_eliminated_labels,
        });
    }

    let n_usize = st.num_seats as usize;
    let indicator_label = if st.indicator_type_id >= 0
        && (st.indicator_type_id as usize) < rule.spec.deck.len()
    {
        Some(rule.spec.deck[st.indicator_type_id as usize].label.clone())
    } else {
        None
    };

    let money_bal = st.money.balance[..n_usize].to_vec();
    let money_delta = st.money.net_delta[..n_usize].to_vec();

    PlayerObservation {
        observer_seat,
        phase_idx: st.phase_idx,
        pending_mode: st.pending_mode,
        current_seat: st.current_seat,
        step_count: st.step_count,
        redeal_count: st.redeal_count,
        indicator_label,
        global_mult: st.money.global_mult,
        seat_mult: st.money.seat_mult[..n_usize].to_vec(),
        team_id: st.team_id[..n_usize].to_vec(),
        money_balance: money_bal.clone(),
        money_entry_cap: st.money.entry_cap[..n_usize].to_vec(),
        money_net_delta: money_delta.clone(),
        money_pot: st.money.pot,
        money_rake: st.money.rake_collected,
        stack: money_bal,
        payoff_delta: money_delta,
        play_counts: st.play_counts[..n_usize].to_vec(),
        captured_points: st.captured_points[..n_usize].to_vec(),
        trick_points_acc: st.trick_points_acc,
        winner_team: st.winner_team,
        counters: st.counters.to_vec(),
        mem_last_play: st.mem_slots[MEM_LAST_PLAY],
        mem_last_discard: st.mem_slots[MEM_LAST_DISCARD],
        stock_remaining: st.stock_end.saturating_sub(st.stock_cursor),
        dead_pool_count: st.zone_totals[ZONE_DEAD_POOL as usize],
        bonus_cards: project_zone(ZONE_BONUS),
        table_cards: project_zone(ZONE_TABLE),
        seats,
        unknown_type_pool,
        conservation_ok: st.verify_conservation(&rule.expected_type_counts),
    }
}
