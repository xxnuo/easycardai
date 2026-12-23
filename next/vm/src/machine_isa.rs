//! `unigame-vm` v0.8 RISC ISA Closure Execution Helpers:
//! 1. 4-Frame Call/Interrupt Stack (`FrameStack[0..4]`: `CallSub` / `RetSub`)
//! 2. Register `ALU` (`AluCompute`, `ReduceSeats`, `TransferMoneyVar`, `QueryBestPattern`, `QuerySitePiece`)
//! 3. Physical Container `site_id` Indexed, Ordered (`Top` / `Bottom`) & Graph-Edge (`edges`) Addressing
//! 4. Multi-Domain `PlayerYield` (`IntRange`, `BoardSite`) & `PriorityInterrupt` Scheduler

use crate::compiler::{CompiledRule, BLOCK_HALT};
use crate::ir::*;
use crate::machine::{
    enter_block_public, move_inst_direct_public, refresh_dynamic_attrs, resolve_seat_ref_public,
};
use crate::machine_automaton::{resolve_box_addr, resolve_seat_targets, resolve_vis_mask};
use crate::pattern::generate_subset_actions;
use crate::state::*;

#[inline]
pub fn eval_var_operand(
    rule: &CompiledRule,
    st: &VmState,
    op: VarOperand,
    actor_override: Option<u8>,
) -> i32 {
    let res_sr = |sr: SeatRef| -> u8 {
        match (sr, actor_override) {
            (SeatRef::CurrentActor, Some(ov)) => ov.min(st.num_seats.saturating_sub(1)),
            _ => resolve_seat_ref_public(rule, st, sr),
        }
    };
    match op {
        VarOperand::Const(v) => v,
        VarOperand::GlobalVar(r) => st.regs.get(r as usize).copied().unwrap_or(0),
        VarOperand::SeatVar { seat, reg } => {
            let s = res_sr(seat) as usize;
            st.seat_regs
                .get(s)
                .and_then(|row| row.get(reg as usize))
                .copied()
                .unwrap_or(0)
        }
        VarOperand::MoneyBalance(sr) => {
            let s = res_sr(sr) as usize;
            st.money.balance[s].clamp(i32::MIN as i64, i32::MAX as i64) as i32
        }
        VarOperand::MoneyPot => st.money.pot.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        VarOperand::BoxCount(addr) => {
            let (z, _) = resolve_box_addr(rule, st, addr, actor_override);
            if z == ZONE_SOURCE {
                st.source_end.saturating_sub(st.source_cursor) as i32
            } else {
                st.zone_totals[z as usize] as i32
            }
        }
        VarOperand::NumSeats => st.num_seats as i32,
        VarOperand::SeatIndex(sr) => res_sr(sr) as i32,
        VarOperand::FrameDepth => st.frame_depth as i32,
    }
}

#[inline]
pub fn write_var_dest(
    rule: &CompiledRule,
    st: &mut VmState,
    dst: VarDest,
    val: i32,
    vis_opt: Option<BoxVisSpec>,
    actor_override: Option<u8>,
) {
    match dst {
        VarDest::GlobalVar(r) => {
            if (r as usize) < MAX_REGS {
                st.regs[r as usize] = val;
                if let Some(vis) = vis_opt {
                    st.reg_vis[r as usize] = resolve_vis_mask(st, vis, None, None);
                }
                refresh_dynamic_attrs(rule, st);
            }
        }
        VarDest::SeatVar { target, reg } => {
            if (reg as usize) >= MAX_SEAT_REGS {
                return;
            }
            let mask = match (target, actor_override) {
                (SeatTarget::OneSeat(SeatRef::CurrentActor), Some(ov)) => {
                    1u16 << ov.min(st.num_seats.saturating_sub(1))
                }
                _ => resolve_seat_targets(rule, st, target),
            };
            for s in 0..st.num_seats {
                if (mask & (1u16 << s)) != 0 {
                    st.seat_regs[s as usize][reg as usize] = val;
                    if let Some(vis) = vis_opt {
                        st.seat_reg_vis[s as usize][reg as usize] =
                            resolve_vis_mask(st, vis, Some(s), Some(s));
                    }
                }
            }
        }
    }
}

#[inline]
pub fn eval_alu_binop(op: AluBinOp, a: i32, b: i32) -> i32 {
    match op {
        AluBinOp::Add => a.saturating_add(b),
        AluBinOp::Sub => a.saturating_sub(b),
        AluBinOp::Mul => a.saturating_mul(b),
        AluBinOp::Div => if b == 0 { 0 } else { a.wrapping_div(b) },
        AluBinOp::Mod => if b == 0 { 0 } else { a.wrapping_rem(b) },
        AluBinOp::Min => a.min(b),
        AluBinOp::Max => a.max(b),
        AluBinOp::BitAnd => a & b,
        AluBinOp::BitOr => a | b,
        AluBinOp::CmpEq => i32::from(a == b),
        AluBinOp::CmpGt => i32::from(a > b),
        AluBinOp::CmpGe => i32::from(a >= b),
    }
}

#[inline]
pub fn eval_cmp_op(op: CmpOp, a: i32, b: i32) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

#[inline]
pub fn is_box_site_occupied(rule: &CompiledRule, st: &VmState, addr: BoxAddr, site: i32) -> bool {
    if site < 0 {
        return false;
    }
    let su = site as u16;
    let (z, _) = resolve_box_addr(rule, st, addr, None);
    st.instances[..(st.num_cards as usize)]
        .iter()
        .any(|inst| inst.zone_id == z && inst.site_id == su)
}

#[inline]
pub fn exec_call_sub(st: &mut VmState, target_pc: u8, return_pc: u8, restore_actor: bool) -> u8 {
    let d = st.frame_depth as usize;
    if d >= MAX_CALL_FRAMES {
        return BLOCK_HALT;
    }
    st.frame_stack[d] = CallFrame {
        return_pc,
        saved_actor: st.current_seat,
        restore_actor,
        pad: 0,
    };
    st.frame_depth += 1;
    target_pc
}

#[inline]
pub fn exec_ret_sub(st: &mut VmState, fallback_pc: u8) -> u8 {
    if st.frame_depth == 0 {
        return fallback_pc;
    }
    st.frame_depth -= 1;
    let frame = st.frame_stack[st.frame_depth as usize];
    if frame.restore_actor {
        st.current_seat = frame.saved_actor;
    }
    frame.return_pc
}

pub fn pick_inst_in_zone(st: &VmState, src_z: u8, sel: SiteSel) -> Option<usize> {
    let n = st.num_cards as usize;
    match sel {
        SiteSel::Any => (0..n).find(|&i| st.instances[i].zone_id == src_z),
        SiteSel::Top => {
            if src_z == ZONE_SOURCE {
                let start = st.source_cursor as usize;
                (start..n).find(|&i| st.instances[i].zone_id == ZONE_SOURCE)
            } else if st.box_ordered[src_z as usize] {
                (0..n)
                    .filter(|&i| st.instances[i].zone_id == src_z)
                    .max_by_key(|&i| st.instances[i].site_id)
            } else {
                (0..n).find(|&i| st.instances[i].zone_id == src_z)
            }
        }
        SiteSel::Bottom => {
            if src_z == ZONE_SOURCE {
                (0..n).rev().find(|&i| st.instances[i].zone_id == ZONE_SOURCE)
            } else if st.box_ordered[src_z as usize] {
                (0..n)
                    .filter(|&i| st.instances[i].zone_id == src_z)
                    .min_by_key(|&i| st.instances[i].site_id)
            } else {
                (0..n).rev().find(|&i| st.instances[i].zone_id == src_z)
            }
        }
        SiteSel::Exact(su) => {
            (0..n).find(|&i| st.instances[i].zone_id == src_z && st.instances[i].site_id == su)
        }
        SiteSel::FromVar(r) => {
            let v = st.regs.get(r as usize).copied().unwrap_or(-1);
            if v < 0 {
                None
            } else {
                let su = v as u16;
                (0..n).find(|&i| st.instances[i].zone_id == src_z && st.instances[i].site_id == su)
            }
        }
    }
}

pub fn compute_dst_site_id(st: &VmState, dst_z: u8, to_site: SiteSel) -> u16 {
    let n = st.num_cards as usize;
    match to_site {
        SiteSel::Exact(su) => su,
        SiteSel::FromVar(r) => st.regs.get(r as usize).copied().unwrap_or(0).max(0) as u16,
        SiteSel::Top => {
            let cur_max = (0..n)
                .filter(|&i| st.instances[i].zone_id == dst_z)
                .map(|i| st.instances[i].site_id)
                .max();
            cur_max.map_or(0, |m| m.saturating_add(1))
        }
        SiteSel::Bottom => 0,
        SiteSel::Any => {
            if st.box_ordered[dst_z as usize] {
                let cur_max = (0..n)
                    .filter(|&i| st.instances[i].zone_id == dst_z)
                    .map(|i| st.instances[i].site_id)
                    .max();
                cur_max.map_or(0, |m| m.saturating_add(1))
            } else {
                0
            }
        }
    }
}

pub fn exec_keeper_v08_op(rule: &CompiledRule, st: &mut VmState, op: &KeeperMicroOp) {
    match *op {
        KeeperMicroOp::AluCompute {
            dst,
            op: bin,
            lhs,
            rhs,
            vis,
        } => {
            let a = eval_var_operand(rule, st, lhs, None);
            let b = eval_var_operand(rule, st, rhs, None);
            let res = eval_alu_binop(bin, a, b);
            write_var_dest(rule, st, dst, res, Some(vis), None);
        }
        KeeperMicroOp::ReduceSeats {
            dst,
            reg,
            mode,
            filter_nonzero_reg,
        } => {
            if (reg as usize) >= MAX_SEAT_REGS {
                return;
            }
            let mut acc_sum: i32 = 0;
            let mut acc_max: i32 = i32::MIN;
            let mut acc_min: i32 = i32::MAX;
            let mut acc_nz: i32 = 0;
            let mut best_seat: i32 = -1;
            let mut any = false;
            for s in 0..(st.num_seats as usize) {
                if let Some(freg) = filter_nonzero_reg {
                    if (freg as usize) < MAX_SEAT_REGS && st.seat_regs[s][freg as usize] == 0 {
                        continue;
                    }
                }
                any = true;
                let v = st.seat_regs[s][reg as usize];
                acc_sum = acc_sum.saturating_add(v);
                if v > acc_max {
                    acc_max = v;
                    best_seat = s as i32;
                }
                if v < acc_min {
                    acc_min = v;
                }
                if v != 0 {
                    acc_nz += 1;
                }
            }
            let out_v = match mode {
                ReduceMode::Sum => acc_sum,
                ReduceMode::Max => if any { acc_max } else { 0 },
                ReduceMode::Min => if any { acc_min } else { 0 },
                ReduceMode::CountNonZero => acc_nz,
                ReduceMode::ArgMaxSeat => best_seat,
            };
            write_var_dest(rule, st, dst, out_v, None, None);
        }
        KeeperMicroOp::TransferMoneyVar {
            from_seat,
            to_seat,
            amount,
        } => {
            let raw = (eval_var_operand(rule, st, amount, None) as i64).max(0);
            if raw == 0 {
                return;
            }
            match (from_seat, to_seat) {
                (Some(fs), None) => {
                    let s = resolve_seat_ref_public(rule, st, fs) as usize;
                    let paid = if rule.spec.money.allow_negative {
                        raw
                    } else {
                        raw.min(st.money.balance[s].max(0))
                    };
                    st.money.balance[s] -= paid;
                    st.money.net_delta[s] -= paid;
                    st.money.pot += paid;
                }
                (None, Some(ts)) => {
                    let s = resolve_seat_ref_public(rule, st, ts) as usize;
                    let paid = raw.min(st.money.pot.max(0));
                    st.money.pot -= paid;
                    st.money.balance[s] += paid;
                    st.money.net_delta[s] += paid;
                }
                (Some(fs), Some(ts)) => {
                    let a = resolve_seat_ref_public(rule, st, fs);
                    let b = resolve_seat_ref_public(rule, st, ts);
                    st.money.transfer_single(&rule.spec.money, a, b, raw);
                }
                (None, None) => {}
            }
        }
        KeeperMicroOp::QueryBestPattern {
            box_a,
            box_b,
            out_score_var,
        } => {
            let (za, _) = resolve_box_addr(rule, st, box_a, None);
            let mut merged = st.zone_counts[za as usize];
            let mut total = st.zone_totals[za as usize];
            if let Some(bb) = box_b {
                let (zb, _) = resolve_box_addr(rule, st, bb, None);
                if zb != za {
                    for t in 0..rule.num_types {
                        merged[t] = merged[t].saturating_add(st.zone_counts[zb as usize][t]);
                    }
                    total = total.saturating_add(st.zone_totals[zb as usize]);
                }
            }
            let mut cands = Vec::with_capacity(32);
            generate_subset_actions(
                rule,
                st.current_seat,
                &merged,
                total,
                &st.eff_rank,
                st.wild_mask,
                None,
                false,
                &mut cands,
            );
            let best_score = cands
                .iter()
                .map(|a| {
                    (a.declared_tier as i32) * 100_000
                        + (a.declared_key as i32 + 100) * 100
                        + (a.total_cards as i32)
                })
                .max()
                .unwrap_or(0);
            write_var_dest(rule, st, out_score_var, best_score, None, None);
        }
        KeeperMicroOp::QuerySitePiece {
            box_addr,
            site,
            out_type_var,
            out_rank_var,
        } => {
            let sv = eval_var_operand(rule, st, site, None);
            let (z, _) = resolve_box_addr(rule, st, box_addr, None);
            let hit = if sv >= 0 {
                let su = sv as u16;
                st.instances[..(st.num_cards as usize)]
                    .iter()
                    .find(|inst| inst.zone_id == z && inst.site_id == su)
                    .map(|inst| inst.type_id)
            } else {
                None
            };
            if let Some(tdst) = out_type_var {
                write_var_dest(rule, st, tdst, hit.map_or(-1, |t| t as i32), None, None);
            }
            if let Some(rdst) = out_rank_var {
                let rnk = hit.map_or(-1, |t| st.eff_rank[t as usize] as i32);
                write_var_dest(rule, st, rdst, rnk, None, None);
            }
        }
        KeeperMicroOp::SetCurrentSeat { seat, step_offset } => {
            let base = resolve_seat_ref_public(rule, st, seat) as i32;
            let n = (st.num_seats as i32).max(1);
            st.current_seat = (base + (step_offset as i32)).rem_euclid(n) as u8;
        }
        KeeperMicroOp::SetTerminal { winning_group_var } => {
            if let Some(wv) = winning_group_var {
                st.winning_group = eval_var_operand(rule, st, wv, None).clamp(-1, 127) as i8;
            }
            st.pending_mode = PendingMode::Terminal;
        }
        _ => {}
    }
}

pub fn enter_player_yield(rule: &CompiledRule, st: &mut VmState, schedule: &YieldSchedule) {
    match schedule {
        YieldSchedule::Single(sr) => {
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = resolve_seat_ref_public(rule, st, *sr);
        }
        YieldSchedule::SimultaneousAll => {
            st.pending_mode = PendingMode::SimultaneousBarrier;
            st.barrier_pending_mask = st.active_mask;
            st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
        }
        YieldSchedule::PriorityInterrupt { origin_seat, .. } => {
            let orig = resolve_seat_ref_public(rule, st, *origin_seat);
            st.pending_mode = PendingMode::PriorityInterrupt;
            st.interrupt_source_seat = orig;
            st.interrupt_pending_mask = st.active_mask;
            st.interrupt_best_prio = 0;
            st.interrupt_best_action = VmAction::empty(ActionOp::Pass, orig);
            st.current_seat = st.interrupt_pending_mask.trailing_zeros() as u8;
        }
    }
}

pub fn legal_actions_player_yield(
    rule: &CompiledRule,
    st: &VmState,
    schedule: &YieldSchedule,
    domain: &YieldDomain,
    out: &mut Vec<VmAction>,
) {
    let actor = match schedule {
        YieldSchedule::Single(_) => st.current_seat,
        YieldSchedule::SimultaneousAll => st.barrier_pending_mask.trailing_zeros() as u8,
        YieldSchedule::PriorityInterrupt { .. } => st.interrupt_pending_mask.trailing_zeros() as u8,
    };
    let is_intr = matches!(schedule, YieldSchedule::PriorityInterrupt { .. });

    match *domain {
        YieldDomain::IntRange {
            min_val,
            max_val,
            step_unit,
            allow_pass,
            ..
        } => {
            if allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let lo = eval_var_operand(rule, st, min_val, Some(actor));
            let hi = eval_var_operand(rule, st, max_val, Some(actor));
            if hi >= lo {
                let step = step_unit.max(1);
                let steps_total = ((hi as i64 - lo as i64) / (step as i64)) + 1;
                let push_int_opt = |buf: &mut Vec<VmAction>, v: i32, idx_bucket: u8| {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = v.clamp(-32000, 32000) as i16;
                    a.declared_shape = v as u32;
                    a.declared_tier = 1;
                    a.macro_bucket = idx_bucket.min(31);
                    buf.push(a);
                };
                if steps_total <= 12 {
                    for k in 0..steps_total {
                        let v = (lo as i64 + k * (step as i64)) as i32;
                        push_int_opt(out, v, (k as u8) + 1);
                    }
                } else {
                    // Geometric ladder `[lo, lo+step, lo+2*step, lo+4*step, ..., hi]` (exact min, pot steps, & exact All-In `hi`!)
                    push_int_opt(out, lo, 1);
                    let mut mult = 1i64;
                    let mut b_idx = 2u8;
                    while b_idx < 14 {
                        let cand = lo as i64 + mult * (step as i64);
                        if cand >= hi as i64 {
                            break;
                        }
                        push_int_opt(out, cand as i32, b_idx);
                        mult *= 2;
                        b_idx += 1;
                    }
                    if hi > lo {
                        push_int_opt(out, hi, b_idx);
                    }
                }
            } else if out.is_empty() {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        YieldDomain::BoardSite {
            target_box,
            site_filter,
            allow_pass,
            ..
        } => {
            if allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let (tz, _) = resolve_box_addr(rule, st, target_box, Some(actor));
            let n_sites = st.box_sites[tz as usize].max(1);
            let mut occ = [false; 512];
            for inst in &st.instances[..(st.num_cards as usize)] {
                if inst.zone_id == tz && (inst.site_id as usize) < 512 {
                    occ[inst.site_id as usize] = true;
                }
            }
            for s_id in 0..n_sites.min(512) {
                let is_occ = occ[s_id as usize];
                let ok = match site_filter {
                    SiteFilter::EmptyOnly => !is_occ,
                    SiteFilter::OccupiedOnly => is_occ,
                    SiteFilter::AdjacentAlongEdges {
                        box_decl_slot,
                        per_seat,
                        from_site_var,
                        allow_occupied,
                    } => {
                        if is_occ && !allow_occupied {
                            false
                        } else {
                            let from_s = eval_var_operand(rule, st, from_site_var, Some(actor));
                            from_s >= 0
                                && rule
                                    .spec
                                    .setup
                                    .boxes
                                    .iter()
                                    .find(|b| b.slot == box_decl_slot && b.per_seat == per_seat)
                                    .is_some_and(|b| {
                                        let fs = from_s as u16;
                                        b.edges.iter().any(|&(u, v)| {
                                            (u == fs && v == s_id) || (v == fs && u == s_id)
                                        })
                                    })
                        }
                    }
                };
                if ok {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = s_id as i16;
                    a.declared_shape = s_id as u32;
                    a.declared_tier = 1;
                    a.macro_bucket = ((s_id & 30) as u8) + 1;
                    out.push(a);
                }
            }
            if out.is_empty() {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
    }
}

fn apply_yield_domain(
    rule: &CompiledRule,
    st: &mut VmState,
    actor: u8,
    action: VmAction,
    domain: &YieldDomain,
    ev_cards: &mut Vec<(u8, u8)>,
) -> String {
    let val = if action.op == ActionOp::Pass {
        -1
    } else if action.declared_shape != 0 || action.param == 0 {
        action.declared_shape as i32
    } else {
        action.param as i32
    };
    match *domain {
        YieldDomain::IntRange { out_var, .. } => {
            write_var_dest(rule, st, out_var, val, None, Some(actor));
            format!("Seat {} YIELD_INT {}", actor, val)
        }
        YieldDomain::BoardSite {
            target_box,
            move_from_box,
            move_from_site,
            out_site_var,
            vis,
            ..
        } => {
            write_var_dest(rule, st, out_site_var, val, None, Some(actor));
            if val >= 0 {
                if let Some(fbox) = move_from_box {
                    let (src_z, src_o) = resolve_box_addr(rule, st, fbox, Some(actor));
                    let (dst_z, dst_o) = resolve_box_addr(rule, st, target_box, Some(actor));
                    if let Some(idx) = pick_inst_in_zone(st, src_z, move_from_site) {
                        let tid = st.instances[idx].type_id;
                        if src_z == ZONE_SOURCE && idx == (st.source_cursor as usize) {
                            st.source_cursor = st.source_cursor.saturating_add(1);
                        }
                        let kmask = resolve_vis_mask(st, vis, src_o, dst_o);
                        move_inst_direct_public(st, idx, dst_z, kmask);
                        st.instances[idx].site_id = val as u16;
                        ev_cards.push((tid, 1));
                    }
                }
            }
            format!("Seat {} YIELD_SITE {}", actor, val)
        }
    }
}

pub fn step_player_yield(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    schedule: &YieldSchedule,
    domain: &YieldDomain,
    next_pc: u8,
    alt_pc: u8,
    ev_cards: &mut Vec<(u8, u8)>,
) -> String {
    let actor = action.actor;
    match schedule {
        YieldSchedule::Single(_) => {
            let summary = apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            enter_block_public(rule, st, next_pc);
            summary
        }
        YieldSchedule::SimultaneousAll => {
            let summary = apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            st.barrier_pending_mask &= !(1u16 << actor);
            if st.barrier_pending_mask == 0 {
                enter_block_public(rule, st, next_pc);
            } else {
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
            }
            summary
        }
        YieldSchedule::PriorityInterrupt {
            origin_seat,
            push_return_block,
            ..
        } => {
            st.interrupt_pending_mask &= !(1u16 << actor);
            if action.op != ActionOp::Pass {
                let n = st.num_seats.max(1);
                let orig = resolve_seat_ref_public(rule, st, *origin_seat);
                let cw_dist = (actor + n - orig) % n;
                let prio = (action.declared_tier.max(1)).saturating_mul(16) + (n - cw_dist);
                if prio > st.interrupt_best_prio {
                    st.interrupt_best_prio = prio;
                    st.interrupt_best_action = action;
                }
            }
            if st.interrupt_pending_mask != 0 {
                st.current_seat = st.interrupt_pending_mask.trailing_zeros() as u8;
                format!("Seat {} INTERRUPT_POLL", actor)
            } else if st.interrupt_best_prio == 0 {
                enter_block_public(rule, st, alt_pc);
                "INTERRUPT_ALL_PASS".into()
            } else {
                let win_act = st.interrupt_best_action;
                let winner = win_act.actor;
                let saved_actor = st.interrupt_source_seat;
                st.current_seat = winner;
                let summary = apply_yield_domain(rule, st, winner, win_act, domain, ev_cards);
                if let Some(ret_lbl) = push_return_block {
                    let ret_pc = rule
                        .spec
                        .blocks
                        .iter()
                        .position(|b| &b.id == ret_lbl)
                        .map_or(alt_pc, |i| i as u8);
                    let d = st.frame_depth as usize;
                    if d < MAX_CALL_FRAMES {
                        st.frame_stack[d] = CallFrame {
                            return_pc: ret_pc,
                            saved_actor,
                            restore_actor: true,
                            pad: 0,
                        };
                        st.frame_depth += 1;
                    }
                }
                enter_block_public(rule, st, next_pc);
                summary
            }
        }
    }
}
