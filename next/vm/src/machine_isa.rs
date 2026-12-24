//! `unigame-vm` v0.9 Pure RISC/VPU Instruction Execution Core:
//! 1. 4-Frame Call/Interrupt Stack (`FrameStack[0..4]`: `CallSub` / `RetSub`)
//! 2. Register `ALU`, Permissioned Partitions, `Money` Scaling & Bilateral `SettleMatrix`
//! 3. Physical Container `site_id` Indexed, Ordered (`Top` / `Bottom`) & Graph-Edge (`edges`) Addressing
//! 4. Multi-Domain & VPU Vector `PlayerYield` (`IntRange`, `DiscreteOptions`, `BoardSite`, `Vpu*`)

use crate::compiler::{CompiledRule, BLOCK_HALT};
use crate::ir::*;
use crate::machine::{
    count_unfinished_seats_public, enter_block_public, expose_zone_to_mask_public,
    find_partner_or_next_unfinished_public, move_cards_by_type_public, move_inst_direct_public,
    next_unfinished_seat_public, refresh_dynamic_attrs, resolve_seat_ref_public,
};
use crate::machine_automaton::{resolve_box_addr, resolve_seat_targets, resolve_vis_mask};
use crate::pattern::{generate_subset_actions, is_ready_for_partition, matches_any_partition};
use crate::state::*;

#[inline(always)]
pub fn read_card_col(c: &CardDef, col: u8) -> i32 {
    match col {
        0..=3 => c.attrs[col as usize] as i32,
        4 => c.group as i32,
        5 => c.rank as i32,
        6 => c.score as i32,
        _ => 0,
    }
}

#[inline(always)]
pub fn is_seat_active(st: &VmState, seat: u8) -> bool {
    seat < st.num_seats && (st.eliminated_mask & (1u16 << seat)) == 0
}

#[inline]
pub fn next_active_seat(st: &VmState, from: u8) -> u8 {
    let n = st.num_seats as i8;
    if n <= 0 {
        return 0;
    }
    let dir = if st.step_dir < 0 { -1 } else { 1 };
    let mut cur = from as i8;
    for _ in 0..st.num_seats {
        cur = (cur + dir).rem_euclid(n);
        if is_seat_active(st, cur as u8) {
            return cur as u8;
        }
    }
    from
}

#[inline]
pub fn active_ring_distance(
    st: &VmState,
    from: u8,
    to: u8,
    out_mod_reg: Option<u8>,
    in_mod_reg: Option<u8>,
) -> i32 {
    if from == to {
        return 0;
    }
    let mut cw = 0i32;
    let mut cur = from;
    for _ in 0..st.num_seats {
        cur = (cur + 1) % st.num_seats;
        if is_seat_active(st, cur) {
            cw += 1;
            if cur == to {
                break;
            }
        }
    }
    let active_cnt = ((st.active_mask & !st.eliminated_mask).count_ones() as i32).max(1);
    let base = cw.min(active_cnt - cw).max(1);
    let o_mod = out_mod_reg
        .and_then(|r| st.seat_regs.get(from as usize)?.get(r as usize).copied())
        .unwrap_or(0);
    let i_mod = in_mod_reg
        .and_then(|r| st.seat_regs.get(to as usize)?.get(r as usize).copied())
        .unwrap_or(0);
    (base + o_mod + i_mod).max(1)
}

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
        VarOperand::RedealCount => st.redeal_count as i32,
        VarOperand::FinishCount => st.finish_count as i32,
        VarOperand::UnfinishedCount => count_unfinished_seats_public(st) as i32,
        VarOperand::LastActionOpCode => st.last_action_op as i32,
        VarOperand::LastActionActor => st.last_action_actor as i32,
        VarOperand::LastActionTier => st.last_action_tier as i32,
        VarOperand::LastActionParam => st.last_action_param as i32,
        VarOperand::PartitionGroupOf(sr) => st.partition_group[res_sr(sr) as usize] as i32,
        VarOperand::PartitionGroupFinished(sr) => {
            let s0 = if matches!(sr, SeatRef::CurrentActor)
                && (st.finished_mask & (1u16 << st.last_action_actor)) != 0
            {
                st.last_action_actor as usize
            } else {
                res_sr(sr) as usize
            };
            let grp = st.partition_group[s0];
            let all_done = grp != 255
                && (0..(st.num_seats as usize)).all(|s| {
                    st.partition_group[s] != grp || (st.finished_mask & (1u16 << s)) != 0
                });
            i32::from(all_done || (st.finish_count + 1 >= st.num_seats))
        }
        VarOperand::EmitCount(sr) => st.emit_counts[res_sr(sr) as usize] as i32,
        VarOperand::NonPivotEmitSum => (0..(st.num_seats as usize))
            .filter(|&s| s != (st.pivot_seat as usize))
            .map(|s| st.emit_counts[s] as i32)
            .sum(),
        VarOperand::TrickPlaysTaken => st.trick_plays_taken as i32,
        VarOperand::InterruptPendingCount => st.interrupt_pending_mask.count_ones() as i32,
        VarOperand::IsTerminalState => i32::from(st.is_terminal()),
        VarOperand::CardAttr { type_reg, col } => {
            let tid = st.regs.get(type_reg as usize).copied().unwrap_or(-1);
            if tid >= 0 && (tid as usize) < rule.num_types {
                read_card_col(&rule.spec.cards[tid as usize], col)
            } else {
                -1
            }
        }
        VarOperand::IsSeatActive(sr) => i32::from(is_seat_active(st, res_sr(sr))),
        VarOperand::NextActiveSeat(sr) => next_active_seat(st, res_sr(sr)) as i32,
        VarOperand::ActiveSeatCount => (st.active_mask & !st.eliminated_mask).count_ones() as i32,
        VarOperand::ActiveGroupCount(grp) => (0..st.num_seats)
            .filter(|&s| is_seat_active(st, s) && st.partition_group[s as usize] == grp)
            .count() as i32,
        VarOperand::BoxHasAttrCol {
            box_addr,
            col,
            val,
        } => {
            let (z, _) = resolve_box_addr(rule, st, box_addr, actor_override);
            let mut pm = st.zone_presence[z as usize];
            let mut sum = 0i32;
            while pm != 0 {
                let tid = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                if tid < rule.num_types && read_card_col(&rule.spec.cards[tid], col) == val as i32 {
                    sum += st.zone_counts[z as usize][tid] as i32;
                }
            }
            sum
        }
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
                if (rule.dyn_attr_regs_mask & (1u16 << r)) != 0 {
                    refresh_dynamic_attrs(rule, st);
                }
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
    let (z, _) = resolve_box_addr(rule, st, addr, None);
    if st.zone_totals[z as usize] == 0 {
        return false;
    }
    let su = site as u16;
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
    match op {
        &KeeperMicroOp::AluCompute {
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
        &KeeperMicroOp::ReduceSeats {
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
        &KeeperMicroOp::TransferMoneyVar {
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
        &KeeperMicroOp::QueryBestPattern {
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
        &KeeperMicroOp::QuerySitePiece {
            box_addr,
            site,
            out_type_var,
            out_rank_var,
        } => {
            let sv = eval_var_operand(rule, st, site, None);
            let (z, _) = resolve_box_addr(rule, st, box_addr, None);
            let hit = if sv >= 0 && st.zone_totals[z as usize] > 0 {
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
        &KeeperMicroOp::SetCurrentSeat { seat, step_offset } => {
            let base = resolve_seat_ref_public(rule, st, seat) as i32;
            let n = (st.num_seats as i32).max(1);
            st.current_seat = (base + (step_offset as i32)).rem_euclid(n) as u8;
        }
        &KeeperMicroOp::SetTerminal { winning_group_var } => {
            if let Some(wv) = winning_group_var {
                st.winning_group = eval_var_operand(rule, st, wv, None).clamp(-1, 127) as i8;
            }
            st.pending_mode = PendingMode::Terminal;
        }
        &KeeperMicroOp::FindCardHolder { card_id, out_var } => {
            let mut found = st.pivot_seat as i32;
            if (card_id as usize) < MAX_TYPES {
                for s in 0..st.num_seats {
                    if st.zone_counts[zone_seat_private(s) as usize][card_id as usize] > 0 {
                        found = s as i32;
                        break;
                    }
                }
            }
            write_var_dest(rule, st, out_var, found, None, None);
        }
        &KeeperMicroOp::SetPartition {
            target,
            group,
            vis,
            set_pivot,
        } => {
            let grp = eval_var_operand(rule, st, group, None).clamp(0, 255) as u8;
            let mask = resolve_seat_targets(rule, st, target);
            for s in 0..st.num_seats {
                if (mask & (1u16 << s)) != 0 {
                    st.partition_group[s as usize] = grp;
                    st.partition_known_mask[s as usize] =
                        resolve_vis_mask(st, vis, Some(s), Some(s));
                    if set_pivot {
                        st.pivot_seat = s;
                        st.current_seat = s;
                    }
                }
            }
        }
        &KeeperMicroOp::SetPartitionByVar {
            seat_var,
            group,
            vis,
            set_pivot,
        } => {
            let raw_s = eval_var_operand(rule, st, seat_var, None);
            let s = if raw_s < 0 {
                st.pivot_seat
            } else {
                (raw_s as u8).min(st.num_seats.saturating_sub(1))
            };
            let grp = eval_var_operand(rule, st, group, None).clamp(0, 255) as u8;
            st.partition_group[s as usize] = grp;
            st.partition_known_mask[s as usize] = resolve_vis_mask(st, vis, Some(s), Some(s));
            if set_pivot {
                st.pivot_seat = s;
                st.current_seat = s;
            }
        }
        &KeeperMicroOp::ExposeBox { target_box, vis } => {
            let (z, owner) = resolve_box_addr(rule, st, target_box, None);
            let m = resolve_vis_mask(st, vis, owner, owner);
            expose_zone_to_mask_public(st, z, m);
        }
        &KeeperMicroOp::ScaleMoney {
            target_seat,
            factor,
            is_floor,
        } => {
            let f = eval_var_operand(rule, st, factor, None).max(1);
            if let Some(sr) = target_seat {
                let s = resolve_seat_ref_public(rule, st, sr);
                st.money.scale_seat(s, f);
            } else if is_floor {
                if f > st.money.global_mult {
                    st.money.global_mult = f.min(rule.spec.money.mult_cap.max(1));
                }
            } else {
                st.money.scale_global(&rule.spec.money, f);
            }
        }
        &KeeperMicroOp::ApplySeatMultipliers {
            factor_seat_reg,
            expose_flag_seat_reg,
        } => {
            let pub_all = st.public_mask_all();
            let freg = (factor_seat_reg as usize).min(MAX_SEAT_REGS - 1);
            for s in 0..st.num_seats {
                let f = st.seat_regs[s as usize][freg].max(1);
                st.money.scale_seat(s, f);
                if let Some(ereg) = expose_flag_seat_reg {
                    if (ereg as usize) < MAX_SEAT_REGS && st.seat_regs[s as usize][ereg as usize] > 0
                    {
                        expose_zone_to_mask_public(st, zone_seat_private(s), pub_all);
                    }
                }
            }
        }
        KeeperMicroOp::ConfigCardMask {
            is_reveal_on_emit,
            card_ids,
        } => {
            let mut m = 0u128;
            for &id in card_ids {
                if (id as usize) < MAX_TYPES {
                    m |= 1u128 << id;
                }
            }
            if *is_reveal_on_emit {
                st.reveal_emit_mask = m;
            } else {
                st.locked_mask = m;
            }
        }
        &KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => {
            st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
            st.consecutive_passes = 0;
            st.opposite_tried = false;
            if set_actor_to_pivot {
                st.current_seat = st.pivot_seat;
            }
        }
        &KeeperMicroOp::RouteAfterSubsetEmit {
            non_pivot_threshold_reg,
            opposite_priority_offset,
            collect_staging_score,
        } => {
            let actor = st.last_action_actor;
            let src = zone_seat_private(actor) as usize;
            let rem_cards = st.zone_totals[src];
            let thresh = match non_pivot_threshold_reg {
                Some(hreg) if actor != st.pivot_seat && (hreg as usize) < MAX_REGS => {
                    st.regs[hreg as usize].max(0) as u16
                }
                _ => 0u16,
            };
            if rem_cards <= thresh && (st.finished_mask & (1u16 << actor)) == 0 {
                st.finished_mask |= 1u16 << actor;
                st.finish_order[st.finish_count as usize] = actor;
                st.finish_count += 1;
                if collect_staging_score && st.staging_score_acc != 0 {
                    st.captured_scores[actor as usize] += st.staging_score_acc;
                    st.staging_score_acc = 0;
                }
            }
            if let Some(off) = opposite_priority_offset {
                let opp = (actor + off) % st.num_seats;
                if opp != actor && (st.finished_mask & (1u16 << opp)) == 0 {
                    st.opposite_tried = true;
                    st.current_seat = opp;
                    return;
                }
            }
            st.current_seat = next_unfinished_seat_public(st, actor);
        }
        &KeeperMicroOp::AdvanceSubsetPass {
            collect_staging_score,
            opposite_priority_offset,
        } => {
            let actor = st.last_action_actor;
            let active_not_finished = count_unfinished_seats_public(st);
            let owner = st.mem_slots[MEM_ACTIVE_SUBSET].owner_seat;
            let needed_passes = if (st.finished_mask & (1u16 << owner)) != 0 {
                active_not_finished
            } else {
                active_not_finished.saturating_sub(1)
            };

            if st.consecutive_passes >= needed_passes {
                if collect_staging_score && st.staging_score_acc != 0 {
                    st.captured_scores[owner as usize] += st.staging_score_acc;
                    st.staging_score_acc = 0;
                }
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
                st.consecutive_passes = 0;
                st.opposite_tried = false;
                st.current_seat = if (st.finished_mask & (1u16 << owner)) != 0 {
                    find_partner_or_next_unfinished_public(st, owner)
                } else {
                    owner
                };
            } else if st.opposite_tried && st.consecutive_passes == 1 {
                let mut nxt = next_unfinished_seat_public(st, owner);
                if nxt == actor {
                    nxt = next_unfinished_seat_public(st, actor);
                }
                st.current_seat = nxt;
            } else {
                let mut nxt = next_unfinished_seat_public(st, actor);
                if st.opposite_tried {
                    if let Some(off) = opposite_priority_offset {
                        let opp = (owner + off) % st.num_seats;
                        if nxt == opp {
                            nxt = next_unfinished_seat_public(st, opp);
                        }
                    }
                }
                st.current_seat = nxt;
            }
        }
        &KeeperMicroOp::SettleMatrix { rule: spec_m } => {
            exec_settle_matrix(rule, st, spec_m);
        }
        &KeeperMicroOp::AdvanceNextUnfinished {
            from_interrupt_source,
        } => {
            let base = if from_interrupt_source {
                st.interrupt_source_seat
            } else {
                st.current_seat
            };
            st.current_seat = next_unfinished_seat_public(st, base);
        }
        &KeeperMicroOp::PreparePartitionClaimInterrupt {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            let emitter = st.last_action_actor;
            let card = st.interrupt_card_type;
            st.interrupt_source_seat = emitter;
            st.interrupt_best_prio = 0;
            let mut cand_mask = 0u16;
            let next_seat = next_unfinished_seat_public(st, emitter);
            for s in 0..st.num_seats {
                if s == emitter || (st.finished_mask & (1u16 << s)) != 0 {
                    continue;
                }
                if seat_has_partition_claim(
                    rule,
                    st,
                    s,
                    card,
                    s == next_seat,
                    chain_groups_mask,
                    chain_next_seat_only,
                    allow_triplet_claim,
                    allow_quad_claim,
                ) {
                    cand_mask |= 1u16 << s;
                }
            }
            st.interrupt_pending_mask = cand_mask;
        }
        &KeeperMicroOp::ResetTrickRound {
            set_leader_to_pivot,
        } => {
            crate::machine_trick::reset_trick_round(st, set_leader_to_pivot);
        }
        KeeperMicroOp::CompleteTrickRound => {
            crate::machine_trick::complete_trick_round(st);
        }
        &KeeperMicroOp::EliminateSeat { seat } => {
            let s = resolve_seat_ref_public(rule, st, seat);
            if s < st.num_seats {
                st.eliminated_mask |= 1u16 << s;
                st.finished_mask |= 1u16 << s;
                st.partition_known_mask[s as usize] = st.public_mask_all();
            }
        }
        _ => {}
    }
}

fn exec_settle_matrix(rule: &CompiledRule, st: &mut VmState, spec_m: MatrixSettleSpec) {
    match spec_m {
        MatrixSettleSpec::PivotAsymmetricZeroSum { unit_stake } => {
            let first_winner = st.finish_order[0];
            let win_grp = st.partition_group[first_winner as usize];
            st.winning_group = win_grp as i8;
            let pivot = st.pivot_seat as usize;
            let pivot_won = st.partition_group[pivot] == win_grp;
            let mut raw_owed = [[0i64; MAX_SEATS]; MAX_SEATS];
            let mut winner_mask = 0u16;
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == win_grp {
                    winner_mask |= 1u16 << s;
                }
                if s == pivot {
                    continue;
                }
                let edge_stake = unit_stake
                    .saturating_mul(st.money.global_mult as i64)
                    .saturating_mul(st.money.seat_mult[pivot] as i64)
                    .saturating_mul(st.money.seat_mult[s] as i64);
                if pivot_won {
                    raw_owed[s][pivot] = edge_stake;
                } else {
                    raw_owed[pivot][s] = edge_stake;
                }
            }
            st.money.transfer_matrix(&rule.spec.money, &raw_owed);
            st.money.award_pot(winner_mask);
        }
        MatrixSettleSpec::PartitionFinishOrder {
            both_top_stake,
            first_third_stake,
            first_last_stake,
        } => {
            let first_winner = st.finish_order[0];
            let win_grp = st.partition_group[first_winner as usize];
            st.winning_group = win_grp as i8;
            let mut partner_rank = 3usize;
            for r in 1..(st.finish_count as usize) {
                if st.partition_group[st.finish_order[r] as usize] == win_grp {
                    partner_rank = r;
                    break;
                }
            }
            let pts = (match partner_rank {
                1 => both_top_stake,
                2 => first_third_stake,
                _ => first_last_stake,
            })
            .saturating_mul(st.money.global_mult as i64);
            let mut raw_owed = [[0i64; MAX_SEATS]; MAX_SEATS];
            let mut winners = [0usize; MAX_SEATS];
            let mut losers = [0usize; MAX_SEATS];
            let (mut nw, mut nl) = (0usize, 0usize);
            let mut winner_mask = 0u16;
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == win_grp {
                    winners[nw] = s;
                    nw += 1;
                    winner_mask |= 1u16 << s;
                } else {
                    losers[nl] = s;
                    nl += 1;
                }
            }
            if nw == nl {
                for i in 0..nl {
                    raw_owed[losers[i]][winners[i]] = pts;
                }
            } else if nw > 0 {
                let each = (pts / (nw as i64)).max(1);
                for &l in &losers[..nl] {
                    for &w in &winners[..nw] {
                        raw_owed[l][w] = each;
                    }
                }
            }
            st.money.transfer_matrix(&rule.spec.money, &raw_owed);
            st.money.award_pot(winner_mask);
        }
        MatrixSettleSpec::CapturedScoreDiff { stake_per_point } => {
            if st.staging_score_acc != 0 {
                st.captured_scores[st.last_action_actor as usize] += st.staging_score_acc;
                st.staging_score_acc = 0;
            }
            let first_winner = st.finish_order[0];
            let win_grp = st.partition_group[first_winner as usize];
            st.winning_group = win_grp as i8;
            let (mut win_pts, mut lose_pts) = (0i64, 0i64);
            let mut winners = [0usize; MAX_SEATS];
            let mut losers = [0usize; MAX_SEATS];
            let (mut nw, mut nl) = (0usize, 0usize);
            let mut winner_mask = 0u16;
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == win_grp {
                    win_pts += st.captured_scores[s] as i64;
                    winners[nw] = s;
                    nw += 1;
                    winner_mask |= 1u16 << s;
                } else {
                    lose_pts += st.captured_scores[s] as i64;
                    losers[nl] = s;
                    nl += 1;
                }
            }
            let stake = (win_pts - lose_pts)
                .max(1)
                .saturating_mul(stake_per_point)
                .saturating_mul(st.money.global_mult as i64);
            let mut raw_owed = [[0i64; MAX_SEATS]; MAX_SEATS];
            if nw > 0 {
                for (idx, &l) in losers[..nl].iter().enumerate() {
                    raw_owed[l][winners[idx % nw]] = stake;
                }
            }
            st.money.transfer_matrix(&rule.spec.money, &raw_owed);
            st.money.award_pot(winner_mask);
        }
        MatrixSettleSpec::ReadyPartitions { stake } => {
            if stake > 0 {
                let mut ready_mask = 0u16;
                let mut unready_mask = 0u16;
                for s in 0..st.num_seats {
                    if (st.finished_mask & (1u16 << s)) != 0 {
                        continue;
                    }
                    let hz = zone_seat_private(s) as usize;
                    if is_ready_for_partition(rule, &st.zone_counts[hz], st.wild_mask) {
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
                                    mat[u][r] = stake;
                                }
                            }
                        }
                    }
                    st.money.transfer_matrix(&rule.spec.money, &mat);
                }
            }
            if st.finish_count == 0 {
                st.winning_group = -1;
            }
        }
        MatrixSettleSpec::PartitionWin { is_self, stake } => {
            let winner = st.current_seat;
            if st.finish_count == 0 {
                st.winning_group = st.partition_group[winner as usize] as i8;
            }
            let pts = stake.saturating_mul(st.money.global_mult as i64);
            if is_self {
                let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                for s in 0..(st.num_seats as usize) {
                    if s as u8 != winner && (st.finished_mask & (1u16 << s)) == 0 {
                        mat[s][winner as usize] = pts;
                    }
                }
                st.money.transfer_matrix(&rule.spec.money, &mat);
            } else {
                let emitter = st.interrupt_source_seat;
                st.money.transfer_single(&rule.spec.money, emitter, winner, pts);
            }
            st.money.award_pot(1u16 << winner);
            if (st.finished_mask & (1u16 << winner)) == 0 {
                st.finished_mask |= 1u16 << winner;
                st.finish_order[st.finish_count as usize] = winner;
                st.finish_count += 1;
            }
        }
        MatrixSettleSpec::InstantAllUnfinished { stake } => {
            if stake > 0 {
                let actor = st.current_seat;
                let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
                for s in 0..(st.num_seats as usize) {
                    if s as u8 != actor && (st.finished_mask & (1u16 << s)) == 0 {
                        mat[s][actor as usize] = stake;
                    }
                }
                st.money.transfer_matrix(&rule.spec.money, &mat);
            }
        }
        MatrixSettleSpec::DirectInterruptEdge { stake } => {
            if stake > 0 {
                let emitter = st.interrupt_source_seat;
                let winner = st.current_seat;
                st.money
                    .transfer_single(&rule.spec.money, emitter, winner, stake);
            }
        }
        MatrixSettleSpec::CapturedTrickScores {
            aux0_mult_single,
            aux0_mult_pair,
            non_pivot_target_score,
            score_step,
            unit_stake,
        } => {
            crate::machine_trick::settle_captured_trick_scores(
                rule,
                st,
                aux0_mult_single,
                aux0_mult_pair,
                non_pivot_target_score,
                score_step,
                unit_stake,
            );
        }
        MatrixSettleSpec::WinningGroupZeroSum {
            winning_group,
            unit_stake,
        } => {
            let wg = eval_var_operand(rule, st, winning_group, None).clamp(0, 255) as u8;
            let pub_all = st.public_mask_all();
            for s in 0..(st.num_seats as usize) {
                st.partition_known_mask[s] = pub_all;
            }
            st.winning_group = wg as i8;
            let stake = unit_stake.saturating_mul(st.money.global_mult as i64);
            let mut owed = [[0i64; MAX_SEATS]; MAX_SEATS];
            let mut winners = [0usize; MAX_SEATS];
            let mut losers = [0usize; MAX_SEATS];
            let (mut nw, mut nl) = (0usize, 0usize);
            let mut winner_mask = 0u16;
            for s in 0..(st.num_seats as usize) {
                if st.partition_group[s] == wg {
                    winners[nw] = s;
                    nw += 1;
                    winner_mask |= 1u16 << s;
                } else {
                    losers[nl] = s;
                    nl += 1;
                }
            }
            if nw > 0 && stake > 0 {
                let each = (stake / (nw as i64)).max(1);
                for &l in &losers[..nl] {
                    for &w in &winners[..nw] {
                        owed[l][w] = each;
                    }
                }
            }
            st.money.transfer_matrix(&rule.spec.money, &owed);
            st.money.award_pot(winner_mask);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn seat_has_partition_claim(
    rule: &CompiledRule,
    st: &VmState,
    actor: u8,
    card: u8,
    is_next: bool,
    chain_groups_mask: u16,
    chain_next_seat_only: bool,
    allow_triplet_claim: bool,
    allow_quad_claim: bool,
) -> bool {
    let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
    if matches_any_partition(rule, hcounts, Some(card), st.wild_mask) {
        return true;
    }
    if allow_quad_claim && hcounts[card as usize] >= 3 && st.source_cursor < st.source_end {
        return true;
    }
    if allow_triplet_claim && hcounts[card as usize] >= 2 {
        return true;
    }
    if (!chain_next_seat_only || is_next) && chain_groups_mask != 0 {
        let cdef = &rule.spec.cards[card as usize];
        if cdef.group >= 0
            && (cdef.group as u16) < 16
            && (chain_groups_mask & (1u16 << cdef.group)) != 0
        {
            let sc = cdef.coords[0];
            if let Ok(g_idx) = rule.distinct_groups.binary_search(&cdef.group) {
                let gmap = &rule.group_coord_mask[g_idx];
                for (d1, d2) in [(-2i8, -1i8), (-1, 1), (1, 2)] {
                    let (c1, c2) = (sc + d1, sc + d2);
                    if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                        let (m1, m2) = (gmap[c1 as usize], gmap[c2 as usize]);
                        if m1 != 0 && m2 != 0 {
                            let (t1, t2) =
                                (m1.trailing_zeros() as usize, m2.trailing_zeros() as usize);
                            if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

pub fn enter_player_yield(
    rule: &CompiledRule,
    st: &mut VmState,
    schedule: &YieldSchedule,
    domain: &YieldDomain,
) {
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
            if !matches!(domain, YieldDomain::VpuPartitionClaim { .. })
                || st.interrupt_pending_mask == 0
            {
                st.interrupt_pending_mask = st.active_mask;
            }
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

    match domain {
        &YieldDomain::IntRange {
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
        YieldDomain::DiscreteOptions {
            options,
            allow_pass,
            instant_max_if_card_count,
            ..
        } => {
            let max_opt_param = options.iter().map(|o| o.param).max().unwrap_or(1);
            let mut must_max = false;
            if let Some((cid, req_c)) = *instant_max_if_card_count {
                if (cid as usize) < MAX_TYPES
                    && st.zone_counts[zone_seat_private(actor) as usize][cid as usize] >= req_c
                {
                    let can_reach_max = options.iter().any(|o| {
                        o.param == max_opt_param
                            && st.money.require(actor, o.min_money)
                            && o.min_var_gt.is_none_or(|gv| {
                                o.param > eval_var_operand(rule, st, gv, Some(actor))
                            })
                    });
                    if can_reach_max {
                        must_max = true;
                    }
                }
            }
            if (*allow_pass || is_intr) && !must_max {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            for opt in options {
                if must_max && opt.param < max_opt_param {
                    continue;
                }
                if !st.money.require(actor, opt.min_money) {
                    continue;
                }
                if let Some(gv) = opt.min_var_gt {
                    if opt.param <= eval_var_operand(rule, st, gv, Some(actor)) {
                        continue;
                    }
                }
                let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                a.param = opt.param.clamp(-32000, 32000) as i16;
                a.declared_shape = opt.param as u32;
                a.declared_tier = opt.tier_tag;
                a.macro_bucket = (opt.param.max(1) as u8).min(31);
                out.push(a);
            }
            if out.is_empty() {
                if *allow_pass || is_intr {
                    out.push(VmAction::empty(ActionOp::Pass, actor));
                } else {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = 1;
                    a.declared_shape = 1;
                    a.macro_bucket = 1;
                    out.push(a);
                }
            }
        }
        &YieldDomain::BoardSite {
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
        &YieldDomain::VpuSubsetCompare { allow_pass, .. } => {
            let hz = zone_seat_private(actor) as usize;
            generate_subset_actions(
                rule,
                actor,
                &st.zone_counts[hz],
                st.zone_totals[hz],
                &st.eff_rank,
                st.wild_mask,
                Some(&st.mem_slots[MEM_ACTIVE_SUBSET]),
                allow_pass,
                out,
            );
            if st.locked_mask != 0 && (st.zone_presence[hz] & !st.locked_mask) != 0 {
                out.retain(|a| {
                    a.op == ActionOp::Pass
                        || (0..(a.num_pairs as usize))
                            .all(|i| (st.locked_mask & (1u128 << a.pairs[i].0)) == 0)
                });
            }
            if out.is_empty() && st.mem_slots[MEM_ACTIVE_SUBSET].occupied {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        &YieldDomain::VpuPartitionTurn { allow_quad_claim } => {
            let hz = zone_seat_private(actor) as usize;
            let hcounts = &st.zone_counts[hz];
            if matches_any_partition(rule, hcounts, None, st.wild_mask) {
                let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                a.param = 0;
                a.macro_bucket = 31;
                out.push(a);
            }
            if allow_quad_claim && st.source_cursor < st.source_end {
                let mut pm = st.zone_presence[hz];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    if hcounts[tid] == 4 {
                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                        a.param = 0;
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
                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                a.macro_bucket = 1;
                a.declared_key = rule.spec.cards[tid as usize].rank;
                a.push_card(tid, 1);
                out.push(a);
                pm &= pm - 1;
            }
        }
        &YieldDomain::VpuPartitionClaim {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
            let card = st.interrupt_card_type;
            out.push(VmAction::empty(ActionOp::Pass, actor));
            if matches_any_partition(rule, hcounts, Some(card), st.wild_mask) {
                let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                a.param = 1;
                a.declared_tier = 3;
                a.macro_bucket = 31;
                a.push_card(card, 1);
                out.push(a);
            }
            if allow_quad_claim && hcounts[card as usize] >= 3 && st.source_cursor < st.source_end {
                let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                a.param = 3;
                a.declared_tier = 2;
                a.macro_bucket = 29;
                a.push_card(card, 3);
                out.push(a);
            }
            if allow_triplet_claim && hcounts[card as usize] >= 2 {
                let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                a.param = 2;
                a.declared_tier = 2;
                a.macro_bucket = 28;
                a.push_card(card, 2);
                out.push(a);
            }
            let is_next = actor == next_unfinished_seat_public(st, st.interrupt_source_seat);
            if (!chain_next_seat_only || is_next) && chain_groups_mask != 0 {
                let cdef = &rule.spec.cards[card as usize];
                if cdef.group >= 0
                    && (cdef.group as u16) < 16
                    && (chain_groups_mask & (1u16 << cdef.group)) != 0
                {
                    let sc = cdef.coords[0];
                    if let Ok(g_idx) = rule.distinct_groups.binary_search(&cdef.group) {
                        let gmap = &rule.group_coord_mask[g_idx];
                        for (d1, d2) in [(-2i8, -1i8), (-1, 1), (1, 2)] {
                            let (c1, c2) = (sc + d1, sc + d2);
                            if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                                let (m1, m2) = (gmap[c1 as usize], gmap[c2 as usize]);
                                if m1 != 0 && m2 != 0 {
                                    let (t1, t2) =
                                        (m1.trailing_zeros() as usize, m2.trailing_zeros() as usize);
                                    if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                                        a.param = 1;
                                        a.declared_tier = 1;
                                        a.macro_bucket = 27;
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
        &YieldDomain::VpuGroupTrickPlay { dominant_group } => {
            crate::machine_trick::legal_actions_trick_follow(rule, st, dominant_group, out);
        }
        YieldDomain::BoxItemTarget {
            from_box,
            allow_pass,
            dynamic_attr_filter,
            filters,
            ..
        } => {
            if *allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let (src_z, _) = resolve_box_addr(rule, st, *from_box, Some(actor));
            if let Some((col, op_var)) = *dynamic_attr_filter {
                let want = eval_var_operand(rule, st, op_var, Some(actor));
                let mut pm = st.zone_presence[src_z as usize];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    if tid >= rule.num_types {
                        continue;
                    }
                    let cdef = &rule.spec.cards[tid];
                    if want < 0 || read_card_col(cdef, col) == want {
                        let aop = if want < 0 {
                            ActionOp::TransferCards
                        } else {
                            ActionOp::EmitSubset
                        };
                        let mut a = VmAction::empty(aop, actor);
                        a.target_seat = actor as i8;
                        a.macro_bucket = if want < 0 { 6 } else { 9 };
                        a.declared_key = cdef.rank;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            } else {
                let mut pm = st.zone_presence[src_z as usize];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    if tid >= rule.num_types {
                        continue;
                    }
                    let cdef = &rule.spec.cards[tid];
                    for (f_idx, flt) in filters.iter().enumerate() {
                        if flt.match_attr0 >= 0 && cdef.attrs[0] != flt.match_attr0 {
                            continue;
                        }
                        let bypassed = flt.bypass_nonzero_reg.is_some_and(|br| {
                            (br as usize) < MAX_SEAT_REGS
                                && st.seat_regs[actor as usize][br as usize] > 0
                        });
                        if !bypassed {
                            if let Some((ra, rb)) = flt.actor_reg_lt_reg {
                                if (ra as usize) < MAX_SEAT_REGS
                                    && (rb as usize) < MAX_SEAT_REGS
                                    && st.seat_regs[actor as usize][ra as usize]
                                        >= st.seat_regs[actor as usize][rb as usize]
                                {
                                    continue;
                                }
                            }
                            if let Some((ra, bound)) = flt.actor_reg_lt_const {
                                if (ra as usize) < MAX_SEAT_REGS
                                    && st.seat_regs[actor as usize][ra as usize] >= bound
                                {
                                    continue;
                                }
                            }
                        }
                        let max_d: Option<i32> = match flt.dist_limit {
                            DistLimit::Unbounded => None,
                            DistLimit::MaxConst(k) => Some(k as i32),
                            DistLimit::MaxActorSeatVar(r) => {
                                let v = st
                                    .seat_regs
                                    .get(actor as usize)
                                    .and_then(|row| row.get(r as usize).copied())
                                    .unwrap_or(1);
                                Some(v.max(1))
                            }
                        };
                        let dist_ok = |t: u8| -> bool {
                            max_d.is_none_or(|md| {
                                active_ring_distance(
                                    st,
                                    actor,
                                    t,
                                    flt.dist_out_mod_reg,
                                    flt.dist_in_mod_reg,
                                ) <= md
                            })
                        };
                        let mut push_act = |tgt: u8, sub_p: i16| {
                            let aop = if flt.install_to_target_public_site_attr1 {
                                ActionOp::ExposeTuple
                            } else {
                                ActionOp::EmitSubset
                            };
                            let mut a = VmAction::empty(aop, actor);
                            a.target_seat = tgt as i8;
                            a.param = if flt.install_to_target_public_site_attr1 {
                                cdef.attrs[1]
                            } else {
                                sub_p
                            };
                            a.macro_bucket = ((f_idx as u8) & 15) + 1;
                            a.declared_key = cdef.rank;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        };
                        match flt.target_scope {
                            TargetScope::SelfSeat => push_act(actor, 0),
                            TargetScope::OtherActive => {
                                for t in 0..st.num_seats {
                                    if t != actor && is_seat_active(st, t) && dist_ok(t) {
                                        push_act(t, 0);
                                    }
                                }
                            }
                            TargetScope::OtherActiveNonEmpty => {
                                for t in 0..st.num_seats {
                                    if t != actor
                                        && is_seat_active(st, t)
                                        && dist_ok(t)
                                        && (st.zone_totals[zone_seat_private(t) as usize] > 0
                                            || st.zone_totals[zone_seat_public(t) as usize] > 0)
                                    {
                                        push_act(t, 0);
                                    }
                                }
                            }
                            TargetScope::OtherActiveWithPublicSite {
                                site,
                                occupied,
                                require_subtarget_within_reg,
                            } => {
                                for t in 0..st.num_seats {
                                    if t == actor || !is_seat_active(st, t) || !dist_ok(t) {
                                        continue;
                                    }
                                    let occ = is_box_site_occupied(
                                        rule,
                                        st,
                                        BoxAddr::SeatSlot {
                                            slot: 1,
                                            seat: SeatRef::Fixed(t),
                                        },
                                        site as i32,
                                    );
                                    if occ != occupied {
                                        continue;
                                    }
                                    if let Some(rreg) = require_subtarget_within_reg {
                                        let reach = st.seat_regs[t as usize]
                                            .get(rreg as usize)
                                            .copied()
                                            .unwrap_or(1)
                                            .max(1);
                                        if let Some(v) = (0..st.num_seats).find(|&v| {
                                            v != t
                                                && is_seat_active(st, v)
                                                && active_ring_distance(
                                                    st,
                                                    t,
                                                    v,
                                                    flt.dist_out_mod_reg,
                                                    flt.dist_in_mod_reg,
                                                ) <= reach
                                        }) {
                                            push_act(t, v as i16);
                                        }
                                    } else {
                                        push_act(t, 0);
                                    }
                                }
                            }
                            TargetScope::EmptyPublicSiteFromAttr1 { self_only } => {
                                let slot_site = cdef.attrs[1].max(0) as i32;
                                if self_only {
                                    let occ = is_box_site_occupied(
                                        rule,
                                        st,
                                        BoxAddr::SeatSlot {
                                            slot: 1,
                                            seat: SeatRef::Fixed(actor),
                                        },
                                        slot_site,
                                    );
                                    if !occ {
                                        push_act(actor, slot_site as i16);
                                    }
                                } else {
                                    for t in 0..st.num_seats {
                                        if t == actor || !is_seat_active(st, t) || !dist_ok(t) {
                                            continue;
                                        }
                                        let occ = is_box_site_occupied(
                                            rule,
                                            st,
                                            BoxAddr::SeatSlot {
                                                slot: 1,
                                                seat: SeatRef::Fixed(t),
                                            },
                                            slot_site,
                                        );
                                        if !occ {
                                            push_act(t, slot_site as i16);
                                        }
                                    }
                                }
                            }
                        }
                    }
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
    mut ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    st.last_action_op = action.op;
    st.last_action_actor = actor;
    st.last_action_tier = action.declared_tier;
    st.last_action_param = action.param;
    let pub_all = st.public_mask_all();
    let val = if action.op == ActionOp::Pass {
        -1
    } else if action.declared_shape != 0 || action.param == 0 {
        action.declared_shape as i32
    } else {
        action.param as i32
    };

    match domain {
        &YieldDomain::IntRange { out_var, .. } => {
            write_var_dest(rule, st, out_var, val, None, Some(actor));
        }
        &YieldDomain::DiscreteOptions {
            out_var,
            out_tier_var,
            ..
        } => {
            write_var_dest(rule, st, out_var, val, None, Some(actor));
            if let Some(t_dst) = out_tier_var {
                let tv = if action.op == ActionOp::Pass {
                    0
                } else {
                    action.declared_tier as i32
                };
                write_var_dest(rule, st, t_dst, tv, None, Some(actor));
            }
        }
        &YieldDomain::BoardSite {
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
                        if let Some(ev) = ev_cards.as_deref_mut() {
                            ev.push((tid, 1));
                        }
                    }
                }
            }
        }
        &YieldDomain::VpuSubsetCompare {
            allow_pass,
            collect_staging_score,
        } => {
            if action.op == ActionOp::Pass {
                if !allow_pass
                    && st.mem_slots[MEM_ACTIVE_SUBSET].occupied
                    && st.mem_slots[MEM_ACTIVE_SUBSET].card_count == 1
                    && st.mem_slots[MEM_ACTIVE_SUBSET].tier == 0
                {
                    let target_key = st.mem_slots[MEM_ACTIVE_SUBSET].primary_key;
                    let mut elim_mask = 0u128;
                    for tid in 0..rule.num_types {
                        if st.eff_rank[tid] > target_key {
                            elim_mask |= 1u128 << tid;
                        }
                    }
                    let hz = zone_seat_private(actor);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == hz {
                            st.instances[idx].public_feasible &= !elim_mask;
                        }
                    }
                }
                st.consecutive_passes = st.consecutive_passes.saturating_add(1);
            } else {
                let src = zone_seat_private(actor);
                let mut lead_group = -1i16;
                for i in 0..(action.num_pairs as usize) {
                    let (tid, cnt) = action.pairs[i];
                    if i == 0 {
                        lead_group = rule.spec.cards[tid as usize].group;
                    }
                    if (st.reveal_emit_mask & (1u128 << tid)) != 0 {
                        st.partition_known_mask[actor as usize] = pub_all;
                    }
                    if collect_staging_score {
                        st.staging_score_acc +=
                            (rule.spec.cards[tid as usize].score as i32) * (cnt as i32);
                    }
                    move_cards_by_type_public(st, src, ZONE_PUBLIC, tid, cnt, pub_all);
                    if let Some(ev) = ev_cards.as_deref_mut() {
                        ev.push((tid, cnt));
                    }
                }
                st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
                    occupied: true,
                    owner_seat: actor,
                    tier: action.declared_tier,
                    primary_key: action.declared_key,
                    shape_sig: action.declared_shape,
                    lead_group,
                    card_count: action.total_cards,
                    single_type_id: action.pairs[0].0,
                };
                st.consecutive_passes = 0;
                st.opposite_tried = false;
            }
        }
        &YieldDomain::VpuPartitionTurn { .. } => match action.op {
            ActionOp::DeclarePartition => {}
            ActionOp::ExposeTuple => {
                let tid = action.pairs[0].0;
                move_cards_by_type_public(
                    st,
                    zone_seat_private(actor),
                    zone_seat_public(actor),
                    tid,
                    4,
                    pub_all,
                );
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 4));
                }
            }
            ActionOp::TransferCards => {
                let tid = action.pairs[0].0;
                move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 1));
                }
                st.mem_slots[MEM_LAST_SINGLE] = MemPlaySlot {
                    occupied: true,
                    owner_seat: actor,
                    tier: 0,
                    primary_key: rule.spec.cards[tid as usize].rank,
                    shape_sig: 1,
                    lead_group: rule.spec.cards[tid as usize].group,
                    card_count: 1,
                    single_type_id: tid,
                };
                st.interrupt_card_type = tid;
            }
            _ => {}
        },
        &YieldDomain::VpuPartitionClaim { .. } => {
            let claimed_card = st.interrupt_card_type;
            st.last_action_op = action.op;
            st.last_action_actor = actor;
            st.last_action_tier = action.declared_tier;
            st.last_action_param = action.param;
            match (action.op, action.param) {
                (ActionOp::DeclarePartition, _) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 3) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    move_cards_by_type_public(
                        st,
                        zone_seat_private(actor),
                        zone_seat_public(actor),
                        claimed_card,
                        3,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 2) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    move_cards_by_type_public(
                        st,
                        zone_seat_private(actor),
                        zone_seat_public(actor),
                        claimed_card,
                        2,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 1) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    for i in 0..(action.num_pairs as usize) {
                        let (tid, cnt) = action.pairs[i];
                        move_cards_by_type_public(
                            st,
                            zone_seat_private(actor),
                            zone_seat_public(actor),
                            tid,
                            cnt,
                            pub_all,
                        );
                    }
                }
                _ => {}
            }
        }
        &YieldDomain::VpuGroupTrickPlay { dominant_group } => {
            crate::machine_trick::apply_vpu_group_trick_play(
                rule,
                st,
                action,
                dominant_group,
                ev_cards,
            );
        }
        YieldDomain::BoxItemTarget {
            from_box,
            to_box,
            vis,
            out_card_var,
            out_target_var,
            out_subtarget_var,
            ..
        } => {
            if action.op == ActionOp::Pass || action.num_pairs == 0 {
                write_var_dest(rule, st, *out_card_var, -1, None, Some(actor));
                if let Some(tv) = *out_target_var {
                    write_var_dest(rule, st, tv, -1, None, Some(actor));
                }
                if let Some(sv) = *out_subtarget_var {
                    write_var_dest(rule, st, sv, -1, None, Some(actor));
                }
            } else {
                let tid = action.pairs[0].0;
                let tgt = if action.target_seat >= 0 {
                    (action.target_seat as u8).min(st.num_seats.saturating_sub(1))
                } else {
                    actor
                };
                write_var_dest(rule, st, *out_card_var, tid as i32, None, Some(actor));
                if let Some(tv) = *out_target_var {
                    write_var_dest(rule, st, tv, tgt as i32, None, Some(actor));
                }
                if let Some(sv) = *out_subtarget_var {
                    write_var_dest(rule, st, sv, action.param as i32, None, Some(actor));
                }
                st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
                if (st.reveal_emit_mask & (1u128 << tid)) != 0 {
                    st.partition_known_mask[actor as usize] = pub_all;
                }
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 1));
                }
                let (src_z, src_o) = resolve_box_addr(rule, st, *from_box, Some(actor));
                let (dst_z, dst_o) = resolve_box_addr(rule, st, *to_box, Some(actor));
                let kmask = resolve_vis_mask(st, *vis, src_o, dst_o);
                if action.op == ActionOp::ExposeTuple {
                    let slot_site = rule.spec.cards[tid as usize].attrs[1].max(0) as u16;
                    let pub_z = zone_seat_public(tgt);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == pub_z && st.instances[idx].site_id == slot_site
                        {
                            move_inst_direct_public(st, idx, dst_z, pub_all);
                            st.instances[idx].site_id = 0;
                        }
                    }
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == src_z && st.instances[idx].type_id == tid {
                            move_inst_direct_public(st, idx, pub_z, pub_all);
                            st.instances[idx].site_id = slot_site;
                            break;
                        }
                    }
                } else {
                    let dst_site = compute_dst_site_id(st, dst_z, SiteSel::Any);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == src_z && st.instances[idx].type_id == tid {
                            move_inst_direct_public(st, idx, dst_z, kmask);
                            st.instances[idx].site_id = dst_site;
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_player_yield(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    schedule: &YieldSchedule,
    domain: &YieldDomain,
    next_pc: u8,
    alt_pc: u8,
    ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    let actor = action.actor;
    match schedule {
        YieldSchedule::Single(_) => {
            apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            enter_block_public(rule, st, next_pc);
        }
        YieldSchedule::SimultaneousAll => {
            apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            st.barrier_pending_mask &= !(1u16 << actor);
            if st.barrier_pending_mask == 0 {
                enter_block_public(rule, st, next_pc);
            } else {
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
            }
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
            } else if st.interrupt_best_prio == 0 {
                st.pending_mode = PendingMode::Sequential;
                enter_block_public(rule, st, alt_pc);
            } else {
                let win_act = st.interrupt_best_action;
                let winner = win_act.actor;
                let saved_actor = st.interrupt_source_seat;
                st.pending_mode = PendingMode::Sequential;
                st.current_seat = winner;
                apply_yield_domain(rule, st, winner, win_act, domain, ev_cards);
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
            }
        }
    }
}
