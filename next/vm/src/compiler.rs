//! LLVM-Inspired 3-Pass VM Compiler (`RuleSpec -> Verified Basic-Block Graph & Target Tables`).
//!
//! - **Pass 1 (`pass1_verify_and_link_blocks`)**: Verifies `Card` dense indexing, `Zone` conservation,
//!   `Money` solvency invariants, `Pattern` card-ID bounds, unique `Block` labels, valid jump targets,
//!   and acyclic zero-step `GuardJump` paths, linking labels into `O(1)` program counter edges.
//! - **Pass 2 (`pass2_canonicalize_and_probe`)**: Emits canonical structural IR tokens and a 16-dim feature probe.
//! - **Pass 3 (`pass3_lower_ir_ops`)**: Emits human-inspectable `Vec<IrOp>` over `Card / Zone / Money / Pattern / Block`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::ir::*;

pub const BLOCK_HALT: u8 = u8::MAX;

#[derive(Clone, Debug)]
pub struct CompiledRule {
    pub spec: RuleSpec,
    /// Pre-linked `(primary_next_pc, alt_else_pc)` for each `BlockSpec` (`BLOCK_HALT` terminates).
    pub block_edges: Vec<(u8, u8)>,
    pub lowered_ir: Vec<IrOp>,
    pub num_types: usize,
    pub total_cards: u16,
    pub expected_type_counts: [u8; MAX_TYPES],
    pub back_domain_masks: [u128; 16],
    pub all_types_mask: u128,
    pub distinct_groups: Vec<i16>,
    pub distinct_ranks: Vec<i16>,
    pub group_coord_mask: Vec<[u128; 32]>,
    pub any_coord_mask: [u128; 32],
    pub canonical_ir_tokens: Vec<u16>,
    pub rule_probe: [f32; 16],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleCompileReport {
    pub title: String,
    pub num_seats: u8,
    pub num_types: usize,
    pub total_cards: u16,
    pub canonical_token_len: usize,
    pub lowered_ir_ops: Vec<String>,
    pub money_mode_summary: String,
    pub rule_probe: [f32; 16],
}

impl CompiledRule {
    pub fn compile(spec: RuleSpec) -> Result<Self, String> {
        let (total_cards, block_edges) = Self::pass1_verify_and_link_blocks(&spec)?;

        let mut expected_type_counts = [0u8; MAX_TYPES];
        let mut back_domain_masks = [0u128; 16];
        let mut all_types_mask = 0u128;
        let mut distinct_groups = Vec::new();
        let mut distinct_ranks = Vec::new();

        for (idx, c) in spec.cards.iter().enumerate() {
            expected_type_counts[idx] = c.count;
            let bit = 1u128 << idx;
            all_types_mask |= bit;
            let bgrp = (c.back_group as usize).min(15);
            back_domain_masks[bgrp] |= bit;

            if c.group >= 0 && !distinct_groups.contains(&c.group) {
                distinct_groups.push(c.group);
            }
            if !distinct_ranks.contains(&c.rank) {
                distinct_ranks.push(c.rank);
            }
        }
        distinct_groups.sort_unstable();
        distinct_ranks.sort_unstable();

        let mut group_coord_mask = vec![[0u128; 32]; distinct_groups.len().max(1)];
        let mut any_coord_mask = [0u128; 32];

        for c in &spec.cards {
            let bit = 1u128 << c.id;
            for &sc in &c.coords {
                if sc >= 0 && (sc as usize) < 32 {
                    any_coord_mask[sc as usize] |= bit;
                    if let Ok(g_idx) = distinct_groups.binary_search(&c.group) {
                        group_coord_mask[g_idx][sc as usize] |= bit;
                    }
                }
            }
        }

        let (canonical_ir_tokens, rule_probe) =
            Self::pass2_canonicalize_and_probe(&spec, total_cards);
        let lowered_ir = Self::pass3_lower_ir_ops(&spec, &block_edges);

        Ok(Self {
            num_types: spec.cards.len(),
            spec,
            block_edges,
            lowered_ir,
            total_cards,
            expected_type_counts,
            back_domain_masks,
            all_types_mask,
            distinct_groups,
            distinct_ranks,
            group_coord_mask,
            any_coord_mask,
            canonical_ir_tokens,
            rule_probe,
        })
    }

    /// Pass 1: Static Conservation, Reference Bounds & Basic-Block Control-Flow Linking.
    fn pass1_verify_and_link_blocks(spec: &RuleSpec) -> Result<(u16, Vec<(u8, u8)>), String> {
        if spec.num_seats < 2 || (spec.num_seats as usize) > MAX_SEATS {
            return Err(format!(
                "Pass1 Error: num_seats {} out of range 2..={}",
                spec.num_seats, MAX_SEATS
            ));
        }
        if spec.cards.is_empty() || spec.cards.len() > MAX_TYPES {
            return Err(format!(
                "Pass1 Error: cards count {} out of range 1..={}",
                spec.cards.len(),
                MAX_TYPES
            ));
        }
        if spec.max_steps_guard == 0 {
            return Err("Pass1 Error: max_steps_guard must be >= 1".into());
        }
        if spec.blocks.is_empty() || spec.blocks.len() > MAX_BLOCKS {
            return Err(format!(
                "Pass1 Error: blocks count {} out of range 1..={}",
                spec.blocks.len(),
                MAX_BLOCKS
            ));
        }

        if spec.money.ante < 0 {
            return Err(format!(
                "Pass1 Error: money.ante ({}) cannot be negative",
                spec.money.ante
            ));
        }
        if !spec.money.allow_negative && spec.money.initial_balance < spec.money.ante {
            return Err(format!(
                "Pass1 Error: initial_balance ({}) < ante ({}) in non-negative money mode",
                spec.money.initial_balance, spec.money.ante
            ));
        }

        let k_types = spec.cards.len();
        let mut total_cards = 0u16;
        for (idx, c) in spec.cards.iter().enumerate() {
            if c.id as usize != idx {
                return Err(format!(
                    "Pass1 Error: CardDef.id must be dense 0..K-1 (expected {}, got {})",
                    idx, c.id
                ));
            }
            if c.count == 0 {
                return Err(format!("Pass1 Error: CardDef '{}' has 0 count", c.label));
            }
            total_cards += c.count as u16;
        }
        if total_cards as usize > MAX_CARDS {
            return Err(format!(
                "Pass1 Error: total physical cards {} exceeds MAX_CARDS {}",
                total_cards, MAX_CARDS
            ));
        }

        let needed_setup = (spec.setup.deal_per_seat as u16) * (spec.num_seats as u16)
            + (spec.setup.aux0_cards as u16)
            + (spec.setup.aux1_cards as u16)
            + (spec.setup.source_tail_reserve as u16);
        if needed_setup > total_cards {
            return Err(format!(
                "Pass1 Error: setup requires {} cards (deal+aux0+aux1+tail_reserve), exceeding total cards {}",
                needed_setup, total_cards
            ));
        }

        match spec.setup.initial_actor {
            InitialActorPolicy::FixedSeat(s) if s >= spec.num_seats => {
                return Err(format!(
                    "Pass1 Error: FixedSeat({}) >= num_seats {}",
                    s, spec.num_seats
                ));
            }
            InitialActorPolicy::HolderOfCard(cid) if (cid as usize) >= k_types => {
                return Err(format!(
                    "Pass1 Error: HolderOfCard({}) >= card types {}",
                    cid, k_types
                ));
            }
            _ => {}
        }

        if let WildSelector::FixedIds(ids) = &spec.wild_selector {
            for &id in ids {
                if (id as usize) >= k_types {
                    return Err(format!(
                        "Pass1 Error: WildSelector card id {} >= card types {}",
                        id, k_types
                    ));
                }
            }
        }

        for pat in &spec.subset_patterns {
            if let SubsetPatternKind::ExactMultiset { required } = &pat.kind {
                if required.is_empty() {
                    return Err(format!(
                        "Pass1 Error: SubsetPattern '{}' ExactMultiset cannot be empty",
                        pat.name
                    ));
                }
                for &(cid, cnt) in required {
                    if (cid as usize) >= k_types || cnt == 0 {
                        return Err(format!(
                            "Pass1 Error: SubsetPattern '{}' invalid card ref ({}, {})",
                            pat.name, cid, cnt
                        ));
                    }
                }
            }
        }

        for ppat in &spec.partition_patterns {
            if let PartitionPatternSpec::CoverSetPlusOneDup { name, required_ids } = ppat {
                for &cid in required_ids {
                    if (cid as usize) >= k_types {
                        return Err(format!(
                            "Pass1 Error: PartitionPattern '{}' card id {} >= {}",
                            name, cid, k_types
                        ));
                    }
                }
            }
        }

        // Build Basic-Block symbol table & resolve edges
        let mut label_map: HashMap<&str, u8> = HashMap::with_capacity(spec.blocks.len());
        for (pc, blk) in spec.blocks.iter().enumerate() {
            let trimmed = blk.id.trim();
            if trimmed.is_empty() || trimmed == "HALT" {
                return Err(format!(
                    "Pass1 Error: invalid block id '{}' at index {}",
                    blk.id, pc
                ));
            }
            if label_map.insert(trimmed, pc as u8).is_some() {
                return Err(format!("Pass1 Error: duplicate block id '{}'", trimmed));
            }
        }

        let resolve_target = |target: &str, from_id: &str| -> Result<u8, String> {
            if target == "HALT" {
                return Ok(BLOCK_HALT);
            }
            label_map.get(target).copied().ok_or_else(|| {
                format!(
                    "Pass1 Error: block '{}' jumps to undefined target block '{}'",
                    from_id, target
                )
            })
        };

        let check_seat_ref = |sr: SeatRef, ctx: &str| -> Result<(), String> {
            if let SeatRef::Fixed(s) = sr {
                if s >= spec.num_seats {
                    return Err(format!(
                        "Pass1 Error in block '{}': SeatRef::Fixed({}) >= num_seats {}",
                        ctx, s, spec.num_seats
                    ));
                }
            }
            Ok(())
        };

        let mut edges = Vec::with_capacity(spec.blocks.len());
        for blk in &spec.blocks {
            let edge = match &blk.kind {
                BlockKind::GuardJump {
                    cond,
                    set_pivot_on_true,
                    then_block,
                    else_block,
                } => {
                    if let Some(sr) = *set_pivot_on_true {
                        check_seat_ref(sr, &blk.id)?;
                    }
                    match *cond {
                        GuardCond::SamePartitionGroup { a, b } => {
                            check_seat_ref(a, &blk.id)?;
                            check_seat_ref(b, &blk.id)?;
                        }
                        GuardCond::PartitionCardCountAtLeast { seat, card_id, .. }
                        | GuardCond::SeatCardCountAtLeast { seat, card_id, .. } => {
                            check_seat_ref(seat, &blk.id)?;
                            if (card_id as usize) >= k_types {
                                return Err(format!(
                                    "Pass1 Error in block '{}': guard card_id {} >= {}",
                                    blk.id, card_id, k_types
                                ));
                            }
                        }
                        GuardCond::RegAtLeast { reg, .. } => {
                            if (reg as usize) >= MAX_REGS {
                                return Err(format!(
                                    "Pass1 Error in block '{}': reg {} >= {}",
                                    blk.id, reg, MAX_REGS
                                ));
                            }
                        }
                        GuardCond::PriorOrderMinLen(_) => {}
                    }
                    (
                        resolve_target(then_block, &blk.id)?,
                        resolve_target(else_block, &blk.id)?,
                    )
                }
                BlockKind::SequentialTransferCard {
                    from_seat,
                    to_seat,
                    set_pivot_to,
                    next_block,
                    ..
                } => {
                    check_seat_ref(*from_seat, &blk.id)?;
                    check_seat_ref(*to_seat, &blk.id)?;
                    if let Some(sr) = *set_pivot_to {
                        check_seat_ref(sr, &blk.id)?;
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::SimultaneousRotateCards {
                    count, next_block, ..
                } => {
                    if *count == 0 || *count > 4 {
                        return Err(format!(
                            "Pass1 Error in block '{}': SimultaneousRotateCards count {} must be in 1..=4",
                            blk.id, count
                        ));
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::SequentialAuction {
                    max_level,
                    instant_max_if_card_count,
                    next_block,
                    ..
                } => {
                    if *max_level == 0 {
                        return Err(format!(
                            "Pass1 Error in block '{}': max_level must be >= 1",
                            blk.id
                        ));
                    }
                    if let Some((cid, _)) = *instant_max_if_card_count {
                        if (cid as usize) >= k_types {
                            return Err(format!(
                                "Pass1 Error in block '{}': instant_max card_id {} >= {}",
                                blk.id, cid, k_types
                            ));
                        }
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::SimultaneousOptions {
                    options,
                    next_block,
                } => {
                    if options.is_empty() {
                        return Err(format!(
                            "Pass1 Error in block '{}': options cannot be empty",
                            blk.id
                        ));
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::SubsetCompareLoop { .. } | BlockKind::DrawInterruptLoop { .. } => {
                    (BLOCK_HALT, BLOCK_HALT)
                }
            };
            edges.push(edge);
        }

        // Verify zero-step `GuardJump` subgraph is strictly acyclic!
        for start_pc in 0..spec.blocks.len() {
            if matches!(spec.blocks[start_pc].kind, BlockKind::GuardJump { .. }) {
                let mut stack = vec![(start_pc as u8, 0u32)];
                while let Some((cur, visited_mask)) = stack.pop() {
                    if cur == BLOCK_HALT {
                        continue;
                    }
                    let bit = 1u32 << (cur as usize);
                    if (visited_mask & bit) != 0 {
                        return Err(format!(
                            "Pass1 Error: cycle detected in zero-step GuardJump blocks involving '{}'",
                            spec.blocks[cur as usize].id
                        ));
                    }
                    if matches!(spec.blocks[cur as usize].kind, BlockKind::GuardJump { .. }) {
                        let (t_pc, e_pc) = edges[cur as usize];
                        let next_mask = visited_mask | bit;
                        stack.push((t_pc, next_mask));
                        stack.push((e_pc, next_mask));
                    }
                }
            }
        }

        Ok((total_cards, edges))
    }

    /// Computes effective comparison rank of `type_id` given VM registers `regs`.
    #[inline(always)]
    pub fn compute_static_eff_rank(&self, type_id: usize, regs: &[i32; MAX_REGS]) -> i16 {
        let base = self.spec.cards[type_id].rank;
        match self.spec.rank_remap {
            RankRemap::None => base,
            RankRemap::MatchRankReg { reg, mapped_rank } => {
                if base as i32 == regs[reg as usize] {
                    mapped_rank
                } else {
                    base
                }
            }
        }
    }

    /// Computes register-driven wildcard bitmask (before dynamic marker reveal).
    #[inline(always)]
    pub fn compute_base_wild_mask(&self, regs: &[i32; MAX_REGS]) -> u128 {
        match &self.spec.wild_selector {
            WildSelector::None => 0,
            WildSelector::FixedIds(ids) => {
                let mut m = 0u128;
                for &id in ids {
                    m |= 1u128 << id;
                }
                m
            }
            WildSelector::MatchGroupAndRankReg { group, reg } => {
                let target_rank = regs[*reg as usize] as i16;
                let mut m = 0u128;
                for c in &self.spec.cards {
                    if c.group == *group && c.rank == target_rank {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
            WildSelector::MatchRankReg { reg } => {
                let target_rank = regs[*reg as usize] as i16;
                let mut m = 0u128;
                for c in &self.spec.cards {
                    if c.rank == target_rank {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
        }
    }

    /// Pass 2: Canonical Structural IR Tokens & 16-Dim Feature Probe.
    fn pass2_canonicalize_and_probe(spec: &RuleSpec, total_cards: u16) -> (Vec<u16>, [f32; 16]) {
        let mut toks = Vec::with_capacity(144);
        toks.push(96);
        toks.push(224 + (spec.num_seats as u16).min(31));
        toks.push(match spec.partition_mode {
            PartitionMode::Independent => 97,
            PartitionMode::AlternatingPairs => 98,
            PartitionMode::DynamicPivotVsRest => 99,
        });
        toks.push(100 + ((total_cards / 8) as u16).min(20));

        let money_flags = (!spec.money.allow_negative as u16)
            | ((spec.money.cap_win_by_own_money as u16) << 1)
            | ((spec.money.max_payout.is_some() as u16) << 2)
            | (((spec.money.ante > 0) as u16) << 3);
        toks.push(160 + money_flags);

        toks.push(match (&spec.wild_selector, spec.setup.marker_wild) {
            (_, MarkerWildSpec::RevealSourceTopMatchRank { .. }) => 125,
            (WildSelector::None, _) => 121,
            (WildSelector::FixedIds(_), _) => 122,
            (WildSelector::MatchGroupAndRankReg { .. }, _) => 123,
            (WildSelector::MatchRankReg { .. }, _) => 124,
        });

        let mut pat_sigs: Vec<(u8, u8)> = spec
            .subset_patterns
            .iter()
            .map(|m| (m.tier, m.macro_bucket))
            .collect();
        pat_sigs.sort_unstable();
        for (tier, bucket) in pat_sigs {
            toks.push(128 + (tier as u16).min(15));
            toks.push(208 + (bucket as u16).min(31));
        }
        toks.push(144 + (spec.partition_patterns.len() as u16).min(7));

        for blk in &spec.blocks {
            let b_tok = match &blk.kind {
                BlockKind::GuardJump { .. } => 149,
                BlockKind::SequentialTransferCard { .. } => 150,
                BlockKind::SimultaneousRotateCards { .. } => 151,
                BlockKind::SequentialAuction { .. } => 152,
                BlockKind::SimultaneousOptions { .. } => 153,
                BlockKind::SubsetCompareLoop { allow_pass, .. } => {
                    if *allow_pass {
                        154
                    } else {
                        155
                    }
                }
                BlockKind::DrawInterruptLoop { .. } => 156,
            };
            toks.push(b_tok);
        }
        toks.push(159);

        let mut p = [0.0f32; 16];
        let tot = (total_cards as f32).max(1.0);
        let dealt = (spec.setup.deal_per_seat as f32) * (spec.num_seats as f32);
        p[0] = spec.num_seats as f32 / 10.0;
        p[1] = tot / 162.0;
        p[2] = (spec.setup.deal_per_seat as f32) / tot;
        p[3] = ((tot - dealt).max(0.0)) / tot;
        p[4] = (spec.setup.aux1_cards as f32 + spec.setup.source_tail_reserve as f32) / tot;
        p[5] = spec.setup.shuffle_cluster_kappa as f32 / 255.0;
        p[6] = match (&spec.wild_selector, spec.setup.marker_wild) {
            (_, MarkerWildSpec::RevealSourceTopMatchRank { cyclic_next: true, .. }) => 8.0 / tot,
            (_, MarkerWildSpec::RevealSourceTopMatchRank { cyclic_next: false, .. }) => 4.0 / tot,
            (WildSelector::None, _) => 0.0,
            (WildSelector::FixedIds(v), _) => (v.len() as f32 * 4.0) / tot,
            (WildSelector::MatchGroupAndRankReg { .. }, _) => 2.0 / tot,
            (WildSelector::MatchRankReg { .. }, _) => 4.0 / tot,
        };
        p[7] = match spec.partition_mode {
            PartitionMode::Independent => 0.0,
            PartitionMode::AlternatingPairs => 0.5,
            PartitionMode::DynamicPivotVsRest => 1.0,
        };
        p[8] = (spec.subset_patterns.len() as f32) / 16.0;
        p[9] = (spec.partition_patterns.len() as f32) / 4.0;
        p[10] = if !spec.money.allow_negative { 1.0 } else { 0.0 };
        p[11] = if spec.money.cap_win_by_own_money { 1.0 } else { 0.0 };
        for blk in &spec.blocks {
            match &blk.kind {
                BlockKind::SequentialAuction { .. } => p[12] = 1.0,
                BlockKind::SequentialTransferCard { .. }
                | BlockKind::SimultaneousRotateCards { .. } => p[13] = 1.0,
                BlockKind::SubsetCompareLoop { .. } => p[14] = 1.0,
                BlockKind::DrawInterruptLoop { .. } => p[15] = 1.0,
                _ => {}
            }
        }

        (toks, p)
    }

    /// Pass 3: Lower Basic-Block Graph into flat inspectable `IrOp` stream.
    fn pass3_lower_ir_ops(spec: &RuleSpec, edges: &[(u8, u8)]) -> Vec<IrOp> {
        let mut ops = Vec::with_capacity(spec.blocks.len() * 2 + 2);
        ops.push(IrOp::MoneyInit {
            initial: spec.money.initial_balance,
            ante: spec.money.ante,
            ante_to_pot: spec.money.ante_to_pot,
            allow_negative: spec.money.allow_negative,
            cap_win_by_own_money: spec.money.cap_win_by_own_money,
            max_payout: spec.money.max_payout,
        });
        ops.push(IrOp::ZoneDeal {
            per_seat: spec.setup.deal_per_seat,
            aux0: spec.setup.aux0_cards,
            aux1: spec.setup.aux1_cards,
            source_tail_reserve: spec.setup.source_tail_reserve,
        });
        for (pc, blk) in spec.blocks.iter().enumerate() {
            ops.push(IrOp::BlockLabel {
                pc: pc as u8,
                id: blk.id.clone(),
            });
            let (e0, e1) = edges[pc];
            match &blk.kind {
                BlockKind::GuardJump { cond, .. } => ops.push(IrOp::BranchCond {
                    cond: format!("{:?}", cond),
                    then_pc: e0,
                    else_pc: e1,
                }),
                BlockKind::SequentialTransferCard { filter, .. } => {
                    ops.push(IrOp::ZoneTransferStep {
                        mode: format!("Sequential({:?})", filter),
                        next_pc: e0,
                    })
                }
                BlockKind::SimultaneousRotateCards {
                    count,
                    same_group,
                    offset,
                    ..
                } => ops.push(IrOp::ZoneTransferStep {
                    mode: format!("Rotate(k={}, same_grp={}, off={})", count, same_group, offset),
                    next_pc: e0,
                }),
                BlockKind::SequentialAuction { max_level, .. } => {
                    ops.push(IrOp::TurnOptionBarrier {
                        mode: format!("SequentialAuction(1..={})", max_level),
                        next_pc: e0,
                    })
                }
                BlockKind::SimultaneousOptions { options, .. } => {
                    ops.push(IrOp::TurnOptionBarrier {
                        mode: format!("SimultaneousOptions(n={})", options.len()),
                        next_pc: e0,
                    })
                }
                BlockKind::SubsetCompareLoop { allow_pass, .. } => {
                    ops.push(IrOp::SubsetLoopKernel {
                        allow_pass: *allow_pass,
                        patterns: spec.subset_patterns.len(),
                    })
                }
                BlockKind::DrawInterruptLoop {
                    max_completions, ..
                } => ops.push(IrOp::InterruptLoopKernel {
                    max_completions: *max_completions,
                    partitions: spec.partition_patterns.len(),
                }),
            }
        }
        ops
    }

    pub fn report(&self) -> RuleCompileReport {
        let lowered_ir_ops = self
            .lowered_ir
            .iter()
            .map(|op| match op {
                IrOp::MoneyInit {
                    initial,
                    ante,
                    ante_to_pot,
                    ..
                } => format!("Money.Init(init={}, ante={}, pot={})", initial, ante, ante_to_pot),
                IrOp::ZoneDeal {
                    per_seat,
                    aux0,
                    aux1,
                    source_tail_reserve,
                } => format!(
                    "Zone.Deal(each={}, aux0={}, aux1={}, tail_res={})",
                    per_seat, aux0, aux1, source_tail_reserve
                ),
                IrOp::BlockLabel { pc, id } => format!("Block[{} @{}]:", pc, id),
                IrOp::BranchCond {
                    cond,
                    then_pc,
                    else_pc,
                } => format!("  br {} ? ->@{} : ->@{}", cond, then_pc, else_pc),
                IrOp::ZoneTransferStep { mode, next_pc } => {
                    format!("  zone.transfer {} ->@{}", mode, next_pc)
                }
                IrOp::TurnOptionBarrier { mode, next_pc } => {
                    format!("  turn.option {} ->@{}", mode, next_pc)
                }
                IrOp::SubsetLoopKernel {
                    allow_pass,
                    patterns,
                } => format!(
                    "  loop.subset_compare(allow_pass={}, patterns={})",
                    allow_pass, patterns
                ),
                IrOp::InterruptLoopKernel {
                    max_completions,
                    partitions,
                } => format!(
                    "  loop.draw_interrupt(max_done={}, partitions={})",
                    max_completions, partitions
                ),
            })
            .collect();

        let money_mode_summary = format!(
            "init={} | ante={}({}) | {} | {} | cap={}",
            self.spec.money.initial_balance,
            self.spec.money.ante,
            if self.spec.money.ante_to_pot {
                "pot"
            } else {
                "fee"
            },
            if self.spec.money.allow_negative {
                "unbounded_signed"
            } else {
                "non_negative_solvency"
            },
            if self.spec.money.cap_win_by_own_money {
                "own_stake_capped"
            } else {
                "uncapped_gain"
            },
            self.spec
                .money
                .max_payout
                .map(|c| c.to_string())
                .unwrap_or_else(|| "inf".into())
        );

        RuleCompileReport {
            title: self.spec.title.clone(),
            num_seats: self.spec.num_seats,
            num_types: self.num_types,
            total_cards: self.total_cards,
            canonical_token_len: self.canonical_ir_tokens.len(),
            lowered_ir_ops,
            money_mode_summary,
            rule_probe: self.rule_probe,
        }
    }
}
