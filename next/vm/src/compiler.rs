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
    pub behavior_table: [Option<CardBehaviorKind>; MAX_TYPES],
    pub gpu_compatible: bool,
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

        let mut behavior_table = [None; MAX_TYPES];
        let mut has_cpu_only_block = false;
        for blk in &spec.blocks {
            match &blk.kind {
                BlockKind::TargetedRuleLoop { rules, .. } => {
                    has_cpu_only_block = true;
                    for r in rules {
                        if (r.card_id as usize) < MAX_TYPES {
                            behavior_table[r.card_id as usize] = Some(r.behavior);
                        }
                    }
                }
                BlockKind::TrickFollowLoop { .. }
                | BlockKind::SecretPartitionAssign { .. }
                | BlockKind::Aux0Exchange { .. }
                | BlockKind::CallSub { .. }
                | BlockKind::RetSub { .. }
                | BlockKind::PlayerYield { .. } => {
                    has_cpu_only_block = true;
                }
                BlockKind::KeeperOp { op, .. }
                    if !matches!(
                        op,
                        KeeperMicroOp::SetGlobalVar { .. }
                            | KeeperMicroOp::SetSeatVar { .. }
                            | KeeperMicroOp::SetVisVar { .. }
                            | KeeperMicroOp::MoveBox {
                                from_site: SiteSel::Any,
                                to_site: SiteSel::Any,
                                ..
                            }
                    ) =>
                {
                    has_cpu_only_block = true;
                }
                BlockKind::SubsetCompareLoop {
                    locked_card_ids,
                    reveal_partition_on_emit_ids,
                    opposite_priority_offset,
                    ..
                } if !locked_card_ids.is_empty()
                    || !reveal_partition_on_emit_ids.is_empty()
                    || opposite_priority_offset.is_some() =>
                {
                    has_cpu_only_block = true;
                }
                _ => {}
            }
        }
        let gpu_compatible =
            spec.num_seats <= 4 && spec.blocks.len() <= 16 && !has_cpu_only_block;

        let rule_probe = Self::pass2_compute_probe(&spec, total_cards);
        let lowered_ir = Self::pass3_lower_ir_ops(&spec, &block_edges);

        let mut compiled = Self {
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
            behavior_table,
            gpu_compatible,
            canonical_ir_tokens: Vec::new(),
            rule_probe,
        };
        let id_perm = crate::tokenizer::SymmetryPermuter::identity(&compiled);
        compiled.canonical_ir_tokens = crate::tokenizer::encode_static_prefix(&compiled, &id_perm);
        Ok(compiled)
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
                        GuardCond::SeatVarAtLeast { seat, reg, .. } => {
                            check_seat_ref(seat, &blk.id)?;
                            if (reg as usize) >= crate::state::MAX_SEAT_REGS {
                                return Err(format!(
                                    "Pass1 Error in block '{}': seat_reg {} >= {}",
                                    blk.id, reg, crate::state::MAX_SEAT_REGS
                                ));
                            }
                        }
                        GuardCond::PriorOrderMinLen(_)
                        | GuardCond::CmpVars { .. }
                        | GuardCond::BoxSiteOccupied { .. } => {}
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
                BlockKind::SecretPartitionAssign { mode, next_block } => {
                    match mode {
                        SecretAssignMode::ByCardHolders {
                            pivot_card,
                            ally_card,
                            ..
                        } => {
                            if (*pivot_card as usize) >= k_types || (*ally_card as usize) >= k_types
                            {
                                return Err(format!(
                                    "Pass1 Error in block '{}': secret card_id out of range 0..{}",
                                    blk.id, k_types
                                ));
                            }
                        }
                        SecretAssignMode::ShuffledRoles { role_groups, .. } => {
                            if role_groups.len() != spec.num_seats as usize {
                                return Err(format!(
                                    "Pass1 Error in block '{}': role_groups len {} != num_seats {}",
                                    blk.id,
                                    role_groups.len(),
                                    spec.num_seats
                                ));
                            }
                        }
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::Aux0Exchange {
                    deposit_count,
                    next_block,
                    ..
                } => {
                    if *deposit_count == 0 {
                        return Err(format!(
                            "Pass1 Error in block '{}': deposit_count must be >= 1",
                            blk.id
                        ));
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::SubsetCompareLoop {
                    locked_card_ids,
                    reveal_partition_on_emit_ids,
                    ..
                } => {
                    for &cid in locked_card_ids.iter().chain(reveal_partition_on_emit_ids.iter()) {
                        if (cid as usize) >= k_types {
                            return Err(format!(
                                "Pass1 Error in block '{}': card_id {} >= {}",
                                blk.id, cid, k_types
                            ));
                        }
                    }
                    (BLOCK_HALT, BLOCK_HALT)
                }
                BlockKind::DrawInterruptLoop { .. } | BlockKind::TrickFollowLoop { .. } => {
                    (BLOCK_HALT, BLOCK_HALT)
                }
                BlockKind::TargetedRuleLoop { rules, .. } => {
                    for r in rules {
                        if (r.card_id as usize) >= k_types {
                            return Err(format!(
                                "Pass1 Error in block '{}': rule card_id {} >= {}",
                                blk.id, r.card_id, k_types
                            ));
                        }
                    }
                    (BLOCK_HALT, BLOCK_HALT)
                }
                BlockKind::KeeperOp { next_block, .. }
                | BlockKind::RandomOp { next_block, .. }
                | BlockKind::PlayerSelect { next_block, .. } => {
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::CallSub {
                    target_block,
                    return_block,
                    ..
                } => (
                    resolve_target(target_block, &blk.id)?,
                    resolve_target(return_block, &blk.id)?,
                ),
                BlockKind::RetSub { fallback_block } => {
                    let fb = if fallback_block.is_empty() {
                        BLOCK_HALT
                    } else {
                        resolve_target(fallback_block, &blk.id)?
                    };
                    (fb, BLOCK_HALT)
                }
                BlockKind::PlayerYield {
                    schedule,
                    next_block,
                    ..
                } => {
                    let e0 = resolve_target(next_block, &blk.id)?;
                    let e1 = match schedule {
                        YieldSchedule::Single(sr) => {
                            check_seat_ref(*sr, &blk.id)?;
                            BLOCK_HALT
                        }
                        YieldSchedule::SimultaneousAll => BLOCK_HALT,
                        YieldSchedule::PriorityInterrupt {
                            origin_seat,
                            on_all_pass_block,
                            push_return_block,
                        } => {
                            check_seat_ref(*origin_seat, &blk.id)?;
                            if let Some(ret_b) = push_return_block {
                                let _ = resolve_target(ret_b, &blk.id)?;
                            }
                            resolve_target(on_all_pass_block, &blk.id)?
                        }
                    };
                    (e0, e1)
                }
            };
            edges.push(edge);
        }

        let is_readonly_zero_step = |k: &BlockKind| {
            matches!(
                k,
                BlockKind::GuardJump { .. } | BlockKind::SecretPartitionAssign { .. }
            )
        };
        for start_pc in 0..spec.blocks.len() {
            if is_readonly_zero_step(&spec.blocks[start_pc].kind) {
                let mut stack = vec![(start_pc as u8, 0u128)];
                while let Some((cur, visited_mask)) = stack.pop() {
                    if cur == BLOCK_HALT {
                        continue;
                    }
                    let bit = 1u128 << (cur as usize);
                    if (visited_mask & bit) != 0 {
                        return Err(format!(
                            "Pass1 Error: cycle detected in zero-step blocks involving '{}'",
                            spec.blocks[cur as usize].id
                        ));
                    }
                    if is_readonly_zero_step(&spec.blocks[cur as usize].kind) {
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

    #[inline(always)]
    pub fn compute_static_eff_rank(&self, type_id: usize, regs: &[i32; MAX_REGS]) -> i16 {
        self.compute_dynamic_group_and_rank(type_id, regs).1
    }

    #[inline]
    pub fn compute_dynamic_group_and_rank(
        &self,
        type_id: usize,
        regs: &[i32; MAX_REGS],
    ) -> (i16, i16) {
        let c = &self.spec.cards[type_id];
        let base_rank = match self.spec.rank_remap {
            RankRemap::None => c.rank,
            RankRemap::MatchRankReg { reg, mapped_rank } => {
                if c.rank as i32 == regs[reg as usize] {
                    mapped_rank
                } else {
                    c.rank
                }
            }
        };
        match &self.spec.group_remap {
            GroupRemap::None => (c.group, base_rank),
            GroupRemap::MergeToTarget {
                target_group,
                match_group_reg,
                match_rank_reg,
                fixed_ranks,
                group_rank_boost,
                fixed_rank_base,
                level_rank_base,
            } => {
                if c.group == *target_group {
                    return (*target_group, base_rank);
                }
                let in_grp = match_group_reg.is_some_and(|r| {
                    (r as usize) < MAX_REGS && regs[r as usize] >= 0 && c.group as i32 == regs[r as usize]
                });
                let in_rnk = match_rank_reg
                    .is_some_and(|r| (r as usize) < MAX_REGS && c.rank as i32 == regs[r as usize]);
                if in_rnk {
                    (*target_group, *level_rank_base + i16::from(in_grp))
                } else if let Some(k) = fixed_ranks.iter().position(|&fr| fr == c.rank) {
                    (
                        *target_group,
                        *fixed_rank_base + (k as i16) * 2 + i16::from(in_grp),
                    )
                } else if in_grp {
                    (*target_group, c.rank + *group_rank_boost)
                } else {
                    (c.group, base_rank)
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

    /// Pass 2: Compute 16-Dim Normalized Rule Feature Probe (canonical IR tokens emitted via `tokenizer::encode_static_prefix`).
    fn pass2_compute_probe(spec: &RuleSpec, total_cards: u16) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        let tot = (total_cards as f32).max(1.0);
        let dealt = (spec.setup.deal_per_seat as f32) * (spec.num_seats as f32);
        p[0] = spec.num_seats as f32 / 10.0;
        p[1] = tot / 384.0;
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

        p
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
                BlockKind::SecretPartitionAssign { mode, .. } => {
                    ops.push(IrOp::TurnOptionBarrier {
                        mode: format!("SecretPartitionAssign({:?})", mode),
                        next_pc: e0,
                    })
                }
                BlockKind::Aux0Exchange { deposit_count, .. } => {
                    ops.push(IrOp::ZoneTransferStep {
                        mode: format!("Aux0Exchange(deposit={})", deposit_count),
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
                BlockKind::TrickFollowLoop {
                    trump_group,
                    non_pivot_target_score,
                    ..
                } => ops.push(IrOp::TrickFollowKernel {
                    trump_group: *trump_group,
                    target_score: *non_pivot_target_score,
                }),
                BlockKind::TargetedRuleLoop {
                    turn_draw_count,
                    rules,
                    ..
                } => ops.push(IrOp::TargetedRuleKernel {
                    rules: rules.len(),
                    turn_draw: *turn_draw_count,
                }),
                BlockKind::KeeperOp { op, .. } => ops.push(IrOp::KeeperMicroStep {
                    op: format!("{:?}", op),
                    next_pc: e0,
                }),
                BlockKind::RandomOp { op, .. } => ops.push(IrOp::RandomMicroStep {
                    op: format!("{:?}", op),
                    next_pc: e0,
                }),
                BlockKind::PlayerSelect { mode, .. } => ops.push(IrOp::PlayerSelectStep {
                    mode: format!("{:?}", mode),
                    next_pc: e0,
                }),
                BlockKind::CallSub { .. } => ops.push(IrOp::CallSubStep {
                    target_pc: e0,
                    return_pc: e1,
                }),
                BlockKind::RetSub { .. } => ops.push(IrOp::RetSubStep { fallback_pc: e0 }),
                BlockKind::PlayerYield {
                    schedule, domain, ..
                } => ops.push(IrOp::PlayerYieldStep {
                    schedule: format!("{:?}", schedule),
                    domain: format!("{:?}", domain),
                    next_pc: e0,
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
                IrOp::TrickFollowKernel {
                    trump_group,
                    target_score,
                } => format!(
                    "  loop.trick_follow(trump_grp={}, target_score={})",
                    trump_group, target_score
                ),
                IrOp::TargetedRuleKernel { rules, turn_draw } => format!(
                    "  loop.targeted_rules(rules={}, turn_draw={})",
                    rules, turn_draw
                ),
                IrOp::KeeperMicroStep { op, next_pc } => {
                    format!("  keeper.op {} ->@{}", op, next_pc)
                }
                IrOp::RandomMicroStep { op, next_pc } => {
                    format!("  random.op {} ->@{}", op, next_pc)
                }
                IrOp::PlayerSelectStep { mode, next_pc } => {
                    format!("  player.select {} ->@{}", mode, next_pc)
                }
                IrOp::CallSubStep {
                    target_pc,
                    return_pc,
                } => format!("  frame.call ->@{} (ret ->@{})", target_pc, return_pc),
                IrOp::RetSubStep { fallback_pc } => {
                    format!("  frame.ret (fallback ->@{})", fallback_pc)
                }
                IrOp::PlayerYieldStep {
                    schedule,
                    domain,
                    next_pc,
                } => format!("  player.yield [{} | {}] ->@{}", schedule, domain, next_pc),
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
