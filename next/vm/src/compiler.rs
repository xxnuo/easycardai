//! LLVM-Inspired 3-Pass Rule Compiler (`Frontend RuleSpec -> Typed UniCardIR -> Target Tables`).
//!
//! - **Pass 1 (`pass1_verify_and_normalize`)**: Folds legacy aliases into canonical `MoneyRuleSpec` /
//!   `MultiplierOptionSpec`s, and statically verifies card conservation, `Money` non-negativity,
//!   and bounded termination guards.
//! - **Pass 2 (`pass2_canonicalize_and_probe`)**: Generates order-invariant `canonical_ir_tokens`
//!   and the 16-dim normalized `rule_probe`.
//! - **Pass 3 (`pass3_lower_ir_ops`)**: Lowers `RuleSpec` into flat `Vec<IrOp>` operating solely
//!   on the 4 First-Class Objects (`Zone`, `Money`, `Pattern`, `Turn`).

use serde::{Deserialize, Serialize};

use crate::ir::*;

#[derive(Clone, Debug)]
pub struct CompiledRule {
    pub spec: RuleSpec,
    pub lowered_ir: Vec<IrOp>,
    pub num_types: usize,
    pub total_cards: u16,
    pub expected_type_counts: [u8; MAX_TYPES],
    pub back_domain_masks: [u128; 16],
    pub all_types_mask: u128,
    pub distinct_suits: Vec<i16>,
    pub distinct_base_powers: Vec<i16>,
    pub suit_seq_mask: Vec<[u128; 32]>,
    pub any_seq_mask: [u128; 32],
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
    pub fn compile(mut spec: RuleSpec) -> Result<Self, String> {
        let total_cards = Self::pass1_verify_and_normalize(&mut spec)?;

        let mut expected_type_counts = [0u8; MAX_TYPES];
        let mut back_domain_masks = [0u128; 16];
        let mut all_types_mask = 0u128;
        let mut distinct_suits = Vec::new();
        let mut distinct_base_powers = Vec::new();

        for (idx, c) in spec.deck.iter().enumerate() {
            expected_type_counts[idx] = c.count;
            let bit = 1u128 << idx;
            all_types_mask |= bit;
            let btag = (c.back_tag as usize).min(15);
            back_domain_masks[btag] |= bit;

            if c.suit >= 0 && !distinct_suits.contains(&c.suit) {
                distinct_suits.push(c.suit);
            }
            if !distinct_base_powers.contains(&c.base_power) {
                distinct_base_powers.push(c.base_power);
            }
        }
        distinct_suits.sort_unstable();
        distinct_base_powers.sort_unstable();

        let mut suit_seq_mask = vec![[0u128; 32]; distinct_suits.len().max(1)];
        let mut any_seq_mask = [0u128; 32];

        for c in &spec.deck {
            let bit = 1u128 << c.id;
            for &sc in &c.seq_coords {
                if sc >= 0 && (sc as usize) < 32 {
                    any_seq_mask[sc as usize] |= bit;
                    if let Ok(s_idx) = distinct_suits.binary_search(&c.suit) {
                        suit_seq_mask[s_idx][sc as usize] |= bit;
                    }
                }
            }
        }

        let (canonical_ir_tokens, rule_probe) =
            Self::pass2_canonicalize_and_probe(&spec, total_cards);
        let lowered_ir = Self::pass3_lower_ir_ops(&spec);

        Ok(Self {
            num_types: spec.deck.len(),
            spec,
            lowered_ir,
            total_cards,
            expected_type_counts,
            back_domain_masks,
            all_types_mask,
            distinct_suits,
            distinct_base_powers,
            suit_seq_mask,
            any_seq_mask,
            canonical_ir_tokens,
            rule_probe,
        })
    }

    /// Pass 1: Normalization + Static Conservation & Termination Verification.
    fn pass1_verify_and_normalize(spec: &mut RuleSpec) -> Result<u16, String> {
        if spec.num_seats < 2 || (spec.num_seats as usize) > MAX_SEATS {
            return Err(format!(
                "Pass1 Error: num_seats {} out of range 2..={}",
                spec.num_seats, MAX_SEATS
            ));
        }
        if spec.deck.is_empty() || spec.deck.len() > MAX_TYPES {
            return Err(format!(
                "Pass1 Error: deck types {} out of range 1..={}",
                spec.deck.len(),
                MAX_TYPES
            ));
        }
        if spec.max_steps_guard == 0 {
            return Err("Pass1 Error: max_steps_guard must be >= 1 for bounded termination".into());
        }
        if spec.phases.is_empty() {
            return Err("Pass1 Error: rule phases pipeline cannot be empty".into());
        }

        // Fold legacy v0.1 fields into `spec.money` if provided
        if let Some(legacy_init) = spec.initial_stack.take() {
            spec.money.initial_balance = legacy_init;
        }
        if let Some(legacy_cap) = spec.stack_cap.take() {
            spec.money.max_payout = Some(legacy_cap);
        }
        if spec.money.ante < 0 {
            return Err(format!("Pass1 Error: money.ante ({}) cannot be negative", spec.money.ante));
        }
        if !spec.money.allow_negative && spec.money.initial_balance < spec.money.ante {
            return Err(format!(
                "Pass1 Error: initial_balance ({}) < ante ({}) in non-negative money mode",
                spec.money.initial_balance, spec.money.ante
            ));
        }

        // Normalize `SimultaneousMultiplier` & `ClimbingLoop.mult_cap`
        for ph in &mut spec.phases {
            match ph {
                PhaseSpec::SimultaneousMultiplier {
                    multipliers,
                    options,
                } => {
                    if options.is_empty() {
                        if multipliers.is_empty() {
                            multipliers.push(1);
                        }
                        for &m in multipliers.iter() {
                            options.push(MultiplierOptionSpec {
                                multiplier: m.max(1),
                                min_money: 0,
                                expose_hand: false,
                            });
                        }
                    }
                }
                PhaseSpec::ClimbingLoop { mult_cap, .. } => {
                    if *mult_cap > 1 && spec.money.mult_cap == 64 {
                        spec.money.mult_cap = *mult_cap;
                    }
                }
                _ => {}
            }
        }

        let mut total_cards = 0u16;
        for (idx, c) in spec.deck.iter().enumerate() {
            if c.id as usize != idx {
                return Err(format!(
                    "Pass1 Error: CardTypeSpec id must be dense 0..K-1 (expected {}, got {})",
                    idx, c.id
                ));
            }
            if c.count == 0 {
                return Err(format!("Pass1 Error: CardTypeSpec {} has 0 copies", c.label));
            }
            total_cards += c.count as u16;
        }
        if total_cards as usize > MAX_CARDS {
            return Err(format!(
                "Pass1 Error: total physical cards {} exceeds MAX_CARDS {}",
                total_cards, MAX_CARDS
            ));
        }

        let needed_setup_cards = (spec.setup.deal_per_seat as u16) * (spec.num_seats as u16)
            + (spec.setup.bonus_zone_cards as u16)
            + (spec.setup.dead_pool_cards as u16)
            + (spec.setup.dead_wall_reserve as u16);
        if needed_setup_cards > total_cards {
            return Err(format!(
                "Pass1 Error: setup requires {} cards (deal+bonus+dead_pool+dead_wall), exceeding deck size {}",
                needed_setup_cards, total_cards
            ));
        }

        Ok(total_cards)
    }

    /// Computes base static effective comparison power of `type_id` given VM registers `counters`.
    #[inline(always)]
    pub fn compute_static_eff_power(&self, type_id: usize, counters: &[i32; MAX_COUNTERS]) -> i16 {
        let base = self.spec.deck[type_id].base_power;
        match self.spec.rank_boost {
            RankBoostSpec::None => base,
            RankBoostSpec::MatchBasePowerReg {
                rank_reg,
                boosted_power,
            } => {
                if base as i32 == counters[rank_reg as usize] {
                    boosted_power
                } else {
                    base
                }
            }
        }
    }

    /// Computes static/register-driven wildcard bitmask (before dynamic indicator flip).
    #[inline(always)]
    pub fn compute_base_wild_mask(&self, counters: &[i32; MAX_COUNTERS]) -> u128 {
        match &self.spec.wild_rule {
            WildRuleSpec::None => 0,
            WildRuleSpec::FixedTypes(ids) => {
                let mut m = 0u128;
                for &id in ids {
                    m |= 1u128 << id;
                }
                m
            }
            WildRuleSpec::SuitAndPowerReg { suit, rank_reg } => {
                let target_power = counters[*rank_reg as usize] as i16;
                let mut m = 0u128;
                for c in &self.spec.deck {
                    if c.suit == *suit && c.base_power == target_power {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
            WildRuleSpec::PowerRegOnly { rank_reg } => {
                let target_power = counters[*rank_reg as usize] as i16;
                let mut m = 0u128;
                for c in &self.spec.deck {
                    if c.base_power == target_power {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
        }
    }

    /// Pass 2: Canonical IR Serialization & 16-Dim Static Rule Probe.
    fn pass2_canonicalize_and_probe(spec: &RuleSpec, total_cards: u16) -> (Vec<u16>, [f32; 16]) {
        let mut toks = Vec::with_capacity(144);
        toks.push(96); // IR_HEADER_BEGIN
        toks.push(224 + (spec.num_seats as u16).min(31));
        toks.push(match spec.team_mode {
            TeamModeSpec::FreeForAll => 97,
            TeamModeSpec::FixedAlternating2Teams => 98,
            TeamModeSpec::DynamicAuction1vRest => 99,
        });
        toks.push(100 + ((total_cards / 8) as u16).min(20));

        // Money mode canonical tokens
        let money_flags = (!spec.money.allow_negative as u16)
            | ((spec.money.cap_win_by_own_money as u16) << 1)
            | ((spec.money.max_payout.is_some() as u16) << 2)
            | (((spec.money.ante > 0) as u16) << 3);
        toks.push(160 + money_flags);

        toks.push(match (&spec.wild_rule, spec.setup.indicator_wild) {
            (_, IndicatorWildSpec::FlipMatchBasePower { .. }) => 125,
            (WildRuleSpec::None, _) => 121,
            (WildRuleSpec::FixedTypes(_), _) => 122,
            (WildRuleSpec::SuitAndPowerReg { .. }, _) => 123,
            (WildRuleSpec::PowerRegOnly { .. }, _) => 124,
        });

        let mut meld_sigs: Vec<(u8, u8)> = spec
            .subset_melds
            .iter()
            .map(|m| (m.tier, m.macro_bucket))
            .collect();
        meld_sigs.sort_unstable();
        for (tier, bucket) in meld_sigs {
            toks.push(128 + (tier as u16).min(15));
            toks.push(208 + (bucket as u16).min(31));
        }
        toks.push(144 + (spec.partition_wins.len() as u16).min(7));

        for ph in &spec.phases {
            let ph_tok = match ph {
                PhaseSpec::TributeExchange { .. } => 150,
                PhaseSpec::SwapCardsBarrier { .. } => 151,
                PhaseSpec::Auction1vRest { .. } => 152,
                PhaseSpec::SimultaneousMultiplier { .. } => 153,
                PhaseSpec::ClimbingLoop { allow_pass, .. } => {
                    if *allow_pass {
                        154
                    } else {
                        155
                    }
                }
                PhaseSpec::DrawDiscardClaimLoop { .. } => 156,
            };
            toks.push(ph_tok);
        }
        toks.push(159); // IR_HEADER_END

        // 16-Dim Static Rule Probe
        let mut p = [0.0f32; 16];
        let tot = (total_cards as f32).max(1.0);
        let dealt = (spec.setup.deal_per_seat as f32) * (spec.num_seats as f32);
        p[0] = spec.num_seats as f32 / 10.0;
        p[1] = tot / 162.0;
        p[2] = (spec.setup.deal_per_seat as f32) / tot;
        p[3] = ((tot - dealt).max(0.0)) / tot;
        p[4] = (spec.setup.dead_pool_cards as f32 + spec.setup.dead_wall_reserve as f32) / tot;
        p[5] = spec.setup.shuffle_cluster_kappa as f32 / 255.0;
        p[6] = match (&spec.wild_rule, spec.setup.indicator_wild) {
            (_, IndicatorWildSpec::FlipMatchBasePower { include_cyclic_next: true, .. }) => 8.0 / tot,
            (_, IndicatorWildSpec::FlipMatchBasePower { include_cyclic_next: false, .. }) => 4.0 / tot,
            (WildRuleSpec::None, _) => 0.0,
            (WildRuleSpec::FixedTypes(v), _) => (v.len() as f32 * 4.0) / tot,
            (WildRuleSpec::SuitAndPowerReg { .. }, _) => 2.0 / tot,
            (WildRuleSpec::PowerRegOnly { .. }, _) => 4.0 / tot,
        };
        p[7] = match spec.team_mode {
            TeamModeSpec::FreeForAll => 0.0,
            TeamModeSpec::FixedAlternating2Teams => 0.5,
            TeamModeSpec::DynamicAuction1vRest => 1.0,
        };
        p[8] = (spec.subset_melds.len() as f32) / 16.0;
        p[9] = (spec.partition_wins.len() as f32) / 4.0;
        p[10] = if !spec.money.allow_negative { 1.0 } else { 0.0 };
        p[11] = if spec.money.cap_win_by_own_money { 1.0 } else { 0.0 };
        for ph in &spec.phases {
            match ph {
                PhaseSpec::Auction1vRest { .. } => p[12] = 1.0,
                PhaseSpec::TributeExchange { .. } | PhaseSpec::SwapCardsBarrier { .. } => p[13] = 1.0,
                PhaseSpec::ClimbingLoop { .. } => p[14] = 1.0,
                PhaseSpec::DrawDiscardClaimLoop { .. } => p[15] = 1.0,
                _ => {}
            }
        }

        (toks, p)
    }

    /// Pass 3: Target Lowering Pass into strongly-typed `IrOp` sequence operating on `Zone`, `Money`, `Pattern`, `Turn`.
    fn pass3_lower_ir_ops(spec: &RuleSpec) -> Vec<IrOp> {
        let mut ops = Vec::with_capacity(spec.phases.len() + 3);
        ops.push(IrOp::MoneyInitAndAnte {
            ante: spec.money.ante,
            to_pot: spec.money.ante_to_pot,
        });
        ops.push(IrOp::ZoneDealAndSetup {
            deal_per_seat: spec.setup.deal_per_seat,
            bonus_cards: spec.setup.bonus_zone_cards,
            dead_pool_cards: spec.setup.dead_pool_cards,
            dead_wall_reserve: spec.setup.dead_wall_reserve,
            cluster_kappa: spec.setup.shuffle_cluster_kappa,
            indicator_wild: spec.setup.indicator_wild,
            first_seat_policy: spec.setup.first_seat_policy,
        });
        for (idx, ph) in spec.phases.iter().enumerate() {
            let op_tag = match ph {
                PhaseSpec::TributeExchange { .. } => "Turn::TributeExchange(Zone,Pattern)",
                PhaseSpec::SwapCardsBarrier { .. } => "Turn::SwapCardsBarrier(Zone)",
                PhaseSpec::Auction1vRest { .. } => "Turn::AuctionCallGrab(Zone,Money)",
                PhaseSpec::SimultaneousMultiplier { .. } => "Turn::MultiplierBarrier(Money.require)",
                PhaseSpec::ClimbingLoop { .. } => "Turn::ClimbingLoop(Zone,Pattern,Money)",
                PhaseSpec::DrawDiscardClaimLoop { .. } => "Turn::DrawDiscardClaimLoop(Zone,Pattern,Money)",
            };
            ops.push(IrOp::TurnPhase {
                phase_index: idx as u8,
                op_tag,
            });
        }
        ops.push(IrOp::MoneyFinalSettleAndAwardPot);
        ops
    }

    pub fn report(&self) -> RuleCompileReport {
        let lowered_ir_ops = self
            .lowered_ir
            .iter()
            .map(|op| match op {
                IrOp::MoneyInitAndAnte { ante, to_pot } => {
                    format!("Money.Init(ante={}, to_pot={})", ante, to_pot)
                }
                IrOp::ZoneDealAndSetup {
                    deal_per_seat,
                    bonus_cards,
                    dead_pool_cards,
                    dead_wall_reserve,
                    indicator_wild,
                    ..
                } => format!(
                    "Zone.Deal(each={}, bonus={}, dead={}, wall_res={}, wild={:?})",
                    deal_per_seat, bonus_cards, dead_pool_cards, dead_wall_reserve, indicator_wild
                ),
                IrOp::TurnPhase {
                    phase_index,
                    op_tag,
                } => format!("Stage[{}]: {}", phase_index, op_tag),
                IrOp::MoneyFinalSettleAndAwardPot => "Money.TransferMatrix & AwardPot".to_string(),
            })
            .collect();

        let money_mode_summary = format!(
            "init={} | ante={}({}) | {} | {} | cap={}",
            self.spec.money.initial_balance,
            self.spec.money.ante,
            if self.spec.money.ante_to_pot { "进底池" } else { "台费" },
            if self.spec.money.allow_negative {
                "积分赛(可负)"
            } else {
                "金币/豆场(破产保护)"
            },
            if self.spec.money.cap_win_by_own_money {
                "防以小博大"
            } else {
                "无携带赢上限"
            },
            self.spec
                .money
                .max_payout
                .map(|c| c.to_string())
                .unwrap_or_else(|| "∞".into())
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
