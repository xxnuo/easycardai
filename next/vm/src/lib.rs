//! `unigame-vm` v1.0.0 (Frozen ISA): Pure Zero-Game-Prior Universal Imperfect-Information Game Virtual Machine
//! built on 5 computer-science primitives, strictly 7 pure RISC `BlockKind`s + 3 mathematical set-solver VPUs
//! (`GuardJump`, `KeeperOp`, `RandomOp`, `PlayerSelect`, `CallSub`, `RetSub`, `PlayerYield`),
//! external TypeScript `stdlib/*.ts`, zero-copy `BatchEnv` C-ABI tensor bridge, and `|V| = 1024` pure-integer tokenizer.

pub mod compiler;
pub mod ffi;
pub mod gpu_wgpu;
pub mod ir;
pub mod machine;
pub mod machine_automaton;
pub mod machine_isa;
pub mod machine_trick;
pub mod money;
pub mod pattern;
pub mod scheduler;
pub mod server;
pub mod simd_ops;
pub mod snapshot;
pub mod state;
pub mod tokenizer;
pub mod ts_frontend;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::compiler::CompiledRule;
    use crate::ir::*;
    use crate::machine::{
        legal_actions, load_snapshot, new_episode, new_episode_with_balances, observe_state,
        resample_hidden_for_observer, rollout_to_end, step,
    };
    use crate::money::{MoneyLedger, MoneyRuleSpec};
    use crate::pattern::{
        generate_subset_actions, is_ready_for_partition, matches_any_partition, parse_played_cards,
    };
    use crate::scheduler::HeterogeneousVmScheduler;
    use crate::simd_ops::{mask_counts_ge, mask_counts_ge_scalar, FastRng};
    use crate::state::*;
    use crate::ts_frontend::{
        compile_rule_source, compile_ts_file, eval_ts_source_to_rule_spec, locate_workspace_root,
    };

    fn load_external_game_spec(stem: &str) -> RuleSpec {
        let ws = locate_workspace_root(None);
        let path: PathBuf = ws.join("games").join(format!("{}.ts", stem));
        let src = std::fs::read_to_string(&path).expect("read external game .ts");
        eval_ts_source_to_rule_spec(&src, &path, &ws).expect("eval external game .ts")
    }

    #[test]
    fn test_simd_vs_scalar_bit_exact() {
        let mut rng = FastRng::from_seed(123456789);
        for _ in 0..400 {
            let mut counts = [0u8; MAX_TYPES];
            for slot in &mut counts {
                *slot = (rng.next_bounded(10)) as u8;
            }
            for thresh in 1..=8 {
                assert_eq!(
                    mask_counts_ge_scalar(&counts, thresh),
                    mask_counts_ge(&counts, thresh)
                );
            }
        }
    }

    #[test]
    fn test_money_bankruptcy_anti_arbitrage_and_ante() {
        let mspec = MoneyRuleSpec {
            initial_balance: 3000,
            ante: 0,
            ante_to_pot: false,
            allow_negative: false,
            cap_win_by_own_money: true,
            max_payout: Some(8000),
            mult_cap: 64,
        };

        let mut l1 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_win = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_win[1][0] = 2400;
        owed_win[2][0] = 2400;
        l1.transfer_matrix(&mspec, &owed_win);
        assert_eq!(l1.net_delta[0], 2000);
        assert!(l1.balance[1] >= 0 && l1.net_delta[1] >= -300);
        assert_eq!(l1.net_delta[0] + l1.net_delta[1] + l1.net_delta[2], 0);

        let mut l2 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_lose = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_lose[0][1] = 2400;
        owed_lose[0][2] = 2400;
        l2.transfer_matrix(&mspec, &owed_lose);
        assert_eq!(l2.net_delta[1], 300);
        assert_eq!(l2.net_delta[2], 1000);
        assert_eq!(l2.net_delta[0], -1300);
        assert_eq!(l2.balance[0], 700);
    }

    #[test]
    fn test_external_doudizhu_54_auction_redeal_and_money_gated_options() {
        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let mut st = new_episode_with_balances(&rule, 1001, Some(&[3000, 500, 5000]));
        assert_eq!(st.money.rake_collected, 150);

        // 3 passes in SequentialAuction -> automatic redeal!
        for _ in 0..3 {
            let actor = st.current_seat;
            step(&rule, &mut st, VmAction::empty(ActionOp::Pass, actor));
        }
        assert_eq!(st.redeal_count, 1);
        assert_eq!(rule.spec.blocks[st.block_pc as usize].id, "auction_pivot_ask");
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // Select expose_private_zone max auction option (`declared_tier == 1`)
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let expose_bid = *acts
            .iter()
            .find(|a| a.op == ActionOp::SelectOption && a.declared_tier > 0)
            .expect("expose private zone option present");
        let pivot = st.current_seat;
        step(&rule, &mut st, expose_bid);
        assert_eq!(st.money.global_mult, 6);
        let obs_other = observe_state(&rule, &st, Some((pivot + 1) % 3));
        assert_eq!(
            obs_other.seats[pivot as usize]
                .hand_cards
                .iter()
                .filter(|c| c.known)
                .count(),
            20
        );

        // Block 1: SimultaneousOptions -> Seat 1 (450 < 2000) cannot pick x4!
        for s in 0..3u8 {
            legal_actions(&rule, &st, &mut acts);
            assert_eq!(st.current_seat, s);
            let has_x4 = acts.iter().any(|a| a.param == 4);
            if s == 1 {
                assert!(!has_x4);
            } else {
                assert!(has_x4);
            }
            let pick = acts.last().copied().unwrap();
            step(&rule, &mut st, pick);
        }

        let mut scratch = Vec::with_capacity(256);
        for ep in 0..120u64 {
            let s0 = new_episode_with_balances(&rule, 5000 + ep, Some(&[1200, 400, 8000]));
            let mut rng = FastRng::from_seed(9000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            for s in 0..3 {
                assert!(fin.money.balance[s] >= 0);
            }
            let net_sum: i64 = fin.money.net_delta[..3].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_basic_block_guard_jump_exchange_and_reverse_parser() {
        let mut spec = load_external_game_spec("guandan_108");
        spec.setup.prior_order = vec![0, 2, 1, 3];
        let rule = CompiledRule::compile(spec).expect("compile guandan_108 basic-block graph");
        assert_eq!(
            rule.spec.blocks.len(),
            12,
            "PriorOrderExchange + main loop must compile to 12 pure RISC Basic Blocks!"
        );

        let find_tid = |lbl: &str| -> u8 {
            rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id
        };

        let mut tested_exchange = false;
        let mut tested_resist = false;
        for seed in 1..400u64 {
            let mut st = new_episode(&rule, seed);
            let cur_blk = &rule.spec.blocks[st.block_pc as usize].id;
            if cur_blk == "opening_exchange_give_high" && !tested_exchange {
                assert_eq!(st.current_seat, 3);
                let mut acts = Vec::new();
                legal_actions(&rule, &st, &mut acts);
                assert!(acts.iter().all(|a| a.op == ActionOp::TransferCards));
                step(&rule, &mut st, acts[0]);

                assert_eq!(
                    rule.spec.blocks[st.block_pc as usize].id,
                    "opening_exchange_return_low"
                );
                assert_eq!(st.current_seat, 0);
                legal_actions(&rule, &st, &mut acts);
                let ret_tid = acts[0].pairs[0].0;
                assert!(rule.spec.cards[ret_tid as usize].rank <= 10);
                step(&rule, &mut st, acts[0]);

                assert_eq!(rule.spec.blocks[st.block_pc as usize].id, "main_play_loop_yield");
                assert_eq!(st.current_seat, 3);
                assert!(st.verify_conservation(&rule.expected_type_counts));
                tested_exchange = true;
            } else if cur_blk == "main_play_loop_yield" {
                assert_eq!(st.current_seat, 0, "GuardJump resistance branch must set pivot to Seat 0!");
                tested_resist = true;
            }
            if tested_exchange && tested_resist {
                break;
            }
        }
        assert!(tested_exchange, "Must exercise SequentialTransfer basic blocks");

        // Reverse physical card parser & wildcard disambiguation
        let st = new_episode(&rule, 42);
        let h7 = find_tid("♥7");
        let s7 = find_tid("♠7");
        let c7 = find_tid("♣7");
        let d8 = find_tid("♦8");
        let s8 = find_tid("♠8");
        let cands = parse_played_cards(
            &rule,
            0,
            &st.eff_rank,
            st.wild_mask,
            None,
            &[(h7, 1), (s7, 1), (c7, 1), (d8, 1), (s8, 1)],
        );
        assert!(cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 15));
        assert!(cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 8));

        let sf_cands = parse_played_cards(
            &rule,
            0,
            &st.eff_rank,
            st.wild_mask,
            None,
            &[
                (find_tid("♠5"), 1),
                (find_tid("♠6"), 1),
                (h7, 1),
                (find_tid("♠8"), 1),
                (find_tid("♠9"), 1),
            ],
        );
        assert_eq!(sf_cands[0].declared_tier, 3);
    }

    #[test]
    fn test_simultaneous_rotate_and_draw_interrupt_partition_solver() {
        let sc_rule =
            CompiledRule::compile(load_external_game_spec("mahjong_sichuan_108")).unwrap();
        let mut st = new_episode(&sc_rule, 2026);
        assert_eq!(st.pending_mode, PendingMode::SimultaneousBarrier);
        let mut acts = Vec::new();
        for s in 0..4u8 {
            legal_actions(&sc_rule, &st, &mut acts);
            assert_eq!(acts[0].op, ActionOp::TransferCards);
            assert_eq!(acts[0].total_cards, 3);
            assert_eq!(acts[0].actor, s);
            step(&sc_rule, &mut st, acts[0]);
        }
        assert_eq!(sc_rule.spec.blocks[st.block_pc as usize].id, "bloody_draw_loop_turn");
        assert!(st.verify_conservation(&sc_rule.expected_type_counts));

        let mut scratch = Vec::with_capacity(128);
        let mut multi_done_seen = false;
        for ep in 0..100u64 {
            let s0 = new_episode(&sc_rule, 60000 + ep);
            let mut rng = FastRng::from_seed(70000 + ep);
            let (_, fin) = rollout_to_end(&sc_rule, s0, &mut rng, &mut scratch);
            assert!(fin.is_terminal());
            assert!(fin.verify_conservation(&sc_rule.expected_type_counts));
            if fin.finish_count >= 2 {
                multi_done_seen = true;
            }
        }
        assert!(multi_done_seen);

        let mj_rule = CompiledRule::compile(load_external_game_spec("mahjong_136")).unwrap();
        let tid_of = |lbl: &str| mj_rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id;
        let mut waiting = [0u8; MAX_TYPES];
        for lbl in [
            "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "东", "东", "东", "中", "中",
        ] {
            waiting[tid_of(lbl) as usize] += 1;
        }
        assert!(is_ready_for_partition(&mj_rule, &waiting, 0));
        assert!(!matches_any_partition(&mj_rule, &waiting, None, 0));
    }

    #[test]
    fn test_mid_game_load_snapshot_and_marker_wild() {
        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let snap = MidGameSnapshot {
            observer_seat: 0,
            observer_private_cards: vec![(12, 2), (13, 1), (14, 1)],
            public_known_in_private: vec![(1, vec![(11, 1)])],
            seat_private_totals: vec![4, 5, 6],
            public_zone_cards: vec![(11, 2), (0, 4)],
            seat_public_zones: vec![],
            aux1_hidden_count: 0,
            money_balances: vec![1500, 400, 5000],
            global_mult: 4,
            seat_mult: vec![2, 1, 2],
            pivot_seat: 0,
            partition_group: vec![0, 1, 1],
            current_seat: 0,
            block_pc: rule.spec.blocks.iter().position(|b| b.id == "main_play_loop_yield").unwrap() as u8,
            active_subset: Some(MemPlaySlot {
                occupied: true,
                owner_seat: 1,
                tier: 0,
                primary_key: 14,
                shape_sig: ((1u32) << 24) | (1 << 16) | (2 << 8),
                lead_group: 0,
                card_count: 2,
                single_type_id: 11,
            }),
            regs: vec![],
            seed: 99,
        };

        let hydrated = load_snapshot(&rule, &snap).expect("load mid-game snapshot");
        assert!(hydrated.verify_conservation(&rule.expected_type_counts));
        let obs = observe_state(&rule, &hydrated, Some(0));
        assert_eq!(obs.seats[0].hand_count, 4);
        assert_eq!(
            obs.seats[1].hand_cards.iter().filter(|c| c.known).count(),
            1
        );

        let mut acts = Vec::new();
        legal_actions(&rule, &hydrated, &mut acts);
        assert!(acts.iter().any(|a| a.op == ActionOp::Pass));
        assert!(acts.iter().any(|a| a.declared_key == 15 && a.total_cards == 2));
        assert!(acts.iter().any(|a| a.declared_tier == 2 && a.total_cards == 2));

        let mut rng = FastRng::from_seed(1234);
        let resampled = resample_hidden_for_observer(&rule, &hydrated, 0, &mut rng);
        assert!(resampled.verify_conservation(&rule.expected_type_counts));

        let mut marker_spec = load_external_game_spec("doudizhu_54");
        marker_spec.setup.marker_wild = MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next: true,
            min_rank: 3,
            max_rank: 15,
        };
        let marker_rule = CompiledRule::compile(marker_spec).unwrap();
        let lst = new_episode(&marker_rule, 77);
        assert!(lst.marker_type_id >= 0);
        assert!(lst.wild_mask.count_ones() >= 2);
        let mut tmp = Vec::new();
        let mut h = [0u8; MAX_TYPES];
        h[0] = 1;
        generate_subset_actions(
            &marker_rule,
            0,
            &h,
            1,
            &lst.eff_rank,
            lst.wild_mask,
            None,
            true,
            &mut tmp,
        );
        assert!(!tmp.is_empty());
    }

    #[test]
    fn test_all_external_games_heterogeneous_gpu_execution() {
        let ws = locate_workspace_root(None);
        let sched = HeterogeneousVmScheduler::discover();
        for name in [
            "doudizhu_54",
            "guandan_108",
            "mahjong_136",
            "mahjong_sichuan_108",
            "doudizhu_2p_46",
            "tractor_108",
            "gouji_216",
            "baohuang_216",
            "sanguosha_poker_108",
        ] {
            let rule = compile_ts_file(&ws.join("games").join(format!("{}.ts", name))).unwrap();
            let rep = sched.benchmark_suite(&rule, 128);
            assert!(!rep.records.is_empty());
            assert!(rep.optimal_steps_per_sec > 1000.0);
        }
    }

    #[test]
    fn test_bare_core_primitives_custom_game_and_sandbox_guards() {
        // 1. Author a brand-new 3-seat 36-card custom game importing ONLY `../stdlib/core` bare primitives
        // (zero use of `cards.ts`, `patterns.ts`, or `flows.ts`!)
        let bare_core_ts = r#"
            import {
              defineProgram,
              Card,
              Zone,
              Money,
              Pattern,
              Block,
              Guard,
              Seat,
              Op,
              type CardDef,
            } from "../stdlib/core";

            // Build a custom 1..9 x 4 copies = 36-card universe directly from `Card.def`
            const cards: CardDef[] = [];
            for (let r = 1; r <= 9; r++) {
              cards.push(
                Card.def({
                  label: `C${r}`,
                  group: 0,
                  rank: r,
                  coords: [r, -1],
                  score: r === 5 ? 10 : 0,
                  count: 4,
                })
              );
            }

            export default defineProgram({
              title: "Bare-Core 36-Card Custom Climbing Arena",
              seats: 3,
              cards,
              partitionMode: "Independent",
              money: Money.ledger({ initial: 1000, ante: 10, allowNegative: false }),
              subsetPatterns: [
                Pattern.adjacencyChain({ name: "1-Tuple", bucket: 1, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "2-Tuple", bucket: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "3-Run", bucket: 6, lenMin: 3, lenMax: 6, tupleSize: 1, stepDelta: 1, useCoords: true }),
                Pattern.uniformScale({ name: "4-Bomb", bucket: 14, minLen: 4, maxLen: 4, tierBase: 1 }),
              ],
              setup: Zone.setup({
                perSeat: 12,
                initialActor: { HolderOfCard: 0 }, // Holder of C1 leads!
              }),
              blocks: [
                Block.guardJump("entry_check", {
                  cond: Guard.seatCardCountAtLeast(Seat.fixed(0), 8, 4),
                  setPivotOnTrue: Seat.fixed(0),
                  thenBlock: "loop",
                  elseBlock: "loop",
                }),
                Block.keeperOp("loop", { op: { ResetSubsetRound: { set_actor_to_pivot: true } }, nextBlock: "loop_y" }),
                Block.playerYield("loop_y", {
                  schedule: { Single: Seat.current() },
                  domain: { VpuSubsetCompare: { allow_pass: false, collect_staging_score: true } },
                  nextBlock: "loop_br",
                }),
                Block.guardJump("loop_br", {
                  cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(0)),
                  thenBlock: "loop_p",
                  elseBlock: "loop_ct",
                }),
                Block.keeperOp("loop_p", {
                  op: { AdvanceSubsetPass: { collect_staging_score: true, opposite_priority_offset: null } },
                  nextBlock: "loop_y",
                }),
                Block.guardJump("loop_ct", {
                  cond: Guard.cmpVars("Ge", Op.lastActionTier(), Op.const(1)),
                  thenBlock: "loop_sc",
                  elseBlock: "loop_rt",
                }),
                Block.keeperOp("loop_sc", { op: { ScaleMoney: { factor: Op.const(2), is_floor: false } }, nextBlock: "loop_rt" }),
                Block.keeperOp("loop_rt", {
                  op: { RouteAfterSubsetEmit: { non_pivot_threshold_reg: null, opposite_priority_offset: null, collect_staging_score: true } },
                  nextBlock: "loop_dn",
                }),
                Block.guardJump("loop_dn", {
                  cond: Guard.cmpVars("Ge", Op.finishCount(), Op.const(1)),
                  thenBlock: "loop_st",
                  elseBlock: "loop_y",
                }),
                Block.keeperOp("loop_st", {
                  op: { SettleMatrix: { rule: { CapturedScoreDiff: { stake_per_point: 5 } } } },
                  nextBlock: "loop_end",
                }),
                Block.keeperOp("loop_end", { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" }),
              ],
            });
        "#;

        let compiled = compile_rule_source(bare_core_ts, "bare_core_36.ts")
            .expect("compile bare core.ts primitives program");
        assert_eq!(compiled.total_cards, 36);
        let mut scratch = Vec::new();
        for ep in 0..30u64 {
            let s0 = new_episode(&compiled, 400 + ep);
            let mut rng = FastRng::from_seed(500 + ep);
            let (steps, fin) = rollout_to_end(&compiled, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&compiled.expected_type_counts));
        }

        // 2. Guard A: Unknown misspelled field rejected by core.ts / #[serde(deny_unknown_fields)]
        let bad_field_ts = r#"
            import { defineProgram, Card, Zone, Block } from "../stdlib/core";
            export default defineProgram({
              title: "Bad",
              seats: 2,
              unknownProp: 42,
              cards: [Card.def({ label: "A", rank: 1, count: 4 })],
              partitionMode: "Independent",
              setup: Zone.setup({ perSeat: 2 }),
              blocks: [Block.keeperOp("main", { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" })],
            });
        "#;
        assert!(compile_rule_source(bad_field_ts, "bad_field.ts").is_err());

        // 3. Guard B: Undefined Basic-Block jump target rejected by Pass 1 linker
        let bad_jump_ts = r#"
            import { defineProgram, Card, Zone, Block, Guard } from "../stdlib/core";
            export default defineProgram({
              title: "BadJump",
              seats: 2,
              cards: [Card.def({ label: "A", rank: 1, count: 4 })],
              partitionMode: "Independent",
              setup: Zone.setup({ perSeat: 2 }),
              blocks: [
                Block.guardJump("b0", { cond: Guard.priorOrderMinLen(2), thenBlock: "non_existent", elseBlock: "HALT" }),
              ],
            });
        "#;
        assert!(compile_rule_source(bad_jump_ts, "bad_jump.ts").is_err());

        // 4. Guard C: External/bare module import & directory traversal strictly blocked
        let evil_ext_ts = r#"import fs from "node:fs"; export default {};"#;
        assert!(compile_rule_source(evil_ext_ts, "evil_ext.ts").is_err());

        let evil_escape_ts = r#"import x from "../../../../etc/passwd"; export default x;"#;
        assert!(compile_rule_source(evil_escape_ts, "evil_escape.ts").is_err());
    }

    #[test]
    fn test_pure_integer_vocab_1024_and_zero_string_leakage() {
        use crate::tokenizer::{
            disassemble_token, encode_episode_observation, SymmetryPermuter, TokenHistoryStep,
            DEFAULT_MAX_SEQ_LEN, VOCAB_SIZE,
        };

        for name in [
            "doudizhu_54",
            "guandan_108",
            "mahjong_136",
            "mahjong_sichuan_108",
            "doudizhu_2p_46",
            "tractor_108",
            "gouji_216",
            "baohuang_216",
            "sanguosha_poker_108",
        ] {
            let rule = CompiledRule::compile(load_external_game_spec(name)).unwrap();
            assert!(rule.canonical_ir_tokens.iter().all(|&t| t < VOCAB_SIZE));
            let mut st = new_episode(&rule, 2026);
            let perm = SymmetryPermuter::from_seed(&rule, 2026, true);
            let mut hist = Vec::new();
            let mut acts = Vec::new();
            let mut rng = FastRng::from_seed(98765);

            for _ in 0..40 {
                if st.is_terminal() {
                    break;
                }
                legal_actions(&rule, &st, &mut acts);
                let enc = encode_episode_observation(
                    &rule,
                    &st,
                    &hist,
                    &acts,
                    Some(st.current_seat),
                    &perm,
                    Some(DEFAULT_MAX_SEQ_LEN),
                );
                assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
                for atoks in &enc.legal_action_tokens {
                    assert!(atoks.iter().all(|&t| t < VOCAB_SIZE));
                }
                for m in &enc.debug_mnemonics_preview {
                    assert!(!m.contains('万') && !m.contains('筒') && !m.contains("JQK"));
                }
                let chosen = acts[rng.next_bounded(acts.len())];
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, chosen));
                let _ = step(&rule, &mut st, chosen);
            }
        }
        for tok in 0..VOCAB_SIZE {
            assert!(!disassemble_token(tok).is_empty());
        }

        // Mutating all human strings (`title`, `CardDef.label`, `Pattern.name`, `Block.id`) produces bit-identical u16[]!
        let spec_a = load_external_game_spec("guandan_108");
        let mut spec_b = spec_a.clone();
        spec_b.title = "POISON_TITLE_123456JQK_MAHJONG".into();
        for (i, c) in spec_b.cards.iter_mut().enumerate() {
            c.label = format!("POISON_LBL_{}_万筒条JQK", i);
        }
        for (i, p) in spec_b.subset_patterns.iter_mut().enumerate() {
            p.name = format!("PAT_{}", i);
        }
        let mut id_map = std::collections::HashMap::new();
        for (i, b) in spec_b.blocks.iter().enumerate() {
            id_map.insert(b.id.clone(), format!("b_{}", i));
        }
        for b in &mut spec_b.blocks {
            b.id = id_map[&b.id].clone();
            match &mut b.kind {
                BlockKind::GuardJump {
                    then_block,
                    else_block,
                    ..
                } => {
                    if then_block != "HALT" {
                        *then_block = id_map[then_block].clone();
                    }
                    if else_block != "HALT" {
                        *else_block = id_map[else_block].clone();
                    }
                }
                BlockKind::KeeperOp { next_block, .. }
                | BlockKind::RandomOp { next_block, .. }
                | BlockKind::PlayerSelect { next_block, .. } => {
                    if next_block != "HALT" {
                        *next_block = id_map[next_block].clone();
                    }
                }
                BlockKind::CallSub {
                    target_block,
                    return_block,
                    ..
                } => {
                    if target_block != "HALT" {
                        *target_block = id_map[target_block].clone();
                    }
                    if return_block != "HALT" {
                        *return_block = id_map[return_block].clone();
                    }
                }
                BlockKind::RetSub { fallback_block } => {
                    if !fallback_block.is_empty() && fallback_block != "HALT" {
                        *fallback_block = id_map[fallback_block].clone();
                    }
                }
                BlockKind::PlayerYield {
                    schedule,
                    next_block,
                    ..
                } => {
                    if next_block != "HALT" {
                        *next_block = id_map[next_block].clone();
                    }
                    if let crate::ir::YieldSchedule::PriorityInterrupt {
                        on_all_pass_block,
                        push_return_block,
                        ..
                    } = schedule
                    {
                        if on_all_pass_block != "HALT" {
                            *on_all_pass_block = id_map[on_all_pass_block].clone();
                        }
                        if let Some(rb) = push_return_block {
                            if rb != "HALT" {
                                *rb = id_map[rb].clone();
                            }
                        }
                    }
                }
            }
        }
        let rule_a = CompiledRule::compile(spec_a).unwrap();
        let rule_b = CompiledRule::compile(spec_b).unwrap();
        let (st_a, st_b) = (new_episode(&rule_a, 777), new_episode(&rule_b, 777));
        let (perm_a, perm_b) = (
            SymmetryPermuter::from_seed(&rule_a, 555, true),
            SymmetryPermuter::from_seed(&rule_b, 555, true),
        );
        let (mut acts_a, mut acts_b) = (Vec::new(), Vec::new());
        legal_actions(&rule_a, &st_a, &mut acts_a);
        legal_actions(&rule_b, &st_b, &mut acts_b);
        let enc_a = encode_episode_observation(&rule_a, &st_a, &[], &acts_a, Some(0), &perm_a, Some(2048));
        let enc_b = encode_episode_observation(&rule_b, &st_b, &[], &acts_b, Some(0), &perm_b, Some(2048));
        assert_eq!(enc_a.sequence_tokens, enc_b.sequence_tokens);
        assert_eq!(enc_a.legal_action_tokens, enc_b.legal_action_tokens);
    }

    #[test]
    fn test_symmetry_permuter_bijection_and_fosg_hidden_transfer() {
        use crate::tokenizer::{
            encode_episode_observation, SymmetryPermuter, TokenHistoryStep, TOK_CARD_MAX,
            TOK_HIDDEN_CARD,
        };

        let rule = CompiledRule::compile(load_external_game_spec("mahjong_sichuan_108")).unwrap();
        let perm1 = SymmetryPermuter::from_seed(&rule, 111, true);
        let perm2 = SymmetryPermuter::from_seed(&rule, 222, true);
        assert_ne!(perm1.card_to_tok, perm2.card_to_tok);

        let mut seen = [false; MAX_TYPES];
        for tid in 0..MAX_TYPES {
            let tok = perm1.card_to_tok[tid];
            assert!(tok <= TOK_CARD_MAX && !seen[tok as usize]);
            seen[tok as usize] = true;
            if tid < rule.num_types {
                assert_eq!(perm1.tok_to_card[tok as usize], tid as i16);
            }
        }

        let mut st = new_episode(&rule, 999);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let ev0 = TokenHistoryStep::record_before_step(&rule, &st, acts[0]);
        let _ = step(&rule, &mut st, acts[0]);
        legal_actions(&rule, &st, &mut acts);

        let enc_s0 = encode_episode_observation(&rule, &st, &[ev0], &acts, Some(0), &perm1, Some(2048));
        let enc_s2 = encode_episode_observation(&rule, &st, &[ev0], &acts, Some(2), &perm1, Some(2048));
        let hist_s0 = &enc_s0.sequence_tokens[enc_s0.static_prefix_len..(enc_s0.static_prefix_len + enc_s0.history_section_len)];
        let hist_s2 = &enc_s2.sequence_tokens[enc_s2.static_prefix_len..(enc_s2.static_prefix_len + enc_s2.history_section_len)];
        assert!(!hist_s0.contains(&TOK_HIDDEN_CARD));
        assert!(hist_s2.contains(&TOK_HIDDEN_CARD));
    }

    #[test]
    fn test_head_and_tail_sliding_window_max_seq_len() {
        use crate::tokenizer::{
            encode_decision_frame, encode_episode_observation, encode_static_prefix,
            SymmetryPermuter, TokenHistoryStep, TOK_HISTORY_TRUNCATED, TOK_SEC_HISTORY, VOCAB_SIZE,
        };

        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let st = new_episode(&rule, 31415);
        let perm = SymmetryPermuter::from_seed(&rule, 31415, true);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);

        let mut long_hist = Vec::with_capacity(360);
        for i in 0..360u16 {
            let mut a = VmAction::empty(ActionOp::EmitSubset, (i % 3) as u8);
            a.macro_bucket = 1;
            a.declared_key = (i % 15) as i16;
            a.push_card((i as usize % rule.num_types) as u8, 1);
            long_hist.push(TokenHistoryStep {
                step_num: i + 1,
                block_pc: st.block_pc,
                redeal_gen: st.redeal_count,
                action: a,
                cards_known_mask: st.public_mask_all(),
                option_known_mask: st.public_mask_all(),
            });
        }

        let expected_prefix = encode_static_prefix(&rule, &perm);
        let expected_decision = encode_decision_frame(&rule, &st, Some(0), &perm);

        let enc_unbounded =
            encode_episode_observation(&rule, &st, &long_hist, &acts, Some(0), &perm, None);
        assert!(enc_unbounded.total_seq_len > 2500 && enc_unbounded.truncated_history_steps == 0);

        let enc_2048 =
            encode_episode_observation(&rule, &st, &long_hist, &acts, Some(0), &perm, Some(2048));
        assert!(enc_2048.total_seq_len <= 2048 && enc_2048.truncated_history_steps > 0);
        assert!(enc_2048.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
        assert_eq!(&enc_2048.sequence_tokens[..enc_2048.static_prefix_len], &expected_prefix[..]);
        assert_eq!(
            &enc_2048.sequence_tokens[(enc_2048.total_seq_len - enc_2048.decision_frame_len)..],
            &expected_decision[..]
        );
        assert_eq!(enc_2048.sequence_tokens[enc_2048.static_prefix_len], TOK_SEC_HISTORY);
        assert_eq!(enc_2048.sequence_tokens[enc_2048.static_prefix_len + 1], TOK_HISTORY_TRUNCATED);
    }

    #[test]
    fn test_max_types_128_and_max_cards_384_six_deck_conservation() {
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, VOCAB_SIZE};

        let ts_128t_324c = r#"
            import { defineProgram, Card, Wild, Zone, Money, Pattern, Flows, type CardDef } from "../stdlib";
            const cards: CardDef[] = [];
            for (let t = 0; t < 128; t++) {
              cards.push(Card.def({
                label: `T${t}`, group: t % 4, rank: (t >> 2) + 1,
                coords: [t >> 2, -1], score: t === 127 ? 25 : 0, count: t < 68 ? 3 : 2,
              }));
            }
            export default defineProgram({
              title: "128-Type 324-Card Six-Deck Stress Program",
              seats: 6, maxStepsGuard: 900, cards: Card.reindex(cards),
              partitionMode: "AlternatingPairs",
              money: Money.ledger({ initial: 5000, ante: 50, allowNegative: false }),
              wildSelector: Wild.fixedIds([127]),
              subsetPatterns: [
                Pattern.adjacencyChain({ name: "1", bucket: 1, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "2", bucket: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
                Pattern.uniformScale({ name: "3+", bucket: 14, minLen: 3, maxLen: 6, tierBase: 1 }),
              ],
              setup: Zone.setup({ perSeat: 54 }),
              blocks: [Flows.climbingLoop("play", {
                allowPass: true, finishAllInGroup: true,
                transfer: { PartitionFinishOrder: { both_top_stake: 60, first_third_stake: 30, first_last_stake: 0 } },
              })],
            });
        "#;

        let compiled = compile_rule_source(ts_128t_324c, "stress_128t_324c.ts").unwrap();
        assert_eq!(compiled.num_types, 128);
        assert_eq!(compiled.total_cards, 324);
        assert_eq!(compiled.all_types_mask, u128::MAX);

        let st0 = new_episode(&compiled, 8888);
        assert_eq!(st0.wild_mask, 1u128 << 127);
        assert!(st0.verify_conservation(&compiled.expected_type_counts));

        let perm = SymmetryPermuter::from_seed(&compiled, 8888, true);
        let mut acts = Vec::new();
        legal_actions(&compiled, &st0, &mut acts);
        let enc = encode_episode_observation(&compiled, &st0, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));

        let mut rng = FastRng::from_seed(424242);
        let mut scratch = Vec::new();
        let (steps, fin) = rollout_to_end(&compiled, st0, &mut rng, &mut scratch);
        assert!(steps > 0 && fin.is_terminal());
        assert!(fin.verify_conservation(&compiled.expected_type_counts));
        let net_sum: i64 = fin.money.net_delta[..6].iter().sum();
        assert_eq!(net_sum + fin.money.rake_collected, 0);
    }

    #[test]
    fn test_v06_tractor_108_eff_group_and_trick_follow() {
        let rule = CompiledRule::compile(load_external_game_spec("tractor_108")).unwrap();
        assert_eq!(rule.total_cards, 108);
        let total_pts: i32 = rule.spec.cards.iter().map(|c| (c.score as i32) * (c.count as i32)).sum();
        assert_eq!(total_pts, 200);

        let mut scratch = Vec::new();
        for ep in 0..24u64 {
            let st0 = new_episode(&rule, 10000 + ep);
            assert_eq!(st0.partition_group[0], st0.partition_group[2]);
            assert_eq!(st0.partition_group[1], st0.partition_group[3]);
            let mut rng = FastRng::from_seed(20000 + ep);
            let (steps, fin) = rollout_to_end(&rule, st0, &mut rng, &mut scratch);
            assert!(steps >= 40 && fin.is_terminal());
            assert!((0..4u8).all(|s| fin.zone_totals[zone_seat_private(s) as usize] == 0));
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            // 2v2 AlternatingPairs preserved across SequentialAuction + Aux0Exchange + TrickFollowLoop
            assert_eq!(fin.partition_group[0], fin.partition_group[2]);
            assert_eq!(fin.partition_group[1], fin.partition_group[3]);
            // All 4 level-7 types and both jokers merged into eff_group == 4
            for c in &rule.spec.cards {
                if c.rank == 7 || c.group == 4 {
                    assert_eq!(fin.eff_group[c.id as usize], 4);
                }
            }
            let sum_delta: i64 = fin.money.net_delta[..4].iter().sum();
            assert_eq!(sum_delta + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v06_gouji_216_locked_three_and_opposite_priority() {
        let rule = CompiledRule::compile(load_external_game_spec("gouji_216")).unwrap();
        assert_eq!(rule.total_cards, 216);
        assert_eq!(rule.spec.num_seats, 6);

        let mut st = new_episode(&rule, 30303);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let leader = st.current_seat;
        // 憋三: Seat holds 36 cards at start (cannot consist solely of 16 copies of rank 3), so id=0 ("3") must NEVER appear in opening legal actions!
        assert!(!acts.iter().any(|a| a.pairs[..(a.num_pairs as usize)].iter().any(|&(tid, cnt)| tid == 0 && cnt > 0)));
        // 对头优先: Lead emit routes directly to opposite rival `(leader + 3) % 6`
        let lead_emit = acts.iter().copied().find(|a| a.op == ActionOp::EmitSubset).unwrap();
        step(&rule, &mut st, lead_emit);
        assert_eq!(st.current_seat, (leader + 3) % 6);

        let mut scratch = Vec::new();
        for ep in 0..16u64 {
            let s0 = new_episode(&rule, 40000 + ep);
            let mut rng = FastRng::from_seed(50000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s0, &mut rng, &mut scratch);
            assert!(steps > 50 && fin.is_terminal());
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            let sum_delta: i64 = fin.money.net_delta[..6].iter().sum();
            assert_eq!(sum_delta + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v06_baohuang_216_hidden_guard_and_reveal() {
        let rule = CompiledRule::compile(load_external_game_spec("baohuang_216")).unwrap();
        assert_eq!(rule.total_cards, 216);
        let mut saw_hidden_guard = false;
        let mut saw_reveal = false;
        let mut scratch = Vec::new();

        for ep in 0..32u64 {
            let mut st = new_episode(&rule, 61000 + ep);
            let pivot = st.pivot_seat;
            let third_party = (0..5u8).find(|&s| st.partition_group[s as usize] == 1).unwrap();
            let obs = observe_state(&rule, &st, Some(third_party));
            assert_eq!(obs.seats[pivot as usize].team, 0);
            for s in 0..5usize {
                if s != pivot as usize && s != third_party as usize {
                    assert_eq!(obs.seats[s].team, 255, "Non-pivot roles must stay hidden in FOSG!");
                    if st.partition_group[s] == 0 {
                        saw_hidden_guard = true;
                    }
                }
            }

            let mut rng = FastRng::from_seed(71000 + ep);
            while !st.is_terminal() {
                legal_actions(&rule, &st, &mut scratch);
                let act = scratch[rng.next_bounded(scratch.len())];
                let had_ally = act.pairs[..(act.num_pairs as usize)].iter().any(|&(t, c)| t == 14 && c > 0);
                let actor = act.actor;
                step(&rule, &mut st, act);
                if had_ally && actor != pivot {
                    assert_eq!(st.partition_known_mask[actor as usize], st.public_mask_all());
                    saw_reveal = true;
                }
            }
            assert!(st.verify_conservation(&rule.expected_type_counts));
            let sum_delta: i64 = st.money.net_delta[..5].iter().sum();
            assert_eq!(sum_delta + st.money.rake_collected, 0);
        }
        assert!(saw_hidden_guard && saw_reveal);
    }

    #[test]
    fn test_v06_sanguosha_poker_108_targeted_stack_and_equips() {
        let rule = CompiledRule::compile(load_external_game_spec("sanguosha_poker_108")).unwrap();
        assert_eq!(rule.total_cards, 108);
        assert_eq!(rule.num_types, 94);
        assert!(rule.spec.cards.iter().any(|c| c.label == "♠2·八卦阵"));
        assert!(rule.spec.cards.iter().any(|c| c.label == "♣Q·借刀杀人"));

        let mut saw_resp_stack = false;
        let mut saw_equip_slot = false;
        let mut saw_elim_victory = false;
        let mut scratch = Vec::new();

        for ep in 0..24u64 {
            let mut st = new_episode(&rule, 82000 + ep);
            assert_eq!(st.seat_regs[st.pivot_seat as usize][1], 5);
            for s in 0..5usize {
                if s != st.pivot_seat as usize {
                    assert_eq!(st.seat_regs[s][1], 4);
                }
            }
            let mut rng = FastRng::from_seed(92000 + ep);
            while !st.is_terminal() {
                if st.frame_depth > 0 {
                    saw_resp_stack = true;
                }
                if (0..5u8).any(|s| st.zone_totals[zone_seat_public(s) as usize] > 0) {
                    saw_equip_slot = true;
                }
                legal_actions(&rule, &st, &mut scratch);
                assert!(!scratch.is_empty());
                let act = scratch[rng.next_bounded(scratch.len())];
                step(&rule, &mut st, act);
                assert!(st.verify_conservation(&rule.expected_type_counts));
            }
            if st.winning_group >= 0 {
                saw_elim_victory = true;
            }
            let sum_delta: i64 = st.money.net_delta[..5].iter().sum();
            assert_eq!(sum_delta + st.money.rake_collected, 0);
        }
        assert!(saw_resp_stack && saw_equip_slot && saw_elim_victory);
    }

    #[test]
    fn test_v07_unigame_asymmetric_blind_swap_and_permissioned_vars_and_carry() {
        use crate::machine::new_episode_with_carry;
        use crate::machine_automaton::export_match_carry;
        use crate::tokenizer::{
            encode_episode_observation, SymmetryPermuter, TokenHistoryStep, TOK_HIDDEN_CARD,
            VOCAB_SIZE,
        };

        let rule =
            CompiledRule::compile(load_external_game_spec("asymmetric_blind_swap_54")).unwrap();
        let mut st = new_episode(&rule, 2027001);
        // KeeperOp incremented cross-episode round counter `regs[5]` from 0 -> 1 on entry
        assert_eq!(st.regs[5], 1);

        // Step auction: pick level-3 bid so current actor immediately becomes PivotSeat with 20 cards
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let max_bid = *acts
            .iter()
            .find(|a| a.op == ActionOp::SelectOption && a.param == 3)
            .unwrap();
        let pivot = st.current_seat;
        step(&rule, &mut st, max_bid);
        assert_eq!(st.pivot_seat, pivot);
        assert_eq!(st.zone_totals[zone_seat_private(pivot) as usize], 20);

        // RandomOp rolled secret die `1..=6` into `seat_regs[pivot][2]` with `OwnerOnly` visibility!
        let rolled_die = st.seat_regs[pivot as usize][2];
        assert!((1..=6).contains(&rolled_die));
        let other = (pivot + 1) % 3;
        let obs_other_before = observe_state(&rule, &st, Some(other));
        let obs_pivot_before = observe_state(&rule, &st, Some(pivot));
        assert_eq!(obs_other_before.seats[pivot as usize].seat_regs[2], i32::MIN);
        assert_eq!(obs_other_before.seats[pivot as usize].seat_regs[3], i32::MIN);
        assert_eq!(obs_pivot_before.seats[pivot as usize].seat_regs[2], rolled_die);
        assert_eq!(obs_pivot_before.seats[pivot as usize].seat_regs[3], 7);

        // Asymmetric Simultaneous Blind Swap (`PlayerSelect::SimultaneousAll -> Box.seatSlot(2)`):
        // Pivot has bounds `[1, 2]`; non-pivot seats have bounds `[3, 3]`!
        assert_eq!(st.pending_mode, PendingMode::SimultaneousBarrier);
        let perm = SymmetryPermuter::from_seed(&rule, 2027001, true);
        let mut hist = Vec::new();
        for s in 0..3u8 {
            assert_eq!(st.current_seat, s);
            legal_actions(&rule, &st, &mut acts);
            if s == pivot {
                assert!(acts.iter().any(|a| a.total_cards == 1));
                assert!(acts.iter().any(|a| a.total_cards == 2));
                assert!(acts.iter().all(|a| a.total_cards == 1 || a.total_cards == 2));
                // Intentionally select 1 card for PivotSeat!
                let pick1 = *acts.iter().find(|a| a.total_cards == 1).unwrap();
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, pick1));
                step(&rule, &mut st, pick1);
            } else {
                assert!(acts.iter().all(|a| a.total_cards == 3));
                let pick3 = acts[0];
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, pick3));
                step(&rule, &mut st, pick3);
            }
            if s == 0 {
                // Mid-barrier check: seat 0's items sit inside `Box.seatSlot(2, 0)` and stay blind to seat 1!
                assert!(st.zone_totals[zone_seat_box(2, 0) as usize] > 0);
                legal_actions(&rule, &st, &mut acts);
                let enc1 = encode_episode_observation(&rule, &st, &hist, &acts, Some(1), &perm, Some(2048));
                assert!(enc1.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
                let hist_slice = &enc1.sequence_tokens[enc1.static_prefix_len..(enc1.static_prefix_len + enc1.history_section_len)];
                assert!(hist_slice.contains(&TOK_HIDDEN_CARD));
            }
        }

        // KeeperOp::MoveBox (`ring_offset = +1`) atomically delivered `tmp[s] -> hand[(s+1)%3]` and emptied `tmp`!
        for s in 0..3u8 {
            assert_eq!(st.zone_totals[zone_seat_box(2, s) as usize], 0);
        }
        assert_eq!(st.zone_totals[zone_seat_private(pivot) as usize], 22);
        assert_eq!(st.zone_totals[zone_seat_private((pivot + 1) % 3) as usize], 15);
        assert_eq!(st.zone_totals[zone_seat_private((pivot + 2) % 3) as usize], 17);
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // KeeperOp::SetVisVar flipped `seat_regs[pivot][2]` to `PublicAll`, while `seat_regs[pivot][3]` remained `OwnerOnly`!
        let obs_other_after = observe_state(&rule, &st, Some(other));
        assert_eq!(obs_other_after.seats[pivot as usize].seat_regs[2], rolled_die);
        assert_eq!(obs_other_after.seats[pivot as usize].seat_regs[3], i32::MIN);

        // Roll out Episode 1 to completion and test `MatchCarry` across Episode 2
        let mut rng = FastRng::from_seed(77777);
        let mut scratch = Vec::new();
        let (steps, fin1) = rollout_to_end(&rule, st, &mut rng, &mut scratch);
        assert!(steps > 0 && fin1.is_terminal());
        assert!(fin1.verify_conservation(&rule.expected_type_counts));
        let net_sum: i64 = fin1.money.net_delta[..3].iter().sum();
        assert_eq!(net_sum + fin1.money.rake_collected, 0);

        let carry1 = export_match_carry(&rule, &fin1);
        assert_eq!(carry1.carried_global_vars, vec![(5, 1)]);
        assert_eq!(carry1.carried_seat_vars[0].0, 4);
        assert_eq!(carry1.carried_seat_vars[0].1[pivot as usize], 1);

        let st2 = new_episode_with_carry(&rule, 2027002, &carry1);
        assert_eq!(st2.regs[5], 2);
        assert_eq!(st2.seat_regs[pivot as usize][4], 1);
        assert!(rule.gpu_compatible);
    }

    #[test]
    fn test_v07_cross_genre_dice_cup_spatial_board_lines_and_gpu_automaton() {
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, VOCAB_SIZE};

        let gd_rule = CompiledRule::compile(load_external_game_spec("guandan_108")).unwrap();
        let dice_rule =
            CompiledRule::compile(load_external_game_spec("dice_cup_clash_36")).unwrap();
        let grid_rule =
            CompiledRule::compile(load_external_game_spec("spatial_grid_line_36")).unwrap();
        assert!(gd_rule.gpu_compatible);
        assert!(dice_rule.gpu_compatible);
        assert!(grid_rule.gpu_compatible);

        // 1. Dice Cup Game (`dice_cup_clash_36`): 36 6-sided dice, 1-pip universal wild ("飞"), RandomOp table & secret die
        assert_eq!(dice_rule.total_cards, 36);
        assert_eq!(dice_rule.num_types, 6);
        let st_d = new_episode(&dice_rule, 9911);
        assert_eq!(st_d.wild_mask, 1u128 << 0);
        assert!((1..=6).contains(&st_d.regs[1]));
        // 2x ⚅ (id=5) + 2x ⚀ wild (id=0) -> parses as 4-of-a-kind CupBomb (tier >= 1)!
        let bomb_cands =
            parse_played_cards(&dice_rule, 0, &st_d.eff_rank, st_d.wild_mask, None, &[(5, 2), (0, 2)]);
        assert!(bomb_cands.iter().any(|a| a.declared_tier >= 1));

        let mut scratch = Vec::new();
        for ep in 0..32u64 {
            let s0 = new_episode(&dice_rule, 51000 + ep);
            let mut rng = FastRng::from_seed(61000 + ep);
            let (steps, fin) = rollout_to_end(&dice_rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&dice_rule.expected_type_counts));
            let net_sum: i64 = fin.money.net_delta[..3].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }

        // 2. 2D 6x6 Spatial Board Line Game (`spatial_grid_line_36`): 4 directions + 2x2 center square + zero edge wrap!
        assert_eq!(grid_rule.total_cards, 36);
        assert_eq!(grid_rule.num_types, 36);
        let cell = |lbl: &str| -> u8 {
            grid_rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id
        };
        let st_g = new_episode(&grid_rule, 7722);
        // Horizontal 4-line: A1-A2-A3-A4 (bucket 2)
        let horiz = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A1"), 1), (cell("A2"), 1), (cell("A3"), 1), (cell("A4"), 1)],
        );
        assert!(horiz.iter().any(|a| a.macro_bucket == 2 && a.declared_tier == 1));
        // Vertical 4-line: A3-B3-C3-D3 (bucket 3)
        let vert = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A3"), 1), (cell("B3"), 1), (cell("C3"), 1), (cell("D3"), 1)],
        );
        assert!(vert.iter().any(|a| a.macro_bucket == 3 && a.declared_tier == 1));
        // Main diagonal `\` 4-line: A1-B2-C3-D4 (bucket 4)
        let mdiag = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A1"), 1), (cell("B2"), 1), (cell("C3"), 1), (cell("D4"), 1)],
        );
        assert!(mdiag.iter().any(|a| a.macro_bucket == 4 && a.declared_tier == 1));
        // Anti-diagonal `/` 4-line: A4-B3-C2-D1 (bucket 5)
        let adiag = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A4"), 1), (cell("B3"), 1), (cell("C2"), 1), (cell("D1"), 1)],
        );
        assert!(adiag.iter().any(|a| a.macro_bucket == 5 && a.declared_tier == 1));
        // Center 2x2 fortress square: C3-C4-D3-D4 (bucket 6, tier 2)
        let sq = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("C3"), 1), (cell("C4"), 1), (cell("D3"), 1), (cell("D4"), 1)],
        );
        assert!(sq.iter().any(|a| a.macro_bucket == 6 && a.declared_tier == 2));
        // Row-boundary non-wraparound invariant: A5-A6-B1 must NEVER match any line!
        let wrap = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A5"), 1), (cell("A6"), 1), (cell("B1"), 1)],
        );
        assert!(wrap.is_empty(), "Off-board sentinel stride must reject row wraparound!");

        let perm = SymmetryPermuter::from_seed(&grid_rule, 7722, true);
        let mut acts = Vec::new();
        legal_actions(&grid_rule, &st_g, &mut acts);
        let enc = encode_episode_observation(&grid_rule, &st_g, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));

        for ep in 0..32u64 {
            let s0 = new_episode(&grid_rule, 81000 + ep);
            let mut rng = FastRng::from_seed(91000 + ep);
            let (steps, fin) = rollout_to_end(&grid_rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&grid_rule.expected_type_counts));
            let net_sum: i64 = fin.money.net_delta[..4].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v08_nlh_call_ret_betting_and_pure_alu_all_in_side_pots() {
        use crate::machine::enter_block_public;
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, TOK_FRAME_DEPTH_TAG, VOCAB_SIZE};

        let rule = CompiledRule::compile(load_external_game_spec("texas_holdem_nlh_52")).unwrap();
        let st0 = new_episode(&rule, 42);
        // Pre-Flop SB=10, BB=20 posted automatically, then `CALL @bet_street_entry` pushed FrameStack[0]!
        assert_eq!(st0.frame_depth, 1);
        assert_eq!(st0.money.pot, 30);
        assert_eq!(st0.seat_regs[1][0], 10);
        assert_eq!(st0.seat_regs[2][0], 20);

        let perm = SymmetryPermuter::from_seed(&rule, 808, true);
        let mut acts = Vec::new();
        legal_actions(&rule, &st0, &mut acts);
        assert!(!acts.is_empty());
        let enc = encode_episode_observation(&rule, &st0, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
        assert!(enc.sequence_tokens.contains(&TOK_FRAME_DEPTH_TAG));

        // Verify pure-ALU 3-player unequal All-In water-level main/side-pot + uncalled overbet refund (ZERO kernel Escrow!)
        let mut st_pot = new_episode(&rule, 100);
        let commits = [100i64, 500, 1000];
        let scores = [9000i32, 5000, 1000];
        st_pot.money.pot = 1600;
        for s in 0..3 {
            st_pot.money.entry_cap[s] = commits[s];
            st_pot.money.balance[s] = 0;
            st_pot.money.net_delta[s] = -commits[s];
            st_pot.seat_regs[s][0] = commits[s] as i32; // sCommitted
            st_pot.seat_regs[s][1] = 1; // sActive
            st_pot.seat_regs[s][2] = scores[s]; // sScore
        }
        let settle_pc = rule.spec.blocks.iter().position(|b| b.id == "settle_pots_cp_0").unwrap() as u8;
        enter_block_public(&rule, &mut st_pot, settle_pc);
        assert!(st_pot.is_terminal());
        assert_eq!(st_pot.money.pot, 0);
        assert_eq!(st_pot.money.balance[0], 300); // 100*3 main pot
        assert_eq!(st_pot.money.balance[1], 800); // (500-100)*2 side pot
        assert_eq!(st_pot.money.balance[2], 500); // (1000-500)*1 uncalled overbet refund
        assert_eq!(st_pot.money.net_delta[0] + st_pot.money.net_delta[1] + st_pot.money.net_delta[2], 0);

        let mut scratch = Vec::new();
        for ep in 0..48u64 {
            let s = new_episode(&rule, 92000 + ep);
            let mut rng = FastRng::from_seed(93000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert_eq!(fin.money.pot, 0);
            assert_eq!(fin.frame_depth, 0);
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            assert_eq!(fin.money.net_delta[..3].iter().sum::<i64>() + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v08_board_graph_site_id_edges_bottom_draw_and_priority_interrupt_framestack() {
        use crate::state::{zone_seat_private, ActionOp, CardInst, ZONE_PUBLIC, ZONE_SOURCE};

        // `CardInst.site_id: u16` occupies existing repr(C) padding -> +0 bytes!
        assert_eq!(std::mem::size_of::<CardInst>(), 32);

        let rule = CompiledRule::compile(load_external_game_spec("board_graph_tactics_16")).unwrap();
        let n_cards = rule.total_cards as usize;
        assert!(rule.spec.blocks.iter().all(|b| matches!(
            b.kind,
            BlockKind::GuardJump { .. }
                | BlockKind::KeeperOp { .. }
                | BlockKind::RandomOp { .. }
                | BlockKind::PlayerSelect { .. }
                | BlockKind::PlayerYield { .. }
                | BlockKind::CallSub { .. }
                | BlockKind::RetSub { .. }
        )));

        let act_val = |a: &crate::state::VmAction| -> i32 {
            if a.declared_shape != 0 || a.param == 0 { a.declared_shape as i32 } else { a.param as i32 }
        };
        let mut st = new_episode(&rule, 77);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        assert_eq!(acts.len(), 16);
        let pick5 = *acts.iter().find(|a| act_val(a) == 5).unwrap();
        let _ = step(&rule, &mut st, pick5);
        assert!(st.seat_regs[0][0] > 0);
        assert!(st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 5));

        let src_ids: Vec<usize> = (0..n_cards).filter(|&i| st.instances[i].zone_id == ZONE_SOURCE).collect();
        let (top_src, bot_src) = (*src_ids.first().unwrap(), *src_ids.last().unwrap());
        assert_ne!(top_src, bot_src);

        // PriorityInterrupt: Seat 0 passes, Seat 1 preempts -> pushes `post_interrupt` onto FrameStack & draws Source[Bottom]!
        for _ in 0..2 {
            legal_actions(&rule, &st, &mut acts);
            let chosen = if st.current_seat == 0 {
                *acts.iter().find(|a| a.op == ActionOp::Pass).unwrap()
            } else {
                *acts.iter().find(|a| a.op != ActionOp::Pass).unwrap()
            };
            let _ = step(&rule, &mut st, chosen);
        }
        assert_eq!(st.frame_depth, 1);
        assert_eq!(st.instances[top_src].zone_id, ZONE_SOURCE);
        assert_eq!(st.instances[bot_src].zone_id, zone_seat_private(1));

        // AdjacentAlongEdges from site 5 on 4x4 + X-diagonal [5,10] -> {1, 4, 6, 9, 10}
        legal_actions(&rule, &st, &mut acts);
        let mut adj: Vec<i32> = acts.iter().map(act_val).collect();
        adj.sort();
        assert_eq!(adj, vec![1, 4, 6, 9, 10]);
        let pick10 = *acts.iter().find(|a| act_val(a) == 10).unwrap();
        let _ = step(&rule, &mut st, pick10);
        assert_eq!(st.frame_depth, 0);
        assert!(!st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 5));
        assert!(st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 10));

        let mut scratch = Vec::new();
        for ep in 0..32u64 {
            let s = new_episode(&rule, 94000 + ep);
            let mut rng = FastRng::from_seed(95000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal() && fin.frame_depth == 0);
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            assert_eq!(fin.money.net_delta[..2].iter().sum::<i64>() + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v09_all_14_games_pure_7_block_risc_isa() {
        let ws = locate_workspace_root(None);
        let games_dir = ws.join("games");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&games_dir)
            .expect("read games dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
            .collect();
        paths.sort();
        assert_eq!(paths.len(), 14);

        let mut gpu_count = 0usize;
        let mut scratch = Vec::new();
        for path in &paths {
            let rule = compile_ts_file(path)
                .unwrap_or_else(|e| panic!("failed to compile {:?}: {}", path, e));
            assert!(!rule.spec.blocks.is_empty());
            for blk in &rule.spec.blocks {
                assert!(matches!(
                    blk.kind,
                    BlockKind::GuardJump { .. }
                        | BlockKind::KeeperOp { .. }
                        | BlockKind::RandomOp { .. }
                        | BlockKind::PlayerSelect { .. }
                        | BlockKind::CallSub { .. }
                        | BlockKind::RetSub { .. }
                        | BlockKind::PlayerYield { .. }
                ));
            }
            if rule.gpu_compatible {
                gpu_count += 1;
            }
            for seed in 0..8u64 {
                let s = new_episode(&rule, 0x0900_0000 + seed);
                let mut rng = FastRng::from_seed(0x0900_CAFE ^ seed);
                let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
                assert!(steps > 0 && fin.is_terminal(), "game '{}' failed rollout", rule.spec.title);
                assert!(fin.verify_conservation(&rule.expected_type_counts));
                let net_sum: i64 = fin.money.net_delta[..(rule.spec.num_seats as usize)].iter().sum();
                assert_eq!(net_sum + fin.money.pot + fin.money.rake_collected, 0, "zero-sum violated in '{}'", rule.spec.title);
            }
        }
        assert_eq!(gpu_count, 8, "all 8 <=4-seat VPU games must be GPU-compatible");
    }

    #[test]
    fn test_v10_zero_copy_batch_ffi_and_pure_3_vpu_isa() {
        use std::sync::Arc;
        use crate::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::tokenizer::VOCAB_SIZE;

        let ws = locate_workspace_root(None);
        let mut paths: Vec<PathBuf> = std::fs::read_dir(ws.join("games"))
            .expect("read games dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
            .collect();
        paths.sort();
        assert_eq!(paths.len(), 14);

        let (b, seq_cap, act_cap) = (8usize, 768usize, 64usize);
        let mut obs_tokens = vec![0u16; b * seq_cap];
        let mut obs_lens = vec![0u16; b];
        let mut act_tokens = vec![0u16; b * act_cap * ACTION_TOKEN_STRIDE];
        let mut legal_mask = vec![0u8; b * act_cap];
        let mut num_legal = vec![0u16; b];
        let mut cur_seat = vec![0u8; b];
        let mut act_idx = vec![0u16; b];
        let mut rewards = vec![0.0f32; b * MAX_SEATS];
        let mut dones = vec![0u8; b];
        let mut win_grp = vec![-1i8; b];

        for path in &paths {
            let rule = Arc::new(compile_ts_file(path).expect("compile ts"));
            let mut env = BatchEnv::new(Arc::clone(&rule), b, 0x1000_2027, seq_cap, act_cap, true);
            for step_k in 0..32usize {
                env.encode_into(
                    &mut obs_tokens,
                    &mut obs_lens,
                    &mut act_tokens,
                    &mut legal_mask,
                    &mut num_legal,
                    &mut cur_seat,
                );
                for i in 0..b {
                    let olen = obs_lens[i] as usize;
                    assert!((16..=seq_cap).contains(&olen));
                    let nleg = num_legal[i] as usize;
                    assert!(nleg >= 1);
                    act_idx[i] = ((step_k + i * 3) % nleg) as u16;
                }
                assert!(obs_tokens.iter().all(|&t| t < VOCAB_SIZE));
                assert!(act_tokens.iter().all(|&t| t < VOCAB_SIZE));
                env.step_into(&act_idx, true, &mut rewards, &mut dones, &mut win_grp);
            }
        }
    }
}
