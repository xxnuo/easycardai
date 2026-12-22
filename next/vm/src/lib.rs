//! `unicard-vm` v0.4: Pure Zero-Game-Prior Fixed-Deck Card Virtual Machine
//! built strictly on 5 First-Class Citizens (`Card`, `Zone`, `Money`, `Pattern`, `Block`)
//! with an external, 100% transparent TypeScript standard library (`stdlib/*.ts`) and zero built-in games.

pub mod compiler;
pub mod gpu_wgpu;
pub mod ir;
pub mod machine;
pub mod money;
pub mod pattern;
pub mod scheduler;
pub mod server;
pub mod simd_ops;
pub mod snapshot;
pub mod state;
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
        assert_eq!(st.block_pc, 0);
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
            5,
            "PriorOrderExchange + main loop must compile to 5 pure Basic Blocks!"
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

                assert_eq!(rule.spec.blocks[st.block_pc as usize].id, "main_play_loop");
                assert_eq!(st.current_seat, 3);
                assert!(st.verify_conservation(&rule.expected_type_counts));
                tested_exchange = true;
            } else if cur_blk == "main_play_loop" {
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
        assert_eq!(st.block_pc, 1);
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
            block_pc: 2,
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
        ] {
            let rule = compile_ts_file(&ws.join("games").join(format!("{}.ts", name))).unwrap();
            let rep = sched.benchmark_suite(&rule, 512);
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
                Block.subsetCompareLoop("loop", {
                  allowPass: false,
                  scaleMinTier: 1,
                  collectStagingScore: true,
                  transfer: { CapturedScoreDiff: { stake_per_point: 5 } },
                }),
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
              blocks: [Block.subsetCompareLoop("main", { transfer: { PivotAsymmetricZeroSum: { unit_stake: 1 } } })],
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
}
