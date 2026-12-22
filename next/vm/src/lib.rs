//! `unicard-vm` v0.2: Zero-Game-Prior Universal Fixed-Deck Card Game Virtual Machine
//! built on 4 First-Class Objects (`Zone`, `Money`, `Pattern`, `Turn`) and an LLVM-inspired
//! 3-stage pipeline (`Declarative Frontend -> Typed IR & Passes -> Multi-Target CPU SIMD / GPU Backends`).

pub mod compiler;
pub mod gpu_wgpu;
pub mod ir;
pub mod machine;
pub mod money;
pub mod pattern;
pub mod presets;
pub mod scheduler;
pub mod server;
pub mod simd_ops;
pub mod state;
pub mod ts_frontend;

#[cfg(test)]
mod tests {
    use crate::compiler::CompiledRule;
    use crate::ir::*;
    use crate::machine::{
        legal_actions, load_snapshot, new_episode, new_episode_with_balances, observe_state,
        resample_hidden_for_observer, rollout_to_end, step,
    };
    use crate::money::{MoneyLedger, MoneyRuleSpec};
    use crate::pattern::{
        generate_climbing_actions, is_ready_hand, matches_any_partition_win, parse_played_cards,
    };
    use crate::presets::{
        build_doudizhu_2p_46_spec, build_doudizhu_54_spec, build_guandan_108_spec,
        build_mahjong_136_spec, build_sichuan_bloody_mahjong_108_spec,
    };
    use crate::scheduler::HeterogeneousVmScheduler;
    use crate::simd_ops::{mask_counts_ge, mask_counts_ge_scalar, FastRng};
    use crate::state::*;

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

        // Case 1: Landlord (Seat 0) has 2000 beans, Peasant A (Seat 1) has 300, Peasant B (Seat 2) has 10000.
        // Raw owed stake = 2400 from each peasant to Landlord.
        // Step B caps A's outflow to 300 (B stays 2400 -> total 2700).
        // Step C caps Landlord's total win to Landlord's own 2000 beans proportionally!
        let mut l1 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_win = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_win[1][0] = 2400;
        owed_win[2][0] = 2400;
        l1.transfer_matrix(&mspec, &owed_win);
        assert_eq!(l1.net_delta[0], 2000, "Landlord win capped by own 2000 beans!");
        assert!(l1.balance[1] >= 0 && l1.net_delta[1] >= -300, "Peasant A protected from negative balance!");
        assert_eq!(l1.net_delta[0] + l1.net_delta[1] + l1.net_delta[2], 0, "Strict zero-sum!");

        // Case 2: Landlord (2000) LOSES 2400 to A (300) and 2400 to B (10000).
        // Step B scales Landlord's 4800 total loss down to 2000 (1000 to A, 1000 to B).
        // Step C caps Peasant A's win at A's own entry_cap = 300!
        let mut l2 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_lose = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_lose[0][1] = 2400;
        owed_lose[0][2] = 2400;
        l2.transfer_matrix(&mspec, &owed_lose);
        assert_eq!(l2.net_delta[1], 300, "Peasant A win capped at own 300 beans!");
        assert_eq!(l2.net_delta[2], 1000);
        assert_eq!(l2.net_delta[0], -1300);
        assert_eq!(l2.balance[0], 700);
    }

    #[test]
    fn test_doudizhu_54_redeal_min_money_doubling_and_spring() {
        let spec = build_doudizhu_54_spec();
        let rule = CompiledRule::compile(spec).expect("compile doudizhu_54");

        // Seat 0 has 3000, Seat 1 has 500 (after 50 ante -> 450 < 2000!), Seat 2 has 5000
        let mut st = new_episode_with_balances(&rule, 1001, Some(&[3000, 500, 5000]));
        assert_eq!(st.money.rake_collected, 150);

        // Test All-Pass Redeal: 3 passes must trigger `redeal_count == 1` and stay in Phase 0!
        let mut acts = Vec::new();
        for _ in 0..3 {
            let actor = st.current_seat;
            step(&rule, &mut st, VmAction::empty(ActionKind::Pass, actor));
        }
        assert_eq!(st.redeal_count, 1, "All-pass auction must trigger automatic redeal!");
        assert_eq!(st.phase_idx, 0);
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // Now bid 3 (or ShowHandBid!) to enter SimultaneousMultiplier phase
        legal_actions(&rule, &st, &mut acts);
        let show_bid = *acts
            .iter()
            .find(|a| a.kind == ActionKind::ShowHandBid)
            .expect("ShowHandBid option available");
        let landlord = st.current_seat;
        step(&rule, &mut st, show_bid);
        assert_eq!(st.money.global_mult, 6, "Bid 3 * ShowHand x2 = x6!");
        let obs_other = observe_state(&rule, &st, Some((landlord + 1) % 3));
        assert_eq!(
            obs_other.seats[landlord as usize]
                .hand_cards
                .iter()
                .filter(|c| c.known)
                .count(),
            20,
            "ShowHandBid must expose all 20 landlord cards publicly!"
        );

        // Phase 1: SimultaneousMultiplier -> verify Seat 1 (450 beans < 2000) CANNOT pick x4 Super Double,
        // while Seat 0 (2950 beans >= 2000) and Seat 2 (4950 beans >= 2000) CAN!
        for s in 0..3u8 {
            legal_actions(&rule, &st, &mut acts);
            assert_eq!(st.current_seat, s);
            let has_x4 = acts.iter().any(|a| a.param == 4);
            if s == 1 {
                assert!(!has_x4, "Money.require(2000) must disable x4 Super Double for Seat 1 (450 beans)!");
            } else {
                assert!(has_x4, "Rich seat {} must have x4 Super Double unlocked!", s);
            }
            let pick = acts.last().copied().unwrap();
            step(&rule, &mut st, pick);
        }

        // Rollout 150 full games and verify non-negative Money balances + rake accounting + card conservation
        let mut scratch = Vec::with_capacity(256);
        for ep in 0..150u64 {
            let s0 = new_episode_with_balances(&rule, 5000 + ep, Some(&[1200, 400, 8000]));
            let mut rng = FastRng::from_seed(9000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            for s in 0..3 {
                assert!(fin.money.balance[s] >= 0, "Bankruptcy floor violated!");
            }
            let net_sum: i64 = fin.money.net_delta[..3].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0, "Money + Rake conservation violated!");
        }
    }

    #[test]
    fn test_guandan_108_tribute_resist_and_reverse_card_parser() {
        let mut spec = build_guandan_108_spec(7);
        // Set previous_finish_order = [0, 2, 1, 3] (Seat 0 won 1st, Seat 3 finished last -> Seat 3 tributes to Seat 0!)
        spec.setup.previous_finish_order = vec![0, 2, 1, 3];
        let rule = CompiledRule::compile(spec).expect("compile guandan_108");

        let find_tid = |lbl: &str| -> u8 {
            rule.spec.deck.iter().find(|c| c.label == lbl).unwrap().id
        };

        // Find a seed where losing team (1, 3) does NOT hold both Red Jokers so TributeExchange executes
        let mut tested_tribute = false;
        for seed in 1..100u64 {
            let mut st = new_episode(&rule, seed);
            if st.phase_idx == 0 {
                // Tribute active! Seat 3 must give highest non-wild card publicly to Seat 0
                assert_eq!(st.current_seat, 3);
                let mut acts = Vec::new();
                legal_actions(&rule, &st, &mut acts);
                assert!(acts.iter().all(|a| a.kind == ActionKind::GiveTribute));
                step(&rule, &mut st, acts[0]);

                // Now Seat 0 returns a `<= 10` card privately (`Shared` between Seat 0 & Seat 3!)
                assert_eq!(st.current_seat, 0);
                legal_actions(&rule, &st, &mut acts);
                assert!(acts.iter().all(|a| a.kind == ActionKind::ReturnTribute));
                let ret_tid = acts[0].pairs[0].0;
                assert!(rule.spec.deck[ret_tid as usize].base_power <= 10);
                step(&rule, &mut st, acts[0]);

                // Verify `phase_idx` moved to ClimbingLoop (1), Seat 3 leads, and conservation holds!
                assert_eq!(st.phase_idx, 1);
                assert_eq!(st.current_seat, 3);
                assert!(st.verify_conservation(&rule.expected_type_counts));
                tested_tribute = true;
                break;
            }
        }
        assert!(tested_tribute, "Must exercise Tribute + ReturnTribute flow");

        // Test Reverse Physical Card Parser & Wildcard Disambiguation (`Pattern::parse_played_cards`)!
        let st = new_episode(&rule, 42);
        let h7 = find_tid("♥7");
        let s7 = find_tid("♠7");
        let c7 = find_tid("♣7");
        let d8 = find_tid("♦8");
        let s8 = find_tid("♠8");
        // `♥7(wild) + ♠7 + ♣7 + ♦8 + ♠8` can be EITHER `777+88 (key=15 boosted)` OR `888+77 (key=8)`!
        let cands = parse_played_cards(
            &rule,
            0,
            &st.eff_power,
            st.wild_mask,
            None,
            &[(h7, 1), (s7, 1), (c7, 1), (d8, 1), (s8, 1)],
        );
        assert!(
            cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 15),
            "Must parse 777+88 with boosted level-7 key=15!"
        );
        assert!(
            cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 8),
            "Must also disambiguate 888(with ♥7)+77 key=8!"
        );

        // `♠5 + ♠6 + ♥7(wild) + ♠8 + ♠9` -> parsed top candidate must be StraightFlush (Tier 3)!
        let sf_cands = parse_played_cards(
            &rule,
            0,
            &st.eff_power,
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
        assert_eq!(sf_cands[0].declared_tier, 3, "Top parsed interpretation must be Tier 3 StraightFlush!");
    }

    #[test]
    fn test_sichuan_swap3_bloody_multiwin_and_mahjong_136() {
        // 1. Sichuan 108-tile Mahjong: Swap-3 same-suit barrier + bloody up-to-3-winners + tenpai check
        let sc_rule = CompiledRule::compile(build_sichuan_bloody_mahjong_108_spec()).unwrap();
        let mut st = new_episode(&sc_rule, 2026);
        assert_eq!(st.pending_mode, PendingMode::SimultaneousBarrier);
        let mut acts = Vec::new();
        for s in 0..4u8 {
            legal_actions(&sc_rule, &st, &mut acts);
            assert_eq!(acts[0].kind, ActionKind::SelectSwapCards);
            assert_eq!(acts[0].total_cards, 3);
            assert_eq!(acts[0].actor, s);
            step(&sc_rule, &mut st, acts[0]);
        }
        assert_eq!(st.phase_idx, 1, "After all 4 seats pick 3 tiles, SwapCardsBarrier completes!");
        assert!(st.verify_conservation(&sc_rule.expected_type_counts));

        let mut scratch = Vec::with_capacity(128);
        let mut multi_winner_seen = false;
        for ep in 0..100u64 {
            let s0 = new_episode(&sc_rule, 60000 + ep);
            let mut rng = FastRng::from_seed(70000 + ep);
            let (_, fin) = rollout_to_end(&sc_rule, s0, &mut rng, &mut scratch);
            assert!(fin.is_terminal());
            assert!(fin.verify_conservation(&sc_rule.expected_type_counts));
            if fin.finish_count >= 2 {
                multi_winner_seen = true;
            }
        }
        assert!(multi_winner_seen, "Bloody Mahjong (max_winners=3) must allow >=2 seats to win in one game!");

        // 2. Verify `is_ready_hand` Tenpai solver on 136-tile Mahjong
        let mj_rule = CompiledRule::compile(build_mahjong_136_spec()).unwrap();
        let tid_of = |lbl: &str| mj_rule.spec.deck.iter().find(|c| c.label == lbl).unwrap().id;
        let mut tenpai_hand = [0u8; MAX_TYPES];
        for lbl in [
            "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "东", "东", "东", "中", "中",
        ] {
            tenpai_hand[tid_of(lbl) as usize] += 1;
        }
        assert!(is_ready_hand(&mj_rule, &tenpai_hand, 0), "78条 waiting on 6/9条 must be detected as Tenpai!");
        assert!(!matches_any_partition_win(&mj_rule, &tenpai_hand, None, 0));
    }

    #[test]
    fn test_mid_game_load_snapshot_and_random_indicator_laizi() {
        // 1. Mid-game `load_snapshot` hydration test (Seat 0 has Rocket + Pair of 2s, Seat 1 played Pair of Aces!)
        let rule = CompiledRule::compile(build_doudizhu_54_spec()).unwrap();
        let snap = MidGameSnapshot {
            observer_seat: 0,
            observer_hand: vec![(12, 2), (13, 1), (14, 1)], // Two '2's + Small Joker + Big Joker = 4 cards
            public_known_in_hands: vec![(1, vec![(11, 1)])], // We know Seat 1 holds one public 'A' from Taken bonus!
            seat_hand_totals: vec![4, 5, 6],
            table_played: vec![(11, 2), (0, 4)], // Two 'A's and four '3's on table
            open_melds: vec![],
            dead_pool_count: 0,
            money_balances: vec![1500, 400, 5000],
            global_mult: 4,
            seat_mult: vec![2, 1, 2],
            leader_seat: 0,
            team_id: vec![0, 1, 1],
            current_seat: 0,
            phase_idx: 2, // Directly in ClimbingLoop!
            last_play: Some(MemPlaySlot {
                occupied: true,
                owner_seat: 1,
                tier: 0,
                primary_key: 14, // Pair of Aces
                shape_sig: ((2u32) << 24) | (1 << 16) | (2 << 8),
                lead_suit: 0,
                card_count: 2,
                single_type_id: 11,
            }),
            counters: vec![],
            seed: 99,
        };

        let hydrated = load_snapshot(&rule, &snap).expect("load mid-game snapshot");
        assert!(hydrated.verify_conservation(&rule.expected_type_counts));
        let obs = observe_state(&rule, &hydrated, Some(0));
        assert_eq!(obs.seats[0].hand_count, 4);
        assert_eq!(obs.seats[1].hand_count, 5);
        // Seat 0 must see the 1 public 'A' inside Seat 1's hand, while the other 4 cards in Seat 1's hand are hidden!
        assert_eq!(
            obs.seats[1].hand_cards.iter().filter(|c| c.known).count(),
            1
        );

        let mut acts = Vec::new();
        legal_actions(&rule, &hydrated, &mut acts);
        // Seat 0 must be able to Pass, beat Pair of Aces with Pair of 2s (key=15), OR play DualJokerRocket (tier=2)!
        assert!(acts.iter().any(|a| a.kind == ActionKind::Pass));
        assert!(acts.iter().any(|a| a.declared_key == 15 && a.total_cards == 2));
        assert!(acts.iter().any(|a| a.declared_tier == 2 && a.total_cards == 2));

        // Resampling from mid-game snapshot must preserve all known cards and conservation!
        let mut rng = FastRng::from_seed(1234);
        let resampled = resample_hidden_for_observer(&rule, &hydrated, 0, &mut rng);
        assert!(resampled.verify_conservation(&rule.expected_type_counts));

        // 2. Random Indicator Flip (`FlipMatchBasePower { include_cyclic_next: true }` = 天地双癞子!)
        let mut laizi_spec = build_doudizhu_54_spec();
        laizi_spec.setup.indicator_wild = IndicatorWildSpec::FlipMatchBasePower {
            include_cyclic_next: true,
            min_power: 3,
            max_power: 15,
        };
        let laizi_rule = CompiledRule::compile(laizi_spec).unwrap();
        let lst = new_episode(&laizi_rule, 77);
        assert!(lst.indicator_type_id >= 0);
        assert!(
            lst.wild_mask.count_ones() >= 2,
            "Cyclic dual indicator (天地双癞子) must activate wildcard bits!"
        );
        let mut tmp = Vec::new();
        let mut h = [0u8; MAX_TYPES];
        h[0] = 1;
        generate_climbing_actions(&laizi_rule, 0, &h, 1, &lst.eff_power, lst.wild_mask, None, true, &mut tmp);
        assert!(!tmp.is_empty());
    }

    #[test]
    fn test_2p_handicap_and_heterogeneous_gpu_money_execution() {
        let sched = HeterogeneousVmScheduler::discover();
        for spec in [
            build_doudizhu_54_spec(),
            build_guandan_108_spec(7),
            build_mahjong_136_spec(),
            build_sichuan_bloody_mahjong_108_spec(),
            build_doudizhu_2p_46_spec(),
        ] {
            let rule = CompiledRule::compile(spec).unwrap();
            let rep = sched.benchmark_suite(&rule, 512);
            assert!(!rep.records.is_empty());
            assert!(rep.optimal_steps_per_sec > 1000.0);
        }
    }

    #[test]
    fn test_typescript_frontend_custom_game_and_constraint_guards() {
        use crate::ts_frontend::compile_rule_source;

        // 1. Author a brand-new game in TypeScript: 3-player 48-card PaoDeKuai (跑得快: 去3张2与1张A=48张 · 有大必出 · 5/10/K抓分 · 首持3先出)
        let pdk_ts = r#"
            import { defineRule, Deck, Money, Meld, Stage, Settle, type CardDef } from "./unicard";

            interface VariantParams {
              readonly seats: number;
              readonly dealEach: number;
            }
            const PARAMS: VariantParams = { seats: 3, dealEach: 16 };

            const baseDeck: CardDef[] = Deck.suitlessPoker({ copies: 4, jokers: false, points510K: true });
            const pdkDeck: CardDef[] = baseDeck.map((c) => {
              if (c.label === "2") return Deck.card({ label: "2", basePower: 15, count: 1 });
              if (c.label === "A") return Deck.card({ label: "A", basePower: 14, seqCoords: [12, -1], count: 3 });
              return c;
            });

            export default defineRule({
              title: "跑得快 (48张 · TS动态扩展变体 · 有大必出 · 5/10/K抓分)",
              seats: PARAMS.seats,
              deck: pdkDeck,
              team: "free_for_all",
              money: Money.coins({ init: 2000, ante: 20, bankruptcyProtection: true }),
              melds: [
                Meld.single(15),
                Meld.pair(14),
                Meld.triplet(14),
                Meld.fullHouse(14),
                Meld.straight(5, 12),
                Meld.consecutivePairs(2, 8),
                Meld.bomb(4, 4, { maxPower: 13, tierBase: 1 }),
              ],
              deal: {
                perSeat: PARAMS.dealEach,
                firstSeat: { holderOf: 0 }, // 拿到 '3'(id=0) 的玩家首出
              },
              stages: [
                Stage.climbing({
                  allowPass: false, // 有大必出
                  bombMultMinTier: 1,
                  captureTrickPoints: true,
                  settlement: Settle.pointDiff(10),
                }),
              ],
            });
        "#;

        let compiled =
            compile_rule_source(pdk_ts, "paodekuai_48.ts").expect("compile custom TS game");
        assert_eq!(compiled.total_cards, 48);
        let mut scratch = Vec::new();
        for ep in 0..30u64 {
            let s0 = new_episode(&compiled, 800 + ep);
            assert!(
                s0.zone_counts[zone_hand(s0.current_seat) as usize][0] > 0,
                "Holder of '3' must lead first!"
            );
            let mut rng = FastRng::from_seed(900 + ep);
            let (steps, fin) = rollout_to_end(&compiled, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&compiled.expected_type_counts));
        }

        // 2. Constraint Guard A: Unknown misspelled property must be rejected!
        let bad_key_ts = r#"
            import { defineRule, Deck, Stage, Settle } from "./unicard";
            export default defineRule({
              title: "Bad",
              seats: 3,
              typoField: 123,
              deck: Deck.suitlessPoker(),
              team: "free_for_all",
              deal: { perSeat: 17 },
              stages: [Stage.climbing({ settlement: Settle.asymmetricZeroSum(10) })],
            });
        "#;
        assert!(compile_rule_source(bad_key_ts, "bad_key.ts").is_err());

        // 3. Constraint Guard B: Out-of-bounds cardId reference in Meld.exact must be rejected!
        let bad_card_ref_ts = r#"
            import { defineRule, Deck, Meld, Stage, Settle } from "./unicard";
            export default defineRule({
              title: "BadRef",
              seats: 3,
              deck: Deck.suitlessPoker(),
              team: "free_for_all",
              melds: [Meld.exact("InvalidRocket", 2, [[99, 1]])],
              deal: { perSeat: 17 },
              stages: [Stage.climbing({ settlement: Settle.asymmetricZeroSum(10) })],
            });
        "#;
        assert!(compile_rule_source(bad_card_ref_ts, "bad_ref.ts").is_err());

        // 4. Constraint Guard C: Forbidden external module import must be blocked by sandbox!
        let bad_import_ts = r#"
            import fs from "node:fs";
            export default {};
        "#;
        let err = compile_rule_source(bad_import_ts, "bad_import.ts").unwrap_err();
        assert!(err.contains("Sandbox Error"));
    }
}
