//! Pure declarative `RuleSpec` builders operating solely on the 4 First-Class Objects
//! (`Zone`, `Money`, `Pattern`, `Turn`) with ZERO game-specific engine branches.

use crate::ir::*;
use crate::money::MoneyRuleSpec;

pub fn all_builtin_rule_specs() -> Vec<(&'static str, RuleSpec)> {
    vec![
        ("doudizhu_54", build_doudizhu_54_spec()),
        ("guandan_108", build_guandan_108_spec(7)),
        ("mahjong_136", build_mahjong_136_spec()),
        ("mahjong_sichuan_108", build_sichuan_bloody_mahjong_108_spec()),
        ("doudizhu_2p_46", build_doudizhu_2p_46_spec()),
    ]
}

/// 1. 欢乐豆训练场完整版三人斗地主（54张）
pub fn build_doudizhu_54_spec() -> RuleSpec {
    let rank_names = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];
    let mut deck = Vec::with_capacity(15);
    for (idx, name) in rank_names.iter().enumerate() {
        let p = (idx as i16) + 3;
        let seq = if p <= 14 { [p as i8 - 2, -1] } else { [-1, -1] };
        let pts = match *name {
            "5" => 5,
            "10" | "K" => 10,
            _ => 0,
        };
        deck.push(CardTypeSpec {
            id: idx as u8,
            label: (*name).to_string(),
            suit: 0,
            base_power: p,
            seq_coords: seq,
            points: pts,
            count: 4,
            back_tag: 0,
        });
    }
    deck.push(CardTypeSpec {
        id: 13,
        label: "小王".to_string(),
        suit: -1,
        base_power: 16,
        seq_coords: [-1, -1],
        points: 0,
        count: 1,
        back_tag: 0,
    });
    deck.push(CardTypeSpec {
        id: 14,
        label: "大王".to_string(),
        suit: -1,
        base_power: 17,
        seq_coords: [-1, -1],
        points: 0,
        count: 1,
        back_tag: 0,
    });

    let run_meld = |id, name: &str, bucket, len_min, len_max, cnt, step, seq, max_p, wild, wing| {
        SubsetMeldSpec {
            id,
            name: name.into(),
            macro_bucket: bucket,
            tier: 0,
            kind: SubsetMeldKind::Run {
                len_min,
                len_max,
                count_per_step: cnt,
                step_delta: step,
                use_seq_coords: seq,
                max_power_allowed: max_p,
                same_suit: false,
                allow_wild: wild,
                pure_no_wild_only: false,
                wing,
            },
        }
    };

    let subset_melds = vec![
        run_meld(1, "Single", 1, 1, 1, 1, 0, false, 17, false, WingSpec::None),
        run_meld(2, "Pair", 2, 1, 1, 2, 0, false, 15, true, WingSpec::None),
        run_meld(3, "Triplet", 3, 1, 1, 3, 0, false, 15, true, WingSpec::None),
        run_meld(4, "Triplet+Single", 4, 1, 1, 3, 0, false, 15, true, WingSpec::SinglePerGroup),
        run_meld(5, "Triplet+Pair", 5, 1, 1, 3, 0, false, 15, true, WingSpec::PairPerGroup),
        run_meld(6, "Straight", 6, 5, 12, 1, 1, true, 12, true, WingSpec::None),
        run_meld(7, "ConsecutivePairs", 7, 3, 10, 2, 1, true, 12, true, WingSpec::None),
        run_meld(8, "Airplane", 8, 2, 6, 3, 1, true, 12, true, WingSpec::None),
        run_meld(9, "Airplane+Singles", 9, 2, 5, 3, 1, true, 12, true, WingSpec::SinglePerGroup),
        run_meld(10, "Airplane+Pairs", 10, 2, 4, 3, 1, true, 12, true, WingSpec::PairPerGroup),
        run_meld(11, "Four+2Singles", 11, 1, 1, 4, 0, false, 15, false, WingSpec::TwoSinglesForOneGroup),
        run_meld(12, "Four+2Pairs", 12, 1, 1, 4, 0, false, 15, false, WingSpec::TwoPairsForOneGroup),
        SubsetMeldSpec {
            id: 13,
            name: "FourBomb".into(),
            macro_bucket: 20,
            tier: 1,
            kind: SubsetMeldKind::ScaledMultiplicityBomb {
                min_count: 4,
                max_count: 4,
                max_power_allowed: 15,
                tier_base: 1,
                tier_step: 1,
                allow_wild: true,
                wild_tier_penalty: 0,
            },
        },
        SubsetMeldSpec {
            id: 14,
            name: "DualJokerRocket".into(),
            macro_bucket: 21,
            tier: 2,
            kind: SubsetMeldKind::ExactTypeCounts {
                required: vec![(13, 1), (14, 1)],
            },
        },
    ];

    RuleSpec {
        title: "斗地主 (54张 · 欢乐豆训练场 · 破产/以小博大保护 · 条件加倍 · 春天)".into(),
        num_seats: 3,
        max_steps_guard: 300,
        deck,
        team_mode: TeamModeSpec::DynamicAuction1vRest,
        money: MoneyRuleSpec {
            initial_balance: 3000,
            ante: 50,
            ante_to_pot: false,
            allow_negative: false,
            cap_win_by_own_money: true,
            max_payout: Some(8000),
            mult_cap: 64,
        },
        initial_stack: None,
        stack_cap: None,
        wild_rule: WildRuleSpec::None,
        rank_boost: RankBoostSpec::None,
        subset_melds,
        partition_wins: vec![],
        setup: SetupPhaseSpec {
            shuffle_cluster_kappa: 0,
            deal_per_seat: 17,
            bonus_zone_cards: 3,
            dead_pool_cards: 0,
            dead_wall_reserve: 0,
            init_counters: vec![],
            indicator_wild: IndicatorWildSpec::None,
            first_seat_policy: FirstSeatPolicy::Random,
            previous_finish_order: vec![],
        },
        phases: vec![
            PhaseSpec::Auction1vRest {
                max_bid: 3,
                grab_multiplier: 2,
                grab_handicap_reg: None,
                reveal_bonus_public: true,
                redeal_on_all_pass_max: 2,
                allow_show_hand_mult: Some(2),
            },
            PhaseSpec::SimultaneousMultiplier {
                multipliers: vec![],
                options: vec![
                    MultiplierOptionSpec { multiplier: 1, min_money: 0, expose_hand: false },
                    MultiplierOptionSpec { multiplier: 2, min_money: 0, expose_hand: false },
                    MultiplierOptionSpec { multiplier: 4, min_money: 2000, expose_hand: false },
                ],
            },
            PhaseSpec::ClimbingLoop {
                allow_pass: true,
                bomb_mult_min_tier: Some(1),
                mult_cap: 64,
                capture_trick_points: false,
                mult_triggers: vec![
                    MoneyMultTriggerSpec::LeaderWinAndOpponentsZeroPlays { factor: 2 },
                    MoneyMultTriggerSpec::NonLeaderWinAndLeaderAtMostOnePlay { factor: 2 },
                ],
                termination: ClimbingTerminationSpec::FirstSeatReachesThreshold {
                    non_leader_handicap_reg: None,
                },
                settlement: ClimbingSettlementSpec::AsymmetricMultiplierZeroSum {
                    base_score: 50,
                },
            },
        ],
    }
}

/// 2. 掼蛋（108张 · 2v2对家 · 进还贡/双大王抗贡 · 动态级牌提权 + 红桃逢人配 · 同花顺压五炸）
pub fn build_guandan_108_spec(level_base_power: i32) -> RuleSpec {
    let suit_syms = ["♠", "♥", "♣", "♦"];
    let ranks: [(&str, i16, [i8; 2]); 13] = [
        ("2", 2, [2, -1]),
        ("3", 3, [3, -1]),
        ("4", 4, [4, -1]),
        ("5", 5, [5, -1]),
        ("6", 6, [6, -1]),
        ("7", 7, [7, -1]),
        ("8", 8, [8, -1]),
        ("9", 9, [9, -1]),
        ("10", 10, [10, -1]),
        ("J", 11, [11, -1]),
        ("Q", 12, [12, -1]),
        ("K", 13, [13, -1]),
        ("A", 14, [1, 14]),
    ];

    let mut deck = Vec::with_capacity(54);
    let mut tid = 0u8;
    for (s_idx, s_sym) in suit_syms.iter().enumerate() {
        for &(r_name, base_p, seq_c) in &ranks {
            deck.push(CardTypeSpec {
                id: tid,
                label: format!("{}{}", s_sym, r_name),
                suit: s_idx as i16,
                base_power: base_p,
                seq_coords: seq_c,
                points: 0,
                count: 2,
                back_tag: 0,
            });
            tid += 1;
        }
    }
    deck.push(CardTypeSpec {
        id: 52,
        label: "小王".into(),
        suit: -1,
        base_power: 16,
        seq_coords: [-1, -1],
        points: 0,
        count: 2,
        back_tag: 0,
    });
    deck.push(CardTypeSpec {
        id: 53,
        label: "大王".into(),
        suit: -1,
        base_power: 17,
        seq_coords: [-1, -1],
        points: 0,
        count: 2,
        back_tag: 0,
    });

    let run_meld = |id, name: &str, bucket, tier, len, cnt, step, seq, max_p, same_suit, wild, wing| {
        SubsetMeldSpec {
            id,
            name: name.into(),
            macro_bucket: bucket,
            tier,
            kind: SubsetMeldKind::Run {
                len_min: len,
                len_max: len,
                count_per_step: cnt,
                step_delta: step,
                use_seq_coords: seq,
                max_power_allowed: max_p,
                same_suit,
                allow_wild: wild,
                pure_no_wild_only: false,
                wing,
            },
        }
    };

    let subset_melds = vec![
        run_meld(1, "Single", 1, 0, 1, 1, 0, false, 17, false, false, WingSpec::None),
        run_meld(2, "Pair", 2, 0, 1, 2, 0, false, 17, false, true, WingSpec::None),
        run_meld(3, "Triplet", 3, 0, 1, 3, 0, false, 15, false, true, WingSpec::None),
        run_meld(4, "FullHouse(3+2)", 5, 0, 1, 3, 0, false, 15, false, true, WingSpec::PairPerGroup),
        run_meld(5, "5-Straight", 6, 0, 5, 1, 1, true, 14, false, true, WingSpec::None),
        run_meld(6, "Tube(3-Pairs)", 7, 0, 3, 2, 1, true, 14, false, true, WingSpec::None),
        run_meld(7, "Plate(2-Triplets)", 8, 0, 2, 3, 1, true, 14, false, true, WingSpec::None),
        SubsetMeldSpec {
            id: 8,
            name: "Bomb(4..5)".into(),
            macro_bucket: 20,
            tier: 1,
            kind: SubsetMeldKind::ScaledMultiplicityBomb {
                min_count: 4,
                max_count: 5,
                max_power_allowed: 15,
                tier_base: 1,
                tier_step: 1,
                allow_wild: true,
                wild_tier_penalty: 0,
            },
        },
        run_meld(9, "StraightFlush", 22, 3, 5, 1, 1, true, 14, true, true, WingSpec::None),
        SubsetMeldSpec {
            id: 10,
            name: "HeavyBomb(6..10)".into(),
            macro_bucket: 23,
            tier: 4,
            kind: SubsetMeldKind::ScaledMultiplicityBomb {
                min_count: 6,
                max_count: 10,
                max_power_allowed: 15,
                tier_base: 4,
                tier_step: 1,
                allow_wild: true,
                wild_tier_penalty: 0,
            },
        },
        SubsetMeldSpec {
            id: 11,
            name: "FourJokers(天王炸)".into(),
            macro_bucket: 25,
            tier: 9,
            kind: SubsetMeldKind::ExactTypeCounts {
                required: vec![(52, 2), (53, 2)],
            },
        },
    ];

    RuleSpec {
        title: format!(
            "掼蛋 (108张 · 2v2对家 · 打{} · ♥{}逢人配 · 进还贡/抗贡 · 同花顺压五炸)",
            level_base_power, level_base_power
        ),
        num_seats: 4,
        max_steps_guard: 400,
        deck,
        team_mode: TeamModeSpec::FixedAlternating2Teams,
        money: MoneyRuleSpec {
            initial_balance: 0,
            ante: 0,
            ante_to_pot: false,
            allow_negative: true,
            cap_win_by_own_money: false,
            max_payout: None,
            mult_cap: 1,
        },
        initial_stack: None,
        stack_cap: None,
        wild_rule: WildRuleSpec::SuitAndPowerReg { suit: 1, rank_reg: 0 },
        rank_boost: RankBoostSpec::MatchBasePowerReg { rank_reg: 0, boosted_power: 15 },
        subset_melds,
        partition_wins: vec![],
        setup: SetupPhaseSpec {
            shuffle_cluster_kappa: 0,
            deal_per_seat: 27,
            bonus_zone_cards: 0,
            dead_pool_cards: 0,
            dead_wall_reserve: 0,
            init_counters: vec![(0, level_base_power)],
            indicator_wild: IndicatorWildSpec::None,
            first_seat_policy: FirstSeatPolicy::Random,
            previous_finish_order: vec![],
        },
        phases: vec![
            PhaseSpec::TributeExchange {
                resist_card_count: Some((53, 2)),
                return_max_base_power: 10,
            },
            PhaseSpec::ClimbingLoop {
                allow_pass: true,
                bomb_mult_min_tier: None,
                mult_cap: 1,
                capture_trick_points: false,
                mult_triggers: vec![],
                termination: ClimbingTerminationSpec::TeamCompleteFinish,
                settlement: ClimbingSettlementSpec::PartnershipFinishOrder {
                    double_down_points: 3,
                    single_down_points: 2,
                    split_down_points: 1,
                },
            },
        ],
    }
}

/// 3. 标准 136 张四人麻将（含底池场棒、14张死墙、吃碰杠胡优先级中断、杠牌当场划钱、流局查叫）
pub fn build_mahjong_136_spec() -> RuleSpec {
    let mut deck = Vec::with_capacity(34);
    let mut tid = 0u8;
    for (s_idx, s_name) in ["万", "筒", "条"].iter().enumerate() {
        for num in 1..=9 {
            deck.push(CardTypeSpec {
                id: tid,
                label: format!("{}{}", num, s_name),
                suit: s_idx as i16,
                base_power: (s_idx as i16) * 10 + (num as i16),
                seq_coords: [num as i8, -1],
                points: 0,
                count: 4,
                back_tag: 0,
            });
            tid += 1;
        }
    }
    for (h_idx, h_name) in ["东", "南", "西", "北", "中", "发", "白"].iter().enumerate() {
        deck.push(CardTypeSpec {
            id: tid,
            label: (*h_name).to_string(),
            suit: 3,
            base_power: 40 + (h_idx as i16),
            seq_coords: [-1, -1],
            points: 0,
            count: 4,
            back_tag: 0,
        });
        tid += 1;
    }

    RuleSpec {
        title: "麻将 (136张 · 场棒底池 · 14张死墙 · 吃碰杠胡抢牌 · 即时杠钱/流局查叫)".into(),
        num_seats: 4,
        max_steps_guard: 500,
        deck,
        team_mode: TeamModeSpec::FreeForAll,
        money: MoneyRuleSpec {
            initial_balance: 25000,
            ante: 100,
            ante_to_pot: true,
            allow_negative: false,
            cap_win_by_own_money: false,
            max_payout: Some(25000),
            mult_cap: 16,
        },
        initial_stack: None,
        stack_cap: None,
        wild_rule: WildRuleSpec::None,
        rank_boost: RankBoostSpec::None,
        subset_melds: vec![],
        partition_wins: vec![
            PartitionWinSpec::StandardMeldsAndPair {
                name: "4面子+1雀头".into(),
                sequence_suits_mask: 0b0111,
                allow_triplets: true,
            },
            PartitionWinSpec::ExactPairs {
                name: "七小对".into(),
                total_pairs: 7,
                allow_four_as_two_pairs: true,
            },
            PartitionWinSpec::UniqueSetPlusOneDup {
                name: "十三幺/国士无双".into(),
                required_types: vec![0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33],
            },
        ],
        setup: SetupPhaseSpec {
            shuffle_cluster_kappa: 0,
            deal_per_seat: 13,
            bonus_zone_cards: 0,
            dead_pool_cards: 0,
            dead_wall_reserve: 14,
            init_counters: vec![],
            indicator_wild: IndicatorWildSpec::None,
            first_seat_policy: FirstSeatPolicy::Random,
            previous_finish_order: vec![],
        },
        phases: vec![PhaseSpec::DrawDiscardClaimLoop {
            sequence_suits_mask: 0b0111,
            allow_chi_next_only: true,
            allow_peng: true,
            allow_gang: true,
            self_draw_points: 2000,
            discard_win_points: 6000,
            gang_instant_points: 500,
            max_winners: 1,
            wall_exhaust_tenpai_penalty: 1000,
        }],
    }
}

/// 4. 川麻血战到底换三张（108张去字牌 · 同步盲选同花色换三张 · 刮风下雨 · 最多3家连续胡牌 · 流局查叫）
pub fn build_sichuan_bloody_mahjong_108_spec() -> RuleSpec {
    let mut deck = Vec::with_capacity(27);
    let mut tid = 0u8;
    for (s_idx, s_name) in ["万", "筒", "条"].iter().enumerate() {
        for num in 1..=9 {
            deck.push(CardTypeSpec {
                id: tid,
                label: format!("{}{}", num, s_name),
                suit: s_idx as i16,
                base_power: (s_idx as i16) * 10 + (num as i16),
                seq_coords: [num as i8, -1],
                points: 0,
                count: 4,
                back_tag: 0,
            });
            tid += 1;
        }
    }

    RuleSpec {
        title: "四川血战麻将 (108张 · 同花色换三张 · 刮风下雨 · 血战3家胡 · 流局查叫)".into(),
        num_seats: 4,
        max_steps_guard: 500,
        deck,
        team_mode: TeamModeSpec::FreeForAll,
        money: MoneyRuleSpec {
            initial_balance: 5000,
            ante: 50,
            ante_to_pot: false,
            allow_negative: false,
            cap_win_by_own_money: true,
            max_payout: Some(4000),
            mult_cap: 16,
        },
        initial_stack: None,
        stack_cap: None,
        wild_rule: WildRuleSpec::None,
        rank_boost: RankBoostSpec::None,
        subset_melds: vec![],
        partition_wins: vec![
            PartitionWinSpec::StandardMeldsAndPair {
                name: "4面子+1雀头".into(),
                sequence_suits_mask: 0b0111,
                allow_triplets: true,
            },
            PartitionWinSpec::ExactPairs {
                name: "七小对".into(),
                total_pairs: 7,
                allow_four_as_two_pairs: true,
            },
        ],
        setup: SetupPhaseSpec {
            shuffle_cluster_kappa: 0,
            deal_per_seat: 13,
            bonus_zone_cards: 0,
            dead_pool_cards: 0,
            dead_wall_reserve: 0,
            init_counters: vec![],
            indicator_wild: IndicatorWildSpec::None,
            first_seat_policy: FirstSeatPolicy::Random,
            previous_finish_order: vec![],
        },
        phases: vec![
            PhaseSpec::SwapCardsBarrier {
                card_count: 3,
                same_suit_only: true,
                pass_offset: 1,
            },
            PhaseSpec::DrawDiscardClaimLoop {
                sequence_suits_mask: 0b0111,
                allow_chi_next_only: true,
                allow_peng: true,
                allow_gang: true,
                self_draw_points: 400,
                discard_win_points: 800,
                gang_instant_points: 200,
                max_winners: 3,
                wall_exhaust_tenpai_penalty: 400,
            },
        ],
    }
}

/// 5. 二人让牌斗地主（46张去3/4 · 9张桌下盲废牌堆 · 抢庄递增让牌线 <= 4 · 欢乐豆破产保护）
pub fn build_doudizhu_2p_46_spec() -> RuleSpec {
    let mut spec = build_doudizhu_54_spec();
    spec.title = "二人斗地主 (46张去3/4 · 9张盲废牌堆 · 抢庄最多让4张 · 欢乐豆保护)".into();
    spec.num_seats = 2;
    let rank_names = ["5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];
    let mut deck = Vec::with_capacity(13);
    for (idx, name) in rank_names.iter().enumerate() {
        let p = (idx as i16) + 5;
        let seq = if p <= 14 { [p as i8 - 2, -1] } else { [-1, -1] };
        deck.push(CardTypeSpec {
            id: idx as u8,
            label: (*name).to_string(),
            suit: 0,
            base_power: p,
            seq_coords: seq,
            points: 0,
            count: 4,
            back_tag: 0,
        });
    }
    deck.push(CardTypeSpec {
        id: 11,
        label: "小王".into(),
        suit: -1,
        base_power: 16,
        seq_coords: [-1, -1],
        points: 0,
        count: 1,
        back_tag: 0,
    });
    deck.push(CardTypeSpec {
        id: 12,
        label: "大王".into(),
        suit: -1,
        base_power: 17,
        seq_coords: [-1, -1],
        points: 0,
        count: 1,
        back_tag: 0,
    });
    spec.deck = deck;
    if let Some(last) = spec.subset_melds.last_mut() {
        last.kind = SubsetMeldKind::ExactTypeCounts {
            required: vec![(11, 1), (12, 1)],
        };
    }
    spec.setup = SetupPhaseSpec {
        shuffle_cluster_kappa: 0,
        deal_per_seat: 17,
        bonus_zone_cards: 3,
        dead_pool_cards: 9,
        dead_wall_reserve: 0,
        init_counters: vec![(1, 0)],
        indicator_wild: IndicatorWildSpec::None,
        first_seat_policy: FirstSeatPolicy::Random,
        previous_finish_order: vec![],
    };
    spec.phases = vec![
        PhaseSpec::Auction1vRest {
            max_bid: 5,
            grab_multiplier: 2,
            grab_handicap_reg: Some((1, 4)),
            reveal_bonus_public: true,
            redeal_on_all_pass_max: 1,
            allow_show_hand_mult: Some(2),
        },
        PhaseSpec::ClimbingLoop {
            allow_pass: true,
            bomb_mult_min_tier: Some(1),
            mult_cap: 64,
            capture_trick_points: false,
            mult_triggers: vec![
                MoneyMultTriggerSpec::LeaderWinAndOpponentsZeroPlays { factor: 2 },
                MoneyMultTriggerSpec::NonLeaderWinAndLeaderAtMostOnePlay { factor: 2 },
            ],
            termination: ClimbingTerminationSpec::FirstSeatReachesThreshold {
                non_leader_handicap_reg: Some(1),
            },
            settlement: ClimbingSettlementSpec::AsymmetricMultiplierZeroSum {
                base_score: 50,
            },
        },
    ];
    spec
}
