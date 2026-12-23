import {
  Block,
  Card,
  defineProgram,
  Money,
  Zone,
  type CardBehaviorKind,
  type CardBehaviorRule,
  type CardDef,
} from "../stdlib";

const SUITS = ["♠", "♥", "♣", "♦"] as const;
const RANKS = ["", "A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"] as const;

const K_SHA: CardBehaviorKind = { LimitedStrike: { rate_limit: 1, blocked_by_defense2_groups_mask: 0b0101, prompt_tag: 1, delta_reg0: -1 } };
const K_SHAN: CardBehaviorKind = { ResponseOnly: { response_tag: 1 } };
const K_TAO: CardBehaviorKind = { RestoreReg0: { delta_reg0: 1, rescue_tag: 2 } };
const K_WX: CardBehaviorKind = { ResponseOnly: { response_tag: 3 } };
const K_WZ: CardBehaviorKind = { DrawCards: { count: 2, counter_tag: 3 } };
const K_CHAI: CardBehaviorKind = { ExtractFromTarget: { max_distance: 99, take_to_actor: false, counter_tag: 3 } };
const K_SHUN: CardBehaviorKind = { ExtractFromTarget: { max_distance: 1, take_to_actor: true, counter_tag: 3 } };
const K_JUEDOU: CardBehaviorKind = { AlternatingContest: { prompt_tag: 10, delta_reg0: -1, counter_tag: 3 } };
const K_NANMAN: CardBehaviorKind = { BroadcastPromptOthers: { prompt_tag: 10, delta_reg0: -1, counter_tag: 3 } };
const K_WANJIAN: CardBehaviorKind = { BroadcastPromptOthers: { prompt_tag: 1, delta_reg0: -1, counter_tag: 3 } };
const K_TAOYUAN: CardBehaviorKind = { BroadcastRestoreAll: { delta_reg0: 1, counter_tag: 3 } };
const K_WUGU: CardBehaviorKind = { RevealAndDraftAll: { counter_tag: 3 } };
const K_JIEDAO: CardBehaviorKind = { DelegateSlot0Strike: { prompt_tag: 10, delta_reg0: -1, counter_tag: 3 } };
const K_LE: CardBehaviorKind = { AttachDelayedFlip: { slot_id: 4, self_target: false, max_distance: 99, trigger_groups_mask: 0b1101, trigger_min_rank: 1, trigger_max_rank: 15, skip_play_phase: true, trigger_delta_reg0: 0, rotate_on_no_trigger: false, counter_tag: 3 } };
const K_SHANDIAN: CardBehaviorKind = { AttachDelayedFlip: { slot_id: 5, self_target: true, max_distance: 0, trigger_groups_mask: 0b0001, trigger_min_rank: 2, trigger_max_rank: 9, skip_play_phase: false, trigger_delta_reg0: -3, rotate_on_no_trigger: true, counter_tag: 3 } };
const wpn = (range: number, unlim = false): CardBehaviorKind => ({ InstallPersistentSlot: { slot_id: 0, reg_idx: 2, reg_val: range, unlimited_rate: unlim } });
const arm = (mode: number): CardBehaviorKind => ({ InstallPersistentSlot: { slot_id: 1, reg_idx: 3, reg_val: mode, unlimited_rate: false } });
const M_OUT: CardBehaviorKind = { InstallPersistentSlot: { slot_id: 2, reg_idx: 4, reg_val: -1, unlimited_rate: false } };
const M_IN: CardBehaviorKind = { InstallPersistentSlot: { slot_id: 3, reg_idx: 5, reg_val: 1, unlimited_rate: false } };

type Row = readonly [number, number, number, string, CardBehaviorKind];
const TABLE: readonly Row[] = [
  // ♠ (26张)
  [0, 1, 1, "决斗", K_JUEDOU], [0, 1, 1, "闪电", K_SHANDIAN],
  [0, 2, 1, "八卦阵", arm(1)], [0, 2, 1, "雌雄双股剑", wpn(2)],
  [0, 3, 1, "过河拆桥", K_CHAI], [0, 3, 1, "顺手牵羊", K_SHUN],
  [0, 4, 1, "过河拆桥", K_CHAI], [0, 4, 1, "顺手牵羊", K_SHUN],
  [0, 5, 1, "青龙偃月刀", wpn(3)], [0, 5, 1, "绝影+1", M_IN],
  [0, 6, 1, "乐不思蜀", K_LE], [0, 6, 1, "青釭剑", wpn(2)],
  [0, 7, 1, "杀", K_SHA], [0, 7, 1, "南蛮入侵", K_NANMAN],
  [0, 8, 2, "杀", K_SHA], [0, 9, 2, "杀", K_SHA], [0, 10, 2, "杀", K_SHA],
  [0, 11, 1, "顺手牵羊", K_SHUN], [0, 11, 1, "无懈可击", K_WX],
  [0, 12, 1, "过河拆桥", K_CHAI], [0, 12, 1, "丈八蛇矛", wpn(3)],
  [0, 13, 1, "南蛮入侵", K_NANMAN], [0, 13, 1, "大宛-1", M_OUT],
  // ♥ (26张)
  [1, 1, 1, "桃园结义", K_TAOYUAN], [1, 1, 1, "万箭齐发", K_WANJIAN],
  [1, 2, 2, "闪", K_SHAN],
  [1, 3, 1, "桃", K_TAO], [1, 3, 1, "五谷丰登", K_WUGU],
  [1, 4, 1, "桃", K_TAO], [1, 4, 1, "五谷丰登", K_WUGU],
  [1, 5, 1, "麒麟弓", wpn(5)], [1, 5, 1, "赤兔-1", M_OUT],
  [1, 6, 1, "桃", K_TAO], [1, 6, 1, "乐不思蜀", K_LE],
  [1, 7, 1, "桃", K_TAO], [1, 7, 1, "无中生有", K_WZ],
  [1, 8, 1, "桃", K_TAO], [1, 8, 1, "无中生有", K_WZ],
  [1, 9, 1, "桃", K_TAO], [1, 9, 1, "无中生有", K_WZ],
  [1, 10, 2, "杀", K_SHA],
  [1, 11, 1, "杀", K_SHA], [1, 11, 1, "无中生有", K_WZ],
  [1, 12, 1, "桃", K_TAO], [1, 12, 1, "过河拆桥", K_CHAI],
  [1, 13, 1, "闪", K_SHAN], [1, 13, 1, "爪黄飞电+1", M_IN],
  // ♣ (26张)
  [2, 1, 1, "决斗", K_JUEDOU], [2, 1, 1, "诸葛连弩", wpn(1, true)],
  [2, 2, 1, "杀", K_SHA], [2, 2, 1, "八卦阵", arm(1)],
  [2, 3, 1, "杀", K_SHA], [2, 3, 1, "过河拆桥", K_CHAI],
  [2, 4, 1, "杀", K_SHA], [2, 4, 1, "过河拆桥", K_CHAI],
  [2, 5, 1, "杀", K_SHA], [2, 5, 1, "的卢+1", M_IN],
  [2, 6, 1, "杀", K_SHA], [2, 6, 1, "乐不思蜀", K_LE],
  [2, 7, 1, "杀", K_SHA], [2, 7, 1, "南蛮入侵", K_NANMAN],
  [2, 8, 2, "杀", K_SHA], [2, 9, 2, "杀", K_SHA], [2, 10, 2, "杀", K_SHA], [2, 11, 2, "杀", K_SHA],
  [2, 12, 1, "借刀杀人", K_JIEDAO], [2, 12, 1, "无懈可击", K_WX],
  [2, 13, 1, "借刀杀人", K_JIEDAO], [2, 13, 1, "无懈可击", K_WX],
  // ♦ (26张)
  [3, 1, 1, "决斗", K_JUEDOU], [3, 1, 1, "诸葛连弩", wpn(1, true)],
  [3, 2, 2, "闪", K_SHAN],
  [3, 3, 1, "闪", K_SHAN], [3, 3, 1, "顺手牵羊", K_SHUN],
  [3, 4, 1, "闪", K_SHAN], [3, 4, 1, "顺手牵羊", K_SHUN],
  [3, 5, 1, "闪", K_SHAN], [3, 5, 1, "贯石斧", wpn(3)],
  [3, 6, 2, "闪", K_SHAN], [3, 7, 2, "闪", K_SHAN], [3, 8, 2, "闪", K_SHAN],
  [3, 9, 1, "闪", K_SHAN], [3, 9, 1, "杀", K_SHA],
  [3, 10, 1, "闪", K_SHAN], [3, 10, 1, "杀", K_SHA],
  [3, 11, 2, "闪", K_SHAN],
  [3, 12, 1, "桃", K_TAO], [3, 12, 1, "方天画戟", wpn(4)],
  [3, 13, 1, "杀", K_SHA], [3, 13, 1, "紫骍-1", M_OUT],
  // 4张王牌 EX 补齐两副108张扑克
  [0, 14, 1, "寒冰剑(EX小王)", wpn(2)],
  [2, 14, 1, "仁王盾(EX小王)", arm(2)],
  [1, 15, 1, "闪电(EX大王)", K_SHANDIAN],
  [3, 15, 1, "无懈可击(EX大王)", K_WX],
];

const rawCards: CardDef[] = [];
const rules: CardBehaviorRule[] = [];
TABLE.forEach(([suit, rnk, cnt, name, behavior], idx) => {
  const prefix = rnk <= 13 ? `${SUITS[suit]}${RANKS[rnk]}` : SUITS[suit];
  rawCards.push(Card.def({ label: `${prefix}·${name}`, group: suit, rank: rnk, coords: [rnk, -1], count: cnt }));
  rules.push({ card_id: idx, behavior });
});

export default defineProgram({
  title: "无武将双副扑克版《三国杀》(108张原版花色点数映射 · 5人主忠反内 · 主5血/其余4血 · 四装备槽/延时判定/多级响应栈)",
  seats: 5,
  maxStepsGuard: 2400,
  cards: Card.reindex(rawCards),
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({ initial: 0, ante: 0, allowNegative: true, multCap: 64 }),
  setup: Zone.setup({ perSeat: 4, initialActor: "Random" }),
  blocks: [
    Block.secretPartitionAssign("assign_identities", {
      mode: {
        ShuffledRoles: {
          pivot_public: true,
          // 0=主忠阵营(主1+忠1), 1=反贼阵营(2人), 2=内奸阵营(1人)
          role_groups: [0, 0, 1, 1, 2],
          pivot_init_seat_regs: [[0, 5], [1, 5], [2, 1]],
          other_init_seat_regs: [[0, 4], [1, 4], [2, 1]],
        },
      },
      nextBlock: "sgs_main_loop",
    }),
    Block.targetedRuleLoop("sgs_main_loop", {
      turnDrawCount: 2,
      dyingRescueTag: 2,
      bountyDrawOnGroup1Elim: 3,
      wipePivotOnGroup0Elim: true,
      unitStake: 30,
      rules,
    }),
  ],
});
