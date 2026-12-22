import {
  defineRule,
  Deck,
  Money,
  Meld,
  Stage,
  Trigger,
  Settle,
  type PokerRank,
} from "./unicard";

const HANDICAP_REG: number = 1;
const RANKS_NO_3_4: readonly PokerRank[] = ["5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];

// 自动重排 ID：5..2 为 0..10，小王=11，大王=12，共 46 张
const deck = Deck.suitlessPoker({
  ranks: RANKS_NO_3_4,
  copies: 4,
  jokers: 1,
});

export default defineRule({
  title: "二人斗地主 (46张去3/4 · TS强类型规则 · 9张盲废牌堆 · 抢庄最多让4张 · 欢乐豆保护)",
  seats: 2,
  maxStepsGuard: 300,
  deck,
  team: "auction_1v_rest",
  money: Money.coins({
    init: 3000,
    ante: 50,
    bankruptcyProtection: true,
    antiArbitrage: true,
    maxPayout: 8000,
    multCap: 64,
  }),
  melds: Meld.standardDouDiZhu([11, 12]),
  deal: {
    perSeat: 17,
    bonus: 3,
    deadPool: 9, // 9 张桌下盲废牌堆（双方均不可见）
    counters: [[HANDICAP_REG, 0]],
  },
  stages: [
    Stage.auction({
      maxBid: 5,
      grabMult: 2,
      grabHandicapReg: [HANDICAP_REG, 4], // 每抢一次庄递增 1 张让牌线（上限 4 张）
      revealBonus: true,
      redealMax: 1,
      showHandMult: 2,
    }),
    Stage.climbing({
      allowPass: true,
      bombMultMinTier: 1,
      triggers: [Trigger.spring(2), Trigger.antiSpring(2)],
      termination: { handicapReg: HANDICAP_REG },
      settlement: Settle.asymmetricZeroSum(50),
    }),
  ],
});
