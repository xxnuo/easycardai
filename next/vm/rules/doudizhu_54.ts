import {
  defineRule,
  Deck,
  Money,
  Meld,
  Stage,
  Trigger,
  Settle,
  type CardDef,
} from "./unicard";

const deck: readonly CardDef[] = Deck.suitlessPoker({
  copies: 4,
  jokers: 1,
  points510K: true,
});

export default defineRule({
  title: "斗地主 (54张 · TS强类型规则 · 欢乐豆训练场 · 破产/以小博大保护 · 条件加倍 · 春天)",
  seats: 3,
  maxStepsGuard: 300,
  deck,
  team: "auction_1v_rest",
  money: Money.coins({
    init: 3000,
    ante: 50,
    anteToPot: false,
    bankruptcyProtection: true,
    antiArbitrage: true,
    maxPayout: 8000,
    multCap: 64,
  }),
  melds: Meld.standardDouDiZhu([13, 14]),
  deal: {
    perSeat: 17,
    bonus: 3,
  },
  stages: [
    Stage.auction({
      maxBid: 3,
      grabMult: 2,
      revealBonus: true,
      redealMax: 2,
      showHandMult: 2,
    }),
    Stage.multiplier([
      { mult: 1 },
      { mult: 2 },
      { mult: 4, minMoney: 2000 }, // 携带满 2000 豆才开放超级加倍
    ]),
    Stage.climbing({
      allowPass: true,
      bombMultMinTier: 1,
      triggers: [Trigger.spring(2), Trigger.antiSpring(2)],
      settlement: Settle.asymmetricZeroSum(50),
    }),
  ],
});
