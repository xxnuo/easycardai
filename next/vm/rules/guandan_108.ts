import {
  defineRule,
  Deck,
  Money,
  Wild,
  Boost,
  Meld,
  Stage,
  Settle,
  type CardDef,
} from "./unicard";

const CURRENT_LEVEL: number = 7;
const LEVEL_REG: number = 0;
const HEART_SUIT: number = 1; // suits: 0=♠, 1=♥, 2=♣, 3=♦

const deck: readonly CardDef[] = Deck.suitedPoker({
  decks: 2,
  dualAce: true,
  jokers: true,
});

export default defineRule({
  title: `掼蛋 (108张 · TS强类型规则 · 2v2对家 · 打${CURRENT_LEVEL} · ♥${CURRENT_LEVEL}逢人配 · 进还贡/抗贡)`,
  seats: 4,
  maxStepsGuard: 400,
  deck,
  team: "fixed_2v2",
  money: Money.score({ init: 0, multCap: 1 }),
  // ♥级牌作为逢人配百搭；所有花色级牌有效牌力提至 15（高于 A=14），同时保留自然顺子序号！
  wild: Wild.suitAndPowerReg(HEART_SUIT, LEVEL_REG),
  rankBoost: Boost.matchPowerReg(LEVEL_REG, 15),
  melds: [
    Meld.single(17, false),
    Meld.pair(17, true),
    Meld.triplet(15, true),
    Meld.fullHouse(15, true),
    Meld.straight(5, 5, { maxSeq: 14, name: "5-Straight" }),
    Meld.consecutivePairs(3, 3, { maxSeq: 14, name: "Tube(3-Pairs)" }),
    Meld.airplane(2, 2, { maxSeq: 14, wing: "none", name: "Plate(2-Triplets)" }),
    Meld.bomb(4, 5, { maxPower: 15, tierBase: 1, name: "Bomb(4..5)" }),
    // 同花顺 Tier 3：压过 5张炸弹(Tier 2)，被 6张及以上炸弹(Tier 4..8)压制！
    Meld.straight(5, 5, { maxSeq: 14, sameSuit: true, tier: 3, bucket: 22, name: "StraightFlush" }),
    Meld.bomb(6, 10, { maxPower: 15, tierBase: 4, bucket: 23, name: "HeavyBomb(6..10)" }),
    Meld.exact("FourJokers(天王炸)", 9, [[52, 2], [53, 2]], 25),
  ],
  deal: {
    perSeat: 27,
    counters: [[LEVEL_REG, CURRENT_LEVEL]],
  },
  stages: [
    Stage.tribute({
      resistCard: [53, 2], // 输方持有 2 张大王(id=53)自动触发抗贡
      returnMaxPower: 10,  // 赢家还贡 <= 10 的牌（收发双方共知）
    }),
    Stage.climbing({
      allowPass: true,
      termination: "team_complete",
      settlement: Settle.partnershipOrder(3, 2, 1), // 双下升3级 / 单下升2级 / 平局升1级
    }),
  ],
});
