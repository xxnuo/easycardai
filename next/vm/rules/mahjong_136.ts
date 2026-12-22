import {
  defineRule,
  Deck,
  Money,
  Win,
  Stage,
  type CardDef,
} from "./unicard";

const deck: readonly CardDef[] = Deck.mahjong({
  includeHonours: true,
  copies: 4,
});

// 自动按属性筛选全部幺九与字牌 ID（1/9万筒条 + 东南西北中发白），零手写魔数！
const terminalAndHonourIds: number[] = deck
  .filter((t) => t.suit === 3 || t.seq_coords[0] === 1 || t.seq_coords[0] === 9)
  .map((t) => t.id);

export default defineRule({
  title: "麻将 (136张 · TS强类型规则 · 场棒底池 · 14张死墙 · 吃碰杠胡抢牌 · 即时杠钱/流局查叫)",
  seats: 4,
  maxStepsGuard: 500,
  deck,
  team: "free_for_all",
  money: Money.coins({
    init: 25000,
    ante: 100,
    anteToPot: true,
    bankruptcyProtection: true,
    antiArbitrage: false,
    maxPayout: 25000,
    multCap: 16,
  }),
  wins: [
    Win.standardMeldsAndPair({ sequenceSuitsMask: 0b0111, allowTriplets: true }),
    Win.sevenPairs({ allowFourAsTwoPairs: true }),
    Win.uniquePlusDup("十三幺/国士无双", terminalAndHonourIds),
  ],
  deal: {
    perSeat: 13,
    deadWall: 14,
  },
  stages: [
    Stage.drawClaim({
      sequenceSuitsMask: 0b0111,
      chiNextOnly: true,
      allowPeng: true,
      allowGang: true,
      selfDrawPay: 2000,
      discardWinPay: 6000,
      gangInstantPay: 500,
      maxWinners: 1,
      tenpaiPenalty: 1000,
    }),
  ],
});
