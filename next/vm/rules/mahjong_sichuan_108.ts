import {
  defineRule,
  Deck,
  Money,
  Win,
  Stage,
  type CardDef,
} from "./unicard";

const deck: readonly CardDef[] = Deck.mahjong({
  includeHonours: false, // 仅万、筒、条共 108 张
  copies: 4,
});

export default defineRule({
  title: "四川血战麻将 (108张 · TS强类型规则 · 同花色换三张 · 刮风下雨 · 血战3家胡 · 流局查叫)",
  seats: 4,
  maxStepsGuard: 500,
  deck,
  team: "free_for_all",
  money: Money.coins({
    init: 5000,
    ante: 50,
    anteToPot: false,
    bankruptcyProtection: true,
    antiArbitrage: true,
    maxPayout: 4000,
    multCap: 16,
  }),
  wins: [
    Win.standardMeldsAndPair({ sequenceSuitsMask: 0b0111, allowTriplets: true }),
    Win.sevenPairs({ allowFourAsTwoPairs: true }),
  ],
  deal: {
    perSeat: 13,
  },
  stages: [
    Stage.swapBarrier({ count: 3, sameSuitOnly: true, passOffset: 1 }),
    Stage.drawClaim({
      sequenceSuitsMask: 0b0111,
      chiNextOnly: true,
      allowPeng: true,
      allowGang: true,
      selfDrawPay: 400,
      discardWinPay: 800,
      gangInstantPay: 200,
      maxWinners: 3, // 血战到底：胡走 1~2 家后未胡玩家继续摸打
      tenpaiPenalty: 400,
    }),
  ],
});
