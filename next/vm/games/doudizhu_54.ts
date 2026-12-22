import {
  Cards,
  defineProgram,
  Flows,
  Money,
  Patterns,
  Transfers,
  Zone,
} from "../stdlib";

const cards = Cards.suitlessPoker({ copies: 4, jokers: true });

export default defineProgram({
  title: "斗地主 (54张 · 外部 stdlib 拼装 · 破产/防以小博大 · 条件加倍)",
  seats: 3,
  cards,
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({
    initial: 3000,
    ante: 50,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 8000,
    multCap: 128,
  }),
  subsetPatterns: [
    ...Patterns.standardClimbingFamily({
      maxSingleRank: 17,
      maxTupleRank: 15,
      maxChainRank: 14,
      quadAttachments: ["two_singles", "two_pairs"],
    }),
    Patterns.uniformScaleTier(4, 4, { maxRank: 15, tierBase: 1 }),
    Patterns.exactCombo("DualJoker", 2, [
      [13, 1],
      [14, 1],
    ]),
  ],
  setup: Zone.setup({
    perSeat: 17,
    aux0Cards: 3,
    initialActor: "Random",
  }),
  blocks: [
    Flows.auction1vRest("auction_pivot", {
      maxLevel: 3,
      exposeAux0Public: true,
      redealOnAllPassMax: 3,
      exposePrivateScale: 2,
      nextBlock: "multiplier_barrier",
    }),
    Flows.simultaneousMultipliers("multiplier_barrier", {
      options: [
        { scaleFactor: 1 },
        { scaleFactor: 2, minMoney: 800 },
        { scaleFactor: 4, minMoney: 2000 },
      ],
      nextBlock: "main_play_loop",
    }),
    Flows.climbingLoop("main_play_loop", {
      allowPass: true,
      scaleMinTier: 1,
      zeroEmitBonusScale: 2,
      singlePivotEmitBonusScale: 2,
      transfer: Transfers.pivotAsymmetric(100),
    }),
  ],
});
