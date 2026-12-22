import {
  Cards,
  defineProgram,
  Flows,
  Money,
  Patterns,
  Transfers,
  Zone,
} from "../stdlib";

const cards = Cards.suitlessPoker({
  ranks: ["5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"],
  copies: 4,
  jokers: true,
});

export default defineProgram({
  title: "二人斗地主 (46张去3/4 · 外部 stdlib 拼装 · 9张盲区 · 抢庄最多让4张)",
  seats: 2,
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
      [11, 1],
      [12, 1],
    ]),
  ],
  setup: Zone.setup({
    perSeat: 17,
    aux0Cards: 3,
    aux1Cards: 9,
    initRegs: [[1, 0]],
    initialActor: "Random",
  }),
  blocks: [
    Flows.auction1vRest("auction_grab", {
      maxLevel: 5,
      overbidScale: 2,
      overbidIncReg: [1, 4],
      exposeAux0Public: true,
      redealOnAllPassMax: 2,
      nextBlock: "main_play_loop",
    }),
    Flows.climbingLoop("main_play_loop", {
      allowPass: true,
      scaleMinTier: 1,
      nonPivotLeaveThresholdReg: 1,
      zeroEmitBonusScale: 2,
      transfer: Transfers.pivotAsymmetric(100),
    }),
  ],
});
