import {
  Cards,
  defineProgram,
  Flows,
  Money,
  Patterns,
  Remap,
  Transfers,
  Wild,
  Zone,
} from "../stdlib";

const cards = Cards.suitedPoker({ decks: 2, dualAceCoords: true, jokers: true });

export default defineProgram({
  title: "掼蛋 (108张 · 外部 stdlib 基本块拼装 · 2v2 · 打7逢人配 · 进还贡/抗贡)",
  seats: 4,
  cards,
  partitionMode: "AlternatingPairs",
  money: Money.ledger({
    initial: 0,
    ante: 0,
    allowNegative: true,
    multCap: 64,
  }),
  // group=1 corresponds to ♥ ("♠","♥","♣","♦"), reg 0 stores current level rank (7)
  wildSelector: Wild.matchGroupAndRankReg(1, 0),
  rankRemap: Remap.matchRankReg(0, 15),
  subsetPatterns: [
    ...Patterns.standardClimbingFamily({
      maxSingleRank: 17,
      maxTupleRank: 17,
      maxChainRank: 14,
      useCoords: true,
      straightRange: [5, 5],
      pairChainRange: [3, 3],
      tripletChainRange: [2, 2],
      tripletAttachments: ["pair"],
    }),
    // 4..5-tuple -> Tier 1..2, 5-card same-group chain -> Tier 3, 6..10-tuple -> Tier 4..8, 4 Jokers -> Tier 9
    Patterns.uniformScaleTier(4, 5, { maxRank: 15, tierBase: 1, tierStep: 1 }),
    Patterns.sameGroupChain(5, 3, 14),
    Patterns.uniformScaleTier(6, 10, { maxRank: 15, tierBase: 4, tierStep: 1 }),
    Patterns.exactCombo("FourJokers", 9, [
      [52, 2],
      [53, 2],
    ]),
  ],
  setup: Zone.setup({
    perSeat: 27,
    initRegs: [[0, 7]],
    initialActor: "Random",
  }),
  blocks: [
    // Compiled purely into GuardJump + SequentialTransfer basic blocks by stdlib/flows.ts!
    ...Flows.priorOrderExchange("opening_exchange", {
      resistCardCount: [53, 2],
      returnMaxBaseRank: 10,
      nextBlock: "main_play_loop",
    }),
    Flows.climbingLoop("main_play_loop", {
      allowPass: true,
      finishAllInGroup: true,
      transfer: Transfers.groupFinishOrder(3, 2, 1),
    }),
  ],
});
