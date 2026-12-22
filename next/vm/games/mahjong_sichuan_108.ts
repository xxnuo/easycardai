import {
  Cards,
  defineProgram,
  Flows,
  Money,
  Patterns,
  Zone,
} from "../stdlib";

const cards = Cards.numberedAndHonorTiles({
  numberedGroups: ["万", "筒", "条"],
  maxNumber: 9,
  honors: [],
  copies: 4,
});

export default defineProgram({
  title: "四川血战麻将 (108张 · 外部 stdlib 拼装 · 同组换三张 · 3家完结)",
  seats: 4,
  cards,
  partitionMode: "Independent",
  money: Money.ledger({
    initial: 5000,
    ante: 50,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 4000,
  }),
  partitionPatterns: Patterns.standardTilePartitions({
    chainGroupsMask: 0b0111,
    pairCount: 7,
  }),
  setup: Zone.setup({
    perSeat: 13,
    initialActor: "Random",
  }),
  blocks: [
    Flows.simultaneousPassCards("rotate_three_same_group", {
      count: 3,
      sameGroup: true,
      offset: 1,
      nextBlock: "bloody_draw_loop",
    }),
    Flows.drawClaimLoop("bloody_draw_loop", {
      chainGroupsMask: 0b0111,
      chainNextSeatOnly: true,
      allowTripletClaim: true,
      allowQuadClaim: true,
      selfPartitionStake: 400,
      claimPartitionStake: 800,
      quadInstantStake: 200,
      maxCompletions: 3,
      sourceEmptyReadyStake: 400,
    }),
  ],
});
