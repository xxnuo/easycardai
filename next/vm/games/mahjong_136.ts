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
  honors: ["东", "南", "西", "北", "中", "发", "白"],
  copies: 4,
});

// Terminal & honor IDs (1/9 of groups 0..2 + 7 honor tiles)
const terminalAndHonorIds = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

export default defineProgram({
  title: "麻将 (136张 · 外部 stdlib 拼装 · 底池场棒 · 14张保留区 · 抢牌/流局结算)",
  seats: 4,
  cards,
  partitionMode: "Independent",
  money: Money.ledger({
    initial: 25000,
    ante: 100,
    anteToPot: true,
    allowNegative: false,
    capWinByOwnMoney: false,
    maxPayout: 25000,
  }),
  partitionPatterns: Patterns.standardTilePartitions({
    chainGroupsMask: 0b0111,
    pairCount: 7,
    uniqueTerminalIds: terminalAndHonorIds,
  }),
  setup: Zone.setup({
    perSeat: 13,
    sourceTailReserve: 14,
    initialActor: "Random",
  }),
  blocks: [
    Flows.drawClaimLoop("draw_interrupt_loop", {
      chainGroupsMask: 0b0111,
      chainNextSeatOnly: true,
      allowTripletClaim: true,
      allowQuadClaim: true,
      selfPartitionStake: 800,
      claimPartitionStake: 2000,
      quadInstantStake: 300,
      maxCompletions: 1,
      sourceEmptyReadyStake: 1000,
    }),
  ],
});
