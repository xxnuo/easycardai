import {
  Block,
  Card,
  Cards,
  defineProgram,
  Money,
  Pattern,
  Patterns,
  Transfers,
  Zone,
} from "../stdlib";

// 4副牌 216张: "3"(id=0).."2"(id=12) 各16张; 小王×3(id=13) + 保牌小王×1(id=14); 大王×3(id=15) + 皇牌大王×1(id=16)
const baseRanks = Cards.suitlessPoker({
  copies: 16,
  jokers: false,
  score510K: false,
});

const cards = Card.reindex([
  ...baseRanks,
  Card.def({ label: "小王", group: -1, rank: 16, coords: [-1, -1], count: 3 }),
  Card.def({ label: "小王·保", group: -1, rank: 16, coords: [-1, -1], count: 1 }),
  Card.def({ label: "大王", group: -1, rank: 17, coords: [-1, -1], count: 3 }),
  Card.def({ label: "大王·皇", group: -1, rank: 17, coords: [-1, -1], count: 1 }),
]);

const ALLY_CARD_ID = 14;
const PIVOT_CARD_ID = 16;

const tupleBuckets = [1, 2, 3, 4, 5, 6].map((k) =>
  Pattern.adjacencyChain({
    name: `Set${k}`,
    bucket: k,
    lenMin: 1,
    lenMax: 1,
    tupleSize: k,
    stepDelta: 0,
    maxRank: k <= 4 ? 17 : 15,
  })
);

export default defineProgram({
  title: "山东保皇 (216张4副牌 · 5人皇/暗保2v3与独保1v4翻倍 · 出保牌亮身份 · 1~16张同点套牌)",
  seats: 5,
  maxStepsGuard: 1600,
  cards,
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({
    initial: 0,
    ante: 0,
    allowNegative: true,
    multCap: 64,
  }),
  subsetPatterns: [
    ...tupleBuckets,
    Patterns.uniformScaleTier(7, 16, { maxRank: 15, tierBase: 1, tierStep: 1 }),
  ],
  setup: Zone.setup({
    perSeat: 43,
    aux1Cards: 1,
    initialActor: { HolderOfCard: PIVOT_CARD_ID },
  }),
  blocks: [
    Block.secretPartitionAssign("assign_roles", {
      mode: {
        ByCardHolders: {
          pivot_card: PIVOT_CARD_ID,
          ally_card: ALLY_CARD_ID,
          solo_stake_scale: 2,
        },
      },
      nextBlock: "baohuang_main_loop",
    }),
    Block.subsetCompareLoop("baohuang_main_loop", {
      allowPass: true,
      scaleMinTier: 3,
      revealPartitionOnEmitIds: [ALLY_CARD_ID],
      termination: "PartitionGroupAllFinished",
      transfer: Transfers.groupFinishOrder(30, 20, 10),
    }),
  ],
});
