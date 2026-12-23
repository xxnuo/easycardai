import {
  Box,
  Card,
  Count,
  defineProgram,
  Flows,
  Money,
  Pattern,
  Zone,
  type CardDef,
} from "../stdlib";

const ROW_NAMES = ["A", "B", "C", "D", "E", "F"] as const;
const gridCells: CardDef[] = [];

for (let r = 0; r < 6; r++) {
  for (let c = 0; c < 6; c++) {
    const isCenter = r >= 2 && r <= 3 && c >= 2 && c <= 3;
    const isInner = r >= 1 && r <= 4 && c >= 1 && c <= 4;
    // Sentinel-column board coordinate `r * 7 + c + 1` (off-board column 7 prevents all row/diagonal wraparound!)
    gridCells.push(
      Card.def({
        label: `${ROW_NAMES[r]}${c + 1}`,
        group: r,
        rank: r * 7 + c + 1,
        coords: [r + 1, c + 1],
        score: isCenter ? 10 : isInner ? 5 : 2,
        count: 1,
      })
    );
  }
}

const boardPieces = Card.reindex(gridCells);

// Center 2x2 fortress coordinates: C3 (id 14), C4 (id 15), D3 (id 20), D4 (id 21)
const CENTER_FORTRESS_REQUIRED: readonly (readonly [number, number])[] = [
  [2 * 6 + 2, 1],
  [2 * 6 + 3, 1],
  [3 * 6 + 2, 1],
  [3 * 6 + 3, 1],
];

export default defineProgram({
  title: "二维 6×6 坐标棋盘连线博弈 (36格空间网格 · 2v2盲选布阵 · 横/竖/双对角线3~6连线与中心2×2方阵)",
  seats: 4,
  cards: boardPieces,
  partitionMode: "AlternatingPairs",
  money: Money.ledger({
    initial: 4000,
    ante: 40,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 6000,
    multCap: 64,
  }),
  subsetPatterns: [
    // Single grid coordinate deployment
    Pattern.adjacencyChain({
      name: "SingleCell",
      bucket: 1,
      tier: 0,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 1,
      stepDelta: 0,
    }),
    // Horizontal 3..6 line (`stepDelta = 1`)
    Pattern.adjacencyChain({
      name: "HorizontalLine",
      bucket: 2,
      tier: 1,
      lenMin: 3,
      lenMax: 6,
      tupleSize: 1,
      stepDelta: 1,
      maxRank: 42,
    }),
    // Vertical 3..6 line (`stepDelta = 7`)
    Pattern.adjacencyChain({
      name: "VerticalLine",
      bucket: 3,
      tier: 1,
      lenMin: 3,
      lenMax: 6,
      tupleSize: 1,
      stepDelta: 7,
      maxRank: 42,
    }),
    // Main diagonal `\` 3..6 line (`stepDelta = 8`)
    Pattern.adjacencyChain({
      name: "MainDiagonalLine",
      bucket: 4,
      tier: 1,
      lenMin: 3,
      lenMax: 6,
      tupleSize: 1,
      stepDelta: 8,
      maxRank: 42,
    }),
    // Anti-diagonal `/` 3..6 line (`stepDelta = 6`)
    Pattern.adjacencyChain({
      name: "AntiDiagonalLine",
      bucket: 5,
      tier: 1,
      lenMin: 3,
      lenMax: 6,
      tupleSize: 1,
      stepDelta: 6,
      maxRank: 42,
    }),
    // Center 2x2 spatial square (`C3 + C4 + D3 + D4`, tier 2 tactical formation)
    Pattern.exactMultiset({
      name: "CenterFortress2x2",
      bucket: 6,
      tier: 2,
      required: CENTER_FORTRESS_REQUIRED,
    }),
  ],
  setup: Zone.setup({
    perSeat: 9,
    initialActor: "Random",
    boxes: [
      Box.declPerSeat(2, {
        sites: 1,
        ordered: false,
        visExist: "PublicAll",
        visIdentity: "OwnerOnly",
      }),
    ],
  }),
  blocks: [
    // Opening simultaneous blind coordinate draft (`offset: 2` -> allies exchange 1..2 board coordinates secretly!)
    ...Flows.simultaneousBlindSwap("ally_coord_draft", {
      minCount: Count.fixed(1),
      maxCount: Count.fixed(2),
      offset: 2,
      tempSlot: 2,
      nextBlock: "spatial_line_loop",
    }),
    Flows.climbingLoop("spatial_line_loop", {
      allowPass: true,
      scaleMinTier: 1,
      collectStagingScore: true,
      finishAllInGroup: true,
      transfer: {
        PartitionFinishOrder: {
          both_top_stake: 120,
          first_third_stake: 60,
          first_last_stake: 0,
        },
      },
    }),
  ],
});
