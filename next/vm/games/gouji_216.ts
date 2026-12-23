import {
  Block,
  Cards,
  defineProgram,
  Money,
  Pattern,
  Patterns,
  Transfers,
  Zone,
} from "../stdlib";

// 4副牌 216张: "3"(id=0).."2"(id=12) 各16张, "小王"(id=13) 4张, "大王"(id=14) 4张
const cards = Cards.suitlessPoker({
  copies: 16,
  jokers: 4,
  score510K: false,
});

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
  title: "山东够级 (216张4副牌 · 6人交叉联邦3v3 · 憋三锁尾 · 对头优先迎战 · 1~16张同点多套)",
  seats: 6,
  maxStepsGuard: 1600,
  cards,
  partitionMode: "AlternatingPairs",
  money: Money.ledger({
    initial: 0,
    ante: 0,
    allowNegative: true,
    multCap: 64,
  }),
  subsetPatterns: [
    ...tupleBuckets,
    Patterns.uniformScaleTier(7, 16, { maxRank: 15, tierBase: 1, tierStep: 1 }),
    Patterns.exactCombo("FourBigJokers", 11, [[14, 4]]),
    Patterns.exactCombo("EightJokers", 12, [
      [13, 4],
      [14, 4],
    ]),
  ],
  setup: Zone.setup({
    perSeat: 36,
    initialActor: "Random",
  }),
  blocks: [
    Block.subsetCompareLoop("gouji_main_loop", {
      allowPass: true,
      scaleMinTier: 3,
      // id=0 为点数 "3"：手牌尚有非 3 牌时禁止打出，仅允许最后一手收尾（憋三）
      lockedCardIds: [0],
      // 首引出牌后优先路由至对头座位 (actor + 3) % 6 迎战
      oppositePriorityOffset: 3,
      termination: "PartitionGroupAllFinished",
      transfer: Transfers.groupFinishOrder(30, 20, 10),
    }),
  ],
});
