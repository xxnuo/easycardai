import {
  Flows,
  Card,
  Cards,
  defineProgram,
  Money,
  Remap,
  Zone,
} from "../stdlib";

const suitedBase = Cards.suitedPoker({
  decks: 2,
  dualAceCoords: false,
  jokers: false,
  score510K: true,
});

const cards = Card.reindex([
  ...suitedBase,
  Card.def({ label: "小王", group: 4, rank: 80, coords: [-1, -1], count: 2 }),
  Card.def({ label: "大王", group: 4, rank: 81, coords: [-1, -1], count: 2 }),
]);

export default defineProgram({
  title: "拖拉机 / 双升80分 (108张 · 2v2 · 动态主牌门归并 · 8张扣底抠底翻倍 · 强制跟牌/拖拉机)",
  seats: 4,
  maxStepsGuard: 600,
  cards,
  partitionMode: "AlternatingPairs",
  money: Money.ledger({
    initial: 0,
    ante: 0,
    allowNegative: true,
    multCap: 64,
  }),
  groupRemap: Remap.mergeGroup({
    targetGroup: 4,
    matchGroupReg: 1,
    matchRankReg: 0,
    groupRankBoost: 20,
    fixedRankBase: 40,
    levelRankBase: 60,
  }),
  setup: Zone.setup({
    perSeat: 25,
    aux0Cards: 8,
    initRegs: [
      [0, 7],
      [1, -1],
    ],
    initialActor: "Random",
  }),
  blocks: [
    Flows.auction1vRest("declare_pivot", {
      maxLevel: 4,
      overbidScale: 1,
      exposeAux0Public: false,
      preserveTeams: true,
      redealOnAllPassMax: 2,
      nextBlock: "bury_aux0",
    }),
    Flows.aux0Exchange("bury_aux0", {
      depositCount: 8,
      setGroupRegFromLast: 1,
      nextBlock: "trick_play",
    }),
    Flows.trickFollowLoop("trick_play", {
      dominantGroup: 4,
      aux0MultSingle: 2,
      aux0MultPair: 4,
      nonPivotTargetScore: 80,
      scoreStep: 40,
      unitStake: 20,
    }),
  ],
});
