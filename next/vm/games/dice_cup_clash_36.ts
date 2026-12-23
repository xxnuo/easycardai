import {
  Block,
  Box,
  Card,
  Count,
  defineProgram,
  Flows,
  Money,
  Pattern,
  Seat,
  Wild,
  Zone,
} from "../stdlib";

const DIE_FACES = [
  { label: "⚀·1点(飞)", rank: 1, score: 10 },
  { label: "⚁·2点", rank: 2, score: 2 },
  { label: "⚂·3点", rank: 3, score: 3 },
  { label: "⚃·4点", rank: 4, score: 4 },
  { label: "⚄·5点", rank: 5, score: 5 },
  { label: "⚅·6点", rank: 6, score: 6 },
] as const;

const dicePieces = Card.reindex(
  DIE_FACES.map((d, idx) =>
    Card.def({
      label: d.label,
      group: 0,
      rank: d.rank,
      coords: [idx + 1, -1],
      score: d.score,
      count: 6,
    })
  )
);

export default defineProgram({
  title: "盲盅六面骰子博弈 (36颗骰子 · 1点万能飞 · 秘密摇点 + 庄选1~2颗/闲选2颗盲换 + 豹子顺子抢注)",
  seats: 3,
  cards: dicePieces,
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({
    initial: 4000,
    ante: 40,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 6000,
    multCap: 64,
  }),
  // ⚀ (1-pip, id=0) acts as universal wild pip ("飞"), matching traditional Chinese dice cup rules!
  wildSelector: Wild.fixedIds([0]),
  subsetPatterns: [
    Pattern.adjacencyChain({ name: "SinglePip", bucket: 1, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "PairPip", bucket: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "TripleLeopard", bucket: 3, lenMin: 1, lenMax: 1, tupleSize: 3, stepDelta: 0 }),
    Pattern.adjacencyChain({
      name: "FullCup3Plus2",
      bucket: 4,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 3,
      stepDelta: 0,
      attach: "PairPerStep",
    }),
    Pattern.adjacencyChain({
      name: "FivePipStraight",
      bucket: 5,
      lenMin: 5,
      lenMax: 5,
      tupleSize: 1,
      stepDelta: 1,
      maxRank: 6,
    }),
    Pattern.uniformScale({
      name: "CupBomb4To6",
      bucket: 10,
      minLen: 4,
      maxLen: 6,
      maxRank: 6,
      tierBase: 1,
      tierStep: 1,
      allowWild: true,
    }),
  ],
  setup: Zone.setup({
    perSeat: 11,
    aux0Cards: 3,
    initialActor: "Random",
    boxes: [
      Box.declPerSeat(2, {
        sites: 1,
        ordered: false,
        visExist: "PublicAll",
        visIdentity: "OwnerOnly",
      }),
    ],
    carryGlobalVars: [0],
  }),
  blocks: [
    Block.keeperOp("inc_episode_counter", {
      op: { SetGlobalVar: { reg: 0, val: 1, add: true, vis: "PublicAll" } },
      nextBlock: "roll_table_die",
    }),
    Block.randomOp("roll_table_die", {
      op: { RollVar: { seat: null, reg: 1, min_val: 1, max_val: 6, vis: "PublicAll" } },
      nextBlock: "auction_cup_master",
    }),
    Flows.auction1vRest("auction_cup_master", {
      maxLevel: 3,
      exposeAux0Public: true,
      redealOnAllPassMax: 2,
      nextBlock: "roll_master_secret_die",
    }),
    Block.randomOp("roll_master_secret_die", {
      op: { RollVar: { seat: Seat.pivot(), reg: 2, min_val: 1, max_val: 6, vis: "OwnerOnly" } },
      nextBlock: "set_master_min",
    }),
    Block.keeperOp("set_master_min", {
      op: { SetSeatVar: { target: { OneSeat: Seat.pivot() }, reg: 0, val: 1, add: false, vis: "PublicAll" } },
      nextBlock: "set_master_max",
    }),
    Block.keeperOp("set_master_max", {
      op: { SetSeatVar: { target: { OneSeat: Seat.pivot() }, reg: 1, val: 2, add: false, vis: "PublicAll" } },
      nextBlock: "set_challenger_min",
    }),
    Block.keeperOp("set_challenger_min", {
      op: { SetSeatVar: { target: { OtherThan: Seat.pivot() }, reg: 0, val: 2, add: false, vis: "PublicAll" } },
      nextBlock: "set_challenger_max",
    }),
    Block.keeperOp("set_challenger_max", {
      op: { SetSeatVar: { target: { OtherThan: Seat.pivot() }, reg: 1, val: 2, add: false, vis: "PublicAll" } },
      nextBlock: "cup_swap_select_to_tmp",
    }),
    ...Flows.simultaneousBlindSwap("cup_swap", {
      minCount: Count.seatVar(0),
      maxCount: Count.seatVar(1),
      offset: 1,
      tempSlot: 2,
      nextBlock: "reveal_master_die",
    }),
    Block.keeperOp("reveal_master_die", {
      op: { SetVisVar: { is_seat: true, target: { OneSeat: Seat.pivot() }, reg: 2, vis: "PublicAll" } },
      nextBlock: "dice_clash_loop",
    }),
    Flows.climbingLoop("dice_clash_loop", {
      allowPass: true,
      scaleMinTier: 1,
      zeroEmitBonusScale: 2,
      transfer: { PivotAsymmetricZeroSum: { unit_stake: 80 } },
    }),
  ],
});
