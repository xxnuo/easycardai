import {
  Block,
  Box,
  Cards,
  Count,
  defineProgram,
  Flows,
  Money,
  Patterns,
  Seat,
  Zone,
} from "../stdlib";

const cards = Cards.suitlessPoker({ copies: 4, jokers: true });

export default defineProgram({
  title: "非对称盲换斗地主 (54张 · UniGame-VM v0.7 · 庄选1~2张/闲选3张同时轮换 + 权限变量 + 跨局Carry)",
  seats: 3,
  cards,
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({
    initial: 5000,
    ante: 50,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 8000,
    multCap: 64,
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
    // User-declared per-seat temporary container `Box` (slot 2): existence is public, identity is strictly OwnerOnly
    boxes: [
      Box.declPerSeat(2, {
        sites: 1,
        ordered: false,
        visExist: "PublicAll",
        visIdentity: "OwnerOnly",
      }),
    ],
    // SeatVar[4] = cross-episode match carry counter; SeatVar[3] = permanent OwnerOnly secret tag
    initSeatVars: [
      { target: "AllSeats", reg: 3, val: 7, vis: "OwnerOnly" },
    ],
    carryGlobalVars: [5],
    carrySeatVars: [4],
  }),
  blocks: [
    // 1. Increment cross-episode round counter `regs[5] += 1` (persisted via MatchCarry!)
    Block.keeperOp("inc_round_carry", {
      op: {
        SetGlobalVar: { reg: 5, val: 1, add: true, vis: "PublicAll" },
      },
      nextBlock: "bid_pivot",
    }),
    // 2. Competitive 1..3 auction choosing PivotSeat & dealing Aux[0] (3 cards)
    Flows.auction1vRest("bid_pivot", {
      maxLevel: 3,
      exposeAux0Public: true,
      redealOnAllPassMax: 2,
      nextBlock: "roll_secret_pivot_die",
    }),
    // 3. Nature (`random`) rolls a hidden 1..6 die into PivotSeat's `seat_var[2]` (`OwnerOnly` until swap completes!)
    Block.randomOp("roll_secret_pivot_die", {
      op: {
        RollVar: {
          seat: Seat.pivot(),
          reg: 2,
          min_val: 1,
          max_val: 6,
          vis: "OwnerOnly",
        },
      },
      nextBlock: "set_pivot_carry_count",
    }),
    Block.keeperOp("set_pivot_carry_count", {
      op: {
        SetSeatVar: {
          target: { OneSeat: Seat.pivot() },
          reg: 4,
          val: 1,
          add: true,
          vis: "PublicAll",
        },
      },
      nextBlock: "cfg_pivot_min",
    }),
    // 4. Configure asymmetric swap bounds in per-seat variables:
    //    PivotSeat: [min = 1, max = 2] ("至少选 1 张、至多选 2 张")
    //    Others:    [min = 3, max = 3] ("其余角色固定选 3 张")
    Block.keeperOp("cfg_pivot_min", {
      op: { SetSeatVar: { target: { OneSeat: Seat.pivot() }, reg: 0, val: 1, add: false, vis: "PublicAll" } },
      nextBlock: "cfg_pivot_max",
    }),
    Block.keeperOp("cfg_pivot_max", {
      op: { SetSeatVar: { target: { OneSeat: Seat.pivot() }, reg: 1, val: 2, add: false, vis: "PublicAll" } },
      nextBlock: "cfg_others_min",
    }),
    Block.keeperOp("cfg_others_min", {
      op: { SetSeatVar: { target: { OtherThan: Seat.pivot() }, reg: 0, val: 3, add: false, vis: "PublicAll" } },
      nextBlock: "cfg_others_max",
    }),
    Block.keeperOp("cfg_others_max", {
      op: { SetSeatVar: { target: { OtherThan: Seat.pivot() }, reg: 1, val: 3, add: false, vis: "PublicAll" } },
      nextBlock: "asym_blind_swap_select_to_tmp",
    }),
    // 5. Simultaneous asymmetric blind selection into `Box.seatSlot(2)` + atomic `keeper` ring delivery `(s + 1) % 3`
    ...Flows.simultaneousBlindSwap("asym_blind_swap", {
      minCount: Count.seatVar(0),
      maxCount: Count.seatVar(1),
      offset: 1,
      tempSlot: 2,
      nextBlock: "reveal_pivot_die",
    }),
    // 6. Dynamically flip PivotSeat's `seat_var[2]` visibility from `OwnerOnly` -> `PublicAll` (`seat_var[3]` stays `OwnerOnly`)
    Block.keeperOp("reveal_pivot_die", {
      op: {
        SetVisVar: {
          is_seat: true,
          target: { OneSeat: Seat.pivot() },
          reg: 2,
          vis: "PublicAll",
        },
      },
      nextBlock: "main_play_loop",
    }),
    // 7. Standard climbing play loop
    Flows.climbingLoop("main_play_loop", {
      allowPass: true,
      scaleMinTier: 1,
      zeroEmitBonusScale: 2,
      singlePivotEmitBonusScale: 2,
      transfer: { PivotAsymmetricZeroSum: { unit_stake: 100 } },
    }),
  ],
});
