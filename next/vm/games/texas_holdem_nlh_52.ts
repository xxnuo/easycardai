import {
  Betting,
  Block,
  Box,
  Cards,
  Count,
  defineProgram,
  Dest,
  Guard,
  Money,
  Op,
  Pattern,
  Seat,
  Site,
  Zone,
} from "../stdlib";

const cards = Cards.suitedPoker({ decks: 1, dualAceCoords: true, jokers: false });

export default defineProgram({
  title: "无限注德州扑克 NLH (52张 · 四街 CALL/RET 复用下注子程序 + 纯 ALU 多人 All-In 边池水位结算 + 7选5摊牌)",
  seats: 3,
  maxStepsGuard: 400,
  cards,
  partitionMode: "Independent",
  money: Money.ledger({
    initial: 2000,
    ante: 0,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: false,
    maxPayout: null,
    multCap: 64,
  }),
  subsetPatterns: [
    Pattern.adjacencyChain({ name: "HighCard", bucket: 1, tier: 0, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "OnePair", bucket: 2, tier: 1, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "TwoPair", bucket: 3, tier: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0, attach: "PairPerStep" }),
    Pattern.adjacencyChain({ name: "Trips", bucket: 4, tier: 3, lenMin: 1, lenMax: 1, tupleSize: 3, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "Straight5", bucket: 5, tier: 4, lenMin: 5, lenMax: 5, tupleSize: 1, stepDelta: 1, useCoords: true, maxRank: 14 }),
    Pattern.adjacencyChain({ name: "FullHouse", bucket: 6, tier: 5, lenMin: 1, lenMax: 1, tupleSize: 3, stepDelta: 0, attach: "PairPerStep" }),
    Pattern.adjacencyChain({ name: "Quads", bucket: 7, tier: 6, lenMin: 1, lenMax: 1, tupleSize: 4, stepDelta: 0 }),
    Pattern.adjacencyChain({ name: "StraightFlush", bucket: 8, tier: 7, lenMin: 5, lenMax: 5, tupleSize: 1, stepDelta: 1, useCoords: true, sameGroup: true, maxRank: 14 }),
  ],
  setup: Zone.setup({
    perSeat: 2,
    initialActor: { FixedSeat: 0 },
    boxes: [
      Box.declGlobal(1, { sites: 5, ordered: true, visExist: "PublicAll", visIdentity: "PublicAll" }),
    ],
    initSeatVars: [
      { target: "AllSeats", reg: 1, val: 1, vis: "PublicAll" },
    ],
  }),
  blocks: [
    // Post Small Blind (Seat 1: min(10, balance)) & Big Blind (Seat 2: min(20, balance))
    Block.keeperOp("sb_calc", { op: { AluCompute: { dst: Dest.global(10), op: "Min", lhs: Op.balance(Seat.fixed(1)), rhs: Op.const(10) } }, nextBlock: "sb_pay" }),
    Block.keeperOp("sb_pay", { op: { TransferMoneyVar: { from_seat: Seat.fixed(1), to_seat: null, amount: Op.global(10) } }, nextBlock: "sb_comm" }),
    Block.keeperOp("sb_comm", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(1) }, 0), op: "Add", lhs: Op.global(10), rhs: Op.const(0) } }, nextBlock: "sb_st" }),
    Block.keeperOp("sb_st", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(1) }, 3), op: "Add", lhs: Op.global(10), rhs: Op.const(0) } }, nextBlock: "bb_calc" }),
    Block.keeperOp("bb_calc", { op: { AluCompute: { dst: Dest.global(11), op: "Min", lhs: Op.balance(Seat.fixed(2)), rhs: Op.const(20) } }, nextBlock: "bb_pay" }),
    Block.keeperOp("bb_pay", { op: { TransferMoneyVar: { from_seat: Seat.fixed(2), to_seat: null, amount: Op.global(11) } }, nextBlock: "bb_comm" }),
    Block.keeperOp("bb_comm", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(2) }, 0), op: "Add", lhs: Op.global(11), rhs: Op.const(0) } }, nextBlock: "bb_st" }),
    Block.keeperOp("bb_st", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(2) }, 3), op: "Add", lhs: Op.global(11), rhs: Op.const(0) } }, nextBlock: "pre_high" }),
    Block.keeperOp("pre_high", { op: { AluCompute: { dst: Dest.global(8), op: "Max", lhs: Op.global(10), rhs: Op.global(11) } }, nextBlock: "pre_actor" }),
    Block.keeperOp("pre_actor", { op: { SetCurrentSeat: { seat: Seat.fixed(0), step_offset: 0 } }, nextBlock: "call_preflop" }),
    // Street 1: CALL @bet_street_entry
    Block.callSub("call_preflop", { targetBlock: "bet_street_entry", returnBlock: "deal_flop" }),
    // Street 2: Flop (3 cards from Source[Top] -> Public[Top]) + CALL @bet_street_entry
    Block.keeperOp("deal_flop", {
      op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(1), from_site: Site.top(), to_site: Site.top(), ring_offset: null, max_items: Count.fixed(3), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } },
      nextBlock: "rst_flop_st",
    }),
    Block.keeperOp("rst_flop_st", { op: { SetSeatVar: { target: "AllSeats", reg: 3, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "rst_flop_hi" }),
    Block.keeperOp("rst_flop_hi", { op: { SetGlobalVar: { reg: 8, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "act_flop" }),
    Block.keeperOp("act_flop", { op: { SetCurrentSeat: { seat: Seat.fixed(1), step_offset: 0 } }, nextBlock: "call_flop" }),
    Block.callSub("call_flop", { targetBlock: "bet_street_entry", returnBlock: "deal_turn" }),
    // Street 3: Turn (1 card) + CALL @bet_street_entry
    Block.keeperOp("deal_turn", {
      op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(1), from_site: Site.top(), to_site: Site.top(), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } },
      nextBlock: "rst_turn_st",
    }),
    Block.keeperOp("rst_turn_st", { op: { SetSeatVar: { target: "AllSeats", reg: 3, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "rst_turn_hi" }),
    Block.keeperOp("rst_turn_hi", { op: { SetGlobalVar: { reg: 8, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "act_turn" }),
    Block.keeperOp("act_turn", { op: { SetCurrentSeat: { seat: Seat.fixed(1), step_offset: 0 } }, nextBlock: "call_turn" }),
    Block.callSub("call_turn", { targetBlock: "bet_street_entry", returnBlock: "deal_river" }),
    // Street 4: River (1 card) + CALL @bet_street_entry
    Block.keeperOp("deal_river", {
      op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(1), from_site: Site.top(), to_site: Site.top(), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } },
      nextBlock: "rst_river_st",
    }),
    Block.keeperOp("rst_river_st", { op: { SetSeatVar: { target: "AllSeats", reg: 3, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "rst_river_hi" }),
    Block.keeperOp("rst_river_hi", { op: { SetGlobalVar: { reg: 8, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "act_river" }),
    Block.keeperOp("act_river", { op: { SetCurrentSeat: { seat: Seat.fixed(1), step_offset: 0 } }, nextBlock: "call_river" }),
    Block.callSub("call_river", { targetBlock: "bet_street_entry", returnBlock: "eval_s0" }),
    // Showdown: QueryBestPattern(Hand[s] U Public) -> SeatVar[s, 2]
    Block.keeperOp("eval_s0", { op: { QueryBestPattern: { box_a: Box.seatSlot(0, Seat.fixed(0)), box_b: Box.global(1), out_score_var: Dest.seat({ OneSeat: Seat.fixed(0) }, 2) } }, nextBlock: "eval_s1" }),
    Block.keeperOp("eval_s1", { op: { QueryBestPattern: { box_a: Box.seatSlot(0, Seat.fixed(1)), box_b: Box.global(1), out_score_var: Dest.seat({ OneSeat: Seat.fixed(1) }, 2) } }, nextBlock: "eval_s2" }),
    Block.keeperOp("eval_s2", { op: { QueryBestPattern: { box_a: Box.seatSlot(0, Seat.fixed(2)), box_b: Box.global(1), out_score_var: Dest.seat({ OneSeat: Seat.fixed(2) }, 2) } }, nextBlock: "settle_pots_cp_0" }),
    // Pure-ALU multi-player All-In water-level side-pot settlement (ZERO Escrow primitive in kernel!)
    ...Betting.waterLevelSidePotSettlement("settle_pots", { seats: 3 }),
    // Shared reusable betting street subroutine (invoked 4 times via FrameStack CALL/RET!)
    ...Betting.noLimitStreetSubroutine("bet_street", { stepUnit: 20 }),
  ],
});
