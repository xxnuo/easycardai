import {
  Block,
  Box,
  Card,
  Count,
  defineProgram,
  Dest,
  Guard,
  Money,
  Op,
  Seat,
  Site,
  Zone,
  type CardDef,
} from "../stdlib";

// 4x4 Graph Board (`sites 0..15`) with orthogonal grid edges + center X-diagonal railway edges
const EDGES_4X4: [number, number][] = [];
for (let r = 0; r < 4; r++) {
  for (let c = 0; c < 4; c++) {
    const u = r * 4 + c;
    if (c + 1 < 4) EDGES_4X4.push([u, r * 4 + (c + 1)]);
    if (r + 1 < 4) EDGES_4X4.push([u, (r + 1) * 4 + c]);
  }
}
EDGES_4X4.push([5, 10], [6, 9]);

const UNIT_RANKS: readonly [string, number][] = [
  ["工兵", 2], ["侦察", 3], ["排长", 4], ["连长", 5],
  ["营长", 6], ["团长", 7], ["旅长", 8], ["司令", 10],
];
const pieces: CardDef[] = UNIT_RANKS.map(([name, rnk], i) =>
  Card.def({ label: name, group: i & 1, rank: rnk, coords: [i + 1, -1], score: rnk, count: 2 })
);

export default defineProgram({
  title: "4×4 邻接图棋盘暗战 (16格 site_id 物理寻址 · 沿图边机动 · PriorityInterrupt 抢占压栈与牌尾补给)",
  seats: 2,
  maxStepsGuard: 200,
  cards: Card.reindex(pieces),
  partitionMode: "Independent",
  money: Money.ledger({ initial: 1000, ante: 0, allowNegative: false }),
  setup: Zone.setup({
    perSeat: 4,
    initialActor: { FixedSeat: 0 },
    boxes: [
      Box.declGlobal(1, { sites: 16, ordered: false, visExist: "PublicAll", visIdentity: "PublicAll", edges: EDGES_4X4 }),
    ],
  }),
  blocks: [
    Block.guardJump("turn_guard", {
      cond: Guard.cmpVars("Lt", Op.global(4), Op.const(6)),
      thenBlock: "deploy_unit",
      elseBlock: "settle_cmp",
    }),
    // 1. Deploy 1 piece from Hand[Current] onto an empty `site_id` on `Board` (`Box.global(1)`)
    Block.playerYield("deploy_unit", {
      schedule: { Single: Seat.current() },
      domain: {
        BoardSite: {
          target_box: Box.global(1),
          site_filter: "EmptyOnly",
          move_from_box: Box.seatSlot(0, Seat.current()),
          move_from_site: Site.any(),
          allow_pass: false,
          out_site_var: Dest.global(0),
          vis: "OwnerOnly",
        },
      },
      nextBlock: "query_deployed",
    }),
    // 2. Read deployed piece rank at `Board[regs[0]]` and add to current commander's tactical score `SeatVar[Current, 0]`
    Block.keeperOp("query_deployed", {
      op: { QuerySitePiece: { box_addr: Box.global(1), site: Op.global(0), out_type_var: null, out_rank_var: Dest.global(2) } },
      nextBlock: "add_deploy_score",
    }),
    Block.keeperOp("add_deploy_score", {
      op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.current() }, 0), op: "Add", lhs: Op.seat(Seat.current(), 0), rhs: Op.global(2) } },
      nextBlock: "interrupt_window",
    }),
    // 3. PriorityInterrupt window: highest-priority responder pushes `post_interrupt` onto FrameStack and runs `@ambush_sub`!
    Block.playerYield("interrupt_window", {
      schedule: {
        PriorityInterrupt: {
          origin_seat: Seat.current(),
          on_all_pass_block: "post_interrupt",
          push_return_block: "post_interrupt",
        },
      },
      domain: {
        IntRange: { min_val: Op.const(1), max_val: Op.const(1), step_unit: 1, allow_pass: true, out_var: Dest.global(3) },
      },
      nextBlock: "ambush_draw_bottom",
    }),
    Block.keeperOp("post_interrupt", {
      op: { SetGlobalVar: { reg: 4, val: 1, add: true, vis: "PublicAll" } },
      nextBlock: "next_turn_seat",
    }),
    Block.keeperOp("next_turn_seat", {
      op: { SetCurrentSeat: { seat: Seat.current(), step_offset: 1 } },
      nextBlock: "turn_guard",
    }),
    // 4. Settlement via ALU + TransferMoneyVar
    Block.guardJump("settle_cmp", {
      cond: Guard.cmpVars("Gt", Op.seat(Seat.fixed(0), 0), Op.seat(Seat.fixed(1), 0)),
      thenBlock: "s0_wins",
      elseBlock: "check_s1_wins",
    }),
    Block.keeperOp("s0_wins", {
      op: { TransferMoneyVar: { from_seat: Seat.fixed(1), to_seat: Seat.fixed(0), amount: Op.const(200) } },
      nextBlock: "halt_s0",
    }),
    Block.keeperOp("halt_s0", { op: { SetTerminal: { winning_group_var: Op.const(0) } }, nextBlock: "HALT" }),
    Block.guardJump("check_s1_wins", {
      cond: Guard.cmpVars("Gt", Op.seat(Seat.fixed(1), 0), Op.seat(Seat.fixed(0), 0)),
      thenBlock: "s1_wins",
      elseBlock: "halt_draw",
    }),
    Block.keeperOp("s1_wins", {
      op: { TransferMoneyVar: { from_seat: Seat.fixed(0), to_seat: Seat.fixed(1), amount: Op.const(200) } },
      nextBlock: "halt_s1",
    }),
    Block.keeperOp("halt_s1", { op: { SetTerminal: { winning_group_var: Op.const(1) } }, nextBlock: "HALT" }),
    Block.keeperOp("halt_draw", { op: { SetTerminal: { winning_group_var: Op.const(-1) } }, nextBlock: "HALT" }),
    // Interrupt Subroutine `@ambush_draw_bottom`: draw 1 reserve from `Source[Bottom]` & shift deployed unit along `EDGES_4X4`!
    Block.keeperOp("ambush_draw_bottom", {
      op: { MoveBox: { from_box: Box.global(0), to_box: Box.seatSlot(0, Seat.current()), from_site: Site.bottom(), to_site: Site.any(), ring_offset: null, max_items: Count.fixed(1), vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } },
      nextBlock: "ambush_pick_adj",
    }),
    Block.playerYield("ambush_pick_adj", {
      schedule: { Single: Seat.current() },
      domain: {
        BoardSite: {
          target_box: Box.global(1),
          site_filter: { AdjacentAlongEdges: { box_decl_slot: 1, per_seat: false, from_site_var: Op.global(0), allow_occupied: false } },
          move_from_box: null,
          allow_pass: false,
          out_site_var: Dest.global(1),
          vis: "PublicAll",
        },
      },
      nextBlock: "ambush_guard_move",
    }),
    Block.guardJump("ambush_guard_move", {
      cond: Guard.cmpVars("Ge", Op.global(1), Op.const(0)),
      thenBlock: "ambush_shift_site",
      elseBlock: "ambush_ret",
    }),
    Block.keeperOp("ambush_shift_site", {
      op: { MoveBox: { from_box: Box.global(1), to_box: Box.global(1), from_site: Site.fromVar(0), to_site: Site.fromVar(1), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } },
      nextBlock: "ambush_ret",
    }),
    Block.retSub("ambush_ret"),
  ],
});
