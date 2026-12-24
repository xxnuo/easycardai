import {
  Block,
  Box,
  Card,
  Count,
  defineProgram,
  Dest,
  Flows,
  Guard,
  Money,
  Op,
  Seat,
  Site,
  Transfers,
  Zone,
  type BlockSpec,
  type CardDef,
} from "../stdlib";

const SUITS = ["♠", "♥", "♣", "♦"] as const;
const RANKS = ["", "A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"] as const;

// 4-column static card ROM `attrs = [play_cat, param1, param2, resp_tag]`
// Disjoint `resp_tag`: 11 = Dodge, 12 = Rescue(Peach), 13 = Nullify, 14 = Strike
type Attr4 = readonly [number, number, number, number];
const K_SHA = (suit: number): Attr4 => [1, suit === 0 || suit === 2 ? 1 : 0, 0, 14];
const K_SHAN: Attr4 = [0, 0, 0, 11];
const K_TAO: Attr4 = [2, 1, 0, 12];
const K_WX: Attr4 = [0, 0, 0, 13];
const K_WZ: Attr4 = [4, 2, 0, 0];
const K_CHAI: Attr4 = [5, 0, 0, 0];
const K_SHUN: Attr4 = [6, 1, 0, 0];
const K_JUEDOU: Attr4 = [7, 14, 0, 0];
const K_NANMAN: Attr4 = [8, 14, 0, 0];
const K_WANJIAN: Attr4 = [8, 11, 0, 0];
const K_TAOYUAN: Attr4 = [9, 1, 0, 0];
const K_WUGU: Attr4 = [10, 0, 0, 0];
const K_JIEDAO: Attr4 = [11, 14, 0, 0];
const K_LE: Attr4 = [12, 4, 0, 0];
const K_SHANDIAN: Attr4 = [13, 5, 0, 0];
const wpn = (range: number, unlim = false): Attr4 => [3, 0, range, unlim ? 1 : 0];
const arm = (mode: number): Attr4 => [3, 1, mode, 0];
const M_OUT: Attr4 = [3, 2, -1, 0];
const M_IN: Attr4 = [3, 3, 1, 0];

type Row = readonly [number, number, number, string, Attr4 | ((suit: number) => Attr4)];
const TABLE: readonly Row[] = [
  // ♠ (26张)
  [0, 1, 1, "决斗", K_JUEDOU], [0, 1, 1, "闪电", K_SHANDIAN],
  [0, 2, 1, "八卦阵", arm(1)], [0, 2, 1, "雌雄双股剑", wpn(2)],
  [0, 3, 1, "过河拆桥", K_CHAI], [0, 3, 1, "顺手牵羊", K_SHUN],
  [0, 4, 1, "过河拆桥", K_CHAI], [0, 4, 1, "顺手牵羊", K_SHUN],
  [0, 5, 1, "青龙偃月刀", wpn(3)], [0, 5, 1, "绝影+1", M_IN],
  [0, 6, 1, "乐不思蜀", K_LE], [0, 6, 1, "青釭剑", wpn(2)],
  [0, 7, 1, "杀", K_SHA], [0, 7, 1, "南蛮入侵", K_NANMAN],
  [0, 8, 2, "杀", K_SHA], [0, 9, 2, "杀", K_SHA], [0, 10, 2, "杀", K_SHA],
  [0, 11, 1, "顺手牵羊", K_SHUN], [0, 11, 1, "无懈可击", K_WX],
  [0, 12, 1, "过河拆桥", K_CHAI], [0, 12, 1, "丈八蛇矛", wpn(3)],
  [0, 13, 1, "南蛮入侵", K_NANMAN], [0, 13, 1, "大宛-1", M_OUT],
  // ♥ (26张)
  [1, 1, 1, "桃园结义", K_TAOYUAN], [1, 1, 1, "万箭齐发", K_WANJIAN],
  [1, 2, 2, "闪", K_SHAN],
  [1, 3, 1, "桃", K_TAO], [1, 3, 1, "五谷丰登", K_WUGU],
  [1, 4, 1, "桃", K_TAO], [1, 4, 1, "五谷丰登", K_WUGU],
  [1, 5, 1, "麒麟弓", wpn(5)], [1, 5, 1, "赤兔-1", M_OUT],
  [1, 6, 1, "桃", K_TAO], [1, 6, 1, "乐不思蜀", K_LE],
  [1, 7, 1, "桃", K_TAO], [1, 7, 1, "无中生有", K_WZ],
  [1, 8, 1, "桃", K_TAO], [1, 8, 1, "无中生有", K_WZ],
  [1, 9, 1, "桃", K_TAO], [1, 9, 1, "无中生有", K_WZ],
  [1, 10, 2, "杀", K_SHA],
  [1, 11, 1, "杀", K_SHA], [1, 11, 1, "无中生有", K_WZ],
  [1, 12, 1, "桃", K_TAO], [1, 12, 1, "过河拆桥", K_CHAI],
  [1, 13, 1, "闪", K_SHAN], [1, 13, 1, "爪黄飞电+1", M_IN],
  // ♣ (26张)
  [2, 1, 1, "决斗", K_JUEDOU], [2, 1, 1, "诸葛连弩", wpn(1, true)],
  [2, 2, 1, "杀", K_SHA], [2, 2, 1, "八卦阵", arm(1)],
  [2, 3, 1, "杀", K_SHA], [2, 3, 1, "过河拆桥", K_CHAI],
  [2, 4, 1, "杀", K_SHA], [2, 4, 1, "过河拆桥", K_CHAI],
  [2, 5, 1, "杀", K_SHA], [2, 5, 1, "的卢+1", M_IN],
  [2, 6, 1, "杀", K_SHA], [2, 6, 1, "乐不思蜀", K_LE],
  [2, 7, 1, "杀", K_SHA], [2, 7, 1, "南蛮入侵", K_NANMAN],
  [2, 8, 2, "杀", K_SHA], [2, 9, 2, "杀", K_SHA], [2, 10, 2, "杀", K_SHA], [2, 11, 2, "杀", K_SHA],
  [2, 12, 1, "借刀杀人", K_JIEDAO], [2, 12, 1, "无懈可击", K_WX],
  [2, 13, 1, "借刀杀人", K_JIEDAO], [2, 13, 1, "无懈可击", K_WX],
  // ♦ (26张)
  [3, 1, 1, "决斗", K_JUEDOU], [3, 1, 1, "诸葛连弩", wpn(1, true)],
  [3, 2, 2, "闪", K_SHAN],
  [3, 3, 1, "闪", K_SHAN], [3, 3, 1, "顺手牵羊", K_SHUN],
  [3, 4, 1, "闪", K_SHAN], [3, 4, 1, "顺手牵羊", K_SHUN],
  [3, 5, 1, "闪", K_SHAN], [3, 5, 1, "贯石斧", wpn(3)],
  [3, 6, 2, "闪", K_SHAN], [3, 7, 2, "闪", K_SHAN], [3, 8, 2, "闪", K_SHAN],
  [3, 9, 1, "闪", K_SHAN], [3, 9, 1, "杀", K_SHA],
  [3, 10, 1, "闪", K_SHAN], [3, 10, 1, "杀", K_SHA],
  [3, 11, 2, "闪", K_SHAN],
  [3, 12, 1, "桃", K_TAO], [3, 12, 1, "方天画戟", wpn(4)],
  [3, 13, 1, "杀", K_SHA], [3, 13, 1, "紫骍-1", M_OUT],
  // 4张王牌 EX 补齐两副108张扑克
  [0, 14, 1, "寒冰剑(EX小王)", wpn(2)],
  [2, 14, 1, "仁王盾(EX小王)", arm(2)],
  [1, 15, 1, "闪电(EX大王)", K_SHANDIAN],
  [3, 15, 1, "无懈可击(EX大王)", K_WX],
];

const rawCards: CardDef[] = TABLE.map(([suit, rnk, cnt, name, attrOrFn]) => {
  const prefix = rnk <= 13 ? `${SUITS[suit]}${RANKS[rnk]}` : SUITS[suit];
  const attrs = typeof attrOrFn === "function" ? attrOrFn(suit) : attrOrFn;
  return Card.def({ label: `${prefix}·${name}`, group: suit, rank: rnk, coords: [rnk, -1], attrs, count: cnt });
});

// Global register layout (0..15, zero clobbering across nested FrameStack CALL/RET)
const G_OWNER = 0, G_SKIP = 1, G_CARD = 2, G_TGT = 3, G_SUB = 4;
const G_ATK = 5, G_VIC = 6, G_SCARD = 7, G_DSRC = 8, G_DDELTA = 9;
const G_ITER = 10, G_REM = 11, G_RES_S = 12, G_RES_N = 13, G_SYNC = 14, G_TMP = 15;

const setG = (id: string, dst: number, lhs: ReturnType<typeof Op.const>, nextBlock: string): BlockSpec =>
  Block.keeperOp(id, { op: { AluCompute: { dst: Dest.global(dst), op: "Add", lhs, rhs: Op.const(0) } }, nextBlock });

const promptTag = (id: string, seatReg: number, tagOp: ReturnType<typeof Op.const>, nextBlock: string): BlockSpec =>
  Block.playerYield(id, {
    schedule: { Single: Seat.fromVar(seatReg) },
    domain: {
      BoxItemTarget: {
        from_box: Box.seatSlot(0, Seat.fromVar(seatReg)),
        to_box: Box.global(1),
        vis: "PublicAll",
        allow_pass: true,
        dynamic_attr_filter: [3, tagOp],
        out_card_var: Dest.global(G_TMP),
      },
    },
    nextBlock,
  });

export default defineProgram({
  title: "无武将双副扑克版《三国杀》(108张原版花色点数映射 · 5人主忠反内 · 纯7-Block RISC/FrameStack控制流 · 零特化内核算子)",
  seats: 5,
  maxStepsGuard: 2400,
  cards: Card.reindex(rawCards),
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({ initial: 0, ante: 0, allowNegative: true, multCap: 64 }),
  setup: Zone.setup({
    perSeat: 4,
    initialActor: "Random",
    boxes: [
      Box.declPerSeat(1, { sites: 6, ordered: false, visExist: "PublicAll", visIdentity: "PublicAll" }),
    ],
  }),
  blocks: [
    Flows.assignShuffledRoles("init_roles", {
      pivotPublic: true,
      roleGroups: [0, 0, 1, 1, 2],
      pivotInitSeatRegs: [[0, 5], [1, 5], [2, 1]],
      otherInitSeatRegs: [[0, 4], [1, 4], [2, 1]],
      nextBlock: "init_owner",
    }),
    setG("init_owner", G_OWNER, Op.seatIndex(Seat.pivot()), "turn_head"),

    // === Turn Lifecycle: Alive check -> Delayed Site 5 & 4 Judges -> Draw 2 -> Active Play -> Excess Discard ===
    Block.guardJump("turn_head", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_OWNER)), Op.const(0)), thenBlock: "turn_reset", elseBlock: "turn_adv" }),
    Block.keeperOp("turn_reset", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_OWNER) }, reg: 6, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "turn_clr_skip" }),
    setG("turn_clr_skip", G_SKIP, Op.const(0), "chk_ltng"),

    // Delayed Site 5 (`闪电`: ♠ 2..9 deals -3 damage, else passes to next seat with empty site 5)
    Block.guardJump("chk_ltng", { cond: Guard.boxSiteOccupied(Box.seatSlot(1, Seat.fromVar(G_OWNER)), Op.const(5)), thenBlock: "ltng_flip", elseBlock: "chk_indul" }),
    Block.randomOp("ltng_flip", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.global(1), recycle_from_box: Box.global(1), count: Op.const(1), vis: "PublicAll", out_last_type_var: Dest.global(G_TMP) } }, nextBlock: "ltng_suit" }),
    Block.guardJump("ltng_suit", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_TMP, 4), Op.const(0)), thenBlock: "ltng_lo", elseBlock: "ltng_pass_init" }),
    Block.guardJump("ltng_lo", { cond: Guard.cmpVars("Ge", Op.cardAttr(G_TMP, 5), Op.const(2)), thenBlock: "ltng_hi", elseBlock: "ltng_pass_init" }),
    Block.guardJump("ltng_hi", { cond: Guard.cmpVars("Le", Op.cardAttr(G_TMP, 5), Op.const(9)), thenBlock: "ltng_boom", elseBlock: "ltng_pass_init" }),
    Block.keeperOp("ltng_boom", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_OWNER)), to_box: Box.global(1), from_site: Site.exact(5), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "ltng_dsrc" }),
    setG("ltng_dsrc", G_DSRC, Op.global(G_OWNER), "ltng_dvic"),
    setG("ltng_dvic", G_VIC, Op.global(G_OWNER), "ltng_ddel"),
    setG("ltng_ddel", G_DDELTA, Op.const(-3), "ltng_dcall"),
    Block.callSub("ltng_dcall", { targetBlock: "dmg_entry", returnBlock: "ltng_alive" }),
    Block.guardJump("ltng_alive", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_OWNER)), Op.const(0)), thenBlock: "chk_indul", elseBlock: "turn_adv" }),
    setG("ltng_pass_init", G_ITER, Op.nextActiveSeat(Seat.fromVar(G_OWNER)), "ltng_pass_chk"),
    Block.guardJump("ltng_pass_chk", { cond: Guard.boxSiteOccupied(Box.seatSlot(1, Seat.fromVar(G_ITER)), Op.const(5)), thenBlock: "ltng_pass_nxt", elseBlock: "ltng_move" }),
    setG("ltng_pass_nxt", G_ITER, Op.nextActiveSeat(Seat.fromVar(G_ITER)), "ltng_pass_same"),
    Block.guardJump("ltng_pass_same", { cond: Guard.cmpVars("Eq", Op.global(G_ITER), Op.global(G_OWNER)), thenBlock: "chk_indul", elseBlock: "ltng_pass_chk" }),
    Block.keeperOp("ltng_move", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_OWNER)), to_box: Box.seatSlot(1, Seat.fromVar(G_ITER)), from_site: Site.exact(5), to_site: Site.exact(5), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "chk_indul" }),

    // Delayed Site 4 (`乐不思蜀`: non-♥ sets `G_SKIP = 1`, always discarded)
    Block.guardJump("chk_indul", { cond: Guard.boxSiteOccupied(Box.seatSlot(1, Seat.fromVar(G_OWNER)), Op.const(4)), thenBlock: "indul_flip", elseBlock: "turn_draw" }),
    Block.randomOp("indul_flip", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.global(1), recycle_from_box: Box.global(1), count: Op.const(1), vis: "PublicAll", out_last_type_var: Dest.global(G_TMP) } }, nextBlock: "indul_disc" }),
    Block.keeperOp("indul_disc", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_OWNER)), to_box: Box.global(1), from_site: Site.exact(4), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "indul_chk" }),
    Block.guardJump("indul_chk", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_TMP, 4), Op.const(1)), thenBlock: "turn_draw", elseBlock: "indul_skip" }),
    setG("indul_skip", G_SKIP, Op.const(1), "turn_draw"),

    // Draw 2 cards & enter Active Play (unless `G_SKIP == 1`)
    Block.randomOp("turn_draw", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)), recycle_from_box: Box.global(1), count: Op.const(2), vis: "OwnerOnly" } }, nextBlock: "chk_skip" }),
    Block.guardJump("chk_skip", { cond: Guard.cmpVars("Ne", Op.global(G_SKIP), Op.const(0)), thenBlock: "disc_chk", elseBlock: "play_loop" }),

    // === Active Play Phase (`BoxItemTarget` relational query over `attrs` & active ring distance) ===
    Block.guardJump("play_loop", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_OWNER)), Op.const(0)), thenBlock: "play_yield", elseBlock: "turn_adv" }),
    Block.playerYield("play_yield", {
      schedule: { Single: Seat.fromVar(G_OWNER) },
      domain: {
        BoxItemTarget: {
          from_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)),
          to_box: Box.global(1),
          vis: "PublicAll",
          allow_pass: true,
          out_card_var: Dest.global(G_CARD),
          out_target_var: Dest.global(G_TGT),
          out_subtarget_var: Dest.global(G_SUB),
          filters: [
            { match_attr0: 1, actor_reg_lt_const: [6, 1], bypass_nonzero_reg: 7, target_scope: "OtherActive", dist_limit: { MaxActorSeatVar: 2 }, dist_out_mod_reg: 4, dist_in_mod_reg: 5 },
            { match_attr0: 2, actor_reg_lt_reg: [0, 1], target_scope: "SelfSeat" },
            { match_attr0: 3, target_scope: "SelfSeat", install_to_target_public_site_attr1: true },
            { match_attr0: 4, target_scope: "SelfSeat" },
            { match_attr0: 5, target_scope: "OtherActiveNonEmpty" },
            { match_attr0: 6, target_scope: "OtherActiveNonEmpty", dist_limit: { MaxConst: 1 }, dist_out_mod_reg: 4, dist_in_mod_reg: 5 },
            { match_attr0: 7, target_scope: "OtherActive" },
            { match_attr0: 8, target_scope: "SelfSeat" },
            { match_attr0: 9, target_scope: "SelfSeat" },
            { match_attr0: 10, target_scope: "SelfSeat" },
            { match_attr0: 11, target_scope: { OtherActiveWithPublicSite: { site: 0, occupied: true, require_subtarget_within_reg: 2 } }, dist_out_mod_reg: 4, dist_in_mod_reg: 5 },
            { match_attr0: 12, target_scope: { EmptyPublicSiteFromAttr1: { self_only: false } }, install_to_target_public_site_attr1: true },
            { match_attr0: 13, target_scope: { EmptyPublicSiteFromAttr1: { self_only: true } }, install_to_target_public_site_attr1: true },
          ],
        },
      },
      nextBlock: "play_chk_pass",
    }),
    Block.guardJump("play_chk_pass", { cond: Guard.cmpVars("Lt", Op.global(G_CARD), Op.const(0)), thenBlock: "disc_chk", elseBlock: "play_disp" }),
    Flows.switchVar("play_disp", Op.cardAttr(G_CARD, 0), [
      [1, "do_strike"],
      [2, "do_heal"],
      [3, "do_equip"],
      [4, "do_scroll"],
      [5, "do_scroll"],
      [6, "do_scroll"],
      [7, "do_scroll"],
      [8, "do_scroll"],
      [9, "do_scroll"],
      [10, "do_scroll"],
      [11, "do_scroll"],
    ], "play_loop"),

    // Cat 3: Equip installed into `SeatSlot(1, owner)[site = attrs[1]]` -> sync persistent regs
    setG("do_equip", G_SYNC, Op.global(G_OWNER), "do_equip_call"),
    Block.callSub("do_equip_call", { targetBlock: "sync_entry", returnBlock: "play_loop" }),

    // Cat 2: Self Heal +1 capped at `seat_regs[owner][1]`
    Block.keeperOp("do_heal", { op: { AluCompute: { dst: Dest.global(G_TMP), op: "Add", lhs: Op.seat(Seat.fromVar(G_OWNER), 0), rhs: Op.const(1) } }, nextBlock: "do_heal_cap" }),
    Block.keeperOp("do_heal_cap", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_OWNER) }, 0), op: "Min", lhs: Op.global(G_TMP), rhs: Op.seat(Seat.fromVar(G_OWNER), 1) } }, nextBlock: "play_loop" }),

    // Cat 1: Limited Strike
    Block.keeperOp("do_strike", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_OWNER) }, reg: 6, val: 1, add: true, vis: "PublicAll" } }, nextBlock: "do_strike_a" }),
    setG("do_strike_a", G_ATK, Op.global(G_OWNER), "do_strike_v"),
    setG("do_strike_v", G_VIC, Op.global(G_TGT), "do_strike_c"),
    setG("do_strike_c", G_SCARD, Op.global(G_CARD), "do_strike_call"),
    Block.callSub("do_strike_call", { targetBlock: "strike_entry", returnBlock: "play_loop" }),

    // Cat 4..11: Scroll Counter Window (`无懈可击` `resp_tag == 13`) -> Dispatch Scroll Effect
    Block.callSub("do_scroll", { targetBlock: "cnt_entry", returnBlock: "do_scroll_chk" }),
    Block.guardJump("do_scroll_chk", { cond: Guard.cmpVars("Ne", Op.global(G_RES_N), Op.const(0)), thenBlock: "play_loop", elseBlock: "scroll_disp" }),
    Flows.switchVar("scroll_disp", Op.cardAttr(G_CARD, 0), [
      [4, "sc_draw2"],
      [5, "sc_destroy"],
      [6, "sc_steal"],
      [7, "sc_duel"],
      [8, "sc_aoe"],
      [9, "sc_heal_all"],
      [10, "sc_draft"],
      [11, "sc_jiedao"],
    ], "play_loop"),

    // Cat 4: Draw 2
    Block.randomOp("sc_draw2", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)), recycle_from_box: Box.global(1), count: Op.const(2), vis: "OwnerOnly" } }, nextBlock: "play_loop" }),

    // Cat 5: Destroy 1 item from target (prefer public equip/delayed slot, else random hand card)
    Block.guardJump("sc_destroy", { cond: Guard.cmpVars("Gt", Op.boxCount(Box.seatSlot(1, Seat.fromVar(G_TGT))), Op.const(0)), thenBlock: "sc_des_pub", elseBlock: "sc_des_hand" }),
    Block.keeperOp("sc_des_pub", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_TGT)), to_box: Box.global(1), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "sc_des_sync" }),
    setG("sc_des_sync", G_SYNC, Op.global(G_TGT), "sc_des_scall"),
    Block.callSub("sc_des_scall", { targetBlock: "sync_entry", returnBlock: "play_loop" }),
    Block.randomOp("sc_des_hand", { op: { DrawBox: { from_box: Box.seatSlot(0, Seat.fromVar(G_TGT)), to_box: Box.global(1), count: Op.const(1), vis: "PublicAll" } }, nextBlock: "play_loop" }),

    // Cat 6: Steal 1 item from target (dist <= 1) into owner's hand
    Block.guardJump("sc_steal", { cond: Guard.cmpVars("Gt", Op.boxCount(Box.seatSlot(1, Seat.fromVar(G_TGT))), Op.const(0)), thenBlock: "sc_stl_pub", elseBlock: "sc_stl_hand" }),
    Block.keeperOp("sc_stl_pub", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_TGT)), to_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)), ring_offset: null, max_items: Count.fixed(1), vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "sc_stl_sync" }),
    setG("sc_stl_sync", G_SYNC, Op.global(G_TGT), "sc_stl_scall"),
    Block.callSub("sc_stl_scall", { targetBlock: "sync_entry", returnBlock: "play_loop" }),
    Block.randomOp("sc_stl_hand", { op: { DrawBox: { from_box: Box.seatSlot(0, Seat.fromVar(G_TGT)), to_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)), count: Op.const(1), vis: "OwnerOnly" } }, nextBlock: "play_loop" }),

    // Cat 7: Duel (`决斗`: alternating Strike `tag=14` prompts between `G_TGT` and `G_OWNER`)
    setG("sc_duel", G_ATK, Op.global(G_OWNER), "duel_init_v"),
    setG("duel_init_v", G_VIC, Op.global(G_TGT), "duel_chk"),
    Block.guardJump("duel_chk", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_VIC)), 3, 14), Op.const(0)), thenBlock: "duel_ask", elseBlock: "duel_hit" }),
    promptTag("duel_ask", G_VIC, Op.const(14), "duel_ans"),
    Block.guardJump("duel_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "duel_swap", elseBlock: "duel_hit" }),
    setG("duel_swap", G_TMP, Op.global(G_ATK), "duel_sw2"),
    setG("duel_sw2", G_ATK, Op.global(G_VIC), "duel_sw3"),
    setG("duel_sw3", G_VIC, Op.global(G_TMP), "duel_chk"),
    setG("duel_hit", G_DSRC, Op.global(G_ATK), "duel_hdel"),
    setG("duel_hdel", G_DDELTA, Op.const(-1), "duel_hcall"),
    Block.callSub("duel_hcall", { targetBlock: "dmg_entry", returnBlock: "play_loop" }),

    // Cat 8: Broadcast AoE (`南蛮入侵` tag=14 / `万箭齐发` tag=11) over other active seats
    setG("sc_aoe", G_ITER, Op.nextActiveSeat(Seat.fromVar(G_OWNER)), "aoe_loop"),
    Block.guardJump("aoe_loop", { cond: Guard.cmpVars("Eq", Op.global(G_ITER), Op.global(G_OWNER)), thenBlock: "play_loop", elseBlock: "aoe_act_chk" }),
    Block.guardJump("aoe_act_chk", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_ITER)), Op.const(0)), thenBlock: "aoe_tag_chk", elseBlock: "aoe_step" }),
    Block.guardJump("aoe_tag_chk", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_CARD, 1), Op.const(14)), thenBlock: "aoe_has14", elseBlock: "aoe_has11" }),
    Block.guardJump("aoe_has14", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_ITER)), 3, 14), Op.const(0)), thenBlock: "aoe_ask", elseBlock: "aoe_hit" }),
    Block.guardJump("aoe_has11", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_ITER)), 3, 11), Op.const(0)), thenBlock: "aoe_ask", elseBlock: "aoe_hit" }),
    promptTag("aoe_ask", G_ITER, Op.cardAttr(G_CARD, 1), "aoe_ans"),
    Block.guardJump("aoe_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "aoe_step", elseBlock: "aoe_hit" }),
    setG("aoe_hit", G_DSRC, Op.global(G_OWNER), "aoe_hvic"),
    setG("aoe_hvic", G_VIC, Op.global(G_ITER), "aoe_hdel"),
    setG("aoe_hdel", G_DDELTA, Op.const(-1), "aoe_hcall"),
    Block.callSub("aoe_hcall", { targetBlock: "dmg_entry", returnBlock: "aoe_step" }),
    Block.keeperOp("aoe_step", { op: { AluCompute: { dst: Dest.global(G_ITER), op: "Mod", lhs: Op.global(G_ITER), rhs: Op.numSeats() } }, nextBlock: "aoe_inc" }),
    Block.keeperOp("aoe_inc", { op: { AluCompute: { dst: Dest.global(G_ITER), op: "Add", lhs: Op.global(G_ITER), rhs: Op.const(1) } }, nextBlock: "aoe_mod" }),
    Block.keeperOp("aoe_mod", { op: { AluCompute: { dst: Dest.global(G_ITER), op: "Mod", lhs: Op.global(G_ITER), rhs: Op.numSeats() } }, nextBlock: "aoe_loop" }),

    // Cat 9: Broadcast Heal (`桃园结义`: +1 HP capped at MaxHP for all active seats)
    setG("sc_heal_all", G_ITER, Op.const(0), "ha_loop"),
    Block.guardJump("ha_loop", { cond: Guard.cmpVars("Ge", Op.global(G_ITER), Op.numSeats()), thenBlock: "play_loop", elseBlock: "ha_act" }),
    Block.guardJump("ha_act", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_ITER)), Op.const(0)), thenBlock: "ha_add", elseBlock: "ha_nxt" }),
    Block.keeperOp("ha_add", { op: { AluCompute: { dst: Dest.global(G_TMP), op: "Add", lhs: Op.seat(Seat.fromVar(G_ITER), 0), rhs: Op.const(1) } }, nextBlock: "ha_cap" }),
    Block.keeperOp("ha_cap", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_ITER) }, 0), op: "Min", lhs: Op.global(G_TMP), rhs: Op.seat(Seat.fromVar(G_ITER), 1) } }, nextBlock: "ha_nxt" }),
    Block.keeperOp("ha_nxt", { op: { SetGlobalVar: { reg: G_ITER, val: 1, add: true, vis: "PublicAll" } }, nextBlock: "ha_loop" }),

    // Cat 10: Reveal & Draft (`五谷丰登`: reveal `ActiveSeatCount` cards to Staging, each active seat picks 1)
    Block.randomOp("sc_draft", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.global(4), recycle_from_box: Box.global(1), count: Op.activeSeatCount(), vis: "PublicAll" } }, nextBlock: "dr_init" }),
    setG("dr_init", G_ITER, Op.global(G_OWNER), "dr_cnt"),
    setG("dr_cnt", G_REM, Op.numSeats(), "dr_loop"),
    Block.guardJump("dr_loop", { cond: Guard.cmpVars("Le", Op.global(G_REM), Op.const(0)), thenBlock: "dr_clean", elseBlock: "dr_has_cards" }),
    Block.guardJump("dr_has_cards", { cond: Guard.cmpVars("Le", Op.boxCount(Box.global(4)), Op.const(0)), thenBlock: "dr_clean", elseBlock: "dr_act" }),
    Block.guardJump("dr_act", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_ITER)), Op.const(0)), thenBlock: "dr_pick", elseBlock: "dr_nxt" }),
    Block.playerYield("dr_pick", {
      schedule: { Single: Seat.fromVar(G_ITER) },
      domain: {
        BoxItemTarget: {
          from_box: Box.global(4),
          to_box: Box.seatSlot(0, Seat.fromVar(G_ITER)),
          vis: "PublicAll",
          allow_pass: false,
          dynamic_attr_filter: [0, Op.const(-1)],
          out_card_var: Dest.global(G_TMP),
        },
      },
      nextBlock: "dr_nxt",
    }),
    Block.keeperOp("dr_nxt", { op: { SetGlobalVar: { reg: G_REM, val: -1, add: true, vis: "PublicAll" } }, nextBlock: "dr_inc" }),
    Block.keeperOp("dr_inc", { op: { AluCompute: { dst: Dest.global(G_ITER), op: "Add", lhs: Op.global(G_ITER), rhs: Op.const(1) } }, nextBlock: "dr_mod" }),
    Block.keeperOp("dr_mod", { op: { AluCompute: { dst: Dest.global(G_ITER), op: "Mod", lhs: Op.global(G_ITER), rhs: Op.numSeats() } }, nextBlock: "dr_loop" }),
    Block.keeperOp("dr_clean", { op: { MoveBox: { from_box: Box.global(4), to_box: Box.global(1), ring_offset: null, max_items: null, vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "play_loop" }),

    // Cat 11: Delegate Weapon Strike (`借刀杀人`: `G_TGT` plays Strike on `G_SUB`, else hands `site 0` weapon to `G_OWNER`)
    Block.guardJump("sc_jiedao", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_TGT)), 3, 14), Op.const(0)), thenBlock: "jd_ask", elseBlock: "jd_take" }),
    promptTag("jd_ask", G_TGT, Op.const(14), "jd_ans"),
    Block.guardJump("jd_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "jd_strike", elseBlock: "jd_take" }),
    setG("jd_strike", G_ATK, Op.global(G_TGT), "jd_sv"),
    setG("jd_sv", G_VIC, Op.global(G_SUB), "jd_sc"),
    setG("jd_sc", G_SCARD, Op.global(G_TMP), "jd_scall"),
    Block.callSub("jd_scall", { targetBlock: "strike_entry", returnBlock: "play_loop" }),
    Block.keeperOp("jd_take", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_TGT)), to_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)), from_site: Site.exact(0), ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "jd_sync" }),
    setG("jd_sync", G_SYNC, Op.global(G_TGT), "jd_sync_call"),
    Block.callSub("jd_sync_call", { targetBlock: "sync_entry", returnBlock: "play_loop" }),

    // === End-of-Turn Discard Loop (`BoxCount(Hand[owner]) > max(0, HP[owner])`) ===
    Block.keeperOp("disc_chk", { op: { AluCompute: { dst: Dest.global(G_TMP), op: "Max", lhs: Op.seat(Seat.fromVar(G_OWNER), 0), rhs: Op.const(0) } }, nextBlock: "disc_cmp" }),
    Block.guardJump("disc_cmp", { cond: Guard.cmpVars("Gt", Op.boxCount(Box.seatSlot(0, Seat.fromVar(G_OWNER))), Op.global(G_TMP)), thenBlock: "disc_yield", elseBlock: "turn_adv" }),
    Block.playerYield("disc_yield", {
      schedule: { Single: Seat.fromVar(G_OWNER) },
      domain: {
        BoxItemTarget: {
          from_box: Box.seatSlot(0, Seat.fromVar(G_OWNER)),
          to_box: Box.global(1),
          vis: "PublicAll",
          allow_pass: false,
          dynamic_attr_filter: [0, Op.const(-1)],
          out_card_var: Dest.global(G_TMP),
        },
      },
      nextBlock: "disc_chk",
    }),
    setG("turn_adv", G_OWNER, Op.nextActiveSeat(Seat.fromVar(G_OWNER)), "turn_head"),

    // === Subroutine 1: `@sync_equips` (Syncs `seat_regs[G_SYNC][2..5, 7]` from `SeatSlot(1)[sites 0..3]`) ===
    Block.keeperOp("sync_entry", { op: { QuerySitePiece: { box_addr: Box.seatSlot(1, Seat.fromVar(G_SYNC)), site: Op.const(0), out_type_var: Dest.global(G_TMP) } }, nextBlock: "sync_s0" }),
    Block.guardJump("sync_s0", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "sync_s0_hit", elseBlock: "sync_s0_clr" }),
    Block.keeperOp("sync_s0_hit", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_SYNC) }, 2), op: "Add", lhs: Op.cardAttr(G_TMP, 2), rhs: Op.const(0) } }, nextBlock: "sync_s0_u" }),
    Block.keeperOp("sync_s0_u", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_SYNC) }, 7), op: "Add", lhs: Op.cardAttr(G_TMP, 3), rhs: Op.const(0) } }, nextBlock: "sync_q1" }),
    Block.keeperOp("sync_s0_clr", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_SYNC) }, reg: 2, val: 1, add: false, vis: "PublicAll" } }, nextBlock: "sync_s0_uclr" }),
    Block.keeperOp("sync_s0_uclr", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_SYNC) }, reg: 7, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "sync_q1" }),

    Block.keeperOp("sync_q1", { op: { QuerySitePiece: { box_addr: Box.seatSlot(1, Seat.fromVar(G_SYNC)), site: Op.const(1), out_type_var: Dest.global(G_TMP) } }, nextBlock: "sync_s1" }),
    Block.guardJump("sync_s1", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "sync_s1_hit", elseBlock: "sync_s1_clr" }),
    Block.keeperOp("sync_s1_hit", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_SYNC) }, 3), op: "Add", lhs: Op.cardAttr(G_TMP, 2), rhs: Op.const(0) } }, nextBlock: "sync_q2" }),
    Block.keeperOp("sync_s1_clr", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_SYNC) }, reg: 3, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "sync_q2" }),

    Block.keeperOp("sync_q2", { op: { QuerySitePiece: { box_addr: Box.seatSlot(1, Seat.fromVar(G_SYNC)), site: Op.const(2), out_type_var: Dest.global(G_TMP) } }, nextBlock: "sync_s2" }),
    Block.guardJump("sync_s2", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "sync_s2_hit", elseBlock: "sync_s2_clr" }),
    Block.keeperOp("sync_s2_hit", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_SYNC) }, 4), op: "Add", lhs: Op.cardAttr(G_TMP, 2), rhs: Op.const(0) } }, nextBlock: "sync_q3" }),
    Block.keeperOp("sync_s2_clr", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_SYNC) }, reg: 4, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "sync_q3" }),

    Block.keeperOp("sync_q3", { op: { QuerySitePiece: { box_addr: Box.seatSlot(1, Seat.fromVar(G_SYNC)), site: Op.const(3), out_type_var: Dest.global(G_TMP) } }, nextBlock: "sync_s3" }),
    Block.guardJump("sync_s3", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "sync_s3_hit", elseBlock: "sync_s3_clr" }),
    Block.keeperOp("sync_s3_hit", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_SYNC) }, 5), op: "Add", lhs: Op.cardAttr(G_TMP, 2), rhs: Op.const(0) } }, nextBlock: "sync_ret" }),
    Block.keeperOp("sync_s3_clr", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_SYNC) }, reg: 5, val: 0, add: false, vis: "PublicAll" } }, nextBlock: "sync_ret" }),
    Block.retSub("sync_ret"),

    // === Subroutine 2: `@cnt_entry` (Counter Window for `无懈可击` `resp_tag == 13`, sets `G_RES_N = 1` if canceled) ===
    setG("cnt_entry", G_RES_N, Op.const(0), "cnt_s0"),
    setG("cnt_s0", G_RES_S, Op.global(G_OWNER), "cnt_n0"),
    setG("cnt_n0", G_REM, Op.numSeats(), "cnt_loop"),
    Block.guardJump("cnt_loop", { cond: Guard.cmpVars("Le", Op.global(G_REM), Op.const(0)), thenBlock: "cnt_ret", elseBlock: "cnt_act" }),
    Block.guardJump("cnt_act", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_RES_S)), Op.const(0)), thenBlock: "cnt_has", elseBlock: "cnt_step" }),
    Block.guardJump("cnt_has", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_RES_S)), 3, 13), Op.const(0)), thenBlock: "cnt_ask", elseBlock: "cnt_step" }),
    promptTag("cnt_ask", G_RES_S, Op.const(13), "cnt_ans"),
    Block.guardJump("cnt_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "cnt_hit", elseBlock: "cnt_step" }),
    setG("cnt_hit", G_RES_N, Op.const(1), "cnt_ret"),
    Block.keeperOp("cnt_step", { op: { SetGlobalVar: { reg: G_REM, val: -1, add: true, vis: "PublicAll" } }, nextBlock: "cnt_inc" }),
    Block.keeperOp("cnt_inc", { op: { AluCompute: { dst: Dest.global(G_RES_S), op: "Add", lhs: Op.global(G_RES_S), rhs: Op.const(1) } }, nextBlock: "cnt_mod" }),
    Block.keeperOp("cnt_mod", { op: { AluCompute: { dst: Dest.global(G_RES_S), op: "Mod", lhs: Op.global(G_RES_S), rhs: Op.numSeats() } }, nextBlock: "cnt_loop" }),
    Block.retSub("cnt_ret"),

    // === Subroutine 3: `@strike_entry` (Armor checks: Renwang Shield `mode==2`, Eight Trigrams `mode==1`, Dodge `tag=11`) ===
    Block.guardJump("strike_entry", { cond: Guard.cmpVars("Eq", Op.seat(Seat.fromVar(G_VIC), 3), Op.const(2)), thenBlock: "st_renwang", elseBlock: "st_chk_bagua" }),
    Block.guardJump("st_renwang", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_SCARD, 1), Op.const(1)), thenBlock: "st_ret", elseBlock: "st_ask_dodge" }),
    Block.guardJump("st_chk_bagua", { cond: Guard.cmpVars("Eq", Op.seat(Seat.fromVar(G_VIC), 3), Op.const(1)), thenBlock: "st_bagua_flip", elseBlock: "st_ask_dodge" }),
    Block.randomOp("st_bagua_flip", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.global(1), recycle_from_box: Box.global(1), count: Op.const(1), vis: "PublicAll", out_last_type_var: Dest.global(G_TMP) } }, nextBlock: "st_bg_h" }),
    Block.guardJump("st_bg_h", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_TMP, 4), Op.const(1)), thenBlock: "st_ret", elseBlock: "st_bg_d" }),
    Block.guardJump("st_bg_d", { cond: Guard.cmpVars("Eq", Op.cardAttr(G_TMP, 4), Op.const(3)), thenBlock: "st_ret", elseBlock: "st_ask_dodge" }),
    Block.guardJump("st_ask_dodge", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_VIC)), 3, 11), Op.const(0)), thenBlock: "st_dodge_y", elseBlock: "st_hit" }),
    promptTag("st_dodge_y", G_VIC, Op.const(11), "st_dodge_ans"),
    Block.guardJump("st_dodge_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "st_ret", elseBlock: "st_hit" }),
    setG("st_hit", G_DSRC, Op.global(G_ATK), "st_hdel"),
    setG("st_hdel", G_DDELTA, Op.const(-1), "st_hcall"),
    Block.callSub("st_hcall", { targetBlock: "dmg_entry", returnBlock: "st_ret" }),
    Block.retSub("st_ret"),

    // === Subroutine 4: `@dmg_entry` (HP delta -> Dying Rescue `tag=12` -> Elimination -> 3-Faction Victory -> Rebel Bounty / Lord Loyalist Wipe) ===
    Block.keeperOp("dmg_entry", { op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fromVar(G_VIC) }, 0), op: "Add", lhs: Op.seat(Seat.fromVar(G_VIC), 0), rhs: Op.global(G_DDELTA) } }, nextBlock: "dmg_chk_alive" }),
    Block.guardJump("dmg_chk_alive", { cond: Guard.cmpVars("Gt", Op.seat(Seat.fromVar(G_VIC), 0), Op.const(0)), thenBlock: "dmg_ret", elseBlock: "dying_init_s" }),
    setG("dying_init_s", G_RES_S, Op.global(G_OWNER), "dying_init_n"),
    setG("dying_init_n", G_RES_N, Op.numSeats(), "dying_loop"),
    Block.guardJump("dying_loop", { cond: Guard.cmpVars("Le", Op.global(G_RES_N), Op.const(0)), thenBlock: "elim_do", elseBlock: "dying_act" }),
    Block.guardJump("dying_act", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_RES_S)), Op.const(0)), thenBlock: "dying_has", elseBlock: "dying_nxt" }),
    Block.guardJump("dying_has", { cond: Guard.cmpVars("Gt", Op.boxHasAttrCol(Box.seatSlot(0, Seat.fromVar(G_RES_S)), 3, 12), Op.const(0)), thenBlock: "dying_ask", elseBlock: "dying_nxt" }),
    promptTag("dying_ask", G_RES_S, Op.const(12), "dying_ans"),
    Block.guardJump("dying_ans", { cond: Guard.cmpVars("Ge", Op.global(G_TMP), Op.const(0)), thenBlock: "dying_heal", elseBlock: "dying_nxt" }),
    Block.keeperOp("dying_heal", { op: { SetSeatVar: { target: { OneSeat: Seat.fromVar(G_VIC) }, reg: 0, val: 1, add: true, vis: "PublicAll" } }, nextBlock: "dying_saved" }),
    Block.guardJump("dying_saved", { cond: Guard.cmpVars("Gt", Op.seat(Seat.fromVar(G_VIC), 0), Op.const(0)), thenBlock: "dmg_ret", elseBlock: "dying_has" }),
    Block.keeperOp("dying_nxt", { op: { SetGlobalVar: { reg: G_RES_N, val: -1, add: true, vis: "PublicAll" } }, nextBlock: "dying_inc" }),
    Block.keeperOp("dying_inc", { op: { AluCompute: { dst: Dest.global(G_RES_S), op: "Add", lhs: Op.global(G_RES_S), rhs: Op.const(1) } }, nextBlock: "dying_mod" }),
    Block.keeperOp("dying_mod", { op: { AluCompute: { dst: Dest.global(G_RES_S), op: "Mod", lhs: Op.global(G_RES_S), rhs: Op.numSeats() } }, nextBlock: "dying_loop" }),

    // Elimination & card discard
    Block.keeperOp("elim_do", { op: { EliminateSeat: { seat: Seat.fromVar(G_VIC) } }, nextBlock: "elim_dh" }),
    Block.keeperOp("elim_dh", { op: { MoveBox: { from_box: Box.seatSlot(0, Seat.fromVar(G_VIC)), to_box: Box.global(1), ring_offset: null, max_items: null, vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "elim_dp" }),
    Block.keeperOp("elim_dp", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.fromVar(G_VIC)), to_box: Box.global(1), ring_offset: null, max_items: null, vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "vic_chk_piv" }),

    // 3-Faction Victory Check (Lord/Loyalist = 0, Rebel = 1, Renegade = 2)
    Block.guardJump("vic_chk_piv", { cond: Guard.cmpVars("Eq", Op.isSeatActive(Seat.pivot()), Op.const(0)), thenBlock: "vic_piv_dead", elseBlock: "vic_piv_alive" }),
    Block.guardJump("vic_piv_dead", { cond: Guard.cmpVars("Eq", Op.activeSeatCount(), Op.const(1)), thenBlock: "vic_chk_ren", elseBlock: "vic_win_1" }),
    Block.guardJump("vic_chk_ren", { cond: Guard.cmpVars("Eq", Op.activeGroupCount(2), Op.const(1)), thenBlock: "vic_win_2", elseBlock: "vic_win_1" }),
    Block.guardJump("vic_piv_alive", { cond: Guard.cmpVars("Eq", Op.activeGroupCount(1), Op.const(0)), thenBlock: "vic_chk_no_ren", elseBlock: "bounty_chk" }),
    Block.guardJump("vic_chk_no_ren", { cond: Guard.cmpVars("Eq", Op.activeGroupCount(2), Op.const(0)), thenBlock: "vic_win_0", elseBlock: "bounty_chk" }),

    setG("vic_win_0", G_TMP, Op.const(0), "vic_settle"),
    setG("vic_win_1", G_TMP, Op.const(1), "vic_settle"),
    setG("vic_win_2", G_TMP, Op.const(2), "vic_settle"),
    Block.keeperOp("vic_settle", { op: { SettleMatrix: { rule: Transfers.winningGroupZeroSum(Op.global(G_TMP), 30) } }, nextBlock: "vic_term" }),
    Block.keeperOp("vic_term", { op: { SetTerminal: { winning_group_var: Op.global(G_TMP) } }, nextBlock: "HALT" }),

    // Rebel 3-card bounty & Lord killing Loyalist wipe penalty (100% external TypeScript rules!)
    Block.guardJump("bounty_chk", { cond: Guard.cmpVars("Ne", Op.isSeatActive(Seat.fromVar(G_DSRC)), Op.const(0)), thenBlock: "bounty_neq", elseBlock: "dmg_ret" }),
    Block.guardJump("bounty_neq", { cond: Guard.cmpVars("Ne", Op.global(G_DSRC), Op.global(G_VIC)), thenBlock: "bounty_grp", elseBlock: "dmg_ret" }),
    Block.guardJump("bounty_grp", { cond: Guard.cmpVars("Eq", Op.partitionGroupOf(Seat.fromVar(G_VIC)), Op.const(1)), thenBlock: "bounty_draw3", elseBlock: "wipe_chk_g0" }),
    Block.randomOp("bounty_draw3", { op: { DrawBox: { from_box: Box.global(0), to_box: Box.seatSlot(0, Seat.fromVar(G_DSRC)), recycle_from_box: Box.global(1), count: Op.const(3), vis: "OwnerOnly" } }, nextBlock: "dmg_ret" }),
    Block.guardJump("wipe_chk_g0", { cond: Guard.cmpVars("Eq", Op.partitionGroupOf(Seat.fromVar(G_VIC)), Op.const(0)), thenBlock: "wipe_chk_piv", elseBlock: "dmg_ret" }),
    Block.guardJump("wipe_chk_piv", { cond: Guard.cmpVars("Eq", Op.global(G_DSRC), Op.seatIndex(Seat.pivot())), thenBlock: "wipe_dh", elseBlock: "dmg_ret" }),
    Block.keeperOp("wipe_dh", { op: { MoveBox: { from_box: Box.seatSlot(0, Seat.pivot()), to_box: Box.global(1), ring_offset: null, max_items: null, vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "wipe_dp" }),
    Block.keeperOp("wipe_dp", { op: { MoveBox: { from_box: Box.seatSlot(1, Seat.pivot()), to_box: Box.global(1), ring_offset: null, max_items: null, vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "wipe_sync" }),
    setG("wipe_sync", G_SYNC, Op.seatIndex(Seat.pivot()), "wipe_scall"),
    Block.callSub("wipe_scall", { targetBlock: "sync_entry", returnBlock: "dmg_ret" }),
    Block.retSub("dmg_ret"),
  ],
});
