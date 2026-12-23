/**
 * `stdlib/betting.ts` — Pure External Arithmetic Multi-Street Betting & Water-Level Side-Pot Standard Library.
 *
 * Proves that `Escrow` / All-In side-pot slicing requires ZERO special objects in the `unigame-vm` kernel:
 * - Multi-street betting is a reusable `FrameStack` subroutine (`CALL` / `RET`) over `PlayerYield(IntRange)` + `ALU`.
 * - Multi-player All-In main/side pots, uncalled overbet refunds, and split pots compile 100% into `ALU` water-level loops.
 */

import {
  Block,
  Dest,
  Guard,
  Op,
  Seat,
  type BlockSpec,
} from "./core";

export interface BettingVarLayout {
  /** GlobalVar holding current street high bet (`default: 8`). */
  readonly gHighBet?: number;
  /** GlobalVar holding remaining seats to act on current street (`default: 9`). */
  readonly gToAct?: number;
  /** GlobalVar scratch 0 (`need_call / water_lvl`, `default: 10`). */
  readonly gTmp0?: number;
  /** GlobalVar scratch 1 (`min_add / contrib_cnt`, `default: 11`). */
  readonly gTmp1?: number;
  /** GlobalVar scratch 2 (`chosen_add / slice_pot`, `default: 12`). */
  readonly gTmp2?: number;
  /** GlobalVar scratch 3 (`best_score`, `default: 13`). */
  readonly gTmp3?: number;
  /** GlobalVar scratch 4 (`win_cnt / share`, `default: 14`). */
  readonly gTmp4?: number;
  /** SeatVar: total chips committed across all streets (`default: 0`). */
  readonly sCommitted?: number;
  /** SeatVar: 1 if not folded, 0 if folded (`default: 1`). */
  readonly sActive?: number;
  /** SeatVar: showdown pattern score (`default: 2`). */
  readonly sScore?: number;
  /** SeatVar: chips committed in current street (`default: 3`). */
  readonly sStreetBet?: number;
  /** SeatVar: remaining unsliced commitment during water-level settlement (`default: 4`). */
  readonly sRemCommit?: number;
  /** SeatVar: 1 if eligible for current water-level slice (`default: 5`). */
  readonly sElig?: number;
  /** SeatVar: 1 if tied for highest score on current water-level slice (`default: 6`). */
  readonly sWinMask?: number;
}

export const Betting = {
  /**
   * Reusable multi-street No-Limit betting subroutine (`CALL @${prefix}_entry` ... `RET`).
   * Caller sets `gHighBet` (`0` on post-flop streets, `bigBlind` on pre-flop) and `sStreetBet` before `CALL`.
   */
  noLimitStreetSubroutine(
    prefix: string,
    opts: {
      readonly stepUnit: number;
      readonly vars?: BettingVarLayout;
    }
  ): BlockSpec[] {
    const v = opts.vars ?? {};
    const gHigh = v.gHighBet ?? 8;
    const gToAct = v.gToAct ?? 9;
    const gNeed = v.gTmp0 ?? 10;
    const gMinAdd = v.gTmp1 ?? 11;
    const gChosen = v.gTmp2 ?? 12;
    const gLiveCnt = v.gTmp3 ?? 13;
    const sComm = v.sCommitted ?? 0;
    const sAct = v.sActive ?? 1;
    const sStBet = v.sStreetBet ?? 3;

    return [
      Block.keeperOp(`${prefix}_entry`, {
        op: { AluCompute: { dst: Dest.global(gToAct), op: "Add", lhs: Op.numSeats(), rhs: Op.const(0) } },
        nextBlock: `${prefix}_check_live`,
      }),
      Block.keeperOp(`${prefix}_check_live`, {
        op: { ReduceSeats: { dst: Dest.global(gLiveCnt), reg: sAct, mode: "CountNonZero" } },
        nextBlock: `${prefix}_guard_live`,
      }),
      Block.guardJump(`${prefix}_guard_live`, {
        cond: Guard.cmpVars("Le", Op.global(gLiveCnt), Op.const(1)),
        thenBlock: `${prefix}_ret`,
        elseBlock: `${prefix}_guard_to_act`,
      }),
      Block.guardJump(`${prefix}_guard_to_act`, {
        cond: Guard.cmpVars("Le", Op.global(gToAct), Op.const(0)),
        thenBlock: `${prefix}_ret`,
        elseBlock: `${prefix}_guard_seat_active`,
      }),
      Block.guardJump(`${prefix}_guard_seat_active`, {
        cond: Guard.cmpVars("Le", Op.seat(Seat.current(), sAct), Op.const(0)),
        thenBlock: `${prefix}_skip_seat`,
        elseBlock: `${prefix}_guard_seat_chips`,
      }),
      Block.guardJump(`${prefix}_guard_seat_chips`, {
        cond: Guard.cmpVars("Le", Op.balance(Seat.current()), Op.const(0)),
        thenBlock: `${prefix}_skip_seat`,
        elseBlock: `${prefix}_calc_need`,
      }),
      Block.keeperOp(`${prefix}_calc_need`, {
        op: { AluCompute: { dst: Dest.global(gNeed), op: "Sub", lhs: Op.global(gHigh), rhs: Op.seat(Seat.current(), sStBet) } },
        nextBlock: `${prefix}_clamp_need`,
      }),
      Block.keeperOp(`${prefix}_clamp_need`, {
        op: { AluCompute: { dst: Dest.global(gNeed), op: "Max", lhs: Op.global(gNeed), rhs: Op.const(0) } },
        nextBlock: `${prefix}_calc_min_add`,
      }),
      Block.keeperOp(`${prefix}_calc_min_add`, {
        op: { AluCompute: { dst: Dest.global(gMinAdd), op: "Min", lhs: Op.balance(Seat.current()), rhs: Op.global(gNeed) } },
        nextBlock: `${prefix}_yield_bet`,
      }),
      Block.playerYield(`${prefix}_yield_bet`, {
        schedule: { Single: Seat.current() },
        domain: {
          IntRange: {
            min_val: Op.global(gMinAdd),
            max_val: Op.balance(Seat.current()),
            step_unit: opts.stepUnit,
            allow_pass: true,
            out_var: Dest.global(gChosen),
          },
        },
        nextBlock: `${prefix}_check_pass`,
      }),
      Block.guardJump(`${prefix}_check_pass`, {
        cond: Guard.cmpVars("Lt", Op.global(gChosen), Op.const(0)),
        thenBlock: `${prefix}_on_pass`,
        elseBlock: `${prefix}_pay_pot`,
      }),
      Block.guardJump(`${prefix}_on_pass`, {
        cond: Guard.cmpVars("Gt", Op.global(gNeed), Op.const(0)),
        thenBlock: `${prefix}_do_fold`,
        elseBlock: `${prefix}_skip_seat`,
      }),
      Block.keeperOp(`${prefix}_do_fold`, {
        op: { SetSeatVar: { target: { OneSeat: Seat.current() }, reg: sAct, val: 0, add: false, vis: "PublicAll" } },
        nextBlock: `${prefix}_skip_seat`,
      }),
      Block.keeperOp(`${prefix}_pay_pot`, {
        op: { TransferMoneyVar: { from_seat: Seat.current(), to_seat: null, amount: Op.global(gChosen) } },
        nextBlock: `${prefix}_add_committed`,
      }),
      Block.keeperOp(`${prefix}_add_committed`, {
        op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.current() }, sComm), op: "Add", lhs: Op.seat(Seat.current(), sComm), rhs: Op.global(gChosen) } },
        nextBlock: `${prefix}_add_street_bet`,
      }),
      Block.keeperOp(`${prefix}_add_street_bet`, {
        op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.current() }, sStBet), op: "Add", lhs: Op.seat(Seat.current(), sStBet), rhs: Op.global(gChosen) } },
        nextBlock: `${prefix}_check_raise`,
      }),
      Block.guardJump(`${prefix}_check_raise`, {
        cond: Guard.cmpVars("Gt", Op.seat(Seat.current(), sStBet), Op.global(gHigh)),
        thenBlock: `${prefix}_on_raise_high`,
        elseBlock: `${prefix}_skip_seat`,
      }),
      Block.keeperOp(`${prefix}_on_raise_high`, {
        op: { AluCompute: { dst: Dest.global(gHigh), op: "Add", lhs: Op.seat(Seat.current(), sStBet), rhs: Op.const(0) } },
        nextBlock: `${prefix}_on_raise_reset_toact`,
      }),
      Block.keeperOp(`${prefix}_on_raise_reset_toact`, {
        op: { AluCompute: { dst: Dest.global(gToAct), op: "Sub", lhs: Op.numSeats(), rhs: Op.const(1) } },
        nextBlock: `${prefix}_adv_actor`,
      }),
      Block.keeperOp(`${prefix}_skip_seat`, {
        op: { SetGlobalVar: { reg: gToAct, val: -1, add: true, vis: "PublicAll" } },
        nextBlock: `${prefix}_adv_actor`,
      }),
      Block.keeperOp(`${prefix}_adv_actor`, {
        op: { SetCurrentSeat: { seat: Seat.current(), step_offset: 1 } },
        nextBlock: `${prefix}_check_live`,
      }),
      Block.retSub(`${prefix}_ret`),
    ];
  },

  /**
   * Pure-ALU water-level All-In main-pot & side-pot slicer + split-pot & uncalled-overbet settlement!
   * Requires ZERO `Escrow` primitive in the VM kernel.
   */
  waterLevelSidePotSettlement(
    prefix: string,
    opts: {
      readonly seats: number;
      readonly vars?: BettingVarLayout;
      readonly nextBlock?: string;
    }
  ): BlockSpec[] {
    const v = opts.vars ?? {};
    const gWater = v.gTmp0 ?? 10;
    const gCnt = v.gTmp1 ?? 11;
    const gSlice = v.gTmp2 ?? 12;
    const gBest = v.gTmp3 ?? 13;
    const gShare = v.gTmp4 ?? 14;
    const sComm = v.sCommitted ?? 0;
    const sAct = v.sActive ?? 1;
    const sScore = v.sScore ?? 2;
    const sRem = v.sRemCommit ?? 4;
    const sElig = v.sElig ?? 5;
    const sWin = v.sWinMask ?? 6;
    const blocks: BlockSpec[] = [];

    for (let s = 0; s < opts.seats; s++) {
      const nxt = s + 1 < opts.seats ? `${prefix}_cp_${s + 1}` : `${prefix}_lvl_head`;
      blocks.push(
        Block.keeperOp(`${prefix}_cp_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sRem), op: "Add", lhs: Op.seat(Seat.fixed(s), sComm), rhs: Op.const(0) } },
          nextBlock: nxt,
        })
      );
    }

    blocks.push(
      Block.keeperOp(`${prefix}_lvl_head`, {
        op: { ReduceSeats: { dst: Dest.global(gWater), reg: sRem, mode: "Min", filter_nonzero_reg: sRem } },
        nextBlock: `${prefix}_lvl_check`,
      }),
      Block.guardJump(`${prefix}_lvl_check`, {
        cond: Guard.cmpVars("Gt", Op.global(gWater), Op.const(0)),
        thenBlock: `${prefix}_lvl_cnt`,
        elseBlock: `${prefix}_finish_rem`,
      }),
      Block.keeperOp(`${prefix}_lvl_cnt`, {
        op: { ReduceSeats: { dst: Dest.global(gCnt), reg: sRem, mode: "CountNonZero" } },
        nextBlock: `${prefix}_lvl_pot`,
      }),
      Block.keeperOp(`${prefix}_lvl_pot`, {
        op: { AluCompute: { dst: Dest.global(gSlice), op: "Mul", lhs: Op.global(gWater), rhs: Op.global(gCnt) } },
        nextBlock: `${prefix}_el_0`,
      })
    );

    for (let s = 0; s < opts.seats; s++) {
      const nxt = s + 1 < opts.seats ? `${prefix}_el_${s + 1}` : `${prefix}_best_sc`;
      blocks.push(
        Block.keeperOp(`${prefix}_el_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sElig), op: "CmpGe", lhs: Op.seat(Seat.fixed(s), sRem), rhs: Op.global(gWater) } },
          nextBlock: `${prefix}_ela_${s}`,
        }),
        Block.keeperOp(`${prefix}_ela_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sElig), op: "BitAnd", lhs: Op.seat(Seat.fixed(s), sElig), rhs: Op.seat(Seat.fixed(s), sAct) } },
          nextBlock: `${prefix}_sub_${s}`,
        }),
        Block.keeperOp(`${prefix}_sub_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sRem), op: "Sub", lhs: Op.seat(Seat.fixed(s), sRem), rhs: Op.global(gWater) } },
          nextBlock: `${prefix}_clm_${s}`,
        }),
        Block.keeperOp(`${prefix}_clm_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sRem), op: "Max", lhs: Op.seat(Seat.fixed(s), sRem), rhs: Op.const(0) } },
          nextBlock: nxt,
        })
      );
    }

    blocks.push(
      Block.keeperOp(`${prefix}_best_sc`, {
        op: { ReduceSeats: { dst: Dest.global(gBest), reg: sScore, mode: "Max", filter_nonzero_reg: sElig } },
        nextBlock: `${prefix}_wm_0`,
      })
    );

    for (let s = 0; s < opts.seats; s++) {
      const nxt = s + 1 < opts.seats ? `${prefix}_wm_${s + 1}` : `${prefix}_wcnt`;
      blocks.push(
        Block.keeperOp(`${prefix}_wm_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sWin), op: "CmpEq", lhs: Op.seat(Seat.fixed(s), sScore), rhs: Op.global(gBest) } },
          nextBlock: `${prefix}_wma_${s}`,
        }),
        Block.keeperOp(`${prefix}_wma_${s}`, {
          op: { AluCompute: { dst: Dest.seat({ OneSeat: Seat.fixed(s) }, sWin), op: "BitAnd", lhs: Op.seat(Seat.fixed(s), sWin), rhs: Op.seat(Seat.fixed(s), sElig) } },
          nextBlock: nxt,
        })
      );
    }

    blocks.push(
      Block.keeperOp(`${prefix}_wcnt`, {
        op: { ReduceSeats: { dst: Dest.global(gCnt), reg: sWin, mode: "CountNonZero" } },
        nextBlock: `${prefix}_wcnt_safe`,
      }),
      Block.keeperOp(`${prefix}_wcnt_safe`, {
        op: { AluCompute: { dst: Dest.global(gCnt), op: "Max", lhs: Op.global(gCnt), rhs: Op.const(1) } },
        nextBlock: `${prefix}_wshare`,
      }),
      Block.keeperOp(`${prefix}_wshare`, {
        op: { AluCompute: { dst: Dest.global(gShare), op: "Div", lhs: Op.global(gSlice), rhs: Op.global(gCnt) } },
        nextBlock: `${prefix}_pay_0`,
      })
    );

    for (let s = 0; s < opts.seats; s++) {
      const nxt = s + 1 < opts.seats ? `${prefix}_pay_${s + 1}` : `${prefix}_lvl_head`;
      blocks.push(
        Block.keeperOp(`${prefix}_pay_${s}`, {
          op: { AluCompute: { dst: Dest.global(gBest), op: "Mul", lhs: Op.global(gShare), rhs: Op.seat(Seat.fixed(s), sWin) } },
          nextBlock: `${prefix}_payx_${s}`,
        }),
        Block.keeperOp(`${prefix}_payx_${s}`, {
          op: { TransferMoneyVar: { from_seat: null, to_seat: Seat.fixed(s), amount: Op.global(gBest) } },
          nextBlock: nxt,
        })
      );
    }

    const finTarget = opts.nextBlock ?? "HALT";
    blocks.push(
      Block.keeperOp(`${prefix}_finish_rem`, {
        op: { ReduceSeats: { dst: Dest.global(gBest), reg: sScore, mode: "ArgMaxSeat", filter_nonzero_reg: sAct } },
        nextBlock: `${prefix}_set_win_seat`,
      }),
      Block.keeperOp(`${prefix}_set_win_seat`, {
        op: { AluCompute: { dst: Dest.global(gBest), op: "Max", lhs: Op.global(gBest), rhs: Op.const(0) } },
        nextBlock: `${prefix}_pay_odd_0`,
      })
    );
    for (let s = 0; s < opts.seats; s++) {
      const nxt = s + 1 < opts.seats ? `${prefix}_pay_odd_${s + 1}` : `${prefix}_done`;
      blocks.push(
        Block.guardJump(`${prefix}_pay_odd_${s}`, {
          cond: Guard.cmpVars("Eq", Op.global(gBest), Op.const(s)),
          thenBlock: `${prefix}_odd_tx_${s}`,
          elseBlock: nxt,
        }),
        Block.keeperOp(`${prefix}_odd_tx_${s}`, {
          op: { TransferMoneyVar: { from_seat: null, to_seat: Seat.fixed(s), amount: Op.pot() } },
          nextBlock: `${prefix}_done`,
        })
      );
    }
    blocks.push(
      Block.keeperOp(`${prefix}_done`, {
        op: { SetTerminal: { winning_group_var: Op.global(gBest) } },
        nextBlock: finTarget,
      })
    );
    return blocks;
  },
} as const;
