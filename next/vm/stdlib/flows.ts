/**
 * `stdlib/flows.ts` — External TypeScript Standard Library for Basic-Block Control-Flow Graphs.
 *
 * Compiles high-level turn mechanics (prior-order card exchange with guard resistance,
 * competitive threshold auctions, simultaneous option barriers, simultaneous card rotations,
 * climbing trick loops, and draw-interrupt loops) into pure `Block` primitives from `stdlib/core.ts`.
 */

import {
  Block,
  Guard,
  Seat,
  type BlockSpec,
  type LoopTerminationSpec,
  type LoopTransferSpec,
  type ScaleTriggerSpec,
} from "./core";

export const Flows = {
  /**
   * Compiles prior-round loser -> winner highest-card transfer & <=maxRank return
   * (plus optional team card-count resistance check) purely into `GuardJump` + `SequentialTransfer` basic blocks!
   */
  priorOrderExchange(
    prefix: string,
    opts: {
      readonly resistCardCount?: readonly [number, number] | null;
      readonly returnMaxBaseRank: number;
      readonly nextBlock: string;
    }
  ): BlockSpec[] {
    const blocks: BlockSpec[] = [];
    const hasResist = opts.resistCardCount != null;

    blocks.push(
      Block.guardJump(`${prefix}_check_order`, {
        cond: Guard.priorOrderMinLen(2),
        thenBlock: hasResist ? `${prefix}_check_resist` : `${prefix}_give_high`,
        elseBlock: opts.nextBlock,
      })
    );

    if (opts.resistCardCount != null) {
      const [cid, minCnt] = opts.resistCardCount;
      blocks.push(
        Block.guardJump(`${prefix}_check_resist`, {
          cond: Guard.partitionCardCountAtLeast(Seat.priorOrder(-1), cid, minCnt),
          setPivotOnTrue: Seat.priorOrder(0),
          thenBlock: opts.nextBlock,
          elseBlock: `${prefix}_give_high`,
        })
      );
    }

    blocks.push(
      Block.sequentialTransfer(`${prefix}_give_high`, {
        fromSeat: Seat.priorOrder(-1),
        toSeat: Seat.priorOrder(0),
        filter: "HighestEffRankNonWild",
        visibility: "PublicAll",
        nextBlock: `${prefix}_return_low`,
      }),
      Block.sequentialTransfer(`${prefix}_return_low`, {
        fromSeat: Seat.priorOrder(0),
        toSeat: Seat.priorOrder(-1),
        filter: { BaseRankAtMost: opts.returnMaxBaseRank },
        visibility: "SharedPair",
        setPivotTo: Seat.priorOrder(-1),
        nextBlock: opts.nextBlock,
      })
    );

    return blocks;
  },

  /**
   * Emits a simultaneous `k`-card rotation barrier block (`Seat[s] -> Seat[(s + offset) % N]`).
   */
  simultaneousPassCards(
    id: string,
    opts: {
      readonly count: number;
      readonly sameGroup?: boolean;
      readonly offset?: number;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    return Block.simultaneousRotate(id, opts);
  },

  /**
   * Emits a competitive sequential threshold auction block assigning `PivotSeat` and transferring `Aux[0]`.
   */
  auction1vRest(
    id: string,
    opts: {
      readonly maxLevel: number;
      readonly overbidScale?: number;
      readonly overbidIncReg?: readonly [number, number] | null;
      readonly exposeAux0Public?: boolean;
      readonly redealOnAllPassMax?: number;
      readonly exposePrivateScale?: number | null;
      readonly instantMaxIfCardCount?: readonly [number, number] | null;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    return Block.sequentialAuction(id, opts);
  },

  /**
   * Emits a simultaneous option/multiplier selection barrier block gated by `Money.require(minMoney)`.
   */
  simultaneousMultipliers(
    id: string,
    opts: {
      readonly options: readonly {
        readonly scaleFactor: number;
        readonly minMoney?: number;
        readonly exposePrivateZone?: boolean;
      }[];
      readonly nextBlock: string;
    }
  ): BlockSpec {
    return Block.simultaneousOptions(id, opts);
  },

  /**
   * Emits a sequential subset-comparison & trick-clearing main loop block.
   */
  climbingLoop(
    id: string,
    opts: {
      readonly allowPass?: boolean;
      readonly scaleMinTier?: number | null;
      readonly collectStagingScore?: boolean;
      readonly zeroEmitBonusScale?: number;
      readonly singlePivotEmitBonusScale?: number;
      readonly nonPivotLeaveThresholdReg?: number | null;
      readonly finishAllInGroup?: boolean;
      readonly transfer: LoopTransferSpec;
    }
  ): BlockSpec {
    const triggers: ScaleTriggerSpec[] = [];
    if (opts.zeroEmitBonusScale && opts.zeroEmitBonusScale > 1) {
      triggers.push({ PivotWonAndOthersZeroEmits: { factor: opts.zeroEmitBonusScale } });
    }
    if (opts.singlePivotEmitBonusScale && opts.singlePivotEmitBonusScale > 1) {
      triggers.push({ NonPivotWonAndPivotAtMostOneEmit: { factor: opts.singlePivotEmitBonusScale } });
    }
    const termination: LoopTerminationSpec = opts.finishAllInGroup
      ? "PartitionGroupAllFinished"
      : { FirstReachesThreshold: { non_pivot_threshold_reg: opts.nonPivotLeaveThresholdReg ?? null } };

    return Block.subsetCompareLoop(id, {
      allowPass: opts.allowPass ?? true,
      scaleMinTier: opts.scaleMinTier ?? null,
      collectStagingScore: opts.collectStagingScore ?? false,
      scaleTriggers: triggers,
      termination,
      transfer: opts.transfer,
    });
  },

  /**
   * Emits a sequential draw + priority-interrupt claim/partition main loop block.
   */
  drawClaimLoop(
    id: string,
    opts: {
      readonly chainGroupsMask?: number;
      readonly chainNextSeatOnly?: boolean;
      readonly allowTripletClaim?: boolean;
      readonly allowQuadClaim?: boolean;
      readonly selfPartitionStake: number;
      readonly claimPartitionStake: number;
      readonly quadInstantStake?: number;
      readonly maxCompletions?: number;
      readonly sourceEmptyReadyStake?: number;
    }
  ): BlockSpec {
    return Block.drawInterruptLoop(id, {
      chainGroupsMask: opts.chainGroupsMask ?? 0b0111,
      chainNextSeatOnly: opts.chainNextSeatOnly ?? true,
      allowTripletClaim: opts.allowTripletClaim ?? true,
      allowQuadClaim: opts.allowQuadClaim ?? true,
      selfPartitionStake: opts.selfPartitionStake,
      claimPartitionStake: opts.claimPartitionStake,
      quadInstantStake: opts.quadInstantStake ?? 0,
      maxCompletions: opts.maxCompletions ?? 1,
      sourceEmptyReadyStake: opts.sourceEmptyReadyStake ?? 0,
    });
  },
} as const;

export const Transfers = {
  pivotAsymmetric(unitStake: number): LoopTransferSpec {
    return { PivotAsymmetricZeroSum: { unit_stake: unitStake } };
  },
  groupFinishOrder(bothTop: number, firstThird: number, firstLast: number): LoopTransferSpec {
    return {
      PartitionFinishOrder: {
        both_top_stake: bothTop,
        first_third_stake: firstThird,
        first_last_stake: firstLast,
      },
    };
  },
  capturedScoreDiff(stakePerPoint: number): LoopTransferSpec {
    return { CapturedScoreDiff: { stake_per_point: stakePerPoint } };
  },
} as const;
