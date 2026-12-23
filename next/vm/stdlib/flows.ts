import {
  Block, Box, Count, Dest, Guard, Op, Seat, Selector,
  type BlockSpec, type CountSource, type DiscreteOptionSpec, type MatrixSettleSpec,
} from "./core";

export type LoopTransferSpec = MatrixSettleSpec;

export const Flows = {
  priorOrderExchange(prefix: string, opts: {
    readonly resistCardCount?: readonly [number, number] | null;
    readonly returnMaxBaseRank: number;
    readonly nextBlock: string;
  }): BlockSpec[] {
    const blocks: BlockSpec[] = [];
    const hasResist = opts.resistCardCount != null;
    blocks.push(Block.guardJump(`${prefix}_check_order`, {
      cond: Guard.priorOrderMinLen(2),
      thenBlock: hasResist ? `${prefix}_check_resist` : `${prefix}_give_high`,
      elseBlock: opts.nextBlock,
    }));
    if (opts.resistCardCount != null) {
      const [cid, minCnt] = opts.resistCardCount;
      blocks.push(Block.guardJump(`${prefix}_check_resist`, {
        cond: Guard.partitionCardCountAtLeast(Seat.priorOrder(-1), cid, minCnt),
        setPivotOnTrue: Seat.priorOrder(0),
        thenBlock: opts.nextBlock,
        elseBlock: `${prefix}_give_high`,
      }));
    }
    blocks.push(
      Block.playerSelect(`${prefix}_give_high`, {
        mode: { Single: Seat.priorOrder(-1) },
        fromBox: Box.seatSlot(0, Seat.priorOrder(-1)),
        toBox: Box.seatSlot(0, Seat.priorOrder(0)),
        selector: Selector.highestEffRankNonWild(),
        vis: "PublicAll",
        recordToSeatMaskVar: 0,
        nextBlock: `${prefix}_return_low`,
      }),
      Block.playerSelect(`${prefix}_return_low`, {
        mode: { Single: Seat.priorOrder(0) },
        fromBox: Box.seatSlot(0, Seat.priorOrder(0)),
        toBox: Box.seatSlot(0, Seat.priorOrder(-1)),
        selector: Selector.items({ minCount: Count.fixed(1), maxCount: Count.fixed(1), maxBaseRank: opts.returnMaxBaseRank }),
        vis: "SharedPair",
        setPivotTo: Seat.priorOrder(-1),
        nextBlock: opts.nextBlock,
      })
    );
    return blocks;
  },

  simultaneousBlindSwap(prefix: string, opts: {
    readonly minCount: CountSource;
    readonly maxCount?: CountSource;
    readonly sameGroup?: boolean;
    readonly groupsMask?: number;
    readonly offset?: number;
    readonly tempSlot?: number;
    readonly nextBlock: string;
  }): BlockSpec[] {
    const tempSlot = opts.tempSlot ?? 2;
    const offset = opts.offset ?? 1;
    return [
      Block.playerSelect(`${prefix}_select_to_tmp`, {
        mode: "SimultaneousAll",
        fromBox: Box.seatSlot(0, Seat.current()),
        toBox: Box.seatSlot(tempSlot, Seat.current()),
        selector: Selector.items({
          minCount: opts.minCount,
          maxCount: opts.maxCount ?? opts.minCount,
          sameGroup: opts.sameGroup ?? false,
          groupsMask: opts.groupsMask ?? 0xffff,
        }),
        vis: "OwnerOnly",
        nextBlock: `${prefix}_deliver_ring`,
      }),
      Block.keeperOp(`${prefix}_deliver_ring`, {
        op: { MoveBox: { from_box: Box.seatSlot(tempSlot, Seat.current()), to_box: Box.seatSlot(0, Seat.current()), ring_offset: offset, max_items: null, vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } },
        nextBlock: opts.nextBlock,
      }),
    ];
  },

  simultaneousPassCards(id: string, opts: {
    readonly count: number;
    readonly sameGroup?: boolean;
    readonly offset?: number;
    readonly nextBlock: string;
  }): BlockSpec[] {
    return [
      Block.playerSelect(id, {
        mode: "SimultaneousAll",
        fromBox: Box.seatSlot(0, Seat.current()),
        toBox: Box.seatSlot(2, Seat.current()),
        selector: Selector.items({ minCount: Count.fixed(opts.count), maxCount: Count.fixed(opts.count), sameGroup: opts.sameGroup ?? false }),
        vis: "OwnerOnly",
        nextBlock: `${id}_deliver`,
      }),
      Block.keeperOp(`${id}_deliver`, {
        op: { MoveBox: { from_box: Box.seatSlot(2, Seat.current()), to_box: Box.seatSlot(0, Seat.current()), ring_offset: opts.offset ?? 1, max_items: null, vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } },
        nextBlock: opts.nextBlock,
      }),
    ];
  },

  aux0Exchange(id: string, opts: {
    readonly depositCount: number;
    readonly setGroupRegFromLast?: number | null;
    readonly nextBlock: string;
  }): BlockSpec[] {
    return [
      Block.keeperOp(id, {
        op: { MoveBox: { from_box: Box.global(2), to_box: Box.seatSlot(0, Seat.pivot()), ring_offset: null, max_items: null, vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } },
        nextBlock: `${id}_pick`,
      }),
      Block.playerSelect(`${id}_pick`, {
        mode: { Single: Seat.pivot() },
        fromBox: Box.seatSlot(0, Seat.pivot()),
        toBox: Box.global(2),
        selector: Selector.items({ minCount: Count.fixed(1), maxCount: Count.fixed(1) }),
        vis: "OwnerOnly",
        setGroupRegFromLast: opts.setGroupRegFromLast ?? null,
        nextBlock: `${id}_chk`,
      }),
      Block.guardJump(`${id}_chk`, {
        cond: Guard.cmpVars("Lt", Op.boxCount(Box.global(2)), Op.const(opts.depositCount)),
        thenBlock: `${id}_pick`,
        elseBlock: opts.nextBlock,
      }),
    ];
  },

  auction1vRest(id: string, opts: {
    readonly maxLevel: number;
    readonly overbidScale?: number;
    readonly overbidIncReg?: readonly [number, number] | null;
    readonly exposeAux0Public?: boolean;
    readonly redealOnAllPassMax?: number;
    readonly exposePrivateScale?: number | null;
    readonly instantMaxIfCardCount?: readonly [number, number] | null;
    readonly preserveTeams?: boolean;
    readonly nextBlock: string;
  }): BlockSpec[] {
    const overScale = opts.overbidScale ?? 1;
    const exposeAux0 = opts.exposeAux0Public ?? true;
    const redealMax = opts.redealOnAllPassMax ?? 0;
    const hasExposePriv = opts.exposePrivateScale != null && opts.exposePrivateScale > 1;
    const preserveTeams = opts.preserveTeams ?? false;
    const options: DiscreteOptionSpec[] = [];
    for (let lvl = 1; lvl <= opts.maxLevel; lvl++) {
      options.push({ param: lvl, tier_tag: 0, min_money: 0, min_var_gt: Op.global(12) });
    }
    if (hasExposePriv) {
      options.push({
        param: opts.maxLevel * opts.exposePrivateScale!,
        tier_tag: 1,
        min_money: 0,
        min_var_gt: Op.global(12),
      });
    }
    const out: BlockSpec[] = [
      Block.keeperOp(id, { op: { SetGlobalVar: { reg: 12, val: 0, add: false, vis: "PublicAll" } }, nextBlock: `${id}_iw` }),
      Block.keeperOp(`${id}_iw`, { op: { SetGlobalVar: { reg: 13, val: -1, add: false, vis: "PublicAll" } }, nextBlock: `${id}_ie` }),
      Block.keeperOp(`${id}_ie`, { op: { SetGlobalVar: { reg: 11, val: 0, add: false, vis: "PublicAll" } }, nextBlock: `${id}_it` }),
      Block.keeperOp(`${id}_it`, {
        op: { SetGlobalVar: { reg: 14, val: 0, add: false, vis: "PublicAll" } },
        nextBlock: opts.overbidIncReg ? `${id}_ri` : `${id}_ask`,
      }),
    ];
    if (opts.overbidIncReg) {
      out.push(Block.keeperOp(`${id}_ri`, {
        op: { SetGlobalVar: { reg: opts.overbidIncReg[0], val: 0, add: false, vis: "PublicAll" } },
        nextBlock: `${id}_ask`,
      }));
    }
    out.push(
      Block.playerYield(`${id}_ask`, {
        schedule: { Single: Seat.current() },
        domain: {
          DiscreteOptions: {
            options,
            allow_pass: true,
            instant_max_if_card_count: opts.instantMaxIfCardCount ?? null,
            out_var: Dest.global(15),
            out_tier_var: Dest.global(10),
          },
        },
        nextBlock: `${id}_cb`,
      }),
      Block.guardJump(`${id}_cb`, {
        cond: Guard.cmpVars("Gt", Op.global(15), Op.const(0)),
        thenBlock: `${id}_ob`,
        elseBlock: overScale > 1 ? `${id}_pass_grab` : `${id}_st`,
      })
    );
    if (overScale > 1) {
      out.push(
        Block.guardJump(`${id}_pass_grab`, {
          cond: Guard.cmpVars("Gt", Op.global(12), Op.const(0)),
          thenBlock: `${id}_fin`,
          elseBlock: `${id}_st`,
        }),
        Block.guardJump(`${id}_ob`, {
          cond: Guard.cmpVars("Gt", Op.global(12), Op.const(0)),
          thenBlock: `${id}_ovs`,
          elseBlock: `${id}_fs`,
        }),
        Block.keeperOp(`${id}_fs`, { op: { ScaleMoney: { factor: Op.global(15), is_floor: true } }, nextBlock: `${id}_rw` }),
        Block.keeperOp(`${id}_ovs`, {
          op: { ScaleMoney: { factor: Op.const(overScale), is_floor: false } },
          nextBlock: opts.overbidIncReg ? `${id}_ovi` : `${id}_rw`,
        })
      );
      if (opts.overbidIncReg) {
        const [ireg, imax] = opts.overbidIncReg;
        out.push(
          Block.keeperOp(`${id}_ovi`, { op: { SetGlobalVar: { reg: ireg, val: 1, add: true, vis: "PublicAll" } }, nextBlock: `${id}_ovc` }),
          Block.keeperOp(`${id}_ovc`, { op: { AluCompute: { dst: Dest.global(ireg), op: "Min", lhs: Op.global(ireg), rhs: Op.const(imax), vis: "PublicAll" } }, nextBlock: `${id}_rw` })
        );
      }
    } else {
      out.push(Block.keeperOp(`${id}_ob`, { op: { ScaleMoney: { factor: Op.global(15), is_floor: true } }, nextBlock: `${id}_rw` }));
    }
    out.push(
      Block.keeperOp(`${id}_rw`, { op: { AluCompute: { dst: Dest.global(13), op: "Add", lhs: Op.seatIndex(Seat.current()), rhs: Op.const(0), vis: "PublicAll" } }, nextBlock: `${id}_re` }),
      Block.keeperOp(`${id}_re`, { op: { AluCompute: { dst: Dest.global(11), op: "Add", lhs: Op.global(10), rhs: Op.const(0), vis: "PublicAll" } }, nextBlock: `${id}_rh` }),
      Block.keeperOp(`${id}_rh`, { op: { AluCompute: { dst: Dest.global(12), op: "Add", lhs: Op.global(15), rhs: Op.const(0), vis: "PublicAll" } }, nextBlock: `${id}_st` }),
      Block.keeperOp(`${id}_st`, { op: { SetCurrentSeat: { seat: Seat.current(), step_offset: 1 } }, nextBlock: `${id}_nt` }),
      Block.keeperOp(`${id}_nt`, { op: { SetGlobalVar: { reg: 14, val: 1, add: true, vis: "PublicAll" } }, nextBlock: `${id}_cm` }),
      Block.guardJump(`${id}_cm`, {
        cond: Guard.cmpVars("Ge", Op.global(12), Op.const(opts.maxLevel)),
        thenBlock: `${id}_fin`,
        elseBlock: `${id}_ct`,
      }),
      Block.guardJump(`${id}_ct`, {
        cond: Guard.cmpVars("Lt", Op.global(14), overScale > 1 ? Op.const(opts.maxLevel + 1) : Op.numSeats()),
        thenBlock: `${id}_ask`,
        elseBlock: `${id}_fin`,
      }),
      Block.guardJump(`${id}_fin`, {
        cond: Guard.cmpVars("Ge", Op.global(13), Op.const(0)),
        thenBlock: `${id}_sp`,
        elseBlock: redealMax > 0 ? `${id}_crd` : `${id}_fb`,
      })
    );
    if (redealMax > 0) {
      out.push(
        Block.guardJump(`${id}_crd`, {
          cond: Guard.cmpVars("Lt", Op.redealCount(), Op.const(redealMax)),
          thenBlock: `${id}_rd`,
          elseBlock: `${id}_fb`,
        }),
        Block.randomOp(`${id}_rd`, { op: "RedealEpisode", nextBlock: id })
      );
    }
    const afterAssign = exposeAux0 ? `${id}_ex` : `${id}_mv`;
    out.push(
      Block.keeperOp(`${id}_fb`, { op: { AluCompute: { dst: Dest.global(13), op: "Add", lhs: Op.seatIndex(Seat.current()), rhs: Op.const(0), vis: "PublicAll" } }, nextBlock: `${id}_sp` })
    );
    if (preserveTeams) {
      out.push(
        Block.keeperOp(`${id}_sp`, { op: { AluCompute: { dst: Dest.global(14), op: "Mod", lhs: Op.global(13), rhs: Op.const(2), vis: "PublicAll" } }, nextBlock: `${id}_sp2` }),
        Block.keeperOp(`${id}_sp2`, { op: { SetPartitionByVar: { seat_var: Op.global(13), group: Op.global(14), vis: "PublicAll", set_pivot: true } }, nextBlock: afterAssign })
      );
    } else {
      out.push(
        Block.keeperOp(`${id}_sp`, { op: { SetPartitionByVar: { seat_var: Op.global(13), group: Op.const(0), vis: "PublicAll", set_pivot: true } }, nextBlock: `${id}_sr` }),
        Block.keeperOp(`${id}_sr`, {
          op: { SetPartition: { target: { OtherThan: Seat.pivot() }, group: Op.const(1), vis: "PublicAll", set_pivot: false } },
          nextBlock: afterAssign,
        })
      );
    }
    if (exposeAux0) {
      out.push(Block.keeperOp(`${id}_ex`, { op: { ExposeBox: { target_box: Box.global(2), vis: "PublicAll" } }, nextBlock: `${id}_mv` }));
    }
    out.push(Block.keeperOp(`${id}_mv`, {
      op: { MoveBox: { from_box: Box.global(2), to_box: Box.seatSlot(0, Seat.pivot()), ring_offset: null, max_items: null, vis: exposeAux0 ? "PublicAll" : "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: Seat.pivot() } },
      nextBlock: hasExposePriv ? `${id}_cep` : opts.nextBlock,
    }));
    if (hasExposePriv) {
      out.push(
        Block.guardJump(`${id}_cep`, {
          cond: Guard.cmpVars("Gt", Op.global(11), Op.const(0)),
          thenBlock: `${id}_ep`,
          elseBlock: opts.nextBlock,
        }),
        Block.keeperOp(`${id}_ep`, {
          op: { ExposeBox: { target_box: Box.seatSlot(0, Seat.pivot()), vis: "PublicAll" } },
          nextBlock: opts.nextBlock,
        })
      );
    }
    return out;
  },

  simultaneousMultipliers(id: string, opts: {
    readonly options: readonly { readonly scaleFactor: number; readonly minMoney?: number; readonly exposePrivateZone?: boolean }[];
    readonly nextBlock: string;
  }): BlockSpec[] {
    return [
      Block.playerYield(id, {
        schedule: "SimultaneousAll",
        domain: {
          DiscreteOptions: {
            options: opts.options.map((o) => ({ param: o.scaleFactor, tier_tag: o.exposePrivateZone ? 1 : 0, min_money: o.minMoney ?? 0 })),
            allow_pass: false,
            out_var: Dest.seat({ OneSeat: Seat.current() }, 6),
            out_tier_var: Dest.seat({ OneSeat: Seat.current() }, 7),
          },
        },
        nextBlock: `${id}_apply`,
      }),
      Block.keeperOp(`${id}_apply`, {
        op: { ApplySeatMultipliers: { factor_seat_reg: 6, expose_flag_seat_reg: 7 } },
        nextBlock: opts.nextBlock,
      }),
    ];
  },

  assignRolesByCardHolders(id: string, opts: {
    readonly pivotCard: number;
    readonly allyCard: number;
    readonly soloStakeScale?: number;
    readonly nextBlock: string;
  }): BlockSpec[] {
    return [
      Block.keeperOp(id, { op: { FindCardHolder: { card_id: opts.pivotCard, out_var: Dest.global(12) } }, nextBlock: `${id}_fa` }),
      Block.keeperOp(`${id}_fa`, { op: { FindCardHolder: { card_id: opts.allyCard, out_var: Dest.global(13) } }, nextBlock: `${id}_g1` }),
      Block.keeperOp(`${id}_g1`, { op: { SetPartition: { target: "AllSeats", group: Op.const(1), vis: "OwnerOnly", set_pivot: false } }, nextBlock: `${id}_ga` }),
      Block.keeperOp(`${id}_ga`, { op: { SetPartitionByVar: { seat_var: Op.global(13), group: Op.const(0), vis: "OwnerOnly", set_pivot: false } }, nextBlock: `${id}_gp` }),
      Block.keeperOp(`${id}_gp`, { op: { SetPartitionByVar: { seat_var: Op.global(12), group: Op.const(0), vis: "PublicAll", set_pivot: true } }, nextBlock: `${id}_cs` }),
      Block.guardJump(`${id}_cs`, { cond: Guard.cmpVars("Eq", Op.global(12), Op.global(13)), thenBlock: `${id}_ss`, elseBlock: opts.nextBlock }),
      Block.keeperOp(`${id}_ss`, { op: { ScaleMoney: { factor: Op.const(opts.soloStakeScale ?? 2), is_floor: false } }, nextBlock: opts.nextBlock }),
    ];
  },

  assignShuffledRoles(id: string, opts: {
    readonly pivotPublic?: boolean;
    readonly roleGroups: readonly number[];
    readonly pivotInitSeatRegs?: readonly (readonly [number, number])[];
    readonly otherInitSeatRegs?: readonly (readonly [number, number])[];
    readonly nextBlock: string;
  }): BlockSpec[] {
    const steps: { id: string; mk: (nxt: string) => BlockSpec }[] = [];
    steps.push({
      id,
      mk: (nxt) => Block.randomOp(id, { op: { PermutePartitions: { role_groups: [...opts.roleGroups], pivot_public: opts.pivotPublic ?? true } }, nextBlock: nxt }),
    });
    (opts.otherInitSeatRegs ?? []).forEach(([reg, val], i) => {
      const bid = `${id}_or${i}`;
      steps.push({ id: bid, mk: (nxt) => Block.keeperOp(bid, { op: { SetSeatVar: { target: { OtherThan: Seat.pivot() }, reg, val, add: false, vis: "PublicAll" } }, nextBlock: nxt }) });
    });
    (opts.pivotInitSeatRegs ?? []).forEach(([reg, val], i) => {
      const bid = `${id}_pr${i}`;
      steps.push({ id: bid, mk: (nxt) => Block.keeperOp(bid, { op: { SetSeatVar: { target: { OneSeat: Seat.pivot() }, reg, val, add: false, vis: "PublicAll" } }, nextBlock: nxt }) });
    });
    const slotsId = `${id}_slots`;
    steps.push({ id: slotsId, mk: (nxt) => Block.keeperOp(slotsId, { op: "InitPersistentSlots", nextBlock: nxt }) });
    return steps.map((s, idx) => s.mk(idx + 1 < steps.length ? steps[idx + 1].id : opts.nextBlock));
  },

  climbingLoop(id: string, opts: {
    readonly allowPass?: boolean;
    readonly scaleMinTier?: number | null;
    readonly collectStagingScore?: boolean;
    readonly zeroEmitBonusScale?: number;
    readonly singlePivotEmitBonusScale?: number;
    readonly nonPivotLeaveThresholdReg?: number | null;
    readonly lockedCardIds?: readonly number[];
    readonly revealPartitionOnEmitIds?: readonly number[];
    readonly oppositePriorityOffset?: number | null;
    readonly finishAllInGroup?: boolean;
    readonly transfer: MatrixSettleSpec;
  }): BlockSpec[] {
    const out: BlockSpec[] = [];
    const collectScore = opts.collectStagingScore ?? false;
    const oppOff = opts.oppositePriorityOffset ?? null;
    const pre: ((bid: string, nxt: string) => BlockSpec)[] = [];
    if (opts.lockedCardIds && opts.lockedCardIds.length > 0) {
      const ids = [...opts.lockedCardIds];
      pre.push((bid, nxt) => Block.keeperOp(bid, { op: { ConfigCardMask: { is_reveal_on_emit: false, card_ids: ids } }, nextBlock: nxt }));
    }
    if (opts.revealPartitionOnEmitIds && opts.revealPartitionOnEmitIds.length > 0) {
      const ids = [...opts.revealPartitionOnEmitIds];
      pre.push((bid, nxt) => Block.keeperOp(bid, { op: { ConfigCardMask: { is_reveal_on_emit: true, card_ids: ids } }, nextBlock: nxt }));
    }
    pre.push((bid, nxt) => Block.keeperOp(bid, { op: { ResetSubsetRound: { set_actor_to_pivot: true } }, nextBlock: nxt }));
    pre.forEach((fn, i) => {
      const bid = i === 0 ? id : `${id}_pre${i}`;
      const nxt = i + 1 < pre.length ? `${id}_pre${i + 1}` : `${id}_yield`;
      out.push(fn(bid, nxt));
    });

    const hasTierScale = opts.scaleMinTier != null;
    const hasZeroBonus = (opts.zeroEmitBonusScale ?? 1) > 1;
    const hasSingleBonus = (opts.singlePivotEmitBonusScale ?? 1) > 1;
    const postEntry = hasZeroBonus ? `${id}_chk_zb` : hasSingleBonus ? `${id}_chk_sb` : `${id}_settle`;

    out.push(
      Block.playerYield(`${id}_yield`, {
        schedule: { Single: Seat.current() },
        domain: { VpuSubsetCompare: { allow_pass: opts.allowPass ?? true, collect_staging_score: collectScore } },
        nextBlock: `${id}_brop`,
      }),
      Block.guardJump(`${id}_brop`, {
        cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(0)),
        thenBlock: `${id}_pass`,
        elseBlock: hasTierScale ? `${id}_chkt` : `${id}_route`,
      }),
      Block.keeperOp(`${id}_pass`, {
        op: { AdvanceSubsetPass: { collect_staging_score: collectScore, opposite_priority_offset: oppOff } },
        nextBlock: `${id}_yield`,
      })
    );
    if (hasTierScale) {
      out.push(
        Block.guardJump(`${id}_chkt`, {
          cond: Guard.cmpVars("Ge", Op.lastActionTier(), Op.const(opts.scaleMinTier!)),
          thenBlock: `${id}_tscale`,
          elseBlock: `${id}_route`,
        }),
        Block.keeperOp(`${id}_tscale`, { op: { ScaleMoney: { factor: Op.const(2), is_floor: false } }, nextBlock: `${id}_route` })
      );
    }
    out.push(
      Block.keeperOp(`${id}_route`, {
        op: { RouteAfterSubsetEmit: { non_pivot_threshold_reg: opts.nonPivotLeaveThresholdReg ?? null, opposite_priority_offset: oppOff, collect_staging_score: collectScore } },
        nextBlock: `${id}_done`,
      }),
      Block.guardJump(`${id}_done`, {
        cond: opts.finishAllInGroup
          ? Guard.cmpVars("Ne", Op.partitionGroupFinished(Seat.current()), Op.const(0))
          : Guard.cmpVars("Ge", Op.finishCount(), Op.const(1)),
        thenBlock: postEntry,
        elseBlock: `${id}_yield`,
      })
    );
    if (hasZeroBonus) {
      const afterZb = hasSingleBonus ? `${id}_chk_sb` : `${id}_settle`;
      out.push(
        Block.guardJump(`${id}_chk_zb`, {
          cond: Guard.cmpVars("Eq", Op.nonPivotEmitSum(), Op.const(0)),
          thenBlock: `${id}_do_zb`,
          elseBlock: afterZb,
        }),
        Block.keeperOp(`${id}_do_zb`, { op: { ScaleMoney: { factor: Op.const(opts.zeroEmitBonusScale!), is_floor: false } }, nextBlock: `${id}_settle` })
      );
    }
    if (hasSingleBonus) {
      out.push(
        Block.guardJump(`${id}_chk_sb`, {
          cond: Guard.cmpVars("Gt", Op.boxCount(Box.seatSlot(0, Seat.pivot())), Op.const(0)),
          thenBlock: `${id}_chk_sb2`,
          elseBlock: `${id}_settle`,
        }),
        Block.guardJump(`${id}_chk_sb2`, {
          cond: Guard.cmpVars("Le", Op.emitCount(Seat.pivot()), Op.const(1)),
          thenBlock: `${id}_do_sb`,
          elseBlock: `${id}_settle`,
        }),
        Block.keeperOp(`${id}_do_sb`, { op: { ScaleMoney: { factor: Op.const(opts.singlePivotEmitBonusScale!), is_floor: false } }, nextBlock: `${id}_settle` })
      );
    }
    out.push(
      Block.keeperOp(`${id}_settle`, { op: { SettleMatrix: { rule: opts.transfer } }, nextBlock: `${id}_term` }),
      Block.keeperOp(`${id}_term`, { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" })
    );
    return out;
  },

  drawClaimLoop(id: string, opts: {
    readonly chainGroupsMask?: number;
    readonly chainNextSeatOnly?: boolean;
    readonly allowTripletClaim?: boolean;
    readonly allowQuadClaim?: boolean;
    readonly selfPartitionStake: number;
    readonly claimPartitionStake: number;
    readonly quadInstantStake?: number;
    readonly maxCompletions?: number;
    readonly sourceEmptyReadyStake?: number;
  }): BlockSpec[] {
    const cgMask = opts.chainGroupsMask ?? 0b0111;
    const nextOnly = opts.chainNextSeatOnly ?? true;
    const allow3 = opts.allowTripletClaim ?? true;
    const allow4 = opts.allowQuadClaim ?? true;
    const qStake = opts.quadInstantStake ?? 0;
    const maxC = opts.maxCompletions ?? 1;
    return [
      Block.guardJump(id, { cond: Guard.cmpVars("Gt", Op.boxCount(Box.global(0)), Op.const(0)), thenBlock: `${id}_draw`, elseBlock: `${id}_empty` }),
      Block.keeperOp(`${id}_empty`, { op: { SettleMatrix: { rule: { ReadyPartitions: { stake: opts.sourceEmptyReadyStake ?? 0 } } } }, nextBlock: `${id}_term` }),
      Block.keeperOp(`${id}_draw`, {
        op: { MoveBox: { from_box: Box.global(0), to_box: Box.seatSlot(0, Seat.current()), from_site: "Top", to_site: "Any", ring_offset: null, max_items: Count.fixed(1), vis: "OwnerOnly", set_group_reg_from_last: null, set_pivot_to: null } },
        nextBlock: `${id}_turn`,
      }),
      Block.playerYield(`${id}_turn`, {
        schedule: { Single: Seat.current() },
        domain: { VpuPartitionTurn: { allow_quad_claim: allow4 } },
        nextBlock: `${id}_aturn`,
      }),
      Block.guardJump(`${id}_aturn`, { cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(5)), thenBlock: `${id}_swin`, elseBlock: `${id}_chk_sq` }),
      Block.guardJump(`${id}_chk_sq`, { cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(4)), thenBlock: `${id}_squad`, elseBlock: `${id}_prep_c` }),
      Block.keeperOp(`${id}_squad`, { op: { SettleMatrix: { rule: { InstantAllUnfinished: { stake: qStake } } } }, nextBlock: id }),
      Block.keeperOp(`${id}_swin`, { op: { SettleMatrix: { rule: { PartitionWin: { is_self: true, stake: opts.selfPartitionStake } } } }, nextBlock: `${id}_cend` }),
      Block.keeperOp(`${id}_prep_c`, {
        op: { PreparePartitionClaimInterrupt: { chain_groups_mask: cgMask, chain_next_seat_only: nextOnly, allow_triplet_claim: allow3, allow_quad_claim: allow4 } },
        nextBlock: `${id}_has_c`,
      }),
      Block.guardJump(`${id}_has_c`, { cond: Guard.cmpVars("Gt", Op.interruptPendingCount(), Op.const(0)), thenBlock: `${id}_cyield`, elseBlock: `${id}_nxtd` }),
      Block.keeperOp(`${id}_nxtd`, { op: { AdvanceNextUnfinished: { from_interrupt_source: true } }, nextBlock: id }),
      Block.playerYield(`${id}_cyield`, {
        schedule: { PriorityInterrupt: { origin_seat: Seat.current(), on_all_pass_block: `${id}_nxtd`, push_return_block: null } },
        domain: { VpuPartitionClaim: { chain_groups_mask: cgMask, chain_next_seat_only: nextOnly, allow_triplet_claim: allow3, allow_quad_claim: allow4 } },
        nextBlock: `${id}_aclaim`,
      }),
      Block.guardJump(`${id}_aclaim`, { cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(5)), thenBlock: `${id}_cwin`, elseBlock: `${id}_chk_cq` }),
      Block.keeperOp(`${id}_cwin`, { op: { SettleMatrix: { rule: { PartitionWin: { is_self: false, stake: opts.claimPartitionStake } } } }, nextBlock: `${id}_cend` }),
      Block.guardJump(`${id}_chk_cq`, { cond: Guard.cmpVars("Eq", Op.lastActionParam(), Op.const(3)), thenBlock: `${id}_cquad`, elseBlock: `${id}_turn` }),
      Block.keeperOp(`${id}_cquad`, { op: { SettleMatrix: { rule: { DirectInterruptEdge: { stake: qStake } } } }, nextBlock: id }),
      Block.guardJump(`${id}_cend`, { cond: Guard.cmpVars("Ge", Op.finishCount(), Op.const(maxC)), thenBlock: `${id}_term`, elseBlock: `${id}_c1l` }),
      Block.guardJump(`${id}_c1l`, { cond: Guard.cmpVars("Le", Op.unfinishedCount(), Op.const(1)), thenBlock: `${id}_term`, elseBlock: `${id}_advw` }),
      Block.keeperOp(`${id}_advw`, { op: { AdvanceNextUnfinished: { from_interrupt_source: false } }, nextBlock: id }),
      Block.keeperOp(`${id}_term`, { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" }),
    ];
  },

  trickFollowLoop(id: string, opts: {
    readonly dominantGroup: number;
    readonly aux0MultSingle?: number;
    readonly aux0MultPair?: number;
    readonly nonPivotTargetScore: number;
    readonly scoreStep?: number;
    readonly unitStake: number;
  }): BlockSpec[] {
    return [
      Block.keeperOp(id, { op: { ResetTrickRound: { set_leader_to_pivot: true } }, nextBlock: `${id}_rem` }),
      Block.guardJump(`${id}_rem`, { cond: Guard.cmpVars("Gt", Op.boxCount(Box.seatSlot(0, Seat.current())), Op.const(0)), thenBlock: `${id}_play`, elseBlock: `${id}_settle` }),
      Block.playerYield(`${id}_play`, { schedule: { Single: Seat.current() }, domain: { VpuGroupTrickPlay: { dominant_group: opts.dominantGroup } }, nextBlock: `${id}_chkt` }),
      Block.guardJump(`${id}_chkt`, { cond: Guard.cmpVars("Ge", Op.trickPlaysTaken(), Op.numSeats()), thenBlock: `${id}_comp`, elseBlock: `${id}_step` }),
      Block.keeperOp(`${id}_step`, { op: { SetCurrentSeat: { seat: Seat.current(), step_offset: 1 } }, nextBlock: `${id}_play` }),
      Block.keeperOp(`${id}_comp`, { op: "CompleteTrickRound", nextBlock: `${id}_rem` }),
      Block.keeperOp(`${id}_settle`, {
        op: { SettleMatrix: { rule: { CapturedTrickScores: { aux0_mult_single: opts.aux0MultSingle ?? 2, aux0_mult_pair: opts.aux0MultPair ?? 4, non_pivot_target_score: opts.nonPivotTargetScore, score_step: opts.scoreStep ?? 40, unit_stake: opts.unitStake } } } },
        nextBlock: `${id}_term`,
      }),
      Block.keeperOp(`${id}_term`, { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" }),
    ];
  },

  targetedRuleLoop(id: string, opts: {
    readonly turnDrawCount?: number;
    readonly dyingRescueTag: number;
    readonly bountyDrawOnGroup1Elim?: number;
    readonly wipePivotOnGroup0Elim?: boolean;
    readonly unitStake: number;
  }): BlockSpec[] {
    const td = opts.turnDrawCount ?? 2;
    const dr = opts.dyingRescueTag;
    const bd = opts.bountyDrawOnGroup1Elim ?? 3;
    const wp = opts.wipePivotOnGroup0Elim ?? true;
    const us = opts.unitStake;
    return [
      Block.keeperOp(id, { op: { BeginTargetedTurn: { turn_draw_count: td, dying_rescue_tag: dr, bounty_draw_on_group1_elim: bd, wipe_pivot_on_group0_elim: wp, unit_stake: us } }, nextBlock: `${id}_cterm` }),
      Block.guardJump(`${id}_cterm`, { cond: Guard.cmpVars("Ne", Op.isTerminalState(), Op.const(0)), thenBlock: `${id}_halt`, elseBlock: `${id}_cresp` }),
      Block.guardJump(`${id}_cresp`, { cond: Guard.cmpVars("Gt", Op.respDepth(), Op.const(0)), thenBlock: `${id}_yresp`, elseBlock: `${id}_cend` }),
      Block.playerYield(`${id}_yresp`, {
        schedule: { Single: Seat.current() },
        domain: { VpuTargetedResponse: { turn_draw_count: td, dying_rescue_tag: dr, bounty_draw_on_group1_elim: bd, wipe_pivot_on_group0_elim: wp, unit_stake: us } },
        nextBlock: `${id}_cterm`,
      }),
      Block.guardJump(`${id}_cend`, { cond: Guard.cmpVars("Eq", Op.lastActionTier(), Op.const(255)), thenBlock: `${id}_next`, elseBlock: `${id}_yact` }),
      Block.playerYield(`${id}_yact`, {
        schedule: { Single: Seat.current() },
        domain: { VpuTargetedActive: { dying_rescue_tag: dr, bounty_draw_on_group1_elim: bd, wipe_pivot_on_group0_elim: wp, unit_stake: us } },
        nextBlock: `${id}_cterm`,
      }),
      Block.keeperOp(`${id}_next`, { op: "AdvanceTargetedOwner", nextBlock: id }),
      Block.keeperOp(`${id}_halt`, { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" }),
    ];
  },
} as const;

export const Transfers = {
  pivotAsymmetric(unitStake: number): MatrixSettleSpec {
    return { PivotAsymmetricZeroSum: { unit_stake: unitStake } };
  },
  groupFinishOrder(bothTop: number, firstThird: number, firstLast: number): MatrixSettleSpec {
    return { PartitionFinishOrder: { both_top_stake: bothTop, first_third_stake: firstThird, first_last_stake: firstLast } };
  },
  capturedScoreDiff(stakePerPoint: number): MatrixSettleSpec {
    return { CapturedScoreDiff: { stake_per_point: stakePerPoint } };
  },
} as const;
