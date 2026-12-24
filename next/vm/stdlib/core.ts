/**
 * `stdlib/core.ts` — Pure 5 Computer-Science Primitives Interface for `unigame-vm` v1.0.0 (Frozen ISA).
 *
 * Primitives: `Piece` (`Card`), Permissioned `Box` (`Zone`), Scoped/Carry `Var` & `Money`,
 * `Matcher` (`ItemSelector` & `Pattern`), and 3-Role (`keeper` / `random` / `player`) 7-Block RISC Automaton.
 * Contains ZERO domain-specific game names, keywords, or hardcoded rule branches.
 */

// ============================================================================
// Runtime Constraint Assertions (catches bad values even without running `tsc`)
// ============================================================================

export function assertInt(ctx: string, name: string, val: number, min: number, max: number): void {
  if (typeof val !== "number" || !Number.isInteger(val) || val < min || val > max) {
    throw new TypeError(`${ctx}: '${name}' must be an integer in [${min}, ${max}], got ${JSON.stringify(val)}`);
  }
}

export function checkAllowedKeys(ctx: string, obj: object, allowed: readonly string[]): void {
  if (typeof obj !== "object" || obj === null || Array.isArray(obj)) {
    throw new TypeError(`${ctx}: expected an options object`);
  }
  const set = new Set(allowed);
  for (const k of Object.keys(obj)) {
    if (!set.has(k)) {
      throw new TypeError(`${ctx}: unknown property '${k}' (allowed: ${allowed.join(", ")})`);
    }
  }
}

// ============================================================================
// 1. Citizen 1: `Card` (Discrete Integer Attribute Table & Dynamic Selectors)
// ============================================================================

export interface CardDef {
  readonly id: number;
  readonly label: string;
  readonly group: number;
  readonly rank: number;
  readonly coords: readonly [number, number];
  readonly score: number;
  readonly attrs: readonly [number, number, number, number];
  readonly count: number;
  readonly back_group: number;
}

export interface CardInput {
  readonly id?: number;
  readonly label: string;
  readonly group?: number;
  readonly rank: number;
  readonly coords?: readonly [number, number];
  readonly score?: number;
  readonly attrs?: readonly [number, number, number, number];
  readonly count?: number;
  readonly backGroup?: number;
}

export type WildSelector =
  | "None"
  | { readonly FixedIds: readonly number[] }
  | { readonly MatchGroupAndRankReg: { readonly group: number; readonly reg: number } }
  | { readonly MatchRankReg: { readonly reg: number } };

export type RankRemap =
  | "None"
  | { readonly MatchRankReg: { readonly reg: number; readonly mapped_rank: number } };

export type MarkerWildSpec =
  | "None"
  | {
      readonly RevealSourceTopMatchRank: {
        readonly cyclic_next: boolean;
        readonly min_rank: number;
        readonly max_rank: number;
      };
    };

export const Card = {
  def(input: CardInput): CardDef {
    checkAllowedKeys("Card.def", input, [
      "id",
      "label",
      "group",
      "rank",
      "coords",
      "score",
      "attrs",
      "count",
      "backGroup",
    ]);
    if (typeof input.label !== "string" || input.label.length === 0) {
      throw new TypeError("Card.def: 'label' must be a non-empty string");
    }
    const group = input.group ?? 0;
    const count = input.count ?? 4;
    const score = input.score ?? 0;
    const backGroup = input.backGroup ?? 0;
    const coords = input.coords ?? [-1, -1];
    const attrs = input.attrs ?? [0, 0, 0, 0];
    assertInt("Card.def", "group", group, -1, 31);
    assertInt("Card.def", "rank", input.rank, -32, 256);
    assertInt("Card.def", "count", count, 1, 64);
    assertInt("Card.def", "score", score, -1000, 1000);
    assertInt("Card.def", "backGroup", backGroup, 0, 15);
    if (!Array.isArray(coords) || coords.length !== 2) {
      throw new TypeError("Card.def: 'coords' must be a [number, number] tuple");
    }
    if (!Array.isArray(attrs) || attrs.length !== 4) {
      throw new TypeError("Card.def: 'attrs' must be a 4-integer tuple");
    }
    assertInt("Card.def", "coords[0]", coords[0], -1, 31);
    assertInt("Card.def", "coords[1]", coords[1], -1, 31);
    for (let i = 0; i < 4; i++) assertInt("Card.def", `attrs[${i}]`, attrs[i], -32000, 32000);
    return {
      id: input.id ?? 0,
      label: input.label,
      group,
      rank: input.rank,
      coords: [coords[0], coords[1]],
      score,
      attrs: [attrs[0], attrs[1], attrs[2], attrs[3]],
      count,
      back_group: backGroup,
    };
  },

  reindex(cards: readonly CardDef[]): CardDef[] {
    if (!Array.isArray(cards) || cards.length === 0 || cards.length > 128) {
      throw new TypeError(`Card.reindex: card types count must be in [1, 128], got ${cards?.length}`);
    }
    return cards.map((c, idx) => ({ ...c, id: idx }));
  },
} as const;

export const Wild = {
  none(): WildSelector {
    return "None";
  },
  fixedIds(ids: readonly number[]): WildSelector {
    ids.forEach((id) => assertInt("Wild.fixedIds", "id", id, 0, 127));
    return { FixedIds: [...ids] };
  },
  matchGroupAndRankReg(group: number, reg: number): WildSelector {
    assertInt("Wild.matchGroupAndRankReg", "group", group, 0, 31);
    assertInt("Wild.matchGroupAndRankReg", "reg", reg, 0, 15);
    return { MatchGroupAndRankReg: { group, reg } };
  },
  matchRankReg(reg: number): WildSelector {
    assertInt("Wild.matchRankReg", "reg", reg, 0, 15);
    return { MatchRankReg: { reg } };
  },
} as const;

export type GroupRemap =
  | "None"
  | {
      readonly MergeToTarget: {
        readonly target_group: number;
        readonly match_group_reg: number | null;
        readonly match_rank_reg: number | null;
        readonly fixed_ranks: readonly number[];
        readonly group_rank_boost: number;
        readonly fixed_rank_base: number;
        readonly level_rank_base: number;
      };
    };

export const Remap = {
  none(): RankRemap {
    return "None";
  },
  matchRankReg(reg: number, mappedRank: number): RankRemap {
    assertInt("Remap.matchRankReg", "reg", reg, 0, 15);
    assertInt("Remap.matchRankReg", "mappedRank", mappedRank, -32, 256);
    return { MatchRankReg: { reg, mapped_rank: mappedRank } };
  },
  mergeGroup(opts: {
    readonly targetGroup: number;
    readonly matchGroupReg?: number | null;
    readonly matchRankReg?: number | null;
    readonly fixedRanks?: readonly number[];
    readonly groupRankBoost?: number;
    readonly fixedRankBase?: number;
    readonly levelRankBase?: number;
  }): GroupRemap {
    assertInt("Remap.mergeGroup", "targetGroup", opts.targetGroup, 0, 31);
    return {
      MergeToTarget: {
        target_group: opts.targetGroup,
        match_group_reg: opts.matchGroupReg ?? null,
        match_rank_reg: opts.matchRankReg ?? null,
        fixed_ranks: opts.fixedRanks ? [...opts.fixedRanks] : [],
        group_rank_boost: opts.groupRankBoost ?? 40,
        fixed_rank_base: opts.fixedRankBase ?? 100,
        level_rank_base: opts.levelRankBase ?? 120,
      },
    };
  },
} as const;

export const MarkerWild = {
  none(): MarkerWildSpec {
    return "None";
  },
  revealSourceTop(minRank: number, maxRank: number, cyclicNext = false): MarkerWildSpec {
    assertInt("MarkerWild.revealSourceTop", "minRank", minRank, -32, 256);
    assertInt("MarkerWild.revealSourceTop", "maxRank", maxRank, minRank, 256);
    return {
      RevealSourceTopMatchRank: {
        cyclic_next: cyclicNext,
        min_rank: minRank,
        max_rank: maxRank,
      },
    };
  },
} as const;

// ============================================================================
// 2. Citizen 2: Permissioned `Box` (`Zone`) & Scoped/Carry `Var` Initialization
// ============================================================================

export type PartitionMode = "Independent" | "AlternatingPairs" | "DynamicPivotVsRest";

export type BoxVisSpec =
  | "HiddenNone"
  | "OwnerOnly"
  | "SharedPair"
  | "PublicAll"
  | { readonly SeatMask: number };

export interface BoxDecl {
  readonly slot: number;
  readonly per_seat: boolean;
  readonly sites: number;
  readonly ordered: boolean;
  readonly vis_exist: BoxVisSpec;
  readonly vis_identity: BoxVisSpec;
  readonly edges: readonly (readonly [number, number])[];
}

export type BoxAddr =
  | { readonly Global: number }
  | { readonly SeatSlot: { readonly slot: number; readonly seat: SeatRef } };

export const Box = {
  declPerSeat(
    slot: number,
    opts: {
      readonly sites?: number;
      readonly ordered?: boolean;
      readonly visExist?: BoxVisSpec;
      readonly visIdentity?: BoxVisSpec;
      readonly edges?: readonly (readonly [number, number])[];
    } = {}
  ): BoxDecl {
    assertInt("Box.declPerSeat", "slot", slot, 0, 2);
    return {
      slot,
      per_seat: true,
      sites: opts.sites ?? 1,
      ordered: opts.ordered ?? false,
      vis_exist: opts.visExist ?? "PublicAll",
      vis_identity: opts.visIdentity ?? "OwnerOnly",
      edges: opts.edges ? [...opts.edges] : [],
    };
  },
  declGlobal(
    slot: number,
    opts: {
      readonly sites?: number;
      readonly ordered?: boolean;
      readonly visExist?: BoxVisSpec;
      readonly visIdentity?: BoxVisSpec;
      readonly edges?: readonly (readonly [number, number])[];
    } = {}
  ): BoxDecl {
    assertInt("Box.declGlobal", "slot", slot, 0, 9);
    return {
      slot,
      per_seat: false,
      sites: opts.sites ?? 1,
      ordered: opts.ordered ?? false,
      vis_exist: opts.visExist ?? "PublicAll",
      vis_identity: opts.visIdentity ?? "HiddenNone",
      edges: opts.edges ? [...opts.edges] : [],
    };
  },
  global(boxId: number): BoxAddr {
    assertInt("Box.global", "boxId", boxId, 0, 9);
    return { Global: boxId };
  },
  seatSlot(slot: number, seat: SeatRef): BoxAddr {
    assertInt("Box.seatSlot", "slot", slot, 0, 2);
    return { SeatSlot: { slot, seat } };
  },
} as const;

export type SeatTarget =
  | "AllSeats"
  | { readonly OneSeat: SeatRef }
  | { readonly OtherThan: SeatRef };

export interface InitSeatVarSpec {
  readonly target: SeatTarget;
  readonly reg: number;
  readonly val: number;
  readonly vis: BoxVisSpec;
}

export type InitialActorPolicy =
  | "Random"
  | { readonly FixedSeat: number }
  | { readonly HolderOfCard: number };

export interface SetupSpec {
  readonly shuffle_cluster_kappa: number;
  readonly deal_per_seat: number;
  readonly aux0_cards: number;
  readonly aux1_cards: number;
  readonly source_tail_reserve: number;
  readonly boxes?: readonly BoxDecl[];
  readonly init_regs: readonly (readonly [number, number])[];
  readonly init_seat_vars?: readonly InitSeatVarSpec[];
  readonly carry_global_vars?: readonly number[];
  readonly carry_seat_vars?: readonly number[];
  readonly marker_wild: MarkerWildSpec;
  readonly initial_actor: InitialActorPolicy;
  readonly prior_order: readonly number[];
}

export interface ZoneSetupOptions {
  readonly perSeat: number;
  readonly aux0Cards?: number;
  readonly aux1Cards?: number;
  readonly sourceTailReserve?: number;
  readonly shuffleClusterKappa?: number;
  readonly boxes?: readonly BoxDecl[];
  readonly initRegs?: readonly (readonly [number, number])[];
  readonly initSeatVars?: readonly InitSeatVarSpec[];
  readonly carryGlobalVars?: readonly number[];
  readonly carrySeatVars?: readonly number[];
  readonly markerWild?: MarkerWildSpec;
  readonly initialActor?: InitialActorPolicy;
  readonly priorOrder?: readonly number[];
}

export const Zone = {
  setup(opts: ZoneSetupOptions): SetupSpec {
    checkAllowedKeys("Zone.setup", opts, [
      "perSeat",
      "aux0Cards",
      "aux1Cards",
      "sourceTailReserve",
      "shuffleClusterKappa",
      "boxes",
      "initRegs",
      "initSeatVars",
      "carryGlobalVars",
      "carrySeatVars",
      "markerWild",
      "initialActor",
      "priorOrder",
    ]);
    assertInt("Zone.setup", "perSeat", opts.perSeat, 0, 384);
    const aux0 = opts.aux0Cards ?? 0;
    const aux1 = opts.aux1Cards ?? 0;
    const tail = opts.sourceTailReserve ?? 0;
    const kappa = opts.shuffleClusterKappa ?? 0;
    assertInt("Zone.setup", "aux0Cards", aux0, 0, 384);
    assertInt("Zone.setup", "aux1Cards", aux1, 0, 384);
    assertInt("Zone.setup", "sourceTailReserve", tail, 0, 384);
    assertInt("Zone.setup", "shuffleClusterKappa", kappa, 0, 255);
    const regs = opts.initRegs ?? [];
    for (const [r, v] of regs) {
      assertInt("Zone.setup.initRegs", "reg", r, 0, 15);
      assertInt("Zone.setup.initRegs", "val", v, -1_000_000, 1_000_000);
    }
    return {
      shuffle_cluster_kappa: kappa,
      deal_per_seat: opts.perSeat,
      aux0_cards: aux0,
      aux1_cards: aux1,
      source_tail_reserve: tail,
      boxes: opts.boxes ? [...opts.boxes] : [],
      init_regs: regs,
      init_seat_vars: opts.initSeatVars ? [...opts.initSeatVars] : [],
      carry_global_vars: opts.carryGlobalVars ? [...opts.carryGlobalVars] : [],
      carry_seat_vars: opts.carrySeatVars ? [...opts.carrySeatVars] : [],
      marker_wild: opts.markerWild ?? "None",
      initial_actor: opts.initialActor ?? "Random",
      prior_order: opts.priorOrder ? [...opts.priorOrder] : [],
    };
  },
} as const;

// ============================================================================
// 3. Citizen 3: `Money` (Solvency-Bounded Zero-Sum Ledger & Pot)
// ============================================================================

export interface MoneyRuleSpec {
  readonly initial_balance: number;
  readonly ante: number;
  readonly ante_to_pot: boolean;
  readonly allow_negative: boolean;
  readonly cap_win_by_own_money: boolean;
  readonly max_payout: number | null;
  readonly mult_cap: number;
}

export interface MoneyOptions {
  readonly initial?: number;
  readonly ante?: number;
  readonly anteToPot?: boolean;
  readonly allowNegative?: boolean;
  readonly capWinByOwnMoney?: boolean;
  readonly maxPayout?: number | null;
  readonly multCap?: number;
}

export const Money = {
  ledger(opts: MoneyOptions = {}): MoneyRuleSpec {
    checkAllowedKeys("Money.ledger", opts, [
      "initial",
      "ante",
      "anteToPot",
      "allowNegative",
      "capWinByOwnMoney",
      "maxPayout",
      "multCap",
    ]);
    const allowNeg = opts.allowNegative ?? true;
    const init = opts.initial ?? (allowNeg ? 0 : 1000);
    const ante = opts.ante ?? 0;
    const multCap = opts.multCap ?? 64;
    assertInt("Money.ledger", "initial", init, -1_000_000_000, 1_000_000_000);
    assertInt("Money.ledger", "ante", ante, 0, 1_000_000_000);
    assertInt("Money.ledger", "multCap", multCap, 1, 65536);
    if (!allowNeg && init < ante) {
      throw new TypeError(`Money.ledger: initial (${init}) < ante (${ante}) when allowNegative is false`);
    }
    const maxPayout = opts.maxPayout ?? null;
    if (maxPayout !== null) {
      assertInt("Money.ledger", "maxPayout", maxPayout, 1, 1_000_000_000);
    }
    return {
      initial_balance: init,
      ante,
      ante_to_pot: opts.anteToPot ?? false,
      allow_negative: allowNeg,
      cap_win_by_own_money: opts.capWinByOwnMoney ?? false,
      max_payout: maxPayout,
      mult_cap: multCap,
    };
  },
} as const;

// ============================================================================
// 4. Citizen 4: `Pattern` (Multiset Subset & Exact-Partition Algebra)
// ============================================================================

export type AttachmentSpec =
  | "None"
  | "SinglePerStep"
  | "TwoSinglesTotal"
  | "PairPerStep"
  | "TwoPairsTotal";

export type SubsetPatternKind =
  | {
      readonly AdjacencyChain: {
        readonly len_min: number;
        readonly len_max: number;
        readonly tuple_size: number;
        readonly step_delta: number;
        readonly use_coords: boolean;
        readonly max_rank: number;
        readonly same_group: boolean;
        readonly allow_wild: boolean;
        readonly pure_only: boolean;
        readonly attach: AttachmentSpec;
      };
    }
  | {
      readonly UniformTupleScale: {
        readonly min_len: number;
        readonly max_len: number;
        readonly max_rank: number;
        readonly tier_base: number;
        readonly tier_step: number;
        readonly allow_wild: boolean;
        readonly wild_tier_offset: number;
      };
    }
  | {
      readonly ExactMultiset: {
        readonly required: readonly (readonly [number, number])[];
      };
    };

export interface SubsetPatternSpec {
  readonly id: number;
  readonly name: string;
  readonly macro_bucket: number;
  readonly tier: number;
  readonly kind: SubsetPatternKind;
}

export type PartitionPatternSpec =
  | {
      readonly ChainTuplePlusPair: {
        readonly name: string;
        readonly chain_groups_mask: number;
        readonly allow_triplets: boolean;
      };
    }
  | {
      readonly UniformPairs: {
        readonly name: string;
        readonly pair_count: number;
        readonly allow_quad_as_two: boolean;
      };
    }
  | {
      readonly CoverSetPlusOneDup: {
        readonly name: string;
        readonly required_ids: readonly number[];
      };
    };

export const Pattern = {
  adjacencyChain(opts: {
    readonly name: string;
    readonly bucket: number;
    readonly tier?: number;
    readonly lenMin: number;
    readonly lenMax: number;
    readonly tupleSize: number;
    readonly stepDelta: number;
    readonly useCoords?: boolean;
    readonly maxRank?: number;
    readonly sameGroup?: boolean;
    readonly allowWild?: boolean;
    readonly pureOnly?: boolean;
    readonly attach?: AttachmentSpec;
  }): SubsetPatternSpec {
    checkAllowedKeys("Pattern.adjacencyChain", opts, [
      "name",
      "bucket",
      "tier",
      "lenMin",
      "lenMax",
      "tupleSize",
      "stepDelta",
      "useCoords",
      "maxRank",
      "sameGroup",
      "allowWild",
      "pureOnly",
      "attach",
    ]);
    assertInt("Pattern.adjacencyChain", "bucket", opts.bucket, 0, 31);
    assertInt("Pattern.adjacencyChain", "lenMin", opts.lenMin, 1, 24);
    assertInt("Pattern.adjacencyChain", "lenMax", opts.lenMax, opts.lenMin, 24);
    assertInt("Pattern.adjacencyChain", "tupleSize", opts.tupleSize, 1, 24);
    assertInt("Pattern.adjacencyChain", "stepDelta", opts.stepDelta, 0, 64);
    return {
      id: 0,
      name: opts.name,
      macro_bucket: opts.bucket,
      tier: opts.tier ?? 0,
      kind: {
        AdjacencyChain: {
          len_min: opts.lenMin,
          len_max: opts.lenMax,
          tuple_size: opts.tupleSize,
          step_delta: opts.stepDelta,
          use_coords: opts.useCoords ?? false,
          max_rank: opts.maxRank ?? 255,
          same_group: opts.sameGroup ?? false,
          allow_wild: opts.allowWild ?? true,
          pure_only: opts.pureOnly ?? false,
          attach: opts.attach ?? "None",
        },
      },
    };
  },

  uniformScale(opts: {
    readonly name: string;
    readonly bucket: number;
    readonly minLen: number;
    readonly maxLen: number;
    readonly maxRank?: number;
    readonly tierBase?: number;
    readonly tierStep?: number;
    readonly allowWild?: boolean;
    readonly wildTierOffset?: number;
  }): SubsetPatternSpec {
    checkAllowedKeys("Pattern.uniformScale", opts, [
      "name",
      "bucket",
      "minLen",
      "maxLen",
      "maxRank",
      "tierBase",
      "tierStep",
      "allowWild",
      "wildTierOffset",
    ]);
    assertInt("Pattern.uniformScale", "minLen", opts.minLen, 2, 32);
    assertInt("Pattern.uniformScale", "maxLen", opts.maxLen, opts.minLen, 32);
    const tierBase = opts.tierBase ?? 1;
    assertInt("Pattern.uniformScale", "tierBase", tierBase, 1, 31);
    return {
      id: 0,
      name: opts.name,
      macro_bucket: opts.bucket,
      tier: tierBase,
      kind: {
        UniformTupleScale: {
          min_len: opts.minLen,
          max_len: opts.maxLen,
          max_rank: opts.maxRank ?? 255,
          tier_base: tierBase,
          tier_step: opts.tierStep ?? 1,
          allow_wild: opts.allowWild ?? true,
          wild_tier_offset: opts.wildTierOffset ?? 0,
        },
      },
    };
  },

  exactMultiset(opts: {
    readonly name: string;
    readonly bucket: number;
    readonly tier: number;
    readonly required: readonly (readonly [number, number])[];
  }): SubsetPatternSpec {
    checkAllowedKeys("Pattern.exactMultiset", opts, ["name", "bucket", "tier", "required"]);
    if (!Array.isArray(opts.required) || opts.required.length === 0) {
      throw new TypeError("Pattern.exactMultiset: 'required' must be non-empty");
    }
    assertInt("Pattern.exactMultiset", "tier", opts.tier, 1, 15);
    return {
      id: 0,
      name: opts.name,
      macro_bucket: opts.bucket,
      tier: opts.tier,
      kind: { ExactMultiset: { required: opts.required } },
    };
  },

  chainTuplePlusPair(name: string, chainGroupsMask: number, allowTriplets = true): PartitionPatternSpec {
    assertInt("Pattern.chainTuplePlusPair", "chainGroupsMask", chainGroupsMask, 0, 0xffff);
    return {
      ChainTuplePlusPair: {
        name,
        chain_groups_mask: chainGroupsMask,
        allow_triplets: allowTriplets,
      },
    };
  },

  uniformPairs(name: string, pairCount: number, allowQuadAsTwo = true): PartitionPatternSpec {
    assertInt("Pattern.uniformPairs", "pairCount", pairCount, 1, 16);
    return {
      UniformPairs: {
        name,
        pair_count: pairCount,
        allow_quad_as_two: allowQuadAsTwo,
      },
    };
  },

  coverSetPlusDup(name: string, requiredIds: readonly number[]): PartitionPatternSpec {
    if (requiredIds.length === 0) {
      throw new TypeError("Pattern.coverSetPlusDup: 'requiredIds' cannot be empty");
    }
    return {
      CoverSetPlusOneDup: {
        name,
        required_ids: [...requiredIds],
      },
    };
  },
} as const;

// ============================================================================
// 5. Citizen 5: `Block` (Labeled Basic-Block Control-Flow Graph)
// ============================================================================

export type SeatRef =
  | { readonly Fixed: number }
  | "CurrentActor"
  | "PivotSeat"
  | { readonly PriorOrderIndex: number }
  | { readonly FromGlobalVar: number };

export const Seat = {
  fixed(seat: number): SeatRef {
    assertInt("Seat.fixed", "seat", seat, 0, 9);
    return { Fixed: seat };
  },
  current(): SeatRef {
    return "CurrentActor";
  },
  pivot(): SeatRef {
    return "PivotSeat";
  },
  priorOrder(relIdx: number): SeatRef {
    assertInt("Seat.priorOrder", "relIdx", relIdx, -10, 9);
    return { PriorOrderIndex: relIdx };
  },
  fromVar(reg: number): SeatRef {
    assertInt("Seat.fromVar", "reg", reg, 0, 15);
    return { FromGlobalVar: reg };
  },
} as const;

export type GuardCond =
  | { readonly PriorOrderMinLen: number }
  | { readonly SamePartitionGroup: { readonly a: SeatRef; readonly b: SeatRef } }
  | {
      readonly PartitionCardCountAtLeast: {
        readonly seat: SeatRef;
        readonly card_id: number;
        readonly min_count: number;
      };
    }
  | {
      readonly SeatCardCountAtLeast: {
        readonly seat: SeatRef;
        readonly card_id: number;
        readonly min_count: number;
      };
    }
  | { readonly RegAtLeast: { readonly reg: number; readonly min_val: number } }
  | { readonly SeatVarAtLeast: { readonly seat: SeatRef; readonly reg: number; readonly min_val: number } }
  | { readonly CmpVars: { readonly op: CmpOp; readonly lhs: VarOperand; readonly rhs: VarOperand } }
  | { readonly BoxSiteOccupied: { readonly box_addr: BoxAddr; readonly site: VarOperand } };

export type CmpOp = "Eq" | "Ne" | "Lt" | "Le" | "Gt" | "Ge";
export type AluBinOp = "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Min" | "Max" | "BitAnd" | "BitOr" | "CmpEq" | "CmpGt" | "CmpGe";
export type ReduceMode = "Sum" | "Max" | "Min" | "CountNonZero" | "ArgMaxSeat";

export type VarOperand =
  | { readonly Const: number }
  | { readonly GlobalVar: number }
  | { readonly SeatVar: { readonly seat: SeatRef; readonly reg: number } }
  | { readonly MoneyBalance: SeatRef }
  | "MoneyPot"
  | { readonly BoxCount: BoxAddr }
  | "NumSeats"
  | { readonly SeatIndex: SeatRef }
  | "FrameDepth"
  | "RedealCount"
  | "FinishCount"
  | "UnfinishedCount"
  | "LastActionOpCode"
  | "LastActionActor"
  | "LastActionTier"
  | "LastActionParam"
  | { readonly PartitionGroupOf: SeatRef }
  | { readonly PartitionGroupFinished: SeatRef }
  | { readonly EmitCount: SeatRef }
  | "NonPivotEmitSum"
  | "TrickPlaysTaken"
  | "InterruptPendingCount"
  | "IsTerminalState"
  | { readonly CardAttr: { readonly type_reg: number; readonly col: number } }
  | { readonly IsSeatActive: SeatRef }
  | { readonly NextActiveSeat: SeatRef }
  | "ActiveSeatCount"
  | { readonly ActiveGroupCount: number }
  | { readonly BoxHasAttrCol: { readonly box_addr: BoxAddr; readonly col: number; readonly val: number } };

export const Op = {
  const(v: number): VarOperand { return { Const: v }; },
  global(r: number): VarOperand { return { GlobalVar: r }; },
  seat(seat: SeatRef, reg: number): VarOperand { return { SeatVar: { seat, reg } }; },
  balance(seat: SeatRef): VarOperand { return { MoneyBalance: seat }; },
  pot(): VarOperand { return "MoneyPot"; },
  boxCount(addr: BoxAddr): VarOperand { return { BoxCount: addr }; },
  numSeats(): VarOperand { return "NumSeats"; },
  seatIndex(seat: SeatRef): VarOperand { return { SeatIndex: seat }; },
  frameDepth(): VarOperand { return "FrameDepth"; },
  redealCount(): VarOperand { return "RedealCount"; },
  finishCount(): VarOperand { return "FinishCount"; },
  unfinishedCount(): VarOperand { return "UnfinishedCount"; },
  lastActionOpCode(): VarOperand { return "LastActionOpCode"; },
  lastActionActor(): VarOperand { return "LastActionActor"; },
  lastActionTier(): VarOperand { return "LastActionTier"; },
  lastActionParam(): VarOperand { return "LastActionParam"; },
  partitionGroupOf(seat: SeatRef): VarOperand { return { PartitionGroupOf: seat }; },
  partitionGroupFinished(seat: SeatRef): VarOperand { return { PartitionGroupFinished: seat }; },
  emitCount(seat: SeatRef): VarOperand { return { EmitCount: seat }; },
  nonPivotEmitSum(): VarOperand { return "NonPivotEmitSum"; },
  trickPlaysTaken(): VarOperand { return "TrickPlaysTaken"; },
  interruptPendingCount(): VarOperand { return "InterruptPendingCount"; },
  isTerminalState(): VarOperand { return "IsTerminalState"; },
  cardAttr(typeReg: number, col: number): VarOperand { return { CardAttr: { type_reg: typeReg, col } }; },
  isSeatActive(seat: SeatRef): VarOperand { return { IsSeatActive: seat }; },
  nextActiveSeat(seat: SeatRef): VarOperand { return { NextActiveSeat: seat }; },
  activeSeatCount(): VarOperand { return "ActiveSeatCount"; },
  activeGroupCount(grp: number): VarOperand { return { ActiveGroupCount: grp }; },
  boxHasAttrCol(boxAddr: BoxAddr, col: number, val: number): VarOperand { return { BoxHasAttrCol: { box_addr: boxAddr, col, val } }; },
} as const;

export type VarDest =
  | { readonly GlobalVar: number }
  | { readonly SeatVar: { readonly target: SeatTarget; readonly reg: number } };

export const Dest = {
  global(r: number): VarDest { return { GlobalVar: r }; },
  seat(target: SeatTarget, reg: number): VarDest { return { SeatVar: { target, reg } }; },
} as const;

export type SiteSel =
  | "Any"
  | "Top"
  | "Bottom"
  | { readonly Exact: number }
  | { readonly FromVar: number };

export const Site = {
  any(): SiteSel { return "Any"; },
  top(): SiteSel { return "Top"; },
  bottom(): SiteSel { return "Bottom"; },
  exact(idx: number): SiteSel { return { Exact: idx }; },
  fromVar(reg: number): SiteSel { return { FromVar: reg }; },
} as const;

export const Guard = {
  priorOrderMinLen(minLen: number): GuardCond {
    assertInt("Guard.priorOrderMinLen", "minLen", minLen, 1, 10);
    return { PriorOrderMinLen: minLen };
  },
  samePartitionGroup(a: SeatRef, b: SeatRef): GuardCond {
    return { SamePartitionGroup: { a, b } };
  },
  partitionCardCountAtLeast(seat: SeatRef, cardId: number, minCount: number): GuardCond {
    assertInt("Guard.partitionCardCountAtLeast", "cardId", cardId, 0, 127);
    assertInt("Guard.partitionCardCountAtLeast", "minCount", minCount, 1, 64);
    return { PartitionCardCountAtLeast: { seat, card_id: cardId, min_count: minCount } };
  },
  seatCardCountAtLeast(seat: SeatRef, cardId: number, minCount: number): GuardCond {
    assertInt("Guard.seatCardCountAtLeast", "cardId", cardId, 0, 127);
    assertInt("Guard.seatCardCountAtLeast", "minCount", minCount, 1, 64);
    return { SeatCardCountAtLeast: { seat, card_id: cardId, min_count: minCount } };
  },
  regAtLeast(reg: number, minVal: number): GuardCond {
    assertInt("Guard.regAtLeast", "reg", reg, 0, 15);
    return { RegAtLeast: { reg, min_val: minVal } };
  },
  seatVarAtLeast(seat: SeatRef, reg: number, minVal: number): GuardCond {
    assertInt("Guard.seatVarAtLeast", "reg", reg, 0, 7);
    return { SeatVarAtLeast: { seat, reg, min_val: minVal } };
  },
  cmpVars(op: CmpOp, lhs: VarOperand, rhs: VarOperand): GuardCond {
    return { CmpVars: { op, lhs, rhs } };
  },
  boxSiteOccupied(boxAddr: BoxAddr, site: VarOperand): GuardCond {
    return { BoxSiteOccupied: { box_addr: boxAddr, site } };
  },
} as const;

export type CountSource =
  | { readonly Fixed: number }
  | { readonly GlobalVar: number }
  | { readonly SeatVar: number };

export const Count = {
  fixed(n: number): CountSource {
    assertInt("Count.fixed", "n", n, 0, 64);
    return { Fixed: n };
  },
  globalVar(reg: number): CountSource {
    assertInt("Count.globalVar", "reg", reg, 0, 15);
    return { GlobalVar: reg };
  },
  seatVar(reg: number): CountSource {
    assertInt("Count.seatVar", "reg", reg, 0, 7);
    return { SeatVar: reg };
  },
} as const;

export type SelectorExtremum = "Any" | "HighestEffRankNonWild" | "LowestEffRankNonWild";

export interface ItemSelector {
  readonly min_count: CountSource;
  readonly max_count: CountSource;
  readonly same_group: boolean;
  readonly groups_mask: number;
  readonly min_base_rank: number;
  readonly max_base_rank: number;
  readonly extremum: SelectorExtremum;
  readonly forbid_seat_mask_var: number | null;
}

export const Selector = {
  items(opts: {
    readonly minCount: CountSource;
    readonly maxCount?: CountSource;
    readonly sameGroup?: boolean;
    readonly groupsMask?: number;
    readonly minBaseRank?: number;
    readonly maxBaseRank?: number;
    readonly extremum?: SelectorExtremum;
    readonly forbidSeatMaskVar?: number | null;
  }): ItemSelector {
    return {
      min_count: opts.minCount,
      max_count: opts.maxCount ?? opts.minCount,
      same_group: opts.sameGroup ?? false,
      groups_mask: opts.groupsMask ?? 0xffff,
      min_base_rank: opts.minBaseRank ?? -32000,
      max_base_rank: opts.maxBaseRank ?? 32000,
      extremum: opts.extremum ?? "Any",
      forbid_seat_mask_var: opts.forbidSeatMaskVar ?? null,
    };
  },
  highestEffRankNonWild(): ItemSelector {
    return Selector.items({ minCount: Count.fixed(1), maxCount: Count.fixed(1), extremum: "HighestEffRankNonWild" });
  },
  baseRankAtMost(maxBaseRank: number): ItemSelector {
    return Selector.items({ minCount: Count.fixed(1), maxCount: Count.fixed(1), maxBaseRank });
  },
} as const;

export type PlayerScheduleMode = { readonly Single: SeatRef } | "SimultaneousAll";

export interface DiscreteOptionSpec {
  readonly param: number;
  readonly tier_tag?: number;
  readonly min_money?: number;
  readonly min_var_gt?: VarOperand | null;
}

export type MatrixSettleSpec =
  | { readonly PivotAsymmetricZeroSum: { readonly unit_stake: number } }
  | {
      readonly PartitionFinishOrder: {
        readonly both_top_stake: number;
        readonly first_third_stake: number;
        readonly first_last_stake: number;
      };
    }
  | { readonly CapturedScoreDiff: { readonly stake_per_point: number } }
  | { readonly ReadyPartitions: { readonly stake: number } }
  | { readonly PartitionWin: { readonly is_self: boolean; readonly stake: number } }
  | { readonly InstantAllUnfinished: { readonly stake: number } }
  | { readonly DirectInterruptEdge: { readonly stake: number } }
  | {
      readonly CapturedTrickScores: {
        readonly aux0_mult_single?: number;
        readonly aux0_mult_pair?: number;
        readonly non_pivot_target_score: number;
        readonly score_step?: number;
        readonly unit_stake: number;
      };
    }
  | { readonly WinningGroupZeroSum: { readonly winning_group: VarOperand; readonly unit_stake: number } };

export type KeeperMicroOp =
  | { readonly SetGlobalVar: { readonly reg: number; readonly val: number; readonly add: boolean; readonly vis: BoxVisSpec } }
  | { readonly SetSeatVar: { readonly target: SeatTarget; readonly reg: number; readonly val: number; readonly add: boolean; readonly vis: BoxVisSpec } }
  | { readonly SetVisVar: { readonly is_seat: boolean; readonly target: SeatTarget; readonly reg: number; readonly vis: BoxVisSpec } }
  | {
      readonly MoveBox: {
        readonly from_box: BoxAddr;
        readonly to_box: BoxAddr;
        readonly from_site?: SiteSel;
        readonly to_site?: SiteSel;
        readonly ring_offset: number | null;
        readonly max_items: CountSource | null;
        readonly vis: BoxVisSpec;
        readonly set_group_reg_from_last: number | null;
        readonly set_pivot_to: SeatRef | null;
      };
    }
  | { readonly AluCompute: { readonly dst: VarDest; readonly op: AluBinOp; readonly lhs: VarOperand; readonly rhs: VarOperand; readonly vis?: BoxVisSpec } }
  | { readonly ReduceSeats: { readonly dst: VarDest; readonly reg: number; readonly mode: ReduceMode; readonly filter_nonzero_reg?: number | null } }
  | { readonly TransferMoneyVar: { readonly from_seat?: SeatRef | null; readonly to_seat?: SeatRef | null; readonly amount: VarOperand } }
  | { readonly QueryBestPattern: { readonly box_a: BoxAddr; readonly box_b?: BoxAddr | null; readonly out_score_var: VarDest } }
  | { readonly QuerySitePiece: { readonly box_addr: BoxAddr; readonly site: VarOperand; readonly out_type_var?: VarDest | null; readonly out_rank_var?: VarDest | null } }
  | { readonly SetCurrentSeat: { readonly seat: SeatRef; readonly step_offset?: number } }
  | { readonly SetTerminal: { readonly winning_group_var?: VarOperand | null } }
  | { readonly FindCardHolder: { readonly card_id: number; readonly out_var: VarDest } }
  | { readonly SetPartition: { readonly target: SeatTarget; readonly group: VarOperand; readonly vis?: BoxVisSpec; readonly set_pivot?: boolean } }
  | { readonly SetPartitionByVar: { readonly seat_var: VarOperand; readonly group: VarOperand; readonly vis?: BoxVisSpec; readonly set_pivot?: boolean } }
  | { readonly ExposeBox: { readonly target_box: BoxAddr; readonly vis?: BoxVisSpec } }
  | { readonly ScaleMoney: { readonly target_seat?: SeatRef | null; readonly factor: VarOperand; readonly is_floor?: boolean } }
  | { readonly ApplySeatMultipliers: { readonly factor_seat_reg: number; readonly expose_flag_seat_reg?: number | null } }
  | { readonly ConfigCardMask: { readonly is_reveal_on_emit?: boolean; readonly card_ids: readonly number[] } }
  | { readonly ResetSubsetRound: { readonly set_actor_to_pivot?: boolean } }
  | { readonly RouteAfterSubsetEmit: { readonly non_pivot_threshold_reg?: number | null; readonly opposite_priority_offset?: number | null; readonly collect_staging_score?: boolean } }
  | { readonly AdvanceSubsetPass: { readonly collect_staging_score?: boolean; readonly opposite_priority_offset?: number | null } }
  | { readonly SettleMatrix: { readonly rule: MatrixSettleSpec } }
  | { readonly AdvanceNextUnfinished: { readonly from_interrupt_source?: boolean } }
  | { readonly PreparePartitionClaimInterrupt: { readonly chain_groups_mask: number; readonly chain_next_seat_only: boolean; readonly allow_triplet_claim: boolean; readonly allow_quad_claim: boolean } }
  | { readonly ResetTrickRound: { readonly set_leader_to_pivot?: boolean } }
  | "CompleteTrickRound"
  | { readonly EliminateSeat: { readonly seat: SeatRef } };

export type YieldSchedule =
  | { readonly Single: SeatRef }
  | "SimultaneousAll"
  | { readonly PriorityInterrupt: { readonly origin_seat: SeatRef; readonly on_all_pass_block: string; readonly push_return_block?: string | null } };

export type SiteFilter =
  | "EmptyOnly"
  | "OccupiedOnly"
  | { readonly AdjacentAlongEdges: { readonly box_decl_slot: number; readonly per_seat?: boolean; readonly from_site_var: VarOperand; readonly allow_occupied?: boolean } };

export type TargetScope =
  | "SelfSeat"
  | "OtherActive"
  | "OtherActiveNonEmpty"
  | { readonly OtherActiveWithPublicSite: { readonly site: number; readonly occupied: boolean; readonly require_subtarget_within_reg?: number | null } }
  | { readonly EmptyPublicSiteFromAttr1: { readonly self_only?: boolean } };

export type DistLimit =
  | "Unbounded"
  | { readonly MaxConst: number }
  | { readonly MaxActorSeatVar: number };

export interface ItemTargetFilter {
  readonly match_attr0: number;
  readonly actor_reg_lt_reg?: readonly [number, number] | null;
  readonly actor_reg_lt_const?: readonly [number, number] | null;
  readonly bypass_nonzero_reg?: number | null;
  readonly target_scope?: TargetScope;
  readonly dist_limit?: DistLimit;
  readonly dist_out_mod_reg?: number | null;
  readonly dist_in_mod_reg?: number | null;
  readonly install_to_target_public_site_attr1?: boolean;
}

export type YieldDomain =
  | { readonly IntRange: { readonly min_val: VarOperand; readonly max_val: VarOperand; readonly step_unit?: number; readonly allow_pass?: boolean; readonly out_var: VarDest } }
  | {
      readonly DiscreteOptions: {
        readonly options: readonly DiscreteOptionSpec[];
        readonly allow_pass?: boolean;
        readonly instant_max_if_card_count?: readonly [number, number] | null;
        readonly out_var: VarDest;
        readonly out_tier_var?: VarDest | null;
      };
    }
  | { readonly BoardSite: { readonly target_box: BoxAddr; readonly site_filter: SiteFilter; readonly move_from_box?: BoxAddr | null; readonly move_from_site?: SiteSel; readonly allow_pass?: boolean; readonly out_site_var: VarDest; readonly vis?: BoxVisSpec } }
  | { readonly VpuSubsetCompare: { readonly allow_pass?: boolean; readonly collect_staging_score?: boolean } }
  | { readonly VpuPartitionTurn: { readonly allow_quad_claim?: boolean } }
  | { readonly VpuPartitionClaim: { readonly chain_groups_mask: number; readonly chain_next_seat_only: boolean; readonly allow_triplet_claim: boolean; readonly allow_quad_claim: boolean } }
  | { readonly VpuGroupTrickPlay: { readonly dominant_group: number } }
  | {
      readonly BoxItemTarget: {
        readonly from_box: BoxAddr;
        readonly to_box: BoxAddr;
        readonly vis?: BoxVisSpec;
        readonly allow_pass?: boolean;
        readonly dynamic_attr_filter?: readonly [number, VarOperand] | null;
        readonly filters?: readonly ItemTargetFilter[];
        readonly out_card_var: VarDest;
        readonly out_target_var?: VarDest | null;
        readonly out_subtarget_var?: VarDest | null;
      };
    };

export type RandomMicroOp =
  | { readonly ShuffleBox: { readonly target_box: BoxAddr } }
  | {
      readonly RollVar: {
        readonly seat: SeatRef | null;
        readonly reg: number;
        readonly min_val: number;
        readonly max_val: number;
        readonly vis: BoxVisSpec;
      };
    }
  | "RedealEpisode"
  | { readonly PermutePartitions: { readonly role_groups: readonly number[]; readonly pivot_public?: boolean } }
  | {
      readonly DrawBox: {
        readonly from_box: BoxAddr;
        readonly to_box: BoxAddr;
        readonly recycle_from_box?: BoxAddr | null;
        readonly count: VarOperand;
        readonly vis?: BoxVisSpec;
        readonly out_last_type_var?: VarDest | null;
      };
    };

export type BlockKind =
  | {
      readonly GuardJump: {
        readonly cond: GuardCond;
        readonly set_pivot_on_true: SeatRef | null;
        readonly then_block: string;
        readonly else_block: string;
      };
    }
  | { readonly KeeperOp: { readonly op: KeeperMicroOp; readonly next_block: string } }
  | { readonly RandomOp: { readonly op: RandomMicroOp; readonly next_block: string } }
  | {
      readonly PlayerSelect: {
        readonly mode: PlayerScheduleMode;
        readonly from_box: BoxAddr;
        readonly to_box: BoxAddr;
        readonly selector: ItemSelector;
        readonly vis: BoxVisSpec;
        readonly set_group_reg_from_last: number | null;
        readonly set_pivot_to: SeatRef | null;
        readonly record_to_seat_mask_var: number | null;
        readonly next_block: string;
      };
    }
  | { readonly CallSub: { readonly target_block: string; readonly return_block: string; readonly restore_actor?: boolean } }
  | { readonly RetSub: { readonly fallback_block?: string } }
  | { readonly PlayerYield: { readonly schedule: YieldSchedule; readonly domain: YieldDomain; readonly next_block: string } };

export interface BlockSpec {
  readonly id: string;
  readonly kind: BlockKind;
}

export const Block = {
  guardJump(
    id: string,
    opts: {
      readonly cond: GuardCond;
      readonly setPivotOnTrue?: SeatRef | null;
      readonly thenBlock: string;
      readonly elseBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.guardJump", opts, ["cond", "setPivotOnTrue", "thenBlock", "elseBlock"]);
    return {
      id,
      kind: {
        GuardJump: {
          cond: opts.cond,
          set_pivot_on_true: opts.setPivotOnTrue ?? null,
          then_block: opts.thenBlock,
          else_block: opts.elseBlock,
        },
      },
    };
  },

  keeperOp(id: string, opts: { readonly op: KeeperMicroOp; readonly nextBlock: string }): BlockSpec {
    checkAllowedKeys("Block.keeperOp", opts, ["op", "nextBlock"]);
    return { id, kind: { KeeperOp: { op: opts.op, next_block: opts.nextBlock } } };
  },

  randomOp(id: string, opts: { readonly op: RandomMicroOp; readonly nextBlock: string }): BlockSpec {
    checkAllowedKeys("Block.randomOp", opts, ["op", "nextBlock"]);
    return { id, kind: { RandomOp: { op: opts.op, next_block: opts.nextBlock } } };
  },

  playerSelect(
    id: string,
    opts: {
      readonly mode: PlayerScheduleMode;
      readonly fromBox: BoxAddr;
      readonly toBox: BoxAddr;
      readonly selector: ItemSelector;
      readonly vis?: BoxVisSpec;
      readonly setGroupRegFromLast?: number | null;
      readonly setPivotTo?: SeatRef | null;
      readonly recordToSeatMaskVar?: number | null;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.playerSelect", opts, [
      "mode",
      "fromBox",
      "toBox",
      "selector",
      "vis",
      "setGroupRegFromLast",
      "setPivotTo",
      "recordToSeatMaskVar",
      "nextBlock",
    ]);
    return {
      id,
      kind: {
        PlayerSelect: {
          mode: opts.mode,
          from_box: opts.fromBox,
          to_box: opts.toBox,
          selector: opts.selector,
          vis: opts.vis ?? "PublicAll",
          set_group_reg_from_last: opts.setGroupRegFromLast ?? null,
          set_pivot_to: opts.setPivotTo ?? null,
          record_to_seat_mask_var: opts.recordToSeatMaskVar ?? null,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  callSub(id: string, opts: { readonly targetBlock: string; readonly returnBlock: string; readonly restoreActor?: boolean }): BlockSpec {
    checkAllowedKeys("Block.callSub", opts, ["targetBlock", "returnBlock", "restoreActor"]);
    return { id, kind: { CallSub: { target_block: opts.targetBlock, return_block: opts.returnBlock, restore_actor: opts.restoreActor ?? false } } };
  },

  retSub(id: string, opts: { readonly fallbackBlock?: string } = {}): BlockSpec {
    checkAllowedKeys("Block.retSub", opts, ["fallbackBlock"]);
    return { id, kind: { RetSub: { fallback_block: opts.fallbackBlock ?? "" } } };
  },

  playerYield(id: string, opts: { readonly schedule: YieldSchedule; readonly domain: YieldDomain; readonly nextBlock: string }): BlockSpec {
    checkAllowedKeys("Block.playerYield", opts, ["schedule", "domain", "nextBlock"]);
    return { id, kind: { PlayerYield: { schedule: opts.schedule, domain: opts.domain, next_block: opts.nextBlock } } };
  },
} as const;

export interface VmProgramSpec {
  readonly title: string;
  readonly num_seats: number;
  readonly max_steps_guard: number;
  readonly cards: readonly CardDef[];
  readonly partition_mode: PartitionMode;
  readonly money: MoneyRuleSpec;
  readonly wild_selector: WildSelector;
  readonly rank_remap: RankRemap;
  readonly group_remap: GroupRemap;
  readonly subset_patterns: readonly SubsetPatternSpec[];
  readonly partition_patterns: readonly PartitionPatternSpec[];
  readonly setup: SetupSpec;
  readonly blocks: readonly BlockSpec[];
}

export interface ProgramInput {
  readonly title: string;
  readonly seats: number;
  readonly maxStepsGuard?: number;
  readonly cards: readonly CardDef[];
  readonly partitionMode: PartitionMode;
  readonly money?: MoneyRuleSpec;
  readonly wildSelector?: WildSelector;
  readonly rankRemap?: RankRemap;
  readonly groupRemap?: GroupRemap;
  readonly subsetPatterns?: readonly SubsetPatternSpec[];
  readonly partitionPatterns?: readonly PartitionPatternSpec[];
  readonly setup: SetupSpec;
  readonly blocks: readonly (BlockSpec | readonly BlockSpec[])[];
}

export function defineProgram(cfg: ProgramInput): VmProgramSpec {
  checkAllowedKeys("defineProgram", cfg, [
    "title",
    "seats",
    "maxStepsGuard",
    "cards",
    "partitionMode",
    "money",
    "wildSelector",
    "rankRemap",
    "groupRemap",
    "subsetPatterns",
    "partitionPatterns",
    "setup",
    "blocks",
  ]);
  assertInt("defineProgram", "seats", cfg.seats, 2, 10);
  const cards = Card.reindex(cfg.cards);
  if (!Array.isArray(cfg.blocks) || cfg.blocks.length === 0) {
    throw new TypeError("defineProgram: 'blocks' must contain at least one basic block");
  }
  const flatBlocks: BlockSpec[] = cfg.blocks.flatMap((b) => (Array.isArray(b) ? [...b] : [b]));
  if (flatBlocks.length === 0) {
    throw new TypeError("defineProgram: flattened 'blocks' cannot be empty");
  }
  const subsetPatterns = (cfg.subsetPatterns ?? []).map((p, idx) => ({ ...p, id: idx }));

  return {
    title: cfg.title,
    num_seats: cfg.seats,
    max_steps_guard: cfg.maxStepsGuard ?? 600,
    cards,
    partition_mode: cfg.partitionMode,
    money: cfg.money ?? Money.ledger(),
    wild_selector: cfg.wildSelector ?? "None",
    rank_remap: cfg.rankRemap ?? "None",
    group_remap: cfg.groupRemap ?? "None",
    subset_patterns: subsetPatterns,
    partition_patterns: cfg.partitionPatterns ? [...cfg.partitionPatterns] : [],
    setup: cfg.setup,
    blocks: flatBlocks,
  };
}
