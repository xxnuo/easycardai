/**
 * `stdlib/core.ts` — Pure 5 Computer-Science Primitives Interface for `unigame-vm` v0.7.
 *
 * Primitives: `Piece` (`Card`), Permissioned `Box` (`Zone`), Scoped/Carry `Var` & `Money`,
 * `Matcher` (`ItemSelector` & `Pattern`), and 3-Role (`keeper` / `random` / `player`) `Block` Automaton.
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
    assertInt("Card.def", "group", group, -1, 31);
    assertInt("Card.def", "rank", input.rank, -32, 256);
    assertInt("Card.def", "count", count, 1, 64);
    assertInt("Card.def", "score", score, -1000, 1000);
    assertInt("Card.def", "backGroup", backGroup, 0, 15);
    if (!Array.isArray(coords) || coords.length !== 2) {
      throw new TypeError("Card.def: 'coords' must be a [number, number] tuple");
    }
    assertInt("Card.def", "coords[0]", coords[0], -1, 31);
    assertInt("Card.def", "coords[1]", coords[1], -1, 31);
    return {
      id: input.id ?? 0,
      label: input.label,
      group,
      rank: input.rank,
      coords: [coords[0], coords[1]],
      score,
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
  | { readonly PriorOrderIndex: number };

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
  | "FrameDepth";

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
  | { readonly SetTerminal: { readonly winning_group_var?: VarOperand | null } };

export type YieldSchedule =
  | { readonly Single: SeatRef }
  | "SimultaneousAll"
  | { readonly PriorityInterrupt: { readonly origin_seat: SeatRef; readonly on_all_pass_block: string; readonly push_return_block?: string | null } };

export type SiteFilter =
  | "EmptyOnly"
  | "OccupiedOnly"
  | { readonly AdjacentAlongEdges: { readonly box_decl_slot: number; readonly per_seat?: boolean; readonly from_site_var: VarOperand; readonly allow_occupied?: boolean } };

export type YieldDomain =
  | { readonly IntRange: { readonly min_val: VarOperand; readonly max_val: VarOperand; readonly step_unit?: number; readonly allow_pass?: boolean; readonly out_var: VarDest } }
  | { readonly BoardSite: { readonly target_box: BoxAddr; readonly site_filter: SiteFilter; readonly move_from_box?: BoxAddr | null; readonly move_from_site?: SiteSel; readonly allow_pass?: boolean; readonly out_site_var: VarDest; readonly vis?: BoxVisSpec } };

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
    };

export type CardSelectFilter =
  | "HighestEffRankNonWild"
  | { readonly BaseRankAtMost: number }
  | { readonly AnyCount: { readonly count: number; readonly same_group: boolean } };

export type VisibilityMode = "PublicAll" | "SharedPair" | "TargetOnly";

export interface OptionChoiceSpec {
  readonly scale_factor: number;
  readonly min_money: number;
  readonly expose_private_zone: boolean;
}

export type LoopTerminationSpec =
  | { readonly FirstReachesThreshold: { readonly non_pivot_threshold_reg: number | null } }
  | "PartitionGroupAllFinished";

export type ScaleTriggerSpec =
  | { readonly PivotWonAndOthersZeroEmits: { readonly factor: number } }
  | { readonly NonPivotWonAndPivotAtMostOneEmit: { readonly factor: number } };

export type LoopTransferSpec =
  | { readonly PivotAsymmetricZeroSum: { readonly unit_stake: number } }
  | {
      readonly PartitionFinishOrder: {
        readonly both_top_stake: number;
        readonly first_third_stake: number;
        readonly first_last_stake: number;
      };
    }
  | { readonly CapturedScoreDiff: { readonly stake_per_point: number } };

export type BlockKind =
  | {
      readonly GuardJump: {
        readonly cond: GuardCond;
        readonly set_pivot_on_true: SeatRef | null;
        readonly then_block: string;
        readonly else_block: string;
      };
    }
  | {
      readonly SequentialTransferCard: {
        readonly from_seat: SeatRef;
        readonly to_seat: SeatRef;
        readonly filter: CardSelectFilter;
        readonly visibility: VisibilityMode;
        readonly set_pivot_to: SeatRef | null;
        readonly next_block: string;
      };
    }
  | {
      readonly SimultaneousRotateCards: {
        readonly count: number;
        readonly same_group: boolean;
        readonly offset: number;
        readonly next_block: string;
      };
    }
  | {
      readonly SequentialAuction: {
        readonly max_level: number;
        readonly overbid_scale: number;
        readonly overbid_inc_reg: readonly [number, number] | null;
        readonly expose_aux0_public: boolean;
        readonly redeal_on_all_pass_max: number;
        readonly expose_private_scale: number | null;
        readonly instant_max_if_card_count: readonly [number, number] | null;
        readonly next_block: string;
      };
    }
  | {
      readonly SimultaneousOptions: {
        readonly options: readonly OptionChoiceSpec[];
        readonly next_block: string;
      };
    }
  | {
      readonly SecretPartitionAssign: {
        readonly mode: SecretAssignMode;
        readonly next_block: string;
      };
    }
  | {
      readonly Aux0Exchange: {
        readonly deposit_count: number;
        readonly set_group_reg_from_last: number | null;
        readonly next_block: string;
      };
    }
  | {
      readonly SubsetCompareLoop: {
        readonly allow_pass: boolean;
        readonly scale_min_tier: number | null;
        readonly collect_staging_score: boolean;
        readonly scale_triggers: readonly ScaleTriggerSpec[];
        readonly locked_card_ids?: readonly number[];
        readonly reveal_partition_on_emit_ids?: readonly number[];
        readonly opposite_priority_offset?: number | null;
        readonly termination: LoopTerminationSpec;
        readonly transfer: LoopTransferSpec;
      };
    }
  | {
      readonly DrawInterruptLoop: {
        readonly chain_groups_mask: number;
        readonly chain_next_seat_only: boolean;
        readonly allow_triplet_claim: boolean;
        readonly allow_quad_claim: boolean;
        readonly self_partition_stake: number;
        readonly claim_partition_stake: number;
        readonly quad_instant_stake: number;
        readonly max_completions: number;
        readonly source_empty_ready_stake: number;
      };
    }
  | {
      readonly TrickFollowLoop: {
        readonly trump_group: number;
        readonly aux0_mult_single: number;
        readonly aux0_mult_pair: number;
        readonly non_pivot_target_score: number;
        readonly score_step: number;
        readonly unit_stake: number;
      };
    }
  | {
      readonly TargetedRuleLoop: {
        readonly turn_draw_count: number;
        readonly dying_rescue_tag: number;
        readonly bounty_draw_on_group1_elim: number;
        readonly wipe_pivot_on_group0_elim: boolean;
        readonly unit_stake: number;
        readonly rules: readonly CardBehaviorRule[];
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

export type SecretAssignMode =
  | {
      readonly ByCardHolders: {
        readonly pivot_card: number;
        readonly ally_card: number;
        readonly solo_stake_scale: number;
      };
    }
  | {
      readonly ShuffledRoles: {
        readonly pivot_public: boolean;
        readonly role_groups: readonly number[];
        readonly pivot_init_seat_regs: readonly (readonly [number, number])[];
        readonly other_init_seat_regs: readonly (readonly [number, number])[];
      };
    };

export type CardBehaviorKind =
  | { readonly LimitedStrike: { readonly rate_limit: number; readonly blocked_by_defense2_groups_mask: number; readonly prompt_tag: number; readonly delta_reg0: number } }
  | { readonly ResponseOnly: { readonly response_tag: number } }
  | { readonly RestoreReg0: { readonly delta_reg0: number; readonly rescue_tag: number } }
  | { readonly InstallPersistentSlot: { readonly slot_id: number; readonly reg_idx: number; readonly reg_val: number; readonly unlimited_rate: boolean } }
  | { readonly DrawCards: { readonly count: number; readonly counter_tag: number } }
  | { readonly ExtractFromTarget: { readonly max_distance: number; readonly take_to_actor: boolean; readonly counter_tag: number } }
  | { readonly AlternatingContest: { readonly prompt_tag: number; readonly delta_reg0: number; readonly counter_tag: number } }
  | { readonly BroadcastPromptOthers: { readonly prompt_tag: number; readonly delta_reg0: number; readonly counter_tag: number } }
  | { readonly BroadcastRestoreAll: { readonly delta_reg0: number; readonly counter_tag: number } }
  | { readonly RevealAndDraftAll: { readonly counter_tag: number } }
  | { readonly DelegateSlot0Strike: { readonly prompt_tag: number; readonly delta_reg0: number; readonly counter_tag: number } }
  | { readonly AttachDelayedFlip: { readonly slot_id: number; readonly self_target: boolean; readonly max_distance: number; readonly trigger_groups_mask: number; readonly trigger_min_rank: number; readonly trigger_max_rank: number; readonly skip_play_phase: boolean; readonly trigger_delta_reg0: number; readonly rotate_on_no_trigger: boolean; readonly counter_tag: number } };

export interface CardBehaviorRule {
  readonly card_id: number;
  readonly behavior: CardBehaviorKind;
}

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

  sequentialTransfer(
    id: string,
    opts: {
      readonly fromSeat: SeatRef;
      readonly toSeat: SeatRef;
      readonly filter: CardSelectFilter;
      readonly visibility?: VisibilityMode;
      readonly setPivotTo?: SeatRef | null;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.sequentialTransfer", opts, [
      "fromSeat",
      "toSeat",
      "filter",
      "visibility",
      "setPivotTo",
      "nextBlock",
    ]);
    return {
      id,
      kind: {
        SequentialTransferCard: {
          from_seat: opts.fromSeat,
          to_seat: opts.toSeat,
          filter: opts.filter,
          visibility: opts.visibility ?? "PublicAll",
          set_pivot_to: opts.setPivotTo ?? null,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  simultaneousRotate(
    id: string,
    opts: {
      readonly count: number;
      readonly sameGroup?: boolean;
      readonly offset?: number;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.simultaneousRotate", opts, ["count", "sameGroup", "offset", "nextBlock"]);
    assertInt("Block.simultaneousRotate", "count", opts.count, 1, 4);
    return {
      id,
      kind: {
        SimultaneousRotateCards: {
          count: opts.count,
          same_group: opts.sameGroup ?? false,
          offset: opts.offset ?? 1,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  sequentialAuction(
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
    checkAllowedKeys("Block.sequentialAuction", opts, [
      "maxLevel",
      "overbidScale",
      "overbidIncReg",
      "exposeAux0Public",
      "redealOnAllPassMax",
      "exposePrivateScale",
      "instantMaxIfCardCount",
      "nextBlock",
    ]);
    assertInt("Block.sequentialAuction", "maxLevel", opts.maxLevel, 1, 16);
    return {
      id,
      kind: {
        SequentialAuction: {
          max_level: opts.maxLevel,
          overbid_scale: opts.overbidScale ?? 1,
          overbid_inc_reg: opts.overbidIncReg ?? null,
          expose_aux0_public: opts.exposeAux0Public ?? true,
          redeal_on_all_pass_max: opts.redealOnAllPassMax ?? 0,
          expose_private_scale: opts.exposePrivateScale ?? null,
          instant_max_if_card_count: opts.instantMaxIfCardCount ?? null,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  simultaneousOptions(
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
    checkAllowedKeys("Block.simultaneousOptions", opts, ["options", "nextBlock"]);
    if (!Array.isArray(opts.options) || opts.options.length === 0) {
      throw new TypeError("Block.simultaneousOptions: 'options' must be non-empty");
    }
    return {
      id,
      kind: {
        SimultaneousOptions: {
          options: opts.options.map((o) => ({
            scale_factor: o.scaleFactor,
            min_money: o.minMoney ?? 0,
            expose_private_zone: o.exposePrivateZone ?? false,
          })),
          next_block: opts.nextBlock,
        },
      },
    };
  },

  secretPartitionAssign(
    id: string,
    opts: {
      readonly mode: SecretAssignMode;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.secretPartitionAssign", opts, ["mode", "nextBlock"]);
    return {
      id,
      kind: {
        SecretPartitionAssign: {
          mode: opts.mode,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  aux0Exchange(
    id: string,
    opts: {
      readonly depositCount: number;
      readonly setGroupRegFromLast?: number | null;
      readonly nextBlock: string;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.aux0Exchange", opts, ["depositCount", "setGroupRegFromLast", "nextBlock"]);
    assertInt("Block.aux0Exchange", "depositCount", opts.depositCount, 1, 32);
    return {
      id,
      kind: {
        Aux0Exchange: {
          deposit_count: opts.depositCount,
          set_group_reg_from_last: opts.setGroupRegFromLast ?? null,
          next_block: opts.nextBlock,
        },
      },
    };
  },

  subsetCompareLoop(
    id: string,
    opts: {
      readonly allowPass?: boolean;
      readonly scaleMinTier?: number | null;
      readonly collectStagingScore?: boolean;
      readonly scaleTriggers?: readonly ScaleTriggerSpec[];
      readonly lockedCardIds?: readonly number[];
      readonly revealPartitionOnEmitIds?: readonly number[];
      readonly oppositePriorityOffset?: number | null;
      readonly termination?: LoopTerminationSpec;
      readonly transfer: LoopTransferSpec;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.subsetCompareLoop", opts, [
      "allowPass",
      "scaleMinTier",
      "collectStagingScore",
      "scaleTriggers",
      "lockedCardIds",
      "revealPartitionOnEmitIds",
      "oppositePriorityOffset",
      "termination",
      "transfer",
    ]);
    return {
      id,
      kind: {
        SubsetCompareLoop: {
          allow_pass: opts.allowPass ?? true,
          scale_min_tier: opts.scaleMinTier ?? null,
          collect_staging_score: opts.collectStagingScore ?? false,
          scale_triggers: opts.scaleTriggers ? [...opts.scaleTriggers] : [],
          locked_card_ids: opts.lockedCardIds ? [...opts.lockedCardIds] : [],
          reveal_partition_on_emit_ids: opts.revealPartitionOnEmitIds ? [...opts.revealPartitionOnEmitIds] : [],
          opposite_priority_offset: opts.oppositePriorityOffset ?? null,
          termination: opts.termination ?? { FirstReachesThreshold: { non_pivot_threshold_reg: null } },
          transfer: opts.transfer,
        },
      },
    };
  },

  drawInterruptLoop(
    id: string,
    opts: {
      readonly chainGroupsMask: number;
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
    checkAllowedKeys("Block.drawInterruptLoop", opts, [
      "chainGroupsMask",
      "chainNextSeatOnly",
      "allowTripletClaim",
      "allowQuadClaim",
      "selfPartitionStake",
      "claimPartitionStake",
      "quadInstantStake",
      "maxCompletions",
      "sourceEmptyReadyStake",
    ]);
    return {
      id,
      kind: {
        DrawInterruptLoop: {
          chain_groups_mask: opts.chainGroupsMask,
          chain_next_seat_only: opts.chainNextSeatOnly ?? true,
          allow_triplet_claim: opts.allowTripletClaim ?? true,
          allow_quad_claim: opts.allowQuadClaim ?? true,
          self_partition_stake: opts.selfPartitionStake,
          claim_partition_stake: opts.claimPartitionStake,
          quad_instant_stake: opts.quadInstantStake ?? 0,
          max_completions: opts.maxCompletions ?? 1,
          source_empty_ready_stake: opts.sourceEmptyReadyStake ?? 0,
        },
      },
    };
  },

  trickFollowLoop(
    id: string,
    opts: {
      readonly trumpGroup: number;
      readonly aux0MultSingle?: number;
      readonly aux0MultPair?: number;
      readonly nonPivotTargetScore: number;
      readonly scoreStep: number;
      readonly unitStake: number;
    }
  ): BlockSpec {
    checkAllowedKeys("Block.trickFollowLoop", opts, [
      "trumpGroup",
      "aux0MultSingle",
      "aux0MultPair",
      "nonPivotTargetScore",
      "scoreStep",
      "unitStake",
    ]);
    return {
      id,
      kind: {
        TrickFollowLoop: {
          trump_group: opts.trumpGroup,
          aux0_mult_single: opts.aux0MultSingle ?? 2,
          aux0_mult_pair: opts.aux0MultPair ?? 4,
          non_pivot_target_score: opts.nonPivotTargetScore,
          score_step: opts.scoreStep,
          unit_stake: opts.unitStake,
        },
      },
    };
  },

  targetedRuleLoop(
    id: string,
    opts: {
      readonly turnDrawCount?: number;
      readonly dyingRescueTag: number;
      readonly bountyDrawOnGroup1Elim?: number;
      readonly wipePivotOnGroup0Elim?: boolean;
      readonly unitStake: number;
      readonly rules: readonly CardBehaviorRule[];
    }
  ): BlockSpec {
    checkAllowedKeys("Block.targetedRuleLoop", opts, [
      "turnDrawCount",
      "dyingRescueTag",
      "bountyDrawOnGroup1Elim",
      "wipePivotOnGroup0Elim",
      "unitStake",
      "rules",
    ]);
    return {
      id,
      kind: {
        TargetedRuleLoop: {
          turn_draw_count: opts.turnDrawCount ?? 2,
          dying_rescue_tag: opts.dyingRescueTag,
          bounty_draw_on_group1_elim: opts.bountyDrawOnGroup1Elim ?? 3,
          wipe_pivot_on_group0_elim: opts.wipePivotOnGroup0Elim ?? true,
          unit_stake: opts.unitStake,
          rules: [...opts.rules],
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
    return { id, kind: { CallSub: { target_block: opts.targetBlock, return_block: opts.returnBlock, restore_actor: opts.restoreActor ?? false } } };
  },

  retSub(id: string, opts: { readonly fallbackBlock?: string } = {}): BlockSpec {
    return { id, kind: { RetSub: { fallback_block: opts.fallbackBlock ?? "" } } };
  },

  playerYield(id: string, opts: { readonly schedule: YieldSchedule; readonly domain: YieldDomain; readonly nextBlock: string }): BlockSpec {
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
  readonly blocks: readonly BlockSpec[];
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
    blocks: [...cfg.blocks],
  };
}
