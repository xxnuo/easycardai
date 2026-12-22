/**
 * UniCard-VM Strongly-Typed TypeScript Rule Frontend SDK (`Zone · Money · Pattern · Turn`).
 *
 * Evaluated once at compile time (~1 ms) by UniCard-VM's embedded pure-Rust Oxc + Boa frontend,
 * then lowered through Pass 1..3 into native x86 AVX-512/AVX2, ARM64 NEON, and Vulkan/Metal GPU IR.
 */

export type PokerRank =
  | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "10" | "J" | "Q" | "K" | "A";

export type TeamMode = "free_for_all" | "fixed_2v2" | "auction_1v_rest";

export type WingMode = "none" | "single" | "pair" | "two_singles" | "two_pairs";

export interface CardInput {
  readonly id?: number;
  readonly label: string;
  readonly suit?: number;
  readonly basePower: number;
  readonly seqCoords?: readonly [number, number];
  readonly points?: number;
  readonly count?: number;
  readonly backTag?: number;
}

export interface CardDef {
  readonly id: number;
  readonly label: string;
  readonly suit: number;
  readonly base_power: number;
  readonly seq_coords: readonly [number, number];
  readonly points: number;
  readonly count: number;
  readonly back_tag: number;
}

export interface MoneySpec {
  readonly initial_balance: number;
  readonly ante: number;
  readonly ante_to_pot: boolean;
  readonly allow_negative: boolean;
  readonly cap_win_by_own_money: boolean;
  readonly max_payout: number | null;
  readonly mult_cap: number;
}

export type WildSpec =
  | "None"
  | { readonly FixedTypes: readonly number[] }
  | { readonly SuitAndPowerReg: { readonly suit: number; readonly rank_reg: number } }
  | { readonly PowerRegOnly: { readonly rank_reg: number } };

export type IndicatorWildSpec =
  | "None"
  | {
      readonly FlipMatchBasePower: {
        readonly include_cyclic_next: boolean;
        readonly min_power: number;
        readonly max_power: number;
      };
    };

export type RankBoostSpec =
  | "None"
  | {
      readonly MatchBasePowerReg: {
        readonly rank_reg: number;
        readonly boosted_power: number;
      };
    };

export interface MeldSpec {
  readonly id: number;
  readonly name: string;
  readonly macro_bucket: number;
  readonly tier: number;
  readonly kind: unknown;
}

export type WinSpec =
  | {
      readonly StandardMeldsAndPair: {
        readonly name: string;
        readonly sequence_suits_mask: number;
        readonly allow_triplets: boolean;
      };
    }
  | {
      readonly ExactPairs: {
        readonly name: string;
        readonly total_pairs: number;
        readonly allow_four_as_two_pairs: boolean;
      };
    }
  | {
      readonly UniqueSetPlusOneDup: {
        readonly name: string;
        readonly required_types: readonly number[];
      };
    };

export type MultTriggerSpec =
  | { readonly LeaderWinAndOpponentsZeroPlays: { readonly factor: number } }
  | { readonly NonLeaderWinAndLeaderAtMostOnePlay: { readonly factor: number } };

export type ClimbingSettlementSpec =
  | { readonly AsymmetricMultiplierZeroSum: { readonly base_score: number } }
  | {
      readonly PartnershipFinishOrder: {
        readonly double_down_points: number;
        readonly single_down_points: number;
        readonly split_down_points: number;
      };
    }
  | { readonly CapturedPointDifferential: { readonly stake_per_point: number } };

export type StageSpec =
  | { readonly TributeExchange: unknown }
  | { readonly SwapCardsBarrier: unknown }
  | { readonly Auction1vRest: unknown }
  | { readonly SimultaneousMultiplier: unknown }
  | { readonly ClimbingLoop: unknown }
  | { readonly DrawDiscardClaimLoop: unknown };

export type FirstSeatInput = "random" | number | { readonly holderOf: number };

export interface DealConfig {
  /** Number of cards dealt initially to each seat (`1..=64`). */
  readonly perSeat: number;
  /** Number of cards placed in the bonus/landlord bottom zone (`0..=32`). */
  readonly bonus?: number;
  /** Number of unplayable face-down blind dead-pool cards (`0..=64`). */
  readonly deadPool?: number;
  /** Number of unplayable dead-wall reserve tiles at the end of stock (`0..=64`). */
  readonly deadWall?: number;
  /** Clustered shuffle intensity (`0` = uniform Fisher-Yates, `1..=255` = no-shuffle bomb mode). */
  readonly clusterKappa?: number;
  /** Initial VM counter registers `[regIndex, initialValue][]`. */
  readonly counters?: ReadonlyArray<readonly [number, number]>;
  /** Random indicator card flip activating dynamic wildcards (e.g. 天地双癞子 / 翻宝牌). */
  readonly indicatorWild?: IndicatorWildSpec;
  /** Policy selecting the initial acting seat. */
  readonly firstSeat?: FirstSeatInput;
  /** Optional prior-game finish order `[1st, ..., last]` activating Tribute stages. */
  readonly previousFinishOrder?: readonly number[];
}

export interface RuleConfig {
  readonly title: string;
  /** Active seat count (`2..=10`). */
  readonly seats: number;
  /** Maximum steps guard preventing infinite loops in custom rules (default `500`). */
  readonly maxStepsGuard?: number;
  /** Total fixed card multiset `U`. */
  readonly deck: readonly CardDef[];
  /** Coalition / team assignment mode. */
  readonly team: TeamMode;
  /** First-class `Money` ledger configuration (defaults to `Money.score()`). */
  readonly money?: MoneySpec;
  /** Static / register-driven wildcard rule. */
  readonly wild?: WildSpec;
  /** Dynamic comparison rank boost (leaves `seqCoords` untouched for sequences!). */
  readonly rankBoost?: RankBoostSpec;
  /** Legal climbing / shedding subset patterns (`Meld.*`). */
  readonly melds?: readonly MeldSpec[];
  /** Legal winning hand partition patterns (`Win.*`). */
  readonly wins?: readonly WinSpec[];
  /** Physical deal & opening zone setup (`Zone`). */
  readonly deal: DealConfig;
  /** Ordered execution stages (`Turn`). */
  readonly stages: readonly StageSpec[];
}

export interface CompiledRuleSpec {
  readonly __brand?: "UniCardRuleSpec";
}

export declare const Deck: {
  card(spec: CardInput): CardDef;
  reindex(cards: readonly CardInput[]): CardDef[];
  suitlessPoker(opts?: {
    readonly ranks?: readonly PokerRank[];
    readonly copies?: number;
    readonly jokers?: boolean | number;
    readonly points510K?: boolean;
  }): CardDef[];
  suitedPoker(opts?: {
    readonly decks?: number;
    readonly suits?: readonly string[];
    readonly dualAce?: boolean;
    readonly points510K?: boolean;
    readonly jokers?: boolean;
  }): CardDef[];
  mahjong(opts?: {
    readonly suits?: readonly string[];
    readonly includeHonours?: boolean;
    readonly copies?: number;
  }): CardDef[];
};

export declare const Money: {
  /** Coin / Bean room ledger with bankruptcy floor, anti-arbitrage own-money cap, ante, and max payout. */
  coins(opts: {
    readonly init: number;
    readonly ante?: number;
    readonly anteToPot?: boolean;
    readonly bankruptcyProtection?: boolean;
    readonly antiArbitrage?: boolean;
    readonly maxPayout?: number | null;
    readonly multCap?: number;
  }): MoneySpec;
  /** Pure tournament score ledger (allows negative balances, no own-money cap). */
  score(opts?: {
    readonly init?: number;
    readonly maxPayout?: number | null;
    readonly multCap?: number;
  }): MoneySpec;
};

export declare const Wild: {
  none(): WildSpec;
  fixed(cardIds: readonly number[]): WildSpec;
  suitAndPowerReg(suit: number, rankReg: number): WildSpec;
  powerReg(rankReg: number): WildSpec;
  flipIndicator(opts: {
    readonly minPower: number;
    readonly maxPower: number;
    readonly cyclicNext?: boolean;
  }): IndicatorWildSpec;
};

export declare const Boost: {
  none(): RankBoostSpec;
  matchPowerReg(rankReg: number, boostedPower: number): RankBoostSpec;
};

export declare const Meld: {
  run(opts: {
    readonly name: string;
    readonly bucket: number;
    readonly tier?: number;
    readonly lenMin?: number;
    readonly lenMax?: number;
    readonly countPerStep: number;
    readonly stepDelta?: number;
    readonly useSeqCoords?: boolean;
    readonly maxPower: number;
    readonly sameSuit?: boolean;
    readonly allowWild?: boolean;
    readonly pureNoWildOnly?: boolean;
    readonly wing?: WingMode;
  }): MeldSpec;
  single(maxPower?: number, allowWild?: boolean): MeldSpec;
  pair(maxPower?: number, allowWild?: boolean): MeldSpec;
  triplet(maxPower?: number, allowWild?: boolean): MeldSpec;
  tripletWithSingle(maxPower?: number, allowWild?: boolean): MeldSpec;
  fullHouse(maxPower?: number, allowWild?: boolean): MeldSpec;
  straight(
    lenMin: number,
    lenMax: number,
    opts?: {
      readonly maxSeq?: number;
      readonly sameSuit?: boolean;
      readonly allowWild?: boolean;
      readonly tier?: number;
      readonly bucket?: number;
      readonly name?: string;
    }
  ): MeldSpec;
  consecutivePairs(
    lenMin: number,
    lenMax: number,
    opts?: { readonly maxSeq?: number; readonly allowWild?: boolean; readonly name?: string }
  ): MeldSpec;
  airplane(
    lenMin: number,
    lenMax: number,
    opts?: {
      readonly maxSeq?: number;
      readonly wing?: "none" | "single" | "pair";
      readonly allowWild?: boolean;
      readonly name?: string;
    }
  ): MeldSpec;
  fourWithTwo(wing: "single" | "pair", maxPower?: number): MeldSpec;
  bomb(
    minCount: number,
    maxCount: number,
    opts?: {
      readonly maxPower?: number;
      readonly tierBase?: number;
      readonly tierStep?: number;
      readonly allowWild?: boolean;
      readonly wildPenalty?: number;
      readonly bucket?: number;
      readonly name?: string;
    }
  ): MeldSpec;
  exact(
    name: string,
    tier: number,
    required: ReadonlyArray<readonly [cardId: number, count: number]>,
    bucket?: number
  ): MeldSpec;
  standardDouDiZhu(rocketIds?: readonly [number, number]): MeldSpec[];
};

export declare const Win: {
  standardMeldsAndPair(opts?: {
    readonly name?: string;
    readonly sequenceSuitsMask?: number;
    readonly allowTriplets?: boolean;
  }): WinSpec;
  sevenPairs(opts?: {
    readonly name?: string;
    readonly pairs?: number;
    readonly allowFourAsTwoPairs?: boolean;
  }): WinSpec;
  uniquePlusDup(name: string, requiredCardIds: readonly number[]): WinSpec;
};

export declare const Trigger: {
  /** Doubles/scales `Money` multiplier when leader wins and opponents played 0 hands (春天). */
  spring(factor?: number): MultTriggerSpec;
  /** Doubles/scales `Money` multiplier when non-leader wins and leader played <= 1 hand (反春天). */
  antiSpring(factor?: number): MultTriggerSpec;
};

export declare const Settle: {
  asymmetricZeroSum(baseScore: number): ClimbingSettlementSpec;
  partnershipOrder(doubleDown: number, singleDown: number, splitDown: number): ClimbingSettlementSpec;
  pointDiff(stakePerPoint: number): ClimbingSettlementSpec;
};

export declare const Stage: {
  tribute(opts: {
    readonly returnMaxPower: number;
    readonly resistCard?: readonly [cardId: number, count: number];
  }): StageSpec;
  swapBarrier(opts: {
    readonly count: number;
    readonly sameSuitOnly?: boolean;
    readonly passOffset?: number;
  }): StageSpec;
  auction(opts: {
    readonly maxBid: number;
    readonly grabMult?: number;
    readonly grabHandicapReg?: readonly [reg: number, max: number];
    readonly revealBonus?: boolean;
    readonly redealMax?: number;
    readonly showHandMult?: number | null;
  }): StageSpec;
  multiplier(
    options: ReadonlyArray<
      | number
      | {
          readonly mult: number;
          readonly minMoney?: number;
          readonly exposeHand?: boolean;
        }
    >
  ): StageSpec;
  climbing(opts: {
    readonly allowPass?: boolean;
    readonly bombMultMinTier?: number | null;
    readonly captureTrickPoints?: boolean;
    readonly triggers?: readonly MultTriggerSpec[];
    readonly termination?: "first_threshold" | "team_complete" | { readonly handicapReg: number };
    readonly settlement: ClimbingSettlementSpec;
  }): StageSpec;
  drawClaim(opts: {
    readonly sequenceSuitsMask?: number;
    readonly chiNextOnly?: boolean;
    readonly allowPeng?: boolean;
    readonly allowGang?: boolean;
    readonly selfDrawPay: number;
    readonly discardWinPay: number;
    readonly gangInstantPay?: number;
    readonly maxWinners?: number;
    readonly tenpaiPenalty?: number;
  }): StageSpec;
};

export declare function defineRule(config: RuleConfig): CompiledRuleSpec;
