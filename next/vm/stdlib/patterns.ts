/**
 * `stdlib/patterns.ts` — External TypeScript Standard Library for Multiset & Partition Algebra.
 *
 * Compiles familiar card/tile pattern idioms down to pure `Pattern` primitives in `stdlib/core.ts`.
 */

import {
  Pattern,
  type AttachmentSpec,
  type PartitionPatternSpec,
  type SubsetPatternSpec,
} from "./core";

export const Patterns = {
  single(maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: "Single",
      bucket: 1,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 1,
      stepDelta: 0,
      maxRank,
    });
  },

  pair(maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: "Pair",
      bucket: 2,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 2,
      stepDelta: 0,
      maxRank,
    });
  },

  triplet(maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: "Triplet",
      bucket: 3,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 3,
      stepDelta: 0,
      maxRank,
    });
  },

  tripletWithSingle(maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: "Triplet+1",
      bucket: 4,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 3,
      stepDelta: 0,
      maxRank,
      attach: "SinglePerStep",
    });
  },

  tripletWithPair(maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: "Triplet+2",
      bucket: 5,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 3,
      stepDelta: 0,
      maxRank,
      attach: "PairPerStep",
    });
  },

  quadWithAttachments(attach: "TwoSinglesTotal" | "TwoPairsTotal", maxRank = 255): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: attach === "TwoSinglesTotal" ? "Quad+1+1" : "Quad+2+2",
      bucket: attach === "TwoSinglesTotal" ? 11 : 12,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 4,
      stepDelta: 0,
      maxRank,
      attach,
    });
  },

  chain(opts: {
    readonly name?: string;
    readonly bucket?: number;
    readonly tier?: number;
    readonly lenMin: number;
    readonly lenMax: number;
    readonly tupleSize?: number;
    readonly useCoords?: boolean;
    readonly maxRank?: number;
    readonly sameGroup?: boolean;
    readonly attach?: AttachmentSpec;
  }): SubsetPatternSpec {
    const tupleSize = opts.tupleSize ?? 1;
    const defaultBucket = tupleSize === 1 ? 6 : tupleSize === 2 ? 7 : 8;
    return Pattern.adjacencyChain({
      name: opts.name ?? `Chain(${tupleSize}x${opts.lenMin}..${opts.lenMax})`,
      bucket: opts.bucket ?? defaultBucket,
      tier: opts.tier ?? 0,
      lenMin: opts.lenMin,
      lenMax: opts.lenMax,
      tupleSize,
      stepDelta: 1,
      useCoords: opts.useCoords ?? false,
      maxRank: opts.maxRank ?? 14,
      sameGroup: opts.sameGroup ?? false,
      attach: opts.attach ?? "None",
    });
  },

  sameGroupChain(len: number, tier: number, maxRank = 14): SubsetPatternSpec {
    return Pattern.adjacencyChain({
      name: `SameGroupChain(${len})`,
      bucket: 13,
      tier,
      lenMin: len,
      lenMax: len,
      tupleSize: 1,
      stepDelta: 1,
      useCoords: true,
      maxRank,
      sameGroup: true,
    });
  },

  uniformScaleTier(
    minLen: number,
    maxLen: number,
    opts: {
      readonly maxRank?: number;
      readonly tierBase?: number;
      readonly tierStep?: number;
      readonly allowWild?: boolean;
      readonly wildTierOffset?: number;
    } = {}
  ): SubsetPatternSpec {
    return Pattern.uniformScale({
      name: `UniformTuple(${minLen}..${maxLen})`,
      bucket: 14,
      minLen,
      maxLen,
      maxRank: opts.maxRank ?? 255,
      tierBase: opts.tierBase ?? 1,
      tierStep: opts.tierStep ?? 1,
      allowWild: opts.allowWild ?? true,
      wildTierOffset: opts.wildTierOffset ?? 0,
    });
  },

  exactCombo(
    name: string,
    tier: number,
    required: readonly (readonly [number, number])[],
    bucket = 15
  ): SubsetPatternSpec {
    return Pattern.exactMultiset({ name, bucket, tier, required });
  },

  /**
   * Standard climbing/shedding base pattern family (Single, Pair, Triplet, Triplet+1/+2, Straight, Consecutive Pairs, Consecutive Triplets + attachments).
   */
  standardClimbingFamily(opts: {
    readonly maxSingleRank?: number;
    readonly maxTupleRank?: number;
    readonly maxChainRank?: number;
    readonly useCoords?: boolean;
    readonly straightRange?: readonly [number, number];
    readonly pairChainRange?: readonly [number, number];
    readonly tripletChainRange?: readonly [number, number];
    readonly tripletAttachments?: readonly ("single" | "pair")[];
    readonly quadAttachments?: readonly ("two_singles" | "two_pairs")[];
  } = {}): SubsetPatternSpec[] {
    const maxSingle = opts.maxSingleRank ?? 17;
    const maxTuple = opts.maxTupleRank ?? 15;
    const maxChain = opts.maxChainRank ?? 14;
    const useCoords = opts.useCoords ?? false;
    const [sMin, sMax] = opts.straightRange ?? [5, 12];
    const [pMin, pMax] = opts.pairChainRange ?? [3, 10];
    const [tMin, tMax] = opts.tripletChainRange ?? [2, 6];
    const tAtt = opts.tripletAttachments ?? ["single", "pair"];
    const qAtt = opts.quadAttachments ?? [];

    const list: SubsetPatternSpec[] = [
      Patterns.single(maxSingle),
      Patterns.pair(maxTuple),
      Patterns.triplet(maxTuple),
    ];
    if (tAtt.includes("single")) {
      list.push(Patterns.tripletWithSingle(maxTuple));
    }
    if (tAtt.includes("pair")) {
      list.push(Patterns.tripletWithPair(maxTuple));
    }
    list.push(
      Patterns.chain({ lenMin: sMin, lenMax: sMax, tupleSize: 1, useCoords, maxRank: maxChain }),
      Patterns.chain({ lenMin: pMin, lenMax: pMax, tupleSize: 2, useCoords, maxRank: maxChain }),
      Patterns.chain({ lenMin: tMin, lenMax: tMax, tupleSize: 3, useCoords, maxRank: maxChain })
    );
    if (tAtt.includes("single")) {
      list.push(
        Patterns.chain({
          name: "TripletChain+Singles",
          bucket: 9,
          lenMin: tMin,
          lenMax: tMax,
          tupleSize: 3,
          useCoords,
          maxRank: maxChain,
          attach: "SinglePerStep",
        })
      );
    }
    if (tAtt.includes("pair")) {
      list.push(
        Patterns.chain({
          name: "TripletChain+Pairs",
          bucket: 10,
          lenMin: tMin,
          lenMax: tMax,
          tupleSize: 3,
          useCoords,
          maxRank: maxChain,
          attach: "PairPerStep",
        })
      );
    }
    if (qAtt.includes("two_singles")) {
      list.push(Patterns.quadWithAttachments("TwoSinglesTotal", maxTuple));
    }
    if (qAtt.includes("two_pairs")) {
      list.push(Patterns.quadWithAttachments("TwoPairsTotal", maxTuple));
    }
    return list;
  },

  /**
   * Standard tile partition winning sets (`k * 3-tuple + 1 pair`, `7 pairs`, optional `13 unique + 1 dup`).
   */
  standardTilePartitions(opts: {
    readonly chainGroupsMask?: number;
    readonly pairCount?: number;
    readonly uniqueTerminalIds?: readonly number[];
  } = {}): PartitionPatternSpec[] {
    const mask = opts.chainGroupsMask ?? 0b0111;
    const pairs = opts.pairCount ?? 7;
    const out: PartitionPatternSpec[] = [
      Pattern.chainTuplePlusPair("MeldsAndHead", mask, true),
      Pattern.uniformPairs("SevenPairs", pairs, true),
    ];
    if (opts.uniqueTerminalIds && opts.uniqueTerminalIds.length > 0) {
      out.push(Pattern.coverSetPlusDup("UniqueTerminals", opts.uniqueTerminalIds));
    }
    return out;
  },
} as const;
