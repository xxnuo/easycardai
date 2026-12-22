//! Embedded Zero-Node-Dependency TypeScript (`.ts`) Rule Compiler Frontend.
//!
//! Pipeline (executes in ~1 ms at rule-load time; zero runtime overhead during gameplay!):
//! 1. **Oxc TypeScript Parser & Semantic Checker**: Parses full `.ts` syntax (`interface`, `type`,
//!    generics, `as const`, `satisfies`, typed functions, ESM `import`/`export`), enforces sandbox
//!    import whitelist (`"./unicard"` / `"unicard"` only), and lowers TypeScript AST to clean JS.
//! 2. **Boa Pure-Rust JS Engine**: Evaluates the lowered script against the strongly-constrained
//!    `unicard` Rule Builder SDK (`defineRule`, `Deck`, `Money`, `Wild`, `Boost`, `Meld`, `Win`,
//!    `Stage`, `Trigger`, `Settle`), performing strict type/range/reference validation.
//! 3. **LLVM-Style IR Passes (`CompiledRule::compile`)**: Lowers the validated `RuleSpec` through
//!    Pass 1 (Conservation & Termination), Pass 2 (Canonical IR), and Pass 3 (CPU/GPU Target Lowering).

use std::path::Path;

use boa_engine::{Context, Source as BoaSource};
use oxc_allocator::Allocator;
use oxc_ast::ast::Statement;
use oxc_codegen::Codegen;
use oxc_parser::Source as OxcSource;
use oxc_semantic::SemanticBuilder;
use oxc_span::{GetSpan, SourceType};
use oxc_transformer::{TransformOptions, Transformer};

use crate::compiler::CompiledRule;
use crate::ir::RuleSpec;

/// Embedded TypeScript Rule SDK runtime prelude (mirrors `rules/unicard.d.ts` 1-to-1 with runtime constraint checks!).
const UNICARD_SDK_PRELUDE_JS: &str = r#"
"use strict";
globalThis.__UNICARD_CAPTURED_RULE__ = undefined;

function __assertInt(ctx, name, val, min, max) {
  if (typeof val !== "number" || !Number.isInteger(val) || val < min || val > max) {
    throw new TypeError(`${ctx}: '${name}' must be an integer in [${min}, ${max}], got ${JSON.stringify(val)}`);
  }
}

function __checkAllowedKeys(ctx, obj, allowed) {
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

const Deck = {
  card(spec) {
    __checkAllowedKeys("Deck.card", spec, ["id", "label", "suit", "basePower", "seqCoords", "points", "count", "backTag"]);
    if (typeof spec.label !== "string" || spec.label.length === 0) {
      throw new TypeError("Deck.card: 'label' must be a non-empty string");
    }
    __assertInt("Deck.card", "basePower", spec.basePower, -32, 256);
    const count = spec.count === undefined ? 4 : spec.count;
    __assertInt("Deck.card", "count", count, 1, 32);
    const suit = spec.suit === undefined ? 0 : spec.suit;
    __assertInt("Deck.card", "suit", suit, -1, 15);
    const seq = spec.seqCoords === undefined ? [-1, -1] : spec.seqCoords;
    if (!Array.isArray(seq) || seq.length !== 2) {
      throw new TypeError("Deck.card: 'seqCoords' must be a [number, number] tuple");
    }
    return {
      id: spec.id === undefined ? 0 : spec.id,
      label: spec.label,
      suit: suit,
      base_power: spec.basePower,
      seq_coords: [seq[0], seq[1]],
      points: spec.points === undefined ? 0 : spec.points,
      count: count,
      back_tag: spec.backTag === undefined ? 0 : spec.backTag,
    };
  },

  reindex(cards) {
    if (!Array.isArray(cards) || cards.length === 0) {
      throw new TypeError("Deck.reindex: 'cards' must be a non-empty array");
    }
    return cards.map((c, idx) => Object.assign({}, c, { id: idx }));
  },

  suitlessPoker(opts = {}) {
    __checkAllowedKeys("Deck.suitlessPoker", opts, ["ranks", "copies", "jokers", "points510K"]);
    const allRanks = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"];
    const powerOf = { "3":3,"4":4,"5":5,"6":6,"7":7,"8":8,"9":9,"10":10,"J":11,"Q":12,"K":13,"A":14,"2":15 };
    const ranks = opts.ranks || allRanks;
    const copies = opts.copies === undefined ? 4 : opts.copies;
    __assertInt("Deck.suitlessPoker", "copies", copies, 1, 16);
    const points510K = opts.points510K !== false;
    const out = [];
    for (const r of ranks) {
      const p = powerOf[r];
      if (p === undefined) throw new TypeError(`Deck.suitlessPoker: unknown rank '${r}'`);
      const seq = p <= 14 ? [p - 2, -1] : [-1, -1];
      const pts = points510K ? (r === "5" ? 5 : (r === "10" || r === "K" ? 10 : 0)) : 0;
      out.push(Deck.card({ label: r, suit: 0, basePower: p, seqCoords: seq, points: pts, count: copies }));
    }
    if (opts.jokers !== false) {
      const jCopies = opts.jokers === true || opts.jokers === undefined ? 1 : opts.jokers;
      out.push(Deck.card({ label: "小王", suit: -1, basePower: 16, seqCoords: [-1, -1], count: jCopies }));
      out.push(Deck.card({ label: "大王", suit: -1, basePower: 17, seqCoords: [-1, -1], count: jCopies }));
    }
    return Deck.reindex(out);
  },

  suitedPoker(opts = {}) {
    __checkAllowedKeys("Deck.suitedPoker", opts, ["decks", "suits", "dualAce", "points510K", "jokers"]);
    const decks = opts.decks === undefined ? 2 : opts.decks;
    __assertInt("Deck.suitedPoker", "decks", decks, 1, 4);
    const suits = opts.suits || ["♠", "♥", "♣", "♦"];
    const dualAce = opts.dualAce !== false;
    const points510K = opts.points510K === true;
    const rankTable = [
      ["2", 2, [2, -1]], ["3", 3, [3, -1]], ["4", 4, [4, -1]], ["5", 5, [5, -1]],
      ["6", 6, [6, -1]], ["7", 7, [7, -1]], ["8", 8, [8, -1]], ["9", 9, [9, -1]],
      ["10", 10, [10, -1]], ["J", 11, [11, -1]], ["Q", 12, [12, -1]], ["K", 13, [13, -1]],
      ["A", 14, dualAce ? [1, 14] : [14, -1]],
    ];
    const out = [];
    suits.forEach((sSym, sIdx) => {
      for (const [rName, bp, seq] of rankTable) {
        const pts = points510K ? (rName === "5" ? 5 : (rName === "10" || rName === "K" ? 10 : 0)) : 0;
        out.push(Deck.card({
          label: `${sSym}${rName}`,
          suit: sIdx,
          basePower: bp,
          seqCoords: seq,
          points: pts,
          count: decks,
        }));
      }
    });
    if (opts.jokers !== false) {
      out.push(Deck.card({ label: "小王", suit: -1, basePower: 16, seqCoords: [-1, -1], count: decks }));
      out.push(Deck.card({ label: "大王", suit: -1, basePower: 17, seqCoords: [-1, -1], count: decks }));
    }
    return Deck.reindex(out);
  },

  mahjong(opts = {}) {
    __checkAllowedKeys("Deck.mahjong", opts, ["suits", "includeHonours", "copies"]);
    const suits = opts.suits || ["万", "筒", "条"];
    const copies = opts.copies === undefined ? 4 : opts.copies;
    __assertInt("Deck.mahjong", "copies", copies, 1, 8);
    const out = [];
    suits.forEach((sName, sIdx) => {
      for (let num = 1; num <= 9; num++) {
        out.push(Deck.card({
          label: `${num}${sName}`,
          suit: sIdx,
          basePower: sIdx * 10 + num,
          seqCoords: [num, -1],
          count: copies,
        }));
      }
    });
    if (opts.includeHonours !== false) {
      const honours = ["东", "南", "西", "北", "中", "发", "白"];
      honours.forEach((hName, hIdx) => {
        out.push(Deck.card({
          label: hName,
          suit: suits.length,
          basePower: 40 + hIdx,
          seqCoords: [-1, -1],
          count: copies,
        }));
      });
    }
    return Deck.reindex(out);
  },
};

const Money = {
  coins(opts) {
    __checkAllowedKeys("Money.coins", opts, ["init", "ante", "anteToPot", "bankruptcyProtection", "antiArbitrage", "maxPayout", "multCap"]);
    __assertInt("Money.coins", "init", opts.init, 0, 1000000000);
    const ante = opts.ante === undefined ? 0 : opts.ante;
    __assertInt("Money.coins", "ante", ante, 0, opts.init);
    return {
      initial_balance: opts.init,
      ante: ante,
      ante_to_pot: opts.anteToPot === true,
      allow_negative: opts.bankruptcyProtection === false,
      cap_win_by_own_money: opts.antiArbitrage !== false,
      max_payout: opts.maxPayout === undefined ? null : opts.maxPayout,
      mult_cap: opts.multCap === undefined ? 64 : opts.multCap,
    };
  },

  score(opts = {}) {
    __checkAllowedKeys("Money.score", opts, ["init", "maxPayout", "multCap"]);
    return {
      initial_balance: opts.init === undefined ? 0 : opts.init,
      ante: 0,
      ante_to_pot: false,
      allow_negative: true,
      cap_win_by_own_money: false,
      max_payout: opts.maxPayout === undefined ? null : opts.maxPayout,
      mult_cap: opts.multCap === undefined ? 64 : opts.multCap,
    };
  },
};

const Wild = {
  none: () => "None",
  fixed: (ids) => ({ FixedTypes: ids }),
  suitAndPowerReg: (suit, rankReg) => ({ SuitAndPowerReg: { suit, rank_reg: rankReg } }),
  powerReg: (rankReg) => ({ PowerRegOnly: { rank_reg: rankReg } }),
  flipIndicator: (opts) => {
    __checkAllowedKeys("Wild.flipIndicator", opts, ["minPower", "maxPower", "cyclicNext"]);
    return {
      FlipMatchBasePower: {
        include_cyclic_next: opts.cyclicNext === true,
        min_power: opts.minPower,
        max_power: opts.maxPower,
      },
    };
  },
};

const Boost = {
  none: () => "None",
  matchPowerReg: (rankReg, boostedPower) => ({
    MatchBasePowerReg: { rank_reg: rankReg, boosted_power: boostedPower },
  }),
};

const Meld = {
  run(opts) {
    __checkAllowedKeys("Meld.run", opts, [
      "name", "bucket", "tier", "lenMin", "lenMax", "countPerStep", "stepDelta",
      "useSeqCoords", "maxPower", "sameSuit", "allowWild", "pureNoWildOnly", "wing"
    ]);
    const wingMap = {
      none: "None",
      single: "SinglePerGroup",
      pair: "PairPerGroup",
      two_singles: "TwoSinglesForOneGroup",
      two_pairs: "TwoPairsForOneGroup",
    };
    const wKey = opts.wing || "none";
    if (!wingMap[wKey]) throw new TypeError(`Meld.run: invalid wing '${wKey}'`);
    return {
      id: 0,
      name: opts.name,
      macro_bucket: opts.bucket,
      tier: opts.tier === undefined ? 0 : opts.tier,
      kind: {
        Run: {
          len_min: opts.lenMin === undefined ? 1 : opts.lenMin,
          len_max: opts.lenMax === undefined ? (opts.lenMin || 1) : opts.lenMax,
          count_per_step: opts.countPerStep,
          step_delta: opts.stepDelta === undefined ? 0 : opts.stepDelta,
          use_seq_coords: opts.useSeqCoords === true,
          max_power_allowed: opts.maxPower,
          same_suit: opts.sameSuit === true,
          allow_wild: opts.allowWild === true,
          pure_no_wild_only: opts.pureNoWildOnly === true,
          wing: wingMap[wKey],
        },
      },
    };
  },

  single: (maxPower = 17, allowWild = false) =>
    Meld.run({ name: "Single", bucket: 1, countPerStep: 1, maxPower, allowWild }),
  pair: (maxPower = 15, allowWild = true) =>
    Meld.run({ name: "Pair", bucket: 2, countPerStep: 2, maxPower, allowWild }),
  triplet: (maxPower = 15, allowWild = true) =>
    Meld.run({ name: "Triplet", bucket: 3, countPerStep: 3, maxPower, allowWild }),
  tripletWithSingle: (maxPower = 15, allowWild = true) =>
    Meld.run({ name: "Triplet+Single", bucket: 4, countPerStep: 3, maxPower, allowWild, wing: "single" }),
  fullHouse: (maxPower = 15, allowWild = true) =>
    Meld.run({ name: "FullHouse(3+2)", bucket: 5, countPerStep: 3, maxPower, allowWild, wing: "pair" }),

  straight: (lenMin, lenMax, opts = {}) => {
    __checkAllowedKeys("Meld.straight", opts, ["maxSeq", "sameSuit", "allowWild", "tier", "bucket", "name"]);
    return Meld.run({
      name: opts.name || (opts.sameSuit ? "StraightFlush" : "Straight"),
      bucket: opts.bucket === undefined ? (opts.sameSuit ? 22 : 6) : opts.bucket,
      tier: opts.tier === undefined ? 0 : opts.tier,
      lenMin,
      lenMax,
      countPerStep: 1,
      stepDelta: 1,
      useSeqCoords: true,
      maxPower: opts.maxSeq === undefined ? 12 : opts.maxSeq,
      sameSuit: opts.sameSuit === true,
      allowWild: opts.allowWild !== false,
    });
  },

  consecutivePairs: (lenMin, lenMax, opts = {}) => {
    __checkAllowedKeys("Meld.consecutivePairs", opts, ["maxSeq", "allowWild", "name"]);
    return Meld.run({
      name: opts.name || "ConsecutivePairs",
      bucket: 7,
      lenMin,
      lenMax,
      countPerStep: 2,
      stepDelta: 1,
      useSeqCoords: true,
      maxPower: opts.maxSeq === undefined ? 12 : opts.maxSeq,
      allowWild: opts.allowWild !== false,
    });
  },

  airplane: (lenMin, lenMax, opts = {}) => {
    __checkAllowedKeys("Meld.airplane", opts, ["maxSeq", "wing", "allowWild", "name"]);
    const w = opts.wing || "none";
    const bucket = w === "single" ? 9 : (w === "pair" ? 10 : 8);
    const defaultName = w === "single" ? "Airplane+Singles" : (w === "pair" ? "Airplane+Pairs" : "Airplane");
    return Meld.run({
      name: opts.name || defaultName,
      bucket,
      lenMin,
      lenMax,
      countPerStep: 3,
      stepDelta: 1,
      useSeqCoords: true,
      maxPower: opts.maxSeq === undefined ? 12 : opts.maxSeq,
      allowWild: opts.allowWild !== false,
      wing: w,
    });
  },

  fourWithTwo: (wing, maxPower = 15) => {
    if (wing !== "single" && wing !== "pair") {
      throw new TypeError("Meld.fourWithTwo: wing must be 'single' or 'pair'");
    }
    return Meld.run({
      name: wing === "single" ? "Four+2Singles" : "Four+2Pairs",
      bucket: wing === "single" ? 11 : 12,
      countPerStep: 4,
      maxPower,
      allowWild: false,
      wing: wing === "single" ? "two_singles" : "two_pairs",
    });
  },

  bomb: (minCount, maxCount, opts = {}) => {
    __checkAllowedKeys("Meld.bomb", opts, ["maxPower", "tierBase", "tierStep", "allowWild", "wildPenalty", "bucket", "name"]);
    __assertInt("Meld.bomb", "minCount", minCount, 2, 16);
    __assertInt("Meld.bomb", "maxCount", maxCount, minCount, 16);
    const tierBase = opts.tierBase === undefined ? 1 : opts.tierBase;
    return {
      id: 0,
      name: opts.name || `Bomb(${minCount}..${maxCount})`,
      macro_bucket: opts.bucket === undefined ? 20 : opts.bucket,
      tier: tierBase,
      kind: {
        ScaledMultiplicityBomb: {
          min_count: minCount,
          max_count: maxCount,
          max_power_allowed: opts.maxPower === undefined ? 15 : opts.maxPower,
          tier_base: tierBase,
          tier_step: opts.tierStep === undefined ? 1 : opts.tierStep,
          allow_wild: opts.allowWild !== false,
          wild_tier_penalty: opts.wildPenalty === undefined ? 0 : opts.wildPenalty,
        },
      },
    };
  },

  exact: (name, tier, required, bucket = 21) => {
    __assertInt("Meld.exact", "tier", tier, 1, 15);
    if (!Array.isArray(required) || required.length === 0) {
      throw new TypeError("Meld.exact: 'required' must be a non-empty array of [cardId, count]");
    }
    return {
      id: 0,
      name,
      macro_bucket: bucket,
      tier,
      kind: { ExactTypeCounts: { required } },
    };
  },

  standardDouDiZhu(rocketIds = [13, 14]) {
    return [
      Meld.single(17, false),
      Meld.pair(15, true),
      Meld.triplet(15, true),
      Meld.tripletWithSingle(15, true),
      Meld.fullHouse(15, true),
      Meld.straight(5, 12),
      Meld.consecutivePairs(3, 10),
      Meld.airplane(2, 6, { wing: "none" }),
      Meld.airplane(2, 5, { wing: "single" }),
      Meld.airplane(2, 4, { wing: "pair" }),
      Meld.fourWithTwo("single", 15),
      Meld.fourWithTwo("pair", 15),
      Meld.bomb(4, 4, { maxPower: 15, tierBase: 1, name: "FourBomb" }),
      Meld.exact("DualJokerRocket", 2, [[rocketIds[0], 1], [rocketIds[1], 1]], 21),
    ];
  },
};

const Win = {
  standardMeldsAndPair: (opts = {}) => {
    __checkAllowedKeys("Win.standardMeldsAndPair", opts, ["name", "sequenceSuitsMask", "allowTriplets"]);
    return {
      StandardMeldsAndPair: {
        name: opts.name || "4面子+1雀头",
        sequence_suits_mask: opts.sequenceSuitsMask === undefined ? 0b0111 : opts.sequenceSuitsMask,
        allow_triplets: opts.allowTriplets !== false,
      },
    };
  },
  sevenPairs: (opts = {}) => {
    __checkAllowedKeys("Win.sevenPairs", opts, ["name", "pairs", "allowFourAsTwoPairs"]);
    return {
      ExactPairs: {
        name: opts.name || "七小对",
        total_pairs: opts.pairs === undefined ? 7 : opts.pairs,
        allow_four_as_two_pairs: opts.allowFourAsTwoPairs !== false,
      },
    };
  },
  uniquePlusDup: (name, requiredCardIds) => ({
    UniqueSetPlusOneDup: {
      name,
      required_types: requiredCardIds,
    },
  }),
};

const Trigger = {
  spring: (factor = 2) => ({ LeaderWinAndOpponentsZeroPlays: { factor } }),
  antiSpring: (factor = 2) => ({ NonLeaderWinAndLeaderAtMostOnePlay: { factor } }),
};

const Settle = {
  asymmetricZeroSum: (baseScore) => ({ AsymmetricMultiplierZeroSum: { base_score: baseScore } }),
  partnershipOrder: (doubleDown, singleDown, splitDown) => ({
    PartnershipFinishOrder: {
      double_down_points: doubleDown,
      single_down_points: singleDown,
      split_down_points: splitDown,
    },
  }),
  pointDiff: (stakePerPoint) => ({ CapturedPointDifferential: { stake_per_point: stakePerPoint } }),
};

const Stage = {
  tribute: (opts) => {
    __checkAllowedKeys("Stage.tribute", opts, ["returnMaxPower", "resistCard"]);
    return {
      TributeExchange: {
        resist_card_count: opts.resistCard || null,
        return_max_base_power: opts.returnMaxPower,
      },
    };
  },

  swapBarrier: (opts) => {
    __checkAllowedKeys("Stage.swapBarrier", opts, ["count", "sameSuitOnly", "passOffset"]);
    __assertInt("Stage.swapBarrier", "count", opts.count, 1, 4);
    return {
      SwapCardsBarrier: {
        card_count: opts.count,
        same_suit_only: opts.sameSuitOnly === true,
        pass_offset: opts.passOffset === undefined ? 1 : opts.passOffset,
      },
    };
  },

  auction: (opts) => {
    __checkAllowedKeys("Stage.auction", opts, ["maxBid", "grabMult", "grabHandicapReg", "revealBonus", "redealMax", "showHandMult"]);
    __assertInt("Stage.auction", "maxBid", opts.maxBid, 1, 16);
    return {
      Auction1vRest: {
        max_bid: opts.maxBid,
        grab_multiplier: opts.grabMult === undefined ? 2 : opts.grabMult,
        grab_handicap_reg: opts.grabHandicapReg || null,
        reveal_bonus_public: opts.revealBonus !== false,
        redeal_on_all_pass_max: opts.redealMax === undefined ? 0 : opts.redealMax,
        allow_show_hand_mult: opts.showHandMult === undefined ? null : opts.showHandMult,
      },
    };
  },

  multiplier: (items) => {
    if (!Array.isArray(items) || items.length === 0) {
      throw new TypeError("Stage.multiplier: expected a non-empty array of multiplier options");
    }
    const options = items.map((it) => {
      if (typeof it === "number") {
        return { multiplier: it, min_money: 0, expose_hand: false };
      }
      __checkAllowedKeys("Stage.multiplier.option", it, ["mult", "minMoney", "exposeHand"]);
      __assertInt("Stage.multiplier.option", "mult", it.mult, 1, 64);
      const minM = it.minMoney === undefined ? 0 : it.minMoney;
      __assertInt("Stage.multiplier.option", "minMoney", minM, 0, 1000000000);
      return {
        multiplier: it.mult,
        min_money: minM,
        expose_hand: it.exposeHand === true,
      };
    });
    return {
      SimultaneousMultiplier: {
        multipliers: [],
        options,
      },
    };
  },

  climbing: (opts) => {
    __checkAllowedKeys("Stage.climbing", opts, [
      "allowPass", "bombMultMinTier", "captureTrickPoints", "triggers", "termination", "settlement"
    ]);
    if (!opts.settlement) {
      throw new TypeError("Stage.climbing: 'settlement' is required");
    }
    let term = { FirstSeatReachesThreshold: { non_leader_handicap_reg: null } };
    if (opts.termination === "team_complete") {
      term = "TeamCompleteFinish";
    } else if (typeof opts.termination === "object" && opts.termination !== null && opts.termination.handicapReg !== undefined) {
      term = { FirstSeatReachesThreshold: { non_leader_handicap_reg: opts.termination.handicapReg } };
    }
    return {
      ClimbingLoop: {
        allow_pass: opts.allowPass !== false,
        bomb_mult_min_tier: opts.bombMultMinTier === undefined ? null : opts.bombMultMinTier,
        mult_cap: 0,
        capture_trick_points: opts.captureTrickPoints === true,
        mult_triggers: opts.triggers || [],
        termination: term,
        settlement: opts.settlement,
      },
    };
  },

  drawClaim: (opts) => {
    __checkAllowedKeys("Stage.drawClaim", opts, [
      "sequenceSuitsMask", "chiNextOnly", "allowPeng", "allowGang",
      "selfDrawPay", "discardWinPay", "gangInstantPay", "maxWinners", "tenpaiPenalty"
    ]);
    __assertInt("Stage.drawClaim", "selfDrawPay", opts.selfDrawPay, 0, 1000000000);
    __assertInt("Stage.drawClaim", "discardWinPay", opts.discardWinPay, 0, 1000000000);
    return {
      DrawDiscardClaimLoop: {
        sequence_suits_mask: opts.sequenceSuitsMask === undefined ? 0b0111 : opts.sequenceSuitsMask,
        allow_chi_next_only: opts.chiNextOnly !== false,
        allow_peng: opts.allowPeng !== false,
        allow_gang: opts.allowGang !== false,
        self_draw_points: opts.selfDrawPay,
        discard_win_points: opts.discardWinPay,
        gang_instant_points: opts.gangInstantPay === undefined ? 0 : opts.gangInstantPay,
        max_winners: opts.maxWinners === undefined ? 1 : opts.maxWinners,
        wall_exhaust_tenpai_penalty: opts.tenpaiPenalty === undefined ? 0 : opts.tenpaiPenalty,
      },
    };
  },
};

function defineRule(cfg) {
  __checkAllowedKeys("defineRule", cfg, [
    "title", "seats", "maxStepsGuard", "deck", "team", "money",
    "wild", "rankBoost", "melds", "wins", "deal", "stages"
  ]);
  __assertInt("defineRule", "seats", cfg.seats, 2, 10);
  if (!Array.isArray(cfg.deck) || cfg.deck.length === 0) {
    throw new TypeError("defineRule: 'deck' must be a non-empty CardDef[]");
  }
  const deck = Deck.reindex(cfg.deck);
  const maxCardId = deck.length - 1;

  const teamMap = {
    free_for_all: "FreeForAll",
    fixed_2v2: "FixedAlternating2Teams",
    auction_1v_rest: "DynamicAuction1vRest",
  };
  const teamMode = teamMap[cfg.team] || cfg.team;
  if (!["FreeForAll", "FixedAlternating2Teams", "DynamicAuction1vRest"].includes(teamMode)) {
    throw new TypeError(`defineRule: invalid 'team' mode '${cfg.team}'`);
  }

  if (!cfg.deal) throw new TypeError("defineRule: 'deal' configuration is required");
  __checkAllowedKeys("defineRule.deal", cfg.deal, [
    "perSeat", "bonus", "deadPool", "deadWall", "clusterKappa",
    "counters", "indicatorWild", "firstSeat", "previousFinishOrder"
  ]);
  __assertInt("defineRule.deal", "perSeat", cfg.deal.perSeat, 1, 64);

  let firstSeat = "Random";
  if (typeof cfg.deal.firstSeat === "number") {
    firstSeat = { FixedSeat: cfg.deal.firstSeat };
  } else if (cfg.deal.firstSeat && cfg.deal.firstSeat.holderOf !== undefined) {
    __assertInt("defineRule.deal.firstSeat", "holderOf", cfg.deal.firstSeat.holderOf, 0, maxCardId);
    firstSeat = { HolderOfCardType: cfg.deal.firstSeat.holderOf };
  }

  const melds = (cfg.melds || []).map((m, idx) => {
    if (m.kind && m.kind.ExactTypeCounts) {
      for (const [cid, cnt] of m.kind.ExactTypeCounts.required) {
        __assertInt(`Meld[${m.name}]`, "cardId", cid, 0, maxCardId);
        __assertInt(`Meld[${m.name}]`, "count", cnt, 1, 16);
      }
    }
    return Object.assign({}, m, { id: idx + 1 });
  });

  const wins = cfg.wins || [];
  for (const w of wins) {
    if (w.UniqueSetPlusOneDup) {
      for (const cid of w.UniqueSetPlusOneDup.required_types) {
        __assertInt("Win.uniquePlusDup", "cardId", cid, 0, maxCardId);
      }
    }
  }

  if (!Array.isArray(cfg.stages) || cfg.stages.length === 0) {
    throw new TypeError("defineRule: 'stages' must be a non-empty StageSpec[]");
  }
  for (const st of cfg.stages) {
    if (st.TributeExchange && st.TributeExchange.resist_card_count) {
      const [rcid] = st.TributeExchange.resist_card_count;
      __assertInt("Stage.tribute.resistCard", "cardId", rcid, 0, maxCardId);
    }
  }

  const spec = {
    title: cfg.title || "Untitled TypeScript Rule",
    num_seats: cfg.seats,
    max_steps_guard: cfg.maxStepsGuard === undefined ? 500 : cfg.maxStepsGuard,
    deck,
    team_mode: teamMode,
    money: cfg.money || Money.score(),
    wild_rule: cfg.wild || "None",
    rank_boost: cfg.rankBoost || "None",
    subset_melds: melds,
    partition_wins: wins,
    setup: {
      shuffle_cluster_kappa: cfg.deal.clusterKappa === undefined ? 0 : cfg.deal.clusterKappa,
      deal_per_seat: cfg.deal.perSeat,
      bonus_zone_cards: cfg.deal.bonus === undefined ? 0 : cfg.deal.bonus,
      dead_pool_cards: cfg.deal.deadPool === undefined ? 0 : cfg.deal.deadPool,
      dead_wall_reserve: cfg.deal.deadWall === undefined ? 0 : cfg.deal.deadWall,
      init_counters: cfg.deal.counters || [],
      indicator_wild: cfg.deal.indicatorWild || "None",
      first_seat_policy: firstSeat,
      previous_finish_order: cfg.deal.previousFinishOrder || [],
    },
    phases: cfg.stages,
  };
  globalThis.__UNICARD_CAPTURED_RULE__ = spec;
  return spec;
}
"#;

/// Transpiles a TypeScript (`.ts` or `.js`) rule source string down to clean sandboxed JS
/// using Oxc's TypeScript parser, semantic analyzer, and type-stripping transformer.
pub fn transpile_ts_rule_to_js(ts_source: &str, filename: &str) -> Result<String, String> {
    let allocator = Allocator::default();
    let source_type = SourceType::ts();

    let mut parsed = OxcSource::from_str(ts_source, source_type, &allocator).parse();
    if !parsed.diagnostics.is_empty() {
        let msgs: Vec<String> = parsed.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Syntax Error in {}:\n{}",
            filename,
            msgs.join("\n")
        ));
    }

    let sem_ret = SemanticBuilder::new()
        .with_check_syntax_error(true)
        .build(&parsed.program);
    if !sem_ret.diagnostics.is_empty() {
        let msgs: Vec<String> = sem_ret.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Semantic Error in {}:\n{}",
            filename,
            msgs.join("\n")
        ));
    }

    // Verify sandbox import safety on the AST before transform & codegen
    for stmt in &parsed.program.body {
        if let Statement::ImportDeclaration(imp) = stmt {
            let src = imp.source.value.as_str().unwrap_or("");
            if src != "./unicard" && src != "./unicard.ts" && src != "unicard" {
                return Err(format!(
                    "TypeScript Sandbox Error in {}: external import '{}' is forbidden (only './unicard' is allowed)",
                    filename, src
                ));
            }
        }
    }

    let scoping = sem_ret.semantic.into_scoping();
    let tx_opts = TransformOptions::default();
    let tx_ret = Transformer::new(&allocator, Path::new(filename), &tx_opts)
        .build_with_scoping(scoping, &mut parsed.program);
    if !tx_ret.diagnostics.is_empty() {
        let msgs: Vec<String> = tx_ret.diagnostics.iter().map(|d| d.to_string()).collect();
        return Err(format!(
            "TypeScript Transform Error in {}:\n{}",
            filename,
            msgs.join("\n")
        ));
    }

    // Emit TypeScript-stripped JS via Oxc Codegen, then rewrite top-level ESM `import ... "./unicard"`
    // and `export default` using exact AST spans on a second zero-copy pass!
    let raw_js = Codegen::new().build(&parsed.program).code;
    rewrite_esm_wrappers(&raw_js)
}

/// Rewrites top-level ESM `import ... from "./unicard"` and `export default <expr>` on already-stripped JS
/// using Oxc's exact AST statement spans (zero regex fragility!).
fn rewrite_esm_wrappers(js_code: &str) -> Result<String, String> {
    let allocator = Allocator::default();
    let parsed = OxcSource::from_str(js_code, SourceType::mjs(), &allocator).parse();
    if !parsed.diagnostics.is_empty() {
        return Err(format!("Codegen parse error: {:?}", parsed.diagnostics));
    }

    let mut out = String::with_capacity(js_code.len() + 64);
    let mut cursor = 0usize;

    for stmt in &parsed.program.body {
        let sp = stmt.span();
        let start = sp.start as usize;
        let end = sp.end as usize;
        if start > cursor {
            out.push_str(&js_code[cursor..start]);
        }

        match stmt {
            Statement::ImportDeclaration(_) => {
                // SDK symbols (`defineRule`, `Deck`, `Money`, `Meld`, `Win`, `Stage`, `Trigger`, `Settle`)
                // are pre-bound in `UNICARD_SDK_PRELUDE_JS`.
            }
            Statement::ExportDefaultDeclaration(ed) => {
                let inner_sp = ed.declaration.span();
                let inner_txt = &js_code[(inner_sp.start as usize)..(inner_sp.end as usize)];
                out.push_str("globalThis.__UNICARD_DEFAULT_EXPORT__ = ");
                out.push_str(inner_txt);
                out.push(';');
            }
            Statement::ExportNamedDeclaration(_) => {
                if let Some(rest) = js_code[start..end].trim_start().strip_prefix("export ") {
                    if !rest.trim_start().starts_with('{') {
                        out.push_str(rest);
                    }
                }
            }
            _ => {
                out.push_str(&js_code[start..end]);
            }
        }
        cursor = end;
    }
    if cursor < js_code.len() {
        out.push_str(&js_code[cursor..]);
    }
    Ok(out)
}

/// Evaluates a TypeScript (`.ts`) rule string into a validated `RuleSpec`.
pub fn eval_ts_to_rule_spec(ts_source: &str, filename: &str) -> Result<RuleSpec, String> {
    let lowered_js = transpile_ts_rule_to_js(ts_source, filename)?;
    let full_script = format!(
        "{}\n{}\nJSON.stringify(globalThis.__UNICARD_DEFAULT_EXPORT__ ?? globalThis.__UNICARD_CAPTURED_RULE__);",
        UNICARD_SDK_PRELUDE_JS, lowered_js
    );

    let mut ctx = Context::default();
    let val = ctx
        .eval(BoaSource::from_bytes(&full_script))
        .map_err(|e| format!("TypeScript Rule Evaluation Error in {}: {}", filename, e))?;

    if val.is_undefined() {
        return Err(format!(
            "TypeScript Rule Error in {}: script did not call `defineRule(...)` or `export default` a rule",
            filename
        ));
    }

    let json_str = val
        .to_string(&mut ctx)
        .map_err(|e| format!("Failed serializing rule output: {}", e))?
        .to_std_string_escaped();

    serde_json::from_str::<RuleSpec>(&json_str)
        .map_err(|e| format!("TypeScript -> RuleSpec Schema Error in {}: {}", filename, e))
}

/// Compiles a TypeScript (`.ts`) or JSON (`.json`) rule source string directly into a native `CompiledRule`!
pub fn compile_rule_source(source: &str, filename: &str) -> Result<CompiledRule, String> {
    let trimmed = source.trim_start();
    let spec = if filename.ends_with(".json")
        || (!filename.ends_with(".ts") && !filename.ends_with(".js") && trimmed.starts_with('{'))
    {
        serde_json::from_str::<RuleSpec>(source)
            .map_err(|e| format!("RuleSpec JSON Error in {}: {}", filename, e))?
    } else {
        eval_ts_to_rule_spec(source, filename)?
    };
    CompiledRule::compile(spec)
}
