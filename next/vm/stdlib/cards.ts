/**
 * `stdlib/cards.ts` — External TypeScript Standard Library for Common Fixed-Deck Card/Tile Tables.
 *
 * Pure user-space library functions compiling down to `Card.def(...)` rows from `stdlib/core.ts`.
 * Users can inspect, modify, or bypass these helpers completely without touching the Rust VM.
 */

import { assertInt, Card, checkAllowedKeys, type CardDef } from "./core";

export type StandardPokerRank =
  | "2"
  | "3"
  | "4"
  | "5"
  | "6"
  | "7"
  | "8"
  | "9"
  | "10"
  | "J"
  | "Q"
  | "K"
  | "A";

const POKER_CLIMBING_ORDER: readonly [StandardPokerRank, number][] = [
  ["3", 3],
  ["4", 4],
  ["5", 5],
  ["6", 6],
  ["7", 7],
  ["8", 8],
  ["9", 9],
  ["10", 10],
  ["J", 11],
  ["Q", 12],
  ["K", 13],
  ["A", 14],
  ["2", 15],
];

const SUITED_NATURAL_ORDER: readonly [StandardPokerRank, number][] = [
  ["2", 2],
  ["3", 3],
  ["4", 4],
  ["5", 5],
  ["6", 6],
  ["7", 7],
  ["8", 8],
  ["9", 9],
  ["10", 10],
  ["J", 11],
  ["Q", 12],
  ["K", 13],
  ["A", 14],
];

export const Cards = {
  /**
   * 1D ungrouped rank-only card set (e.g. 54-card or stripped 46/48-card poker where suit is irrelevant).
   */
  suitlessPoker(opts: {
    readonly ranks?: readonly StandardPokerRank[];
    readonly copies?: number;
    readonly jokers?: boolean | number;
    readonly score510K?: boolean;
  } = {}): CardDef[] {
    checkAllowedKeys("Cards.suitlessPoker", opts, ["ranks", "copies", "jokers", "score510K"]);
    const copies = opts.copies ?? 4;
    assertInt("Cards.suitlessPoker", "copies", copies, 1, 16);
    const rankMap = new Map(POKER_CLIMBING_ORDER);
    const selected = opts.ranks ?? POKER_CLIMBING_ORDER.map(([r]) => r);
    const score510K = opts.score510K ?? true;

    const out: CardDef[] = [];
    for (const r of selected) {
      const rank = rankMap.get(r);
      if (rank === undefined) {
        throw new TypeError(`Cards.suitlessPoker: unknown rank '${r}'`);
      }
      const coords: [number, number] = rank <= 14 ? [rank - 2, -1] : [-1, -1];
      const score = score510K ? (r === "5" ? 5 : r === "10" || r === "K" ? 10 : 0) : 0;
      out.push(Card.def({ label: r, group: 0, rank, coords, score, count: copies }));
    }

    if (opts.jokers !== false) {
      const jCount = typeof opts.jokers === "number" ? opts.jokers : 1;
      assertInt("Cards.suitlessPoker", "jokers", jCount, 1, 8);
      out.push(Card.def({ label: "小王", group: -1, rank: 16, coords: [-1, -1], count: jCount }));
      out.push(Card.def({ label: "大王", group: -1, rank: 17, coords: [-1, -1], count: jCount }));
    }

    return Card.reindex(out);
  },

  /**
   * 2D `(group, rank)` multi-deck suited card set (e.g. 52/54/108-card poker with suit groups and dual-coordinate Ace `[1, 14]`).
   */
  suitedPoker(opts: {
    readonly decks?: number;
    readonly suits?: readonly string[];
    readonly dualAceCoords?: boolean;
    readonly jokers?: boolean;
    readonly score510K?: boolean;
  } = {}): CardDef[] {
    checkAllowedKeys("Cards.suitedPoker", opts, [
      "decks",
      "suits",
      "dualAceCoords",
      "jokers",
      "score510K",
    ]);
    const decks = opts.decks ?? 2;
    assertInt("Cards.suitedPoker", "decks", decks, 1, 4);
    const suits = opts.suits ?? ["♠", "♥", "♣", "♦"];
    const dualAce = opts.dualAceCoords ?? true;
    const score510K = opts.score510K ?? false;

    const out: CardDef[] = [];
    suits.forEach((sym, grpIdx) => {
      for (const [rName, rVal] of SUITED_NATURAL_ORDER) {
        const coords: [number, number] =
          rName === "A" && dualAce ? [1, 14] : [rVal, -1];
        const score = score510K ? (rName === "5" ? 5 : rName === "10" || rName === "K" ? 10 : 0) : 0;
        out.push(
          Card.def({
            label: `${sym}${rName}`,
            group: grpIdx,
            rank: rVal,
            coords,
            score,
            count: decks,
          })
        );
      }
    });

    if (opts.jokers !== false) {
      out.push(Card.def({ label: "小王", group: -1, rank: 16, coords: [-1, -1], count: decks }));
      out.push(Card.def({ label: "大王", group: -1, rank: 17, coords: [-1, -1], count: decks }));
    }

    return Card.reindex(out);
  },

  /**
   * Numbered coordinate groups + optional non-adjacent honor items (e.g. 108/136-tile Mahjong or Rummikub).
   */
  numberedAndHonorTiles(opts: {
    readonly numberedGroups?: readonly string[];
    readonly maxNumber?: number;
    readonly honors?: readonly string[];
    readonly copies?: number;
  } = {}): CardDef[] {
    checkAllowedKeys("Cards.numberedAndHonorTiles", opts, [
      "numberedGroups",
      "maxNumber",
      "honors",
      "copies",
    ]);
    const groups = opts.numberedGroups ?? ["万", "筒", "条"];
    const maxNum = opts.maxNumber ?? 9;
    const copies = opts.copies ?? 4;
    const honors = opts.honors ?? ["东", "南", "西", "北", "中", "发", "白"];
    assertInt("Cards.numberedAndHonorTiles", "maxNumber", maxNum, 1, 20);
    assertInt("Cards.numberedAndHonorTiles", "copies", copies, 1, 8);

    const out: CardDef[] = [];
    groups.forEach((suffix, grpIdx) => {
      for (let v = 1; v <= maxNum; v++) {
        out.push(
          Card.def({
            label: `${v}${suffix}`,
            group: grpIdx,
            rank: v,
            coords: [v, -1],
            count: copies,
          })
        );
      }
    });

    const honorGroup = groups.length;
    honors.forEach((hName, idx) => {
      out.push(
        Card.def({
          label: hName,
          group: honorGroup,
          rank: 20 + idx,
          coords: [-1, -1],
          count: copies,
        })
      );
    });

    return Card.reindex(out);
  },
} as const;
