"""Unified card tokens, DouZero environment mappings, and legal move validation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

# Canonical single-character card representation (ordered high -> low for display, low -> high for env)
CARD_ORDER_LOW_TO_HIGH: tuple[str, ...] = (
    "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", "2", "X", "D"
)
CARD_ORDER_HIGH_TO_LOW: tuple[str, ...] = tuple(reversed(CARD_ORDER_LOW_TO_HIGH))
CARD_RANK_INDEX: dict[str, int] = {c: i for i, c in enumerate(CARD_ORDER_LOW_TO_HIGH)}

REAL_CARD_TO_ENV: dict[str, int] = {
    "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
    "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
    "2": 17, "X": 20, "D": 30,
}
ENV_CARD_TO_REAL: dict[int, str] = {v: k for k, v in REAL_CARD_TO_ENV.items()}

STANDARD_DECK_COUNTS: dict[str, int] = {
    "3": 4, "4": 4, "5": 4, "6": 4, "7": 4, "8": 4, "9": 4,
    "T": 4, "J": 4, "Q": 4, "K": 4, "A": 4, "2": 4,
    "X": 1, "D": 1,
}

ALL_ENV_CARDS: list[int] = sorted(
    env_val for card, count in STANDARD_DECK_COUNTS.items() for env_val in [REAL_CARD_TO_ENV[card]] * count
)

# Maps han-card-tracker YOLO labels & common aliases to canonical single-char tokens
YOLO_LABEL_TO_CARD: dict[str, str] = {
    "three": "3", "3": "3",
    "four": "4", "4": "4",
    "five": "5", "5": "5",
    "six": "6", "6": "6",
    "seven": "7", "7": "7",
    "eight": "8", "8": "8",
    "nine": "9", "9": "9",
    "ten": "T", "10": "T", "T": "T",
    "J": "J", "j": "J",
    "Q": "Q", "q": "Q",
    "K": "K", "k": "K",
    "A": "A", "a": "A",
    "two": "2", "2": "2",
    "joker": "X", "小": "X", "X": "X", "black_joker": "X",
    "JOKER": "D", "大": "D", "D": "D", "red_joker": "D",
}

_SEQUENCE_RANKS: tuple[str, ...] = ("3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_SEQUENCE_IDX: dict[str, int] = {r: i for i, r in enumerate(_SEQUENCE_RANKS)}


def normalize_card_label(label: str) -> str | None:
    """Convert a raw YOLO class label into a canonical single-char card token."""
    return YOLO_LABEL_TO_CARD.get(label.strip())


def sort_cards_high_to_low(cards: Iterable[str]) -> str:
    """Return canonical card string sorted from D, X, 2, A ... down to 3 (matches HLDDZ hand order)."""
    return "".join(sorted(cards, key=lambda c: -CARD_RANK_INDEX[c]))


def sort_cards_low_to_high(cards: Iterable[str]) -> str:
    """Return canonical card string sorted from 3 ... up to D."""
    return "".join(sorted(cards, key=lambda c: CARD_RANK_INDEX[c]))


def cards_to_env_list(cards: str | Sequence[str]) -> list[int]:
    """Convert canonical card tokens into sorted DouZero integer codes."""
    return sorted(REAL_CARD_TO_ENV[c] for c in cards)


def env_list_to_cards(env_cards: Iterable[int], high_to_low: bool = False) -> str:
    """Convert DouZero integer codes back into a canonical card string."""
    chars = [ENV_CARD_TO_REAL[v] for v in env_cards]
    return sort_cards_high_to_low(chars) if high_to_low else sort_cards_low_to_high(chars)


def is_valid_card_multiset(cards: Sequence[str]) -> bool:
    """Return True if all tokens are valid and counts do not exceed a single 54-card deck."""
    if not cards:
        return False
    counts = Counter(cards)
    return all(0 < c <= STANDARD_DECK_COUNTS.get(k, 0) for k, c in counts.items())


def is_valid_doudizhu_move(cards: str | Sequence[str]) -> bool:
    """Validate whether a non-empty card combination is a legal classic DouDizhu play."""
    n = len(cards)
    if n == 0 or n > 20 or not is_valid_card_multiset(cards):
        return False
    counts = Counter(cards)
    if n == 1:
        return True
    if n == 2:
        return len(counts) == 1 or set(counts) == {"X", "D"}
    if n == 3:
        return len(counts) == 1
    if n == 4:
        return len(counts) == 1 or sorted(counts.values()) == [1, 3]
    if n == 5 and sorted(counts.values()) == [2, 3]:
        return True
    if n == 6 and any(c == 4 for c in counts.values()):
        return True
    if n == 8 and sorted(counts.values()) in ([2, 2, 4], [4, 4]):
        return True

    if all(r in _SEQUENCE_IDX for r in counts):
        idxs = sorted(_SEQUENCE_IDX[r] for r in counts)
        if idxs[-1] - idxs[0] + 1 == len(idxs):
            if n >= 5 and all(c == 1 for c in counts.values()):
                return True
            if n >= 6 and n % 2 == 0 and all(c == 2 for c in counts.values()):
                return True

    triple_idxs = sorted(_SEQUENCE_IDX[r] for r, c in counts.items() if c >= 3 and r in _SEQUENCE_IDX)
    for start in range(len(triple_idxs)):
        for end in range(start + 2, len(triple_idxs) + 1):
            if triple_idxs[end - 1] - triple_idxs[start] + 1 != end - start:
                break
            k = end - start
            body = Counter({_SEQUENCE_RANKS[idx]: 3 for idx in triple_idxs[start:end]})
            leftover = counts - body
            rem_n = n - 3 * k
            if rem_n == 0 or rem_n == k:
                return True
            if rem_n == 2 * k and all(c % 2 == 0 for c in leftover.values()):
                return True
    return False


def format_pretty_cards(cards: str) -> str:
    """Format canonical cards into readable string (e.g. T -> 10, X -> 小王, D -> 大王)."""
    if not cards:
        return "不出(Pass)"
    mapping = {"T": "10", "X": "小王", "D": "大王"}
    return " ".join(mapping.get(c, c) for c in cards)
