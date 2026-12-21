"""Platform-independent AI agent interface for bidding, doubling, and card play."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BidDecision:
    should_bid: bool
    bid_score: float
    farmer_score: float
    recommended_score_level: int = 0   # 0, 1, 2, 3 for 1分/2分/3分 score-bidding rooms
    reason: str = ""


@dataclass(frozen=True)
class DoubleDecision:
    level: int                # 0 = 不加倍, 2 = 加倍, 4 = 超级加倍
    predicted_score: float
    should_mingpai: bool = False
    reason: str = ""


@dataclass(frozen=True)
class PlayDecision:
    cards: str                # Canonical high->low string (e.g. "22" or "AKQJT" or "" for Pass)
    score: float
    top_candidates: list[tuple[str, float]] = field(default_factory=list)


class BaseCardAgent(ABC):
    """Unified decision contract shared by pretrained DouZero-ResNet and future self-trained TinyLM models."""

    name: str = "base"

    @abstractmethod
    def decide_bid(
        self,
        hand_cards: str,
        is_steal: bool = False,
        already_bid_once: bool = False,
    ) -> BidDecision:
        """Decide whether to 叫地主 (`is_steal=False`), 抢地主 (`is_steal=True`), or 1/2/3分."""

    @abstractmethod
    def decide_double(
        self,
        hand_cards: str,
        bottom_cards: str,
        my_position: str,
        was_stolen: bool = False,
    ) -> DoubleDecision:
        """Decide 不加倍 (0), 加倍 (2), or 超级加倍 (4) once landlord and 3 bottom cards are known."""

    @abstractmethod
    def init_round(
        self,
        my_position: str,
        my_hand_cards: str,
        bottom_cards: str,
    ) -> None:
        """Initialize internal game state for `my_position` in {'landlord', 'landlord_up', 'landlord_down'}."""

    @abstractmethod
    def record_move(self, seat_position: str, played_cards: str) -> None:
        """Advance internal game state after any player (`landlord`, `landlord_down`, `landlord_up`) plays or passes (`""`)."""

    def sync_turn_state(
        self,
        my_position: str,
        my_hand_cards: str,
        bottom_cards: str = "",
        rival_move_cards: str = "",
        rival_seat: str | None = None,
        played_by_seat: dict[str, str] | None = None,
        action_history: list[tuple[str, str]] | None = None,
        cards_left_by_seat: dict[str, int] | None = None,
    ) -> bool:
        """Re-synchronize internal model state directly from live screen truth (mid-game or post-human-takeover).

        Returns `True` if state is clean and ready for `decide_play()`.
        """
        self.init_round(my_position, my_hand_cards, bottom_cards)
        return True

    @abstractmethod
    def decide_play(self) -> PlayDecision:
        """Compute the best legal move for `my_position` at the current turn without mutating state yet."""
