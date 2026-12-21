"""Plug-in adapter skeleton for future self-trained / loop-trained TinyLM (FableDan/DanLM-style) checkpoints."""

from __future__ import annotations

from pathlib import Path

from .base import BaseCardAgent, BidDecision, DoubleDecision, PlayDecision


class TinyLMCardAgent(BaseCardAgent):
    """Placeholder adapter for swapping in our own `FableDan` / `TinyLM` checkpoints during loop training.

    Once trained on Jetson Thor, pass `--agent tinylm --checkpoint ckpts/doudizhu_tinylm/best.pt`
    to run live HLDDZ games with zero changes to `vision/`, `platform/`, `recorder/`, or `runner/`.
    """

    name = "tinylm"

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"TinyLM checkpoint not found at {self.checkpoint_path}. "
                "Use `--agent douzero_resnet` for ready-made pretrained play while collecting trajectories."
            )
        self._history_tokens: list[str] = []

    def decide_bid(self, hand_cards: str, is_steal: bool = False, already_bid_once: bool = False) -> BidDecision:
        raise NotImplementedError("Wire TinyLM bidding head once self-play checkpoint is exported.")

    def decide_double(self, hand_cards: str, bottom_cards: str, my_position: str, was_stolen: bool = False) -> DoubleDecision:
        raise NotImplementedError("Wire TinyLM doubling head once self-play checkpoint is exported.")

    def init_round(self, my_position: str, my_hand_cards: str, bottom_cards: str) -> None:
        self._history_tokens = [f"MODE:CLASSIC", f"SEAT:{my_position}", f"BOTTOM:{bottom_cards}"]

    def record_move(self, seat_position: str, played_cards: str) -> None:
        self._history_tokens.append(f"{seat_position}:{played_cards or 'PASS'}")

    def decide_play(self) -> PlayDecision:
        raise NotImplementedError("Wire TinyLM causal encoder + Q-head inference.")
