"""OS-agnostic human-like input pacing, deliberation thinking time, multi-point micro-ops, and safe coordinate jitter.

Simulates authentic human card-player behavior:
  1. Thinking time (`turn_think_delay`): scales naturally with opening hand scan (first turn of round),
     combo length, and score ambiguity between top candidate moves (when `|q1 - q2|` is small).
  2. Multi-point selection & micro-gestures:
     - Accelerating Fitts's-Law cadence across multi-card selections (card 1 -> card 2..k).
     - Natural left-to-right vs right-to-left scan variation.
     - Occasional realistic multi-point hesitation / re-tap micro-operation (~11% on multi-card turns:
       tapping a card, pausing briefly to reconsider, tapping it back or tapping a neutral table spot).
  3. Bounding-box-safe 2D truncated-Gaussian coordinate jitter (`sample_box_point` / `sample_card_point`):
     never hits the exact same pixel twice while staying strictly inside each overlapping card's exposed strip.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence

from easycard.vision.yolo_cards import HandCardSlot

PACING_MULTIPLIERS: dict[str, float] = {
    "fast": 0.62,
    "natural": 1.00,
    "cautious": 1.45,
}


@dataclass
class HumanizerConfig:
    enabled: bool = True
    pacing: str = "natural"                 # "fast" | "natural" | "cautious"
    enable_multipoint_micro_ops: bool = False
    box_inset_x: float = 0.24
    box_inset_y: float = 0.25

    @property
    def scale(self) -> float:
        return PACING_MULTIPLIERS.get(self.pacing, 1.0)


class ActionHumanizer:
    """Stateful human-like thinking, multi-point cadence, and spatial jitter generator."""

    def __init__(self, config: HumanizerConfig | None = None, seed: int | None = None) -> None:
        self.cfg = config or HumanizerConfig()
        self._rng = random.Random(seed)
        self._last_click_xy: tuple[float, float] = (-1.0, -1.0)

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def sample_box_point(
        self,
        bbox: tuple[float, float, float, float],
        inset_x: float | None = None,
        inset_y: float | None = None,
    ) -> tuple[float, float]:
        """Sample a 2D truncated-Gaussian click point strictly inside `bbox`'s safe interior."""
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        if not self.cfg.enabled:
            return cx, cy

        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        ix = self.cfg.box_inset_x if inset_x is None else inset_x
        iy = self.cfg.box_inset_y if inset_y is None else inset_y

        sx1 = x1 + ix * w
        sx2 = x2 - ix * w
        sy1 = y1 + iy * h
        sy2 = y2 - iy * h
        if sx2 <= sx1:
            sx1, sx2 = cx, cx
        if sy2 <= sy1:
            sy1, sy2 = cy, cy

        sig_x = max(0.0012, 0.32 * (sx2 - sx1))
        sig_y = max(0.0015, 0.32 * (sy2 - sy1))

        px, py = cx, cy
        for _ in range(4):
            px = self._clamp(self._rng.gauss(cx, sig_x), sx1, sx2)
            py = self._clamp(self._rng.gauss(cy, sig_y), sy1, sy2)
            if math.hypot(px - self._last_click_xy[0], py - self._last_click_xy[1]) >= 0.0022:
                break

        self._last_click_xy = (px, py)
        return px, py

    def sample_fallback_point(
        self,
        norm_x: float,
        norm_y: float,
        radius_x: float = 0.016,
        radius_y: float = 0.014,
    ) -> tuple[float, float]:
        return self.sample_box_point(
            (norm_x - radius_x, norm_y - radius_y, norm_x + radius_x, norm_y + radius_y),
            inset_x=0.10,
            inset_y=0.10,
        )

    def sample_card_point(self, slot: HandCardSlot) -> tuple[float, float]:
        """Sample a safe click coordinate inside `slot`'s exposed vertical card strip."""
        if not self.cfg.enabled:
            return slot.click_xy
        safe = getattr(slot, "safe_box", None)
        if safe is not None:
            return self.sample_box_point(safe, inset_x=0.08, inset_y=0.08)
        cx, cy = slot.click_xy
        return self.sample_box_point((cx - 0.0035, cy - 0.022, cx + 0.0035, cy + 0.026), inset_x=0.05, inset_y=0.05)

    def sample_neutral_felt_point(self) -> tuple[float, float]:
        """Safe empty green/brown table felt area where a human tap has zero UI side effects."""
        return self.sample_box_point((0.16, 0.45, 0.22, 0.50), inset_x=0.10, inset_y=0.10)

    def sample_hold_ms(self) -> int:
        """Realistic human left-click press-to-release duration (`26..88 ms`, median ~`46 ms`)."""
        if not self.cfg.enabled:
            return 22
        raw = self._rng.lognormvariate(math.log(46.0), 0.23)
        return int(round(self._clamp(raw, 26.0, 88.0)))

    def sample_move_steps(self, target_xy: tuple[float, float]) -> int:
        """Choose 2..6 curved pointer approach steps based on travel distance."""
        if not self.cfg.enabled:
            return 1
        if self._last_click_xy[0] < 0:
            return self._rng.randint(3, 5)
        dist = math.hypot(target_xy[0] - self._last_click_xy[0], target_xy[1] - self._last_click_xy[1])
        if dist < 0.07:
            return self._rng.randint(2, 3)
        if dist < 0.30:
            return self._rng.randint(3, 5)
        return self._rng.randint(4, 6)

    def turn_think_delay(
        self,
        phase: str,
        card_count: int = 1,
        top_candidates: Sequence[tuple[str, float]] = (),
        is_first_action_of_round: bool = False,
    ) -> float:
        """Sample realistic human thinking pause before acting."""
        if not self.cfg.enabled:
            return 0.0
        s = self.cfg.scale

        if phase == "my_turn_yaobuqi":
            base = self._rng.lognormvariate(math.log(0.30), 0.22)
            return s * self._clamp(base, 0.18, 0.58)

        if phase in ("bidding", "doubling"):
            # Players scan their newly dealt 17/20 cards before bidding or doubling
            med = 0.62 if is_first_action_of_round else 0.48
            base = self._rng.lognormvariate(math.log(med), 0.26)
            return s * self._clamp(base, 0.28, 1.25)

        if phase == "lobby":
            base = self._rng.lognormvariate(math.log(0.68), 0.25)
            return s * self._clamp(base, 0.42, 1.30)

        # Card play thinking time:
        # 1. Base reaction + combo length + opening hand scan
        median_t = 0.38 + 0.032 * max(0, min(card_count - 1, 8))
        if is_first_action_of_round:
            median_t += 0.26
        # 2. Ambiguity deliberation when top-2 candidate moves have very close EV (|q1 - q2| < 0.14)
        if len(top_candidates) >= 2:
            gap = abs(float(top_candidates[0][1]) - float(top_candidates[1][1]))
            if gap < 0.14:
                median_t += 0.22
            elif len(top_candidates) >= 4:
                median_t += 0.08

        raw = self._rng.lognormvariate(math.log(median_t), 0.26)
        if card_count >= 2 and self._rng.random() < 0.10:
            raw += self._rng.uniform(0.18, 0.45)
        return s * self._clamp(raw, 0.24, 1.65)

    def inter_card_delay(self, prev_x: float | None, next_x: float, step_index: int = 0) -> float:
        """Fitts's-Law distance-aware interval with human rhythm acceleration on contiguous cards."""
        if not self.cfg.enabled:
            return 0.038
        dist = abs(next_x - prev_x) if prev_x is not None else 0.04
        # Humans tap slightly faster on the 2nd..5th card of a familiar run than on the 1st transition
        accel = max(0.78, 1.0 - 0.05 * min(step_index, 4))
        raw = (self._rng.gauss(0.092, 0.020) + 0.18 * dist) * accel
        return self.cfg.scale * self._clamp(raw, 0.058, 0.28)

    def pre_submit_delay(self, card_count: int = 1) -> float:
        """Visual verification pause between popping the last card and hitting '出牌'."""
        if not self.cfg.enabled:
            return 0.09
        med = 0.165 + (0.045 if card_count >= 3 else 0.0)
        raw = self._rng.gauss(med, 0.042)
        return self.cfg.scale * self._clamp(raw, 0.095, 0.36)

    def choose_card_scan_reverse(self) -> bool:
        """Humans scan high-to-low (L->R, False) ~65% of turns and low-to-high (R->L, True) ~35%."""
        if not self.cfg.enabled:
            return True
        return self._rng.random() < 0.35

    def should_do_hesitation_retap(self, hand_size: int, play_size: int) -> bool:
        """With ~11% probability on mid-game turns, simulate a natural multi-point hesitation tap & undo."""
        if not (self.cfg.enabled and self.cfg.enable_multipoint_micro_ops):
            return False
        if hand_size < 5 or play_size < 1:
            return False
        return self._rng.random() < 0.11

    def hesitation_pause(self) -> float:
        return self.cfg.scale * self._rng.uniform(0.14, 0.28)
