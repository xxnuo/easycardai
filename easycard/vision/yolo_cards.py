"""Platform-independent YOLOv11 card detector (pure ONNX Runtime) & 5-zone HLDDZ layout analyzer."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
import time
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

from easycard.cards import (
    CARD_RANK_INDEX,
    normalize_card_label,
    sort_cards_high_to_low,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_ONNX = (
    REPO_ROOT
    / "thirdparty"
    / "han-card-tracker"
    / "yolo"
    / "weights"
    / "11s768"
    / "best.onnx"
)


@dataclass(frozen=True)
class DetectedCard:
    """Single detected playing card in normalized (0..1) surface coordinates."""

    card: str                                    # Canonical token: '3'..'9','T','J','Q','K','A','2','X','D'
    raw_label: str                               # Raw YOLO class name
    confidence: float
    bbox: tuple[float, float, float, float]      # (x1, y1, x2, y2) normalized 0..1

    @property
    def cx(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass(frozen=True)
class HandCardSlot:
    """A card in the player's own bottom hand row with pop-up state and neighbor-safe jitter bounds."""

    card: str
    bbox: tuple[float, float, float, float]
    is_selected: bool                            # True when card is popped upward in HLDDZ UI
    click_xy: tuple[float, float]                # Safe normalized (x, y) on exposed left strip / center
    safe_box: tuple[float, float, float, float] | None = None  # Neighbor-safe inner 2D jitter bounds


@dataclass
class TableCardSnapshot:
    """Structured 5-zone card perception result for one frame."""

    all_detections: list[DetectedCard] = field(default_factory=list)
    hand_slots: list[HandCardSlot] = field(default_factory=list)
    bottom_cards: list[DetectedCard] = field(default_factory=list)
    left_played: list[DetectedCard] = field(default_factory=list)
    self_played: list[DetectedCard] = field(default_factory=list)
    right_played: list[DetectedCard] = field(default_factory=list)
    unselected_rail_y1: float | None = None
    inference_ms: float = 0.0

    @property
    def hand_str(self) -> str:
        return sort_cards_high_to_low(s.card for s in self.hand_slots)

    @property
    def hand_visual_str(self) -> str:
        return "".join(s.card for s in self.hand_slots)

    @property
    def selected_hand_str(self) -> str:
        return sort_cards_high_to_low(s.card for s in self.hand_slots if s.is_selected)

    @property
    def bottom_str(self) -> str:
        return sort_cards_high_to_low(c.card for c in self.bottom_cards)

    @property
    def left_played_str(self) -> str:
        return sort_cards_high_to_low(c.card for c in self.left_played)

    @property
    def self_played_str(self) -> str:
        return sort_cards_high_to_low(c.card for c in self.self_played)

    @property
    def right_played_str(self) -> str:
        return sort_cards_high_to_low(c.card for c in self.right_played)


def _nms_boxes(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    if len(boxes_xyxy) == 0:
        return []
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_thresh]
    return keep


class YoloCardDetector:
    """Platform-independent ONNX Runtime detector for HLDDZ playing cards (PC & Mobile layouts)."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_YOLO_ONNX,
        conf_threshold: float = 0.54,
        iou_threshold: float = 0.45,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {self.onnx_path}")
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._tracked_unselected_y1: float | None = None

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers or ["CPUExecutionProvider"],
        )

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 480
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 768

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            parsed = ast.literal_eval(meta["names"])
            self.class_names: dict[int, str] = {int(k): str(v) for k, v in parsed.items()}
        else:
            default_names = [
                "two", "three", "four", "five", "six", "seven", "eight",
                "nine", "ten", "J", "Q", "K", "A", "joker", "JOKER",
            ]
            self.class_names = {i: n for i, n in enumerate(default_names)}

    def detect_cards(self, bgr_image: np.ndarray) -> tuple[list[DetectedCard], float]:
        t0 = time.perf_counter()
        orig_h, orig_w = bgr_image.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            return [], 0.0

        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        pad_w = (self.input_w - new_w) / 2.0
        pad_h = (self.input_h - new_h) / 2.0

        interp = cv2.INTER_AREA if scale < 0.75 else cv2.INTER_LINEAR
        resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=interp)
        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)

        outputs = self.session.run(None, {self.input_name: blob})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes_cxcywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        confidences = cls_scores[np.arange(len(cls_scores)), class_ids]

        low_floor = min(self.conf_threshold, 0.38)
        mask = confidences >= low_floor
        if not np.any(mask):
            return [], (time.perf_counter() - t0) * 1000.0

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        x1 = (boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - left) / scale
        y1 = (boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - top) / scale
        x2 = (boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - left) / scale
        y2 = (boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - top) / scale

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        offset = class_ids.astype(np.float32) * float(max(orig_w, orig_h) * 2)
        shifted_boxes = boxes_xyxy + offset[:, None]
        keep = _nms_boxes(shifted_boxes, confidences, self.iou_threshold)

        detected: list[DetectedCard] = []
        for idx in keep:
            conf = float(confidences[idx])
            raw_label = self.class_names.get(int(class_ids[idx]), str(class_ids[idx]))
            card_tok = normalize_card_label(raw_label)
            if card_tok is None:
                continue
            nx1 = float(np.clip(boxes_xyxy[idx, 0] / orig_w, 0.0, 1.0))
            ny1 = float(np.clip(boxes_xyxy[idx, 1] / orig_h, 0.0, 1.0))
            nx2 = float(np.clip(boxes_xyxy[idx, 2] / orig_w, 0.0, 1.0))
            ny2 = float(np.clip(boxes_xyxy[idx, 3] / orig_h, 0.0, 1.0))
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            cy = 0.5 * (ny1 + ny2)
            cx = 0.5 * (nx1 + nx2)
            in_mini_bottom_zone = (0.025 <= cy <= 0.19 and 0.24 <= cx <= 0.83 and (ny2 - ny1) <= 0.09)
            if conf < self.conf_threshold and not in_mini_bottom_zone:
                continue
            detected.append(
                DetectedCard(
                    card=card_tok,
                    raw_label=raw_label,
                    confidence=conf,
                    bbox=(nx1, ny1, nx2, ny2),
                )
            )

        detected = self._deduplicate_same_physical_card(detected)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detected, elapsed_ms

    @staticmethod
    def _deduplicate_same_physical_card(cards: Sequence[DetectedCard]) -> list[DetectedCard]:
        ordered = sorted(cards, key=lambda c: -c.confidence)
        kept: list[DetectedCard] = []
        for c in ordered:
            duplicate = False
            for k in kept:
                if c.card != k.card:
                    continue
                dx = abs(c.cx - k.cx)
                dy = abs(c.cy - k.cy)
                ref_w = max(c.width, k.width, 0.012)
                ref_h = max(c.height, k.height, 0.02)
                if dx < 0.44 * ref_w and dy < 0.58 * ref_h:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(c)
        return kept

    @staticmethod
    def _select_bottom_triplet(candidates: Sequence[DetectedCard]) -> list[DetectedCard]:
        if not candidates:
            return []
        ordered = sorted(candidates, key=lambda c: c.cx)
        if len(ordered) <= 3:
            return list(ordered)
        best_group: list[DetectedCard] = list(ordered[:3])
        best_metric = -1e9
        for i in range(len(ordered) - 2):
            grp = ordered[i : i + 3]
            span_x = grp[-1].cx - grp[0].cx
            span_y = max(c.cy for c in grp) - min(c.cy for c in grp)
            if span_y > 0.045 or span_x > 0.18:
                continue
            metric = sum(c.confidence for c in grp) - 2.0 * span_x - 4.0 * span_y
            if metric > best_metric:
                best_metric = metric
                best_group = list(grp)
        return best_group

    def analyze_table(self, bgr_image: np.ndarray) -> TableCardSnapshot:
        detections, ms = self.detect_cards(bgr_image)
        snap = TableCardSnapshot(all_detections=detections, inference_ms=ms)
        if not detections:
            return snap

        bottom_pool: list[DetectedCard] = []
        raw_hand: list[DetectedCard] = []
        play_pool: list[DetectedCard] = []

        for d in detections:
            if 0.02 <= d.cy <= 0.215 and 0.23 <= d.cx <= 0.83:
                bottom_pool.append(d)
            elif d.cy >= 0.57 and d.cx <= 0.965:
                raw_hand.append(d)
            elif 0.215 < d.cy < 0.57 and 0.04 <= d.cx <= 0.95:
                play_pool.append(d)

        snap.bottom_cards = self._select_bottom_triplet(bottom_pool)
        slots, rail_y1, should_update_rail = self._build_hand_slots_and_rail_state(
            raw_hand, self._tracked_unselected_y1
        )
        snap.hand_slots = slots
        snap.unselected_rail_y1 = rail_y1
        if should_update_rail and rail_y1 is not None:
            self._tracked_unselected_y1 = rail_y1
        self._partition_played_zones(play_pool, snap)
        return snap

    def reset_rail_tracking(self) -> None:
        """Reset cached unselected baseline rail (e.g. when window geometry changes)."""
        self._tracked_unselected_y1 = None

    @classmethod
    def _build_hand_slots(cls, raw_hand: Sequence[DetectedCard]) -> list[HandCardSlot]:
        slots, _ = cls._build_hand_slots_with_rail(raw_hand, known_rail_y1=None)
        return slots

    @classmethod
    def _build_hand_slots_with_rail(
        cls,
        raw_hand: Sequence[DetectedCard],
        known_rail_y1: float | None = None,
    ) -> tuple[list[HandCardSlot], float | None]:
        slots, baseline_y1, _ = cls._build_hand_slots_and_rail_state(raw_hand, known_rail_y1=known_rail_y1)
        return slots, baseline_y1

    @staticmethod
    def _build_hand_slots_and_rail_state(
        raw_hand: Sequence[DetectedCard],
        known_rail_y1: float | None = None,
    ) -> tuple[list[HandCardSlot], float | None, bool]:
        if not raw_hand:
            return [], known_rail_y1, False
        ordered = sorted(raw_hand, key=lambda c: c.bbox[0])
        rank_buckets: dict[str, list[DetectedCard]] = {}
        for c in ordered:
            rank_buckets.setdefault(c.card, []).append(c)
        filtered: list[DetectedCard] = []
        for rank, items in rank_buckets.items():
            limit = 1 if rank in ("X", "D") else 4
            if len(items) > limit:
                items = sorted(items, key=lambda x: -x.confidence)[:limit]
            filtered.extend(items)
        filtered.sort(key=lambda c: c.bbox[0])

        # Anchor baseline rail & median glyph height on standard non-joker cards (3..2) when available,
        # because vertical 'JOKER' glyphs (X/D) are taller and slightly offset vertically.
        non_jokers = [c for c in filtered if c.card not in ("X", "D")]
        ref_cards = non_jokers if non_jokers else filtered
        ref_y1_vals = [c.bbox[1] for c in ref_cards]
        max_y1 = max(ref_y1_vals)
        min_y1 = min(ref_y1_vals)
        med_h = median(c.height for c in ref_cards)
        pop_threshold = max(0.011, min(0.018, 0.18 * med_h))

        lower_cluster = [y for y in ref_y1_vals if (max_y1 - y) <= 0.0085]
        candidate_rail = float(median(lower_cluster))
        has_two_tiers = (max_y1 - min_y1) >= pop_threshold

        # Works for ANY hand size (1..20): if all non-joker reference cards popped up simultaneously
        # (e.g. smart-select popped an entire 8-card straight or all non-jokers next to DX),
        # keep `known_rail_y1` and do NOT overwrite `_tracked_unselected_y1` with the popped row!
        if (
            not has_two_tiers
            and known_rail_y1 is not None
            and (known_rail_y1 - candidate_rail) >= pop_threshold
            and abs(known_rail_y1 - candidate_rail) < 0.055
        ):
            baseline_y1 = known_rail_y1
            should_update_rail = False
        else:
            baseline_y1 = candidate_rail
            should_update_rail = bool(non_jokers) and (
                has_two_tiers or len(non_jokers) >= 4 or known_rail_y1 is None
            )

        slots: list[HandCardSlot] = []
        n = len(filtered)
        for i, c in enumerate(filtered):
            # Tall vertical JOKER boxes (X/D) start ~0.006 lower on the card face than standard rank digits
            joker_offset = 0.006 if (c.card in ("X", "D") and non_jokers and c.height > 1.25 * med_h) else 0.0
            is_popped = ((baseline_y1 + joker_offset) - c.bbox[1]) >= pop_threshold
            if i + 1 < n:
                next_c = filtered[i + 1]
                # Subtract next card's left white border margin (~22% of glyph width, >=0.0055) + clearance
                # so horizontal jitter never crosses onto the overlapping right neighbor card!
                next_border_margin = max(0.0055, 0.22 * next_c.width) + 0.0015
                exposed_right = min(c.bbox[2], max(c.bbox[0] + 0.0065, next_c.bbox[0] - next_border_margin))
                strip_w = max(0.002, exposed_right - c.bbox[0])
                click_x = c.bbox[0] + 0.42 * strip_w
                sx1 = c.bbox[0] + 0.15 * strip_w
                sx2 = exposed_right - 0.18 * strip_w
            else:
                click_x = c.cx
                sx1 = c.bbox[0] + 0.22 * c.width
                sx2 = c.bbox[2] - 0.22 * c.width
            click_y = min(0.885, c.bbox[1] + max(0.040, 0.90 * c.height))
            sy1 = max(c.bbox[1] + 0.012, click_y - 0.024)
            sy2 = min(0.895, click_y + 0.032)
            slots.append(
                HandCardSlot(
                    card=c.card,
                    bbox=c.bbox,
                    is_selected=is_popped,
                    click_xy=(click_x, click_y),
                    safe_box=(min(sx1, sx2), min(sy1, sy2), max(sx1, sx2), max(sy1, sy2)),
                )
            )
        return slots, baseline_y1, should_update_rail

    @staticmethod
    def _partition_played_zones(play_pool: Sequence[DetectedCard], snap: TableCardSnapshot) -> None:
        if not play_pool:
            return
        ordered = sorted(play_pool, key=lambda c: (round(c.cy, 2), c.cx))
        clusters: list[list[DetectedCard]] = []
        for card in ordered:
            placed = False
            for cl in clusters:
                med_y = median(x.cy for x in cl)
                max_x2 = max(x.bbox[2] for x in cl)
                min_x1 = min(x.bbox[0] for x in cl)
                med_w = median(x.width for x in cl)
                med_h = median(x.height for x in cl)
                same_band = abs(card.cy - med_y) <= max(0.06, 1.5 * med_h)
                horiz_gap = max(0.0, max(min_x1 - card.bbox[2], card.bbox[0] - max_x2))
                if same_band and horiz_gap <= max(0.048, 2.5 * med_w):
                    cl.append(card)
                    placed = True
                    break
            if not placed:
                clusters.append([card])

        for cl in clusters:
            cx = sum(c.cx for c in cl) / len(cl)
            cy = sum(c.cy for c in cl) / len(cl)
            if cy >= 0.425 and 0.27 <= cx <= 0.73:
                snap.self_played.extend(cl)
            elif cx < 0.485:
                snap.left_played.extend(cl)
            else:
                snap.right_played.extend(cl)

        for zone in (snap.left_played, snap.self_played, snap.right_played):
            zone.sort(key=lambda c: (-CARD_RANK_INDEX[c.card], c.cx))
