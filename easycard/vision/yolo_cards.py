"""Platform-independent YOLOv11 card detector (pure ONNX Runtime) & 5-zone HLDDZ layout analyzer."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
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
    """A card in the player's own bottom hand row with pop-up state and safe click coordinates."""

    card: str
    bbox: tuple[float, float, float, float]
    is_selected: bool                            # True when card is popped upward in HLDDZ UI
    click_xy: tuple[float, float]                # Safe normalized (x, y) on exposed left strip / center


@dataclass
class TableCardSnapshot:
    """Structured 5-zone card perception result for one frame."""

    all_detections: list[DetectedCard] = field(default_factory=list)
    hand_slots: list[HandCardSlot] = field(default_factory=list)
    bottom_cards: list[DetectedCard] = field(default_factory=list)
    left_played: list[DetectedCard] = field(default_factory=list)
    self_played: list[DetectedCard] = field(default_factory=list)
    right_played: list[DetectedCard] = field(default_factory=list)
    inference_ms: float = 0.0

    @property
    def hand_str(self) -> str:
        """Player's hand cards sorted high-to-low (matching HLDDZ visual hand order)."""
        return sort_cards_high_to_low(s.card for s in self.hand_slots)

    @property
    def hand_visual_str(self) -> str:
        """Player's hand cards in exact left-to-right visual order."""
        return "".join(s.card for s in self.hand_slots)

    @property
    def selected_hand_str(self) -> str:
        """Currently popped-up (selected) cards in the player's hand."""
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
    """Standard greedy NMS returning kept indices."""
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
    """Platform-independent ONNX Runtime detector for HLDDZ playing cards."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_YOLO_ONNX,
        conf_threshold: float = 0.56,
        iou_threshold: float = 0.45,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {self.onnx_path}")
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers or ["CPUExecutionProvider"])

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape  # e.g. [1, 3, 480, 768]
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 480
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 768

        meta = self.session.get_modelmeta().custom_metadata_map or {}
        if "names" in meta:
            parsed = ast.literal_eval(meta["names"])
            self.class_names: dict[int, str] = {int(k): str(v) for k, v in parsed.items()}
        else:
            # Fallback standard 15-class order
            default_names = [
                "two", "three", "four", "five", "six", "seven", "eight",
                "nine", "ten", "J", "Q", "K", "A", "joker", "JOKER",
            ]
            self.class_names = {i: n for i, n in enumerate(default_names)}

    def detect_cards(self, bgr_image: np.ndarray) -> tuple[list[DetectedCard], float]:
        """Run letterboxed ONNX inference on a BGR image and return normalized `DetectedCard`s."""
        import time

        t0 = time.perf_counter()
        orig_h, orig_w = bgr_image.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            return [], 0.0

        # Letterbox resize preserving aspect ratio
        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        pad_w = (self.input_w - new_w) / 2.0
        pad_h = (self.input_h - new_h) / 2.0

        resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top = int(round(pad_h - 0.1))
        bottom = int(round(pad_h + 0.1))
        left = int(round(pad_w - 0.1))
        right = int(round(pad_w + 0.1))
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = (rgb.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0

        outputs = self.session.run(None, {self.input_name: blob})
        pred = outputs[0]  # YOLOv8/v11 shape: (1, 4 + num_classes, num_anchors)
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> (num_anchors, 4 + num_classes)

        boxes_cxcywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        class_ids = np.argmax(cls_scores, axis=1)
        confidences = cls_scores[np.arange(len(cls_scores)), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return [], (time.perf_counter() - t0) * 1000.0

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert cx,cy,w,h on letterboxed canvas -> x1,y1,x2,y2 on original image
        x1 = (boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - left) / scale
        y1 = (boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - top) / scale
        x2 = (boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - left) / scale
        y2 = (boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - top) / scale

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        # Class-offset NMS so distinct overlapping cards in tight hands aren't suppressed across ranks
        offset = class_ids.astype(np.float32) * float(max(orig_w, orig_h) * 2)
        shifted_boxes = boxes_xyxy + offset[:, None]
        keep = _nms_boxes(shifted_boxes, confidences, self.iou_threshold)

        detected: list[DetectedCard] = []
        for idx in keep:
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
            detected.append(
                DetectedCard(
                    card=card_tok,
                    raw_label=raw_label,
                    confidence=float(confidences[idx]),
                    bbox=(nx1, ny1, nx2, ny2),
                )
            )

        # Deduplicate near-identical corner boxes of the exact same physical card
        detected = self._deduplicate_same_physical_card(detected)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detected, elapsed_ms

    @staticmethod
    def _deduplicate_same_physical_card(cards: Sequence[DetectedCard]) -> list[DetectedCard]:
        """In HLDDZ, only the top-left corner index of each card is labeled, unless a full card shows both corners.

        Filter duplicate detections of the same rank that sit almost vertically aligned on the same card face.
        """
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
                if dx < 0.42 * ref_w and dy < 0.55 * ref_h:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(c)
        return kept

    def analyze_table(self, bgr_image: np.ndarray) -> TableCardSnapshot:
        """Detect all cards and partition them into HLDDZ's 5 functional zones + pop-up states."""
        detections, ms = self.detect_cards(bgr_image)
        snap = TableCardSnapshot(all_detections=detections, inference_ms=ms)
        if not detections:
            return snap

        raw_hand: list[DetectedCard] = []
        play_pool: list[DetectedCard] = []

        for d in detections:
            # 1. Top center landlord 3 bottom cards
            if d.cy <= 0.21 and 0.28 <= d.cx <= 0.72:
                snap.bottom_cards.append(d)
            # 2. Player's own hand row at the bottom
            elif d.cy >= 0.57:
                raw_hand.append(d)
            # 3. Middle table played card zones
            elif 0.21 < d.cy < 0.57:
                play_pool.append(d)

        snap.bottom_cards.sort(key=lambda c: c.cx)
        snap.hand_slots = self._build_hand_slots(raw_hand)
        self._partition_played_zones(play_pool, snap)
        return snap

    @staticmethod
    def _build_hand_slots(raw_hand: Sequence[DetectedCard]) -> list[HandCardSlot]:
        if not raw_hand:
            return []
        ordered = sorted(raw_hand, key=lambda c: c.bbox[0])
        # Cap per-rank count at deck maximum (4 for 3..2, 1 for X/D) by keeping highest confidence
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

        # Determine unselected baseline y1: usually majority of cards are unselected (lower on screen = larger y1)
        y1_vals = sorted(c.bbox[1] for c in filtered)
        # Use 65th percentile y1 as baseline so even if up to half the hand is popped up, baseline stays anchored
        base_idx = min(len(y1_vals) - 1, int(len(y1_vals) * 0.65))
        baseline_y1 = y1_vals[base_idx]
        med_h = median(c.height for c in filtered)
        # In HLDDZ, a YOLO box covers the card rank symbol near top-left of each card (~4-7% screen height);
        # popping a card shifts it upward by ~2-3.5% of screen height (~0.35-0.6x symbol box height).
        pop_threshold = max(0.014, 0.32 * med_h)

        slots: list[HandCardSlot] = []
        n = len(filtered)
        for i, c in enumerate(filtered):
            is_popped = (baseline_y1 - c.bbox[1]) >= pop_threshold
            # Click safely inside the exposed left strip of the card (avoid hitting overlapping right neighbor)
            if i + 1 < n:
                next_x1 = filtered[i + 1].bbox[0]
                exposed_right = min(c.bbox[2], max(c.bbox[0] + 0.008, next_x1 - 0.003))
                click_x = 0.5 * (c.bbox[0] + exposed_right)
            else:
                click_x = c.cx
            # Click slightly below the rank glyph so we hit the solid card body cleanly
            click_y = min(0.94, c.bbox[1] + max(0.04, 1.2 * c.height))
            slots.append(
                HandCardSlot(
                    card=c.card,
                    bbox=c.bbox,
                    is_selected=is_popped,
                    click_xy=(click_x, click_y),
                )
            )
        return slots

    @staticmethod
    def _partition_played_zones(play_pool: Sequence[DetectedCard], snap: TableCardSnapshot) -> None:
        if not play_pool:
            return
        # Group horizontally contiguous played cards into clusters first so multi-card straights stay together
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
                if same_band and horiz_gap <= max(0.045, 2.4 * med_w):
                    cl.append(card)
                    placed = True
                    break
            if not placed:
                clusters.append([card])

        for cl in clusters:
            cx = sum(c.cx for c in cl) / len(cl)
            cy = sum(c.cy for c in cl) / len(cl)
            # Self played cards appear lower-center (typically cy >= 0.42 and centered around 0.50)
            if cy >= 0.425 and 0.28 <= cx <= 0.72:
                snap.self_played.extend(cl)
            elif cx < 0.48:
                snap.left_played.extend(cl)
            else:
                snap.right_played.extend(cl)

        for zone in (snap.left_played, snap.self_played, snap.right_played):
            zone.sort(key=lambda c: (-CARD_RANK_INDEX[c.card], c.cx))
