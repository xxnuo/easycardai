"""Resolution-adaptive HLDDZ UI button/icon detector + diagnostic frame visualizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from easycard.platform.base import OcrSpan
from .yolo_cards import TableCardSnapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PICS_DIR = REPO_ROOT / "thirdparty" / "DouZero_For_HLDDZ_FullAuto" / "pics"

# Reference resolution at which DouZero_For_HLDDZ_FullAuto's templates in pics/ were cropped
REF_W = 1440.0
REF_H = 810.0

# Normalized (x1, y1, x2, y2) search ROIs for each UI element (derived from 1440x810 reference with safety margin)
UI_SEARCH_ROIS: dict[str, tuple[float, float, float, float]] = {
    # Lobby & end-of-round popups
    "continue": (0.68, 0.68, 0.96, 0.92),
    "quick_start": (0.68, 0.74, 0.98, 0.99),
    "start_game": (0.42, 0.50, 0.75, 0.78),
    "reward": (0.35, 0.62, 0.65, 0.86),
    "tuoguan": (0.35, 0.68, 0.65, 0.95),
    "sure": (0.38, 0.50, 0.68, 0.78),
    "tuijian": (0.44, 0.50, 0.72, 0.75),
    "good": (0.25, 0.66, 0.55, 0.88),
    "zhidao": (0.36, 0.60, 0.64, 0.84),
    "chacha": (0.68, 0.04, 0.96, 0.38),
    "win": (0.42, 0.16, 0.76, 0.42),
    "lose": (0.42, 0.16, 0.76, 0.42),
    # Action bar buttons (bidding, doubling, playing)
    "jiaodizhu_btn": (0.14, 0.50, 0.86, 0.76),
    "bujiao_btn": (0.14, 0.50, 0.86, 0.76),
    "qiangdizhu_btn": (0.14, 0.50, 0.86, 0.76),
    "buqiang_btn": (0.14, 0.50, 0.86, 0.76),
    "chaojijiabei_btn": (0.14, 0.50, 0.88, 0.76),
    "jiabei_btn": (0.14, 0.50, 0.86, 0.76),
    "bujiabei_btn": (0.14, 0.50, 0.86, 0.76),
    "mingpai_btn": (0.14, 0.50, 0.86, 0.76),
    "play_card": (0.18, 0.50, 0.86, 0.76),
    "pass_btn": (0.14, 0.50, 0.86, 0.76),
    "yaobuqi": (0.18, 0.50, 0.86, 0.76),
    # Three players' "不出" (Pass) speech/text indicators (includes mobile HLDDZ upper-middle speech text)
    "pass_left": (0.16, 0.28, 0.44, 0.50),
    "pass_right": (0.56, 0.28, 0.84, 0.50),
    "pass_self": (0.38, 0.46, 0.62, 0.68),
    # Landlord hat icon near each player's avatar
    "landlord_right": (0.80, 0.22, 0.96, 0.44),
    "landlord_self": (0.00, 0.72, 0.14, 0.96),
    "landlord_left": (0.04, 0.22, 0.20, 0.44),
}

TEMPLATE_FILENAME_MAP: dict[str, str] = {
    "pass_left": "buchu.png",
    "pass_right": "buchu.png",
    "pass_self": "buchu.png",
    "landlord_right": "landlord.png",
    "landlord_self": "landlord.png",
    "landlord_left": "landlord.png",
}

OCR_BUTTON_KEYWORDS: dict[str, tuple[str, tuple[float, float, float, float]]] = {
    "jiaodizhu_btn": ("叫地主", (0.14, 0.48, 0.86, 0.78)),
    "bujiao_btn": ("不叫", (0.14, 0.48, 0.86, 0.78)),
    "qiangdizhu_btn": ("抢地主", (0.14, 0.48, 0.86, 0.78)),
    "buqiang_btn": ("不抢", (0.14, 0.48, 0.86, 0.78)),
    "chaojijiabei_btn": ("超级加倍", (0.14, 0.48, 0.88, 0.78)),
    "jiabei_btn": ("加倍", (0.14, 0.48, 0.86, 0.78)),
    "bujiabei_btn": ("不加倍", (0.14, 0.48, 0.86, 0.78)),
    "play_card": ("出牌", (0.50, 0.48, 0.86, 0.68)),
    "pass_btn": ("不出", (0.18, 0.50, 0.42, 0.66)),
    "yaobuqi": ("要不起", (0.18, 0.48, 0.86, 0.78)),
    "continue": ("继续", (0.30, 0.55, 0.98, 0.98)),
    "quick_start": ("再来一局", (0.30, 0.55, 0.98, 0.98)),
    "start_game": ("开始", (0.30, 0.45, 0.95, 0.95)),
    "tuoguan": ("取消托管", (0.30, 0.62, 0.70, 0.96)),
}


@dataclass(frozen=True)
class UiMatch:
    name: str
    confidence: float
    bbox: tuple[float, float, float, float]      # Normalized (x1, y1, x2, y2)
    source: str = "template"                     # "template" | "ocr"

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3])


@dataclass
class TableUiSnapshot:
    matches: dict[str, UiMatch] = field(default_factory=dict)

    def has(self, name: str) -> bool:
        return name in self.matches

    def get(self, name: str) -> UiMatch | None:
        return self.matches.get(name)

    @property
    def detected_landlord_seat(self) -> str | None:
        """Return 'self', 'right' (landlord_down -> we are landlord_up), or 'left' if hat icon found."""
        candidates = [
            (self.matches[k].confidence, seat)
            for k, seat in (
                ("landlord_self", "self"),
                ("landlord_right", "right"),
                ("landlord_left", "left"),
            )
            if k in self.matches
        ]
        if not candidates:
            return None
        candidates.sort(reverse=True)
        return candidates[0][1]


class HlddzUiDetector:
    """Multi-scale OpenCV template matcher + optional OCR fusion for HLDDZ UI elements."""

    def __init__(
        self,
        pics_dir: str | Path = DEFAULT_PICS_DIR,
        default_threshold: float = 0.76,
        scales: Sequence[float] = (0.86, 0.94, 1.0, 1.06, 1.14),
    ) -> None:
        self.pics_dir = Path(pics_dir)
        self.default_threshold = default_threshold
        self.scales = tuple(scales)
        self.templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self) -> None:
        for key in UI_SEARCH_ROIS:
            fname = TEMPLATE_FILENAME_MAP.get(key, f"{key}.png")
            fpath = self.pics_dir / fname
            if fpath.is_file():
                img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
                if img is not None:
                    self.templates[key] = img

    def match_one(
        self,
        bgr_image: np.ndarray,
        key: str,
        threshold: float | None = None,
    ) -> UiMatch | None:
        tmpl = self.templates.get(key)
        roi = UI_SEARCH_ROIS.get(key)
        if tmpl is None or roi is None:
            return None

        h, w = bgr_image.shape[:2]
        if h < 100 or w < 100:
            return None

        x1 = int(round(roi[0] * w))
        y1 = int(round(roi[1] * h))
        x2 = int(round(roi[2] * w))
        y2 = int(round(roi[3] * h))
        crop = bgr_image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        base_scale = min(w / REF_W, h / REF_H)
        th, tw = tmpl.shape[:2]
        best_score = -1.0
        best_box: tuple[int, int, int, int] | None = None

        for mult in self.scales:
            s = base_scale * mult
            rw = max(8, int(round(tw * s)))
            rh = max(8, int(round(th * s)))
            if rw >= crop.shape[1] or rh >= crop.shape[0]:
                continue
            resized_tmpl = cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
            res = cv2.matchTemplate(crop, resized_tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_score:
                best_score = float(max_val)
                best_box = (x1 + max_loc[0], y1 + max_loc[1], x1 + max_loc[0] + rw, y1 + max_loc[1] + rh)

        thresh = self.default_threshold if threshold is None else threshold
        if best_box is not None and best_score >= thresh:
            return UiMatch(
                name=key,
                confidence=best_score,
                bbox=(best_box[0] / w, best_box[1] / h, best_box[2] / w, best_box[3] / h),
                source="template",
            )
        return None

    def detect_ui(
        self,
        bgr_image: np.ndarray,
        ocr_spans: Sequence[OcrSpan] = (),
        keys: Sequence[str] | None = None,
    ) -> TableUiSnapshot:
        snap = TableUiSnapshot()
        target_keys = list(UI_SEARCH_ROIS.keys()) if keys is None else list(keys)

        per_key_thresh = {
            "play_card": 0.72,
            "pass_btn": 0.72,
            "yaobuqi": 0.72,
            "chacha": 0.78,
            "landlord_self": 0.73,
            "landlord_left": 0.73,
            "landlord_right": 0.73,
        }

        for k in target_keys:
            m = self.match_one(bgr_image, k, threshold=per_key_thresh.get(k))
            if m is not None:
                snap.matches[k] = m

        # Supplement with native OS OCR spans if provided (resolution & skin invariant)
        if ocr_spans:
            for span in ocr_spans:
                txt = span.text.strip().replace(" ", "")
                if not txt:
                    continue
                cx = 0.5 * (span.bbox[0] + span.bbox[2])
                cy = 0.5 * (span.bbox[1] + span.bbox[3])
                # Disambiguate "不加倍" vs "超级加倍" vs "加倍", "不出" vs "出牌"
                for key, (kw, roi) in OCR_BUTTON_KEYWORDS.items():
                    if key in snap.matches:
                        continue
                    if not (roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]):
                        continue
                    if key == "jiabei_btn" and ("不加倍" in txt or "超级加倍" in txt):
                        continue
                    if key == "play_card" and "不出" in txt:
                        continue
                    if kw in txt:
                        snap.matches[key] = UiMatch(
                            name=key,
                            confidence=span.confidence,
                            bbox=span.bbox,
                            source="ocr",
                        )
                # Detect "不出" in left / right / self pass regions
                if "不出" in txt:
                    for pkey in ("pass_left", "pass_right", "pass_self"):
                        proi = UI_SEARCH_ROIS[pkey]
                        if pkey not in snap.matches and proi[0] <= cx <= proi[2] and proi[1] <= cy <= proi[3]:
                            snap.matches[pkey] = UiMatch(name=pkey, confidence=span.confidence, bbox=span.bbox, source="ocr")

        return snap


def render_diagnostic_image(
    bgr_image: np.ndarray,
    cards_snap: TableCardSnapshot,
    ui_snap: TableUiSnapshot,
    banner_text: str = "",
) -> np.ndarray:
    """Draw detected YOLO card zones, hand pop-up status, click points, and UI buttons for visual verification."""
    canvas = bgr_image.copy()
    h, w = canvas.shape[:2]

    def _draw_box(bbox: tuple[float, float, float, float], color: tuple[int, int, int], label: str) -> None:
        x1, y1 = int(bbox[0] * w), int(bbox[1] * h)
        x2, y2 = int(bbox[2] * w), int(bbox[3] * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    for c in cards_snap.bottom_cards:
        _draw_box(c.bbox, (0, 215, 255), f"B:{c.card}")
    for c in cards_snap.left_played:
        _draw_box(c.bbox, (255, 180, 0), f"L:{c.card}")
    for c in cards_snap.right_played:
        _draw_box(c.bbox, (255, 100, 180), f"R:{c.card}")
    for c in cards_snap.self_played:
        _draw_box(c.bbox, (180, 255, 100), f"S:{c.card}")

    for slot in cards_snap.hand_slots:
        color = (0, 255, 0) if not slot.is_selected else (0, 128, 255)
        tag = f"{slot.card}{'^' if slot.is_selected else ''}"
        _draw_box(slot.bbox, color, tag)
        px, py = int(slot.click_xy[0] * w), int(slot.click_xy[1] * h)
        cv2.circle(canvas, (px, py), 4, (0, 0, 255), -1)

    for name, m in ui_snap.matches.items():
        _draw_box(m.bbox, (50, 50, 255), f"{name}({m.confidence:.2f})")

    if banner_text:
        cv2.rectangle(canvas, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(canvas, banner_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return canvas
