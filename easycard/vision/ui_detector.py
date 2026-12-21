"""Fast, resolution-adaptive HLDDZ UI & game-situation detector (PC + Mobile 腾讯应用宝/微信/iOS) + diagnostic visualizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Sequence

import cv2
import numpy as np

from easycard.platform.base import OcrSpan
from .yolo_cards import TableCardSnapshot

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PICS_DIR = REPO_ROOT / "thirdparty" / "DouZero_For_HLDDZ_FullAuto" / "pics"

REF_W = 1440.0
REF_H = 810.0

# Normalized (x1, y1, x2, y2) search ROIs for template matching
UI_SEARCH_ROIS: dict[str, tuple[float, float, float, float]] = {
    "continue": (0.45, 0.65, 0.96, 0.95),
    "quick_start": (0.55, 0.70, 0.98, 0.99),
    "start_game": (0.35, 0.48, 0.85, 0.88),
    "reward": (0.32, 0.58, 0.68, 0.88),
    "tuoguan": (0.32, 0.64, 0.68, 0.96),
    "sure": (0.34, 0.48, 0.68, 0.84),
    "tuijian": (0.42, 0.48, 0.74, 0.78),
    "good": (0.24, 0.64, 0.58, 0.90),
    "zhidao": (0.34, 0.56, 0.66, 0.86),
    "chacha": (0.66, 0.04, 0.96, 0.40),
    "win": (0.30, 0.12, 0.76, 0.44),
    "lose": (0.30, 0.12, 0.76, 0.44),
    "jiaodizhu_btn": (0.14, 0.47, 0.86, 0.76),
    "bujiao_btn": (0.14, 0.47, 0.86, 0.76),
    "qiangdizhu_btn": (0.14, 0.47, 0.86, 0.76),
    "buqiang_btn": (0.14, 0.47, 0.86, 0.76),
    "chaojijiabei_btn": (0.14, 0.47, 0.88, 0.76),
    "jiabei_btn": (0.14, 0.47, 0.86, 0.76),
    "bujiabei_btn": (0.14, 0.47, 0.86, 0.76),
    "mingpai_btn": (0.14, 0.47, 0.86, 0.76),
    "play_card": (0.18, 0.47, 0.86, 0.76),
    "pass_btn": (0.14, 0.47, 0.86, 0.76),
    "yaobuqi": (0.18, 0.47, 0.86, 0.76),
    "pass_left": (0.15, 0.26, 0.45, 0.48),
    "pass_right": (0.55, 0.26, 0.85, 0.48),
    "pass_self": (0.36, 0.44, 0.64, 0.68),
    "landlord_right": (0.78, 0.18, 0.97, 0.46),
    "landlord_self": (0.00, 0.70, 0.15, 0.96),
    "landlord_left": (0.02, 0.18, 0.21, 0.46),
}

TEMPLATE_FILENAME_MAP: dict[str, str] = {
    "pass_left": "buchu.png",
    "pass_right": "buchu.png",
    "pass_self": "buchu.png",
    "landlord_right": "landlord.png",
    "landlord_self": "landlord.png",
    "landlord_left": "landlord.png",
}

# Essential non-text icon templates still worth matching even when native OCR is present
ICON_ONLY_TEMPLATE_KEYS: tuple[str, ...] = (
    "landlord_self",
    "landlord_left",
    "landlord_right",
    "chacha",
    "win",
    "lose",
)

# Keywords that indicate ad traps, paid purchases, or external sharing (NEVER auto-click!)
TRAP_BUTTON_SUBSTRINGS: tuple[str, ...] = (
    "视频",
    "观看",
    "广告",
    "分享",
    "炫耀",
    "充值",
    "购买",
    "支付",
    "点券",
    "钻石",
    "商城",
    "特惠",
    "首充",
    "礼包",
)

EXIT_DIALOG_SUBSTRINGS: tuple[str, ...] = (
    "确定要退出",
    "确认退出",
    "退出对局",
    "退出游戏",
    "逃跑",
)

OCR_ACTION_RULES: tuple[tuple[str, tuple[str, ...], tuple[float, float, float, float]], ...] = (
    # Bidding & Score-bidding (strictly in lower action bar y >= 0.47 so opponent speech bubbles at y~0.35 never match)
    ("jiaodizhu_btn", ("叫地主",), (0.14, 0.47, 0.86, 0.74)),
    ("bujiao_btn", ("不叫",), (0.14, 0.47, 0.86, 0.74)),
    ("qiangdizhu_btn", ("抢地主",), (0.14, 0.47, 0.86, 0.74)),
    ("buqiang_btn", ("不抢",), (0.14, 0.47, 0.86, 0.74)),
    ("bid_1_btn", ("1分", "一分"), (0.14, 0.47, 0.86, 0.74)),
    ("bid_2_btn", ("2分", "二分"), (0.14, 0.47, 0.86, 0.74)),
    ("bid_3_btn", ("3分", "三分"), (0.14, 0.47, 0.86, 0.74)),
    # Doubling
    ("chaojijiabei_btn", ("超级加倍",), (0.12, 0.47, 0.90, 0.74)),
    ("bujiabei_btn", ("不加倍",), (0.12, 0.47, 0.86, 0.74)),
    ("jiabei_btn", ("加倍",), (0.12, 0.47, 0.86, 0.74)),
    # Pre-deal Mingpai
    ("mingpai_btn", ("明牌",), (0.28, 0.47, 0.72, 0.68)),
    # Playing bar
    ("yaobuqi", ("要不起",), (0.20, 0.47, 0.80, 0.74)),
    ("pass_btn", ("不出",), (0.15, 0.47, 0.46, 0.70)),
    ("hint_btn", ("提示",), (0.36, 0.47, 0.66, 0.70)),
    ("play_card", ("出牌",), (0.38, 0.47, 0.86, 0.70)),
    # Trusteeship
    ("tuoguan", ("取消托管",), (0.28, 0.58, 0.72, 0.96)),
    # Safe popup dismissals & rewards (filtered against TRAP_BUTTON_SUBSTRINGS)
    ("reject_ad_btn", ("残忍拒绝", "放弃领取", "不用了", "跳过", "关闭"), (0.18, 0.52, 0.82, 0.94)),
    ("reward", ("开心收下", "领取奖励", "免费领取", "点击屏幕继续", "点击任意处"), (0.22, 0.52, 0.78, 0.95)),
    ("zhidao", ("我知道了", "知道了"), (0.26, 0.50, 0.74, 0.92)),
    ("sure", ("确定", "确认"), (0.26, 0.48, 0.74, 0.90)),
    # Round continuation & lobby entry
    ("quick_start", ("再来一局", "快速开始"), (0.25, 0.55, 0.98, 0.98)),
    ("continue", ("继续游戏", "继续对局", "继续", "换对手"), (0.25, 0.55, 0.98, 0.98)),
    ("start_game", ("开始游戏", "经典玩法"), (0.25, 0.25, 0.96, 0.95)),
)


@dataclass(frozen=True)
class UiMatch:
    name: str
    confidence: float
    bbox: tuple[float, float, float, float]      # Normalized (x1, y1, x2, y2)
    source: str = "template"                     # "template" | "ocr" | "hsv"

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3])


@dataclass
class TableUiSnapshot:
    matches: dict[str, UiMatch] = field(default_factory=dict)
    play_card_enabled: bool = True               # False when "出牌" button is dimmed/gray (invalid selection)
    has_exit_dialog: bool = False                # True when user opened "确认退出 / 继续对局" dialog
    is_matching: bool = False                    # True when "匹配中 / 等待玩家" is shown
    left_cards_left: int | None = None           # Opponent remaining card count badge (1..20)
    right_cards_left: int | None = None          # Opponent remaining card count badge (1..20)
    left_speech: str = ""                        # e.g. "不出", "不叫", "叫地主", "抢地主", "加倍"
    right_speech: str = ""

    def has(self, name: str) -> bool:
        return name in self.matches

    def get(self, name: str) -> UiMatch | None:
        return self.matches.get(name)

    @property
    def detected_landlord_seat(self) -> str | None:
        """Return 'self', 'right' (landlord on right -> we are landlord_up), or 'left' (we are landlord_down)."""
        candidates = [
            (self.matches[k].confidence, seat)
            for k, seat in (
                ("landlord_self", "self"),
                ("landlord_right", "right"),
                ("landlord_left", "left"),
            )
            if k in self.matches
        ]
        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]
        if self.right_cards_left == 20:
            return "right"
        if self.left_cards_left == 20:
            return "left"
        return None

    def classify_phase(self, hand_count: int = 0) -> str:
        """Classify the exact current game situation directly from screen truth."""
        if self.has_exit_dialog:
            return "human_exit_dialog"
        if self.has("tuoguan"):
            return "tuoguan"
        if (
            self.has("jiaodizhu_btn")
            or self.has("qiangdizhu_btn")
            or self.has("bid_1_btn")
            or self.has("bid_2_btn")
            or self.has("bid_3_btn")
        ):
            return "bidding"
        if self.has("jiabei_btn") or self.has("bujiabei_btn") or self.has("chaojijiabei_btn"):
            return "doubling"
        if self.has("yaobuqi") and not self.has("play_card"):
            return "my_turn_yaobuqi"
        if self.has("play_card") and self.has("pass_btn"):
            return "my_turn_follow"
        if self.has("play_card"):
            return "my_turn_free"
        if self.has("pass_btn") and hand_count > 0:
            return "my_turn_yaobuqi"
        if self.is_matching:
            return "matching"
        if hand_count == 0 or self.has("win") or self.has("lose"):
            for k in ("reject_ad_btn", "reward", "zhidao", "sure", "quick_start", "continue", "start_game", "chacha"):
                if self.has(k):
                    return "lobby_or_settlement"
        if hand_count > 0:
            return "in_game_waiting"
        return "idle"


class HlddzUiDetector:
    """Fast downscaled template matcher + Apple Vision OCR situation parser + HSV color-pill analyzer."""

    def __init__(
        self,
        pics_dir: str | Path = DEFAULT_PICS_DIR,
        default_threshold: float = 0.76,
        scales: Sequence[float] = (0.90, 1.0, 1.10),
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

    def _prepare_work_image(self, bgr_image: np.ndarray) -> np.ndarray:
        """Downscale high-DPI frames once to ~810p reference height so template matching runs in <5ms."""
        h, w = bgr_image.shape[:2]
        if h <= 920:
            return bgr_image
        scale = REF_H / float(h)
        nw = max(100, int(round(w * scale)))
        nh = int(REF_H)
        return cv2.resize(bgr_image, (nw, nh), interpolation=cv2.INTER_AREA)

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

        work = self._prepare_work_image(bgr_image)
        h, w = work.shape[:2]
        if h < 100 or w < 100:
            return None

        x1 = int(round(roi[0] * w))
        y1 = int(round(roi[1] * h))
        x2 = int(round(roi[2] * w))
        y2 = int(round(roi[3] * h))
        crop = work[y1:y2, x1:x2]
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
            resized_tmpl = (
                tmpl
                if (rw == tw and rh == th)
                else cv2.resize(tmpl, (rw, rh), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
            )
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

    @staticmethod
    def _is_trap_text(txt: str) -> bool:
        return any(bad in txt for bad in TRAP_BUTTON_SUBSTRINGS)

    @staticmethod
    def _check_pill_enabled_hsv(bgr_image: np.ndarray, bbox: tuple[float, float, float, float]) -> bool:
        """Check if a detected '出牌' pill button is bright active yellow/orange vs grayed-out disabled."""
        h, w = bgr_image.shape[:2]
        cx = 0.5 * (bbox[0] + bbox[2])
        cy = 0.5 * (bbox[1] + bbox[3])
        bw = max(0.03, bbox[2] - bbox[0])
        bh = max(0.03, bbox[3] - bbox[1])
        # Sample outer button rim/body around text center
        x1 = max(0, int((cx - 0.65 * bw) * w))
        x2 = min(w, int((cx + 0.65 * bw) * w))
        y1 = max(0, int((cy - 0.65 * bh) * h))
        y2 = min(h, int((cy + 0.65 * bh) * h))
        patch = bgr_image[y1:y2, x1:x2]
        if patch.size == 0:
            return True
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        colorful_ratio = float(np.mean((sat >= 70) & (val >= 135)))
        return colorful_ratio >= 0.16

    @staticmethod
    def _detect_hsv_action_pills_fallback(bgr_image: np.ndarray, snap: TableUiSnapshot) -> None:
        """Fallback HSV pill button detector when running without native OS OCR (e.g. Android ADB / Linux)."""
        h, w = bgr_image.shape[:2]
        y1, y2 = int(0.50 * h), int(0.63 * h)
        x1, x2 = int(0.20 * w), int(0.80 * w)
        strip = bgr_image[y1:y2, x1:x2]
        if strip.size == 0:
            return
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        # Mobile HLDDZ blue pill ("不出"): H in [90, 120], S >= 95, V >= 165
        blue_mask = cv2.inRange(hsv, np.array([90, 95, 165]), np.array([122, 255, 255]))
        # Mobile HLDDZ yellow/orange pill ("提示" / "出牌"): H in [10, 36], S >= 105, V >= 165
        yellow_mask = cv2.inRange(hsv, np.array([10, 105, 165]), np.array([36, 255, 255]))

        min_area = 0.0035 * w * h

        def _extract_pills(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pills: list[tuple[float, float, float, float]] = []
            for c in cnts:
                bx, by, bw, bh = cv2.boundingRect(c)
                area = bw * bh
                aspect = bw / max(1.0, float(bh))
                if area >= min_area and 1.4 <= aspect <= 4.5:
                    nx1 = (x1 + bx) / w
                    ny1 = (y1 + by) / h
                    nx2 = (x1 + bx + bw) / w
                    ny2 = (y1 + by + bh) / h
                    pills.append((nx1, ny1, nx2, ny2))
            pills.sort(key=lambda b: b[0])
            return pills

        blue_pills = _extract_pills(blue_mask)
        yellow_pills = _extract_pills(yellow_mask)

        # Standard 3-button follow bar: [Blue 不出 (~0.30)] [Clock] [Orange 提示 (~0.53)] [Yellow/Gray 出牌 (~0.675)]
        if len(blue_pills) == 1 and 0.22 <= 0.5 * (blue_pills[0][0] + blue_pills[0][2]) <= 0.37:
            if len(yellow_pills) >= 1 and 0.46 <= 0.5 * (yellow_pills[0][0] + yellow_pills[0][2]) <= 0.60:
                if "pass_btn" not in snap.matches:
                    snap.matches["pass_btn"] = UiMatch("pass_btn", 0.78, blue_pills[0], source="hsv")
                if "hint_btn" not in snap.matches:
                    snap.matches["hint_btn"] = UiMatch("hint_btn", 0.78, yellow_pills[0], source="hsv")
                if "play_card" not in snap.matches:
                    if len(yellow_pills) >= 2 and yellow_pills[-1][0] > 0.59:
                        snap.matches["play_card"] = UiMatch("play_card", 0.80, yellow_pills[-1], source="hsv")
                        snap.play_card_enabled = True
                    else:
                        # Rightmost "出牌" pill exists at ~0.615..0.735 but is currently dimmed gray
                        snap.matches["play_card"] = UiMatch("play_card", 0.72, (0.615, 0.52, 0.735, 0.61), source="hsv")
                        snap.play_card_enabled = False

    def detect_ui(
        self,
        bgr_image: np.ndarray,
        ocr_spans: Sequence[OcrSpan] = (),
        keys: Sequence[str] | None = None,
    ) -> TableUiSnapshot:
        snap = TableUiSnapshot()
        work_img = self._prepare_work_image(bgr_image)

        if keys is not None:
            target_keys = list(keys)
        elif ocr_spans:
            # When native OS OCR is active, only run fast icon template checks (landlord hats, close X, win/lose)
            target_keys = list(ICON_ONLY_TEMPLATE_KEYS)
        else:
            target_keys = list(UI_SEARCH_ROIS.keys())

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
            m = self.match_one(work_img, k, threshold=per_key_thresh.get(k))
            if m is not None:
                snap.matches[k] = m

        if ocr_spans:
            self._parse_ocr_spans(bgr_image, ocr_spans, snap)
        elif keys is None:
            self._detect_hsv_action_pills_fallback(bgr_image, snap)

        if "play_card" in snap.matches and snap.matches["play_card"].source != "hsv":
            snap.play_card_enabled = self._check_pill_enabled_hsv(bgr_image, snap.matches["play_card"].bbox)

        return snap

    def _parse_ocr_spans(
        self,
        bgr_image: np.ndarray,
        ocr_spans: Sequence[OcrSpan],
        snap: TableUiSnapshot,
    ) -> None:
        # First pass: detect global dialogs, win/lose banners, matchmaking, and opponent counters
        for span in ocr_spans:
            raw_txt = span.text.strip()
            txt = raw_txt.replace(" ", "")
            if not txt:
                continue
            cx = 0.5 * (span.bbox[0] + span.bbox[2])
            cy = 0.5 * (span.bbox[1] + span.bbox[3])

            if any(k in txt for k in EXIT_DIALOG_SUBSTRINGS):
                snap.has_exit_dialog = True

            if any(k in txt for k in ("匹配中", "正在匹配", "等待其他玩家", "寻找对手")):
                snap.is_matching = True

            if 0.08 <= cy <= 0.45 and 0.25 <= cx <= 0.75:
                if ("胜利" in txt or "春天" in txt or "反春" in txt) and "win" not in snap.matches:
                    snap.matches["win"] = UiMatch("win", span.confidence, span.bbox, source="ocr")
                elif "失败" in txt and "lose" not in snap.matches:
                    snap.matches["lose"] = UiMatch("lose", span.confidence, span.bbox, source="ocr")

            # Opponent remaining card count badges: Left ~(0.24..0.33, 0.41..0.52), Right ~(0.65..0.74, 0.41..0.52)
            if 0.39 <= cy <= 0.53:
                m_num = re.fullmatch(r"(\d{1,2})张?", txt)
                if m_num:
                    val = int(m_num.group(1))
                    if 1 <= val <= 20:
                        if 0.22 <= cx <= 0.35:
                            snap.left_cards_left = val
                        elif 0.64 <= cx <= 0.76:
                            snap.right_cards_left = val

            # Opponent speech bubbles ("不出", "要不起", "不叫", "不抢", "叫地主", "抢地主", "加倍") at y ~ 0.26..0.46
            if 0.26 <= cy <= 0.465:
                for kw in ("不出", "要不起", "超级加倍", "不加倍", "加倍", "抢地主", "不抢", "叫地主", "不叫"):
                    if kw in txt:
                        if 0.15 <= cx <= 0.45:
                            snap.left_speech = kw
                            if kw in ("不出", "要不起") and "pass_left" not in snap.matches:
                                snap.matches["pass_left"] = UiMatch("pass_left", span.confidence, span.bbox, source="ocr")
                        elif 0.55 <= cx <= 0.85:
                            snap.right_speech = kw
                            if kw in ("不出", "要不起") and "pass_right" not in snap.matches:
                                snap.matches["pass_right"] = UiMatch("pass_right", span.confidence, span.bbox, source="ocr")
                        break

            # Bottom-left avatar "地主" label check
            if "地主" in txt and "叫" not in txt and "抢" not in txt:
                if cx <= 0.16 and cy >= 0.70 and "landlord_self" not in snap.matches:
                    snap.matches["landlord_self"] = UiMatch("landlord_self", span.confidence, span.bbox, source="ocr")
                elif cx <= 0.22 and 0.18 <= cy <= 0.46 and "landlord_left" not in snap.matches:
                    snap.matches["landlord_left"] = UiMatch("landlord_left", span.confidence, span.bbox, source="ocr")
                elif cx >= 0.78 and 0.18 <= cy <= 0.46 and "landlord_right" not in snap.matches:
                    snap.matches["landlord_right"] = UiMatch("landlord_right", span.confidence, span.bbox, source="ocr")

        # Second pass: match clickable buttons while strictly blocking ad/payment/exit traps
        for span in ocr_spans:
            txt = span.text.strip().replace(" ", "")
            if not txt or self._is_trap_text(txt):
                continue
            if "退出" in txt:
                continue
            cx = 0.5 * (span.bbox[0] + span.bbox[2])
            cy = 0.5 * (span.bbox[1] + span.bbox[3])

            for key, keywords, roi in OCR_ACTION_RULES:
                if key in snap.matches:
                    continue
                if not (roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]):
                    continue
                if key == "jiabei_btn" and ("不加倍" in txt or "超级加倍" in txt):
                    continue
                if key == "play_card" and ("不出" in txt or "自动出牌" in txt):
                    continue
                if key == "sure" and ("确定要" in txt or "?" in txt or "？" in txt):
                    continue
                if key == "mingpai_btn" and len(txt) > 5:
                    continue
                if any(kw in txt for kw in keywords):
                    snap.matches[key] = UiMatch(
                        name=key,
                        confidence=span.confidence,
                        bbox=span.bbox,
                        source="ocr",
                    )

        # CRITICAL SAFETY: If user opened the exit confirmation dialog ("确定要退出吗？ [确认退出] [继续对局]"),
        # NEVER treat "继续对局" or "确定" as an auto-clickable continue button!
        if snap.has_exit_dialog:
            for suppressed in ("continue", "quick_start", "start_game", "sure", "reward"):
                snap.matches.pop(suppressed, None)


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
        cv2.putText(canvas, label, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)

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
        cv2.putText(canvas, banner_text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

    return canvas
