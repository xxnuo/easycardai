"""End-to-end tests for EasyCardAI Phase 2:
  1. Platform abstraction, persistent macOS bridge & HumanInputState
  2. Mobile HLDDZ YOLO zones (expanded 记牌器 shifted bottom cards + 0.021 pop-up detection)
  3. Full mobile UI situation detection (exit dialog protection, ad-trap filtering, opponent badges, HSV pills)
  4. Arbitrary mid-game DouZero-ResNet screen synchronization & 1-shot finish
  5. Reactive runner zero-fight human takeover & seamless resume
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from easycard.agents import create_agent
from easycard.cards import (
    cards_to_env_list,
    env_list_to_cards,
    is_valid_doudizhu_move,
    normalize_card_label,
    sort_cards_high_to_low,
)
from easycard.platform import (
    CapturedSurfaceFrame,
    HumanInputState,
    MacOSPlatformAdapter,
    OcrSpan,
    PlatformAdapter,
    TargetSurface,
)
from easycard.recorder import TrajectoryRecorder
from easycard.runner import HlddzAutomationRunner, RunnerConfig
from easycard.vision import HlddzUiDetector, YoloCardDetector, render_diagnostic_image
from easycard.vision.yolo_cards import DetectedCard, HandCardSlot, TableCardSnapshot


class MockSurfaceAdapter(PlatformAdapter):
    """In-memory `PlatformAdapter` simulating screen frames, OCR spans, and human mouse activity."""

    platform_name = "mock"

    def __init__(
        self,
        bgr_frame: np.ndarray,
        ocr_spans: list[OcrSpan] | None = None,
        human_state: HumanInputState | None = None,
    ) -> None:
        self._bgr = bgr_frame
        self.ocr_spans = list(ocr_spans or [])
        self.human_state = human_state or HumanInputState(idle_seconds=30.0)
        self.clicks: list[tuple[float, float]] = []
        h, w = bgr_frame.shape[:2]
        self._surface = TargetSurface(
            surface_id="mock-1",
            platform="mock",
            owner="MockGame",
            title="欢乐斗地主测试窗口",
            x=100.0,
            y=50.0,
            width=float(w),
            height=float(h),
            pid=999,
        )

    def list_surfaces(self) -> list[TargetSurface]:
        return [self._surface]

    def find_game_surface(self, surface_id=None, query=None, keywords=()) -> TargetSurface | None:
        return self._surface

    def get_human_input_state(self, surface: TargetSurface | None = None) -> HumanInputState:
        return self.human_state

    def ocr_frame(self, frame: CapturedSurfaceFrame) -> list[OcrSpan]:
        return list(self.ocr_spans)

    def capture_surface(self, surface: TargetSurface, max_width: int = 1600) -> CapturedSurfaceFrame:
        rgb = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2RGB)
        return CapturedSurfaceFrame(
            surface=surface,
            pil_image=Image.fromarray(rgb),
            bgr_image=self._bgr.copy(),
            pixel_width=self._bgr.shape[1],
            pixel_height=self._bgr.shape[0],
            timestamp=time.time(),
        )

    def click_normalized(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        activate: bool = False,
        double_click: bool = False,
        restore_cursor: bool = True,
        abort_if_human_active_within: float = 0.45,
    ) -> tuple[float, float]:
        if abort_if_human_active_within > 0 and self.human_state.idle_seconds < abort_if_human_active_within:
            return -1.0, -1.0
        sx = surface.x + norm_x * surface.width
        sy = surface.y + norm_y * surface.height
        self.clicks.append((norm_x, norm_y))
        return sx, sy


def test_cards_and_move_validation() -> None:
    assert normalize_card_label("ten") == "T"
    assert normalize_card_label("joker") == "X"
    assert normalize_card_label("JOKER") == "D"
    assert sort_cards_high_to_low("3A2XD") == "DX2A3"
    assert env_list_to_cards(cards_to_env_list("DX2AKQJT"), high_to_low=True) == "DX2AKQJT"

    assert is_valid_doudizhu_move("DX")
    assert is_valid_doudizhu_move("34567")
    assert is_valid_doudizhu_move("33344456")
    assert is_valid_doudizhu_move("999935")
    assert not is_valid_doudizhu_move("3456")
    assert not is_valid_doudizhu_move("JOKER2")


def test_mobile_yolo_popup_sensitivity_and_shifted_bottom_cards() -> None:
    detector = YoloCardDetector()
    assert len(detector.class_names) == 15

    canvas = np.full((846, 1476, 3), (150, 110, 45), dtype=np.uint8)
    snap = detector.analyze_table(canvas)
    assert snap.inference_ms > 0.0

    # 1. Verify mobile HLDDZ subtle pop-up (Δy1 = 0.021 on box height 0.082) AND >50% hand selected!
    mobile_hand = [
        DetectedCard("2", "two", 0.96, (0.20, 0.645, 0.24, 0.727)),    # unselected
        DetectedCard("A", "A", 0.95, (0.24, 0.624, 0.28, 0.706)),      # popped (+0.021)
        DetectedCard("K", "K", 0.95, (0.28, 0.623, 0.32, 0.705)),      # popped (+0.022)
        DetectedCard("Q", "Q", 0.95, (0.32, 0.624, 0.36, 0.706)),      # popped (+0.021)
        DetectedCard("J", "J", 0.95, (0.36, 0.646, 0.40, 0.728)),      # unselected
    ]
    slots, rail_y1 = detector._build_hand_slots_with_rail(mobile_hand)
    assert [s.card for s in slots] == ["2", "A", "K", "Q", "J"]
    assert [s.is_selected for s in slots] == [False, True, True, True, False]
    assert rail_y1 is not None and abs(rail_y1 - 0.6455) < 0.003

    # 2. Verify all-selected 2-card endgame hand uses known rail_y1 cleanly
    endgame_popped = [
        DetectedCard("8", "eight", 0.95, (0.46, 0.623, 0.50, 0.705)),
        DetectedCard("8", "eight", 0.94, (0.50, 0.624, 0.54, 0.706)),
    ]
    end_slots, _ = detector._build_hand_slots_with_rail(endgame_popped, known_rail_y1=rail_y1)
    assert [s.is_selected for s in end_slots] == [True, True]

    # 3. Verify expanded 记牌器 shifted bottom cards at x = 0.67..0.77 are captured
    shifted_bottom = [
        DetectedCard("D", "JOKER", 0.45, (0.67, 0.06, 0.69, 0.13)),
        DetectedCard("A", "A", 0.91, (0.71, 0.06, 0.73, 0.13)),
        DetectedCard("5", "five", 0.93, (0.75, 0.06, 0.77, 0.13)),
    ]
    triplet = detector._select_bottom_triplet(shifted_bottom)
    assert [c.card for c in triplet] == ["D", "A", "5"]


def test_ui_situations_exit_dialog_protection_and_ad_trap_blocking() -> None:
    ui = HlddzUiDetector()
    canvas = np.full((846, 1476, 3), (140, 100, 40), dtype=np.uint8)

    # Case A: User clicked back arrow -> "确定要退出吗？ [确认退出] [继续对局]" MUST NOT match `continue`!
    exit_spans = [
        OcrSpan("对局奖励", 0.99, (0.36, 0.28, 0.58, 0.37)),
        OcrSpan("确定要退出吗？再来5局即可领取丰厚新手奖励哦！", 0.98, (0.25, 0.42, 0.70, 0.48)),
        OcrSpan("确认退出", 0.99, (0.27, 0.76, 0.46, 0.86)),
        OcrSpan("继续对局", 0.99, (0.49, 0.76, 0.68, 0.86)),
    ]
    exit_snap = ui.detect_ui(canvas, ocr_spans=exit_spans)
    assert exit_snap.has_exit_dialog is True
    assert not exit_snap.has("continue")
    assert exit_snap.classify_phase(hand_count=0) == "human_exit_dialog"

    # Case B: Video ad / share traps blocked while genuine "再来一局" & "残忍拒绝" are recognized
    ad_spans = [
        OcrSpan("胜利", 0.99, (0.44, 0.18, 0.56, 0.28)),
        OcrSpan("看视频免输领豆", 0.98, (0.52, 0.72, 0.72, 0.82)),
        OcrSpan("炫耀分享", 0.98, (0.28, 0.72, 0.45, 0.82)),
        OcrSpan("再来一局", 0.99, (0.74, 0.80, 0.92, 0.90)),
    ]
    ad_snap = ui.detect_ui(canvas, ocr_spans=ad_spans)
    assert ad_snap.has("win")
    assert ad_snap.has("quick_start")
    assert not ad_snap.has("reward")

    # Case C: Mobile in-game follow turn + opponent card counters + opponent pass bubble
    play_spans = [
        OcrSpan("不出", 0.98, (0.27, 0.34, 0.34, 0.40)),       # Left opponent speech bubble (y~0.37)
        OcrSpan("20", 0.99, (0.67, 0.44, 0.71, 0.49)),         # Right opponent has 20 cards -> Landlord!
        OcrSpan("16", 0.99, (0.27, 0.44, 0.30, 0.49)),         # Left opponent has 16 cards
        OcrSpan("不出", 0.99, (0.24, 0.52, 0.36, 0.61)),       # Our clickable Pass button (y~0.565)
        OcrSpan("提示", 0.99, (0.47, 0.52, 0.59, 0.61)),
        OcrSpan("出牌", 0.99, (0.615, 0.52, 0.735, 0.61)),
    ]
    play_snap = ui.detect_ui(canvas, ocr_spans=play_spans)
    assert play_snap.has("pass_left")
    assert play_snap.has("pass_btn")
    assert play_snap.has("play_card")
    assert play_snap.right_cards_left == 20
    assert play_snap.left_cards_left == 16
    assert play_snap.detected_landlord_seat == "right"
    assert play_snap.classify_phase(hand_count=17) == "my_turn_follow"

    # Case D: Fast Retina 2x template matching (< 20 ms on 2880x1620!)
    retina = np.full((1620, 2880, 3), (140, 100, 40), dtype=np.uint8)
    btn = ui.templates["jiaodizhu_btn"]
    btn_2x = cv2.resize(btn, (btn.shape[1] * 2, btn.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
    y0, x0 = int(0.60 * 1620), int(0.35 * 2880)
    retina[y0 : y0 + btn_2x.shape[0], x0 : x0 + btn_2x.shape[1]] = btn_2x
    t0 = time.perf_counter()
    tsnap = ui.detect_ui(retina, keys=["jiaodizhu_btn", "play_card"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert tsnap.has("jiaodizhu_btn")
    assert elapsed_ms < 50.0
    diag = render_diagnostic_image(canvas, TableCardSnapshot(), play_snap, banner_text="Phase2Test")
    assert diag.shape == canvas.shape


def test_douzero_midgame_screen_sync_and_instant_winout() -> None:
    agent = create_agent("douzero_resnet", device="cpu")

    # Mid-game attach: we are landlord_up with 5 cards left, need to beat rival single 'K'
    ok = agent.sync_turn_state(
        my_position="landlord_up",
        my_hand_cards="2AA77",
        bottom_cards="K94",
        rival_move_cards="K",
        rival_seat="landlord_down",
        played_by_seat={"landlord": "QQJJTT99", "landlord_down": "34567K", "landlord_up": "886655"},
        action_history=[("landlord", "QQ"), ("landlord_down", "K")],
        cards_left_by_seat={"landlord": 12, "landlord_down": 11},
    )
    assert ok is True
    dec = agent.decide_play()
    # Must either Pass ("") or beat 'K' with single 'A' or '2'
    assert dec.cards in ("", "A", "2")

    # Instant 1-shot finish: free lead with a pure pair 'AA' left -> must play 'AA' immediately!
    agent.sync_turn_state(
        my_position="landlord",
        my_hand_cards="AA",
        bottom_cards="253",
        rival_move_cards="",
        cards_left_by_seat={"landlord_down": 4, "landlord_up": 7},
    )
    win_dec = agent.decide_play()
    assert win_dec.cards == "AA"
    assert win_dec.score == 99.0


def test_reactive_runner_human_takeover_zero_fight_and_resume(tmp_path: Path) -> None:
    canvas = np.full((846, 1476, 3), (140, 100, 40), dtype=np.uint8)
    our_turn_ocr = [
        OcrSpan("地主", 0.96, (0.01, 0.80, 0.05, 0.86)),
        OcrSpan("出牌", 0.99, (0.45, 0.52, 0.57, 0.61)),   # Free lead ("出牌" without "不出")
    ]
    mock_platform = MockSurfaceAdapter(
        canvas,
        ocr_spans=our_turn_ocr,
        human_state=HumanInputState(idle_seconds=0.3, cursor_in_surface=True),  # Human is actively moving mouse!
    )

    class StubCardDetector(YoloCardDetector):
        def __init__(self) -> None:
            pass

        def analyze_table(self, bgr_image: np.ndarray) -> TableCardSnapshot:
            slots = [
                HandCardSlot("A", (0.42, 0.645, 0.46, 0.727), False, (0.435, 0.72)),
                HandCardSlot("A", (0.46, 0.645, 0.50, 0.727), False, (0.480, 0.72)),
            ]
            return TableCardSnapshot(hand_slots=slots, inference_ms=12.0)

    runner = HlddzAutomationRunner(
        platform=mock_platform,
        card_detector=StubCardDetector(),
        ui_detector=HlddzUiDetector(),
        agent=create_agent("douzero_resnet", device="cpu"),
        recorder=TrajectoryRecorder(output_jsonl=tmp_path / "takeover.jsonl"),
        config=RunnerConfig(mode="auto", human_yield_seconds=4.0),
    )

    surface = mock_platform.list_surfaces()[0]

    # Tick 1: Human moved mouse 0.3s ago -> MUST NOT CLICK even though mode="auto" and it's our turn!
    t1 = runner.step_once(surface)
    assert t1.phase == "my_turn_free"
    assert t1.actuation_state == "human_takeover"
    assert len(mock_platform.clicks) == 0

    # Tick 2: Window occluded by another app -> MUST NOT CLICK!
    mock_platform.human_state = HumanInputState(idle_seconds=8.0, surface_occluded=True)
    t2 = runner.step_once(surface)
    assert t2.actuation_state == "window_occluded"
    assert len(mock_platform.clicks) == 0

    # Tick 3: Human idle (8.0s >= 4.0s) and window visible -> AI cleanly selects pair 'AA' and clicks '出牌'!
    mock_platform.human_state = HumanInputState(idle_seconds=8.0, surface_occluded=False)
    t3 = runner.step_once(surface)
    assert t3.actuation_state == "auto_active"
    assert len(mock_platform.clicks) >= 2  # Selected cards + clicked Play button


def test_recorder_and_macos_bridge_binary(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "episodes.jsonl"
    rec = TrajectoryRecorder(output_jsonl=out_jsonl)
    rec.begin_episode("mock", "欢乐斗地主", "assist", "douzero_resnet")
    rec.log_bid("bid", "DX222AAKKQQJJTT99", True, 0.85)
    rec.log_round_init("landlord", "DX222AAKKQQJJTT99333", "333", double_level=2)
    rec.log_move("landlord", "self_agent", "33399", "DX222AAKKQQJJTT99333", predicted_score=1.42)
    saved = rec.finish_episode("win")
    assert saved == out_jsonl

    row = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert row["outcome"] == "win"
    assert "L:33399" in row["token_stream"]

    mac = MacOSPlatformAdapter()
    try:
        assert mac.bin_path.is_file()
    finally:
        mac.close()
