"""End-to-end tests for EasyCardAI Phase 2.5:
  1. Platform abstraction, persistent macOS bridge & explicit game-click `HumanInputState`
  2. Mobile HLDDZ YOLO zones (expanded 记牌器 shifted bottom cards + 0.021 pop-up detection + neighbor-safe jitter boxes)
  3. Foreground modal ("头衔晋升 -> 太棒了") vs dimmed background ("继续游戏") brightness suppression & trap blocking
  4. Arbitrary mid-game DouZero-ResNet screen synchronization & 1-shot finish
  5. ActionHumanizer 2D bounded jitter, deliberation thinking time, and multi-point cadence
  6. Reactive runner: normal Mac outside usage continues playing, while explicit game-window clicks trigger immediate takeover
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
from easycard.runner.humanizer import ActionHumanizer, HumanizerConfig
from easycard.vision import HlddzUiDetector, YoloCardDetector, render_diagnostic_image
from easycard.vision.yolo_cards import DetectedCard, HandCardSlot, TableCardSnapshot


class MockSurfaceAdapter(PlatformAdapter):
    """In-memory `PlatformAdapter` simulating screen frames, OCR spans, and human input state."""

    platform_name = "mock"

    def __init__(
        self,
        bgr_frame: np.ndarray,
        ocr_spans: list[OcrSpan] | None = None,
        human_state: HumanInputState | None = None,
    ) -> None:
        self._bgr = bgr_frame
        self.ocr_spans = list(ocr_spans or [])
        self.human_state = human_state or HumanInputState(idle_seconds=30.0, game_click_idle_seconds=30.0)
        self.clicks: list[tuple[float, float, bool]] = []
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
        hold_ms: int | None = None,
        move_steps: int = 3,
        background_only: bool = False,
    ) -> tuple[float, float]:
        if abort_if_human_active_within > 0 and self.human_state.game_click_idle_seconds < abort_if_human_active_within:
            return -1.0, -1.0
        sx = surface.x + norm_x * surface.width
        sy = surface.y + norm_y * surface.height
        self.clicks.append((norm_x, norm_y, background_only))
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


def test_mobile_yolo_popup_and_neighbor_safe_jitter_boxes() -> None:
    detector = YoloCardDetector()
    assert len(detector.class_names) == 15

    mobile_hand = [
        DetectedCard("2", "two", 0.96, (0.20, 0.645, 0.24, 0.727)),
        DetectedCard("A", "A", 0.95, (0.24, 0.624, 0.28, 0.706)),
        DetectedCard("K", "K", 0.95, (0.28, 0.623, 0.32, 0.705)),
        DetectedCard("Q", "Q", 0.95, (0.32, 0.624, 0.36, 0.706)),
        DetectedCard("J", "J", 0.95, (0.36, 0.646, 0.40, 0.728)),
    ]
    slots, rail_y1 = detector._build_hand_slots_with_rail(mobile_hand)
    assert [s.is_selected for s in slots] == [False, True, True, True, False]
    assert slots[0].safe_box is not None
    # Verify jitter samples on overlapping card '2' (0.20..0.24, next card 'A' starts at 0.24) NEVER cross 0.24!
    hum = ActionHumanizer(HumanizerConfig(enabled=True, pacing="natural"), seed=42)
    pts = [hum.sample_card_point(slots[0]) for _ in range(30)]
    assert all(0.20 < px < 0.238 for px, _ in pts)
    # Verify consecutive points are jittered (non-identical)
    assert len({(round(px, 4), round(py, 4)) for px, py in pts}) >= 20


def test_rankup_modal_taibangle_vs_dimmed_background_continue() -> None:
    """Reproduces the exact '头衔晋升 -> [太棒了] [分享]' + dimmed background '继续游戏' bug screenshot!"""
    ui = HlddzUiDetector()
    # Darkened background (V ~ 100) with bright foreground blue pill ("太棒了", V ~ 250) and bright yellow trap ("分享")
    canvas = np.full((846, 1476, 3), (40, 55, 70), dtype=np.uint8)
    # Paint bright blue foreground pill at (0.29..0.45, 0.83..0.92) -> BGR (255, 190, 95)
    canvas[int(0.83 * 846) : int(0.92 * 846), int(0.29 * 1476) : int(0.45 * 1476)] = (255, 190, 95)
    # Paint bright yellow foreground trap pill ("分享") at (0.52..0.68, 0.83..0.92) -> BGR (65, 205, 250)
    canvas[int(0.83 * 846) : int(0.92 * 846), int(0.52 * 1476) : int(0.68 * 1476)] = (65, 205, 250)
    # Paint dimmed background "继续游戏" pill behind dark backdrop at (0.68..0.82, 0.83..0.92) -> BGR (22, 82, 105), V=105!
    canvas[int(0.83 * 846) : int(0.92 * 846), int(0.68 * 1476) : int(0.82 * 1476)] = (22, 82, 105)

    spans = [
        OcrSpan("头衔晋升", 0.99, (0.37, 0.14, 0.60, 0.23)),
        OcrSpan("太棒了", 0.99, (0.31, 0.84, 0.43, 0.91)),
        OcrSpan("分享", 0.99, (0.55, 0.84, 0.65, 0.91)),
        OcrSpan("继续游戏", 0.94, (0.69, 0.84, 0.81, 0.91)),
    ]
    snap = ui.detect_ui(canvas, ocr_spans=spans)
    assert snap.has("good") is True          # Recognizes foreground "太棒了"!
    assert snap.has("continue") is False     # Rejects darkened background "继续游戏" (V=105 < 148)!
    assert snap.classify_phase(hand_count=0) == "lobby_or_settlement"


def test_ui_exit_dialog_protection_and_opponent_badges() -> None:
    ui = HlddzUiDetector()
    canvas = np.full((846, 1476, 3), (140, 100, 40), dtype=np.uint8)

    exit_spans = [
        OcrSpan("确定要退出吗？再来5局即可领取丰厚新手奖励哦！", 0.98, (0.25, 0.42, 0.70, 0.48)),
        OcrSpan("确认退出", 0.99, (0.27, 0.76, 0.46, 0.86)),
        OcrSpan("继续对局", 0.99, (0.49, 0.76, 0.68, 0.86)),
    ]
    exit_snap = ui.detect_ui(canvas, ocr_spans=exit_spans)
    assert exit_snap.has_exit_dialog is True
    assert not exit_snap.has("continue")
    assert exit_snap.classify_phase(hand_count=0) == "human_exit_dialog"

    play_spans = [
        OcrSpan("不出", 0.98, (0.27, 0.34, 0.34, 0.40)),
        OcrSpan("20", 0.99, (0.67, 0.44, 0.71, 0.49)),
        OcrSpan("不出", 0.99, (0.24, 0.52, 0.36, 0.61)),
        OcrSpan("出牌", 0.99, (0.615, 0.52, 0.735, 0.61)),
    ]
    play_snap = ui.detect_ui(canvas, ocr_spans=play_spans)
    assert play_snap.has("pass_left")
    assert play_snap.detected_landlord_seat == "right"
    assert play_snap.classify_phase(hand_count=17) == "my_turn_follow"
    diag = render_diagnostic_image(canvas, TableCardSnapshot(), play_snap, banner_text="Phase2.5Test")
    assert diag.shape == canvas.shape


def test_humanizer_thinking_time_and_douzero_sync() -> None:
    hum = ActionHumanizer(HumanizerConfig(enabled=True, pacing="natural"), seed=7)
    # Close-call multi-card deliberation takes longer on average than simple '要不起'
    yaobuqi_t = sum(hum.turn_think_delay("my_turn_yaobuqi") for _ in range(20)) / 20.0
    complex_t = sum(
        hum.turn_think_delay(
            "my_turn_follow",
            card_count=5,
            top_candidates=[("76543", 0.42), ("87654", 0.39)],
            is_first_action_of_round=True,
        )
        for _ in range(20)
    ) / 20.0
    assert complex_t > yaobuqi_t
    assert 26 <= hum.sample_hold_ms() <= 88

    agent = create_agent("douzero_resnet", device="cpu")
    agent.sync_turn_state(
        my_position="landlord",
        my_hand_cards="AA",
        bottom_cards="253",
        rival_move_cards="",
        cards_left_by_seat={"landlord_down": 4, "landlord_up": 7},
    )
    win_dec = agent.decide_play()
    assert win_dec.cards == "AA" and win_dec.score == 99.0


def test_outside_mac_usage_plays_on_while_explicit_game_click_triggers_takeover(tmp_path: Path) -> None:
    canvas = np.full((846, 1476, 3), (140, 100, 40), dtype=np.uint8)
    our_turn_ocr = [
        OcrSpan("地主", 0.96, (0.01, 0.80, 0.05, 0.86)),
        OcrSpan("出牌", 0.99, (0.45, 0.52, 0.57, 0.61)),
    ]
    # User is actively typing/moving mouse in ANOTHER Mac app (`idle_seconds=0.1`),
    # NOT clicking the game window (`game_click_idle_seconds=120.0`)!
    mock_platform = MockSurfaceAdapter(
        canvas,
        ocr_spans=our_turn_ocr,
        human_state=HumanInputState(
            idle_seconds=0.1,
            game_click_idle_seconds=120.0,
            cursor_in_surface=False,
            frontmost_is_target=True,
        ),
    )

    class StubCardDetector(YoloCardDetector):
        def __init__(self) -> None:
            pass

        def analyze_table(self, bgr_image: np.ndarray) -> TableCardSnapshot:
            slots = [
                HandCardSlot("A", (0.42, 0.645, 0.46, 0.727), False, (0.435, 0.72), (0.425, 0.70, 0.445, 0.74)),
                HandCardSlot("A", (0.46, 0.645, 0.50, 0.727), False, (0.480, 0.72), (0.468, 0.70, 0.492, 0.74)),
            ]
            return TableCardSnapshot(hand_slots=slots, inference_ms=10.0)

    runner = HlddzAutomationRunner(
        platform=mock_platform,
        card_detector=StubCardDetector(),
        ui_detector=HlddzUiDetector(),
        agent=create_agent("douzero_resnet", device="cpu"),
        recorder=TrajectoryRecorder(output_jsonl=tmp_path / "takeover.jsonl"),
        config=RunnerConfig(
            mode="auto",
            human_yield_seconds=5.0,
            takeover_on_game_click_only=True,
            pacing="fast",
            multipoint_micro_ops=False,
        ),
    )
    surface = mock_platform.list_surfaces()[0]

    # Tick 1: User working outside in Chrome/Warp -> AI MUST CONTINUE PLAYING unaffected!
    t1 = runner.step_once(surface)
    assert t1.actuation_state == "auto_active"
    assert len(mock_platform.clicks) >= 2

    # Tick 2: User explicitly clicked INSIDE the game window 0.4s ago -> MUST IMMEDIATELY YIELD (`human_takeover`)!
    mock_platform.clicks.clear()
    mock_platform.human_state = HumanInputState(
        idle_seconds=0.4,
        game_click_idle_seconds=0.4,
        cursor_in_surface=True,
    )
    t2 = runner.step_once(surface)
    assert t2.actuation_state == "human_takeover"
    assert len(mock_platform.clicks) == 0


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

    mac = MacOSPlatformAdapter()
    try:
        assert mac.bin_path.is_file()
    finally:
        mac.close()
