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


def test_all_popped_straight_rail_retention_and_joker_offset() -> None:
    """Ensures >5 cards all auto-popped at once (or all non-jokers next to DX) retain baseline `known_rail_y1`."""
    # 1. All 8 remaining cards 'KQJT9876' auto-popped simultaneously (y1=0.623 vs baseline 0.645)
    raw_all_8 = [
        DetectedCard(r, r, 0.96, (0.25 + i * 0.032, 0.623, 0.282 + i * 0.032, 0.705))
        for i, r in enumerate("KQJT9876")
    ]
    slots_8, rail_8, update_8 = YoloCardDetector._build_hand_slots_and_rail_state(raw_all_8, known_rail_y1=0.645)
    assert rail_8 == 0.645
    assert update_8 is False
    assert "".join(s.card for s in slots_8 if s.is_selected) == "KQJT9876"

    # 2. 'DX' unpopped (tall JOKER y1=0.655, h=0.125) while ALL 9 non-jokers 'KQJT98765' auto-popped (y1=0.623)
    raw_dx_plus_9 = [
        DetectedCard("D", "JOKER", 0.97, (0.18, 0.655, 0.212, 0.780)),
        DetectedCard("X", "joker", 0.97, (0.212, 0.655, 0.244, 0.780)),
    ] + [
        DetectedCard(r, r, 0.96, (0.244 + i * 0.032, 0.623, 0.276 + i * 0.032, 0.705))
        for i, r in enumerate("KQJT98765")
    ]
    slots_11, rail_11, update_11 = YoloCardDetector._build_hand_slots_and_rail_state(
        raw_dx_plus_9, known_rail_y1=0.645
    )
    assert rail_11 == 0.645
    assert update_11 is False
    assert "".join(s.card for s in slots_11 if s.is_selected) == "KQJT98765"

    # 3. Rocket 'DX' popped upward (y1=0.633, h=0.125) alongside flat '55' (y1=0.645, h=0.082)
    raw_rocket = [
        DetectedCard("D", "JOKER", 0.97, (0.35, 0.633, 0.382, 0.758)),
        DetectedCard("X", "joker", 0.97, (0.382, 0.633, 0.414, 0.758)),
        DetectedCard("5", "five", 0.96, (0.414, 0.645, 0.446, 0.727)),
        DetectedCard("5", "five", 0.96, (0.446, 0.645, 0.478, 0.727)),
    ]
    slots_rk, _ = YoloCardDetector._build_hand_slots_with_rail(raw_rocket, known_rail_y1=0.645)
    assert "".join(s.card for s in slots_rk if s.is_selected) == "DX"


def test_closed_loop_smart_popup_next_card_and_overpop_straight(tmp_path: Path) -> None:
    """Simulates HLDDZ client auto-popping the next consecutive card OR over-popping a maximal straight."""
    canvas = np.full((846, 1476, 3), (140, 100, 40), dtype=np.uint8)
    our_turn_ocr = [
        OcrSpan("地主", 0.96, (0.01, 0.80, 0.05, 0.86)),
        OcrSpan("出牌", 0.99, (0.45, 0.52, 0.57, 0.61)),
    ]

    class SmartPopupTableMock(MockSurfaceAdapter):
        def __init__(self, ranks: list[str], mode: str) -> None:
            super().__init__(
                canvas,
                ocr_spans=our_turn_ocr,
                human_state=HumanInputState(idle_seconds=30.0, game_click_idle_seconds=30.0, frontmost_is_target=True),
            )
            self.ranks = list(ranks)
            self.selected = [False] * len(ranks)
            self.mode = mode  # "pop_next_one" | "overpop_all_straight"
            self.submitted_selection: str | None = None

        def current_slots(self) -> list[HandCardSlot]:
            raw = [
                DetectedCard(
                    r,
                    r,
                    0.96,
                    (
                        0.20 + i * 0.032,
                        0.623 if self.selected[i] else 0.645,
                        0.236 + i * 0.032,
                        0.705 if self.selected[i] else 0.727,
                    ),
                )
                for i, r in enumerate(self.ranks)
            ]
            slots, _ = YoloCardDetector._build_hand_slots_with_rail(raw, known_rail_y1=0.645)
            return slots

        def click_normalized(self, surface, norm_x, norm_y, **kwargs):
            sx, sy = super().click_normalized(surface, norm_x, norm_y, **kwargs)
            # Check if '出牌' button (0.45..0.57, 0.52..0.61) was clicked
            if 0.43 <= norm_x <= 0.60 and 0.50 <= norm_y <= 0.63:
                self.submitted_selection = "".join(r for r, sel in zip(self.ranks, self.selected) if sel)
                return sx, sy
            # Otherwise find which card slot's exposed strip contains norm_x
            slots = self.current_slots()
            best_idx = min(range(len(slots)), key=lambda i: abs(slots[i].click_xy[0] - norm_x))
            was_sel = self.selected[best_idx]
            self.selected[best_idx] = not was_sel

            # Simulate HLDDZ client's upward smart auto-popup (`智能选牌`):
            if not was_sel:
                popped_ranks = {r for r, s in zip(self.ranks, self.selected) if s and r != "2"}
                if self.mode == "pop_next_one" and len(popped_ranks) >= 2:
                    # Auto-pop the very next consecutive card not yet popped (skipping duplicate ranks!)
                    straight_order = "AKQJT9876543"
                    for i, r in enumerate(self.ranks):
                        if r in straight_order and r not in popped_ranks:
                            pos = straight_order.index(r)
                            if (pos > 0 and straight_order[pos - 1] in popped_ranks) or (
                                pos + 1 < len(straight_order) and straight_order[pos + 1] in popped_ranks
                            ):
                                self.selected[i] = True
                                popped_ranks.add(r)
                                break
                elif self.mode == "overpop_all_straight" and len(popped_ranks) == 2:
                    # Auto-pop the maximal straight (one copy of every consecutive rank in hand!)
                    seen_r: set[str] = set()
                    for i, r in enumerate(self.ranks):
                        if r != "2" and r not in seen_r:
                            self.selected[i] = True
                            seen_r.add(r)
            return sx, sy

    class LiveSlotDetector(YoloCardDetector):
        def __init__(self, table: SmartPopupTableMock) -> None:
            self.table = table

        def analyze_table(self, bgr_image: np.ndarray) -> TableCardSnapshot:
            return TableCardSnapshot(hand_slots=self.table.current_slots(), inference_ms=5.0)

    # Sub-test A: Episode #21 reproduction ('2 K Q J T T 9 8 7' with duplicate 'T', client pops next card on each tap)
    table_a = SmartPopupTableMock(list("2KQJTT987"), mode="pop_next_one")
    runner_a = HlddzAutomationRunner(
        platform=table_a,
        card_detector=LiveSlotDetector(table_a),
        ui_detector=HlddzUiDetector(),
        agent=create_agent("douzero_resnet", device="cpu"),
        recorder=TrajectoryRecorder(output_jsonl=tmp_path / "smart_a.jsonl"),
        config=RunnerConfig(mode="auto", humanize=False),
    )
    surface_a = table_a.list_surfaces()[0]
    frame_a, cs_a, ui_a, h_a, _ = runner_a.perceive(surface_a)
    runner_a._execute_play_action_humanized(
        surface=surface_a,
        frame=frame_a,
        human_state=h_a,
        my_pos="landlord",
        hand_before="2KQJTT987",
        cards_snap=cs_a,
        ui_snap=ui_a,
        phase="my_turn_free",
        decision_cards="KQJT987",
        decision_score=1.1,
        top_candidates=[("KQJT987", 1.1)],
        rival_valid=True,
    )
    assert table_a.submitted_selection == "KQJT987"
    assert is_valid_doudizhu_move(table_a.submitted_selection)

    # Sub-test B: Client over-pops 9-card straight 'KQJT98765' when AI only wants 5-card 'JT987'
    table_b = SmartPopupTableMock(list("KQJT98765"), mode="overpop_all_straight")
    runner_b = HlddzAutomationRunner(
        platform=table_b,
        card_detector=LiveSlotDetector(table_b),
        ui_detector=HlddzUiDetector(),
        agent=create_agent("douzero_resnet", device="cpu"),
        recorder=TrajectoryRecorder(output_jsonl=tmp_path / "smart_b.jsonl"),
        config=RunnerConfig(mode="auto", humanize=False),
    )
    surface_b = table_b.list_surfaces()[0]
    frame_b, cs_b, ui_b, h_b, _ = runner_b.perceive(surface_b)
    runner_b._execute_play_action_humanized(
        surface=surface_b,
        frame=frame_b,
        human_state=h_b,
        my_pos="landlord",
        hand_before="KQJT98765",
        cards_snap=cs_b,
        ui_snap=ui_b,
        phase="my_turn_free",
        decision_cards="JT987",
        decision_score=1.0,
        top_candidates=[("JT987", 1.0)],
        rival_valid=True,
    )
    assert table_b.submitted_selection == "JT987"
    assert is_valid_doudizhu_move(table_b.submitted_selection)

