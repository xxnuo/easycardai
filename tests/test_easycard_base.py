"""End-to-end tests for EasyCardAI's platform abstraction, ONNX YOLO detector, UI matcher, DouZero-ResNet agent, and recorder."""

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
    MacOSPlatformAdapter,
    PlatformAdapter,
    TargetSurface,
)
from easycard.recorder import TrajectoryRecorder
from easycard.vision import HlddzUiDetector, YoloCardDetector, render_diagnostic_image


class MockSurfaceAdapter(PlatformAdapter):
    """In-memory `PlatformAdapter` proving upper layers have zero OS coupling."""

    platform_name = "mock"

    def __init__(self, bgr_frame: np.ndarray) -> None:
        self._bgr = bgr_frame
        self.clicks: list[tuple[float, float]] = []
        h, w = bgr_frame.shape[:2]
        self._surface = TargetSurface(
            surface_id="mock-1",
            platform="mock",
            owner="MockGame",
            title="欢乐斗地主测试窗口",
            x=100.0,
            y=50.0,
            width=float(w // 2),   # Simulate 2x Retina scaling
            height=float(h // 2),
            pid=999,
        )

    def list_surfaces(self) -> list[TargetSurface]:
        return [self._surface]

    def find_game_surface(self, surface_id=None, query=None, keywords=()) -> TargetSurface | None:
        return self._surface

    def capture_surface(self, surface: TargetSurface) -> CapturedSurfaceFrame:
        rgb = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2RGB)
        return CapturedSurfaceFrame(
            surface=surface,
            pil_image=Image.fromarray(rgb),
            bgr_image=self._bgr.copy(),
            pixel_width=self._bgr.shape[1],
            pixel_height=self._bgr.shape[0],
            timestamp=time.time(),
        )

    def click_normalized(self, surface: TargetSurface, norm_x: float, norm_y: float, activate=True, double_click=False):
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
    assert is_valid_doudizhu_move("33344456")      # Airplane with single wings
    assert is_valid_doudizhu_move("999935")        # Four with two singles
    assert not is_valid_doudizhu_move("3456")      # Too short straight
    assert not is_valid_doudizhu_move("JOKER2")


def test_yolo_onnx_detector_and_hand_popup_slots() -> None:
    detector = YoloCardDetector()
    assert len(detector.class_names) == 15

    # Run real ONNX forward pass on a synthetic 1440x810 table canvas
    canvas = np.full((810, 1440, 3), (150, 110, 45), dtype=np.uint8)
    snap = detector.analyze_table(canvas)
    assert snap.inference_ms > 0.0

    # Verify hand slot pop-up detection & safe exposed-strip click calculation
    from easycard.vision.yolo_cards import DetectedCard

    synthetic_hand = [
        DetectedCard("2", "two", 0.95, (0.20, 0.72, 0.24, 0.77)),
        DetectedCard("A", "A", 0.95, (0.23, 0.68, 0.27, 0.73)),    # Popped upward by 0.04!
        DetectedCard("K", "K", 0.95, (0.26, 0.72, 0.30, 0.77)),
        DetectedCard("Q", "Q", 0.95, (0.29, 0.72, 0.33, 0.77)),
    ]
    slots = detector._build_hand_slots(synthetic_hand)
    assert [s.card for s in slots] == ["2", "A", "K", "Q"]
    assert [s.is_selected for s in slots] == [False, True, False, False]
    # Overlapping left card '2' (0.20..0.24) overlapped by 'A' starting at 0.23 must click < 0.23!
    assert 0.20 < slots[0].click_xy[0] < 0.23


def test_multiscale_ui_button_detection_on_retina_canvas() -> None:
    ui = HlddzUiDetector()
    assert "jiaodizhu_btn" in ui.templates
    assert "play_card" in ui.templates

    # Synthesize a Retina 2x (2880x1620) table and paste a scaled `jiaodizhu_btn` inside the action bar ROI
    canvas = np.full((1620, 2880, 3), (140, 100, 40), dtype=np.uint8)
    btn = ui.templates["jiaodizhu_btn"]
    btn_2x = cv2.resize(btn, (btn.shape[1] * 2, btn.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
    y0, x0 = int(0.60 * 1620), int(0.35 * 2880)
    canvas[y0 : y0 + btn_2x.shape[0], x0 : x0 + btn_2x.shape[1]] = btn_2x

    snap = ui.detect_ui(canvas, keys=["jiaodizhu_btn", "play_card"])
    assert snap.has("jiaodizhu_btn")
    assert not snap.has("play_card")

    # Verify diagnostic renderer runs cleanly
    from easycard.vision.yolo_cards import TableCardSnapshot

    diag = render_diagnostic_image(canvas, TableCardSnapshot(), snap, banner_text="UnitTest")
    assert diag.shape == canvas.shape


def test_pretrained_douzero_resnet_agent_full_turn_cycle() -> None:
    agent = create_agent("douzero_resnet", device="cpu")

    strong_hand = "DX222AAKKQQJJTT99"
    weak_hand = "98765443376548653"
    strong_bid = agent.decide_bid(strong_hand, is_steal=False)
    weak_bid = agent.decide_bid(weak_hand, is_steal=False)
    assert strong_bid.bid_score > weak_bid.bid_score
    assert strong_bid.should_bid is True

    # Initialize round as landlord (20 cards) and verify ResNet play + opponent unseen card rebalancing
    landlord_hand = "DX222AAKKQQJJTT99333"
    bottom = "333"
    dbl = agent.decide_double(landlord_hand, bottom, my_position="landlord", was_stolen=False)
    assert dbl.level in (0, 2, 4)

    agent.init_round("landlord", landlord_hand, bottom)
    play1 = agent.decide_play()
    assert is_valid_doudizhu_move(play1.cards)
    assert len(play1.top_candidates) >= 1

    agent.record_move("landlord", play1.cards)
    agent.record_move("landlord_down", "")       # Pass
    agent.record_move("landlord_up", "")         # Pass
    play2 = agent.decide_play()
    assert is_valid_doudizhu_move(play2.cards)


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

    # Ensure macOS adapter compiles/locates the native official-API helper binary
    mac = MacOSPlatformAdapter()
    assert mac.bin_path.is_file()
