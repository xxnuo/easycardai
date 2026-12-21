"""Platform-independent, reactive, frame-truth《欢乐斗地主》automation & humanized non-intrusive AI engine.

Upgrades in Phase 2.5:
  1. Explicit Game-Click Takeover (`takeover_on_game_click_only=True`): Using other Mac apps (typing,
     scrolling, moving the mouse outside or merely passing over the window) NEVER interrupts AI play!
     Takeover triggers ONLY when the player explicitly clicks inside the game window.
  2. Self-Calibrating Background Click (`background_click_mode="auto"`): Attempts zero-cursor, zero-focus
     `CGEvent.postToPid` delivery when the game is unfocused/covered; automatically verifies via
     `ScreenCaptureKit` frame diff and falls back to ultra-fast cursor+focus-restoring click when uncovered.
  3. Authentic Humanization (`ActionHumanizer`): Log-normal thinking time (opening scan + candidate EV ambiguity),
     Fitts's-Law multi-point accelerating card taps, occasional natural hesitation micro-ops, curved Bezier
     approach, variable press hold (`26..88ms`), and neighbor-safe 2D Gaussian coordinate jitter.
  4. Foreground Modal & Anti-Stuck Escalation: Recognizes `"头衔晋升 -> 太棒了"` and dimmed-overlay suppression,
     never spams a stuck background button >2 times, and auto-escalates to foreground modal pills.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2
import numpy as np

from easycard.agents.base import BaseCardAgent
from easycard.cards import format_pretty_cards, is_valid_doudizhu_move
from easycard.platform.base import (
    CapturedSurfaceFrame,
    HumanInputState,
    OcrSpan,
    PlatformAdapter,
    TargetSurface,
)
from easycard.recorder.trajectory_logger import TrajectoryRecorder
from easycard.runner.humanizer import ActionHumanizer, HumanizerConfig
from easycard.vision.ui_detector import (
    HlddzUiDetector,
    TableUiSnapshot,
    render_diagnostic_image,
)
from easycard.vision.yolo_cards import HandCardSlot, TableCardSnapshot, YoloCardDetector


@dataclass
class RunnerConfig:
    mode: str = "assist"                       # "assist" | "auto"
    poll_interval: float = 0.08                # Active game poll interval (s)
    idle_poll_interval: float = 0.22           # Lobby/idle poll interval (s)
    confirm_frames: int = 2
    use_system_ocr: bool = True
    capture_max_width: int = 1360
    human_yield_seconds: float = 5.0           # Seconds to yield after player explicitly clicks the game window
    takeover_on_game_click_only: bool = True   # True = using Mac outside game never triggers false takeover!
    background_click_mode: str = "cursor"      # "cursor" (reliable on macOS emulators) | "post_to_pid" | "auto"
    humanize: bool = True                      # Enable human thinking time, click interval jitter & 2D safe jitter
    pacing: str = "natural"                    # "fast" | "natural" | "cautious"
    multipoint_micro_ops: bool = False         # Disabled on single-pointer desktop to prevent double-tap deselection
    continuous_games: bool = True
    auto_cancel_tuoguan: bool = True
    save_debug_dir: Path | None = None


SEAT_TURN_CYCLE: tuple[str, ...] = ("landlord", "landlord_down", "landlord_up")


@dataclass
class _RoundTracker:
    active: bool = False
    round_initialized_in_recorder: bool = False
    my_position: str = ""
    initial_hand: str = ""
    last_stable_hand: str = ""
    bottom_cards: str = ""
    already_bid: bool = False
    was_stolen: bool = False
    double_level: int = 0
    my_actions_count: int = 0
    empty_hand_streak: int = 0
    played_by_seat: dict[str, str] = field(
        default_factory=lambda: {"landlord": "", "landlord_down": "", "landlord_up": ""}
    )
    action_history: list[tuple[str, str]] = field(default_factory=list)
    cards_left_by_seat: dict[str, int] = field(default_factory=dict)
    last_zone_seen: dict[str, str] = field(
        default_factory=lambda: {"left": "", "right": "", "self": ""}
    )
    zone_candidate: dict[str, tuple[str, int]] = field(
        default_factory=lambda: {"left": ("", 0), "right": ("", 0), "self": ("", 0)}
    )
    last_non_pass_move: tuple[str, str] = ("", "")
    play_fail_streak: int = 0
    last_advise_signature: str = ""


@dataclass
class StepTelemetry:
    frame: CapturedSurfaceFrame
    cards: TableCardSnapshot
    ui: TableUiSnapshot
    human: HumanInputState
    phase: str
    actuation_state: str
    my_position: str
    ai_recommendation: str
    perceive_ms: float


def _frame_thumb(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)


def _thumb_diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 999.0
    return float(np.mean(np.abs(a - b)))


class HlddzAutomationRunner:
    """OS-agnostic reactive HLDDZ engine with humanized multi-point actuation & background play."""

    def __init__(
        self,
        platform: PlatformAdapter,
        card_detector: YoloCardDetector,
        ui_detector: HlddzUiDetector,
        agent: BaseCardAgent,
        recorder: TrajectoryRecorder,
        config: RunnerConfig | None = None,
    ) -> None:
        self.platform = platform
        self.card_detector = card_detector
        self.ui_detector = ui_detector
        self.agent = agent
        self.recorder = recorder
        self.cfg = config or RunnerConfig()
        self.humanizer = ActionHumanizer(
            HumanizerConfig(
                enabled=self.cfg.humanize,
                pacing=self.cfg.pacing,
                enable_multipoint_micro_ops=self.cfg.multipoint_micro_ops,
            )
        )

        self._round = _RoundTracker()
        self._last_action_ts: dict[str, float] = {}
        self._in_human_takeover: bool = False
        self._was_occluded: bool = False
        self._post_to_pid_supported: bool | None = None   # Auto-probed on first unfocused/background click

        # Static-screen OCR cache & anti-stuck popup tracker
        self._prev_ocr_thumb: np.ndarray | None = None
        self._prev_ocr_spans: list[OcrSpan] = []
        self._prev_ocr_ts: float = 0.0

        self._stuck_key: str = ""
        self._stuck_count: int = 0
        self._stuck_thumb: np.ndarray | None = None

        self.last_telemetry: StepTelemetry | None = None

    def sync_humanizer_config(self) -> None:
        self.humanizer.cfg.enabled = self.cfg.humanize
        self.humanizer.cfg.pacing = self.cfg.pacing
        self.humanizer.cfg.enable_multipoint_micro_ops = self.cfg.multipoint_micro_ops

    def perceive(
        self,
        surface: TargetSurface,
        with_ocr: bool | None = None,
        allow_ocr_cache: bool = True,
    ) -> tuple[CapturedSurfaceFrame, TableCardSnapshot, TableUiSnapshot, HumanInputState, float]:
        t0 = time.perf_counter()
        want_ocr = self.cfg.use_system_ocr if with_ocr is None else with_ocr
        now = time.monotonic()

        # If we recently ran OCR (<0.42s ago), grab ultra-fast non-OCR frame first and reuse OCR if screen is static!
        if (
            want_ocr
            and allow_ocr_cache
            and self._prev_ocr_thumb is not None
            and (now - self._prev_ocr_ts) < 0.42
        ):
            frame, _, human_state = self.platform.capture_and_perceive_native(
                surface,
                with_ocr=False,
                max_width=self.cfg.capture_max_width,
            )
            cur_thumb = _frame_thumb(frame.bgr_image)
            if _thumb_diff(cur_thumb, self._prev_ocr_thumb) < 2.2:
                ocr_spans = self._prev_ocr_spans
            else:
                ocr_spans = self.platform.ocr_frame(frame)
                self._prev_ocr_thumb = cur_thumb
                self._prev_ocr_spans = ocr_spans
                self._prev_ocr_ts = now
        else:
            frame, ocr_spans, human_state = self.platform.capture_and_perceive_native(
                surface,
                with_ocr=want_ocr,
                max_width=self.cfg.capture_max_width,
            )
            if want_ocr:
                self._prev_ocr_thumb = _frame_thumb(frame.bgr_image)
                self._prev_ocr_spans = list(ocr_spans)
                self._prev_ocr_ts = now

        cards_snap = self.card_detector.analyze_table(frame.bgr_image)
        ui_snap = self.ui_detector.detect_ui(frame.bgr_image, ocr_spans=ocr_spans)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return frame, cards_snap, ui_snap, human_state, total_ms

    def inspect_once(self, surface: TargetSurface, out_image_path: str | Path) -> dict[str, object]:
        frame, cards_snap, ui_snap, human_state, total_ms = self.perceive(surface, allow_ocr_cache=False)
        hand = cards_snap.hand_str
        bottom = cards_snap.bottom_str
        phase = ui_snap.classify_phase(hand_count=len(cards_snap.hand_slots))
        ai_summary = f"Phase={phase}"

        if len(hand) >= 1:
            if phase == "bidding" or (len(hand) == 17 and not bottom):
                bid_dec = self.agent.decide_bid(hand, is_steal=ui_snap.has("qiangdizhu_btn"))
                ai_summary += f" | Bid={bid_dec.bid_score:.3f}({'YES' if bid_dec.should_bid else 'NO'})"
            else:
                seat = self._infer_seat_from_snapshot(hand, ui_snap) or "landlord"
                rival_cards, rival_seat = self._infer_rival_move_on_table(seat, cards_snap, ui_snap, phase)
                self.agent.sync_turn_state(
                    my_position=seat,
                    my_hand_cards=hand,
                    bottom_cards=bottom,
                    rival_move_cards=rival_cards,
                    rival_seat=rival_seat,
                )
                play_dec = self.agent.decide_play()
                ai_summary += f" | Seat={seat} | Play={play_dec.cards or 'PASS'}({play_dec.score:.2f})"

        annotated = render_diagnostic_image(frame.bgr_image, cards_snap, ui_snap, banner_text=ai_summary)
        out_path = Path(out_image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)

        return {
            "surface": frame.surface.display_label,
            "pixel_size": (frame.pixel_width, frame.pixel_height),
            "perceive_ms": round(total_ms, 2),
            "yolo_ms": round(cards_snap.inference_ms, 2),
            "phase": phase,
            "game_click_idle_s": round(human_state.game_click_idle_seconds, 2),
            "hand_cards": hand,
            "hand_count": len(hand),
            "selected_cards": cards_snap.selected_hand_str,
            "bottom_cards": bottom,
            "left_played": cards_snap.left_played_str,
            "self_played": cards_snap.self_played_str,
            "right_played": cards_snap.right_played_str,
            "left_cards_left": ui_snap.left_cards_left,
            "right_cards_left": ui_snap.right_cards_left,
            "ui_buttons": sorted(ui_snap.matches.keys()),
            "ai_summary": ai_summary,
            "annotated_image": str(out_path),
        }

    def run_forever(self, surface: TargetSurface) -> None:
        print(f"[EasyCardAI] 已绑定目标窗口: {surface.display_label}")
        print(
            f"[EasyCardAI] 模式: {self.cfg.mode.upper()} | 拟人节奏: {self.cfg.pacing} | "
            f"仅点击游戏界面触发接管({self.cfg.human_yield_seconds:.1f}s) | 按 Ctrl+C 安全退出\n"
        )
        try:
            while True:
                telem = self.step_once(surface)
                surface = telem.frame.surface
                if not self.cfg.continuous_games and telem.phase == "lobby_or_settlement" and not self._round.active:
                    break
                sleep_s = (
                    self.cfg.idle_poll_interval
                    if telem.phase in ("idle", "matching", "lobby_or_settlement", "human_exit_dialog")
                    else self.cfg.poll_interval
                )
                time.sleep(sleep_s)
        except KeyboardInterrupt:
            self.recorder.finish_episode(outcome="incomplete")
            print("\n[EasyCardAI] 已停止运行，对局轨迹已妥善保存。")

    def _cooldown_ready(self, action_group: str, min_gap: float) -> bool:
        return (time.monotonic() - self._last_action_ts.get(action_group, 0.0)) >= min_gap

    def _mark_action(self, action_group: str) -> None:
        self._last_action_ts[action_group] = time.monotonic()

    def _effective_takeover_idle(self, human: HumanInputState) -> float:
        if self.cfg.takeover_on_game_click_only:
            return human.game_click_idle_seconds
        return human.idle_seconds

    def _is_player_taking_over(self, human: HumanInputState) -> bool:
        if human.cursor_in_surface and human.mouse_buttons_down != 0:
            return True
        return self._effective_takeover_idle(human) < self.cfg.human_yield_seconds

    def _evaluate_actuation_gate(self, human: HumanInputState, ui: TableUiSnapshot) -> tuple[bool, str]:
        self.sync_humanizer_config()
        if self.cfg.mode != "auto":
            return False, "assist"
        if ui.has_exit_dialog:
            return False, "exit_dialog"

        if self._is_player_taking_over(human):
            if not self._in_human_takeover:
                self._in_human_takeover = True
                print(
                    f"\n[玩家接管] 检测到你点击了游戏窗口，AI 已让出控制权 "
                    f"(停止点击游戏 {self.cfg.human_yield_seconds:.1f}s 后自动续接)..."
                )
            return False, "human_takeover"

        if self._in_human_takeover:
            self._in_human_takeover = False
            print("[AI 续接] 游戏窗口人工点击已结束，已按当前实时牌面重新同步并恢复自动对弈。")

        # When occluded by another window, we CAN still play in background if `postToPid` works or mode=="post_to_pid"!
        can_try_bg = (
            self.cfg.background_click_mode == "post_to_pid"
            or (self.cfg.background_click_mode == "auto" and self._post_to_pid_supported is not False)
        )
        if human.surface_occluded and not can_try_bg:
            if not self._was_occluded:
                self._was_occluded = True
                print(
                    "[后台遮挡避让] 应用宝当前忽略遮挡态后台事件；将游戏窗口置于副屏/分屏露出一角（或使用 Android ADB 容器）即可边用 Mac 边全自动打牌。"
                )
            return False, "window_occluded"

        if self._was_occluded and not human.surface_occluded:
            self._was_occluded = False
            print("[窗口恢复] 游戏区域已无遮挡，恢复自动操作。")

        return True, "auto_active"

    def _sleep_interruptible(self, surface: TargetSurface, duration: float) -> bool:
        """Sleep for `duration` (thinking time) while immediately aborting if the player clicks the game window."""
        if duration <= 0.0:
            return True
        deadline = time.monotonic() + duration
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return True
            time.sleep(min(rem, 0.12))
            h = self.platform.get_human_input_state(surface)
            if self._is_player_taking_over(h):
                if not self._in_human_takeover:
                    self._in_human_takeover = True
                    print("\n[玩家接管] 思考期间检测到玩家点击游戏界面，AI 已即时取消本手操作。")
                return False

    def _dispatch_humanized_click(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        human_state: HumanInputState | None = None,
        force_activate: bool = False,
        restore_cursor: bool = True,
        verify_effect_on_frame: np.ndarray | None = None,
    ) -> bool:
        """Dispatch one humanized click, auto-probing silent `postToPid` when unfocused/occluded."""
        h_state = human_state or self.platform.get_human_input_state(surface)
        if self._is_player_taking_over(h_state):
            return False

        hold_ms = self.humanizer.sample_hold_ms()
        move_steps = self.humanizer.sample_move_steps((norm_x, norm_y))

        unfocused_or_covered = (not h_state.frontmost_is_target) or h_state.surface_occluded
        try_bg = (
            self.cfg.background_click_mode == "post_to_pid"
            or (
                self.cfg.background_click_mode == "auto"
                and unfocused_or_covered
                and not force_activate
                and self._post_to_pid_supported is not False
            )
        )

        abort_window = 0.45 if self.cfg.takeover_on_game_click_only else 0.45

        if try_bg:
            sx, sy = self.platform.click_normalized(
                surface,
                norm_x,
                norm_y,
                activate=False,
                double_click=False,
                restore_cursor=False,
                abort_if_human_active_within=abort_window,
                hold_ms=hold_ms,
                move_steps=1,
                background_only=True,
            )
            if sx >= 0 and self._post_to_pid_supported is None and verify_effect_on_frame is not None:
                # Auto-probe once: did `腾讯应用宝` respond to background `postToPid` within 150ms?
                time.sleep(0.15)
                probe_frame = self.platform.capture_surface(surface, max_width=self.cfg.capture_max_width)
                diff = _thumb_diff(_frame_thumb(verify_effect_on_frame), _frame_thumb(probe_frame.bgr_image))
                if diff >= 1.8:
                    self._post_to_pid_supported = True
                    print("[真后台模式已激活] 当前客户端支持 postToPid 进程直投点击，无需移动鼠标或切焦点！")
                    return True
                self._post_to_pid_supported = False
                if h_state.surface_occluded:
                    return False
                # Fall through immediately to quick cursor+focus-restoring click!
            elif sx >= 0:
                return True

        # If user is currently holding a mouse button down outside (e.g. dragging text in Chrome), wait briefly
        if h_state.mouse_buttons_down != 0 and not h_state.cursor_in_surface:
            time.sleep(0.14)
            h_state = self.platform.get_human_input_state(surface)
            if h_state.mouse_buttons_down != 0:
                return False

        # Activate briefly (and automatically restore user's previous app inside Swift!) when target isn't frontmost
        need_activate = force_activate or (not h_state.frontmost_is_target)
        sx, sy = self.platform.click_normalized(
            surface,
            norm_x,
            norm_y,
            activate=need_activate,
            double_click=False,
            restore_cursor=restore_cursor,
            abort_if_human_active_within=abort_window,
            hold_ms=hold_ms,
            move_steps=move_steps,
            background_only=False,
        )
        return sx >= 0 and sy >= 0

    def _click_ui_humanized(
        self,
        surface: TargetSurface,
        ui_snap: TableUiSnapshot,
        key: str,
        human_state: HumanInputState,
        bgr_frame: np.ndarray | None = None,
        force_activate: bool = False,
    ) -> bool:
        match = ui_snap.get(key)
        if match is None:
            return False
        jx, jy = self.humanizer.sample_box_point(match.bbox)
        return self._dispatch_humanized_click(
            surface,
            jx,
            jy,
            human_state=human_state,
            force_activate=force_activate,
            restore_cursor=True,
            verify_effect_on_frame=bgr_frame,
        )

    @staticmethod
    def _infer_seat_from_snapshot(hand: str, ui_snap: TableUiSnapshot) -> str:
        if len(hand) == 20:
            return "landlord"
        hat = ui_snap.detected_landlord_seat
        if hat == "self":
            return "landlord"
        if hat == "right":
            return "landlord_up"
        if hat == "left":
            return "landlord_down"
        return ""

    def _seat_neighbors(self) -> tuple[str, str]:
        my_pos = self._round.my_position or "landlord"
        idx = SEAT_TURN_CYCLE.index(my_pos)
        return SEAT_TURN_CYCLE[(idx + 1) % 3], SEAT_TURN_CYCLE[(idx + 2) % 3]

    def _infer_rival_move_on_table(
        self,
        my_seat: str,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
        phase: str,
    ) -> tuple[str, str | None]:
        if phase == "my_turn_free" or not ui_snap.has("pass_btn"):
            return "", None

        idx = SEAT_TURN_CYCLE.index(my_seat) if my_seat in SEAT_TURN_CYCLE else 0
        seat_after_me = SEAT_TURN_CYCLE[(idx + 1) % 3]
        seat_before_me = SEAT_TURN_CYCLE[(idx + 2) % 3]

        left_cards = cards_snap.left_played_str
        right_cards = cards_snap.right_played_str

        if left_cards and not ui_snap.has("pass_left"):
            return left_cards, seat_before_me
        if right_cards and not ui_snap.has("pass_right"):
            return right_cards, seat_after_me
        last_seat, last_cards = self._round.last_non_pass_move
        if last_cards and last_seat != my_seat:
            return last_cards, last_seat
        return (left_cards or right_cards), (seat_before_me if left_cards else seat_after_me)

    def _update_passive_round_state(
        self,
        surface: TargetSurface,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
        phase: str,
    ) -> None:
        hand = cards_snap.hand_str
        hand_n = len(hand)

        if self._round.active:
            if hand_n == 0:
                self._round.empty_hand_streak += 1
            else:
                self._round.empty_hand_streak = 0

            outcome = "win" if ui_snap.has("win") else ("lose" if ui_snap.has("lose") else "")
            has_end_button = any(
                ui_snap.has(k) for k in ("quick_start", "continue", "start_game", "good", "reward")
            )
            # Require >= 6 consecutive zero-hand frames + explicit settlement UI so 0.5s bomb/airplane
            # full-screen animations NEVER wipe mid-game memory (`played_by_seat` & `cards_left_by_seat`)!
            round_vanished = (
                self._round.empty_hand_streak >= 6
                and len(cards_snap.bottom_cards) == 0
                and (has_end_button or ui_snap.is_matching)
                and (len(self._round.action_history) > 0 or self._round.already_bid)
            )
            if (outcome and hand_n == 0) or round_vanished:
                final_out = outcome or "unknown"
                saved = self.recorder.finish_episode(outcome=final_out)
                if saved:
                    print(f"\n[Recorder] 本局结束 ({final_out})，实盘轨迹已保存至: {saved}")
                self._round = _RoundTracker()
                return

        prev_n = len(self._round.last_stable_hand)
        started_new_deal = (
            not self._round.active
            or (len(self._round.action_history) >= 2 and prev_n > 0 and hand_n >= prev_n + 4 and hand_n >= 16)
        )
        if hand_n >= 12 and started_new_deal:
            if self._round.active and len(self._round.action_history) >= 2:
                self.recorder.finish_episode(outcome="unknown")
            self._round = _RoundTracker(active=True, initial_hand=hand, last_stable_hand=hand)
            self.recorder.begin_episode(
                platform=self.platform.platform_name,
                surface_title=surface.title or surface.owner,
                run_mode=self.cfg.mode,
                agent_name=self.agent.name,
            )
            print(f"\n[新牌局检测] 当前识别手牌({hand_n}张): {format_pretty_cards(hand)}")

        if not self._round.active:
            return

        if len(cards_snap.bottom_cards) == 3 and len(self._round.bottom_cards) < 3:
            self._round.bottom_cards = cards_snap.bottom_str

        if ui_snap.left_speech == "抢地主" or ui_snap.right_speech == "抢地主":
            self._round.was_stolen = True

        inferred_seat = self._infer_seat_from_snapshot(hand, ui_snap)
        if not inferred_seat and not self._round.my_position and len(self._round.action_history) == 0:
            if cards_snap.right_played_str and is_valid_doudizhu_move(cards_snap.right_played_str):
                inferred_seat = "landlord_up"
            elif cards_snap.left_played_str and is_valid_doudizhu_move(cards_snap.left_played_str):
                inferred_seat = "landlord_down"

        if inferred_seat and self._round.my_position != inferred_seat:
            if not self._round.my_position or inferred_seat == "landlord":
                self._round.my_position = inferred_seat
                if hand_n >= len(self._round.initial_hand):
                    self._round.initial_hand = hand

        if (
            self._round.my_position
            and not self._round.round_initialized_in_recorder
            and phase not in ("bidding", "doubling")
            and (
                len(self._round.bottom_cards) == 3
                or hand_n == 20
                or phase.startswith("my_turn")
                or len(cards_snap.left_played) > 0
                or len(cards_snap.right_played) > 0
            )
        ):
            self._round.round_initialized_in_recorder = True
            self.recorder.log_round_init(
                my_position=self._round.my_position,
                initial_hand=self._round.initial_hand or hand,
                bottom_cards=self._round.bottom_cards,
                double_level=self._round.double_level,
            )
            print(
                f"[对局锁定] 座位: {self._round.my_position} | "
                f"底牌: {format_pretty_cards(self._round.bottom_cards) if self._round.bottom_cards else '未亮/未知'} | "
                f"手牌({hand_n}张): {format_pretty_cards(hand)}"
            )

        if self._round.my_position:
            seat_after_me, seat_before_me = self._seat_neighbors()
            if ui_snap.right_cards_left is not None:
                self._round.cards_left_by_seat[seat_after_me] = ui_snap.right_cards_left
            if ui_snap.left_cards_left is not None:
                self._round.cards_left_by_seat[seat_before_me] = ui_snap.left_cards_left

            self._observe_passive_zone("right", seat_after_me, cards_snap.right_played_str, ui_snap.has("pass_right"), hand)
            self._observe_passive_zone("left", seat_before_me, cards_snap.left_played_str, ui_snap.has("pass_left"), hand)

            if self.cfg.mode != "auto" or self._in_human_takeover:
                self._observe_passive_human_self_move(cards_snap, ui_snap, hand)

        if hand_n > 0:
            self._round.last_stable_hand = hand

    def _observe_passive_zone(
        self,
        zone_key: str,
        seat: str,
        zone_cards: str,
        has_pass: bool,
        current_hand: str,
    ) -> None:
        if has_pass:
            if self._round.last_zone_seen[zone_key] != "PASS":
                self._round.last_zone_seen[zone_key] = "PASS"
                self._round.zone_candidate[zone_key] = ("", 0)
                self._record_observed_move(seat, "", actor="opponent", hand_before=current_hand)
            return

        if not zone_cards:
            self._round.last_zone_seen[zone_key] = ""
            self._round.zone_candidate[zone_key] = ("", 0)
            return

        if zone_cards == self._round.last_zone_seen[zone_key] or not is_valid_doudizhu_move(zone_cards):
            return

        cand_str, streak = self._round.zone_candidate[zone_key]
        streak = streak + 1 if zone_cards == cand_str else 1
        self._round.zone_candidate[zone_key] = (zone_cards, streak)

        if streak >= self.cfg.confirm_frames:
            self._round.last_zone_seen[zone_key] = zone_cards
            self._record_observed_move(seat, zone_cards, actor="opponent", hand_before=current_hand)

    def _observe_passive_human_self_move(
        self,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
        current_hand: str,
    ) -> None:
        my_pos = self._round.my_position
        if not my_pos:
            return
        if ui_snap.has("pass_self"):
            if self._round.last_zone_seen["self"] != "PASS":
                self._round.last_zone_seen["self"] = "PASS"
                self._record_observed_move(my_pos, "", actor="self_human", hand_before=current_hand)
            return

        self_cards = cards_snap.self_played_str
        if self_cards and self_cards != self._round.last_zone_seen["self"] and is_valid_doudizhu_move(self_cards):
            cand_str, streak = self._round.zone_candidate["self"]
            streak = streak + 1 if self_cards == cand_str else 1
            self._round.zone_candidate["self"] = (self_cards, streak)
            if streak >= self.cfg.confirm_frames:
                prev_h = self._round.last_stable_hand or current_hand
                self._round.last_zone_seen["self"] = self_cards
                self._record_observed_move(my_pos, self_cards, actor="self_human", hand_before=prev_h)
                print(f"    [记录玩家接管出牌] {format_pretty_cards(self_cards)} -> 剩余({len(current_hand)}张)")
        elif not self_cards:
            self._round.last_zone_seen["self"] = ""
            self._round.zone_candidate["self"] = ("", 0)

    def _record_observed_move(
        self,
        seat: str,
        cards: str,
        actor: str,
        hand_before: str,
        score: float | None = None,
        cands: list[tuple[str, float]] | None = None,
    ) -> None:
        if self._round.action_history and self._round.action_history[-1] == (seat, cards):
            return
        self._round.action_history.append((seat, cards))
        if cards:
            self._round.played_by_seat[seat] = self._round.played_by_seat.get(seat, "") + cards
            self._round.last_non_pass_move = (seat, cards)
        self.recorder.log_move(
            seat=seat,
            actor=actor,
            cards=cards,
            my_hand_before=hand_before,
            predicted_score=score,
            top_candidates=cands,
            timestamp=time.time(),
        )

    def _handle_lobby_and_modals_anti_stuck(
        self,
        surface: TargetSurface,
        frame: CapturedSurfaceFrame,
        ui_snap: TableUiSnapshot,
        human_state: HumanInputState,
    ) -> None:
        """Click foreground popups / continue buttons with humanized pause AND anti-stuck escalation."""
        cur_thumb = _frame_thumb(frame.bgr_image)
        if _thumb_diff(cur_thumb, self._stuck_thumb) >= 3.2:
            # Screen changed! Reset stuck counter
            self._stuck_key = ""
            self._stuck_count = 0

        candidate_keys: list[str] = ["good", "reject_ad_btn", "reward", "zhidao", "sure", "tuijian", "chacha"]
        if self.cfg.continuous_games:
            candidate_keys.extend(["quick_start", "continue", "start_game"])

        available = [k for k in candidate_keys if ui_snap.has(k)]

        # If a specific button didn't change the screen after 2 clicks, skip it and look for foreground modal pills!
        chosen_key = ""
        for k in available:
            if k == self._stuck_key and self._stuck_count >= 2:
                continue
            chosen_key = k
            break

        if not self._sleep_interruptible(surface, self.humanizer.turn_think_delay("lobby")):
            return

        if chosen_key:
            force_act = (chosen_key == self._stuck_key and self._stuck_count == 1)
            if self._click_ui_humanized(
                surface, ui_snap, chosen_key, human_state, bgr_frame=frame.bgr_image, force_activate=force_act
            ):
                self._mark_action("lobby")
                if chosen_key == self._stuck_key:
                    self._stuck_count += 1
                else:
                    self._stuck_key = chosen_key
                    self._stuck_count = 1
                self._stuck_thumb = cur_thumb
                print(f"[界面导航] 拟人点击: {chosen_key}")
            return

        # Fallback: An unknown foreground modal pill is blocking a dimmed background button (or unknown seasonal dialog)!
        if ui_snap.foreground_modal_pills and self._stuck_count < 4:
            pill_box = ui_snap.foreground_modal_pills[0]
            jx, jy = self.humanizer.sample_box_point(pill_box)
            if self._dispatch_humanized_click(
                surface, jx, jy, human_state=human_state, force_activate=True, verify_effect_on_frame=frame.bgr_image
            ):
                self._mark_action("lobby")
                self._stuck_count += 1
                self._stuck_thumb = cur_thumb
                print("[弹窗脱困] 检测到前景高亮弹窗胶囊按钮，已自动点击关闭。")

    def step_once(self, surface: TargetSurface) -> StepTelemetry:
        frame, cards_snap, ui_snap, human_state, perceive_ms = self.perceive(surface)
        surface = frame.surface
        hand = cards_snap.hand_str
        phase = ui_snap.classify_phase(hand_count=len(cards_snap.hand_slots))

        self._update_passive_round_state(surface, cards_snap, ui_snap, phase)
        can_click, actuation_state = self._evaluate_actuation_gate(human_state, ui_snap)
        ai_rec = ""

        # --- Situation 1: Trusteeship ("取消托管") ---
        if phase == "tuoguan":
            ai_rec = "检测到托管状态"
            if can_click and self.cfg.auto_cancel_tuoguan and self._cooldown_ready("tuoguan", 1.1):
                if self._sleep_interruptible(surface, self.humanizer.turn_think_delay("my_turn_yaobuqi")):
                    if self._click_ui_humanized(surface, ui_snap, "tuoguan", human_state, bgr_frame=frame.bgr_image):
                        self._mark_action("tuoguan")
                        print("[状态恢复] 自动点击『取消托管』，由 AI 接管出牌。")

        # --- Situation 2: Lobby / Foreground Modals / Settlement ---
        elif phase == "lobby_or_settlement":
            if can_click and self._cooldown_ready("lobby", 0.95):
                self._handle_lobby_and_modals_anti_stuck(surface, frame, ui_snap, human_state)

        # --- Situation 3: Bidding / Stealing / 1-2-3 Score Calling ---
        elif phase == "bidding" and len(hand) >= 13:
            is_steal = ui_snap.has("qiangdizhu_btn") and not ui_snap.has("jiaodizhu_btn")
            dec = self.agent.decide_bid(hand, is_steal=is_steal, already_bid_once=self._round.already_bid)
            is_score_mode = ui_snap.has("bid_1_btn") or ui_snap.has("bid_2_btn") or ui_snap.has("bid_3_btn")
            if is_score_mode:
                act_label = f"{dec.recommended_score_level}分" if dec.recommended_score_level > 0 else "不叫"
            else:
                act_label = ("抢地主" if is_steal else "叫地主") if dec.should_bid else ("不抢" if is_steal else "不叫")
            ai_rec = f"{act_label} ({dec.bid_score:.2f})"

            sig = f"bid:{is_steal}:{hand}"
            if self._round.last_advise_signature != sig:
                self._round.last_advise_signature = sig
                print(f"[叫牌决策] 手牌({len(hand)}): {format_pretty_cards(hand)} -> 建议: {act_label} ({dec.reason})")

            if can_click and self._cooldown_ready("bidding", 1.0):
                think_s = self.humanizer.turn_think_delay(
                    "bidding", is_first_action_of_round=(self._round.my_actions_count == 0)
                )
                if self._sleep_interruptible(surface, think_s):
                    clicked = False
                    if is_score_mode:
                        target_map = {3: "bid_3_btn", 2: "bid_2_btn", 1: "bid_1_btn"}
                        for lvl in range(dec.recommended_score_level, 0, -1):
                            bkey = target_map.get(lvl, "")
                            if bkey and self._click_ui_humanized(surface, ui_snap, bkey, human_state, bgr_frame=frame.bgr_image):
                                clicked = True
                                break
                        if not clicked:
                            clicked = self._click_ui_humanized(surface, ui_snap, "bujiao_btn", human_state, bgr_frame=frame.bgr_image)
                    else:
                        pos_btn = "qiangdizhu_btn" if is_steal else "jiaodizhu_btn"
                        neg_btn = "buqiang_btn" if is_steal else "bujiao_btn"
                        clicked = self._click_ui_humanized(
                            surface, ui_snap, pos_btn if dec.should_bid else neg_btn, human_state, bgr_frame=frame.bgr_image
                        )
                    if clicked:
                        self._mark_action("bidding")
                        self._round.my_actions_count += 1
                        self.recorder.log_bid("steal" if is_steal else "bid", hand, dec.should_bid, dec.bid_score)
                        self._round.already_bid = self._round.already_bid or dec.should_bid
                        self._round.was_stolen = self._round.was_stolen or is_steal

        # --- Situation 4: Doubling ("不加倍 / 加倍 / 超级加倍") ---
        elif phase == "doubling" and len(hand) >= 15:
            seat_guess = self._round.my_position or ("landlord" if len(hand) == 20 else "landlord_up")
            d_dec = self.agent.decide_double(
                hand,
                self._round.bottom_cards or cards_snap.bottom_str,
                seat_guess,
                was_stolen=self._round.was_stolen,
            )
            lbl = {4: "超级加倍", 2: "加倍", 0: "不加倍"}[d_dec.level]
            ai_rec = f"{lbl} ({d_dec.predicted_score:.2f})"

            sig = f"double:{hand}"
            if self._round.last_advise_signature != sig:
                self._round.last_advise_signature = sig
                print(f"[加倍决策] 手牌({len(hand)}) -> 建议: {lbl} ({d_dec.reason})")

            if can_click and self._cooldown_ready("doubling", 1.0):
                think_s = self.humanizer.turn_think_delay("doubling")
                if self._sleep_interruptible(surface, think_s):
                    clicked = False
                    if d_dec.level == 4 and ui_snap.has("chaojijiabei_btn"):
                        clicked = self._click_ui_humanized(surface, ui_snap, "chaojijiabei_btn", human_state, bgr_frame=frame.bgr_image)
                    elif d_dec.level >= 2 and ui_snap.has("jiabei_btn"):
                        clicked = self._click_ui_humanized(surface, ui_snap, "jiabei_btn", human_state, bgr_frame=frame.bgr_image)
                    else:
                        clicked = self._click_ui_humanized(surface, ui_snap, "bujiabei_btn", human_state, bgr_frame=frame.bgr_image)
                    if clicked:
                        self._mark_action("doubling")
                        self._round.my_actions_count += 1
                        self._round.double_level = d_dec.level

        # --- Situation 5: Our Turn — "要不起" only ---
        elif phase == "my_turn_yaobuqi":
            ai_rec = "要不起(Pass)"
            if can_click and self._cooldown_ready("play", 0.55):
                if self._sleep_interruptible(surface, self.humanizer.turn_think_delay("my_turn_yaobuqi")):
                    if self._click_ui_humanized(surface, ui_snap, "yaobuqi", human_state, bgr_frame=frame.bgr_image) or self._click_ui_humanized(
                        surface, ui_snap, "pass_btn", human_state, bgr_frame=frame.bgr_image
                    ):
                        self._mark_action("play")
                        self._round.my_actions_count += 1
                        my_pos = self._round.my_position or "landlord_down"
                        self._record_observed_move(my_pos, "", actor="self_agent", hand_before=hand)
                        print("[我方回合] 桌面无管牌可能 -> 点击『要不起』")

        # --- Situation 6: Our Turn — Free Lead or Follow ---
        elif phase in ("my_turn_free", "my_turn_follow") and len(hand) >= 1:
            # If follow turn just started and left neighbor has neither landed cards nor '不出', wait 180ms for fly-in animation!
            if (
                phase == "my_turn_follow"
                and not cards_snap.left_played_str
                and not ui_snap.has("pass_left")
            ):
                time.sleep(0.18)
                frame, cards_snap, ui_snap, human_state, perceive_ms = self.perceive(surface, allow_ocr_cache=False)
                hand = cards_snap.hand_str
                phase = ui_snap.classify_phase(hand_count=len(cards_snap.hand_slots))
                self._update_passive_round_state(surface, cards_snap, ui_snap, phase)
                can_click, actuation_state = self._evaluate_actuation_gate(human_state, ui_snap)
                if phase not in ("my_turn_free", "my_turn_follow") or not hand:
                    telem = StepTelemetry(
                        frame=frame, cards=cards_snap, ui=ui_snap, human=human_state,
                        phase=phase, actuation_state=actuation_state,
                        my_position=self._round.my_position, ai_recommendation="", perceive_ms=perceive_ms,
                    )
                    self.last_telemetry = telem
                    return telem

            my_pos = self._round.my_position or self._infer_seat_from_snapshot(hand, ui_snap) or (
                "landlord"
                if (len(hand) > 17 or (phase == "my_turn_free" and len(self._round.action_history) == 0 and len(hand) == 20))
                else "landlord_down"
            )
            self._round.my_position = my_pos

            rival_cards, rival_seat = self._infer_rival_move_on_table(my_pos, cards_snap, ui_snap, phase)
            rival_valid = self.agent.sync_turn_state(
                my_position=my_pos,
                my_hand_cards=hand,
                bottom_cards=self._round.bottom_cards or cards_snap.bottom_str,
                rival_move_cards=rival_cards,
                rival_seat=rival_seat,
                played_by_seat=self._round.played_by_seat,
                action_history=self._round.action_history,
                cards_left_by_seat=self._round.cards_left_by_seat,
            )
            decision = self.agent.decide_play()
            ai_rec = f"{format_pretty_cards(decision.cards)} ({decision.score:.2f})"

            sig = f"play:{phase}:{hand}:{rival_cards}"
            if self._round.last_advise_signature != sig:
                self._round.last_advise_signature = sig
                cands_str = " | ".join(f"{format_pretty_cards(c)}={s:.2f}" for c, s in decision.top_candidates[:3])
                lead_tag = "自由首出" if phase == "my_turn_free" else f"管牌[{format_pretty_cards(rival_cards)}]"
                print(
                    f"\n>>> [我方回合 ({my_pos} | {lead_tag})] 手牌({len(hand)}): {format_pretty_cards(hand)}\n"
                    f"    AI 推荐: {format_pretty_cards(decision.cards)} (评分 {decision.score:.2f}) | 候选: {cands_str}"
                )

            if can_click and self._cooldown_ready("play", 0.45):
                self._execute_play_action_humanized(
                    surface=surface,
                    frame=frame,
                    human_state=human_state,
                    my_pos=my_pos,
                    hand_before=hand,
                    cards_snap=cards_snap,
                    ui_snap=ui_snap,
                    phase=phase,
                    decision_cards=decision.cards,
                    decision_score=decision.score,
                    top_candidates=decision.top_candidates[:5],
                    rival_valid=rival_valid,
                )

        telem = StepTelemetry(
            frame=frame,
            cards=cards_snap,
            ui=ui_snap,
            human=human_state,
            phase=phase,
            actuation_state=actuation_state,
            my_position=self._round.my_position,
            ai_recommendation=ai_rec,
            perceive_ms=perceive_ms,
        )
        self.last_telemetry = telem
        return telem

    @staticmethod
    def _index_hand_slots(slots: list[HandCardSlot]) -> list[tuple[tuple[str, int], HandCardSlot]]:
        """Assign each physical card slot a stable `(rank, copy_index_left_to_right)` identity."""
        counts: dict[str, int] = {}
        out: list[tuple[tuple[str, int], HandCardSlot]] = []
        for s in slots:
            idx = counts.get(s.card, 0)
            counts[s.card] = idx + 1
            out.append(((s.card, idx), s))
        return out

    def _select_cards_closed_loop(
        self,
        surface: TargetSurface,
        initial_frame: CapturedSurfaceFrame,
        initial_slots: list[HandCardSlot],
        ui_snap: TableUiSnapshot,
        human_state: HumanInputState,
        decision_cards: str,
    ) -> tuple[bool, list[HandCardSlot], HumanInputState, np.ndarray]:
        """Per-click closed-loop card selector resilient to HLDDZ's built-in smart auto-popup (`智能选牌`).

        Why per-click closed-loop:
          In《欢乐斗地主》, clicking a 1st or 2nd card of a straight / consecutive-pair / triple combo often makes
          the client automatically pop up the next card or an entire maximal run. By re-perceiving with fast
          `with_ocr=False` YOLO (~45 ms) after every single card tap, we:
            1. Automatically absorb any target cards the game client already popped up (never double-tapping
               them back down into a broken illegal straight);
            2. Immediately detect and deselect any extra head/tail cards the client over-popped;
            3. Refuse to click '出牌' unless the live popped set strictly matches `Counter(decision_cards)`.
        """
        want = Counter(decision_cards)
        cur_slots = list(initial_slots)
        latest_bgr = initial_frame.bgr_image
        scan_reverse = self.humanizer.choose_card_scan_reverse()

        initial_selected_total = sum(1 for s in cur_slots if s.is_selected)
        max_steps = min(18, max(6, len(decision_cards) + 6))
        did_blank_reset = False
        blink_retries = 0
        unchanged_streak = 0
        last_toggled_sig: tuple[str, int] | None = None
        prev_x: float | None = None

        play_match = ui_snap.get("play_card")
        play_box = play_match.bbox if play_match is not None else (0.615, 0.52, 0.735, 0.61)

        for step_idx in range(max_steps):
            currently_selected = Counter(s.card for s in cur_slots if s.is_selected)
            if currently_selected == want:
                return True, cur_slots, human_state, latest_bgr

            # Single-card play safeguard: if we started from 0 selected cards, tapped our 1 target card once,
            # and the '出牌' pill already lit up bright yellow/orange, accept without risking a double-tap undo.
            if (
                len(decision_cards) == 1
                and step_idx >= 1
                and initial_selected_total == 0
                and sum(currently_selected.values()) == 0
                and self.ui_detector._check_pill_enabled_hsv(latest_bgr, play_box)
            ):
                return True, cur_slots, human_state, latest_bgr

            avail = Counter(s.card for s in cur_slots)
            if want - avail:
                if blink_retries < 2:
                    blink_retries += 1
                    time.sleep(0.12)
                    v_frame, v_cards, _, v_human, _ = self.perceive(surface, with_ocr=False)
                    if self._is_player_taking_over(v_human):
                        return False, cur_slots, v_human, v_frame.bgr_image
                    cur_slots = list(v_cards.hand_slots)
                    latest_bgr = v_frame.bgr_image
                    human_state = v_human
                    continue
                return False, cur_slots, human_state, latest_bgr

            excess = currently_selected - want
            missing = want - currently_selected

            # If >=4 completely unrelated cards are pre-popped, try a 1-tap empty table felt reset once
            if (
                sum(excess.values()) >= 4
                and sum((currently_selected & want).values()) == 0
                and not did_blank_reset
            ):
                did_blank_reset = True
                fx, fy = self.humanizer.sample_neutral_felt_point()
                if not self._dispatch_humanized_click(
                    surface, fx, fy, human_state=human_state, restore_cursor=False
                ):
                    return False, cur_slots, human_state, latest_bgr
                time.sleep(0.16)
                v_frame, v_cards, _, v_human, _ = self.perceive(surface, with_ocr=False)
                if self._is_player_taking_over(v_human):
                    return False, cur_slots, v_human, v_frame.bgr_image
                cur_slots = list(v_cards.hand_slots)
                latest_bgr = v_frame.bgr_image
                human_state = v_human
                continue

            indexed_slots = self._index_hand_slots(cur_slots)
            if scan_reverse:
                indexed_slots = list(reversed(indexed_slots))

            # Always deselect excess cards first (pushing a popped card down never triggers upward smart-popup,
            # and trims any extra cards over-popped by the client's straight auto-complete).
            candidates: list[tuple[tuple[str, int], HandCardSlot]] = []
            if excess:
                candidates = [(sig, s) for sig, s in indexed_slots if s.is_selected and excess[s.card] > 0]
            elif missing:
                candidates = [(sig, s) for sig, s in indexed_slots if (not s.is_selected) and missing[s.card] > 0]

            if not candidates:
                break

            # If the previous tap on `last_toggled_sig` didn't register, retry dead-center with `force_activate`
            chosen_sig, target_slot = candidates[0]
            retrying_same_slot = (chosen_sig == last_toggled_sig and unchanged_streak >= 1)
            if retrying_same_slot:
                cx, cy = target_slot.click_xy
                force_act = True
            else:
                cx, cy = self.humanizer.sample_card_point(target_slot)
                force_act = False

            prev_state_sig = tuple((s.card, s.is_selected) for s in cur_slots)
            prev_target_y1 = target_slot.bbox[1]
            probe_img = latest_bgr if step_idx == 0 else None

            if not self._dispatch_humanized_click(
                surface,
                cx,
                cy,
                human_state=human_state,
                force_activate=force_act,
                restore_cursor=False,
                verify_effect_on_frame=probe_img,
            ):
                return False, cur_slots, human_state, latest_bgr

            prev_x = cx
            last_toggled_sig = chosen_sig

            # Wait for card pop/unpop tween (~120 ms) using humanized cadence floor (0.165..0.22s),
            # then re-perceive with fast non-OCR YOLO (~45 ms) BEFORE choosing the next click!
            settle_s = max(
                0.165,
                min(0.22, self.humanizer.inter_card_delay(prev_x, cx, step_index=step_idx)),
            )
            if not self._sleep_interruptible(surface, settle_s):
                return False, cur_slots, human_state, latest_bgr

            v_frame, verify_cards, _, verify_human, _ = self.perceive(surface, with_ocr=False)
            if self._is_player_taking_over(verify_human):
                return False, cur_slots, verify_human, v_frame.bgr_image

            # Mid-tween guard: if the clicked card shifted halfway (0.0055..0.013), let animation finish 90ms more
            new_indexed = dict(self._index_hand_slots(verify_cards.hand_slots))
            if chosen_sig in new_indexed:
                dy = abs(new_indexed[chosen_sig].bbox[1] - prev_target_y1)
                if (
                    0.0055 <= dy < 0.013
                    and new_indexed[chosen_sig].is_selected == target_slot.is_selected
                ):
                    time.sleep(0.09)
                    v_frame, verify_cards, _, verify_human, _ = self.perceive(surface, with_ocr=False)
                    if self._is_player_taking_over(verify_human):
                        return False, cur_slots, verify_human, v_frame.bgr_image

            cur_slots = list(verify_cards.hand_slots)
            latest_bgr = v_frame.bgr_image
            human_state = verify_human

            new_state_sig = tuple((s.card, s.is_selected) for s in cur_slots)
            if new_state_sig == prev_state_sig:
                unchanged_streak += 1
                if unchanged_streak >= 2:
                    break
            else:
                unchanged_streak = 0

        final_selected = Counter(s.card for s in cur_slots if s.is_selected)
        return (final_selected == want), cur_slots, human_state, latest_bgr

    def _execute_play_action_humanized(
        self,
        surface: TargetSurface,
        frame: CapturedSurfaceFrame,
        human_state: HumanInputState,
        my_pos: str,
        hand_before: str,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
        phase: str,
        decision_cards: str,
        decision_score: float,
        top_candidates: list[tuple[str, float]],
        rival_valid: bool,
    ) -> None:
        """Think naturally, execute closed-loop smart-popup-aware card selection, verify match, and submit."""
        # 1. Realistic human thinking pause before touching cards/buttons
        think_s = self.humanizer.turn_think_delay(
            phase=phase,
            card_count=max(1, len(decision_cards)),
            top_candidates=top_candidates,
            is_first_action_of_round=(self._round.my_actions_count == 0),
        )
        if not self._sleep_interruptible(surface, think_s):
            return

        # Re-check fallback liveness guard on exotic/occluded modes
        if phase == "my_turn_follow" and (not rival_valid or self._round.play_fail_streak >= 3):
            if ui_snap.has("hint_btn") and self._round.play_fail_streak == 3:
                print("    [容错兜底] 点击『提示』调用客户端合法解...")
                if not self._click_ui_humanized(surface, ui_snap, "hint_btn", human_state, bgr_frame=frame.bgr_image):
                    return
                time.sleep(self.humanizer.pre_submit_delay(1))
                _, cs_after, _, h_after, _ = self.perceive(surface, with_ocr=False)
                if cs_after.selected_hand_str and self._click_ui_humanized(surface, ui_snap, "play_card", h_after):
                    self._mark_action("play")
                    self._round.play_fail_streak = 0
                    self._round.my_actions_count += 1
                    self._record_observed_move(my_pos, cs_after.selected_hand_str, actor="self_agent", hand_before=hand_before)
                    return
            if self._click_ui_humanized(surface, ui_snap, "pass_btn", human_state) or self._click_ui_humanized(
                surface, ui_snap, "yaobuqi", human_state
            ):
                self._mark_action("play")
                self._round.play_fail_streak = 0
                self._round.my_actions_count += 1
                self._record_observed_move(my_pos, "", actor="self_agent", hand_before=hand_before)
                print("    [容错兜底] 自动点击『不出』避免超时托管")
            return

        # 2. Case Pass
        if not decision_cards:
            if phase == "my_turn_follow":
                if self._click_ui_humanized(surface, ui_snap, "pass_btn", human_state, bgr_frame=frame.bgr_image) or self._click_ui_humanized(
                    surface, ui_snap, "yaobuqi", human_state, bgr_frame=frame.bgr_image
                ):
                    self._mark_action("play")
                    self._round.play_fail_streak = 0
                    self._round.my_actions_count += 1
                    self._round.last_zone_seen["self"] = "PASS"
                    self._record_observed_move(
                        my_pos, "", actor="self_agent", hand_before=hand_before,
                        score=decision_score, cands=top_candidates,
                    )
                    print("    [已执行]: 不出(Pass)")
                return
            decision_cards = hand_before[-1]

        # 3. Closed-Loop Smart-Popup-Aware Card Selection (re-checks YOLO after every tap!)
        matched, cur_slots, human_state, _ = self._select_cards_closed_loop(
            surface=surface,
            initial_frame=frame,
            initial_slots=cards_snap.hand_slots,
            ui_snap=ui_snap,
            human_state=human_state,
            decision_cards=decision_cards,
        )

        # 4. Strict Pre-Submit Gate: NEVER click "出牌" when popped cards don't match `decision_cards`!
        if not matched:
            self._round.play_fail_streak += 1
            popped_now = "".join(s.card for s in cur_slots if s.is_selected)
            if popped_now:
                fx, fy = self.humanizer.sample_neutral_felt_point()
                self._dispatch_humanized_click(
                    surface, fx, fy, human_state=human_state, restore_cursor=True
                )
            print(
                f"    [选牌校验未通过] 目标={format_pretty_cards(decision_cards)} "
                f"当前弹起={format_pretty_cards(popped_now) if popped_now else '无'}，已拦截非法出牌并准备重选"
            )
            return

        # 5. Click "出牌" with jittered button interior point & restore cursor back if user was outside!
        play_match = ui_snap.get("play_card")
        if play_match is not None:
            px, py = self.humanizer.sample_box_point(play_match.bbox)
        else:
            nom_x = 0.675 if phase == "my_turn_follow" else 0.50
            px, py = self.humanizer.sample_fallback_point(nom_x, 0.565)

        if not self._dispatch_humanized_click(
            surface,
            px,
            py,
            human_state=human_state,
            force_activate=(self._round.play_fail_streak >= 1),
            restore_cursor=True,
        ):
            return

        self._mark_action("play")
        time.sleep(0.15)
        _, after_cards, after_ui, _, _ = self.perceive(surface, with_ocr=self.cfg.use_system_ocr, allow_ocr_cache=False)
        hand_after = after_cards.hand_str
        still_my_turn = after_ui.has("play_card") and len(hand_after) >= len(hand_before)

        if still_my_turn:
            self._round.play_fail_streak += 1
        else:
            self._round.play_fail_streak = 0
            self._round.my_actions_count += 1
            self._round.last_zone_seen["self"] = decision_cards
            self._record_observed_move(
                my_pos,
                decision_cards,
                actor="self_agent",
                hand_before=hand_before,
                score=decision_score,
                cands=top_candidates,
            )
            print(f"    [已出牌 (思考 {think_s:.2f}s)]: {format_pretty_cards(decision_cards)} -> 剩余({len(hand_after)}张)")
