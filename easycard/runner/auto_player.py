"""Platform-independent, reactive, frame-truth《欢乐斗地主》automation & non-intrusive AI assistant engine.

Key architectural properties:
  1. Event-driven / screen-truth reactive engine (`step_once`): zero fragile blocking turn loops — works
     seamlessly even if started mid-game, after popups/trusteeship, or after manual human intervention.
  2. Sub-100ms fused perception via `PlatformAdapter.capture_and_perceive_native` + ONNX YOLOv11.
  3. Zero-fight Human Takeover: yields immediately whenever physical mouse/keyboard input is active or
     another window covers the game surface, silently tracking human moves and re-syncing automatically
     once human input goes idle.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import time

import cv2

from easycard.agents.base import BaseCardAgent
from easycard.cards import format_pretty_cards, is_valid_doudizhu_move
from easycard.platform.base import (
    CapturedSurfaceFrame,
    HumanInputState,
    PlatformAdapter,
    TargetSurface,
)
from easycard.recorder.trajectory_logger import TrajectoryRecorder
from easycard.vision.ui_detector import (
    HlddzUiDetector,
    TableUiSnapshot,
    render_diagnostic_image,
)
from easycard.vision.yolo_cards import HandCardSlot, TableCardSnapshot, YoloCardDetector


@dataclass
class RunnerConfig:
    mode: str = "assist"                 # "assist" (watch + advise + record) | "auto" (click + play + record)
    poll_interval: float = 0.08          # Fast active game poll interval (seconds)
    idle_poll_interval: float = 0.22     # Relaxed lobby/idle poll interval (seconds)
    confirm_frames: int = 2              # Consecutive identical readings for passive opponent move logging
    use_system_ocr: bool = True          # Enable fused OS native OCR (fast ~20ms in persistent bridge)
    capture_max_width: int = 1536        # Capture at 1x logical width to avoid 4x Retina pixel overhead
    human_yield_seconds: float = 4.0     # Pause bot clicks for N seconds after any physical human mouse/key input
    continuous_games: bool = True        # Auto-click 再来一局 / 继续游戏 between rounds in auto mode
    auto_cancel_tuoguan: bool = True     # Auto-cancel timeout trusteeship (取消托管) when AI is in control
    save_debug_dir: Path | None = None


SEAT_TURN_CYCLE: tuple[str, ...] = ("landlord", "landlord_down", "landlord_up")


@dataclass
class _RoundTracker:
    """Live screen-reconciled round memory supporting mid-game attachment & human takeover."""

    active: bool = False
    round_initialized_in_recorder: bool = False
    my_position: str = ""                # "" until resolved -> "landlord" | "landlord_down" | "landlord_up"
    initial_hand: str = ""
    last_stable_hand: str = ""
    bottom_cards: str = ""
    already_bid: bool = False
    was_stolen: bool = False
    double_level: int = 0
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
    last_non_pass_move: tuple[str, str] = ("", "")   # (seat, cards)
    play_fail_streak: int = 0
    last_advise_signature: str = ""


@dataclass
class StepTelemetry:
    """Telemetry snapshot produced by one reactive `step_once()` cycle."""

    frame: CapturedSurfaceFrame
    cards: TableCardSnapshot
    ui: TableUiSnapshot
    human: HumanInputState
    phase: str
    actuation_state: str                 # "auto_active" | "human_takeover" | "window_occluded" | "exit_dialog" | "assist"
    my_position: str
    ai_recommendation: str
    perceive_ms: float


class HlddzAutomationRunner:
    """OS-agnostic reactive HLDDZ engine connecting `PlatformAdapter`, `Vision`, `Agent`, and `Recorder`."""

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

        self._round = _RoundTracker()
        self._last_action_ts: dict[str, float] = {}
        self._in_human_takeover: bool = False
        self._was_occluded: bool = False
        self.last_telemetry: StepTelemetry | None = None

    def perceive(
        self,
        surface: TargetSurface,
        with_ocr: bool | None = None,
    ) -> tuple[CapturedSurfaceFrame, TableCardSnapshot, TableUiSnapshot, HumanInputState, float]:
        t0 = time.perf_counter()
        use_ocr = self.cfg.use_system_ocr if with_ocr is None else with_ocr
        frame, ocr_spans, human_state = self.platform.capture_and_perceive_native(
            surface,
            with_ocr=use_ocr,
            max_width=self.cfg.capture_max_width,
        )
        cards_snap = self.card_detector.analyze_table(frame.bgr_image)
        ui_snap = self.ui_detector.detect_ui(frame.bgr_image, ocr_spans=ocr_spans)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return frame, cards_snap, ui_snap, human_state, total_ms

    def inspect_once(self, surface: TargetSurface, out_image_path: str | Path) -> dict[str, object]:
        """Capture one live frame, run full perception + AI evaluation if applicable, and save annotated PNG."""
        frame, cards_snap, ui_snap, human_state, total_ms = self.perceive(surface)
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
            "human_idle_s": round(human_state.idle_seconds, 2),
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
            f"[EasyCardAI] 模式: {self.cfg.mode.upper()} | 决策模型: {self.agent.name} | "
            f"人工接管避让: {self.cfg.human_yield_seconds:.1f}s | 按 Ctrl+C 安全退出\n"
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
        now = time.monotonic()
        last = self._last_action_ts.get(action_group, 0.0)
        return (now - last) >= min_gap

    def _mark_action(self, action_group: str) -> None:
        self._last_action_ts[action_group] = time.monotonic()

    def _evaluate_actuation_gate(self, human: HumanInputState, ui: TableUiSnapshot) -> tuple[bool, str]:
        """Decide whether automated mouse clicks are permitted on this tick without fighting the user."""
        if self.cfg.mode != "auto":
            return False, "assist"
        if ui.has_exit_dialog:
            return False, "exit_dialog"

        human_busy = (human.mouse_buttons_down != 0) or (human.idle_seconds < self.cfg.human_yield_seconds)
        if human_busy:
            if not self._in_human_takeover:
                self._in_human_takeover = True
                print(
                    f"\n[人工接管] 检测到鼠标/键盘操作，AI 已立即让出鼠标控制权 "
                    f"(停止操作 {self.cfg.human_yield_seconds:.1f}s 后自动无缝续接)..."
                )
            return False, "human_takeover"

        if self._in_human_takeover:
            self._in_human_takeover = False
            print("[AI 续接] 人工输入已空闲，已根据当前实时牌面重新同步并恢复自动对弈。")

        if human.surface_occluded:
            if not self._was_occluded:
                self._was_occluded = True
                print("[后台避让] 游戏窗口当前被其他窗口遮挡，暂停点击以免干扰前台工作。")
            return False, "window_occluded"

        if self._was_occluded:
            self._was_occluded = False
            print("[窗口恢复] 游戏窗口已回到可见状态，恢复自动控制。")

        return True, "auto_active"

    def _safe_click(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        activate: bool = False,
    ) -> bool:
        sx, sy = self.platform.click_normalized(
            surface,
            norm_x,
            norm_y,
            activate=activate,
            double_click=False,
            restore_cursor=True,
            abort_if_human_active_within=0.45,
        )
        if sx < 0 or sy < 0:
            if not self._in_human_takeover:
                self._in_human_takeover = True
                print("\n[人工接管] 点击瞬间检测到鼠标移动，已即时取消点击并让出控制权。")
            return False
        return True

    def _click_ui(self, surface: TargetSurface, ui_snap: TableUiSnapshot, key: str) -> bool:
        match = ui_snap.get(key)
        if match is None:
            return False
        cx, cy = match.center
        return self._safe_click(surface, cx, cy)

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
        seat_after_me = SEAT_TURN_CYCLE[(idx + 1) % 3]    # Always on my RIGHT
        seat_before_me = SEAT_TURN_CYCLE[(idx + 2) % 3]   # Always on my LEFT
        return seat_after_me, seat_before_me

    def _infer_rival_move_on_table(
        self,
        my_seat: str,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
        phase: str,
    ) -> tuple[str, str | None]:
        """Determine the exact rival card combination we must beat right now from screen truth."""
        if phase == "my_turn_free" or not ui_snap.has("pass_btn"):
            return "", None

        idx = SEAT_TURN_CYCLE.index(my_seat) if my_seat in SEAT_TURN_CYCLE else 0
        seat_after_me = SEAT_TURN_CYCLE[(idx + 1) % 3]    # Right player
        seat_before_me = SEAT_TURN_CYCLE[(idx + 2) % 3]   # Left player

        left_cards = cards_snap.left_played_str
        right_cards = cards_snap.right_played_str

        # Left player acted immediately before us; if left didn't pass and has cards on table, we must beat left!
        if left_cards and not ui_snap.has("pass_left"):
            return left_cards, seat_before_me
        # Otherwise if left passed (or has no cards) and right has cards on table, we must beat right!
        if right_cards and not ui_snap.has("pass_right"):
            return right_cards, seat_after_me
        # Fallback to last passively tracked non-pass opponent move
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
        """Continuously update round lifecycle, seat, bottom cards, opponent counts, and played history."""
        hand = cards_snap.hand_str
        hand_n = len(hand)

        # 1. Detect end-of-round settlement
        if self._round.active:
            outcome = "win" if ui_snap.has("win") else ("lose" if ui_snap.has("lose") else "")
            round_vanished = (
                hand_n == 0
                and len(cards_snap.bottom_cards) == 0
                and phase in ("lobby_or_settlement", "matching")
                and (len(self._round.action_history) > 0 or self._round.already_bid)
            )
            if outcome or round_vanished:
                final_out = outcome or "unknown"
                saved = self.recorder.finish_episode(outcome=final_out)
                if saved:
                    print(f"\n[Recorder] 本局结束 ({final_out})，实盘轨迹已保存至: {saved}")
                self._round = _RoundTracker()
                return

        # 2. Detect new round deal (hand appears >= 12 cards or jumps upward significantly on a fresh deal)
        prev_n = len(self._round.last_stable_hand)
        if hand_n >= 12 and (not self._round.active or (prev_n > 0 and hand_n >= prev_n + 4 and hand_n >= 17)):
            # Note: landlord receiving 3 bottom cards jumps 17 -> 20 (+3), whereas a brand-new deal jumps e.g. 4 -> 17 (+13)
            if self._round.active and prev_n > 0 and hand_n >= prev_n + 4:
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

        # 3. Lock in 3 bottom cards as soon as visible
        if len(cards_snap.bottom_cards) == 3 and len(self._round.bottom_cards) < 3:
            self._round.bottom_cards = cards_snap.bottom_str

        # 4. Track steal flag from opponent speech bubbles
        if ui_snap.left_speech == "抢地主" or ui_snap.right_speech == "抢地主":
            self._round.was_stolen = True

        # 5. Resolve or refine our seat (`landlord`, `landlord_down`, `landlord_up`)
        inferred_seat = self._infer_seat_from_snapshot(hand, ui_snap)
        if not inferred_seat and not self._round.my_position and len(self._round.action_history) == 0:
            # First move on table before anyone else has played belongs to the Landlord!
            if cards_snap.right_played_str and is_valid_doudizhu_move(cards_snap.right_played_str):
                inferred_seat = "landlord_up"
            elif cards_snap.left_played_str and is_valid_doudizhu_move(cards_snap.left_played_str):
                inferred_seat = "landlord_down"

        if inferred_seat and self._round.my_position != inferred_seat:
            # Allow upgrading farmer -> landlord when 17 cards become 20 cards after winning bid
            if not self._round.my_position or inferred_seat == "landlord":
                self._round.my_position = inferred_seat
                if hand_n >= len(self._round.initial_hand):
                    self._round.initial_hand = hand

        if (
            self._round.my_position
            and not self._round.round_initialized_in_recorder
            and phase not in ("bidding", "doubling")
            and (len(self._round.bottom_cards) == 3 or hand_n == 20 or phase.startswith("my_turn") or len(cards_snap.left_played) > 0 or len(cards_snap.right_played) > 0)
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

        # 6. Update opponent remaining card counts from blue badges
        if self._round.my_position:
            seat_after_me, seat_before_me = self._seat_neighbors()
            if ui_snap.right_cards_left is not None:
                self._round.cards_left_by_seat[seat_after_me] = ui_snap.right_cards_left
            if ui_snap.left_cards_left is not None:
                self._round.cards_left_by_seat[seat_before_me] = ui_snap.left_cards_left

            # 7. Passively observe new opponent & human-self moves on table
            self._observe_passive_zone("right", seat_after_me, cards_snap.right_played_str, ui_snap.has("pass_right"), hand)
            self._observe_passive_zone("left", seat_before_me, cards_snap.left_played_str, ui_snap.has("pass_left"), hand)

            # Detect manual human play when in assist mode or human takeover!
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
        if zone_cards == cand_str:
            streak += 1
        else:
            cand_str, streak = zone_cards, 1
        self._round.zone_candidate[zone_key] = (cand_str, streak)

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
                print(f"    [记录真人出牌] {format_pretty_cards(self_cards)} -> 剩余({len(current_hand)}张)")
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
        # Avoid duplicate consecutive identical log entries for the same seat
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

    def step_once(self, surface: TargetSurface) -> StepTelemetry:
        """Execute one complete reactive perception -> sync -> advise -> (non-fighting) actuation tick."""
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
            if can_click and self.cfg.auto_cancel_tuoguan and self._cooldown_ready("tuoguan", 1.0):
                if self._click_ui(surface, ui_snap, "tuoguan"):
                    self._mark_action("tuoguan")
                    print("[状态恢复] 自动点击『取消托管』，由 AI 接管出牌。")

        # --- Situation 2: Lobby / Settlement / Safe Popups ---
        elif phase == "lobby_or_settlement":
            if can_click and self._cooldown_ready("lobby", 0.85):
                clicked_key = ""
                for popup_key in ("reject_ad_btn", "reward", "zhidao", "sure", "good", "tuijian", "chacha"):
                    if self._click_ui(surface, ui_snap, popup_key):
                        clicked_key = popup_key
                        break
                if not clicked_key and self.cfg.continuous_games:
                    for start_key in ("quick_start", "continue", "start_game"):
                        if self._click_ui(surface, ui_snap, start_key):
                            clicked_key = start_key
                            break
                if clicked_key:
                    self._mark_action("lobby")
                    print(f"[界面导航] 自动点击: {clicked_key}")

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

            if can_click and self._cooldown_ready("bidding", 0.90):
                clicked = False
                if is_score_mode:
                    target_map = {3: "bid_3_btn", 2: "bid_2_btn", 1: "bid_1_btn"}
                    for lvl in range(dec.recommended_score_level, 0, -1):
                        bkey = target_map.get(lvl, "")
                        if bkey and self._click_ui(surface, ui_snap, bkey):
                            clicked = True
                            break
                    if not clicked:
                        clicked = self._click_ui(surface, ui_snap, "bujiao_btn")
                else:
                    pos_btn = "qiangdizhu_btn" if is_steal else "jiaodizhu_btn"
                    neg_btn = "buqiang_btn" if is_steal else "bujiao_btn"
                    clicked = self._click_ui(surface, ui_snap, pos_btn if dec.should_bid else neg_btn)
                if clicked:
                    self._mark_action("bidding")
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

            if can_click and self._cooldown_ready("doubling", 0.90):
                clicked = False
                if d_dec.level == 4 and ui_snap.has("chaojijiabei_btn"):
                    clicked = self._click_ui(surface, ui_snap, "chaojijiabei_btn")
                elif d_dec.level >= 2 and ui_snap.has("jiabei_btn"):
                    clicked = self._click_ui(surface, ui_snap, "jiabei_btn")
                else:
                    clicked = self._click_ui(surface, ui_snap, "bujiabei_btn")
                if clicked:
                    self._mark_action("doubling")
                    self._round.double_level = d_dec.level

        # --- Situation 5: Our Turn — "要不起" only ---
        elif phase == "my_turn_yaobuqi":
            ai_rec = "要不起(Pass)"
            if can_click and self._cooldown_ready("play", 0.45):
                if self._click_ui(surface, ui_snap, "yaobuqi") or self._click_ui(surface, ui_snap, "pass_btn"):
                    self._mark_action("play")
                    my_pos = self._round.my_position or "landlord_down"
                    self._record_observed_move(my_pos, "", actor="self_agent", hand_before=hand)
                    print("[我方回合] 桌面无管牌可能 -> 秒点『要不起』")

        # --- Situation 6: Our Turn — Free Lead ("出牌") or Follow ("不出" + "出牌") ---
        elif phase in ("my_turn_free", "my_turn_follow") and len(hand) >= 1:
            my_pos = self._round.my_position or self._infer_seat_from_snapshot(hand, ui_snap) or (
                "landlord" if (len(hand) > 17 or (phase == "my_turn_free" and len(self._round.action_history) == 0 and len(hand) == 20)) else "landlord_down"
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
                cands_str = " | ".join(
                    f"{format_pretty_cards(c)}={s:.2f}" for c, s in decision.top_candidates[:3]
                )
                lead_tag = "自由首出" if phase == "my_turn_free" else f"管牌[{format_pretty_cards(rival_cards)}]"
                print(
                    f"\n>>> [我方回合 ({my_pos} | {lead_tag})] 手牌({len(hand)}): {format_pretty_cards(hand)}\n"
                    f"    AI 推荐: {format_pretty_cards(decision.cards)} (评分 {decision.score:.2f}) | 候选: {cands_str}"
                )

            if can_click and self._cooldown_ready("play", 0.38):
                self._execute_play_action_fast(
                    surface=surface,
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

    def _execute_play_action_fast(
        self,
        surface: TargetSurface,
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
        """Select target cards rapidly, verify pop-up state with a lightweight non-OCR capture, and click Play/Pass."""
        # Fallback liveness guard: if previous 2 attempts couldn't play (e.g. Laizi wildcard move or misread rival straight)
        if phase == "my_turn_follow" and (not rival_valid or self._round.play_fail_streak >= 2):
            if ui_snap.has("hint_btn") and self._round.play_fail_streak == 2:
                print("    [容错兜底] 牌型受限或特殊玩法，点击『提示』调用客户端合法解...")
                if not self._click_ui(surface, ui_snap, "hint_btn"):
                    return
                time.sleep(0.12)
                _, cs_after, us_after, _, _ = self.perceive(surface, with_ocr=False)
                if cs_after.selected_hand_str and self._click_ui(surface, ui_snap, "play_card"):
                    self._mark_action("play")
                    self._round.play_fail_streak = 0
                    self._record_observed_move(my_pos, cs_after.selected_hand_str, actor="self_agent", hand_before=hand_before)
                    return
            # Otherwise pass cleanly so we never stall into timeout trusteeship
            if self._click_ui(surface, ui_snap, "pass_btn") or self._click_ui(surface, ui_snap, "yaobuqi"):
                self._mark_action("play")
                self._round.play_fail_streak = 0
                self._record_observed_move(my_pos, "", actor="self_agent", hand_before=hand_before)
                print("    [容错兜底] 自动点击『不出』避免超时托管")
            return

        # Case 1: Pass
        if not decision_cards:
            if phase == "my_turn_follow":
                if self._click_ui(surface, ui_snap, "pass_btn") or self._click_ui(surface, ui_snap, "yaobuqi"):
                    self._mark_action("play")
                    self._round.play_fail_streak = 0
                    self._round.last_zone_seen["self"] = "PASS"
                    self._record_observed_move(
                        my_pos, "", actor="self_agent", hand_before=hand_before,
                        score=decision_score, cands=top_candidates,
                    )
                    print("    [已执行]: 不出(Pass)")
                return
            # In free lead we CANNOT pass; pick lowest single card in hand if model returned empty
            decision_cards = hand_before[-1]

        # Case 2: Toggle hand cards to match `decision_cards`
        want = Counter(decision_cards)
        cur_slots = cards_snap.hand_slots

        for attempt in range(2):
            currently_selected = Counter(s.card for s in cur_slots if s.is_selected)
            if currently_selected == want:
                break

            to_toggle: list[HandCardSlot] = []
            excess = currently_selected - want
            for slot in reversed(cur_slots):
                if slot.is_selected and excess[slot.card] > 0:
                    to_toggle.append(slot)
                    excess[slot.card] -= 1

            missing = want - currently_selected
            for slot in reversed(cur_slots):
                if not slot.is_selected and missing[slot.card] > 0:
                    to_toggle.append(slot)
                    missing[slot.card] -= 1

            if not to_toggle:
                break

            for idx, slot in enumerate(to_toggle):
                if not self._safe_click(surface, slot.click_xy[0], slot.click_xy[1]):
                    return  # Human took over mid-selection! Stop immediately.
                if idx + 1 < len(to_toggle):
                    time.sleep(0.036)

            # Fast verification frame (~55ms total without OCR!)
            time.sleep(0.095)
            _, verify_cards, _, verify_human, _ = self.perceive(surface, with_ocr=False)
            if verify_human.idle_seconds < self.cfg.human_yield_seconds or verify_human.mouse_buttons_down != 0:
                return
            cur_slots = verify_cards.hand_slots
            if Counter(s.card for s in cur_slots if s.is_selected) == want:
                break

        # Click "出牌" button using detected position (or accurate mobile/PC fallback)
        play_match = ui_snap.get("play_card")
        if play_match is not None:
            px, py = play_match.center
        else:
            px, py = (0.675, 0.565) if phase == "my_turn_follow" else (0.50, 0.565)

        if not self._safe_click(surface, px, py):
            return

        self._mark_action("play")
        # Quick 140ms check to confirm "出牌" went through (hand shrank or self_played appeared)
        time.sleep(0.14)
        _, after_cards, after_ui, _, _ = self.perceive(surface, with_ocr=self.cfg.use_system_ocr)
        hand_after = after_cards.hand_str
        still_my_turn = after_ui.has("play_card") and len(hand_after) >= len(hand_before)

        if still_my_turn:
            self._round.play_fail_streak += 1
        else:
            self._round.play_fail_streak = 0
            self._round.last_zone_seen["self"] = decision_cards
            self._record_observed_move(
                my_pos,
                decision_cards,
                actor="self_agent",
                hand_before=hand_before,
                score=decision_score,
                cands=top_candidates,
            )
            print(f"    [已出牌]: {format_pretty_cards(decision_cards)} -> 剩余({len(hand_after)}张)")
