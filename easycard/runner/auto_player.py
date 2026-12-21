"""Platform-independent《欢乐斗地主》automation & AI assistant loop."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import time

import cv2

from easycard.agents.base import BaseCardAgent
from easycard.cards import format_pretty_cards, is_valid_doudizhu_move
from easycard.platform.base import CapturedSurfaceFrame, PlatformAdapter, TargetSurface
from easycard.recorder.trajectory_logger import TrajectoryRecorder
from easycard.vision.ui_detector import HlddzUiDetector, TableUiSnapshot, render_diagnostic_image
from easycard.vision.yolo_cards import HandCardSlot, TableCardSnapshot, YoloCardDetector


@dataclass
class RunnerConfig:
    mode: str = "assist"                 # "assist" (watch + advise + record) | "auto" (click + play + record)
    poll_interval: float = 0.25          # Seconds between vision polls
    confirm_frames: int = 2              # Consecutive identical card readings required to commit move
    use_system_ocr: bool = False         # Enable OS native OCR alongside multi-scale template matching
    continuous_games: bool = True        # Auto-click 继续游戏 / 开始游戏 between rounds in auto mode
    save_debug_dir: Path | None = None   # Optional directory to dump key annotated frames


SEAT_TURN_CYCLE: tuple[str, ...] = ("landlord", "landlord_down", "landlord_up")


def _subtract_hand_cards(hand_str: str, played_str: str) -> str:
    rem = list(hand_str)
    for ch in played_str:
        if ch in rem:
            rem.remove(ch)
    return "".join(rem)


class HlddzAutomationRunner:
    """OS-agnostic HLDDZ state machine connecting `PlatformAdapter`, `Vision`, `Agent`, and `Recorder`."""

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

    def perceive(self, surface: TargetSurface) -> tuple[CapturedSurfaceFrame, TableCardSnapshot, TableUiSnapshot]:
        frame = self.platform.capture_surface(surface)
        cards_snap = self.card_detector.analyze_table(frame.bgr_image)
        ocr_spans = self.platform.ocr_frame(frame) if self.cfg.use_system_ocr else ()
        ui_snap = self.ui_detector.detect_ui(frame.bgr_image, ocr_spans=ocr_spans)
        return frame, cards_snap, ui_snap

    def inspect_once(self, surface: TargetSurface, out_image_path: str | Path) -> dict[str, object]:
        """Capture one live frame, run full perception + AI evaluation if applicable, and save annotated PNG."""
        frame, cards_snap, ui_snap = self.perceive(surface)
        hand = cards_snap.hand_str
        bottom = cards_snap.bottom_str
        ai_summary = ""

        if len(hand) in (17, 20):
            bid_dec = self.agent.decide_bid(hand, is_steal=False)
            ai_summary = f"Hand({len(hand)}): {hand} | BidScore={bid_dec.bid_score:.3f}"
            if len(hand) == 20 or len(bottom) == 3:
                seat = "landlord" if len(hand) == 20 else "landlord_up"
                self.agent.init_round(seat, hand, bottom)
                if seat == "landlord":
                    play_dec = self.agent.decide_play()
                    ai_summary += f" | OpeningPlay={play_dec.cards or 'PASS'}({play_dec.score:.3f})"

        annotated = render_diagnostic_image(frame.bgr_image, cards_snap, ui_snap, banner_text=ai_summary)
        out_path = Path(out_image_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)

        return {
            "surface": frame.surface.display_label,
            "pixel_size": (frame.pixel_width, frame.pixel_height),
            "yolo_ms": round(cards_snap.inference_ms, 2),
            "hand_cards": hand,
            "hand_count": len(hand),
            "selected_cards": cards_snap.selected_hand_str,
            "bottom_cards": bottom,
            "left_played": cards_snap.left_played_str,
            "self_played": cards_snap.self_played_str,
            "right_played": cards_snap.right_played_str,
            "ui_buttons": sorted(ui_snap.matches.keys()),
            "ai_summary": ai_summary,
            "annotated_image": str(out_path),
        }

    def run_forever(self, surface: TargetSurface) -> None:
        print(f"[EasyCardAI] 已绑定目标窗口: {surface.display_label}")
        print(f"[EasyCardAI] 模式: {self.cfg.mode.upper()} | 决策模型: {self.agent.name} | 按 Ctrl+C 安全退出\n")

        try:
            while True:
                outcome = self._run_single_episode(surface)
                saved = self.recorder.finish_episode(outcome=outcome)
                if saved:
                    print(f"[Recorder] 本局轨迹已追加至: {saved} (结果: {outcome})\n")
                if not self.cfg.continuous_games:
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            self.recorder.finish_episode(outcome="incomplete")
            print("\n[EasyCardAI] 已停止运行，未完成对局已妥善保存。")

    def _click_ui(self, surface: TargetSurface, ui_snap: TableUiSnapshot, key: str) -> bool:
        match = ui_snap.get(key)
        if match is None:
            return False
        cx, cy = match.center
        self.platform.click_normalized(surface, cx, cy)
        return True

    def _handle_lobby_and_popups(self, surface: TargetSurface, ui_snap: TableUiSnapshot) -> str | None:
        """Click through lobby/settlement popups in `auto` mode; return `'win'`/`'lose'` if round ended."""
        outcome = None
        if ui_snap.has("win"):
            outcome = "win"
        elif ui_snap.has("lose"):
            outcome = "lose"

        if self.cfg.mode != "auto":
            return outcome

        for popup_key in ("tuoguan", "reward", "sure", "zhidao", "good", "tuijian", "chacha"):
            if self._click_ui(surface, ui_snap, popup_key):
                print(f"[Lobby/UI] 自动处理弹窗按钮: {popup_key}")
                time.sleep(0.5)
                return outcome

        for start_key in ("continue", "start_game", "quick_start"):
            if self._click_ui(surface, ui_snap, start_key):
                print(f"[Lobby/UI] 自动点击开局/继续: {start_key}")
                time.sleep(0.8)
                return outcome

        return outcome

    def _wait_stable_hand(self, surface: TargetSurface, valid_counts: tuple[int, ...] = (17, 20), timeout: float = 8.0) -> tuple[str, list[HandCardSlot]]:
        deadline = time.monotonic() + timeout
        last_sig = ""
        streak = 0
        best_hand = ""
        best_slots: list[HandCardSlot] = []
        while time.monotonic() < deadline:
            _, cards_snap, ui_snap = self.perceive(surface)
            self._handle_lobby_and_popups(surface, ui_snap)
            h = cards_snap.hand_str
            if len(h) > len(best_hand):
                best_hand, best_slots = h, cards_snap.hand_slots
            if len(h) in valid_counts:
                if h == last_sig:
                    streak += 1
                    if streak >= self.cfg.confirm_frames:
                        return h, cards_snap.hand_slots
                else:
                    last_sig = h
                    streak = 1
            time.sleep(0.16)
        return best_hand, best_slots

    def _run_single_episode(self, surface: TargetSurface) -> str:
        self.recorder.begin_episode(
            platform=self.platform.platform_name,
            surface_title=surface.title or surface.owner,
            run_mode=self.cfg.mode,
            agent_name=self.agent.name,
        )

        already_bid = False
        was_stolen = False
        double_level = 0
        print("[状态] 等待新牌局发牌 / 叫地主 / 抢地主...")

        # Phase 1 & 2: Lobby -> Bidding -> Doubling -> Bottom cards revealed
        while True:
            _, cards_snap, ui_snap = self.perceive(surface)
            end_flag = self._handle_lobby_and_popups(surface, ui_snap)
            if end_flag and len(cards_snap.hand_slots) == 0:
                time.sleep(0.6)
                continue

            # Bidding buttons visible?
            if ui_snap.has("jiaodizhu_btn") or ui_snap.has("qiangdizhu_btn"):
                is_steal = ui_snap.has("qiangdizhu_btn") and not ui_snap.has("jiaodizhu_btn")
                hand, _ = self._wait_stable_hand(surface, valid_counts=(17,), timeout=4.0)
                if len(hand) >= 15:
                    dec = self.agent.decide_bid(hand, is_steal=is_steal, already_bid_once=already_bid)
                    act_label = ("抢地主" if is_steal else "叫地主") if dec.should_bid else ("不抢" if is_steal else "不叫")
                    print(f"[叫牌阶段] 手牌: {format_pretty_cards(hand)} | 建议: {act_label} ({dec.reason})")
                    self.recorder.log_bid("steal" if is_steal else "bid", hand, dec.should_bid, dec.bid_score)
                    if self.cfg.mode == "auto":
                        pos_btn = "qiangdizhu_btn" if is_steal else "jiaodizhu_btn"
                        neg_btn = "buqiang_btn" if is_steal else "bujiao_btn"
                        self._click_ui(surface, ui_snap, pos_btn if dec.should_bid else neg_btn)
                    already_bid = already_bid or dec.should_bid
                    was_stolen = was_stolen or is_steal
                    time.sleep(1.1)
                    continue

            # Doubling buttons visible?
            if ui_snap.has("jiabei_btn") or ui_snap.has("bujiabei_btn"):
                hand, _ = self._wait_stable_hand(surface, valid_counts=(17, 20), timeout=4.0)
                bottom = cards_snap.bottom_str
                guess_pos = "landlord" if len(hand) == 20 else "landlord_up"
                d_dec = self.agent.decide_double(hand, bottom, guess_pos, was_stolen=was_stolen)
                double_level = d_dec.level
                lbl = {4: "超级加倍", 2: "加倍", 0: "不加倍"}[d_dec.level]
                print(f"[加倍阶段] 手牌({len(hand)}): {format_pretty_cards(hand)} | 底牌: {format_pretty_cards(bottom)} | 建议: {lbl} ({d_dec.reason})")
                if self.cfg.mode == "auto":
                    if d_dec.level == 4 and ui_snap.has("chaojijiabei_btn"):
                        self._click_ui(surface, ui_snap, "chaojijiabei_btn")
                    elif d_dec.level >= 2 and ui_snap.has("jiabei_btn"):
                        self._click_ui(surface, ui_snap, "jiabei_btn")
                    else:
                        self._click_ui(surface, ui_snap, "bujiabei_btn")
                time.sleep(1.2)
                continue

            # Transition to Card Play once 3 bottom cards are revealed (or 20-card landlord hand / opponent first move)
            if (len(cards_snap.bottom_cards) == 3 and len(cards_snap.hand_slots) in (17, 20)) or len(cards_snap.hand_slots) == 20:
                break

            time.sleep(self.cfg.poll_interval)

        # Phase 3: Determine exact seat (`landlord`, `landlord_down`, `landlord_up`) & initialize Round
        hand, _ = self._wait_stable_hand(surface, valid_counts=(17, 20), timeout=5.0)
        _, cards_snap, ui_snap = self.perceive(surface)
        bottom = cards_snap.bottom_str
        my_position = self._resolve_my_seat(surface, hand, cards_snap, ui_snap)

        print(f"\n[开局确认] 我的座位: {my_position} | 底牌: {format_pretty_cards(bottom)}")
        print(f"[初始手牌] ({len(hand)}张): {format_pretty_cards(hand)}")

        self.agent.init_round(my_position, hand, bottom)
        self.recorder.log_round_init(my_position, hand, bottom, double_level=double_level)

        # Phase 4: Turn-by-turn Card Play Loop
        # Relative visual directions from our seat:
        #   Seat cycle is always: landlord -> landlord_down (right of landlord) -> landlord_up (left of landlord) -> landlord
        #    relative to ME:
        #     next player in turn order is ALWAYS on my RIGHT (`right_played` / `pass_right`)!
        #     previous player in turn order is ALWAYS on my LEFT (`left_played` / `pass_left`)!
        seat_after_me = SEAT_TURN_CYCLE[(SEAT_TURN_CYCLE.index(my_position) + 1) % 3]
        seat_before_me = SEAT_TURN_CYCLE[(SEAT_TURN_CYCLE.index(my_position) + 2) % 3]

        current_turn_seat = "landlord"
        tracked_my_hand = hand
        last_seen_zone_move: dict[str, str] = {"right": "", "left": "", "self": ""}

        while len(tracked_my_hand) > 0:
            _, cards_snap, ui_snap = self.perceive(surface)
            outcome = self._handle_lobby_and_popups(surface, ui_snap)
            if outcome in ("win", "lose"):
                return outcome
            # Detect silent round end (both bottom cards and our hand vanished)
            if len(cards_snap.bottom_cards) == 0 and len(cards_snap.hand_slots) == 0 and (
                ui_snap.has("continue") or ui_snap.has("start_game") or ui_snap.has("quick_start")
            ):
                return "unknown"

            if current_turn_seat == my_position:
                decision = self.agent.decide_play()
                cands_str = " | ".join(
                    f"{format_pretty_cards(c)}={s:.3f}" for c, s in decision.top_candidates[:3]
                )
                print(f"\n>>> [轮到我出牌 ({my_position})] 剩余手牌({len(tracked_my_hand)}): {format_pretty_cards(tracked_my_hand)}")
                print(f"    AI 推荐: {format_pretty_cards(decision.cards)} (评分 {decision.score:.3f}) | 候选: {cands_str}")

                if self.cfg.mode == "auto":
                    played_str = self._execute_my_turn_auto(surface, decision.cards)
                    actor = "self_agent"
                else:
                    played_str = self._observe_zone_turn(
                        surface,
                        zone="self",
                        prev_hand=tracked_my_hand,
                        last_seen=last_seen_zone_move["self"],
                    )
                    if played_str is None:
                        return self._check_terminal_outcome(surface)
                    actor = "self_human"

                last_seen_zone_move["self"] = played_str
                self.recorder.log_move(
                    seat=my_position,
                    actor=actor,
                    cards=played_str,
                    my_hand_before=tracked_my_hand,
                    predicted_score=decision.score,
                    top_candidates=decision.top_candidates[:5],
                    timestamp=time.time(),
                )
                self.agent.record_move(my_position, played_str)
                tracked_my_hand = _subtract_hand_cards(tracked_my_hand, played_str)
                print(f"    [已确认我方出牌]: {format_pretty_cards(played_str)} -> 剩余({len(tracked_my_hand)}张)")
                if len(tracked_my_hand) == 0:
                    return "win"
                current_turn_seat = seat_after_me

            elif current_turn_seat == seat_after_me:
                print(f"--- 等待下家 ({seat_after_me}) 出牌...")
                opp_move = self._observe_zone_turn(
                    surface,
                    zone="right",
                    prev_hand=tracked_my_hand,
                    last_seen=last_seen_zone_move["right"],
                )
                if opp_move is None:
                    return self._check_terminal_outcome(surface)
                last_seen_zone_move["right"] = opp_move
                print(f"    [下家出牌]: {format_pretty_cards(opp_move)}")
                self.recorder.log_move(
                    seat=seat_after_me,
                    actor="opponent",
                    cards=opp_move,
                    my_hand_before=tracked_my_hand,
                    timestamp=time.time(),
                )
                self.agent.record_move(seat_after_me, opp_move)
                current_turn_seat = seat_before_me

            else:
                print(f"--- 等待上家 ({seat_before_me}) 出牌...")
                opp_move = self._observe_zone_turn(
                    surface,
                    zone="left",
                    prev_hand=tracked_my_hand,
                    last_seen=last_seen_zone_move["left"],
                )
                if opp_move is None:
                    return self._check_terminal_outcome(surface)
                last_seen_zone_move["left"] = opp_move
                print(f"    [上家出牌]: {format_pretty_cards(opp_move)}")
                self.recorder.log_move(
                    seat=seat_before_me,
                    actor="opponent",
                    cards=opp_move,
                    my_hand_before=tracked_my_hand,
                    timestamp=time.time(),
                )
                self.agent.record_move(seat_before_me, opp_move)
                current_turn_seat = my_position

        return "win"

    def _resolve_my_seat(
        self,
        surface: TargetSurface,
        hand: str,
        cards_snap: TableCardSnapshot,
        ui_snap: TableUiSnapshot,
    ) -> str:
        if len(hand) == 20:
            return "landlord"
        hat = ui_snap.detected_landlord_seat
        if hat == "self":
            return "landlord"
        if hat == "right":
            return "landlord_up"     # Landlord is on my right -> I play right before landlord (`landlord_up`)
        if hat == "left":
            return "landlord_down"   # Landlord is on my left -> I play right after landlord (`landlord_down`)

        # Fallback: watch who plays the very first move of the round (left vs right)
        print("[座位识别] 未检测到地主帽图标，正在通过首手出牌方位确认地主位置...")
        deadline = time.monotonic() + 22.0
        while time.monotonic() < deadline:
            _, cs, us = self.perceive(surface)
            if len(cs.hand_slots) == 20:
                return "landlord"
            if cs.right_played_str and is_valid_doudizhu_move(cs.right_played_str):
                return "landlord_up"
            if cs.left_played_str and is_valid_doudizhu_move(cs.left_played_str):
                return "landlord_down"
            hat2 = us.detected_landlord_seat
            if hat2 == "right":
                return "landlord_up"
            if hat2 == "left":
                return "landlord_down"
            time.sleep(0.2)
        return "landlord_down"

    def _observe_zone_turn(
        self,
        surface: TargetSurface,
        zone: str,
        prev_hand: str,
        last_seen: str,
    ) -> str | None:
        """Wait until `zone` ('left', 'right', or 'self') produces a stable new legal move or Pass.

        Returns `""` on Pass, canonical card string on play, or `None` if the game ended mid-wait.
        """
        pass_key = f"pass_{zone}"
        saw_cleared = (last_seen == "")
        candidate = ""
        streak = 0

        while True:
            _, cs, us = self.perceive(surface)
            outcome = self._handle_lobby_and_popups(surface, us)
            if outcome in ("win", "lose"):
                return None
            if len(cs.bottom_cards) == 0 and len(cs.hand_slots) == 0 and (
                us.has("continue") or us.has("start_game") or us.has("quick_start")
            ):
                return None

            # When waiting for an opponent, if our own play/pass action buttons suddenly appear,
            # and we missed a fast "不出" animation, gracefully advance!
            if zone != "self" and (us.has("play_card") or us.has("yaobuqi") or us.has("pass_btn")):
                zone_cards = cs.right_played_str if zone == "right" else cs.left_played_str
                if zone_cards and zone_cards != last_seen and is_valid_doudizhu_move(zone_cards):
                    return zone_cards
                return ""

            if us.has(pass_key):
                return ""

            zone_str = (
                cs.self_played_str if zone == "self"
                else cs.right_played_str if zone == "right"
                else cs.left_played_str
            )

            # Also allow self-move inference via exact hand reduction in assist mode
            if zone == "self" and not zone_str and len(cs.hand_str) > 0 and len(cs.hand_str) < len(prev_hand):
                diff = list((Counter(prev_hand) - Counter(cs.hand_str)).elements())
                inferred = "".join(diff)
                if is_valid_doudizhu_move(inferred):
                    zone_str = inferred

            if not zone_str:
                saw_cleared = True
                candidate = ""
                streak = 0
            elif (saw_cleared or zone_str != last_seen) and is_valid_doudizhu_move(zone_str):
                if zone_str == candidate:
                    streak += 1
                    if streak >= self.cfg.confirm_frames:
                        return zone_str
                else:
                    candidate = zone_str
                    streak = 1

            time.sleep(self.cfg.poll_interval)

    def _execute_my_turn_auto(self, surface: TargetSurface, target_cards: str) -> str:
        """Wait for our action buttons, select `target_cards` using YOLO boxes + pop-up check, and click Play/Pass."""
        # Wait up to 8s for action bar (`play_card` / `pass_btn` / `yaobuqi`)
        deadline = time.monotonic() + 8.0
        ui_snap = TableUiSnapshot()
        cards_snap = TableCardSnapshot()
        while time.monotonic() < deadline:
            _, cards_snap, ui_snap = self.perceive(surface)
            if ui_snap.has("play_card") or ui_snap.has("pass_btn") or ui_snap.has("yaobuqi"):
                break
            time.sleep(0.18)

        # Case 1: Pass
        if not target_cards:
            for pbtn in ("pass_btn", "yaobuqi"):
                if self._click_ui(surface, ui_snap, pbtn):
                    time.sleep(0.35)
                    return ""
            return ""

        # Case 2: Select target cards via YOLO slots & verify pop-up state
        for attempt in range(3):
            _, cards_snap, ui_snap = self.perceive(surface)
            slots = cards_snap.hand_slots
            if not slots:
                break

            want = Counter(target_cards)
            currently_selected = Counter(s.card for s in slots if s.is_selected)

            if currently_selected == want:
                break

            # Deselect unwanted popped cards first, then click missing cards (right-to-left so exposed strips stay stable)
            to_toggle: list[HandCardSlot] = []
            excess = currently_selected - want
            for slot in reversed(slots):
                if slot.is_selected and excess[slot.card] > 0:
                    to_toggle.append(slot)
                    excess[slot.card] -= 1

            missing = want - currently_selected
            for slot in reversed(slots):
                if not slot.is_selected and missing[slot.card] > 0:
                    to_toggle.append(slot)
                    missing[slot.card] -= 1

            for slot in to_toggle:
                self.platform.click_normalized(surface, slot.click_xy[0], slot.click_xy[1])
                time.sleep(0.09)

            time.sleep(0.18)

        # Click "出牌" button
        _, _, ui_snap = self.perceive(surface)
        if not self._click_ui(surface, ui_snap, "play_card"):
            # Fallback standard HLDDZ "出牌" normalized button location if highlighted state shifted template score
            self.platform.click_normalized(surface, 0.58, 0.62)
        time.sleep(0.45)
        return target_cards

    def _check_terminal_outcome(self, surface: TargetSurface) -> str:
        _, _, us = self.perceive(surface)
        if us.has("win"):
            return "win"
        if us.has("lose"):
            return "lose"
        return "unknown"
