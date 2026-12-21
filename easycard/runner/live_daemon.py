"""Zero-configuration live automation daemon with async background telemetry & hot-reload remote control."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2

from easycard.agents import create_agent
from easycard.platform import PlatformAdapter, TargetSurface, create_platform_adapter
from easycard.recorder import DEFAULT_TRAJECTORY_FILE, TrajectoryRecorder
from easycard.runner.auto_player import HlddzAutomationRunner, RunnerConfig, StepTelemetry
from easycard.vision import HlddzUiDetector, YoloCardDetector, render_diagnostic_image

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = REPO_ROOT / "runs" / "live"


def _atomic_write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _compute_code_fingerprint() -> float:
    pkg_dir = REPO_ROOT / "easycard"
    latest = 0.0
    for p in pkg_dir.rglob("*.py"):
        try:
            latest = max(latest, p.stat().st_mtime)
        except OSError:
            pass
    bin_p = pkg_dir / "platform" / "bin" / "macos_bridge"
    if bin_p.exists():
        try:
            latest = max(latest, bin_p.stat().st_mtime)
        except OSError:
            pass
    return latest


class _AsyncSnapshotWriter:
    """Single-slot background worker encoding diagnostic PNGs off the main game-loop thread."""

    def __init__(self, raw_path: Path, ann_path: Path) -> None:
        self.raw_path = raw_path
        self.ann_path = ann_path
        self._cond = threading.Condition()
        self._pending: tuple | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="easycard-telemetry", daemon=True)
        self._thread.start()

    def submit(self, bgr_copy, cards_snap, ui_snap, banner: str) -> None:
        with self._cond:
            self._pending = (bgr_copy, cards_snap, ui_snap, banner)
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stopped:
                    self._cond.wait(timeout=1.0)
                if self._stopped:
                    return
                item = self._pending
                self._pending = None

            if item is None:
                continue
            bgr, cards_snap, ui_snap, banner = item
            try:
                raw_tmp = self.raw_path.with_name("latest_raw.tmp.png")
                ann_tmp = self.ann_path.with_name("latest_annotated.tmp.png")
                cv2.imwrite(str(raw_tmp), bgr)
                raw_tmp.replace(self.raw_path)
                ann = render_diagnostic_image(bgr, cards_snap, ui_snap, banner_text=banner)
                cv2.imwrite(str(ann_tmp), ann)
                ann_tmp.replace(self.ann_path)
            except Exception:
                pass


class LiveBridgeDaemon:
    """Self-healing, zero-config automation daemon synchronized via `runs/live/`."""

    def __init__(self, platform_name: str = "auto", live_dir: str | Path = LIVE_DIR) -> None:
        self.platform_name = platform_name
        self.live_dir = Path(live_dir)
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.control_file = self.live_dir / "control.json"
        self.windows_file = self.live_dir / "windows.json"
        self.status_file = self.live_dir / "status.json"
        self.raw_img_file = self.live_dir / "latest_raw.png"
        self.ann_img_file = self.live_dir / "latest_annotated.png"

        self._boot_code_mtime = _compute_code_fingerprint()
        self._last_code_check = time.monotonic()

        self.adapter: PlatformAdapter = create_platform_adapter(platform_name)
        self.card_detector = YoloCardDetector(conf_threshold=0.54)
        self.ui_detector = HlddzUiDetector(default_threshold=0.75)
        self.agent = create_agent("douzero_resnet", device="cpu")
        self.recorder = TrajectoryRecorder(output_jsonl=DEFAULT_TRAJECTORY_FILE)
        self._img_writer = _AsyncSnapshotWriter(self.raw_img_file, self.ann_img_file)

        self._last_img_dump = 0.0
        self._last_win_dump = 0.0
        self._control_mtime = 0.0
        self._control = self._init_or_load_control()

    def _init_or_load_control(self) -> dict:
        default_ctrl = {
            "mode": "auto",                          # "auto" | "assist" | "pause" | "stop"
            "surface_id": None,
            "window_query": None,
            "yolo_conf": 0.54,
            "ui_threshold": 0.75,
            "use_ocr": True,
            "human_yield_seconds": 5.0,              # Yield N seconds ONLY after player explicitly clicks the game window
            "takeover_on_game_click_only": True,     # Normal Mac usage outside game never triggers takeover!
            "background_click_mode": "cursor",       # "cursor" | "post_to_pid" | "auto"
            "humanize": True,
            "pacing": "natural",                     # "fast" | "natural" | "cautious"
            "multipoint_micro_ops": False,
            "continuous_games": True,
            "auto_cancel_tuoguan": True,
            "reload": False,
        }
        if not self.control_file.is_file():
            _atomic_write_json(self.control_file, default_ctrl)
            return default_ctrl
        try:
            loaded = json.loads(self.control_file.read_text(encoding="utf-8"))
            if loaded.get("mode") == "observe":
                loaded["mode"] = "assist"
            default_ctrl.update(loaded)
        except Exception:
            pass
        return default_ctrl

    def _hot_reload_process_if_needed(self) -> None:
        now = time.monotonic()
        force_reload = bool(self._control.get("reload", False))
        code_changed = False
        if (now - self._last_code_check) >= 2.0:
            self._last_code_check = now
            latest_m = _compute_code_fingerprint()
            # Wait 0.8s settle window after last file write so multi-file saves complete cleanly before execv
            if latest_m > (self._boot_code_mtime + 0.5) and (time.time() - latest_m) >= 0.8:
                code_changed = True

        if force_reload or code_changed:
            if force_reload:
                self._control["reload"] = False
                _atomic_write_json(self.control_file, self._control)
            print("\n[热更新] 检测到新版本引擎与拟人配置，正在无缝热重启守护进程...")
            self.recorder.finish_episode(outcome="incomplete")
            self._img_writer.stop()
            self.adapter.close()
            os.execv(sys.executable, [sys.executable, "-m", "easycard.cli", "--platform", self.platform_name, "daemon"])

    def _reload_control_if_changed(self, runner: HlddzAutomationRunner | None = None) -> dict:
        if self.control_file.is_file():
            mtime = self.control_file.stat().st_mtime
            if mtime > self._control_mtime:
                self._control_mtime = mtime
                try:
                    data = json.loads(self.control_file.read_text(encoding="utf-8"))
                    if data.get("mode") == "observe":
                        data["mode"] = "assist"
                    self._control.update(data)
                    self.card_detector.conf_threshold = float(self._control.get("yolo_conf", 0.54))
                    self.ui_detector.default_threshold = float(self._control.get("ui_threshold", 0.75))
                except Exception:
                    pass

        if runner is not None:
            mode = str(self._control.get("mode", "auto"))
            if mode in ("auto", "assist"):
                runner.cfg.mode = mode
            runner.cfg.use_system_ocr = bool(self._control.get("use_ocr", True))
            runner.cfg.human_yield_seconds = float(self._control.get("human_yield_seconds", 5.0))
            runner.cfg.takeover_on_game_click_only = bool(self._control.get("takeover_on_game_click_only", True))
            runner.cfg.background_click_mode = str(self._control.get("background_click_mode", "cursor"))
            runner.cfg.humanize = bool(self._control.get("humanize", True))
            runner.cfg.pacing = str(self._control.get("pacing", "natural"))
            runner.cfg.multipoint_micro_ops = bool(self._control.get("multipoint_micro_ops", False))
            runner.cfg.continuous_games = bool(self._control.get("continuous_games", True))
            runner.cfg.auto_cancel_tuoguan = bool(self._control.get("auto_cancel_tuoguan", True))
            runner.sync_humanizer_config()

        self._hot_reload_process_if_needed()
        return self._control

    def _dump_windows_list(self) -> list[TargetSurface]:
        surfaces = self.adapter.list_surfaces()
        _atomic_write_json(self.windows_file, [asdict(s) for s in surfaces])
        return surfaces

    def run(self) -> int:
        print("=" * 74)
        print("  EasyCardAI v2.6 —《欢乐斗地主》闭环防智能跳牌选牌 & 仅点游戏窗无感接管守护进程")
        print("=" * 74)

        perms = self.adapter.ensure_permissions(prompt=True)
        print(
            f"[权限检查] 屏幕录制: {'已授权' if perms['screen_capture'] else '未授权(请在系统弹窗点允许)'} | "
            f"辅助功能: {'已授权' if perms['accessibility'] else '未授权(自动点击需在系统设置开启)'}"
        )

        try:
            while True:
                ctrl = self._reload_control_if_changed()
                if ctrl.get("mode") == "stop":
                    print("[守护进程] 收到 stop 指令，安全退出。")
                    return 0

                surfaces = self._dump_windows_list()
                target = self.adapter.find_game_surface(
                    surface_id=ctrl.get("surface_id"),
                    query=ctrl.get("window_query"),
                )
                if target is None and ctrl.get("surface_id") is not None:
                    target = self.adapter.find_game_surface(surface_id=None, query=ctrl.get("window_query"))
                    if target is not None:
                        ctrl["surface_id"] = target.surface_id
                        _atomic_write_json(self.control_file, ctrl)

                if target is None:
                    _atomic_write_json(
                        self.status_file,
                        {
                            "state": "waiting_for_window",
                            "permissions": perms,
                            "visible_window_count": len(surfaces),
                            "hint": "未找到欢乐斗地主窗口，请保持游戏窗口打开且未最小化",
                            "updated_at": time.time(),
                        },
                    )
                    print(
                        f"\r[等待窗口] 当前可见窗口数: {len(surfaces)} (正在自动搜索《欢乐斗地主》窗口...)",
                        end="",
                        flush=True,
                    )
                    time.sleep(1.2)
                    perms = self.adapter.ensure_permissions(prompt=False)
                    continue

                print(f"\n[已锁定窗口] {target.display_label}")
                cfg = RunnerConfig(
                    mode="assist" if ctrl.get("mode") == "assist" else "auto",
                    poll_interval=0.08,
                    idle_poll_interval=0.20,
                    confirm_frames=2,
                    use_system_ocr=bool(ctrl.get("use_ocr", True)),
                    human_yield_seconds=float(ctrl.get("human_yield_seconds", 5.0)),
                    takeover_on_game_click_only=bool(ctrl.get("takeover_on_game_click_only", True)),
                    background_click_mode=str(ctrl.get("background_click_mode", "cursor")),
                    humanize=bool(ctrl.get("humanize", True)),
                    pacing=str(ctrl.get("pacing", "natural")),
                    multipoint_micro_ops=bool(ctrl.get("multipoint_micro_ops", False)),
                    continuous_games=bool(ctrl.get("continuous_games", True)),
                    auto_cancel_tuoguan=bool(ctrl.get("auto_cancel_tuoguan", True)),
                )
                runner = HlddzAutomationRunner(
                    platform=self.adapter,
                    card_detector=self.card_detector,
                    ui_detector=self.ui_detector,
                    agent=self.agent,
                    recorder=self.recorder,
                    config=cfg,
                )

                try:
                    self._run_reactive_loop(runner, target)
                    return 0
                except RuntimeError as exc:
                    _atomic_write_json(
                        self.status_file,
                        {"state": "window_lost_or_error", "error": str(exc), "updated_at": time.time()},
                    )
                    print(f"\n[重连] 窗口变化或抓拍异常 ({exc})，1.5 秒后自动重新锁定窗口...")
                    time.sleep(1.5)
        finally:
            self._img_writer.stop()
            self.adapter.close()

    def _run_reactive_loop(self, runner: HlddzAutomationRunner, target: TargetSurface) -> None:
        while True:
            ctrl = self._reload_control_if_changed(runner=runner)
            mode = str(ctrl.get("mode", "auto"))
            if mode == "stop":
                return
            if mode == "pause":
                _atomic_write_json(
                    self.status_file,
                    {"state": "paused", "mode": "pause", "updated_at": time.time()},
                )
                time.sleep(0.35)
                continue

            telem = runner.step_once(target)
            target = telem.frame.surface
            self._publish_telemetry(runner, telem)

            sleep_s = (
                runner.cfg.idle_poll_interval
                if telem.phase in ("idle", "matching", "lobby_or_settlement", "human_exit_dialog")
                else runner.cfg.poll_interval
            )
            time.sleep(sleep_s)

    def _publish_telemetry(self, runner: HlddzAutomationRunner, telem: StepTelemetry) -> None:
        now = time.time()
        if (now - self._last_win_dump) >= 5.0:
            self._last_win_dump = now
            try:
                self._dump_windows_list()
            except Exception:
                pass

        if (now - self._last_img_dump) >= 1.0:
            self._last_img_dump = now
            banner = (
                f"{telem.actuation_state} | Phase={telem.phase} | {telem.perceive_ms:.0f}ms | "
                f"Hand({len(telem.cards.hand_str)})={telem.cards.hand_str} | AI={telem.ai_recommendation}"
            )
            self._img_writer.submit(
                telem.frame.bgr_image.copy(),
                telem.cards,
                telem.ui,
                banner,
            )

        _atomic_write_json(
            self.status_file,
            {
                "state": "running",
                "version": "2.6",
                "mode": runner.cfg.mode,
                "pacing": runner.cfg.pacing,
                "actuation_state": telem.actuation_state,
                "post_to_pid_supported": runner._post_to_pid_supported,
                "phase": telem.phase,
                "my_position": telem.my_position,
                "ai_recommendation": telem.ai_recommendation,
                "perceive_ms": round(telem.perceive_ms, 1),
                "yolo_ms": round(telem.cards.inference_ms, 1),
                "human_idle_seconds": round(telem.human.idle_seconds, 2),
                "game_click_idle_seconds": round(telem.human.game_click_idle_seconds, 2),
                "cursor_in_surface": telem.human.cursor_in_surface,
                "surface_occluded": telem.human.surface_occluded,
                "surface": asdict(telem.frame.surface),
                "pixel_size": [telem.frame.pixel_width, telem.frame.pixel_height],
                "hand_cards": telem.cards.hand_str,
                "hand_count": len(telem.cards.hand_str),
                "selected_cards": telem.cards.selected_hand_str,
                "bottom_cards": telem.cards.bottom_str,
                "left_played": telem.cards.left_played_str,
                "self_played": telem.cards.self_played_str,
                "right_played": telem.cards.right_played_str,
                "left_cards_left": telem.ui.left_cards_left,
                "right_cards_left": telem.ui.right_cards_left,
                "ui_buttons": sorted(telem.ui.matches.keys()),
                "updated_at": now,
            },
        )
