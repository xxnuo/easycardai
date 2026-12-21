"""Zero-configuration live automation daemon with real-time file telemetry & hot-reload remote control.

Why this exists:
  macOS TCC security requires GUI window capture (`ScreenCaptureKit`) and `CGEvent` mouse clicks
  to run from an interactive user Terminal session. Once launched via the one-click `.command` file,
  this daemon:
    1. Automatically triggers macOS official Screen Recording & Accessibility permission dialogs if needed;
    2. Auto-discovers the《欢乐斗地主》window (even if opened later) and dumps `runs/live/windows.json`;
    3. Continuously writes `runs/live/latest_raw.png`, `runs/live/latest_annotated.png`, and `runs/live/status.json`;
    4. Hot-reloads `runs/live/control.json` on every perception tick so external tools/agents can switch
       target window, toggle `auto` / `assist` / `pause`, or tune thresholds without restarting!
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2

from easycard.agents import create_agent
from easycard.platform import PlatformAdapter, TargetSurface, create_platform_adapter
from easycard.recorder import DEFAULT_TRAJECTORY_FILE, TrajectoryRecorder
from easycard.runner.auto_player import HlddzAutomationRunner, RunnerConfig
from easycard.vision import HlddzUiDetector, YoloCardDetector, render_diagnostic_image

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_DIR = REPO_ROOT / "runs" / "live"


def _atomic_write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class LiveBridgeDaemon:
    """Self-healing, zero-config automation daemon synchronized via `runs/live/`."""

    def __init__(self, platform_name: str = "auto", live_dir: str | Path = LIVE_DIR) -> None:
        self.live_dir = Path(live_dir)
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.control_file = self.live_dir / "control.json"
        self.windows_file = self.live_dir / "windows.json"
        self.status_file = self.live_dir / "status.json"
        self.raw_img_file = self.live_dir / "latest_raw.png"
        self.ann_img_file = self.live_dir / "latest_annotated.png"

        self.adapter: PlatformAdapter = create_platform_adapter(platform_name)
        self.card_detector = YoloCardDetector(conf_threshold=0.55)
        self.ui_detector = HlddzUiDetector(default_threshold=0.75)
        self.agent = create_agent("douzero_resnet", device="cpu")
        self.recorder = TrajectoryRecorder(output_jsonl=DEFAULT_TRAJECTORY_FILE)
        self._last_img_dump = 0.0
        self._control_mtime = 0.0
        self._control = self._init_or_load_control()

    def _init_or_load_control(self) -> dict:
        default_ctrl = {
            "mode": "auto",            # "auto" | "assist" | "pause" | "stop"
            "surface_id": None,
            "window_query": None,
            "yolo_conf": 0.55,
            "ui_threshold": 0.74,
            "use_ocr": True,
        }
        if not self.control_file.is_file():
            _atomic_write_json(self.control_file, default_ctrl)
            return default_ctrl
        try:
            loaded = json.loads(self.control_file.read_text(encoding="utf-8"))
            default_ctrl.update(loaded)
        except Exception:
            pass
        return default_ctrl

    def _reload_control_if_changed(self, runner: HlddzAutomationRunner | None = None) -> dict:
        if not self.control_file.is_file():
            return self._control
        mtime = self.control_file.stat().st_mtime
        if mtime <= self._control_mtime:
            return self._control
        self._control_mtime = mtime
        try:
            data = json.loads(self.control_file.read_text(encoding="utf-8"))
            self._control.update(data)
            self.card_detector.conf_threshold = float(self._control.get("yolo_conf", 0.55))
            self.ui_detector.default_threshold = float(self._control.get("ui_threshold", 0.75))
            if runner is not None:
                mode = str(self._control.get("mode", "auto"))
                if mode in ("auto", "assist"):
                    runner.cfg.mode = mode
                runner.cfg.use_system_ocr = bool(self._control.get("use_ocr", False))
        except Exception:
            pass
        return self._control

    def _dump_windows_list(self) -> list[TargetSurface]:
        surfaces = self.adapter.list_surfaces()
        _atomic_write_json(self.windows_file, [asdict(s) for s in surfaces])
        return surfaces

    def run(self) -> int:
        print("=" * 68)
        print("  EasyCardAI —《欢乐斗地主》全自动视觉对弈与实时遥测守护进程")
        print("=" * 68)

        perms = self.adapter.ensure_permissions(prompt=True)
        print(f"[权限检查] 屏幕录制: {'已授权' if perms['screen_capture'] else '未授权(请在系统弹窗点允许)'} | "
              f"辅助功能: {'已授权' if perms['accessibility'] else '未授权(自动点击需在系统设置开启)'}")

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

            if target is None:
                _atomic_write_json(
                    self.status_file,
                    {
                        "state": "waiting_for_window",
                        "permissions": perms,
                        "visible_window_count": len(surfaces),
                        "hint": "未找到欢乐斗地主窗口，若尚未授权『屏幕录制』请授权后保持窗口未最小化",
                        "updated_at": time.time(),
                    },
                )
                print(f"\r[等待窗口] 当前可见窗口数: {len(surfaces)} (正在自动搜索《欢乐斗地主》窗口...)", end="", flush=True)
                time.sleep(1.5)
                perms = self.adapter.ensure_permissions(prompt=False)
                continue

            print(f"\n[已锁定窗口] {target.display_label}")
            cfg = RunnerConfig(
                mode="assist" if ctrl.get("mode") == "assist" else "auto",
                poll_interval=0.25,
                confirm_frames=2,
                use_system_ocr=bool(ctrl.get("use_ocr", False)),
                continuous_games=True,
            )
            runner = _TelemetryRunner(
                daemon=self,
                platform=self.adapter,
                card_detector=self.card_detector,
                ui_detector=self.ui_detector,
                agent=self.agent,
                recorder=self.recorder,
                config=cfg,
            )
            try:
                # Save immediate initial snapshot before entering game loop
                runner.inspect_once(target, out_image_path=self.ann_img_file)
                runner.run_forever(target)
                return 0
            except RuntimeError as exc:
                _atomic_write_json(
                    self.status_file,
                    {"state": "window_lost_or_error", "error": str(exc), "updated_at": time.time()},
                )
                print(f"\n[重连] 窗口变化或截图异常 ({exc})，2 秒后自动重新锁定窗口...")
                time.sleep(2.0)


class _TelemetryRunner(HlddzAutomationRunner):
    """Subclass of `HlddzAutomationRunner` streaming live status & annotated frames on every `perceive()`."""

    def __init__(self, daemon: LiveBridgeDaemon, **kwargs) -> None:
        super().__init__(**kwargs)
        self._daemon = daemon

    def perceive(self, surface: TargetSurface):
        ctrl = self._daemon._reload_control_if_changed(runner=self)
        while ctrl.get("mode") == "pause":
            time.sleep(0.5)
            ctrl = self._daemon._reload_control_if_changed(runner=self)

        frame, cards_snap, ui_snap = super().perceive(surface)
        now = time.time()
        if now - self._daemon._last_img_dump >= 1.2:
            self._daemon._last_img_dump = now
            self._daemon._dump_windows_list()
            raw_tmp = self._daemon.raw_img_file.with_name("latest_raw.tmp.png")
            ann_tmp = self._daemon.ann_img_file.with_name("latest_annotated.tmp.png")
            frame.pil_image.save(raw_tmp)
            raw_tmp.replace(self._daemon.raw_img_file)
            banner = f"Mode={self.cfg.mode} | Hand({len(cards_snap.hand_str)})={cards_snap.hand_str} | Bottom={cards_snap.bottom_str}"
            ann = render_diagnostic_image(frame.bgr_image, cards_snap, ui_snap, banner_text=banner)
            cv2.imwrite(str(ann_tmp), ann)
            ann_tmp.replace(self._daemon.ann_img_file)

        _atomic_write_json(
            self._daemon.status_file,
            {
                "state": "running",
                "mode": self.cfg.mode,
                "surface": asdict(frame.surface),
                "pixel_size": [frame.pixel_width, frame.pixel_height],
                "yolo_ms": round(cards_snap.inference_ms, 2),
                "hand_cards": cards_snap.hand_str,
                "hand_count": len(cards_snap.hand_str),
                "selected_cards": cards_snap.selected_hand_str,
                "bottom_cards": cards_snap.bottom_str,
                "left_played": cards_snap.left_played_str,
                "self_played": cards_snap.self_played_str,
                "right_played": cards_snap.right_played_str,
                "ui_buttons": sorted(ui_snap.matches.keys()),
                "updated_at": now,
            },
        )
        return frame, cards_snap, ui_snap
