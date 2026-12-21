"""macOS PlatformAdapter using Apple's official ScreenCaptureKit, CoreGraphics, AppKit, and Vision APIs."""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from .base import (
    CapturedSurfaceFrame,
    HumanInputState,
    OcrSpan,
    PlatformAdapter,
    TargetSurface,
)

PLATFORM_DIR = Path(__file__).resolve().parent
SWIFT_SRC = PLATFORM_DIR / "macos_bridge.swift"
BRIDGE_BIN = PLATFORM_DIR / "bin" / "macos_bridge"

DEFAULT_MACOS_HLDDZ_KEYWORDS: tuple[str, ...] = (
    "欢乐斗地主",
    "斗地主",
    "腾讯应用宝",
    "wechatappex",
    "小程序",
    "iphone mirroring",
    "iphone 镜像",
    "playcover",
    "mumu",
    "qq",
    "微信",
    "wechat",
)


class MacOSPlatformAdapter(PlatformAdapter):
    """Official macOS implementation backed by persistent `macos_bridge serve` (`ScreenCaptureKit` + `Vision` + `CGEvent`)."""

    platform_name = "macos"

    def __init__(self) -> None:
        self.bin_path = self._ensure_binary()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    @staticmethod
    def _ensure_binary() -> Path:
        needs_build = not (BRIDGE_BIN.is_file() and os.access(BRIDGE_BIN, os.X_OK))
        if not needs_build and SWIFT_SRC.is_file():
            needs_build = SWIFT_SRC.stat().st_mtime > BRIDGE_BIN.stat().st_mtime
        if needs_build:
            BRIDGE_BIN.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["/usr/bin/swiftc", "-O", str(SWIFT_SRC), "-o", str(BRIDGE_BIN)],
                check=True,
            )
        return BRIDGE_BIN

    def _ensure_server(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._proc = subprocess.Popen(
            [str(self.bin_path), "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return self._proc

    def _rpc(self, payload: dict[str, Any]) -> Any:
        with self._lock:
            for attempt in range(2):
                proc = self._ensure_server()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if not line:
                        raise BrokenPipeError("macos_bridge serve closed stdout")
                    return json.loads(line)
                except Exception:
                    self._kill_proc_unlocked()
                    if attempt == 1:
                        raise
            raise RuntimeError("macos_bridge RPC failed")

    def _kill_proc_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write('{"cmd":"quit"}\n')
                        self._proc.stdin.flush()
                except Exception:
                    pass
            self._kill_proc_unlocked()

    def ensure_permissions(self, prompt: bool = True) -> dict[str, bool]:
        raw = self._rpc({"cmd": "permissions", "prompt": bool(prompt)})
        return {
            "screen_capture": bool(raw.get("screen_capture", False)),
            "accessibility": bool(raw.get("accessibility", False)),
        }

    def list_surfaces(self) -> list[TargetSurface]:
        raw = self._rpc({"cmd": "list_windows"}) or []
        return [
            TargetSurface(
                surface_id=str(item["id"]),
                platform=self.platform_name,
                owner=str(item["owner"]),
                title=str(item["title"]),
                x=float(item["x"]),
                y=float(item["y"]),
                width=float(item["width"]),
                height=float(item["height"]),
                pid=int(item.get("pid", 0)),
            )
            for item in raw
        ]

    def find_game_surface(
        self,
        surface_id: str | None = None,
        query: str | None = None,
        keywords: Sequence[str] = DEFAULT_MACOS_HLDDZ_KEYWORDS,
    ) -> TargetSurface | None:
        surfaces = self.list_surfaces()
        if surface_id is not None:
            for s in surfaces:
                if s.surface_id == str(surface_id):
                    return s

        if query:
            q = query.lower()
            matches = [s for s in surfaces if q in s.title.lower() or q in s.owner.lower()]
            if matches:
                landscape = [s for s in matches if s.width > s.height * 1.15]
                pool = landscape if landscape else matches
                return max(pool, key=lambda s: s.width * s.height)
            return None

        kw_list = keywords if keywords else DEFAULT_MACOS_HLDDZ_KEYWORDS
        for kw in kw_list:
            kw_l = kw.lower()
            candidates = [
                s for s in surfaces
                if (kw_l in s.title.lower() or kw_l in s.owner.lower())
                and s.width >= 480 and s.height >= 300
            ]
            if candidates:
                landscape = [s for s in candidates if s.width > s.height * 1.15]
                pool = landscape if landscape else candidates
                return max(pool, key=lambda s: s.width * s.height)
        return None

    @staticmethod
    def _parse_human_state(raw: dict[str, Any] | None) -> HumanInputState:
        if not raw:
            return HumanInputState()
        idle = float(raw.get("idle_seconds", 999.0))
        g_idle = float(raw.get("game_click_idle_seconds", 999.0))
        return HumanInputState(
            idle_seconds=idle,
            game_click_idle_seconds=g_idle,
            cursor_xy=(float(raw.get("cursor_x", 0.0)), float(raw.get("cursor_y", 0.0))),
            cursor_in_surface=bool(raw.get("cursor_in_surface", False)),
            frontmost_is_target=bool(raw.get("frontmost_is_target", True)),
            surface_occluded=bool(raw.get("surface_occluded", False)),
            mouse_buttons_down=int(raw.get("mouse_buttons_down", 0)),
        )

    @staticmethod
    def _parse_ocr_items(raw_list: list[dict[str, Any]] | None) -> list[OcrSpan]:
        if not raw_list:
            return []
        return [
            OcrSpan(
                text=str(item["text"]),
                confidence=float(item["confidence"]),
                bbox=(
                    float(item["bbox"][0]),
                    float(item["bbox"][1]),
                    float(item["bbox"][2]),
                    float(item["bbox"][3]),
                ),
            )
            for item in raw_list
        ]

    def get_human_input_state(self, surface: TargetSurface | None = None) -> HumanInputState:
        wid = int(surface.surface_id) if (surface and surface.surface_id.isdigit()) else None
        raw = self._rpc({"cmd": "human_state", "window_id": wid})
        return self._parse_human_state(raw)

    def capture_and_perceive_native(
        self,
        surface: TargetSurface,
        with_ocr: bool = True,
        max_width: int = 1360,
    ) -> tuple[CapturedSurfaceFrame, list[OcrSpan], HumanInputState]:
        payload = self._rpc(
            {
                "cmd": "capture_and_ocr" if with_ocr else "capture",
                "window_id": int(surface.surface_id),
                "max_width": int(max_width),
                "with_ocr": bool(with_ocr),
                "fast_ocr": False,
                "format": "jpeg",
            }
        )
        if not payload.get("ok"):
            raise RuntimeError(payload.get("error") or "macOS window capture failed")

        w = payload["window"]
        refreshed = TargetSurface(
            surface_id=str(w["id"]),
            platform=self.platform_name,
            owner=str(w["owner"]),
            title=str(w["title"]),
            x=float(w["x"]),
            y=float(w["y"]),
            width=float(w["width"]),
            height=float(w["height"]),
            pid=int(w.get("pid", 0)),
        )
        img_path = str(payload["image_path"])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode captured frame at {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        frame = CapturedSurfaceFrame(
            surface=refreshed,
            pil_image=pil_img,
            bgr_image=bgr,
            pixel_width=int(payload["pixel_width"]),
            pixel_height=int(payload["pixel_height"]),
            timestamp=time.time(),
        )
        ocr_spans = self._parse_ocr_items(payload.get("ocr"))
        human_state = self._parse_human_state(payload.get("human"))
        return frame, ocr_spans, human_state

    def capture_surface(self, surface: TargetSurface, max_width: int = 1360) -> CapturedSurfaceFrame:
        frame, _, _ = self.capture_and_perceive_native(surface, with_ocr=False, max_width=max_width)
        return frame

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
        cx = min(max(norm_x, 0.01), 0.99)
        cy = min(max(norm_y, 0.01), 0.99)
        screen_x = surface.x + cx * surface.width
        screen_y = surface.y + cy * surface.height
        payload: dict[str, Any] = {
            "cmd": "click",
            "x": round(screen_x, 2),
            "y": round(screen_y, 2),
            "window_id": int(surface.surface_id) if surface.surface_id.isdigit() else None,
            "pid": int(surface.pid) if surface.pid > 0 else None,
            "activate": bool(activate),
            "double_click": bool(double_click),
            "restore_cursor": bool(restore_cursor),
            "abort_human_within": float(abort_if_human_active_within),
            "move_steps": int(move_steps),
            "background_only": bool(background_only),
        }
        if hold_ms is not None:
            payload["hold_ms"] = int(hold_ms)
        res = self._rpc(payload)
        if not res.get("ok", False):
            return -1.0, -1.0
        return screen_x, screen_y

    def ocr_frame(self, frame: CapturedSurfaceFrame) -> list[OcrSpan]:
        with tempfile.NamedTemporaryFile(prefix="easycard_ocr_", suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, frame.bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            raw = self._rpc({"cmd": "ocr", "image": tmp_path, "fast_ocr": False})
            return self._parse_ocr_items(raw)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
