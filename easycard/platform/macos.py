"""macOS PlatformAdapter using Apple's official ScreenCaptureKit, CoreGraphics, AppKit, and Vision APIs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .base import CapturedSurfaceFrame, OcrSpan, PlatformAdapter, TargetSurface

PLATFORM_DIR = Path(__file__).resolve().parent
SWIFT_SRC = PLATFORM_DIR / "macos_bridge.swift"
BRIDGE_BIN = PLATFORM_DIR / "bin" / "macos_bridge"

DEFAULT_MACOS_HLDDZ_KEYWORDS: tuple[str, ...] = (
    "欢乐斗地主",
    "斗地主",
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
    """Official macOS implementation backed by `ScreenCaptureKit` + `CoreGraphics` (`CGEvent`)."""

    platform_name = "macos"

    def __init__(self) -> None:
        self.bin_path = self._ensure_binary()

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

    def ensure_permissions(self, prompt: bool = True) -> dict[str, bool]:
        cmd = [str(self.bin_path), "permissions"]
        if prompt:
            cmd.append("--prompt")
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        raw = json.loads(res.stdout.strip() or "{}")
        return {
            "screen_capture": bool(raw.get("screen_capture", False)),
            "accessibility": bool(raw.get("accessibility", False)),
        }

    def list_surfaces(self) -> list[TargetSurface]:
        res = subprocess.run(
            [str(self.bin_path), "list-windows"],
            capture_output=True,
            text=True,
            check=True,
        )
        raw = json.loads(res.stdout.strip() or "[]")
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
            return None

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

    def capture_surface(self, surface: TargetSurface) -> CapturedSurfaceFrame:
        with tempfile.NamedTemporaryFile(prefix="easycard_mac_", suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cmd = [
                str(self.bin_path),
                "capture",
                "--window-id",
                str(surface.surface_id),
                "--out",
                tmp_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            payload = json.loads(res.stdout.strip())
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
            pil_img = Image.open(tmp_path).convert("RGB")
            pil_img.load()
            bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            return CapturedSurfaceFrame(
                surface=refreshed,
                pil_image=pil_img,
                bgr_image=bgr,
                pixel_width=int(payload["pixel_width"]),
                pixel_height=int(payload["pixel_height"]),
                timestamp=time.time(),
            )
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def click_normalized(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        activate: bool = True,
        double_click: bool = False,
    ) -> tuple[float, float]:
        cx = min(max(norm_x, 0.01), 0.99)
        cy = min(max(norm_y, 0.01), 0.99)
        screen_x = surface.x + cx * surface.width
        screen_y = surface.y + cy * surface.height
        cmd = [
            str(self.bin_path),
            "click",
            "--x", f"{screen_x:.1f}",
            "--y", f"{screen_y:.1f}",
        ]
        if activate and surface.pid > 0:
            cmd.extend(["--pid", str(surface.pid)])
        if double_click:
            cmd.append("--double")
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return screen_x, screen_y

    def ocr_frame(self, frame: CapturedSurfaceFrame) -> list[OcrSpan]:
        with tempfile.NamedTemporaryFile(prefix="easycard_ocr_", suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            frame.pil_image.save(tmp_path)
            res = subprocess.run(
                [str(self.bin_path), "ocr", "--image", tmp_path],
                capture_output=True,
                text=True,
                check=True,
            )
            raw = json.loads(res.stdout.strip() or "[]")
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
                for item in raw
            ]
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
