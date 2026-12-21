"""Android / Redroid (Jetson Thor ARM64 container or USB/Wi-Fi device) PlatformAdapter via ADB.

Note: Android ADB `input tap` & `screencap` always execute 100% inside the virtual Android display
buffer without touching the host OS mouse cursor or window focus.
"""

from __future__ import annotations

import io
import re
import subprocess
import time
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from .base import CapturedSurfaceFrame, PlatformAdapter, TargetSurface


class AndroidAdbPlatformAdapter(PlatformAdapter):
    """Cross-platform Android adapter (works on macOS, Linux/Jetson Thor Redroid, and Windows)."""

    platform_name = "android"

    def __init__(self, adb_bin: str = "adb") -> None:
        self.adb_bin = adb_bin

    def _adb(self, serial: str | None, *args: str) -> bytes:
        cmd = [self.adb_bin]
        if serial:
            cmd.extend(["-s", serial])
        cmd.extend(args)
        res = subprocess.run(cmd, capture_output=True, check=True)
        return res.stdout

    def _screen_size(self, serial: str) -> tuple[int, int]:
        out = self._adb(serial, "shell", "wm", "size").decode("utf-8", errors="ignore")
        m = re.search(r"(\d+)x(\d+)", out)
        if not m:
            return 1920, 1080
        w, h = int(m.group(1)), int(m.group(2))
        return (max(w, h), min(w, h))

    def list_surfaces(self) -> list[TargetSurface]:
        out = self._adb(None, "devices", "-l").decode("utf-8", errors="ignore")
        surfaces: list[TargetSurface] = []
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                serial = parts[0]
                model = next((p.split(":", 1)[1] for p in parts[2:] if p.startswith("model:")), "AndroidDevice")
                w, h = self._screen_size(serial)
                surfaces.append(
                    TargetSurface(
                        surface_id=serial,
                        platform=self.platform_name,
                        owner="adb",
                        title=model,
                        x=0.0,
                        y=0.0,
                        width=float(w),
                        height=float(h),
                    )
                )
        return surfaces

    def find_game_surface(
        self,
        surface_id: str | None = None,
        query: str | None = None,
        keywords: Sequence[str] = (),
    ) -> TargetSurface | None:
        surfaces = self.list_surfaces()
        if not surfaces:
            return None
        if surface_id:
            return next((s for s in surfaces if s.surface_id == surface_id), None)
        if query:
            q = query.lower()
            return next((s for s in surfaces if q in s.surface_id.lower() or q in s.title.lower()), None)
        return surfaces[0]

    def capture_surface(self, surface: TargetSurface, max_width: int = 1600) -> CapturedSurfaceFrame:
        png_bytes = self._adb(surface.surface_id, "exec-out", "screencap", "-p")
        pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        pil_img.load()
        orig_w, orig_h = pil_img.size
        bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        if max_width > 0 and orig_w > max_width:
            scale = max_width / float(orig_w)
            nw = max_width
            nh = max(1, int(round(orig_h * scale)))
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        w, h = pil_img.size
        updated_surface = TargetSurface(
            surface_id=surface.surface_id,
            platform=self.platform_name,
            owner=surface.owner,
            title=surface.title,
            x=0.0,
            y=0.0,
            width=float(orig_w),
            height=float(orig_h),
        )
        return CapturedSurfaceFrame(
            surface=updated_surface,
            pil_image=pil_img,
            bgr_image=bgr,
            pixel_width=w,
            pixel_height=h,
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
        px = int(round(min(max(norm_x, 0.01), 0.99) * surface.width))
        py = int(round(min(max(norm_y, 0.01), 0.99) * surface.height))
        clicks = 2 if double_click else 1
        for _ in range(clicks):
            if hold_ms and hold_ms >= 35:
                self._adb(surface.surface_id, "shell", "input", "swipe", str(px), str(py), str(px), str(py), str(hold_ms))
            else:
                self._adb(surface.surface_id, "shell", "input", "tap", str(px), str(py))
        return float(px), float(py)
