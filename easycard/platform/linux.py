"""Linux Desktop (X11 / Wayland) PlatformAdapter extension point.

Note: For Jetson Thor running Android games inside Redroid containers, prefer `AndroidAdbPlatformAdapter`.
"""

from __future__ import annotations

from typing import Sequence

from .base import CapturedSurfaceFrame, PlatformAdapter, TargetSurface


class LinuxPlatformAdapter(PlatformAdapter):
    """Reserved Linux desktop window adapter (X11 XGetImage/xdotool or Wayland PipeWire/ydotool)."""

    platform_name = "linux"

    def list_surfaces(self) -> list[TargetSurface]:
        raise NotImplementedError("LinuxPlatformAdapter: wire python-xlib / wmctrl or use --platform android for Redroid.")

    def find_game_surface(
        self,
        surface_id: str | None = None,
        query: str | None = None,
        keywords: Sequence[str] = (),
    ) -> TargetSurface | None:
        raise NotImplementedError("LinuxPlatformAdapter: wire X11 window search or use --platform android for Redroid.")

    def capture_surface(self, surface: TargetSurface, max_width: int = 1600) -> CapturedSurfaceFrame:
        raise NotImplementedError("LinuxPlatformAdapter: wire XComposite / PipeWire capture.")

    def click_normalized(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        activate: bool = False,
        double_click: bool = False,
        restore_cursor: bool = True,
        abort_if_human_active_within: float = 0.45,
    ) -> tuple[float, float]:
        raise NotImplementedError("LinuxPlatformAdapter: wire XTestFakeButtonEvent / ydotool.")
