"""Windows PlatformAdapter extension point (Win32 PrintWindow + PostMessage/SendMessage + GetLastInputInfo)."""

from __future__ import annotations

from typing import Sequence

from .base import CapturedSurfaceFrame, PlatformAdapter, TargetSurface


class WindowsPlatformAdapter(PlatformAdapter):
    """Reserved Windows adapter implementing `PlatformAdapter` (for Win32 / UnityWndClass / WeChat PC)."""

    platform_name = "windows"

    def list_surfaces(self) -> list[TargetSurface]:
        raise NotImplementedError("WindowsPlatformAdapter: wire pywin32 EnumWindows / GetWindowRect on Windows.")

    def find_game_surface(
        self,
        surface_id: str | None = None,
        query: str | None = None,
        keywords: Sequence[str] = (),
    ) -> TargetSurface | None:
        raise NotImplementedError("WindowsPlatformAdapter: wire FindWindow / EnumWindows on Windows.")

    def capture_surface(self, surface: TargetSurface, max_width: int = 1600) -> CapturedSurfaceFrame:
        raise NotImplementedError("WindowsPlatformAdapter: wire user32.PrintWindow(hwnd, hdc, PW_RENDERFULLCONTENT).")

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
        raise NotImplementedError("WindowsPlatformAdapter: wire SendMessage WM_LBUTTONDOWN / WM_LBUTTONUP.")
