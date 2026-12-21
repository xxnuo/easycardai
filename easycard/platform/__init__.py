"""Platform factory resolving `PlatformAdapter` without leaking OS dependencies to upper layers."""

from __future__ import annotations

import sys

from .android_adb import AndroidAdbPlatformAdapter
from .base import (
    CapturedSurfaceFrame,
    HumanInputState,
    OcrSpan,
    PlatformAdapter,
    TargetSurface,
)
from .linux import LinuxPlatformAdapter
from .macos import MacOSPlatformAdapter
from .windows import WindowsPlatformAdapter


def create_platform_adapter(platform_name: str = "auto") -> PlatformAdapter:
    """Instantiate the requested or host-native `PlatformAdapter`."""
    name = platform_name.strip().lower()
    if name == "auto":
        if sys.platform == "darwin":
            return MacOSPlatformAdapter()
        if sys.platform.startswith("win"):
            return WindowsPlatformAdapter()
        return LinuxPlatformAdapter()

    if name in ("macos", "darwin", "mac"):
        return MacOSPlatformAdapter()
    if name in ("android", "adb", "redroid"):
        return AndroidAdbPlatformAdapter()
    if name in ("windows", "win32", "win"):
        return WindowsPlatformAdapter()
    if name in ("linux", "x11", "wayland"):
        return LinuxPlatformAdapter()
    raise ValueError(f"Unsupported platform adapter: {platform_name!r}")


__all__ = [
    "AndroidAdbPlatformAdapter",
    "CapturedSurfaceFrame",
    "HumanInputState",
    "LinuxPlatformAdapter",
    "MacOSPlatformAdapter",
    "OcrSpan",
    "PlatformAdapter",
    "TargetSurface",
    "WindowsPlatformAdapter",
    "create_platform_adapter",
]
