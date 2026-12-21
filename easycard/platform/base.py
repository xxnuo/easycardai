"""OS-agnostic platform abstraction layer (PAL) for window/device capture, input actuation, and system OCR.

All upper layers (`vision`, `agents`, `recorder`, `runner`) depend strictly on `PlatformAdapter`
and these data structures, never on macOS / Windows / Linux / Android specifics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TargetSurface:
    """Represents a capturable and interactive game surface (desktop window or mobile screen)."""

    surface_id: str          # Window ID on desktop (e.g. "1482") or ADB serial on Android (e.g. "127.0.0.1:5555")
    platform: str            # "macos" | "windows" | "linux" | "android"
    owner: str               # Process/package owner name
    title: str               # Window title or device model
    x: float                 # Logical desktop X origin (0 on full-screen mobile)
    y: float                 # Logical desktop Y origin (0 on full-screen mobile)
    width: float             # Logical coordinate width for input events
    height: float            # Logical coordinate height for input events
    pid: int = 0             # Optional OS process ID for window activation

    @property
    def display_label(self) -> str:
        t = self.title if self.title else "(untitled)"
        return (
            f"[{self.platform}:{self.surface_id}] {self.owner} — {t} "
            f"({int(self.width)}x{int(self.height)} @ {int(self.x)},{int(self.y)})"
        )


@dataclass(frozen=True)
class CapturedSurfaceFrame:
    """A single captured RGB/BGR frame paired with its source `TargetSurface`."""

    surface: TargetSurface
    pil_image: Image.Image   # RGB PIL Image
    bgr_image: np.ndarray    # OpenCV BGR uint8 ndarray (H, W, 3)
    pixel_width: int
    pixel_height: int
    timestamp: float

    @property
    def scale_x(self) -> float:
        """Ratio of captured pixel width to logical input width (e.g. 2.0 on macOS Retina)."""
        return self.pixel_width / max(self.surface.width, 1.0)

    @property
    def scale_y(self) -> float:
        return self.pixel_height / max(self.surface.height, 1.0)


@dataclass(frozen=True)
class OcrSpan:
    """Normalized text recognition result in top-left (0..1) surface coordinates."""

    text: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in 0..1


class PlatformAdapter(ABC):
    """Abstract base interface implemented by macOS, Windows, Linux, and Android adapters."""

    platform_name: str = "abstract"

    @abstractmethod
    def list_surfaces(self) -> list[TargetSurface]:
        """Enumerate all visible/available candidate surfaces (windows or connected devices)."""

    @abstractmethod
    def find_game_surface(
        self,
        surface_id: str | None = None,
        query: str | None = None,
        keywords: Sequence[str] = (),
    ) -> TargetSurface | None:
        """Locate the target game window/device by explicit ID, substring query, or default keywords."""

    @abstractmethod
    def capture_surface(self, surface: TargetSurface) -> CapturedSurfaceFrame:
        """Capture an up-to-date RGB/BGR image of `surface` (even if occluded when OS supports it)."""

    @abstractmethod
    def click_normalized(
        self,
        surface: TargetSurface,
        norm_x: float,
        norm_y: float,
        activate: bool = True,
        double_click: bool = False,
    ) -> tuple[float, float]:
        """Dispatch a left-click / tap at normalized (0.0..1.0, 0.0..1.0) coordinates within `surface`.

        Returns the actual platform coordinates `(x, y)` dispatched.
        """

    def ocr_frame(self, frame: CapturedSurfaceFrame) -> list[OcrSpan]:
        """Optional system-native OCR capability (e.g. Apple Vision on macOS). Returns [] if unsupported."""
        return []

    def ensure_permissions(self, prompt: bool = True) -> dict[str, bool]:
        """Check or trigger native OS permission dialogs (Screen Recording / Accessibility)."""
        return {"screen_capture": True, "accessibility": True}
