from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from src.pinch import PinchDetector


@dataclass(frozen=True)
class GlobeTransform:
    """Computed visibility, center (pixels), and radius (pixels) of the globe."""

    visible: bool
    center_px: tuple[float, float]
    radius_px: float


def compute_two_hand_target(
    pinch_a: tuple[float, float],
    pinch_b: tuple[float, float],
    frame_width: int,
    frame_height: int,
    scale_factor: float = 0.45,
    min_radius_px: float = 30.0,
    max_radius_px: float = 320.0,
) -> tuple[tuple[float, float], float]:
    """Compute target (center_px, radius_px) from two normalized pinch points."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive.")

    ax = pinch_a[0] * frame_width
    ay = pinch_a[1] * frame_height
    bx = pinch_b[0] * frame_width
    by = pinch_b[1] * frame_height

    center = (0.5 * (ax + bx), 0.5 * (ay + by))
    distance = math.hypot(bx - ax, by - ay)
    radius = max(min_radius_px, min(max_radius_px, distance * scale_factor))
    return center, radius


class TwoHandGlobeController:
    """Controls globe visibility, smoothed position, and smoothed scale from two hands."""

    def __init__(
        self,
        smoothing: float = 0.35,
        enter_threshold: float = 0.35,
        exit_threshold: float = 0.48,
        scale_factor: float = 0.45,
        min_radius_px: float = 30.0,
        max_radius_px: float = 320.0,
    ) -> None:
        if not 0.0 < smoothing <= 1.0:
            raise ValueError(f"smoothing must be in (0, 1], got {smoothing}")

        self.smoothing = smoothing
        self.scale_factor = scale_factor
        self.min_radius_px = min_radius_px
        self.max_radius_px = max_radius_px

        self._detectors = [
            PinchDetector(enter_threshold=enter_threshold, exit_threshold=exit_threshold),
            PinchDetector(enter_threshold=enter_threshold, exit_threshold=exit_threshold),
        ]
        self._center_px: tuple[float, float] | None = None
        self._radius_px: float | None = None

    def reset(self) -> None:
        """Reset pinch detectors and smoothed transform state."""
        for detector in self._detectors:
            detector.reset()
        self._center_px = None
        self._radius_px = None

    def update(
        self,
        hands_landmarks: Sequence[Sequence[Sequence[float]]],
        frame_width: int,
        frame_height: int,
    ) -> GlobeTransform:
        """Update controller state from detected hands and return GlobeTransform."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")

        if len(hands_landmarks) < 2:
            self._detectors[0].update(hands_landmarks[0] if hands_landmarks else None)
            self._detectors[1].update(None)
            self._center_px = None
            self._radius_px = None
            return GlobeTransform(visible=False, center_px=(0.0, 0.0), radius_px=0.0)

        aspect_ratio = frame_width / frame_height
        res_a = self._detectors[0].update(hands_landmarks[0], aspect_ratio=aspect_ratio)
        res_b = self._detectors[1].update(hands_landmarks[1], aspect_ratio=aspect_ratio)

        if not (res_a.is_pinching and res_b.is_pinching):
            self._center_px = None
            self._radius_px = None
            return GlobeTransform(visible=False, center_px=(0.0, 0.0), radius_px=0.0)

        target_center, target_radius = compute_two_hand_target(
            res_a.pinch_point,
            res_b.pinch_point,
            frame_width=frame_width,
            frame_height=frame_height,
            scale_factor=self.scale_factor,
            min_radius_px=self.min_radius_px,
            max_radius_px=self.max_radius_px,
        )

        if self._center_px is None or self._radius_px is None:
            self._center_px = target_center
            self._radius_px = target_radius
        else:
            a = self.smoothing
            self._center_px = (
                self._center_px[0] + a * (target_center[0] - self._center_px[0]),
                self._center_px[1] + a * (target_center[1] - self._center_px[1]),
            )
            self._radius_px = self._radius_px + a * (target_radius - self._radius_px)

        return GlobeTransform(
            visible=True,
            center_px=self._center_px,
            radius_px=self._radius_px,
        )
