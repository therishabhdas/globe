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
    pinch_a: tuple[float, float] | None = None
    pinch_b: tuple[float, float] | None = None


def compute_two_hand_target(
    pinch_a: tuple[float, float],
    pinch_b: tuple[float, float],
    frame_width: int,
    frame_height: int,
    scale_factor: float = 0.45,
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
    radius = min(max_radius_px, max(0.0, distance * scale_factor))
    return center, radius


class TwoHandGlobeController:
    """Controls globe visibility, smoothed position, and smoothed scale from two hands."""

    def __init__(
        self,
        smoothing: float = 0.35,
        enter_threshold: float = 0.35,
        exit_threshold: float = 0.48,
        scale_factor: float = 0.45,
        max_radius_px: float = 320.0,
        position_deadzone_px: float = 2.0,
        radius_deadzone_px: float = 1.5,
    ) -> None:
        if not 0.0 < smoothing <= 1.0:
            raise ValueError(f"smoothing must be in (0, 1], got {smoothing}")

        self.smoothing = smoothing
        self.scale_factor = scale_factor
        self.max_radius_px = max_radius_px
        self.position_deadzone_px = position_deadzone_px
        self.radius_deadzone_px = radius_deadzone_px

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

    @staticmethod
    def _assign_hands_by_handedness(
        hands: Sequence,
    ) -> tuple[Sequence[Sequence[float]] | None, Sequence[Sequence[float]] | None]:
        """Assign up to two hands to (left_slot, right_slot) using handedness with fallback."""
        slots: list[Sequence[Sequence[float]] | None] = [None, None]
        unassigned: list[Sequence[Sequence[float]]] = []

        for hand in hands[:2]:
            lms = getattr(hand, "landmarks", hand)
            label = getattr(hand, "handedness", "Unknown")
            if label == "Left" and slots[0] is None:
                slots[0] = lms
            elif label == "Right" and slots[1] is None:
                slots[1] = lms
            else:
                unassigned.append(lms)

        for lms in unassigned:
            if slots[0] is None:
                slots[0] = lms
            elif slots[1] is None:
                slots[1] = lms

        return slots[0], slots[1]

    def update(
        self,
        hands: Sequence,
        frame_width: int,
        frame_height: int,
    ) -> GlobeTransform:
        """Update controller state from detected hands and return GlobeTransform."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")

        left_lms, right_lms = self._assign_hands_by_handedness(hands)
        if left_lms is None or right_lms is None:
            self._detectors[0].update(left_lms)
            self._detectors[1].update(right_lms)
            self._center_px = None
            self._radius_px = None
            return GlobeTransform(visible=False, center_px=(0.0, 0.0), radius_px=0.0)

        aspect_ratio = frame_width / frame_height
        res_a = self._detectors[0].update(left_lms, aspect_ratio=aspect_ratio)
        res_b = self._detectors[1].update(right_lms, aspect_ratio=aspect_ratio)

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
            max_radius_px=self.max_radius_px,
        )

        if self._center_px is None or self._radius_px is None:
            self._center_px = target_center
            self._radius_px = target_radius
        else:
            a = self.smoothing
            if (
                math.hypot(
                    target_center[0] - self._center_px[0],
                    target_center[1] - self._center_px[1],
                )
                >= self.position_deadzone_px
            ):
                self._center_px = (
                    self._center_px[0] + a * (target_center[0] - self._center_px[0]),
                    self._center_px[1] + a * (target_center[1] - self._center_px[1]),
                )
            if (
                target_radius == 0.0
                or abs(target_radius - self._radius_px) >= self.radius_deadzone_px
            ):
                self._radius_px = self._radius_px + a * (target_radius - self._radius_px)

        return GlobeTransform(
            visible=True,
            center_px=self._center_px,
            radius_px=self._radius_px,
            pinch_a=res_a.pinch_point,
            pinch_b=res_b.pinch_point,
        )
