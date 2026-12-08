from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

from src.fist import compute_fist_center_and_size, is_closed_fist
from src.pinch import PinchDetector

InteractionMode = Literal["none", "scale", "rotate"]


@dataclass(frozen=True)
class InteractionState:
    """Computed globe transform and right-hand context-sensitive mode."""

    visible: bool
    center_px: tuple[float, float]
    radius_px: float
    mode: InteractionMode
    right_pinch_point: tuple[float, float] | None


class FistContextInteractionController:
    """Left closed fist anchors globe; right pinch scales (near) or rotates (far)."""

    def __init__(
        self,
        smoothing: float = 0.35,
        scale_factor: float = 0.9,
        max_radius_px: float = 320.0,
        position_deadzone_px: float = 2.0,
        radius_deadzone_px: float = 1.5,
        enter_scale_dist: float = 0.22,
        exit_scale_dist: float = 0.28,
        scale_sensitivity: float = 2.0,
        min_manual_scale: float = 0.2,
        max_manual_scale: float = 3.0,
        pinch_scale_deadzone: float = 0.01,
        pinch_enter_threshold: float = 0.35,
        pinch_exit_threshold: float = 0.48,
    ) -> None:
        if not 0.0 < smoothing <= 1.0:
            raise ValueError(f"smoothing must be in (0, 1], got {smoothing}")
        if enter_scale_dist >= exit_scale_dist:
            raise ValueError("enter_scale_dist must be < exit_scale_dist for hysteresis.")

        self.smoothing = smoothing
        self.scale_factor = scale_factor
        self.max_radius_px = max_radius_px
        self.position_deadzone_px = position_deadzone_px
        self.radius_deadzone_px = radius_deadzone_px
        self.enter_scale_dist = enter_scale_dist
        self.exit_scale_dist = exit_scale_dist
        self.scale_sensitivity = scale_sensitivity
        self.min_manual_scale = min_manual_scale
        self.max_manual_scale = max_manual_scale
        self.pinch_scale_deadzone = pinch_scale_deadzone

        self._right_pinch = PinchDetector(
            enter_threshold=pinch_enter_threshold,
            exit_threshold=pinch_exit_threshold,
        )
        self._center_px: tuple[float, float] | None = None
        self._radius_px: float | None = None
        self._manual_scale: float = 1.0
        self._mode: InteractionMode = "none"
        self._prev_pinch_dist: float | None = None

    def reset(self) -> None:
        """Reset all tracking, mode, and smoothed transform state."""
        self._right_pinch.reset()
        self._center_px = None
        self._radius_px = None
        self._manual_scale = 1.0
        self._mode = "none"
        self._prev_pinch_dist = None

    @staticmethod
    def _find_hands_by_handedness(
        hands: Sequence,
    ) -> tuple[Sequence[Sequence[float]] | None, Sequence[Sequence[float]] | None]:
        left_lms: Sequence[Sequence[float]] | None = None
        right_lms: Sequence[Sequence[float]] | None = None

        for hand in hands:
            label = getattr(hand, "handedness", "Unknown")
            lms = getattr(hand, "landmarks", hand)
            if label == "Left" and left_lms is None:
                left_lms = lms
            elif label == "Right" and right_lms is None:
                right_lms = lms

        return left_lms, right_lms

    def _select_mode(
        self,
        right_active: bool,
        right_point: tuple[float, float] | None,
        fist_center_px: tuple[float, float],
        frame_width: int,
        frame_height: int,
    ) -> InteractionMode:
        if not right_active or right_point is None:
            return "none"

        fist_nx = fist_center_px[0] / frame_width
        fist_ny = fist_center_px[1] / frame_height
        aspect_ratio = frame_width / frame_height
        dist = math.hypot(
            (right_point[0] - fist_nx) * aspect_ratio,
            right_point[1] - fist_ny,
        )

        if self._mode == "scale":
            return "rotate" if dist > self.exit_scale_dist else "scale"
        if self._mode == "rotate":
            return "scale" if dist < self.enter_scale_dist else "rotate"
        return "scale" if dist < self.enter_scale_dist else "rotate"

    def update(
        self,
        hands: Sequence,
        frame_width: int,
        frame_height: int,
    ) -> InteractionState:
        """Update interaction state from detected hands."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive.")

        aspect_ratio = frame_width / frame_height
        left_lms, right_lms = self._find_hands_by_handedness(hands)

        right_res = self._right_pinch.update(right_lms, aspect_ratio=aspect_ratio)
        right_active = right_res.is_pinching
        right_point = right_res.pinch_point if right_active else None

        if left_lms is None or not is_closed_fist(left_lms, aspect_ratio=aspect_ratio):
            self._center_px = None
            self._radius_px = None
            self._mode = "none"
            self._prev_pinch_dist = None
            return InteractionState(
                visible=False,
                center_px=(0.0, 0.0),
                radius_px=0.0,
                mode="none",
                right_pinch_point=right_point,
            )

        target_center, fist_width_px = compute_fist_center_and_size(
            left_lms, frame_width=frame_width, frame_height=frame_height
        )

        new_mode = self._select_mode(
            right_active, right_point, target_center, frame_width, frame_height
        )
        if new_mode != self._mode:
            self._mode = new_mode
            self._prev_pinch_dist = None

        if self._mode == "scale":
            if self._prev_pinch_dist is None:
                self._prev_pinch_dist = right_res.normalized_distance
            else:
                d_pinch = right_res.normalized_distance - self._prev_pinch_dist
                self._prev_pinch_dist = right_res.normalized_distance
                if abs(d_pinch) >= self.pinch_scale_deadzone:
                    self._manual_scale = max(
                        self.min_manual_scale,
                        min(
                            self.max_manual_scale,
                            self._manual_scale + d_pinch * self.scale_sensitivity,
                        ),
                    )
        else:
            self._prev_pinch_dist = None

        base_radius = max(0.0, fist_width_px * self.scale_factor)
        target_radius = min(self.max_radius_px, base_radius * self._manual_scale)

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
            if abs(target_radius - self._radius_px) >= self.radius_deadzone_px:
                self._radius_px = self._radius_px + a * (target_radius - self._radius_px)

        return InteractionState(
            visible=True,
            center_px=self._center_px,
            radius_px=self._radius_px,
            mode=self._mode,
            right_pinch_point=right_point,
        )
