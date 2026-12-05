from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8
WRIST_IDX = 0
MIDDLE_MCP_IDX = 9
MIN_LANDMARKS_REQUIRED = 10


@dataclass(frozen=True)
class PinchResult:
    """Result of evaluating a single hand's pinch state."""

    is_pinching: bool
    normalized_distance: float
    pinch_point: tuple[float, float]


def _aspect_corrected_distance(
    p1: Sequence[float],
    p2: Sequence[float],
    aspect_ratio: float,
) -> float:
    """Compute Euclidean distance between two normalized points corrected for aspect ratio."""
    dx = (float(p1[0]) - float(p2[0])) * aspect_ratio
    dy = float(p1[1]) - float(p2[1])
    return math.hypot(dx, dy)


def compute_normalized_pinch_distance(
    landmarks: Sequence[Sequence[float]],
    aspect_ratio: float = 1.0,
) -> tuple[float, tuple[float, float]] | None:
    """Return (normalized_pinch_distance, pinch_midpoint_xy) or None if invalid."""
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")

    if not landmarks or len(landmarks) < MIN_LANDMARKS_REQUIRED:
        return None

    thumb_tip = landmarks[THUMB_TIP_IDX]
    index_tip = landmarks[INDEX_TIP_IDX]
    wrist = landmarks[WRIST_IDX]
    middle_mcp = landmarks[MIDDLE_MCP_IDX]

    if any(len(pt) < 2 for pt in (thumb_tip, index_tip, wrist, middle_mcp)):
        return None

    palm_size = _aspect_corrected_distance(wrist, middle_mcp, aspect_ratio)
    if palm_size <= 1e-6:
        return None

    pinch_distance = _aspect_corrected_distance(thumb_tip, index_tip, aspect_ratio)
    midpoint = (
        0.5 * (float(thumb_tip[0]) + float(index_tip[0])),
        0.5 * (float(thumb_tip[1]) + float(index_tip[1])),
    )
    return pinch_distance / palm_size, midpoint


class PinchDetector:
    """Stateful thumb-index pinch detector with hysteresis."""

    def __init__(
        self,
        enter_threshold: float = 0.35,
        exit_threshold: float = 0.48,
    ) -> None:
        if enter_threshold <= 0.0 or exit_threshold <= 0.0:
            raise ValueError("Thresholds must be positive.")
        if enter_threshold >= exit_threshold:
            raise ValueError(
                "enter_threshold must be strictly less than exit_threshold for hysteresis."
            )
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self._is_pinching = False

    @property
    def is_pinching(self) -> bool:
        return self._is_pinching

    def reset(self) -> None:
        """Reset pinch state to unpinched."""
        self._is_pinching = False

    def update(
        self,
        landmarks: Sequence[Sequence[float]] | None,
        aspect_ratio: float = 1.0,
    ) -> PinchResult:
        """Update pinch state from normalized hand landmarks."""
        if not landmarks:
            self._is_pinching = False
            return PinchResult(
                is_pinching=False,
                normalized_distance=math.inf,
                pinch_point=(0.0, 0.0),
            )

        computed = compute_normalized_pinch_distance(landmarks, aspect_ratio=aspect_ratio)
        if computed is None:
            self._is_pinching = False
            return PinchResult(
                is_pinching=False,
                normalized_distance=math.inf,
                pinch_point=(0.0, 0.0),
            )

        norm_dist, midpoint = computed
        if self._is_pinching:
            if norm_dist > self.exit_threshold:
                self._is_pinching = False
        else:
            if norm_dist < self.enter_threshold:
                self._is_pinching = True

        return PinchResult(
            is_pinching=self._is_pinching,
            normalized_distance=norm_dist,
            pinch_point=midpoint,
        )
