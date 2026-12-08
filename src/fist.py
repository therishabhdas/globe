from __future__ import annotations

import math
from typing import Sequence

WRIST_IDX = 0
INDEX_MCP_IDX = 5
PINKY_MCP_IDX = 17

FINGER_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 8),   # Index
    (9, 12),  # Middle
    (13, 16), # Ring
    (17, 20), # Pinky
)
FIST_ANCHOR_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)


def _dist_2d(
    p1: Sequence[float],
    p2: Sequence[float],
    aspect_ratio: float = 1.0,
) -> float:
    dx = (float(p1[0]) - float(p2[0])) * aspect_ratio
    dy = float(p1[1]) - float(p2[1])
    return math.hypot(dx, dy)


def is_closed_fist(
    landmarks: Sequence[Sequence[float]] | None,
    aspect_ratio: float = 1.0,
    max_extension_ratio: float = 1.15,
) -> bool:
    """Return True if all four fingers are curled/closed into a fist."""
    if not landmarks or len(landmarks) < 21:
        return False
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")

    wrist = landmarks[WRIST_IDX]
    for mcp_idx, tip_idx in FINGER_PAIRS:
        mcp_dist = _dist_2d(wrist, landmarks[mcp_idx], aspect_ratio)
        tip_dist = _dist_2d(wrist, landmarks[tip_idx], aspect_ratio)
        if mcp_dist <= 1e-6 or tip_dist > mcp_dist * max_extension_ratio:
            return False

    return True


def compute_fist_center_and_size(
    landmarks: Sequence[Sequence[float]],
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float], float]:
    """Return (fist_center_px, fist_width_px) from normalized hand landmarks."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive.")
    if not landmarks or len(landmarks) < 21:
        raise ValueError("landmarks must contain 21 points.")

    cx = sum(float(landmarks[i][0]) for i in FIST_ANCHOR_INDICES) / len(FIST_ANCHOR_INDICES)
    cy = sum(float(landmarks[i][1]) for i in FIST_ANCHOR_INDICES) / len(FIST_ANCHOR_INDICES)
    center_px = (cx * frame_width, cy * frame_height)

    p5 = landmarks[INDEX_MCP_IDX]
    p17 = landmarks[PINKY_MCP_IDX]
    fist_width_px = math.hypot(
        (float(p17[0]) - float(p5[0])) * frame_width,
        (float(p17[1]) - float(p5[1])) * frame_height,
    )
    return center_px, fist_width_px
