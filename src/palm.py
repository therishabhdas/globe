from __future__ import annotations

import math
from typing import Sequence

WRIST_IDX = 0
THUMB_MCP_IDX = 2
THUMB_TIP_IDX = 4
INDEX_MCP_IDX = 5
MIDDLE_MCP_IDX = 9
RING_MCP_IDX = 13
PINKY_MCP_IDX = 17

FINGER_PAIRS: tuple[tuple[int, int], ...] = (
    (5, 8),   # Index
    (9, 12),  # Middle
    (13, 16), # Ring
    (17, 20), # Pinky
)
PALM_ANCHOR_INDICES: tuple[int, ...] = (0, 5, 9, 13, 17)


def _dist_2d(
    p1: Sequence[float],
    p2: Sequence[float],
    aspect_ratio: float = 1.0,
) -> float:
    dx = (float(p1[0]) - float(p2[0])) * aspect_ratio
    dy = float(p1[1]) - float(p2[1])
    return math.hypot(dx, dy)


def is_open_palm(
    landmarks: Sequence[Sequence[float]] | None,
    aspect_ratio: float = 1.0,
    min_extension_ratio: float = 1.25,
) -> bool:
    """Return True if all four fingers and thumb are extended (open palm)."""
    if not landmarks or len(landmarks) < 21:
        return False
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")

    wrist = landmarks[WRIST_IDX]
    for mcp_idx, tip_idx in FINGER_PAIRS:
        mcp_dist = _dist_2d(wrist, landmarks[mcp_idx], aspect_ratio)
        tip_dist = _dist_2d(wrist, landmarks[tip_idx], aspect_ratio)
        if mcp_dist <= 1e-6 or tip_dist < mcp_dist * min_extension_ratio:
            return False

    thumb_mcp_dist = _dist_2d(wrist, landmarks[THUMB_MCP_IDX], aspect_ratio)
    thumb_tip_dist = _dist_2d(wrist, landmarks[THUMB_TIP_IDX], aspect_ratio)
    if thumb_mcp_dist <= 1e-6 or thumb_tip_dist < thumb_mcp_dist * 1.15:
        return False

    return True


def compute_palm_center_and_size(
    landmarks: Sequence[Sequence[float]],
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[float, float], float]:
    """Return (palm_center_px, palm_width_px) from normalized hand landmarks."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive.")
    if not landmarks or len(landmarks) < 21:
        raise ValueError("landmarks must contain 21 points.")

    cx = sum(float(landmarks[i][0]) for i in PALM_ANCHOR_INDICES) / len(PALM_ANCHOR_INDICES)
    cy = sum(float(landmarks[i][1]) for i in PALM_ANCHOR_INDICES) / len(PALM_ANCHOR_INDICES)
    center_px = (cx * frame_width, cy * frame_height)

    p5 = landmarks[INDEX_MCP_IDX]
    p17 = landmarks[PINKY_MCP_IDX]
    palm_width_px = math.hypot(
        (float(p17[0]) - float(p5[0])) * frame_width,
        (float(p17[1]) - float(p5[1])) * frame_height,
    )
    return center_px, palm_width_px
