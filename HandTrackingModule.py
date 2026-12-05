from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import urllib.error
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# Standard MediaPipe 21-landmark hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class HandLandmarks:
    """Normalized landmarks (x, y, z) for a single detected hand."""

    landmarks: tuple[tuple[float, float, float], ...]
    handedness: str = "Unknown"


def ensure_hand_landmarker_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model_url: str = MODEL_URL,
) -> Path:
    """Ensure the MediaPipe Hand Landmarker .task model exists and is non-empty."""
    target = Path(model_path)
    if target.exists() and target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(
                f"Downloaded hand landmarker model at '{tmp_path}' is empty."
            )
        tmp_path.replace(target)
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download MediaPipe hand landmarker model from '{model_url}' "
            f"to '{target}': {exc}"
        ) from exc

    return target


class HandTracker:
    """Tracks up to two hands using MediaPipe Hand Landmarker Tasks API."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved_model = ensure_hand_landmarker_model(model_path)
        base_options = mp_tasks.BaseOptions(model_asset_path=str(resolved_model))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_hand_presence_confidence=min_hand_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandLandmarks]:
        """Detect hands in a BGR frame and return normalized landmarks."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands: list[HandLandmarks] = []
        if not result.hand_landmarks:
            return hands

        handedness_list = result.handedness or []
        for idx, hand_lms in enumerate(result.hand_landmarks):
            label = "Unknown"
            if idx < len(handedness_list) and handedness_list[idx]:
                label = handedness_list[idx][0].category_name or "Unknown"
            coords = tuple((float(lm.x), float(lm.y), float(lm.z)) for lm in hand_lms)
            hands.append(HandLandmarks(landmarks=coords, handedness=label))

        return hands

    def draw_hands(
        self,
        frame_bgr: np.ndarray,
        hands: Sequence[HandLandmarks],
    ) -> np.ndarray:
        """Draw clean hand skeletons over the frame."""
        if frame_bgr is None or frame_bgr.size == 0 or not hands:
            return frame_bgr

        height, width = frame_bgr.shape[:2]
        for hand in hands:
            points: list[tuple[int, int]] = []
            for x, y, _ in hand.landmarks:
                px = int(np.clip(round(x * width), 0, width - 1))
                py = int(np.clip(round(y * height), 0, height - 1))
                points.append((px, py))

            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(points) and end_idx < len(points):
                    cv2.line(
                        frame_bgr,
                        points[start_idx],
                        points[end_idx],
                        (210, 210, 210),
                        2,
                        cv2.LINE_AA,
                    )

            for px, py in points:
                cv2.circle(frame_bgr, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

        return frame_bgr

    def close(self) -> None:
        """Release MediaPipe landmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
