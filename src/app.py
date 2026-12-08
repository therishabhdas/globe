from __future__ import annotations

import ctypes
import sys
import time

import cv2
import numpy as np

from HandTrackingModule import HandTracker
from src.globe import EarthGlobeRenderer
from src.interaction import TwoHandGlobeController
from src.rotation import GlobeRotationController

WINDOW_NAME = "3D Earth Globe"


def _get_screen_resolution() -> tuple[int, int] | None:
    """Return primary monitor (width, height) on Windows, or None if unavailable."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
            if width > 0 and height > 0:
                return width, height
        except Exception:
            return None
    return None


def fit_frame_to_screen(
    frame: np.ndarray,
    screen_width: int,
    screen_height: int,
) -> np.ndarray:
    """Scale frame to fill screen_width x screen_height while preserving aspect ratio (letterboxed)."""
    if screen_width <= 0 or screen_height <= 0:
        raise ValueError("screen_width and screen_height must be positive.")

    frame_h, frame_w = frame.shape[:2]
    scale = min(screen_width / frame_w, screen_height / frame_h)
    new_w = max(1, int(round(frame_w * scale)))
    new_h = max(1, int(round(frame_h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((screen_height, screen_width, 3), dtype=np.uint8)
    x_offset = (screen_width - new_w) // 2
    y_offset = (screen_height - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def run_app(camera_index: int = 0) -> None:
    """Run the real-time webcam-controlled 3D Earth globe application."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam at index {camera_index}.")

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker(num_hands=2)
        renderer = EarthGlobeRenderer()
        controller = TwoHandGlobeController()
        rotation_controller = GlobeRotationController()

        yaw = 0.0
        pitch = 0.2
        last_time = time.monotonic()

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )
        screen_res = _get_screen_resolution()

        MAX_CONSECUTIVE_FAILURES = 30
        consecutive_failures = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    break
                continue
            consecutive_failures = 0

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.monotonic()
            dt = now - last_time
            last_time = now
            timestamp_ms = int(now * 1000)

            hands = tracker.detect(frame, timestamp_ms)
            tracker.draw_hands(frame, hands)

            transform = controller.update(
                hands,
                frame_width=width,
                frame_height=height,
            )
            roll = rotation_controller.update(
                transform.visible,
                transform.pinch_a,
                transform.pinch_b,
                dt=dt,
            )
            if transform.visible:
                renderer.composite_onto_frame(
                    frame,
                    center_xy=transform.center_px,
                    radius_px=transform.radius_px,
                    yaw=yaw,
                    pitch=pitch,
                    roll=roll,
                )

            display_frame = (
                fit_frame_to_screen(frame, screen_res[0], screen_res[1])
                if screen_res is not None
                else frame
            )
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or Esc
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                controller.reset()
                rotation_controller.reset()
                yaw = 0.0
                pitch = 0.2
    finally:
        cap.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    run_app()
