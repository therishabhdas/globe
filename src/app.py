from __future__ import annotations

import time

import cv2

from HandTrackingModule import HandTracker
from src.globe import EarthGlobeRenderer
from src.interaction import TwoHandGlobeController

WINDOW_NAME = "3D Earth Globe"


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

        yaw = 0.0
        pitch = 0.2

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            timestamp_ms = int(time.monotonic() * 1000)

            hands = tracker.detect(frame, timestamp_ms)
            tracker.draw_hands(frame, hands)

            transform = controller.update(
                [hand.landmarks for hand in hands],
                frame_width=width,
                frame_height=height,
            )
            if transform.visible:
                renderer.composite_onto_frame(
                    frame,
                    center_xy=transform.center_px,
                    radius_px=transform.radius_px,
                    yaw=yaw,
                    pitch=pitch,
                )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # Q or Esc
                break
            if key in (ord("r"), ord("R")):
                controller.reset()
                yaw = 0.0
                pitch = 0.2
    finally:
        cap.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app()
