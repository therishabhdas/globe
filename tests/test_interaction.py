import pytest

from HandTrackingModule import HandLandmarks
from src.fist import is_closed_fist
from src.interaction import FistContextInteractionController


def _make_closed_fist(cx: float = 0.5, cy: float = 0.5, fist_width: float = 0.12):
    lms = [(cx, cy, 0.0)] * 21
    lms[0] = (cx, cy + 0.15, 0.0)
    lms[5] = (cx - fist_width * 0.5, cy, 0.0)
    lms[9] = (cx, cy, 0.0)
    lms[13] = (cx + fist_width * 0.25, cy, 0.0)
    lms[17] = (cx + fist_width * 0.5, cy, 0.0)
    for mcp, tip in ((5, 8), (9, 12), (13, 16), (17, 20)):
        lms[tip] = (lms[mcp][0], cy + 0.05, 0.0)  # Curled toward wrist
    return lms


def _make_open_hand(cx: float = 0.5, cy: float = 0.5, width: float = 0.12):
    lms = [(cx, cy, 0.0)] * 21
    lms[0] = (cx, cy + 0.15, 0.0)
    lms[5] = (cx - width * 0.5, cy, 0.0)
    lms[8] = (cx - width * 0.5, cy - 0.20, 0.0)
    lms[9] = (cx, cy, 0.0)
    lms[12] = (cx, cy - 0.22, 0.0)
    lms[13] = (cx + width * 0.25, cy, 0.0)
    lms[16] = (cx + width * 0.25, cy - 0.20, 0.0)
    lms[17] = (cx + width * 0.5, cy, 0.0)
    lms[20] = (cx + width * 0.5, cy - 0.18, 0.0)
    return lms


def _make_right_pinch(px: float, py: float, gap: float = 0.01) -> HandLandmarks:
    lms = [(px, py, 0.0)] * 21
    lms[0] = (px, py + 0.3, 0.0)
    lms[9] = (px, py + 0.1, 0.0)  # palm size = 0.2
    lms[4] = (px - gap * 0.5, py, 0.0)
    lms[8] = (px + gap * 0.5, py, 0.0)
    return HandLandmarks(landmarks=tuple(lms), handedness="Right")


def test_fist_detection_and_open_hand_rejection():
    assert is_closed_fist(_make_closed_fist()) is True
    assert is_closed_fist(_make_open_hand()) is False
    assert is_closed_fist(None) is False
    assert is_closed_fist([(0.0, 0.0, 0.0)] * 10) is False


def test_fist_positioning_and_proportional_initial_size():
    small_fist = HandLandmarks(landmarks=tuple(_make_closed_fist(0.3, 0.4, fist_width=0.1)), handedness="Left")
    large_fist = HandLandmarks(landmarks=tuple(_make_closed_fist(0.7, 0.6, fist_width=0.2)), handedness="Left")

    ctrl = FistContextInteractionController(smoothing=1.0, scale_factor=1.0)
    s1 = ctrl.update([small_fist], 1000, 500)
    assert s1.visible is True
    assert s1.mode == "none"
    assert s1.radius_px == pytest.approx(100.0)

    s2 = ctrl.update([large_fist], 1000, 500)
    assert s2.visible is True
    assert s2.radius_px == pytest.approx(200.0)
    assert s2.center_px[0] > s1.center_px[0]


def test_near_fist_scaling_both_directions():
    left = HandLandmarks(landmarks=tuple(_make_closed_fist(0.5, 0.5, fist_width=0.1)), handedness="Left")
    ctrl = FistContextInteractionController(
        smoothing=1.0, scale_factor=1.0, enter_scale_dist=0.25, exit_scale_dist=0.35, pinch_scale_deadzone=0.0
    )

    # Start pinching near fist (gap=0.02 -> norm_dist=0.20 at aspect_ratio=2.0).
    s0 = ctrl.update([left, _make_right_pinch(0.52, 0.5, gap=0.02)], 1000, 500)
    assert s0.mode == "scale"
    r0 = s0.radius_px

    # Separate fingers (gap=0.03 -> norm_dist=0.30) -> enlarges globe.
    s1 = ctrl.update([left, _make_right_pinch(0.52, 0.5, gap=0.03)], 1000, 500)
    assert s1.radius_px > r0

    # Bring fingers closer (gap=0.01 -> norm_dist=0.10) -> shrinks globe.
    s2 = ctrl.update([left, _make_right_pinch(0.52, 0.5, gap=0.01)], 1000, 500)
    assert s2.radius_px < s1.radius_px


def test_far_from_fist_rotation_mode_does_not_change_position_or_size():
    left = HandLandmarks(landmarks=tuple(_make_closed_fist(0.3, 0.5, fist_width=0.1)), handedness="Left")
    ctrl = FistContextInteractionController(smoothing=1.0, scale_factor=1.0, enter_scale_dist=0.2, exit_scale_dist=0.25)

    s0 = ctrl.update([left, _make_right_pinch(0.8, 0.5, gap=0.01)], 1000, 500)
    assert s0.mode == "rotate"

    s1 = ctrl.update([left, _make_right_pinch(0.9, 0.7, gap=0.02)], 1000, 500)
    assert s1.mode == "rotate"
    assert s1.center_px == pytest.approx(s0.center_px)
    assert s1.radius_px == pytest.approx(s0.radius_px)


def test_mode_switch_hysteresis_and_no_scale_jump():
    left = HandLandmarks(landmarks=tuple(_make_closed_fist(0.5, 0.5, fist_width=0.1)), handedness="Left")
    ctrl = FistContextInteractionController(
        smoothing=1.0, scale_factor=1.0, enter_scale_dist=0.20, exit_scale_dist=0.30
    )

    # Enter scale mode at dist 0.10.
    s0 = ctrl.update([left, _make_right_pinch(0.55, 0.5, gap=0.02)], 1000, 500)
    assert s0.mode == "scale"

    # Move to dist 0.24 (between enter and exit) -> stays in scale mode.
    s1 = ctrl.update([left, _make_right_pinch(0.62, 0.5, gap=0.02)], 1000, 500)
    assert s1.mode == "scale"

    # Move past exit_scale_dist (0.40) -> switches to rotate mode.
    s2 = ctrl.update([left, _make_right_pinch(0.70, 0.5, gap=0.02)], 1000, 500)
    assert s2.mode == "rotate"

    # Move back to dist 0.24 -> stays in rotate mode due to hysteresis.
    s3 = ctrl.update([left, _make_right_pinch(0.62, 0.5, gap=0.02)], 1000, 500)
    assert s3.mode == "rotate"

    # Re-enter scale mode at dist 0.10 with different gap -> no sudden scale jump on entry frame.
    s4 = ctrl.update([left, _make_right_pinch(0.55, 0.5, gap=0.03)], 1000, 500)
    assert s4.mode == "scale"
    assert s4.radius_px == pytest.approx(s3.radius_px)
