import pytest

from HandTrackingModule import HandLandmarks
from src.interaction import TwoHandGlobeController, compute_two_hand_target


def _make_hand(pinch_x: float, pinch_y: float, pinch_gap: float = 0.01):
    lms = [(0.0, 0.0, 0.0)] * 21
    lms[0] = (pinch_x, pinch_y + 0.3, 0.0)
    lms[9] = (pinch_x, pinch_y + 0.1, 0.0)  # palm size = 0.2
    lms[4] = (pinch_x - pinch_gap * 0.5, pinch_y, 0.0)
    lms[8] = (pinch_x + pinch_gap * 0.5, pinch_y, 0.0)
    return lms


def test_compute_two_hand_target_midpoint_and_clamped_radius():
    center, radius = compute_two_hand_target(
        (0.25, 0.5),
        (0.75, 0.5),
        frame_width=800,
        frame_height=600,
        scale_factor=0.5,
        max_radius_px=300.0,
    )
    assert center == pytest.approx((400.0, 300.0))
    assert radius == pytest.approx(200.0)


def test_compute_two_hand_target_zero_and_proportional_sizing():
    # Meeting pinch points -> radius 0 (no minimum-size clamp).
    center, radius_zero = compute_two_hand_target(
        (0.5, 0.5),
        (0.5, 0.5),
        frame_width=800,
        frame_height=600,
        scale_factor=0.45,
    )
    assert center == pytest.approx((400.0, 300.0))
    assert radius_zero == pytest.approx(0.0)

    # Small separation -> tiny radius below any old minimum clamp.
    _, radius_small = compute_two_hand_target(
        (0.49, 0.5),
        (0.51, 0.5),
        frame_width=800,
        frame_height=600,
        scale_factor=0.45,
    )
    assert 0.0 < radius_small < 10.0

    # Larger separation -> proportionally larger radius.
    _, radius_large = compute_two_hand_target(
        (0.3, 0.5),
        (0.7, 0.5),
        frame_width=800,
        frame_height=600,
        scale_factor=0.45,
    )
    assert radius_large > radius_small


def test_two_hand_controller_expand_shrink_and_release():
    controller = TwoHandGlobeController(smoothing=1.0)
    hand_a = _make_hand(0.5, 0.5, pinch_gap=0.01)
    hand_b = _make_hand(0.5, 0.5, pinch_gap=0.01)

    # Both pinching at same point -> visible with near-zero radius.
    t0 = controller.update([hand_a, hand_b], 1000, 500)
    assert t0.visible is True
    assert t0.radius_px == pytest.approx(0.0)

    # Move hands apart -> radius increases.
    hand_a_wide = _make_hand(0.3, 0.5, pinch_gap=0.01)
    hand_b_wide = _make_hand(0.7, 0.5, pinch_gap=0.01)
    t_wide = controller.update([hand_a_wide, hand_b_wide], 1000, 500)
    assert t_wide.visible is True
    assert t_wide.radius_px > t0.radius_px

    # Move hands closer -> radius decreases.
    hand_a_close = _make_hand(0.45, 0.5, pinch_gap=0.01)
    hand_b_close = _make_hand(0.55, 0.5, pinch_gap=0.01)
    t_close = controller.update([hand_a_close, hand_b_close], 1000, 500)
    assert t_close.visible is True
    assert t_close.radius_px < t_wide.radius_px

    # Release either pinch -> hidden.
    hand_b_open = _make_hand(0.55, 0.5, pinch_gap=0.2)
    t_rel = controller.update([hand_a_close, hand_b_open], 1000, 500)
    assert t_rel.visible is False


def test_two_hand_controller_visibility_smoothing_and_release():
    controller = TwoHandGlobeController(smoothing=0.5)
    hand_a = _make_hand(0.3, 0.5, pinch_gap=0.01)
    hand_b = _make_hand(0.7, 0.5, pinch_gap=0.01)

    # Single hand -> hidden.
    assert controller.update([hand_a], 1000, 500).visible is False

    # Both pinching -> visible at midpoint (500, 250).
    t1 = controller.update([hand_a, hand_b], 1000, 500)
    assert t1.visible is True
    assert t1.center_px == pytest.approx((500.0, 250.0))

    # Move hands -> smoothed toward new target.
    hand_a2 = _make_hand(0.5, 0.5, pinch_gap=0.01)
    hand_b2 = _make_hand(0.9, 0.5, pinch_gap=0.01)
    t2 = controller.update([hand_a2, hand_b2], 1000, 500)
    assert t2.visible is True
    assert t2.center_px[0] == pytest.approx(600.0)  # 500 + 0.5 * (700 - 500)

    # Release one pinch -> hidden.
    hand_b_open = _make_hand(0.9, 0.5, pinch_gap=0.2)
    t3 = controller.update([hand_a2, hand_b_open], 1000, 500)
    assert t3.visible is False


def test_two_hand_controller_invalid_dimensions():
    controller = TwoHandGlobeController()
    with pytest.raises(ValueError):
        controller.update([], 0, 480)


def test_two_hand_controller_handedness_order_invariance():
    controller = TwoHandGlobeController(smoothing=1.0)
    left_hand = HandLandmarks(landmarks=tuple(_make_hand(0.3, 0.5, pinch_gap=0.01)), handedness="Left")
    right_hand = HandLandmarks(landmarks=tuple(_make_hand(0.7, 0.5, pinch_gap=0.01)), handedness="Right")

    t1 = controller.update([left_hand, right_hand], 1000, 500)
    t2 = controller.update([right_hand, left_hand], 1000, 500)
    assert t1.visible is True and t2.visible is True
    assert t1.center_px == pytest.approx(t2.center_px)
    assert t1.radius_px == pytest.approx(t2.radius_px)


def test_two_hand_controller_deadzone_stabilizes_micro_jitter():
    controller = TwoHandGlobeController(
        smoothing=0.5, position_deadzone_px=5.0, radius_deadzone_px=5.0
    )
    h1 = _make_hand(0.3, 0.5, pinch_gap=0.01)
    h2 = _make_hand(0.7, 0.5, pinch_gap=0.01)
    t1 = controller.update([h1, h2], 1000, 500)

    # 1px jitter in both hands should be ignored by deadzone.
    h1_jitter = _make_hand(0.301, 0.5, pinch_gap=0.01)
    h2_jitter = _make_hand(0.701, 0.5, pinch_gap=0.01)
    t2 = controller.update([h1_jitter, h2_jitter], 1000, 500)
    assert t2.center_px == pytest.approx(t1.center_px)
    assert t2.radius_px == pytest.approx(t1.radius_px)
