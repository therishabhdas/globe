import pytest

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
        min_radius_px=30.0,
        max_radius_px=300.0,
    )
    assert center == pytest.approx((400.0, 300.0))
    assert radius == pytest.approx(200.0)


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
