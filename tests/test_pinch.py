import math
import pytest

from src.pinch import PinchDetector, compute_normalized_pinch_distance


def _make_landmarks(
    thumb_tip=(0.5, 0.5, 0.0),
    index_tip=(0.5, 0.5, 0.0),
    wrist=(0.5, 0.8, 0.0),
    middle_mcp=(0.5, 0.6, 0.0),
):
    lms = [(0.0, 0.0, 0.0)] * 21
    lms[0] = wrist
    lms[4] = thumb_tip
    lms[8] = index_tip
    lms[9] = middle_mcp
    return lms


def test_normalized_pinch_distance_accounts_for_aspect_ratio():
    # Palm size is 0.2 vertically (0.8 - 0.6).
    # Horizontal distance is 0.1; with aspect_ratio=2.0, corrected distance is 0.2 -> ratio 1.0.
    lms = _make_landmarks(thumb_tip=(0.4, 0.5, 0.0), index_tip=(0.5, 0.5, 0.0))
    dist, midpoint = compute_normalized_pinch_distance(lms, aspect_ratio=2.0)
    assert math.isclose(dist, 1.0, rel_tol=1e-6)
    assert midpoint == pytest.approx((0.45, 0.5))


def test_pinch_hysteresis_prevents_flickering():
    detector = PinchDetector(enter_threshold=0.35, exit_threshold=0.48)

    # Start unpinched at 0.40 (between thresholds) -> stays unpinched.
    lms_mid = _make_landmarks(thumb_tip=(0.5, 0.5, 0.0), index_tip=(0.5, 0.58, 0.0))
    assert detector.update(lms_mid).is_pinching is False

    # Drop below enter_threshold (0.20) -> becomes pinched.
    lms_close = _make_landmarks(thumb_tip=(0.5, 0.5, 0.0), index_tip=(0.5, 0.54, 0.0))
    assert detector.update(lms_close).is_pinching is True

    # Move back to 0.40 (between thresholds) -> stays pinched due to hysteresis.
    assert detector.update(lms_mid).is_pinching is True

    # Move above exit_threshold (0.60) -> releases pinch.
    lms_far = _make_landmarks(thumb_tip=(0.5, 0.5, 0.0), index_tip=(0.5, 0.62, 0.0))
    assert detector.update(lms_far).is_pinching is False


def test_pinch_invalid_and_missing_inputs():
    detector = PinchDetector()
    res_none = detector.update(None)
    assert res_none.is_pinching is False
    assert math.isinf(res_none.normalized_distance)

    res_short = detector.update([(0.0, 0.0, 0.0)] * 5)
    assert res_short.is_pinching is False

    with pytest.raises(ValueError):
        compute_normalized_pinch_distance(_make_landmarks(), aspect_ratio=0.0)

    with pytest.raises(ValueError):
        PinchDetector(enter_threshold=0.5, exit_threshold=0.4)
