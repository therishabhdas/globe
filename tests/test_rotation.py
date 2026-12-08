import math
import pytest

from src.rotation import GlobeRotationController, wrap_angle


def _points_at_angle(angle: float, radius: float = 0.2):
    cx, cy = 0.5, 0.5
    dx = radius * math.cos(angle)
    dy = radius * math.sin(angle)
    return (cx - dx, cy - dy), (cx + dx, cy + dy)


def test_clockwise_and_anticlockwise_rotation():
    ctrl = GlobeRotationController(angle_deadzone=0.0)
    a0, b0 = _points_at_angle(0.0)
    ctrl.update(True, a0, b0, dt=0.05)

    # Rotate clockwise (+0.4 rad).
    a1, b1 = _points_at_angle(0.4)
    r1 = ctrl.update(True, a1, b1, dt=0.05)
    assert r1 == pytest.approx(0.4)
    assert ctrl.angular_velocity > 0.0

    # Rotate anticlockwise (-0.6 rad -> net -0.2 rad).
    a2, b2 = _points_at_angle(-0.2)
    r2 = ctrl.update(True, a2, b2, dt=0.05)
    assert r2 == pytest.approx(-0.2)
    assert ctrl.angular_velocity < 0.0


def test_angle_wraparound_at_pi():
    assert wrap_angle(3.1 - (-3.1)) == pytest.approx(-0.0831853, abs=1e-5)

    ctrl = GlobeRotationController(angle_deadzone=0.0)
    a0, b0 = _points_at_angle(math.pi - 0.1)
    ctrl.update(True, a0, b0, dt=0.05)

    # Cross +pi to -pi + 0.1 (a small +0.2 rad step, not -6.08 rad).
    a1, b1 = _points_at_angle(-math.pi + 0.1)
    r1 = ctrl.update(True, a1, b1, dt=0.05)
    assert r1 == pytest.approx(0.2, abs=1e-5)


def test_inertia_and_friction_decay():
    ctrl = GlobeRotationController(friction=4.0, max_angular_velocity=20.0)
    a0, b0 = _points_at_angle(0.0)
    ctrl.update(True, a0, b0, dt=0.05)

    a1, b1 = _points_at_angle(0.5)
    r1 = ctrl.update(True, a1, b1, dt=0.05)
    v1 = ctrl.angular_velocity
    assert v1 == pytest.approx(10.0)

    # Hands stop moving -> inertia continues rotating, friction reduces velocity.
    r2 = ctrl.update(True, a1, b1, dt=0.1)
    v2 = ctrl.angular_velocity
    assert r2 > r1
    assert 0.0 < v2 < v1

    r3 = ctrl.update(True, a1, b1, dt=0.1)
    v3 = ctrl.angular_velocity
    assert r3 > r2
    assert 0.0 < v3 < v2


def test_tracking_interruption_and_reset():
    ctrl = GlobeRotationController()
    a0, b0 = _points_at_angle(0.0)
    ctrl.update(True, a0, b0, dt=0.05)
    a1, b1 = _points_at_angle(0.5)
    ctrl.update(True, a1, b1, dt=0.05)
    assert ctrl.angular_velocity != 0.0

    # Tracking interrupted / pinch released -> velocity cleared, no jump on resume.
    r_interrupted = ctrl.update(False, None, None, dt=0.05)
    assert ctrl.angular_velocity == 0.0
    a2, b2 = _points_at_angle(1.5)
    r_resumed = ctrl.update(True, a2, b2, dt=0.05)
    assert r_resumed == pytest.approx(r_interrupted)

    # Reset clears roll and velocity.
    ctrl.reset()
    assert ctrl.roll == 0.0
    assert ctrl.angular_velocity == 0.0
