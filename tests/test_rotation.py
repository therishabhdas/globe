import pytest

from src.rotation import ContextRotationController


def test_automatic_rotation_when_right_hand_absent():
    ctrl = ContextRotationController(auto_angular_velocity=0.5)
    y1, p1, r1 = ctrl.update(True, "none", None, dt=0.2)
    y2, p2, r2 = ctrl.update(True, "none", None, dt=0.2)
    assert r1 == pytest.approx(0.1)
    assert r2 == pytest.approx(0.2)
    assert y1 == y2 == 0.0


def test_rotation_mode_yaw_pitch_and_diagonal_without_auto_spin():
    ctrl = ContextRotationController(
        auto_angular_velocity=0.5, yaw_sensitivity=10.0, pitch_sensitivity=10.0, deadzone=0.0
    )
    # Enter rotate mode at (0.5, 0.5) -> no jump.
    y0, p0, r0 = ctrl.update(True, "rotate", (0.5, 0.5), dt=0.1)
    assert y0 == pytest.approx(0.0)
    assert p0 == pytest.approx(0.2)
    assert r0 == pytest.approx(0.0)  # Auto-spin paused

    # Move right (+0.1) and down (+0.05) -> yaw and pitch both change.
    y1, p1, r1 = ctrl.update(True, "rotate", (0.6, 0.55), dt=0.1)
    assert y1 == pytest.approx(1.0)
    assert p1 == pytest.approx(0.7)
    assert r1 == pytest.approx(0.0)

    # Move left (-0.2) and up (-0.1) -> both reverse.
    y2, p2, r2 = ctrl.update(True, "rotate", (0.4, 0.45), dt=0.1)
    assert y2 == pytest.approx(-1.0)
    assert p2 == pytest.approx(-0.3)


def test_scale_mode_pauses_auto_rotation_and_release_resumes():
    ctrl = ContextRotationController(auto_angular_velocity=1.0)
    _, _, r0 = ctrl.update(True, "scale", (0.5, 0.5), dt=0.5)
    assert r0 == pytest.approx(0.0)

    # Release right pinch -> resumes auto rotation.
    _, _, r1 = ctrl.update(True, "none", None, dt=0.5)
    assert r1 == pytest.approx(0.5)


def test_tracking_interruption_and_reset():
    ctrl = ContextRotationController(yaw_sensitivity=10.0, deadzone=0.0)
    ctrl.update(True, "rotate", (0.3, 0.5), dt=0.1)
    ctrl.update(True, "rotate", (0.5, 0.5), dt=0.1)

    # Tracking lost -> no jump when reacquired at a new position.
    y_lost, p_lost, _ = ctrl.update(False, "none", None, dt=0.1)
    y_reacq, p_reacq, _ = ctrl.update(True, "rotate", (0.9, 0.9), dt=0.1)
    assert y_reacq == pytest.approx(y_lost)
    assert p_reacq == pytest.approx(p_lost)

    ctrl.reset()
    assert ctrl.yaw == 0.0
    assert ctrl.pitch == 0.2
    assert ctrl.roll == 0.0
