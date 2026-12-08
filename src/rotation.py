from __future__ import annotations

import math


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def compute_pinch_line_angle(
    pinch_a: tuple[float, float],
    pinch_b: tuple[float, float],
) -> float:
    """Compute the angle (radians) of the line from pinch_a to pinch_b."""
    return math.atan2(pinch_b[1] - pinch_a[1], pinch_b[0] - pinch_a[0])


class GlobeRotationController:
    """Controls globe roll rotation with angular velocity and friction-based inertia."""

    def __init__(
        self,
        friction: float = 4.0,
        max_angular_velocity: float = 12.0,
        angle_deadzone: float = 0.005,
    ) -> None:
        if friction < 0.0:
            raise ValueError(f"friction must be non-negative, got {friction}")
        if max_angular_velocity <= 0.0:
            raise ValueError(
                f"max_angular_velocity must be positive, got {max_angular_velocity}"
            )
        if angle_deadzone < 0.0:
            raise ValueError(f"angle_deadzone must be non-negative, got {angle_deadzone}")

        self.friction = friction
        self.max_angular_velocity = max_angular_velocity
        self.angle_deadzone = angle_deadzone

        self.roll: float = 0.0
        self.angular_velocity: float = 0.0
        self._prev_angle: float | None = None

    def reset(self) -> None:
        """Reset roll angle, angular velocity, and tracking state."""
        self.roll = 0.0
        self.angular_velocity = 0.0
        self._prev_angle = None

    def update(
        self,
        is_active: bool,
        pinch_a: tuple[float, float] | None,
        pinch_b: tuple[float, float] | None,
        dt: float,
    ) -> float:
        """Update roll angle from two pinch points and elapsed time dt (seconds)."""
        if dt <= 0.0:
            return self.roll

        if not is_active or pinch_a is None or pinch_b is None:
            self._prev_angle = None
            self.angular_velocity = 0.0
            return self.roll

        current_angle = compute_pinch_line_angle(pinch_a, pinch_b)
        if self._prev_angle is None:
            self._prev_angle = current_angle
            return self.roll

        delta = wrap_angle(current_angle - self._prev_angle)
        self._prev_angle = current_angle

        if abs(delta) >= self.angle_deadzone:
            inst_vel = delta / dt
            self.angular_velocity = max(
                -self.max_angular_velocity,
                min(self.max_angular_velocity, inst_vel),
            )
            self.roll += delta
        else:
            self.angular_velocity *= math.exp(-self.friction * dt)
            if abs(self.angular_velocity) < 1e-4:
                self.angular_velocity = 0.0
            self.roll += self.angular_velocity * dt

        return self.roll
