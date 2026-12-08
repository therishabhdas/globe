from __future__ import annotations

import math


class ContextRotationController:
    """Controls 3D globe yaw, pitch, and automatic axial spin based on active mode."""

    def __init__(
        self,
        auto_angular_velocity: float = 0.4,
        yaw_sensitivity: float = 5.0,
        pitch_sensitivity: float = 4.0,
        deadzone: float = 0.002,
        max_pitch: float = 1.2,
    ) -> None:
        if yaw_sensitivity <= 0.0 or pitch_sensitivity <= 0.0:
            raise ValueError("yaw_sensitivity and pitch_sensitivity must be positive.")
        if deadzone < 0.0:
            raise ValueError(f"deadzone must be non-negative, got {deadzone}")

        self.auto_angular_velocity = auto_angular_velocity
        self.yaw_sensitivity = yaw_sensitivity
        self.pitch_sensitivity = pitch_sensitivity
        self.deadzone = deadzone
        self.max_pitch = max_pitch

        self.yaw: float = 0.0
        self.pitch: float = 0.2
        self.roll: float = 0.0
        self._prev_xy: tuple[float, float] | None = None

    def reset(self) -> None:
        """Reset orientation and tracking reference."""
        self.yaw = 0.0
        self.pitch = 0.2
        self.roll = 0.0
        self._prev_xy = None

    def update(
        self,
        is_globe_visible: bool,
        mode: str,
        right_pinch_point: tuple[float, float] | None,
        dt: float,
    ) -> tuple[float, float, float]:
        """Update and return (yaw, pitch, roll) in radians."""
        if dt <= 0.0:
            return self.yaw, self.pitch, self.roll

        if not is_globe_visible:
            self._prev_xy = None
            return self.yaw, self.pitch, self.roll

        if mode == "rotate" and right_pinch_point is not None:
            x, y = float(right_pinch_point[0]), float(right_pinch_point[1])
            if self._prev_xy is None:
                self._prev_xy = (x, y)
                return self.yaw, self.pitch, self.roll

            dx = x - self._prev_xy[0]
            dy = y - self._prev_xy[1]
            self._prev_xy = (x, y)

            if math.hypot(dx, dy) >= self.deadzone:
                self.yaw += dx * self.yaw_sensitivity
                self.pitch = max(
                    -self.max_pitch,
                    min(self.max_pitch, self.pitch + dy * self.pitch_sensitivity),
                )
        elif mode == "scale":
            self._prev_xy = None
        else:
            # Mode "none": automatic axial rotation.
            self._prev_xy = None
            self.roll += self.auto_angular_velocity * dt

        return self.yaw, self.pitch, self.roll
