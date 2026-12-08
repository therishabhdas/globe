from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_TEXTURE_PATH = Path(__file__).resolve().parent.parent / "assets" / "earth.jpg"


class EarthGlobeRenderer:
    """Genuine 3D textured Earth sphere renderer using NumPy and OpenCV."""

    def __init__(
        self,
        texture_path: str | Path = DEFAULT_TEXTURE_PATH,
        internal_size: int = 256,
        light_direction: tuple[float, float, float] = (-0.5, -0.4, 0.75),
        axial_tilt_deg: float = 23.44,
    ) -> None:
        if internal_size < 16:
            raise ValueError(f"internal_size must be >= 16, got {internal_size}")

        self.internal_size = internal_size
        self.axial_tilt_rad = math.radians(axial_tilt_deg)
        self.texture_bgr = self._load_texture(texture_path)
        self.tex_h, self.tex_w = self.texture_bgr.shape[:2]

        light_vec = np.array(light_direction, dtype=np.float32)
        norm = float(np.linalg.norm(light_vec))
        if norm <= 1e-6:
            raise ValueError("light_direction must be non-zero.")
        self.light_dir = light_vec / norm

        self._init_sphere_geometry()

    @staticmethod
    def _load_texture(texture_path: str | Path) -> np.ndarray:
        path = Path(texture_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Earth texture not found at '{path}'.")
        tex = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if tex is None or tex.size == 0:
            raise ValueError(f"Failed to decode Earth texture at '{path}'.")
        return tex

    def _init_sphere_geometry(self) -> None:
        """Precompute unit sphere normals, lighting, rim, and anti-aliased alpha."""
        n = self.internal_size
        coords = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        xx, yy = np.meshgrid(coords, coords)
        r2 = xx * xx + yy * yy
        r = np.sqrt(r2)

        # Anti-aliased alpha mask around the unit circle boundary.
        aa_width = 2.0 / n
        alpha = np.clip((1.0 - r) / aa_width + 0.5, 0.0, 1.0)
        self._mask = r <= 1.0 + aa_width * 0.5
        self._alpha = alpha

        zz = np.sqrt(np.maximum(0.0, 1.0 - r2))
        self._nx = xx[self._mask]
        self._ny = yy[self._mask]
        self._nz = zz[self._mask]

        # Directional lighting (view-space normals).
        ndotl = np.clip(
            self._nx * self.light_dir[0]
            + self._ny * self.light_dir[1]
            + self._nz * self.light_dir[2],
            0.0,
            1.0,
        )
        self._lighting = 0.22 + 0.78 * ndotl

        # Subtle atmospheric rim glow near the limb.
        self._rim = np.power(np.clip(1.0 - self._nz, 0.0, 1.0), 3.2) * 0.45

    def render(self, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
        """Render the 3D Earth sphere at internal_size x internal_size as BGRA."""
        cos_p = math.cos(pitch)
        sin_p = math.sin(pitch)
        cos_t = math.cos(-self.axial_tilt_rad)
        sin_t = math.sin(-self.axial_tilt_rad)
        cos_spin = math.cos(yaw - roll)
        sin_spin = math.sin(yaw - roll)

        # Apply viewing pitch (X-axis), then un-tilt by -axial_tilt (Z-axis)
        # so the tilted north-south axis aligns with Y, then spin around Y.
        ny_p = self._ny * cos_p - self._nz * sin_p
        nz_p = self._ny * sin_p + self._nz * cos_p
        nx_p = self._nx

        nx_t = nx_p * cos_t - ny_p * sin_t
        ny_t = nx_p * sin_t + ny_p * cos_t
        nz_t = nz_p

        rx = nx_t * cos_spin + nz_t * sin_spin
        ry = ny_t
        rz = -nx_t * sin_spin + nz_t * cos_spin

        # Spherical equirectangular mapping.
        lon = np.arctan2(rx, rz)
        lat = np.arcsin(np.clip(ry, -1.0, 1.0))

        u = (lon / (2.0 * math.pi) + 0.5) * (self.tex_w - 1)
        v = (lat / math.pi + 0.5) * (self.tex_h - 1)

        map_x = np.zeros((self.internal_size, self.internal_size), dtype=np.float32)
        map_y = np.zeros((self.internal_size, self.internal_size), dtype=np.float32)
        map_x[self._mask] = u
        map_y[self._mask] = v

        sampled = cv2.remap(
            self.texture_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        ).astype(np.float32)

        # Apply directional lighting and subtle blue atmospheric rim.
        lit = sampled[self._mask] * self._lighting[:, None]
        rim_color = np.array([255.0, 190.0, 110.0], dtype=np.float32)  # BGR
        lit = lit * (1.0 - self._rim[:, None]) + rim_color * self._rim[:, None]

        out_bgr = np.zeros((self.internal_size, self.internal_size, 3), dtype=np.uint8)
        out_bgr[self._mask] = np.clip(lit, 0.0, 255.0).astype(np.uint8)
        out_alpha = np.clip(self._alpha * 255.0, 0.0, 255.0).astype(np.uint8)

        return np.dstack((out_bgr, out_alpha))

    def composite_onto_frame(
        self,
        frame_bgr: np.ndarray,
        center_xy: tuple[float, float],
        radius_px: float,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
    ) -> np.ndarray:
        """Render and alpha-composite the globe onto frame_bgr with edge clipping."""
        if frame_bgr is None or frame_bgr.size == 0 or radius_px < 0.0:
            return frame_bgr

        diameter = max(1, int(round(radius_px * 2.0)))
        globe_bgra = self.render(yaw=yaw, pitch=pitch, roll=roll)
        if diameter != self.internal_size:
            interp = cv2.INTER_AREA if diameter < self.internal_size else cv2.INTER_LINEAR
            globe_bgra = cv2.resize(globe_bgra, (diameter, diameter), interpolation=interp)

        frame_h, frame_w = frame_bgr.shape[:2]
        cx = int(round(center_xy[0]))
        cy = int(round(center_xy[1]))
        half = diameter // 2

        x0 = cx - half
        y0 = cy - half
        x1 = x0 + diameter
        y1 = y0 + diameter

        # Clip against frame boundaries.
        fx0 = max(0, x0)
        fy0 = max(0, y0)
        fx1 = min(frame_w, x1)
        fy1 = min(frame_h, y1)

        if fx0 >= fx1 or fy0 >= fy1:
            return frame_bgr

        gx0 = fx0 - x0
        gy0 = fy0 - y0
        gx1 = gx0 + (fx1 - fx0)
        gy1 = gy0 + (fy1 - fy0)

        src_roi = globe_bgra[gy0:gy1, gx0:gx1]
        dst_roi = frame_bgr[fy0:fy1, fx0:fx1]

        alpha = src_roi[:, :, 3:4].astype(np.float32) / 255.0
        blended = src_roi[:, :, :3].astype(np.float32) * alpha + dst_roi.astype(np.float32) * (
            1.0 - alpha
        )
        frame_bgr[fy0:fy1, fx0:fx1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
        return frame_bgr
