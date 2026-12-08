import cv2
import numpy as np
import pytest

from src.globe import DEFAULT_TEXTURE_PATH, EarthGlobeRenderer


def test_globe_render_shape_alpha_and_rotation():
    renderer = EarthGlobeRenderer(texture_path=DEFAULT_TEXTURE_PATH, internal_size=64)
    img0 = renderer.render(yaw=0.0, pitch=0.0)
    assert img0.shape == (64, 64, 4)
    assert img0.dtype == np.uint8

    # Corners outside unit circle should be transparent; center should be opaque.
    assert img0[0, 0, 3] == 0
    assert img0[32, 32, 3] == 255

    img_rot = renderer.render(yaw=1.2, pitch=0.3)
    assert not np.array_equal(img0[:, :, :3], img_rot[:, :, :3])

    img_roll = renderer.render(yaw=0.0, pitch=0.0, roll=0.8)
    assert not np.array_equal(img0[:, :, :3], img_roll[:, :, :3])

    img_neg_roll = renderer.render(yaw=0.0, pitch=0.0, roll=-0.8)
    assert not np.array_equal(img0[:, :, :3], img_neg_roll[:, :, :3])
    assert not np.array_equal(img_roll[:, :, :3], img_neg_roll[:, :, :3])


def test_globe_axial_tilt_keeps_poles_on_tilted_axis(tmp_path):
    # Texture with distinct north/south polar caps (top/bottom 10%) and striped equator.
    tex = np.zeros((100, 200, 3), dtype=np.uint8)
    tex[:10, :, 0] = 255   # North pole: blue
    tex[90:, :, 2] = 255   # South pole: red
    tex[10:90, :100, 1] = 255  # Western hemisphere: green
    tex_path = tmp_path / "axial.png"
    cv2.imwrite(str(tex_path), tex)

    renderer = EarthGlobeRenderer(texture_path=tex_path, internal_size=101, axial_tilt_deg=23.44)
    img_a = renderer.render(yaw=0.0, pitch=0.0, roll=0.0)
    img_b = renderer.render(yaw=0.0, pitch=0.0, roll=1.5)

    # Equatorial regions change as Earth spins around its tilted axis.
    assert not np.array_equal(img_a[:, :, :3], img_b[:, :, :3])

    # Tilted north pole position on screen: x = 50 + 50*sin(23.44°), y = 50 - 50*cos(23.44°).
    tilt = np.radians(23.44)
    nx_px = int(round(50 + 45 * np.sin(tilt)))
    ny_px = int(round(50 - 45 * np.cos(tilt)))
    assert img_a[ny_px, nx_px, 0] > img_a[ny_px, nx_px, 2]
    assert img_b[ny_px, nx_px, 0] > img_b[ny_px, nx_px, 2]


def test_globe_composite_clips_at_frame_edges():
    renderer = EarthGlobeRenderer(texture_path=DEFAULT_TEXTURE_PATH, internal_size=64)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # Partially off-screen at top-left corner; should not raise and should modify frame.
    out = renderer.composite_onto_frame(frame, center_xy=(0.0, 0.0), radius_px=30.0)
    assert out.shape == (100, 100, 3)
    assert np.any(out[:30, :30] > 0)
    assert np.all(out[60:, 60:] == 0)


def test_globe_invalid_inputs():
    with pytest.raises(FileNotFoundError):
        EarthGlobeRenderer(texture_path="nonexistent_earth.jpg")

    with pytest.raises(ValueError):
        EarthGlobeRenderer(texture_path=DEFAULT_TEXTURE_PATH, internal_size=8)


def test_globe_vertical_texture_orientation_north_top_south_bottom(tmp_path):
    # Create a synthetic equirectangular texture: top half blue (North), bottom half red (South).
    tex = np.zeros((64, 128, 3), dtype=np.uint8)
    tex[:32, :, 0] = 255  # Blue in BGR (North)
    tex[32:, :, 2] = 255  # Red in BGR (South)
    tex_path = tmp_path / "hemi.png"
    cv2.imwrite(str(tex_path), tex)

    renderer = EarthGlobeRenderer(texture_path=tex_path, internal_size=64)
    img = renderer.render(yaw=0.0, pitch=0.0)

    # Top hemisphere pixel (y=16, x=32) should be predominantly blue; bottom (y=48, x=32) red.
    top_bgr = img[16, 32, :3]
    bottom_bgr = img[48, 32, :3]
    assert top_bgr[0] > top_bgr[2]
    assert bottom_bgr[2] > bottom_bgr[0]
