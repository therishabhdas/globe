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
