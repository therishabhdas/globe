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
